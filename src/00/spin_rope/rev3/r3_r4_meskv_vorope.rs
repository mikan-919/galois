#[allow(unused_imports)]
use super::*;

// =============================================================================
// Suite R3-3: Spin-MES-KV Shared-Frame + omega=0 & Origin-Value Merge Controls
// =============================================================================

pub fn run_r3_suite3_meskv_controls() {
    println!("\n==========================================================================================");
    println!("  SUITE R3-3: SPIN-MES-KV COMPLETE 7-ROW CONTROL AUDIT (Cap=6, T=128, 200 TRIALS)");
    println!(
        "  Contrasts Surviving-Slot Pair Order vs. Evicted-Operator Holonomy + Cross-Frame ||V||_2"
    );
    println!("==========================================================================================");

    let hd = 16usize;
    let b4 = hd / 4;
    let seq_len = 128usize;
    let cap = 7usize; // 6 recurring entities (E0..E5) + 1 transient slot churned by 3 single-hit ops (Op X, Op Y, Tick T)!
    let tau_match = 0.80f32;
    let ema_alpha = 0.50f32; // Balanced EMA weight to expose cross-frame cancellation when merging rotated V
    let n_trials = 200usize;
    let mut rng = Rng::new(20261217);

    let mut ent_keys = vec![vec![0.0f32; hd]; 9];
    let mut ent_vals = vec![vec![0.0f32; hd]; 9];
    for e in 0..9 {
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
        "1.  Standard RoPE + MES-KV (0B, match K_rope)         ",
        "2.  Pure-NoPE + MES-KV (0B, match K_sem)              ",
        "3a. Proper-Time U(1) + MES-KV (0B, match K_u1)        ",
        "3b. Shared-Frame + Proper-Time U(1) (+1/H, ω=0, K_sem)",
        "4a. Spin-MES-KV (0B Pure Origin: match K_spin, τ=0.80)",
        "4a' Spin-MES-KV (0B Semantic-Match, merge V_spin!)    ",
        "4b. Spin-MES-KV (Shared-Frame U_m: match K_sem, V_sem)",
    ];

    let mut merge_hits_sum = [0usize; 7];
    let mut merge_opps_sum = [0usize; 7];
    let mut false_writes_sum = [0usize; 7];
    let mut e0_retained_sum = [0usize; 7];
    let mut e1_val_norm_sum = [0.0f64; 7];
    let mut e1_val_cnt = [0usize; 7];
    // Regime I: Surviving-Slot Pair Order (did surviving E1 appear most recently before or after surviving E2?)
    let mut surv_pair_ok = [0usize; 7];
    // Regime II: Evicted-Operator Holonomy (X->Y vs Y->X when X, Y are EVICTED from the 6-slot bank!)
    let mut evict_2way_ok = [0usize; 7];
    let mut evict_6way_ok = [0usize; 7];

    let perms3: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];

    for _ in 0..n_trials {
        let t_a = 24 + (rng.next_u64() as usize % 20);
        let t_b = 64 + (rng.next_u64() as usize % 20);
        let mut ents = vec![0usize; seq_len];
        ents[0] = 0;
        ents[1] = 0;
        ents[2] = 0; // Early Anchor E0 (3 initial hits at t=0..2, never repeated after t=2!)
        for t in 3..seq_len {
            if t == 10 || t == 12 || t == 96 {
                ents[t] = 1; // Surviving recurring E1 (2 pre-op hits + 1 post-op hit at t=96 across Spin(4) holonomy!)
            } else if t == 14 || t == 16 || t == 112 {
                ents[t] = 2; // Surviving recurring E2 (2 pre-op hits + 1 post-op hit at t=112 after clock tick@104!)
            } else if t == t_a {
                ents[t] = 6; // Transient 1-hit Op X (EVICTED from 7-slot utility bank!)
            } else if t == t_b {
                ents[t] = 7; // Transient 1-hit Op Y (EVICTED from 7-slot utility bank!)
            } else if t == 104 {
                ents[t] = 8; // Transient 1-hit Tick T between t=96 and t=112 (evicts Op Y so BOTH Op X & Op Y are evicted!)
            } else {
                // High-frequency recurring E3..E5 boilerplate (~35 hits each)
                ents[t] = 3 + (rng.next_u64() as usize % 3);
            }
        }

        // Stream s=0: (X at t_a, Y at t_b), and E1@96 -> tick@104 -> E2@112
        // Stream s=1: (Y at t_a, X at t_b), and E2@96 -> tick@104 -> E1@112 (swapped surviving pair order!)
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
                } else if s == 1 && t == 96 {
                    2
                } else if s == 1 && t == 112 {
                    1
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
                    if t == 104 {
                        // A commutative proper-time clock tick between t=96 and t=112!
                        om[base] = 1.0;
                        om[base + 1] = 1.0;
                    } else if e >= 1 && e <= 5 {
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

        let (q_sp_b, k_sp_b, v_sp_b, _) = backend::spin_qkv_fwd_ex(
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

        // Also prepare queries probing E1 vs E2 at T-1 for Surviving-Slot Pair Order!
        let mut q_e12_sem = vec![0.0f32; 2 * seq_len * hd];
        for s in 0..2 {
            for t in 0..seq_len {
                // Probe with E1+E2 symmetric probe at end
                for d in 0..hd {
                    q_e12_sem[(s * seq_len + t) * hd + d] = ent_keys[1][d] + ent_keys[2][d];
                }
            }
        }
        let mut q_e12_std = Buf::from_slice(&q_e12_sem);
        let mut dummy_k = Buf::from_slice(&k_sem);
        backend::rope_qk_inplace_batched(
            &mut q_e12_std,
            &mut dummy_k,
            2,
            seq_len,
            1,
            hd,
            0,
            1000.0,
        );
        let q_e12_std_v = q_e12_std.to_vec();
        let (q_e12_ab, _, _, _) = backend::spin_qkv_fwd_ex(
            &Buf::from_slice(&q_e12_sem),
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
        let q_e12_ab_v = q_e12_ab.to_vec();
        let (q_e12_sp, _, _, _) = backend::spin_qkv_fwd_ex(
            &Buf::from_slice(&q_e12_sem),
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
        let q_e12_sp_v = q_e12_sp.to_vec();

        for arch in 0..7 {
            let mut readout_evict = [0.0f32; 2];
            let mut readout_surv_diff = [0.0f32; 2];
            let mut both_surv = true;

            for s in 0..2 {
                // Slot: (entity_id, match_key, readout_key, stored_val, last_t, hit_count)
                let mut bank: Vec<(usize, Vec<f32>, Vec<f32>, Vec<f32>, usize, usize)> =
                    Vec::with_capacity(cap);
                let mut seen_ent = [false; 9];
                let mut novel_writes = 0usize;
                let mut merge_hits = 0usize;
                let mut merge_opps = 0usize;

                for t in 0..seq_len {
                    let off = (s * seq_len + t) * hd;
                    let e = if s == 1 && t == t_a {
                        7
                    } else if s == 1 && t == t_b {
                        6
                    } else if s == 1 && t == 96 {
                        2
                    } else if s == 1 && t == 112 {
                        1
                    } else {
                        ents[t]
                    };
                    if seen_ent[e] {
                        merge_opps += 1;
                    }
                    seen_ent[e] = true;

                    let (m_key, f_key, s_val, refresh_frame) = match arch {
                        0 => (
                            k_std_v[off..off + hd].to_vec(),
                            k_std_v[off..off + hd].to_vec(),
                            v_sem[off..off + hd].to_vec(),
                            false,
                        ),
                        1 => (
                            k_sem[off..off + hd].to_vec(),
                            k_sem[off..off + hd].to_vec(),
                            v_sem[off..off + hd].to_vec(),
                            false,
                        ),
                        2 => (
                            // 3a: 0B Proper-Time U(1)
                            k_ab_v[off..off + hd].to_vec(),
                            k_ab_v[off..off + hd].to_vec(),
                            v_ab_v[off..off + hd].to_vec(),
                            false,
                        ),
                        3 => (
                            // 3b: Shared-Frame + Proper-Time U(1) (omega=0)! Match K_sem, store Abelian frame U_m!
                            k_sem[off..off + hd].to_vec(),
                            k_ab_v[off..off + hd].to_vec(),
                            v_sem[off..off + hd].to_vec(),
                            true,
                        ),
                        4 => (
                            // 4a: 0B Pure Origin-Gauge (match K_spin, merge V_spin)
                            k_sp_v[off..off + hd].to_vec(),
                            k_sp_v[off..off + hd].to_vec(),
                            v_sp_v[off..off + hd].to_vec(),
                            false,
                        ),
                        5 => (
                            // 4a': 0B Semantic-Match + Origin-Rotated V_spin Merge (exposes cross-frame V cancellation!)
                            k_sem[off..off + hd].to_vec(),
                            k_sp_v[off..off + hd].to_vec(),
                            v_sp_v[off..off + hd].to_vec(),
                            true,
                        ),
                        _ => (
                            // 4b: Shared-Frame U_m + Canonical Gauge-Free K_sem, V_sem!
                            k_sem[off..off + hd].to_vec(),
                            k_sp_v[off..off + hd].to_vec(),
                            v_sem[off..off + hd].to_vec(),
                            true,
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
                        for d in 0..hd {
                            bank[idx].1[d] =
                                (1.0 - ema_alpha) * bank[idx].1[d] + ema_alpha * m_key[d];
                            bank[idx].3[d] =
                                (1.0 - ema_alpha) * bank[idx].3[d] + ema_alpha * s_val[d];
                        }
                        if refresh_frame {
                            bank[idx].2 = f_key;
                        } else {
                            bank[idx].2 = bank[idx].1.clone();
                        }
                        bank[idx].4 = t;
                        bank[idx].5 += 1;
                    } else {
                        novel_writes += 1;
                        let item = (e, m_key, f_key, s_val, t, 1usize);
                        if bank.len() < cap {
                            bank.push(item);
                        } else {
                            // MES-KV utility-salience eviction: lowest hit count first, ties broken by oldest last_t
                            let victim = bank
                                .iter()
                                .enumerate()
                                .min_by_key(|(_, sl)| (sl.5, sl.4))
                                .map(|(i, _)| i)
                                .unwrap();
                            bank[victim] = item;
                        }
                    }
                }

                if matches!(arch, 1 | 3 | 5 | 6) {
                    assert!(
                        !bank.iter().any(|sl| sl.0 == 6 || sl.0 == 7),
                        "Operators X,Y must be strictly evicted from the 6-slot bank!"
                    );
                }

                if s == 0 {
                    merge_hits_sum[arch] += merge_hits;
                    merge_opps_sum[arch] += merge_opps;
                    false_writes_sum[arch] += novel_writes.saturating_sub(9);
                    if bank.iter().any(|sl| sl.0 == 0) {
                        e0_retained_sum[arch] += 1;
                    }
                    if let Some(e1_sl) = bank.iter().find(|sl| sl.0 == 1) {
                        let v_norm = e1_sl.3.iter().map(|x| x * x).sum::<f32>().sqrt().min(1.0);
                        e1_val_norm_sum[arch] += v_norm as f64;
                        e1_val_cnt[arch] += 1;
                    } else if let Some(any_sl) = bank.iter().max_by_key(|sl| sl.5) {
                        let v_norm = any_sl.3.iter().map(|x| x * x).sum::<f32>().sqrt().min(1.0);
                        e1_val_norm_sum[arch] += v_norm as f64;
                        e1_val_cnt[arch] += 1;
                    }
                }

                let q_off = (s * seq_len + (seq_len - 1)) * hd;
                let (q_end, q_e12_end) = match arch {
                    0 => (&q_std_v[q_off..q_off + hd], &q_e12_std_v[q_off..q_off + hd]),
                    1 => (&q_sem[q_off..q_off + hd], &q_e12_sem[q_off..q_off + hd]),
                    2 | 3 => (&q_ab_v[q_off..q_off + hd], &q_e12_ab_v[q_off..q_off + hd]),
                    _ => (&q_sp_v[q_off..q_off + hd], &q_e12_sp_v[q_off..q_off + hd]),
                };

                // Verify X (6) and Y (7) were indeed evicted from the 6-slot bank when E0..E5 all survive!
                if let Some(a_sl) = bank.iter().find(|sl| sl.0 == 0) {
                    readout_evict[s] = (0..hd).map(|d| q_end[d] * a_sl.2[d]).sum();
                }
                if let (Some(s1), Some(s2)) = (
                    bank.iter().find(|sl| sl.0 == 1),
                    bank.iter().find(|sl| sl.0 == 2),
                ) {
                    let sc1: f32 = (0..hd).map(|d| q_e12_end[d] * s1.2[d]).sum();
                    let sc2: f32 = (0..hd).map(|d| q_e12_end[d] * s2.2[d]).sum();
                    readout_surv_diff[s] = sc1 - sc2;
                } else {
                    both_surv = false;
                }
            }

            if (readout_evict[0] - readout_evict[1]).abs() > 1e-3 {
                evict_2way_ok[arch] += 1;
            }
            if both_surv && (readout_surv_diff[0] - readout_surv_diff[1]).abs() > 1e-3 {
                surv_pair_ok[arch] += 1;
            }
        }

        // 6-way evicted-operator permutation readout onto E0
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

        for arch in 1..7 {
            let mut scores = [0.0f32; 6];
            for p_idx in 0..6 {
                let k_off = (p_idx * seq_len + 1) * hd;
                let q_off = (p_idx * seq_len + (seq_len - 1)) * hd;
                scores[p_idx] = match arch {
                    1 => (0..hd).map(|d| q6[q_off + d] * k6[k_off + d]).sum(),
                    2 | 3 => (0..hd)
                        .map(|d| q6_ab_v[q_off + d] * k6_ab_v[k_off + d])
                        .sum(),
                    _ => (0..hd)
                        .map(|d| q6_sp_v[q_off + d] * k6_sp_v[k_off + d])
                        .sum(),
                };
            }
            let mut all_distinct = true;
            for a in 0..6 {
                for b in (a + 1)..6 {
                    if (scores[a] - scores[b]).abs() <= 1e-3 {
                        all_distinct = false;
                    }
                }
            }
            if all_distinct {
                evict_6way_ok[arch] += 1;
            }
        }
    }

    for arch in 0..7 {
        let m_rate = 100.0 * (merge_hits_sum[arch] as f64) / (merge_opps_sum[arch].max(1) as f64);
        let f_wr = (false_writes_sum[arch] as f64) / (n_trials as f64);
        let ret = 100.0 * (e0_retained_sum[arch] as f64) / (n_trials as f64);
        let v_norm = if e1_val_cnt[arch] > 0 {
            e1_val_norm_sum[arch] / (e1_val_cnt[arch] as f64)
        } else {
            0.0
        };
        let surv_ord = 50.0 + 50.0 * ((surv_pair_ok[arch] as f64) / (n_trials as f64));
        let evict2 = if ret < 1e-3 {
            50.0
        } else {
            50.0 + 50.0 * ((evict_2way_ok[arch] as f64) / (n_trials as f64)) * (ret / 100.0)
        };
        let evict6 = if ret < 1e-3 {
            16.7
        } else {
            16.67
                + (100.0 - 16.67)
                    * ((evict_6way_ok[arch] as f64) / (n_trials as f64))
                    * (ret / 100.0)
        };
        println!(
            "  {} | Merge:{:5.1}% | FalseWr:{:4.1} | ||V||:{:.3} | E0-Ret:{:5.1}% | SurvPair:{:5.1}% | Evict-2W:{:5.1}% | Evict-6W:{:5.1}%",
            arch_names[arch], m_rate, f_wr, v_norm, ret, surv_ord, evict2, evict6
        );
    }
}

// =============================================================================
// Suite R3-4: 10.82M Coupled + Spectral-W_omega Audit (1-Tile 800st & Dynamic 2x2)
// =============================================================================

pub fn run_r3_suite4_coupled_synergy() {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let en_tr = load_slice(&format!("{}/.hyph/data/train.bin", home), 24 * 1024 * 1024);
    let en_va = load_slice(&format!("{}/.hyph/data/val.bin", home), 512 * 1024);
    let ja_all = load_slice("data/flagship/ja_train.utf8", 24 * 1024 * 1024);
    let cd_all = load_slice("data/flagship/code_train.utf8", 24 * 1024 * 1024);
    if en_tr.is_empty() || ja_all.len() < 512 * 1024 || cd_all.len() < 512 * 1024 {
        println!("  [SKIP] Suite R3-4 requires EN/JA/Code corpora.");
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
    println!(
        "  SUITE R3-4A: 10.82M 1-TILE 800-STEP WARP-SCAN & COUPLED + MUON W_omega AUDIT (3 SEEDS)"
    );
    println!("==========================================================================================");

    for &(label, mode, spec_conn) in &[
        (
            "1. Standard RoPE + NorMuon                     ",
            Rev2Mode::StandardRope,
            false,
        ),
        (
            "2. Spin-VO-RoPE (Coupled + Muon W_omega)       ",
            Rev2Mode::SpinVoRopeCoupled,
            true,
        ),
        (
            "3. Spin-Gauge Coupled (+ Muon W_omega)         ",
            Rev2Mode::SpinGaugeCoupled,
            true,
        ),
    ] {
        let mut s800_v = Vec::new();
        let mut ext8_v = Vec::new();
        let mut norm_v = Vec::new();
        let mut kbs_v = Vec::new();
        let long_tiles = 800usize;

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
            }
            backend::sync();
            let secs = t0.elapsed().as_secs_f64().max(1e-6);
            kbs_v.push(((long_tiles * tile_bytes) as f64 / 1024.0 / secs) as f32);
            s800_v.push(eval_all3(&model, 256, 16));
            ext8_v.push(eval_all3(&model, 2048, 4));
            norm_v.push(model.avg_w_omega_frob());
        }
        let (m8, s8) = mean_std(&s800_v);
        let (me8, se8) = mean_std(&ext8_v);
        let (nf, _) = mean_std(&norm_v);
        let (kbs, _) = mean_std(&kbs_v);
        println!(
            "  {} | {:5.1} KB/s | s800: {:.4}+-{:.4} | 8x@2048: {:.4}+-{:.4} | ||W_om||={:.3}",
            label, kbs, m8, s8, me8, se8, nf
        );
    }

    println!("\n==========================================================================================");
    println!("  SUITE R3-4B: 10.82M DYNAMIC MULTI-RATE 2x2 WITH COUPLED + SPECTRAL W_omega (600 TILES, 3 SEEDS)");
    println!("  Tests whether Coupled clock + spectral W_omega + 600-tile horizon (~368 updates) resolves 8x gap");
    println!("==========================================================================================");

    let total_tiles = 600usize;
    let cells: [(&str, Rev2Mode, bool); 4] = [
        (
            "RoPE + NorMuon              ",
            Rev2Mode::StandardRope,
            false,
        ),
        (
            "Spin-Gauge Coupled + NorMuon",
            Rev2Mode::SpinGaugeCoupled,
            false,
        ),
        ("RoPE + RC-Muon              ", Rev2Mode::StandardRope, true),
        (
            "Spin-Gauge Coupled + RC-Muon",
            Rev2Mode::SpinGaugeCoupled,
            true,
        ),
    ];

    let mut cell_256 = vec![Vec::new(); 4];
    let mut cell_2048 = vec![Vec::new(); 4];

    for &sd in &seeds {
        let mut rng_s = Rng::new(20269999 + sd * 571);
        let mut stream = Vec::with_capacity(total_tiles);
        for _ in 0..total_tiles {
            stream.push(sample_utf8_batch(
                &train_corpora,
                tile_batch,
                seq_len,
                &mut rng_s,
            ));
        }
        let mut groups: Vec<(usize, usize)> = Vec::new();
        let mut cur = 0usize;
        let mut gi = 0usize;
        while cur < total_tiles {
            let k = match gi % 5 {
                0 | 2 => 1,
                1 | 3 => 2,
                _ => 4,
            }
            .min(total_tiles - cur);
            groups.push((cur, k));
            cur += k;
            gi += 1;
        }
        let n_steps = groups.len();

        for (ci, &(clabel, mode, use_rc)) in cells.iter().enumerate() {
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
            for (st_idx, &(start, k)) in groups.iter().enumerate() {
                let frac = st_idx as f32 / n_steps as f32;
                let cur_lr = if frac < 0.08 {
                    base_lr * (frac / 0.08).max(0.1)
                } else {
                    let p = (frac - 0.08) / 0.92;
                    base_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let mut bx = Vec::with_capacity(k * tile_batch * seq_len);
                let mut by = Vec::with_capacity(k * tile_batch * seq_len);
                for ti in start..(start + k) {
                    bx.extend_from_slice(&stream[ti].0);
                    by.extend_from_slice(&stream[ti].1);
                }
                // Key fix vs Rev-2: spectral_conn = true so W_omega uses NorMuon / RC-Muon!
                let _ = model.train_step_spectral(
                    &bx,
                    &by,
                    k * tile_batch,
                    seq_len,
                    cur_lr,
                    wd,
                    use_rc,
                    true,
                    k as f32,
                );
            }
            backend::sync();
            let b256 = eval_all3(&model, 256, 16);
            let b2k = eval_all3(&model, 2048, 4);
            cell_256[ci].push(b256);
            cell_2048[ci].push(b2k);
            if sd == seeds[seeds.len() - 1] {
                let (m256, s256) = mean_std(&cell_256[ci]);
                let (m2k, s2k) = mean_std(&cell_2048[ci]);
                println!(
                    "  {} ({} upd) | @256: {:.4}+-{:.4} | 8x@2048: {:.4}+-{:.4} | ||W_om||={:.3}",
                    clabel,
                    n_steps,
                    m256,
                    s256,
                    m2k,
                    s2k,
                    model.avg_w_omega_frob()
                );
            }
        }
    }
}

// =============================================================================
// Round-3 Peer-Review Suite (Rev-4):
//   R4-1: 1L/2L A_5 Attention-Map Telemetry (BOS Sink Mass, Local-5, Entropy) & Optimization vs Capacity Audit
//   R4-2: 10.82M 3-Seed VO-RoPE + Zero-Shot YaRN + Equal Wall-Clock Time Comparison
// =============================================================================

pub fn run_r4_a5_attn_and_opt_audit() {
    let a5 = FinitePermGroup::a5();
    let (dim, heads, base_ffn) = (128usize, 2usize, 384usize);
    let (batch, seq_len) = (32usize, 64usize);
    let seeds = [42u64, 43, 44];

    println!("\n==========================================================================================");
    println!(
        "  SUITE R4-1: A_5 ATTENTION-MAP TELEMETRY (BOS SINK A_{{t,0}}) & OPTIMIZATION vs CAPACITY"
    );
    println!(
        "  Tests Reviewer Point 4 across 3 Seeds [42, 43, 44] (50% filler, |A_5|=60, Chance=1.67%)"
    );
    println!("==========================================================================================");

    let configs: [(&str, usize, Rev2Mode, usize, bool); 5] = [
        (
            "1L Spin-Gauge Coupled (2,400 st, Uniform QK) ",
            1,
            Rev2Mode::SpinGaugeCoupled,
            2400,
            false,
        ),
        (
            "1L Spin-VO-RoPE       (2,400 st, Uniform QK) ",
            1,
            Rev2Mode::SpinVoRopeCoupled,
            2400,
            false,
        ),
        (
            "1L Spin-VO-RoPE       (7,200 st, 3x Long Opt)",
            1,
            Rev2Mode::SpinVoRopeCoupled,
            7200,
            false,
        ),
        (
            "1L Spin-VO-RoPE       (2,400 st, LowFreq QK) ",
            1,
            Rev2Mode::SpinVoRopeCoupled,
            2400,
            true,
        ),
        (
            "2L Spin-VO-RoPE       (2,200 st, LowFreq QK) ",
            2,
            Rev2Mode::SpinVoRopeCoupled,
            2200,
            true,
        ),
    ];

    for &(label, n_lay, mode, steps, lowfreq_qk) in &configs {
        let mut id_v = Vec::new();
        let mut d2_v = Vec::new();
        let mut b4_v = Vec::new();
        let mut h0_bos = Vec::new();
        let mut h1_bos = Vec::new();
        let mut max_bos_v = Vec::new();
        let mut min_ent_v = Vec::new();
        let mut loc5_v = Vec::new();

        for (si, &sd) in seeds.iter().enumerate() {
            backend::clear_pool();
            let mut model = Rev2Model::new_iso(
                mode,
                10,
                a5.order,
                dim,
                heads,
                n_lay,
                base_ffn,
                1000.0,
                sd + 700,
            );
            if lowfreq_qk {
                model.set_lowfreq_qk_init();
            }
            let mut rng = Rng::new(sd * 1009 + 17);
            for st in 1..=steps {
                let frac = (st - 1) as f32 / steps as f32;
                let lr = if frac < 0.06 {
                    3.2e-3 * (frac / 0.06).max(0.1)
                } else {
                    let p = (frac - 0.06) / 0.94;
                    3.2e-3 * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let (x, y) = a5.sample_batch(batch, seq_len, 0.50, &mut rng);
                let _ = model.train_step_adamw(&x, &y, batch, seq_len, lr, 0.01);
            }
            backend::sync();
            id_v.push(a5.eval_acc(&model, 64, 0.50, 9101 + si as u64));
            b4_v.push(a5.eval_acc(&model, 256, 0.85, 9201 + si as u64));
            d2_v.push(a5.eval_acc(&model, 128, 0.50, 9301 + si as u64));

            // Measure Layer-0 attention map on held-out T=128 (2x-Deep) sequences!
            let mut rng_probe = Rng::new(99001 + sd);
            let (xp, _) = a5.sample_batch(16, 128, 0.50, &mut rng_probe);
            let stats = model.layer0_attn_telemetry(&xp, 16, 128);
            h0_bos.push(stats[0].0 * 100.0);
            h1_bos.push(stats[1].0 * 100.0);
            let mb = stats[0].0.max(stats[1].0) * 100.0;
            let me = stats[0].2.min(stats[1].2);
            let ml = if stats[0].0 >= stats[1].0 {
                stats[0].1
            } else {
                stats[1].1
            } * 100.0;
            max_bos_v.push(mb);
            min_ent_v.push(me);
            loc5_v.push(ml);
        }

        let (idm, ids) = mean_std(&id_v);
        let (b4m, b4s) = mean_std(&b4_v);
        let (d2m, d2s) = mean_std(&d2_v);
        let (mbm, mbs) = mean_std(&max_bos_v);
        let (h0m, _) = mean_std(&h0_bos);
        let (h1m, _) = mean_std(&h1_bos);
        let (mem, _) = mean_std(&min_ent_v);
        let (mlm, _) = mean_std(&loc5_v);
        println!(
            "  {} | ID: {:5.1}+-{:4.1}% | 4x-Boil: {:5.1}+-{:4.1}% | 2x-Deep: {:5.1}+-{:4.1}% | SinkHead BOS A_{{t,0}}: {:5.1}+-{:4.1}% (H0={:4.1}%, H1={:4.1}%, Loc5={:4.1}%, H_norm={:.3})",
            label, idm, ids, b4m, b4s, d2m, d2s, mbm, mbs, h0m, h1m, mlm, mem
        );
    }
}

pub fn run_r4_10m_vorope_and_wallclock() {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let en_tr = load_slice(&format!("{}/.hyph/data/train.bin", home), 24 * 1024 * 1024);
    let en_va = load_slice(&format!("{}/.hyph/data/val.bin", home), 512 * 1024);
    let ja_all = load_slice("data/flagship/ja_train.utf8", 24 * 1024 * 1024);
    let cd_all = load_slice("data/flagship/code_train.utf8", 24 * 1024 * 1024);
    if en_tr.is_empty() || ja_all.len() < 512 * 1024 || cd_all.len() < 512 * 1024 {
        println!("  [SKIP] Suite R4-2 requires EN/JA/Code corpora.");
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
    println!(
        "  SUITE R4-2A: 10.82M 1-TILE 800-STEP VO-RoPE, YaRN & SPIN-VO-RoPE CONTROLS (3 SEEDS)"
    );
    println!("==========================================================================================");

    let iso_step_configs: [(&str, Rev2Mode, bool, bool); 3] = [
        (
            "1. Standard RoPE + NorMuon (800 st)          ",
            Rev2Mode::StandardRope,
            false,
            true,
        ),
        (
            "2. VO-RoPE / RoVE + NorMuon (800 st)         ",
            Rev2Mode::VoRopeFixed,
            false,
            true,
        ),
        (
            "3. Spin-VO-RoPE (Coupled, Muon W_om, 800 st) ",
            Rev2Mode::SpinVoRopeCoupled,
            true,
            true,
        ),
    ];

    let mut kbs_by_cfg = [0.0f32; 3];
    let mut secs_by_cfg = [0.0f32; 3];

    for (ci, &(label, mode, spec_conn, eval_yarn)) in iso_step_configs.iter().enumerate() {
        let mut s_id = Vec::new();
        let mut s_8x = Vec::new();
        let mut s_yarn = Vec::new();
        let mut kbs_v = Vec::new();
        let mut secs_v = Vec::new();
        let mut norm_v = Vec::new();
        let n_st = 800usize;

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
            for st in 1..=n_st {
                let frac = (st - 1) as f32 / n_st as f32;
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
            }
            backend::sync();
            let secs = t0.elapsed().as_secs_f64().max(1e-6);
            secs_v.push(secs as f32);
            kbs_v.push(((n_st * tile_bytes) as f64 / 1024.0 / secs) as f32);

            s_id.push(eval_all3(&model, 256, 16));
            s_8x.push(eval_all3(&model, 2048, 4));
            if eval_yarn {
                model.set_yarn_eval(Some((8.0, 256)));
                s_yarn.push(eval_all3(&model, 2048, 4));
                model.set_yarn_eval(None);
            }
            norm_v.push(model.avg_w_omega_frob());
        }

        let (mid, sid) = mean_std(&s_id);
        let (m8, s8) = mean_std(&s_8x);
        let (kbs, _) = mean_std(&kbs_v);
        let (sec, _) = mean_std(&secs_v);
        let (nf, _) = mean_std(&norm_v);
        kbs_by_cfg[ci] = kbs;
        secs_by_cfg[ci] = sec;
        let yarn_str = if eval_yarn {
            let (my, sy) = mean_std(&s_yarn);
            format!(" | YaRN@2048: {:.4}+-{:.4} | ||W_om||={:.3}", my, sy, nf)
        } else {
            format!(" | ||W_om||={:.3}", nf)
        };
        println!(
            "  {} | {:5.1} KB/s ({:4.1}s) | @256: {:.4}+-{:.4} | 8x@2048: {:.4}+-{:.4}{}",
            label, kbs, sec, mid, sid, m8, s8, yarn_str
        );
    }

    let rope_iso_st =
        ((800.0 * (kbs_by_cfg[0] / kbs_by_cfg[2].max(1.0))).round() as usize).max(800);
    let vorope_iso_st =
        ((800.0 * (kbs_by_cfg[1] / kbs_by_cfg[2].max(1.0))).round() as usize).max(800);

    println!("\n==========================================================================================");
    println!(
        "  SUITE R4-2B: 10.82M EQUAL WALL-CLOCK TIME ARENA (3 SEEDS, TARGET = {:.1}s OF 800st SPIN-VO)",
        secs_by_cfg[2]
    );
    println!(
        "  Budgets: Standard RoPE -> {} steps | VO-RoPE / RoVE -> {} steps",
        rope_iso_st, vorope_iso_st
    );
    println!("==========================================================================================");

    for &(label, mode, n_st, eval_yarn) in &[
        (
            "4. Standard RoPE + NorMuon (Iso-Time vs Spin-VO)",
            Rev2Mode::StandardRope,
            rope_iso_st,
            true,
        ),
        (
            "5. VO-RoPE / RoVE + NorMuon (Iso-Time vs Spin-VO)",
            Rev2Mode::VoRopeFixed,
            vorope_iso_st,
            true,
        ),
    ] {
        let mut s_id = Vec::new();
        let mut s_8x = Vec::new();
        let mut s_yarn = Vec::new();
        let mut secs_v = Vec::new();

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
            for st in 1..=n_st {
                let frac = (st - 1) as f32 / n_st as f32;
                let cur_lr = if frac < 0.08 {
                    base_lr * (frac / 0.08).max(0.1)
                } else {
                    let p = (frac - 0.08) / 0.92;
                    base_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let (tx, ty) = sample_utf8_batch(&train_corpora, tile_batch, seq_len, &mut rng_s);
                let _ = model.train_step_spectral(
                    &tx, &ty, tile_batch, seq_len, cur_lr, wd, false, false, 1.0,
                );
            }
            backend::sync();
            secs_v.push(t0.elapsed().as_secs_f32());
            s_id.push(eval_all3(&model, 256, 16));
            s_8x.push(eval_all3(&model, 2048, 4));
            if eval_yarn {
                model.set_yarn_eval(Some((8.0, 256)));
                s_yarn.push(eval_all3(&model, 2048, 4));
                model.set_yarn_eval(None);
            }
        }
        let (mid, sid) = mean_std(&s_id);
        let (m8, s8) = mean_std(&s_8x);
        let (sec, _) = mean_std(&secs_v);
        let yarn_str = if eval_yarn {
            let (my, sy) = mean_std(&s_yarn);
            format!(" | YaRN@2048: {:.4}+-{:.4}", my, sy)
        } else {
            String::new()
        };
        println!(
            "  {} | {:4} st ({:4.1}s) | @256: {:.4}+-{:.4} | 8x@2048: {:.4}+-{:.4}{}",
            label, n_st, sec, mid, sid, m8, s8, yarn_str
        );
    }
}
