#[allow(unused_imports)]
use super::*;

// =============================================================================
// Round-4 Peer-Review Suite (Rev-5):
//   Gate 8: Exact Unitarity of Coupled VO-RoPE + Zero-Shot YaRN (m_scale cancellation on V->O)
//   R5-1: Spin-MES-KV with 3b' (Abelian VO readout) & 4c (Shared-Frame Spin-VO, +1/H p-rotor value readout O_T)
//   R5-2: 20-Seed Independent A_5 Audit (1L & 2L Spin-VO-RoPE vs Spin-Gauge Coupled) + Exact Two-Sided Fisher Test
//   R5-3: Spin-VO-RoPE + Zero-Shot YaRN & VO-RoPE + Zero-Shot YaRN at 3.54M & 10.82M (Iso-Step & Idle Iso-Time)
//   R5-4: 2x2 Scale x Optimizer Diagnosis of VO-RoPE Unscaled 8x Reversal (3.54M vs 10.82M x AdamW vs NorMuon)
// =============================================================================

pub(crate) fn ln_fact(n: usize) -> f64 {
    (1..=n).map(|i| (i as f64).ln()).sum()
}

pub(crate) fn ln_choose(n: usize, k: usize) -> f64 {
    if k > n {
        return f64::NEG_INFINITY;
    }
    ln_fact(n) - ln_fact(k) - ln_fact(n - k)
}

pub(crate) fn fisher_exact_two_sided(a: usize, b: usize, c: usize, d: usize) -> f64 {
    let r1 = a + b;
    let r2 = c + d;
    let c1 = a + c;
    let n = r1 + r2;
    let denom = ln_choose(n, c1);
    let p_obs = (ln_choose(r1, a) + ln_choose(r2, c) - denom).exp();
    let x_min = c1.saturating_sub(r2);
    let x_max = r1.min(c1);
    let mut p_sum = 0.0f64;
    for x in x_min..=x_max {
        let px = (ln_choose(r1, x) + ln_choose(r2, c1 - x) - denom).exp();
        if px <= p_obs + 1e-12 {
            p_sum += px;
        }
    }
    p_sum.min(1.0)
}

pub(crate) fn quantiles_sorted(vals: &[f32]) -> (f32, f32, f32, f32, f32) {
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    if n == 0 {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let interp = |q: f32| -> f32 {
        let pos = q * ((n - 1) as f32);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let f = pos - (lo as f32);
        s[lo] * (1.0 - f) + s[hi] * f
    };
    (s[0], interp(0.25), interp(0.50), interp(0.75), s[n - 1])
}

pub fn verify_r5_gate8_voyarn_unitarity() {
    println!("\n==========================================================================================");
    println!(
        "  REV5 GATE 8: EXACT UNITARITY OF VO-RoPE + ZERO-SHOT YaRN (V -> O INVERSE PULLBACK)"
    );
    println!("==========================================================================================");
    let (b, t, h, hd) = (2usize, 2048usize, 6usize, 64usize);
    let mut rng = Rng::new(20261215);
    let v_in_vec = rng.normal_buf(b * t * h * hd, 1.0).to_vec();
    let mut vr = Buf::from_slice(&v_in_vec);
    let mut dummy = Buf::uninit(vr.len());
    let scale = 8.0f32;
    let orig_max = 256usize;
    backend::rope_qk_yarn_inplace_batched(
        &mut vr, &mut dummy, b, t, h, hd, 0, 2000.0, scale, orig_max,
    );
    backend::rope_qk_yarn_backward_inplace_batched(
        &mut vr, &mut dummy, b, t, h, hd, 0, 2000.0, scale, orig_max,
    );
    let m_sc = 0.1f32 * scale.ln() + 1.0f32;
    let v_rec = backend::axpy(&Buf::zeros(vr.len()), &vr, 1.0f32 / (m_sc * m_sc)).to_vec();
    let diff = max_abs_diff(&v_in_vec, &v_rec);
    println!(
        "  [Gate 8] VO-RoPE + YaRN (scale=8x, T=2048) V -> O^-1 Unitarity : max|R^T R v - v| = {:.3e} (PASS < 1e-5)",
        diff
    );
    assert!(
        diff < 1e-5,
        "Gate 8 failed: VO-RoPE + YaRN V->O is not unitary!"
    );
}

pub fn run_r5_1_meskv_spinvo_value_readout() {
    println!("\n==========================================================================================");
    println!(
        "  SUITE R5-1: SPIN-MES-KV 9-ROW AUDIT WITH SHARED-FRAME SPIN-VO (+1/H, VALUE READOUT O_T)"
    );
    println!("  Tests Reviewer Point 1: Does V->O p-rotor snapshot (+1/H) recover 100% evicted holonomy?");
    println!("==========================================================================================");

    let hd = 16usize;
    let b4 = hd / 4;
    let seq_len = 128usize;
    let cap = 7usize;
    let tau_match = 0.80f32;
    let ema_alpha = 0.50f32;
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
    // Fixed 1D scalar linear readout vector u_read for post-attention O_T (fair 1D scalar parity with score readout!)
    let w_read_raw = rng.normal_buf(hd, 1.0).to_vec();
    let w_read_n = w_read_raw.iter().map(|x| x * x).sum::<f32>().sqrt();
    let w_read: Vec<f32> = w_read_raw.iter().map(|x| x / w_read_n).collect();

    let arch_names = [
        "1.  Standard RoPE + MES-KV (0B, match K_rope)              ",
        "2.  Pure-NoPE + MES-KV (0B, match K_sem)                   ",
        "3a. Proper-Time U(1) + MES-KV (0B, match K_u1)             ",
        "3b. Shared-Frame + Proper-Time U(1) (+1/H, ω=0, score)     ",
        "3b' Shared-Frame + Proper-Time VO (+1/H, ω=0, val O_T)     ",
        "4a. Spin-MES-KV (0B Pure Origin: match K_spin)             ",
        "4a' Spin-MES-KV (+1/H K_sem match, merge rotated V_spin)   ",
        "4b. Spin-MES-KV (+2/H Dual-Rotor q_m,p_m, score readout)   ",
        "4c. Shared-Frame Spin-VO (+1/H p_m + t_m, value readout O_T)",
    ];
    const NA: usize = 9;
    let mut merge_hits_sum = [0usize; NA];
    let mut merge_opps_sum = [0usize; NA];
    let mut e0_retained_sum = [0usize; NA];
    let mut e1_val_norm_sum = [0.0f64; NA];
    let mut e1_val_cnt = [0usize; NA];
    let mut surv_pair_ok = [0usize; NA];
    let mut evict_2way_ok = [0usize; NA];
    let mut evict_6way_ok = [0usize; NA];
    let mut surv_pair_4c_notm_ok = 0usize;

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
        ents[2] = 0;
        for t in 3..seq_len {
            if t == 10 || t == 12 || t == 96 {
                ents[t] = 1;
            } else if t == 14 || t == 16 || t == 112 {
                ents[t] = 2;
            } else if t == t_a {
                ents[t] = 6;
            } else if t == t_b {
                ents[t] = 7;
            } else if t == 104 {
                ents[t] = 8;
            } else {
                ents[t] = 3 + (rng.next_u64() as usize % 3);
            }
        }

        let mut q_sem = vec![0.0f32; 3 * seq_len * hd];
        let mut k_sem = vec![0.0f32; 3 * seq_len * hd];
        let mut v_sem = vec![0.0f32; 3 * seq_len * hd];
        let mut om = vec![0.0f32; 3 * seq_len * b4 * 8];

        // s=0: baseline (X@t_a, Y@t_b, E1@96, E2@112)
        // s=1: ONLY evicted operators swapped (Y@t_a, X@t_b; E1@96, E2@112 unchanged!) -> pure Evict-2W
        // s=2: ONLY surviving pair swapped (X@t_a, Y@t_b unchanged; E2@96, E1@112!) -> pure SurvPair
        for s in 0..3 {
            for t in 0..seq_len {
                let e = if s == 1 && t == t_a {
                    7
                } else if s == 1 && t == t_b {
                    6
                } else if s == 2 && t == 96 {
                    2
                } else if s == 2 && t == 112 {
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
                        om[base] = 1.0;
                        om[base + 1] = 1.0;
                    } else if e >= 1 && e <= 5 {
                        om[base] = -6.0;
                        om[base + 1] = -6.0;
                    } else if e == 6 {
                        om[base] = 1.0;
                        om[base + 1] = 1.0;
                        om[base + 3] = 1.5;
                    } else if e == 7 {
                        om[base] = 1.0;
                        om[base + 1] = 1.0;
                        om[base + 4] = 1.5;
                    }
                }
            }
        }

        let mut q_std = Buf::from_slice(&q_sem);
        let mut k_std = Buf::from_slice(&k_sem);
        backend::rope_qk_inplace_batched(&mut q_std, &mut k_std, 3, seq_len, 1, hd, 0, 1000.0);
        let (q_std_v, k_std_v) = (q_std.to_vec(), k_std.to_vec());

        // Proper-Time VO-RoPE (omega = 0, mode = 2)
        let (q_ab_b, k_ab_b, v_ab_b, tape_abvo) = backend::spin_qkv_fwd_mode(
            &Buf::from_slice(&q_sem),
            &Buf::from_slice(&k_sem),
            &Buf::from_slice(&v_sem),
            &Buf::from_slice(&om),
            None,
            None,
            3,
            seq_len,
            1,
            1,
            hd,
            1000.0,
            2,
            0.0,
            2,
        );
        let (q_ab_v, k_ab_v, v_ab_v) = (q_ab_b.to_vec(), k_ab_b.to_vec(), v_ab_b.to_vec());

        // Full Spin-Gauge Coupled (QKVO, mode = 1)
        let (q_sp_b, k_sp_b, v_sp_b, _) = backend::spin_qkv_fwd_mode(
            &Buf::from_slice(&q_sem),
            &Buf::from_slice(&k_sem),
            &Buf::from_slice(&v_sem),
            &Buf::from_slice(&om),
            None,
            None,
            3,
            seq_len,
            1,
            1,
            hd,
            1000.0,
            2,
            1.0,
            1,
        );
        let (q_sp_v, k_sp_v, v_sp_v) = (q_sp_b.to_vec(), k_sp_b.to_vec(), v_sp_b.to_vec());

        // Spin-VO-RoPE Coupled (Fixed Standard RoPE on QK + Coupled Spin(4) ONLY on V->O, mode = 3)
        let (_, _, v_vo_b, tape_vo) = backend::spin_qkv_fwd_mode(
            &Buf::from_slice(&q_sem),
            &Buf::from_slice(&k_sem),
            &Buf::from_slice(&v_sem),
            &Buf::from_slice(&om),
            None,
            None,
            3,
            seq_len,
            1,
            1,
            hd,
            1000.0,
            2,
            1.0,
            3,
        );
        let v_vo_v = v_vo_b.to_vec();

        let mut q_e12_sem = vec![0.0f32; 3 * seq_len * hd];
        for s in 0..3 {
            for t in 0..seq_len {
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
            3,
            seq_len,
            1,
            hd,
            0,
            1000.0,
        );
        let q_e12_std_v = q_e12_std.to_vec();
        let (q_e12_ab, _, _, _) = backend::spin_qkv_fwd_mode(
            &Buf::from_slice(&q_e12_sem),
            &Buf::from_slice(&k_sem),
            &Buf::from_slice(&v_sem),
            &Buf::from_slice(&om),
            None,
            None,
            3,
            seq_len,
            1,
            1,
            hd,
            1000.0,
            2,
            0.0,
            2,
        );
        let q_e12_ab_v = q_e12_ab.to_vec();
        let (q_e12_sp, _, _, _) = backend::spin_qkv_fwd_mode(
            &Buf::from_slice(&q_e12_sem),
            &Buf::from_slice(&k_sem),
            &Buf::from_slice(&v_sem),
            &Buf::from_slice(&om),
            None,
            None,
            3,
            seq_len,
            1,
            1,
            hd,
            1000.0,
            2,
            1.0,
            1,
        );
        let q_e12_sp_v = q_e12_sp.to_vec();

        for arch in 0..NA {
            let mut readout_evict = [0.0f32; 3];
            let mut readout_surv_diff = [0.0f32; 3];
            let mut readout_surv_notm = [0.0f32; 3];
            let mut both_surv = true;
            // For value-readout variants (4 = 3b', 8 = 4c), buffer [3, seq_len, hd] for CUDA spin_o_pullback_fwd
            let mut oa_streams = vec![0.0f32; 3 * seq_len * hd];

            for s in 0..3 {
                // Slot: (entity_id, match_key, readout_key, stored_val, last_t, hit_count, p_rotated_val)
                let mut bank: Vec<(usize, Vec<f32>, Vec<f32>, Vec<f32>, usize, usize, Vec<f32>)> =
                    Vec::with_capacity(cap);
                let mut seen_ent = [false; 9];
                let mut merge_hits = 0usize;
                let mut merge_opps = 0usize;

                for t in 0..seq_len {
                    let off = (s * seq_len + t) * hd;
                    let e = if s == 1 && t == t_a {
                        7
                    } else if s == 1 && t == t_b {
                        6
                    } else if s == 2 && t == 96 {
                        2
                    } else if s == 2 && t == 112 {
                        1
                    } else {
                        ents[t]
                    };
                    if seen_ent[e] {
                        merge_opps += 1;
                    }
                    seen_ent[e] = true;

                    let (m_key, f_key, s_val, p_val, refresh_frame) = match arch {
                        0 => (
                            k_std_v[off..off + hd].to_vec(),
                            k_std_v[off..off + hd].to_vec(),
                            v_sem[off..off + hd].to_vec(),
                            v_sem[off..off + hd].to_vec(),
                            false,
                        ),
                        1 => (
                            k_sem[off..off + hd].to_vec(),
                            k_sem[off..off + hd].to_vec(),
                            v_sem[off..off + hd].to_vec(),
                            v_sem[off..off + hd].to_vec(),
                            false,
                        ),
                        2 => (
                            k_ab_v[off..off + hd].to_vec(),
                            k_ab_v[off..off + hd].to_vec(),
                            v_ab_v[off..off + hd].to_vec(),
                            v_ab_v[off..off + hd].to_vec(),
                            false,
                        ),
                        3 => (
                            k_sem[off..off + hd].to_vec(),
                            k_ab_v[off..off + hd].to_vec(),
                            v_sem[off..off + hd].to_vec(),
                            v_ab_v[off..off + hd].to_vec(),
                            true,
                        ),
                        4 => (
                            k_sem[off..off + hd].to_vec(),
                            k_ab_v[off..off + hd].to_vec(),
                            v_sem[off..off + hd].to_vec(),
                            v_ab_v[off..off + hd].to_vec(),
                            true,
                        ),
                        5 => (
                            k_sp_v[off..off + hd].to_vec(),
                            k_sp_v[off..off + hd].to_vec(),
                            v_sp_v[off..off + hd].to_vec(),
                            v_sp_v[off..off + hd].to_vec(),
                            false,
                        ),
                        6 => (
                            k_sem[off..off + hd].to_vec(),
                            k_sp_v[off..off + hd].to_vec(),
                            v_sp_v[off..off + hd].to_vec(),
                            v_sp_v[off..off + hd].to_vec(),
                            true,
                        ),
                        7 => (
                            k_sem[off..off + hd].to_vec(),
                            k_sp_v[off..off + hd].to_vec(),
                            v_sem[off..off + hd].to_vec(),
                            v_sp_v[off..off + hd].to_vec(),
                            true,
                        ),
                        _ => (
                            k_sem[off..off + hd].to_vec(),
                            k_std_v[off..off + hd].to_vec(),
                            v_sem[off..off + hd].to_vec(),
                            v_vo_v[off..off + hd].to_vec(),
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
                            bank[idx].6 = p_val;
                        } else {
                            bank[idx].2 = bank[idx].1.clone();
                            bank[idx].6 = bank[idx].3.clone();
                        }
                        bank[idx].4 = t;
                        bank[idx].5 += 1;
                    } else {
                        let item = (e, m_key, f_key, s_val, t, 1usize, p_val);
                        if bank.len() < cap {
                            bank.push(item);
                        } else {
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

                if matches!(arch, 1 | 3 | 4 | 6 | 7 | 8) {
                    assert!(!bank.iter().any(|sl| sl.0 == 6 || sl.0 == 7));
                }

                if s == 0 {
                    merge_hits_sum[arch] += merge_hits;
                    merge_opps_sum[arch] += merge_opps;
                    if bank.iter().any(|sl| sl.0 == 0) {
                        e0_retained_sum[arch] += 1;
                    }
                    if let Some(e1_sl) = bank.iter().find(|sl| sl.0 == 1) {
                        let v_norm = e1_sl.3.iter().map(|x| x * x).sum::<f32>().sqrt().min(1.0);
                        e1_val_norm_sum[arch] += v_norm as f64;
                        e1_val_cnt[arch] += 1;
                    }
                }

                let q_off = (s * seq_len + (seq_len - 1)) * hd;
                if matches!(arch, 4 | 8) {
                    // Full Softmax Attention over surviving 7-slot KV bank using canonical semantic query q_probe -> E0,
                    // transporting slot values P_{t_m} V_{sem, m}, followed by inverse pullback P_{T-1}^T!
                    let inv_temp = (hd as f32).sqrt(); // sharp standard scaled dot-product (unit vectors * sqrt(d_h) = 4.0)
                    let mut logits = Vec::with_capacity(bank.len());
                    let mut max_l = f32::NEG_INFINITY;
                    for sl in &bank {
                        let dot: f32 = (0..hd).map(|d| q_probe[d] * sl.1[d]).sum();
                        let l = dot * inv_temp;
                        if l > max_l {
                            max_l = l;
                        }
                        logits.push(l);
                    }
                    let mut denom = 0.0f32;
                    for l in &mut logits {
                        *l = (*l - max_l).exp();
                        denom += *l;
                    }
                    let out_slice = &mut oa_streams[q_off..q_off + hd];
                    for (mi, sl) in bank.iter().enumerate() {
                        let w = logits[mi] / denom;
                        for d in 0..hd {
                            out_slice[d] += w * sl.6[d];
                        }
                    }
                    // Surviving-slot pair order:
                    if let (Some(s1), Some(s2)) = (
                        bank.iter().find(|sl| sl.0 == 1),
                        bank.iter().find(|sl| sl.0 == 2),
                    ) {
                        if arch == 4 {
                            let sc1: f32 = (0..hd).map(|d| q_e12_ab_v[q_off + d] * s1.2[d]).sum();
                            let sc2: f32 = (0..hd).map(|d| q_e12_ab_v[q_off + d] * s2.2[d]).sum();
                            readout_surv_diff[s] = sc1 - sc2;
                        } else {
                            // 4c with Spin-VO's fixed Standard RoPE key snapshot R_{t_m}^{RoPE} K_{sem, m}
                            let sc1: f32 = (0..hd).map(|d| q_e12_std_v[q_off + d] * s1.2[d]).sum();
                            let sc2: f32 = (0..hd).map(|d| q_e12_std_v[q_off + d] * s2.2[d]).sum();
                            readout_surv_diff[s] = sc1 - sc2;
                            // Also check 4c WITHOUT timestamp t_m (pure p-rotor value difference on E1 vs E2)
                            let vdiff: f32 = (0..hd).map(|d| w_read[d] * (s1.6[d] - s2.6[d])).sum();
                            readout_surv_notm[s] = vdiff;
                        }
                    } else {
                        both_surv = false;
                    }
                } else {
                    let (q_end, q_e12_end) = match arch {
                        0 => (&q_std_v[q_off..q_off + hd], &q_e12_std_v[q_off..q_off + hd]),
                        1 => (&q_sem[q_off..q_off + hd], &q_e12_sem[q_off..q_off + hd]),
                        2 | 3 => (&q_ab_v[q_off..q_off + hd], &q_e12_ab_v[q_off..q_off + hd]),
                        _ => (&q_sp_v[q_off..q_off + hd], &q_e12_sp_v[q_off..q_off + hd]),
                    };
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
            }

            if matches!(arch, 4 | 8) {
                let tape_ref = if arch == 4 { &tape_abvo } else { &tape_vo };
                let pulled = backend::spin_o_pullback_fwd(
                    &Buf::from_slice(&oa_streams),
                    tape_ref,
                    3,
                    seq_len,
                    1,
                    hd,
                )
                .to_vec();
                for s in 0..3 {
                    let q_off = (s * seq_len + (seq_len - 1)) * hd;
                    readout_evict[s] = (0..hd).map(|d| w_read[d] * pulled[q_off + d]).sum();
                }
            }

            // Pure Evict-2W: s=0 vs s=1 (ONLY X@t_a <-> Y@t_b swapped; surviving slots identical!)
            if (readout_evict[0] - readout_evict[1]).abs() > 1e-3 {
                evict_2way_ok[arch] += 1;
            }
            // Pure SurvPair: s=0 vs s=2 (ONLY E1@96 <-> E2@112 swapped; evicted ops identical!)
            if both_surv && (readout_surv_diff[0] - readout_surv_diff[2]).abs() > 1e-3 {
                surv_pair_ok[arch] += 1;
            }
            if arch == 8 && both_surv && (readout_surv_notm[0] - readout_surv_notm[2]).abs() > 1e-3
            {
                surv_pair_4c_notm_ok += 1;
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
        let (q6_ab, k6_ab, v6_ab, tape6_ab) = backend::spin_qkv_fwd_mode(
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
            2,
        );
        let (q6_ab_v, k6_ab_v, v6_ab_v) = (q6_ab.to_vec(), k6_ab.to_vec(), v6_ab.to_vec());
        let (q6_sp, k6_sp, _, _) = backend::spin_qkv_fwd_mode(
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
            1,
        );
        let (q6_sp_v, k6_sp_v) = (q6_sp.to_vec(), k6_sp.to_vec());
        let (_, _, v6_vo, tape6_vo) = backend::spin_qkv_fwd_mode(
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
            3,
        );
        let v6_vo_v = v6_vo.to_vec();

        // Prepare pulled-back O_{T-1} when attending to slot E0 (snapshot at t=1) for 3b' (arch 4) and 4c (arch 8)
        let mut oa6_ab = vec![0.0f32; 6 * seq_len * hd];
        let mut oa6_vo = vec![0.0f32; 6 * seq_len * hd];
        for p_idx in 0..6 {
            let snap_off = (p_idx * seq_len + 1) * hd;
            let end_off = (p_idx * seq_len + (seq_len - 1)) * hd;
            oa6_ab[end_off..end_off + hd].copy_from_slice(&v6_ab_v[snap_off..snap_off + hd]);
            oa6_vo[end_off..end_off + hd].copy_from_slice(&v6_vo_v[snap_off..snap_off + hd]);
        }
        let pulled6_ab =
            backend::spin_o_pullback_fwd(&Buf::from_slice(&oa6_ab), &tape6_ab, 6, seq_len, 1, hd)
                .to_vec();
        let pulled6_vo =
            backend::spin_o_pullback_fwd(&Buf::from_slice(&oa6_vo), &tape6_vo, 6, seq_len, 1, hd)
                .to_vec();

        for arch in 1..NA {
            let mut scores = [0.0f32; 6];
            for p_idx in 0..6 {
                let k_off = (p_idx * seq_len + 1) * hd;
                let q_off = (p_idx * seq_len + (seq_len - 1)) * hd;
                scores[p_idx] = match arch {
                    1 => (0..hd).map(|d| q6[q_off + d] * k6[k_off + d]).sum(),
                    2 | 3 => (0..hd)
                        .map(|d| q6_ab_v[q_off + d] * k6_ab_v[k_off + d])
                        .sum(),
                    4 => (0..hd).map(|d| w_read[d] * pulled6_ab[q_off + d]).sum(),
                    8 => (0..hd).map(|d| w_read[d] * pulled6_vo[q_off + d]).sum(),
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

    for arch in 0..NA {
        let m_rate = 100.0 * (merge_hits_sum[arch] as f64) / (merge_opps_sum[arch].max(1) as f64);
        let ret = 100.0 * (e0_retained_sum[arch] as f64) / (n_trials as f64);
        let v_norm = if e1_val_cnt[arch] > 0 {
            e1_val_norm_sum[arch] / (e1_val_cnt[arch] as f64)
        } else {
            1.0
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
            "  {} | Merge:{:5.1}% | ||V||:{:.3} | E0-Ret:{:5.1}% | SurvPair:{:5.1}% | Evict-2W:{:5.1}% | Evict-6W:{:5.1}%",
            arch_names[arch], m_rate, v_norm, ret, surv_ord, evict2, evict6
        );
    }
    let surv_notm = 50.0 + 50.0 * ((surv_pair_4c_notm_ok as f64) / (n_trials as f64));
    println!(
        "  [Note on 4c SurvPair without scalar index t_m under pure omega=0 tick]: {:.1}% (vs 100.0% with 4B scalar t_m for fixed Standard RoPE QK)",
        surv_notm
    );
}

pub fn run_r5_2_a5_20seed_fisher_audit() {
    let a5 = FinitePermGroup::a5();
    let (dim, heads, base_ffn) = (128usize, 2usize, 384usize);
    let (batch, seq_len) = (32usize, 64usize);
    let n_seeds = 20usize;

    println!("\n==========================================================================================");
    println!("  SUITE R5-2: 20-SEED INDEPENDENT A_5 CONVERGENCE & FISHER EXACT TEST AUDIT");
    println!(
        "  Tests Reviewer Point 2 (N=20 independent seeds per cell, threshold >= 95% ID accuracy)"
    );
    println!("==========================================================================================");

    let configs: [(&str, usize, Rev2Mode, usize); 4] = [
        (
            "1L Spin-Gauge Coupled (2,400 st)",
            1,
            Rev2Mode::SpinGaugeCoupled,
            2400,
        ),
        (
            "1L Spin-VO-RoPE       (2,400 st)",
            1,
            Rev2Mode::SpinVoRopeCoupled,
            2400,
        ),
        (
            "2L Spin-Gauge Coupled (2,200 st)",
            2,
            Rev2Mode::SpinGaugeCoupled,
            2200,
        ),
        (
            "2L Spin-VO-RoPE       (2,200 st)",
            2,
            Rev2Mode::SpinVoRopeCoupled,
            2200,
        ),
    ];

    let mut succ_counts = [0usize; 4];

    for (ci, &(label, n_lay, mode, steps)) in configs.iter().enumerate() {
        let mut id_v = Vec::with_capacity(n_seeds);
        let mut b4_v = Vec::with_capacity(n_seeds);
        let mut d2_v = Vec::with_capacity(n_seeds);
        let mut bos_conv = Vec::new();
        let mut bos_fail = Vec::new();
        let mut ent_conv = Vec::new();
        let mut ent_fail = Vec::new();

        for si in 0..n_seeds {
            let sd = si as u64;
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
                800_000 + sd * 137,
            );
            let mut rng = Rng::new(900_000 + sd * 1009 + 17);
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
            let id_acc = a5.eval_acc(&model, 64, 0.50, 91_000 + sd);
            let b4_acc = a5.eval_acc(&model, 256, 0.85, 92_000 + sd);
            let d2_acc = a5.eval_acc(&model, 128, 0.50, 93_000 + sd);
            id_v.push(id_acc);
            b4_v.push(b4_acc);
            d2_v.push(d2_acc);

            let mut rng_probe = Rng::new(99_000 + sd);
            let (xp, _) = a5.sample_batch(16, 128, 0.50, &mut rng_probe);
            let stats = model.layer0_attn_telemetry(&xp, 16, 128);
            let mb = stats[0].0.max(stats[1].0) * 100.0;
            let me = stats[0].2.min(stats[1].2);
            if id_acc >= 95.0 {
                bos_conv.push(mb);
                ent_conv.push(me);
            } else {
                bos_fail.push(mb);
                ent_fail.push(me);
            }
        }

        let k95 = id_v.iter().filter(|&&v| v >= 95.0).count();
        let k90 = id_v.iter().filter(|&&v| v >= 90.0).count();
        let k99 = id_v.iter().filter(|&&v| v >= 99.0).count();
        succ_counts[ci] = k95;

        let (id_min, id_q25, id_med, id_q75, id_max) = quantiles_sorted(&id_v);
        let (d2_min, d2_q25, d2_med, d2_q75, d2_max) = quantiles_sorted(&d2_v);
        let (_, b4_q25, b4_med, b4_q75, _) = quantiles_sorted(&b4_v);
        let (bc_m, bc_s) = mean_std(&bos_conv);
        let (bf_m, bf_s) = mean_std(&bos_fail);
        let (ec_m, _) = mean_std(&ent_conv);
        let (ef_m, _) = mean_std(&ent_fail);

        let mut sorted_id = id_v.clone();
        sorted_id.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let per_seed_str: Vec<String> = sorted_id.iter().map(|v| format!("{:.1}", v)).collect();

        println!(
            "  {} | Succ(>=95%): {:2}/20 (>=99%:{:2}, >=90%:{:2}) | ID Med[IQR]: {:5.1}% [{:4.1}-{:5.1}%] (min-max {:4.1}-{:5.1}%) | 2x-Deep Med[IQR]: {:5.1}% [{:4.1}-{:5.1}%] (min-max {:4.1}-{:5.1}%) | 4x-Boil Med[IQR]: {:5.1}% [{:4.1}-{:5.1}%]",
            label, k95, k99, k90, id_med, id_q25, id_q75, id_min, id_max, d2_med, d2_q25, d2_q75, d2_min, d2_max, b4_med, b4_q25, b4_q75
        );
        println!(
            "    -> Sorted 20-Seed ID Acc (%): [{}]",
            per_seed_str.join(", ")
        );
        println!(
            "    -> BOS Sink A_{{t,0}} Stratified: Converged(n={:2}) = {:5.1}+-{:4.1}% (H_norm={:.3}) | Stalled(n={:2}) = {:5.1}+-{:4.1}% (H_norm={:.3})",
            bos_conv.len(), bc_m, bc_s, ec_m, bos_fail.len(), bf_m, bf_s, ef_m
        );
    }

    let p_1l = fisher_exact_two_sided(
        succ_counts[0],
        20 - succ_counts[0],
        succ_counts[1],
        20 - succ_counts[1],
    );
    let p_2l = fisher_exact_two_sided(
        succ_counts[2],
        20 - succ_counts[2],
        succ_counts[3],
        20 - succ_counts[3],
    );
    let p_pool = fisher_exact_two_sided(
        succ_counts[0] + succ_counts[2],
        40 - (succ_counts[0] + succ_counts[2]),
        succ_counts[1] + succ_counts[3],
        40 - (succ_counts[1] + succ_counts[3]),
    );
    println!(
        "  [Two-Sided Fisher Exact Test] 1L ({}/20 vs {}/20): p = {:.6} | 2L ({}/20 vs {}/20): p = {:.6} | Pooled ({}/40 vs {}/40): p = {:.6}",
        succ_counts[0], succ_counts[1], p_1l,
        succ_counts[2], succ_counts[3], p_2l,
        succ_counts[0] + succ_counts[2], succ_counts[1] + succ_counts[3], p_pool
    );
}
