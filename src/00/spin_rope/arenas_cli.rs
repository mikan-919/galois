#[allow(unused_imports)]
use super::*;

// =============================================================================
// 3. Part A: Non-Abelian S_3 State Tracking + 4x Boilerplate Noise Extrapolation
// =============================================================================

pub(crate) const S3_PERMS: [[u8; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

pub(crate) fn s3_mul(a: usize, b: usize) -> usize {
    let mut c = [0u8; 3];
    for i in 0..3 {
        c[i] = S3_PERMS[a][S3_PERMS[b][i] as usize];
    }
    S3_PERMS.iter().position(|p| *p == c).unwrap()
}

pub(crate) fn gen_s3_noise_batch(
    batch: usize,
    seq_len: usize,
    noise_prob: f32,
    rng: &mut Rng,
) -> (Vec<usize>, Vec<usize>) {
    let gens = [1usize, 2, 5];
    let mut x = Vec::with_capacity(batch * seq_len);
    let mut y = Vec::with_capacity(batch * seq_len);
    for _ in 0..batch {
        let mut state = 0usize;
        // Token 0 at t=0 is anchor BOS (id state = 0)
        x.push(4usize);
        y.push(0usize);
        for _ in 1..seq_len {
            let r = (rng.next_u64() % 10000) as f32 / 10000.0;
            let tok = if r < noise_prob {
                0usize // inert boilerplate / whitespace token
            } else {
                let g_idx = (rng.next_u64() % 3) as usize;
                state = s3_mul(state, gens[g_idx]);
                1 + g_idx
            };
            x.push(tok);
            y.push(state);
        }
    }
    (x, y)
}

pub(crate) fn eval_s3_acc(
    model: &SpinTransformer,
    seq_len: usize,
    noise_prob: f32,
    seed: u64,
) -> f32 {
    let mut rng = Rng::new(seed);
    let batch = 32usize;
    let mut correct = 0usize;
    let mut total = 0usize;
    let tail_start = seq_len / 2;
    for _ in 0..4 {
        let (x, y) = gen_s3_noise_batch(batch, seq_len, noise_prob, &mut rng);
        let logits = model.forward_logits(&x, batch, seq_len).to_vec();
        for b in 0..batch {
            for t in tail_start..seq_len {
                let row = b * seq_len + t;
                let mut best_c = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for c in 0..6 {
                    let v = logits[row * 6 + c];
                    if v > best_v {
                        best_v = v;
                        best_c = c;
                    }
                }
                if best_c == y[row] {
                    correct += 1;
                }
                total += 1;
            }
        }
    }
    100.0 * (correct as f32) / (total as f32)
}

pub(crate) fn run_part_a_s3_arena() {
    println!("\n==========================================================================================");
    println!(
        "  PART 2: NON-ABELIAN S_3 STATE TRACKING + 4x BOILERPLATE EXTRAPOLATION (FLASHATTENTION)"
    );
    println!("  Train: T=64 (50% boilerplate noise) | Zero-Shot Eval: T=256 (85% noise) & T=128 (2x deep)");
    println!("  (Random chance = 16.7%; Abelian parity ceiling on S_3 = 50.0% [A_3 coset only!])");
    println!("==========================================================================================");

    let modes = [
        PosMode::StandardRope,
        PosMode::ProperTimeAbelianU1,
        PosMode::SpinRopeQkOnly,
        PosMode::SpinNopeSo4,
        PosMode::SpinGaugeRopeFull,
    ];
    let (dim, heads, layers, base_ffn) = (128usize, 2usize, 2usize, 384usize);
    let steps = 700usize;
    let (batch, seq_len) = (32usize, 64usize);

    for mode in modes {
        backend::clear_pool();
        let mut model =
            SpinTransformer::new_iso(mode, 8, 6, dim, heads, layers, base_ffn, 1000.0, 777);
        let mut rng = Rng::new(2026);
        let t0 = Instant::now();
        for st in 0..steps {
            let frac = st as f32 / steps as f32;
            let lr = if frac < 0.08 {
                3.0e-3 * (frac / 0.08).max(0.1)
            } else {
                let p = (frac - 0.08) / 0.92;
                3.0e-3 * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let (x, y) = gen_s3_noise_batch(batch, seq_len, 0.50, &mut rng);
            let _ = model.train_step(&x, &y, batch, seq_len, lr, 0.01);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();

        let acc_id = eval_s3_acc(&model, 64, 0.50, 9001);
        let acc_noise_4x = eval_s3_acc(&model, 256, 0.85, 9002);
        let acc_deep_2x = eval_s3_acc(&model, 128, 0.50, 9003);

        println!(
            "  {} | {:5.2}M | {:4.1}s | ID(T=64): {:5.1}% | 4x-Boilerplate(T=256): {:5.1}% | 2x-Deep(T=128): {:5.1}%",
            mode.label(),
            model.param_count() as f64 / 1e6,
            secs,
            acc_id,
            acc_noise_4x,
            acc_deep_2x
        );
    }
}

// =============================================================================
// 4. Part B: Raw UTF-8 (EN + JA + Code) Iso-Param Equal-Step + 8x Extrapolation
// =============================================================================

pub(crate) fn load_slice(path: &str, max_bytes: usize) -> Vec<u8> {
    if let Ok(mut f) = File::open(path) {
        let mut buf = vec![0u8; max_bytes];
        let n = f.read(&mut buf).unwrap_or(0);
        buf.truncate(n);
        if buf.len() >= 32768 {
            return buf;
        }
    }
    Vec::new()
}

pub(crate) fn sample_utf8_batch(
    corpora: &[&[u8]; 3],
    batch: usize,
    seq_len: usize,
    rng: &mut Rng,
) -> (Vec<usize>, Vec<usize>) {
    let mut x = Vec::with_capacity(batch * seq_len);
    let mut y = Vec::with_capacity(batch * seq_len);
    for _ in 0..batch {
        let pick = (rng.next_u64() % 100) as usize;
        let dom = if pick < 34 {
            0
        } else if pick < 67 {
            1
        } else {
            2
        };
        let data = corpora[dom];
        let max_off = data.len() - seq_len - 2;
        let start = (rng.next_u64() as usize) % max_off;
        for i in 0..seq_len {
            x.push(data[start + i] as usize);
            y.push(data[start + i + 1] as usize);
        }
    }
    (x, y)
}

pub(crate) fn eval_byte_bpb(
    model: &SpinTransformer,
    corpus: &[u8],
    seq_len: usize,
    n_windows: usize,
) -> f32 {
    let batch = 2usize.min(n_windows);
    let rounds = (n_windows / batch).max(1);
    let stride = (corpus.len() - seq_len - 2) / (rounds * batch).max(1);
    let mut total_nats = 0.0f64;
    let mut total_toks = 0usize;
    for r in 0..rounds {
        let mut x = Vec::with_capacity(batch * seq_len);
        let mut y = Vec::with_capacity(batch * seq_len);
        for b in 0..batch {
            let start = (r * batch + b) * stride;
            for i in 0..seq_len {
                x.push(corpus[start + i] as usize);
                y.push(corpus[start + i + 1] as usize);
            }
        }
        let logits = model.forward_logits(&x, batch, seq_len);
        let (loss, _) = backend::cross_entropy(&logits, &y, batch * seq_len, 256);
        total_nats += (loss as f64) * ((batch * seq_len) as f64);
        total_toks += batch * seq_len;
    }
    ((total_nats / total_toks as f64) / std::f64::consts::LN_2) as f32
}

pub(crate) fn run_part_b_utf8_lm(steps: usize) {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let en_tr = load_slice(&format!("{}/.hyph/data/train.bin", home), 16 * 1024 * 1024);
    let en_va = load_slice(&format!("{}/.hyph/data/val.bin", home), 512 * 1024);
    let ja_all = load_slice("data/flagship/ja_train.utf8", 16 * 1024 * 1024);
    let cd_all = load_slice("data/flagship/code_train.utf8", 16 * 1024 * 1024);
    if en_tr.is_empty() || ja_all.len() < 512 * 1024 || cd_all.len() < 512 * 1024 {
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

    println!("\n==========================================================================================");
    println!(
        "  PART 3: RAW UTF-8 MULTILINGUAL + CODE BYTE-LM ({} STEPS ISO-DATA/ISO-PARAM + 8x EXTRAPOLATION)",
        steps
    );
    println!(
        "  Config: Iso-Param (3.55M), d={}, H={}, hd={}, L={}, Train B={}x{}B | Eval T=256 -> 512, 1024, 2048",
        dim, heads, dim / heads, layers, batch, seq_len
    );
    println!("==========================================================================================");

    let modes = [
        PosMode::StandardRope,
        PosMode::ProperTimeAbelianU1,
        PosMode::SpinNopeSo4,
        PosMode::SpinRopeQkOnly,
        PosMode::SpinGaugeRopeFull,
    ];

    for mode in modes {
        backend::clear_pool();
        let mut model = SpinTransformer::new_iso(
            mode, 256, 256, dim, heads, layers, base_ffn, 2000.0, 20261214,
        );
        let mut rng = Rng::new(424242);
        let t0 = Instant::now();
        for st in 0..steps {
            let frac = st as f32 / steps as f32;
            let lr = if frac < 0.06 {
                2.0e-3 * (frac / 0.06).max(0.05)
            } else {
                let p = (frac - 0.06) / 0.94;
                2.0e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let (x, y) = sample_utf8_batch(&train_corpora, batch, seq_len, &mut rng);
            let _ = model.train_step(&x, &y, batch, seq_len, lr, 0.01);
        }
        backend::sync();
        let elapsed = t0.elapsed().as_secs_f64();
        let kb_s = (steps * batch * seq_len) as f64 / 1024.0 / elapsed;

        let bpb_en = eval_byte_bpb(&model, en_val_ref, 256, 16);
        let bpb_ja = eval_byte_bpb(&model, ja_va, 256, 16);
        let bpb_cd = eval_byte_bpb(&model, cd_va, 256, 16);
        let bpb_256 = (bpb_en + bpb_ja + bpb_cd) / 3.0;

        let ext_512 =
            0.5 * (eval_byte_bpb(&model, cd_va, 512, 8) + eval_byte_bpb(&model, ja_va, 512, 8));
        let ext_1024 =
            0.5 * (eval_byte_bpb(&model, cd_va, 1024, 6) + eval_byte_bpb(&model, ja_va, 1024, 6));
        let ext_2048 =
            0.5 * (eval_byte_bpb(&model, cd_va, 2048, 4) + eval_byte_bpb(&model, ja_va, 2048, 4));

        println!(
            "  {} | {:5.3}M | {:4.1}s ({:5.1} KB/s)\n      In-Dist T=256: All={:.4} (EN={:.4} JA={:.4} Code={:.4}) | Extrap(JA+Code): T=512:{:.4} | T=1024(4x):{:.4} | T=2048(8x):{:.4}",
            mode.label(),
            model.param_count() as f64 / 1e6,
            elapsed,
            kb_s,
            bpb_256,
            bpb_en,
            bpb_ja,
            bpb_cd,
            ext_512,
            ext_1024,
            ext_2048
        );
    }
}

// =============================================================================
// 5. Part C: Live Spin-MES-KV Fixed-Capacity Episodic Bank Benchmark (16x KV Compression)
// =============================================================================

pub(crate) fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    dot / (na.sqrt() * nb.sqrt() + 1e-12)
}

pub(crate) fn run_part_c_spin_mes_kv_arena() {
    println!("\n==========================================================================================");
    println!("  PART 4: LIVE SPIN-MES-KV EPISODIC BANK BENCHMARK (T=128 STREAM -> CAP=8 SLOTS, 16x COMP)");
    println!(
        "  8 Unique Entities (E0 anchor @ t=1 + E1..E5 recurring 120x + non-commuting ops A, B)"
    );
    println!("==========================================================================================");

    let n_trials = 200usize;
    let (seq_len, cap, hd) = (128usize, 8usize, 16usize);
    let b4 = hd / 4;
    let tau_match = 0.80f32;
    let mut rng = Rng::new(2026999);

    // 8 canonical entity semantic keys in R^16
    let mut ent_keys = vec![vec![0.0f32; hd]; 8];
    for e in 0..8 {
        let v = rng.normal_buf(hd, 1.0).to_vec();
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        for d in 0..hd {
            ent_keys[e][d] = v[d] / n;
        }
    }
    let q_probe = ent_keys[0].clone();

    // Compare 4 Episodic Bank Architectures across 200 randomized streams:
    //   0: Standard RoPE + MES-KV (RoPE baked into bank keys before matching)
    //   1: Pure-NoPE MES-KV (Current Galois 255m_2s MES-KV: gauge-free keys, no frame)
    //   2: Abelian Proper-Time Gauge-Sep MES-KV (gauge-free key + Abelian U(1) frame)
    //   3: Spin-MES-KV (gauge-free key + Spin(4) frame snapshot G_s per slot)
    let names = [
        "1. Standard RoPE + MES-KV (Baked Pos)       ",
        "2. Pure-NoPE + MES-KV (Current Galois)      ",
        "3. Abelian Proper-Time + Gauge-Sep MES-KV   ",
        "4. Spin-MES-KV (Gauge-Sep Key + Spin(4))    ",
    ];
    let mut anchor_retained = [0usize; 4];
    let mut total_false_writes = [0usize; 4];
    let mut holonomy_order_ok = [0usize; 4];

    for _ in 0..n_trials {
        // Build two paired streams differing ONLY in whether non-commuting operators (op X vs op Y)
        // happened in order X -> Y (stream 0) vs Y -> X (stream 1) at the same two timestamps t_a < t_b!
        let t_a = 20 + (rng.next_u64() as usize % 35);
        let t_b = 70 + (rng.next_u64() as usize % 40);
        let mut ents = vec![0usize; seq_len];
        ents[0] = 0; // BOS / init
        ents[1] = 0; // Early Anchor Entity E0 (never repeated again!)
        for t in 2..seq_len {
            if t == t_a {
                ents[t] = 6;
            } else if t == t_b {
                ents[t] = 7;
            } else {
                ents[t] = 1 + (rng.next_u64() as usize % 5); // Recurring E1..E5 noise!
            }
        }

        // Build Q, K semantic buffers [2, T, 1, hd] and omega_raw [2, T, 1, b4, 8]
        let mut q_sem = vec![0.0f32; 2 * seq_len * hd];
        let mut k_sem = vec![0.0f32; 2 * seq_len * hd];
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
                q_sem[(s * seq_len + t) * hd..(s * seq_len + t + 1) * hd].copy_from_slice(&q_probe);

                for blk in 0..b4 {
                    let base = ((s * seq_len + t) * b4 + blk) * 8;
                    if e >= 1 && e <= 5 {
                        // Recurring boilerplate: proper-time nearly frozen!
                        om[base] = -4.0;
                        om[base + 1] = -4.0;
                    } else if e == 6 {
                        // Event operator X (eLy generator + clock tick)
                        om[base] = 1.0;
                        om[base + 1] = 1.0;
                        om[base + 3] = 1.6;
                    } else if e == 7 {
                        // Event operator Y (eLz generator + identical clock tick!)
                        om[base] = 1.0;
                        om[base + 1] = 1.0;
                        om[base + 4] = 1.6;
                    }
                }
            }
        }

        // Run CUDA kernels to obtain rotated Q, K for Standard RoPE, Abelian Proper-Time, and Spin-RoPE
        let mut q_std = Buf::from_slice(&q_sem);
        let mut k_std = Buf::from_slice(&k_sem);
        backend::rope_qk_inplace_batched(&mut q_std, &mut k_std, 2, seq_len, 1, hd, 0, 1000.0);
        let (q_std_v, k_std_v) = (q_std.to_vec(), k_std.to_vec());

        let v_dummy = Buf::from_slice(&k_sem);
        let (q_ab_b, k_ab_b, _, _) = backend::spin_qkv_fwd(
            &Buf::from_slice(&q_sem),
            &Buf::from_slice(&k_sem),
            &v_dummy,
            &Buf::from_slice(&om),
            None,
            None,
            2,
            seq_len,
            1,
            1,
            hd,
            1000.0,
            true,
            0.0,
            false,
        );
        let (q_ab_v, k_ab_v) = (q_ab_b.to_vec(), k_ab_b.to_vec());

        let (q_sp_b, k_sp_b, _, _) = backend::spin_qkv_fwd(
            &Buf::from_slice(&q_sem),
            &Buf::from_slice(&k_sem),
            &v_dummy,
            &Buf::from_slice(&om),
            None,
            None,
            2,
            seq_len,
            1,
            1,
            hd,
            1000.0,
            true,
            1.0,
            false,
        );
        let (q_sp_v, k_sp_v) = (q_sp_b.to_vec(), k_sp_b.to_vec());

        for arch in 0..4 {
            // Simulate Cap=8 FIFO/LRU MES-KV Bank on both streams s=0 (X->Y) and s=1 (Y->X)
            let mut readout_scores = [0.0f32; 2];
            let mut retained_s0 = false;
            let mut writes_s0 = 0usize;

            for s in 0..2 {
                // Each slot stores: (entity_id, match_key[hd], framed_key[hd], last_step)
                let mut bank: Vec<(usize, Vec<f32>, Vec<f32>, usize)> = Vec::with_capacity(cap);
                let mut novel_writes = 0usize;

                for t in 1..seq_len {
                    let off = (s * seq_len + t) * hd;
                    let e = if s == 1 && t == t_a {
                        7
                    } else if s == 1 && t == t_b {
                        6
                    } else {
                        ents[t]
                    };
                    // Key used for bank deduplication matching:
                    // Arch 0 (RoPE-baked) matches on RoPE-rotated key; Arch 1..3 match on gauge-separated semantic key!
                    let m_key = if arch == 0 {
                        k_std_v[off..off + hd].to_vec()
                    } else {
                        k_sem[off..off + hd].to_vec()
                    };
                    // Framed key evaluated during attention readout <rho(G_t) q_t, rho(G_s) k_s>:
                    let f_key = match arch {
                        0 => k_std_v[off..off + hd].to_vec(),
                        1 => k_sem[off..off + hd].to_vec(),
                        2 => k_ab_v[off..off + hd].to_vec(),
                        _ => k_sp_v[off..off + hd].to_vec(),
                    };

                    let mut best_slot = None;
                    let mut best_sim = tau_match;
                    for (idx, slot) in bank.iter().enumerate() {
                        let sim = cosine_sim(&m_key, &slot.1);
                        if sim >= best_sim {
                            best_sim = sim;
                            best_slot = Some(idx);
                        }
                    }

                    if let Some(idx) = best_slot {
                        // In-place EMA / frame refresh without consuming a new slot!
                        bank[idx].2 = f_key;
                        bank[idx].3 = t;
                    } else {
                        novel_writes += 1;
                        if bank.len() < cap {
                            bank.push((e, m_key, f_key, t));
                        } else {
                            // Evict least-recently updated slot (standard MES-KV eviction!)
                            let lru_idx = bank
                                .iter()
                                .enumerate()
                                .min_by_key(|(_, sl)| sl.3)
                                .map(|(i, _)| i)
                                .unwrap();
                            bank[lru_idx] = (e, m_key, f_key, t);
                        }
                    }
                }

                if s == 0 {
                    writes_s0 = novel_writes;
                    retained_s0 = bank.iter().any(|sl| sl.0 == 0);
                }

                // Query the surviving Anchor E0 slot at t = T-1 to read out the holonomy accumulated since t=1!
                let q_off = (s * seq_len + (seq_len - 1)) * hd;
                let q_end = match arch {
                    0 => &q_std_v[q_off..q_off + hd],
                    1 => &q_sem[q_off..q_off + hd],
                    2 => &q_ab_v[q_off..q_off + hd],
                    _ => &q_sp_v[q_off..q_off + hd],
                };
                if let Some(anchor_slot) = bank.iter().find(|sl| sl.0 == 0) {
                    readout_scores[s] = (0..hd).map(|d| q_end[d] * anchor_slot.2[d]).sum();
                }
            }

            if retained_s0 {
                anchor_retained[arch] += 1;
            }
            total_false_writes[arch] += writes_s0.saturating_sub(8);
            if (readout_scores[0] - readout_scores[1]).abs() > 1e-3 {
                holonomy_order_ok[arch] += 1;
            }
        }
    }

    for arch in 0..4 {
        println!(
            "  {} | False Overflow Writes: {:5.1}/stream | Early-Entity Retention: {:5.1}% | X->Y vs Y->X Holonomy Recall: {:5.1}%",
            names[arch],
            total_false_writes[arch] as f32 / n_trials as f32,
            100.0 * anchor_retained[arch] as f32 / n_trials as f32,
            100.0 * holonomy_order_ok[arch] as f32 / n_trials as f32,
        );
    }
}

// =============================================================================
// 6. Part D: 2x2 Factorial Synergy Arena (Spin-Gauge RoPE x RC-Muon)
// =============================================================================

#[derive(Clone, Copy)]
pub(crate) struct SynergyMetrics {
    pub(crate) all_256: f32,
    pub(crate) cd_256: f32,
    pub(crate) ext_1024: f32,
    pub(crate) ext_2048: f32,
}

pub fn run_synergy_2x2_arena(total_tiles: usize) {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let en_tr = load_slice(&format!("{}/.hyph/data/train.bin", home), 24 * 1024 * 1024);
    let en_va = load_slice(&format!("{}/.hyph/data/val.bin", home), 512 * 1024);
    let ja_all = load_slice("data/flagship/ja_train.utf8", 24 * 1024 * 1024);
    let cd_all = load_slice("data/flagship/code_train.utf8", 24 * 1024 * 1024);
    if en_tr.is_empty() || ja_all.len() < 512 * 1024 || cd_all.len() < 512 * 1024 {
        println!("  [SKIP] Synergy 2x2 Arena requires EN/JA/Code corpora.");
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
    let (tile_batch, seq_len) = (32usize, 256usize); // 8,192 B / tile (matches rc-muon-arena!)
    let tile_bytes = tile_batch * seq_len;
    let tiles = (total_tiles / 10 * 10).max(40); // divisible by 4 and by (1+4+2+3)=10
    let total_bytes = tiles * tile_bytes;
    let base_lr = 4.5e-4f32;
    let wd = 0.05f32;

    println!("\n==========================================================================================");
    println!("  PART 5: 2x2 FACTORIAL SYNERGY ARENA (SPIN-GAUGE ROPE x RC-MUON)");
    println!(
        "  Model: 6-Layer Strict Iso-Param (~11.02M, d={}, H={}, hd={}, FFN={}) | Base LR={:.2e} (Zero Retuning)",
        dim, heads, dim / heads, base_ffn, base_lr
    );
    println!(
        "  Shared Deterministic Stream: {} tiles x {} B = {:.2} MB (EN + JA + Code) | Eval T=256 -> 512, 1024, 2048",
        tiles, tile_bytes, total_bytes as f64 / 1e6
    );
    println!("==========================================================================================");

    // Pre-sample deterministic shared stream so every cell & regime consumes the EXACT same bytes
    let mut rng_stream = Rng::new(20261214);
    let mut stream_x = Vec::with_capacity(total_bytes);
    let mut stream_y = Vec::with_capacity(total_bytes);
    for _ in 0..tiles {
        let (tx, ty) = sample_utf8_batch(&train_corpora, tile_batch, seq_len, &mut rng_stream);
        stream_x.extend_from_slice(&tx);
        stream_y.extend_from_slice(&ty);
    }

    let regimes: [(&str, &[usize]); 3] = [
        (
            "REGIME A: 1-Tile Standard Stream (8 KB/step, dtau=1.0)",
            &[1usize],
        ),
        (
            "REGIME B: 4-Tile Packed High-Throughput (32 KB/step, dtau=4.0, 1xLR Zero Retuning)",
            &[4usize],
        ),
        (
            "REGIME C: Dynamic Multi-Rate Router Stream ([1t, 4t, 2t, 3t] = 8..32 KB/step, 1xLR)",
            &[1usize, 4, 2, 3],
        ),
    ];

    let cells: [(&str, PosMode, bool); 4] = [
        (
            "1. Standard RoPE   + NorMuon ",
            PosMode::StandardRope,
            false,
        ),
        ("2. Standard RoPE   + RC-Muon ", PosMode::StandardRope, true),
        (
            "3. Spin-Gauge RoPE + NorMuon ",
            PosMode::SpinGaugeRopeFull,
            false,
        ),
        (
            "4. Spin-Gauge RoPE + RC-Muon ",
            PosMode::SpinGaugeRopeFull,
            true,
        ),
    ];

    for (reg_title, sched) in regimes {
        println!("\n  --- {} ---", reg_title);
        // Precompute exact step tile counts covering `tiles`
        let mut step_tiles = Vec::new();
        let mut acc = 0usize;
        let mut si = 0usize;
        while acc < tiles {
            let nt = sched[si % sched.len()].min(tiles - acc);
            step_tiles.push(nt);
            acc += nt;
            si += 1;
        }
        let n_steps = step_tiles.len();

        let mut results = [SynergyMetrics {
            all_256: 0.0,
            cd_256: 0.0,
            ext_1024: 0.0,
            ext_2048: 0.0,
        }; 4];

        for (ci, &(label, pos_mode, use_rc)) in cells.iter().enumerate() {
            backend::clear_pool();
            let mut model = SpinTransformer::new_iso(
                pos_mode, 256, 256, dim, heads, layers, base_ffn, 2000.0, 20261214,
            );
            backend::sync();
            let t0 = Instant::now();
            let mut byte_off = 0usize;
            let mut last_telem = (1.0f32, 0.0f32, 0.0f32);

            for (st, &nt) in step_tiles.iter().enumerate() {
                let step_bytes = nt * tile_bytes;
                let frac = (byte_off as f32) / (total_bytes as f32);
                let cur_lr = if frac < 0.08 {
                    base_lr * (frac / 0.08).max(0.1)
                } else {
                    let p = (frac - 0.08) / 0.92;
                    base_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let dtau = nt as f32;
                let read_t = use_rc && (st + 1 == n_steps || st == n_steps / 2);
                let (_, tm) = model.train_step_spectral(
                    &stream_x[byte_off..byte_off + step_bytes],
                    &stream_y[byte_off..byte_off + step_bytes],
                    nt * tile_batch,
                    seq_len,
                    cur_lr,
                    wd,
                    use_rc,
                    dtau,
                    read_t,
                );
                if read_t {
                    last_telem = tm;
                }
                byte_off += step_bytes;
            }
            backend::sync();
            let elapsed = t0.elapsed().as_secs_f64();
            let kb_s = (total_bytes as f64 / 1024.0) / elapsed;

            let en_256 = eval_byte_bpb(&model, en_val_ref, 256, 16);
            let ja_256 = eval_byte_bpb(&model, ja_va, 256, 16);
            let cd_256 = eval_byte_bpb(&model, cd_va, 256, 16);
            let all_256 = (en_256 + ja_256 + cd_256) / 3.0;
            let ext_512 =
                0.5 * (eval_byte_bpb(&model, cd_va, 512, 8) + eval_byte_bpb(&model, ja_va, 512, 8));
            let ext_1024 = 0.5
                * (eval_byte_bpb(&model, cd_va, 1024, 6) + eval_byte_bpb(&model, ja_va, 1024, 6));
            let ext_2048 = 0.5
                * (eval_byte_bpb(&model, cd_va, 2048, 4) + eval_byte_bpb(&model, ja_va, 2048, 4));

            results[ci] = SynergyMetrics {
                all_256,
                cd_256,
                ext_1024,
                ext_2048,
            };

            let rc_note = if use_rc {
                format!(
                    " [mult=x{:.2} snr={:.2} cos={:+.2}]",
                    last_telem.0, last_telem.1, last_telem.2
                )
            } else {
                String::new()
            };
            println!(
                "  {} | {:6.3}M | {:3} st | {:4.1}s ({:5.1} KB/s){}\n      T=256 All={:.4} (EN={:.4} JA={:.4} Code={:.4}) | Extrap(JA+Code): 512:{:.4} | 1024(4x):{:.4} | 2048(8x):{:.4}",
                label,
                model.param_count() as f64 / 1e6,
                n_steps,
                elapsed,
                kb_s,
                rc_note,
                all_256,
                en_256,
                ja_256,
                cd_256,
                ext_512,
                ext_1024,
                ext_2048,
            );
        }

        let d_rc_256 = results[1].all_256 - results[0].all_256;
        let d_sp_256 = results[2].all_256 - results[0].all_256;
        let d_both_256 = results[3].all_256 - results[0].all_256;

        let d_both_cd = results[3].cd_256 - results[0].cd_256;
        let d_both_1k = results[3].ext_1024 - results[0].ext_1024;
        let d_rc_2k = results[1].ext_2048 - results[0].ext_2048;
        let d_sp_2k = results[2].ext_2048 - results[0].ext_2048;
        let d_both_2k = results[3].ext_2048 - results[0].ext_2048;

        println!(
            "  >>> [2x2 Decomposition @ T=256 ] d_RC={:+.4}, d_Spin={:+.4} | Additive={:+.4} vs Combined={:+.4} (Extra Synergy={:+.4}, Code={:+.4})",
            d_rc_256, d_sp_256, d_rc_256 + d_sp_256, d_both_256, d_both_256 - (d_rc_256 + d_sp_256), d_both_cd
        );
        println!(
            "  >>> [2x2 Decomposition @ T=2048] d_RC={:+.4}, d_Spin={:+.4} | Additive={:+.4} vs Combined={:+.4} (Extra Synergy={:+.4}, 4x@1024={:+.4})",
            d_rc_2k, d_sp_2k, d_rc_2k + d_sp_2k, d_both_2k, d_both_2k - (d_rc_2k + d_sp_2k), d_both_1k
        );
    }
}

pub fn run_cli(args: &[String]) {
    if let Some(pos) = args.iter().position(|a| a == "--rev3") {
        verify_mathematical_gates();
        rev2::verify_rev2_gates();
        rev3::run_rev3_cli(&args[pos + 1..]);
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--rev2") {
        verify_mathematical_gates();
        rev2::run_rev2_cli(&args[pos + 1..]);
        return;
    }
    let mut steps = 400usize;
    let mut tiles = 400usize;
    let mut synergy_only = false;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--steps" && i + 1 < args.len() {
            steps = args[i + 1].parse().unwrap_or(400);
            i += 2;
        } else if args[i] == "--tiles" && i + 1 < args.len() {
            tiles = args[i + 1].parse().unwrap_or(400);
            i += 2;
        } else if args[i] == "--synergy" {
            synergy_only = true;
            i += 1;
        } else {
            i += 1;
        }
    }
    if synergy_only {
        verify_mathematical_gates();
        run_synergy_2x2_arena(tiles);
        return;
    }
    verify_mathematical_gates();
    run_part_a_s3_arena();
    run_part_b_utf8_lm(steps);
    run_part_c_spin_mes_kv_arena();
    run_synergy_2x2_arena(tiles);
}
