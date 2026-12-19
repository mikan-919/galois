use super::*;

impl FfnGridTrainer {
    pub fn probe_unbounded_kvmerge(&mut self, tokens: &[usize]) {
        let l = tokens.len();
        let d = self.cfg.dim;
        let vh = self.cfg.adaptive_head;
        let mut x = if vh == 0 {
            backend::embed_lookup(&self.tok_emb, tokens, d)
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let mut out = Buf::zeros(l * d);
            let mut hp = Vec::new();
            let mut hi = Vec::new();
            let mut tp = Vec::new();
            let mut ti = Vec::new();
            for (pos, &tok) in tokens.iter().enumerate() {
                let r = self.tok_to_rank[tok];
                if r < vh {
                    hp.push(pos as i32);
                    hi.push(r as i32);
                } else {
                    tp.push(pos as i32);
                    ti.push((r - vh) as i32);
                }
            }
            if !hi.is_empty() {
                let he = backend::gather_rows(&self.tok_emb, &hi, d);
                backend::scatter_rows(&he, &hp, &mut out, d);
            }
            if !ti.is_empty() {
                let te = backend::gather_rows(&self.w_tail, &ti, rt);
                let tproj = backend::linear(&te, &self.p_tail, ti.len(), rt, d);
                backend::scatter_rows(&tproj, &tp, &mut out, d);
            }
            out
        };
        let engram_raw = self.engram.as_ref().map(|eg| {
            let ids = hash_engram_ids(tokens, 1, l, eg.n_slots, eg.is_v2);
            gather_engram_raw(eg, &ids, l)
        });
        let mut v_first: Option<Buf> = None;
        let moe_ref = self.moe_bank.as_ref();

        let taus: [f32; 8] = [0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95];
        let n_layers = self.blocks.len();
        let n_heads = self.blocks[0].n_heads;
        let hd = self.blocks[0].head_dim;

        let mut sum_nodes = vec![0.0f64; taus.len()];
        let mut min_nodes = vec![l; taus.len()];
        let mut max_nodes = vec![0usize; taus.len()];
        let mut sum_merges = vec![0u64; taus.len()];
        let mut sum_nonadj = vec![0u64; taus.len()];
        let mut sum_far32 = vec![0u64; taus.len()];
        let mut layer_nodes_70 = vec![0.0f64; n_layers];
        let mut layer_nodes_80 = vec![0.0f64; n_layers];
        let mut layer_x_nodes_70 = vec![0usize; n_layers];
        let mut layer_x_nodes_80 = vec![0usize; n_layers];

        let run_merge = |vecs: &[f32],
                         stride: usize,
                         off: usize,
                         dim_v: usize,
                         tau: f32|
         -> (usize, u64, u64, u64) {
            let mut sums: Vec<Vec<f32>> = Vec::with_capacity(256);
            let mut inv_norms: Vec<f32> = Vec::with_capacity(256);
            let mut last_t: Vec<usize> = Vec::with_capacity(256);
            let mut merges = 0u64;
            let mut nonadj = 0u64;
            let mut far32 = 0u64;
            for t in 0..l {
                let base = t * stride + off;
                let v = &vecs[base..base + dim_v];
                let mut sq = 0.0f32;
                for &val in v {
                    sq += val * val;
                }
                let inv_n = 1.0f32 / (sq + 1e-12f32).sqrt();
                let mut best_m = 0usize;
                let mut best_sim = -2.0f32;
                for (m, svec) in sums.iter().enumerate() {
                    let mut dot = 0.0f32;
                    for i in 0..dim_v {
                        dot += v[i] * svec[i];
                    }
                    let sc = dot * inv_n * inv_norms[m];
                    if sc > best_sim {
                        best_sim = sc;
                        best_m = m;
                    }
                }
                if sums.is_empty() || best_sim < tau {
                    sums.push(v.to_vec());
                    inv_norms.push(inv_n);
                    last_t.push(t);
                } else {
                    let svec = &mut sums[best_m];
                    let mut nsq = 0.0f32;
                    for i in 0..dim_v {
                        svec[i] += v[i];
                        nsq += svec[i] * svec[i];
                    }
                    inv_norms[best_m] = 1.0f32 / (nsq + 1e-12f32).sqrt();
                    let dist = t - last_t[best_m];
                    merges += 1;
                    if dist > 1 {
                        nonadj += 1;
                    }
                    if dist >= 32 {
                        far32 += 1;
                    }
                    last_t[best_m] = t;
                }
            }
            (sums.len(), merges, nonadj, far32)
        };

        for (idx, b) in self.blocks.iter_mut().enumerate() {
            let (nx, tape, vr) = Self::forward_block(
                b,
                moe_ref,
                engram_raw.as_ref(),
                &x,
                1,
                l,
                if idx > 0 { v_first.as_ref() } else { None },
                false,
                None,
            );
            let k_nope = backend::rmsnorm(&tape.k_raw, &b.k_norm, l * n_heads, hd, 1e-6);
            let k_vec = k_nope.to_vec();
            let x_vec = nx.to_vec();

            layer_x_nodes_70[idx] = run_merge(&x_vec, d, 0, d, 0.70).0;
            layer_x_nodes_80[idx] = run_merge(&x_vec, d, 0, d, 0.80).0;

            for h in 0..n_heads {
                for (ti, &tau) in taus.iter().enumerate() {
                    let (nodes, merges, nonadj, far32) = run_merge(&k_vec, d, h * hd, hd, tau);
                    sum_nodes[ti] += nodes as f64;
                    if nodes < min_nodes[ti] {
                        min_nodes[ti] = nodes;
                    }
                    if nodes > max_nodes[ti] {
                        max_nodes[ti] = nodes;
                    }
                    sum_merges[ti] += merges;
                    sum_nonadj[ti] += nonadj;
                    sum_far32[ti] += far32;
                    if (tau - 0.70).abs() < 1e-3 {
                        layer_nodes_70[idx] += nodes as f64;
                    }
                    if (tau - 0.80).abs() < 1e-3 {
                        layer_nodes_80[idx] += nodes as f64;
                    }
                }
            }
            x = nx;
            if idx == 0 {
                v_first = Some(vr);
            }
        }

        let total_heads = (n_layers * n_heads) as f64;
        println!(
            "=== Unbounded Causal Non-Adjacent Key Merge Probe (seq={}, L={}, H={}, D={}) ===",
            l, n_layers, n_heads, hd
        );
        println!(
            "{:>5} | {:>10} | {:>8} | {:>11} | {:>9} | {:>9}",
            "tau", "avg_nodes", "merged%", "min..max", "nonadj%", "dist>=32%"
        );
        for (ti, &tau) in taus.iter().enumerate() {
            let avg_n = sum_nodes[ti] / total_heads;
            let merged_pct = 100.0 * (1.0 - avg_n / (l as f64));
            let nonadj_pct = if sum_merges[ti] > 0 {
                100.0 * (sum_nonadj[ti] as f64) / (sum_merges[ti] as f64)
            } else {
                0.0
            };
            let far_pct = if sum_merges[ti] > 0 {
                100.0 * (sum_far32[ti] as f64) / (sum_merges[ti] as f64)
            } else {
                0.0
            };
            println!(
                "{:5.2} | {:10.1} | {:7.1}% | {:4}..{:4} | {:8.1}% | {:8.1}%",
                tau, avg_n, merged_pct, min_nodes[ti], max_nodes[ti], nonadj_pct, far_pct
            );
        }
        println!(
            "\n=== Per-Layer Breakdown (avg Key nodes vs Hidden-State x nodes, out of {}) ===",
            l
        );
        println!(
            "{:>5} | {:>15} | {:>15} | {:>13} | {:>13}",
            "layer", "Key@0.70", "Key@0.80", "Hidden@0.70", "Hidden@0.80"
        );
        for idx in 0..n_layers {
            println!(
                "{:5} | {:7.1} ({:4.1}%) | {:7.1} ({:4.1}%) | {:5} ({:4.1}%) | {:5} ({:4.1}%)",
                idx,
                layer_nodes_70[idx] / (n_heads as f64),
                100.0 * (1.0 - layer_nodes_70[idx] / (n_heads as f64 * l as f64)),
                layer_nodes_80[idx] / (n_heads as f64),
                100.0 * (1.0 - layer_nodes_80[idx] / (n_heads as f64 * l as f64)),
                layer_x_nodes_70[idx],
                100.0 * (1.0 - layer_x_nodes_70[idx] as f64 / l as f64),
                layer_x_nodes_80[idx],
                100.0 * (1.0 - layer_x_nodes_80[idx] as f64 / l as f64),
            );
        }
    }

    /// Zero-shot inference evaluation of Unbounded Causal Non-Adjacent KV Merging on a trained model.
    /// mode: 0 = exact full causal, 1 = SWA-only (window W), 2 = SWA-W + Unbounded Post-RoPE KV Merge,
    ///       3 = SWA-W + Unbounded Pre-RoPE-sim KV Merge (merges k_rot & v).
    pub fn eval_unbounded_kvmerge_loss(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        mode: usize,
        window: usize,
        tau: f32,
    ) -> (f32, f64) {
        let l = tokens.len();
        let d = self.cfg.dim;
        let vh = self.cfg.adaptive_head;
        let mut x = if vh == 0 {
            backend::embed_lookup(&self.tok_emb, tokens, d)
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let mut out = Buf::zeros(l * d);
            let mut hp = Vec::new();
            let mut hi = Vec::new();
            let mut tp = Vec::new();
            let mut ti = Vec::new();
            for (pos, &tok) in tokens.iter().enumerate() {
                let r = self.tok_to_rank[tok];
                if r < vh {
                    hp.push(pos as i32);
                    hi.push(r as i32);
                } else {
                    tp.push(pos as i32);
                    ti.push((r - vh) as i32);
                }
            }
            if !hi.is_empty() {
                let he = backend::gather_rows(&self.tok_emb, &hi, d);
                backend::scatter_rows(&he, &hp, &mut out, d);
            }
            if !ti.is_empty() {
                let te = backend::gather_rows(&self.w_tail, &ti, rt);
                let tproj = backend::linear(&te, &self.p_tail, ti.len(), rt, d);
                backend::scatter_rows(&tproj, &tp, &mut out, d);
            }
            out
        };
        let mut v_first: Option<Buf> = None;
        let n_layers = self.blocks.len();
        let n_heads = self.blocks[0].n_heads;
        let hd = self.blocks[0].head_dim;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut total_kept_nodes = 0.0f64;

        for idx in 0..n_layers {
            let b = &self.blocks[idx];
            let h1 = backend::rmsnorm(&x, &b.norm1, l, d, 1e-6);
            let qkv = backend::linear(&h1, &b.qkv_w, l, d, 3 * d);
            let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, l, d);
            let mut v_raw_ret = Buf::uninit(v_raw.len());
            v_raw_ret.copy_range_from(0, &v_raw, 0, v_raw.len());
            let v_eff = if let Some(ref v1) = v_first {
                let diff = backend::scaled_diff(v1, &v_raw, &b.v_res_alpha, l, d);
                backend::axpy(&v_raw, &diff, 1.0)
            } else {
                let mut vc = Buf::uninit(v_raw.len());
                vc.copy_range_from(0, &v_raw, 0, v_raw.len());
                vc
            };
            let mut q_rot = backend::rmsnorm(&q_raw, &b.q_norm, l * n_heads, hd, 1e-6);
            let k_nope = backend::rmsnorm(&k_raw, &b.k_norm, l * n_heads, hd, 1e-6);
            let mut k_rot = Buf::uninit(k_nope.len());
            k_rot.copy_range_from(0, &k_nope, 0, k_nope.len());
            backend::rope_inplace_batched(&mut q_rot, 1, l, n_heads, hd, 0, 10000.0);
            backend::rope_inplace_batched(&mut k_rot, 1, l, n_heads, hd, 0, 10000.0);

            let attn_out = if mode == 0 {
                total_kept_nodes += (n_heads * l) as f64;
                backend::online_sdpa_fwd_lse_batched(
                    &q_rot, &k_rot, &v_eff, 1, l, n_heads, hd, None,
                )
                .0
            } else if mode == 1 {
                total_kept_nodes += (n_heads * window.min(l)) as f64;
                backend::online_sdpa_fwd_lse_batched(
                    &q_rot,
                    &k_rot,
                    &v_eff,
                    1,
                    l,
                    n_heads,
                    hd,
                    Some(window),
                )
                .0
            } else {
                // CPU exact causal SWA-W + Unbounded Non-Adjacent KV Bank
                let qv = q_rot.to_vec();
                let kv = k_rot.to_vec();
                let knv = k_nope.to_vec();
                let vv = v_eff.to_vec();
                let mut out_vec = vec![0.0f32; l * d];
                let use_prerope_sim = mode == 3;

                for h in 0..n_heads {
                    let hoff = h * hd;
                    let mut bank_ksum: Vec<f32> = Vec::with_capacity(512 * hd); // merged k_rot sums
                    let mut bank_vsum: Vec<f32> = Vec::with_capacity(512 * hd); // merged v sums
                    let mut bank_sim_sum: Vec<f32> = Vec::with_capacity(512 * hd); // key used for cosine matching
                    let mut bank_inv_n: Vec<f32> = Vec::with_capacity(512);
                    let mut bank_s: Vec<f32> = Vec::with_capacity(512);
                    let mut scores: Vec<f32> = Vec::with_capacity(l);

                    for t in 0..l {
                        // Evict token (t - window) into unbounded causal bank
                        if t >= window {
                            let te = t - window;
                            let base_e = te * d + hoff;
                            let ke_rot = &kv[base_e..base_e + hd];
                            let ve = &vv[base_e..base_e + hd];
                            let ke_sim = if use_prerope_sim {
                                &knv[base_e..base_e + hd]
                            } else {
                                ke_rot
                            };
                            let mut sq = 0.0f32;
                            for i in 0..hd {
                                sq += ke_sim[i] * ke_sim[i];
                            }
                            let inv_n = 1.0f32 / (sq + 1e-12f32).sqrt();
                            let n_bank = bank_s.len();
                            let mut best_m = 0usize;
                            let mut best_sim = -2.0f32;
                            for m in 0..n_bank {
                                let off_m = m * hd;
                                let mut dot = 0.0f32;
                                for i in 0..hd {
                                    dot += ke_sim[i] * bank_sim_sum[off_m + i];
                                }
                                let sc = dot * inv_n * bank_inv_n[m];
                                if sc > best_sim {
                                    best_sim = sc;
                                    best_m = m;
                                }
                            }
                            if n_bank == 0 || best_sim < tau {
                                bank_ksum.extend_from_slice(ke_rot);
                                bank_vsum.extend_from_slice(ve);
                                bank_sim_sum.extend_from_slice(ke_sim);
                                bank_inv_n.push(inv_n);
                                bank_s.push(1.0f32);
                            } else {
                                let off_m = best_m * hd;
                                let mut nsq = 0.0f32;
                                for i in 0..hd {
                                    bank_ksum[off_m + i] += ke_rot[i];
                                    bank_vsum[off_m + i] += ve[i];
                                    bank_sim_sum[off_m + i] += ke_sim[i];
                                    let sv = bank_sim_sum[off_m + i];
                                    nsq += sv * sv;
                                }
                                bank_inv_n[best_m] = 1.0f32 / (nsq + 1e-12f32).sqrt();
                                bank_s[best_m] += 1.0f32;
                            }
                        }

                        // Attend query t to: (a) bank[0..n_bank] with +log(s_m), (b) recent window [win_start..=t]
                        let qt = &qv[t * d + hoff..t * d + hoff + hd];
                        let n_bank = bank_s.len();
                        let win_start = if t >= window { t - window + 1 } else { 0 };
                        let win_len = t + 1 - win_start;
                        scores.clear();
                        let mut mx = f32::NEG_INFINITY;
                        for m in 0..n_bank {
                            let off_m = m * hd;
                            let inv_s = 1.0f32 / bank_s[m];
                            let mut dot = 0.0f32;
                            for i in 0..hd {
                                dot += qt[i] * bank_ksum[off_m + i];
                            }
                            let sc = dot * inv_s * scale + bank_s[m].ln();
                            if sc > mx {
                                mx = sc;
                            }
                            scores.push(sc);
                        }
                        for tw in win_start..=t {
                            let base_w = tw * d + hoff;
                            let mut dot = 0.0f32;
                            for i in 0..hd {
                                dot += qt[i] * kv[base_w + i];
                            }
                            let sc = dot * scale;
                            if sc > mx {
                                mx = sc;
                            }
                            scores.push(sc);
                        }
                        let mut denom = 0.0f32;
                        for s in &mut scores {
                            *s = (*s - mx).exp();
                            denom += *s;
                        }
                        let inv_d = 1.0f32 / (denom + 1e-20f32);
                        let out_row = &mut out_vec[t * d + hoff..t * d + hoff + hd];
                        for m in 0..n_bank {
                            let w = scores[m] * inv_d / bank_s[m];
                            let off_m = m * hd;
                            for i in 0..hd {
                                out_row[i] += w * bank_vsum[off_m + i];
                            }
                        }
                        for j in 0..win_len {
                            let w = scores[n_bank + j] * inv_d;
                            let base_w = (win_start + j) * d + hoff;
                            for i in 0..hd {
                                out_row[i] += w * vv[base_w + i];
                            }
                        }
                    }
                    total_kept_nodes += (bank_s.len() + window.min(l)) as f64;
                }
                Buf::from_slice(&out_vec)
            };

            let proj = backend::linear(&attn_out, &b.out_proj_w, l, d, d);
            let x1 = backend::axpy(&x, &proj, 1.0);
            let h2 = backend::rmsnorm(&x1, &b.norm2, l, d, 1e-6);
            let u = backend::linear(&h2, &b.w1, l, d, b.spec.dense_w);
            let act = backend::relu2(&u);
            let mlp = backend::linear(&act, &b.w2, l, b.spec.dense_w, d);
            x = backend::axpy(&x1, &mlp, 1.0);
            if idx == 0 {
                v_first = Some(v_raw_ret);
            }
        }

        let h_f = backend::rmsnorm(&x, &self.norm_f, l, d, 1e-6);
        let loss = if vh == 0 {
            let logits = backend::linear(&h_f, &self.tok_emb, l, d, self.cfg.vocab_size);
            backend::cross_entropy(&logits, targets, l, self.cfg.vocab_size).0
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let vt = self.cfg.vocab_size - vh;
            let mut head_tgts = Vec::with_capacity(l);
            let mut tail_pos = Vec::new();
            let mut tail_tgts = Vec::new();
            for (pos, &tgt) in targets.iter().enumerate() {
                let r = self.tok_to_rank[tgt];
                if r < vh {
                    head_tgts.push(r);
                } else {
                    head_tgts.push(vh);
                    tail_pos.push(pos as i32);
                    tail_tgts.push(r - vh);
                }
            }
            let logits_h = backend::linear(&h_f, &self.tok_emb, l, d, vh + 1);
            let mut total_loss = backend::cross_entropy(&logits_h, &head_tgts, l, vh + 1).0;
            let n_tail = tail_pos.len();
            if n_tail > 0 {
                let tail_frac = (n_tail as f32) / (l as f32);
                let h_tail = backend::gather_rows(&h_f, &tail_pos, d);
                let z_tail = backend::matmul_nn(&h_tail, &self.p_tail, n_tail, d, rt);
                let logits_t = backend::linear(&z_tail, &self.w_tail, n_tail, rt, vt);
                let t_loss = backend::cross_entropy(&logits_t, &tail_tgts, n_tail, vt).0;
                total_loss += t_loss * tail_frac;
            }
            total_loss
        };
        (loss, total_kept_nodes / ((n_layers * n_heads) as f64))
    }

    pub fn probe_1m_saturation(
        &mut self,
        all_tokens: &[usize],
        chunk_len: usize,
        max_cap: usize,
        tau: f32,
    ) {
        let n_layers = self.blocks.len();
        let n_heads = self.blocks[0].n_heads;
        let hd = self.blocks[0].head_dim;
        let d = self.cfg.dim;
        let vh = self.cfg.adaptive_head;

        let mut bank_sums: Vec<Buf> = (0..n_layers)
            .map(|_| Buf::zeros(n_heads * max_cap * hd))
            .collect();
        let mut bank_units: Vec<Buf> = (0..n_layers)
            .map(|_| Buf::zeros((n_heads * max_cap * hd + 1) / 2))
            .collect();
        let mut bank_ss: Vec<Buf> = (0..n_layers)
            .map(|_| Buf::zeros(n_heads * max_cap))
            .collect();
        let mut cur_acts: Vec<Buf> = (0..n_layers).map(|_| Buf::zeros(n_heads)).collect();
        let mut ovf_buf = Buf::zeros(1);

        let n_windows = all_tokens.len() / chunk_len;
        let checkpoints: [usize; 8] = [2048, 8192, 32768, 65536, 131072, 262144, 524288, 1048576];
        let mut next_cp = 0usize;
        let mut last_layer_acts = vec![vec![0i32; n_heads]; n_layers];

        println!("=== 1M-Token Persistent Unbounded KV-Merge Saturation (L={}, H={}, D={}, tau={:.2}, max_cap={}) ===",
            n_layers, n_heads, hd, tau, max_cap);
        println!(
            "{:>9} | {:>10} | {:>8} | {:>13} | {:>11} | {:>11}",
            "Tokens", "Avg Nodes", "KV Save%", "Min..Max", "Merge KV GB", "Llama KV GB"
        );

        for w in 0..n_windows {
            let tokens = &all_tokens[w * chunk_len..(w + 1) * chunk_len];
            let l = tokens.len();
            let mut x = if vh == 0 {
                backend::embed_lookup(&self.tok_emb, tokens, d)
            } else {
                let rt = self.cfg.tail_rank.max(64);
                let mut out = Buf::zeros(l * d);
                let mut hp = Vec::new();
                let mut hi = Vec::new();
                let mut tp = Vec::new();
                let mut ti = Vec::new();
                for (pos, &tok) in tokens.iter().enumerate() {
                    let r = self.tok_to_rank[tok];
                    if r < vh {
                        hp.push(pos as i32);
                        hi.push(r as i32);
                    } else {
                        tp.push(pos as i32);
                        ti.push((r - vh) as i32);
                    }
                }
                if !hi.is_empty() {
                    let he = backend::gather_rows(&self.tok_emb, &hi, d);
                    backend::scatter_rows(&he, &hp, &mut out, d);
                }
                if !ti.is_empty() {
                    let te = backend::gather_rows(&self.w_tail, &ti, rt);
                    let tproj = backend::linear(&te, &self.p_tail, ti.len(), rt, d);
                    backend::scatter_rows(&tproj, &tp, &mut out, d);
                }
                out
            };
            let mut v_first: Option<Buf> = None;
            let moe_ref = self.moe_bank.as_ref();
            for (idx, b) in self.blocks.iter_mut().enumerate() {
                let (nx, tape, vr) = Self::forward_block(
                    b,
                    moe_ref,
                    None,
                    &x,
                    1,
                    l,
                    if idx > 0 { v_first.as_ref() } else { None },
                    false,
                    None,
                );
                let k_nope = backend::rmsnorm(&tape.k_raw, &b.k_norm, l * n_heads, hd, 1e-6);
                let acts = backend::probe_1m_step(
                    &k_nope,
                    &mut bank_sums[idx],
                    &mut bank_units[idx],
                    &mut bank_ss[idx],
                    &mut cur_acts[idx],
                    &mut ovf_buf,
                    l,
                    n_heads,
                    hd,
                    max_cap,
                    tau,
                );
                last_layer_acts[idx] = acts;
                x = nx;
                if idx == 0 {
                    v_first = Some(vr);
                }
            }

            let seen = (w + 1) * chunk_len;
            while next_cp < checkpoints.len() && seen >= checkpoints[next_cp] {
                let mut sum_n = 0u64;
                let mut mn = usize::MAX;
                let mut mx = 0usize;
                for la in &last_layer_acts {
                    for &a in la {
                        let au = a as usize;
                        sum_n += au as u64;
                        if au < mn {
                            mn = au;
                        }
                        if au > mx {
                            mx = au;
                        }
                    }
                }
                let avg_n = sum_n as f64 / ((n_layers * n_heads) as f64);
                let save_pct = 100.0 * (1.0 - avg_n / (seen as f64));
                // BF16 KV bytes = 2 (K+V) * sum_nodes_across_all_heads * hd * 2 bytes
                let merge_gb =
                    (2.0 * (sum_n as f64) * (hd as f64) * 2.0) / (1024.0 * 1024.0 * 1024.0);
                let llama_gb =
                    (2.0 * (n_layers * n_heads) as f64 * (seen as f64) * (hd as f64) * 2.0)
                        / (1024.0 * 1024.0 * 1024.0);
                println!(
                    "{:9} | {:10.1} | {:7.2}% | {:5}..{:6} | {:9.3} GB | {:9.3} GB",
                    seen, avg_n, save_pct, mn, mx, merge_gb, llama_gb
                );
                next_cp += 1;
            }
        }

        let ovf_vec = ovf_buf.to_vec();
        let ovf_count = ovf_vec[0].to_bits();
        println!(
            "\nOverflow events (heads hitting max_cap={}): {}",
            max_cap, ovf_count
        );
        println!(
            "=== Per-Layer Avg Nodes at {} Tokens ===",
            n_windows * chunk_len
        );
        for (idx, la) in last_layer_acts.iter().enumerate() {
            let s: usize = la.iter().map(|&a| a as usize).sum();
            let avg = s as f64 / (n_heads as f64);
            let mn = la.iter().copied().min().unwrap_or(0);
            let mx = la.iter().copied().max().unwrap_or(0);
            let save = 100.0 * (1.0 - avg / ((n_windows * chunk_len) as f64));
            println!(
                "  Layer {:2}: avg {:8.1} nodes ({:6.2}% saved) | min..max = {}..{}",
                idx, avg, save, mn, mx
            );
        }
    }

    /// Evaluates continuous 32K stream (16 x 2048 windows): Stateless (reset every 2K) vs Stateful (persistent merged KV bank).
    pub fn eval_stateful_32k(
        &mut self,
        all_tokens: &[usize],
        all_targets: &[usize],
        win_len: usize,
        tau: f32,
    ) {
        let n_wins = all_tokens.len() / win_len;
        let n_layers = self.blocks.len();
        let n_heads = self.blocks[0].n_heads;
        let hd = self.blocks[0].head_dim;
        let d = self.cfg.dim;
        let vh = self.cfg.adaptive_head;
        let max_cap = 16384usize;

        let mut st_bk: Vec<Buf> = (0..n_layers)
            .map(|_| Buf::zeros(n_heads * max_cap * hd))
            .collect();
        let mut st_bv: Vec<Buf> = (0..n_layers)
            .map(|_| Buf::zeros(n_heads * max_cap * hd))
            .collect();
        let mut st_bs: Vec<Buf> = (0..n_layers)
            .map(|_| Buf::zeros(n_heads * max_cap))
            .collect();
        let mut st_bp: Vec<Buf> = (0..n_layers)
            .map(|_| Buf::zeros(n_heads * max_cap))
            .collect();
        let mut st_act: Vec<Buf> = (0..n_layers).map(|_| Buf::zeros(n_heads)).collect();

        println!("=== Experiment 2: Stateful Persistent Cross-Window KV Bank ({} x {} = {} tokens, tau={:.2}) ===",
            n_wins, win_len, n_wins * win_len, tau);
        println!(
            "{:>6} | {:>10} | {:>10} | {:>9}",
            "Window", "Stateless", "Stateful", "Delta"
        );

        let mut sum_sl = 0.0f64;
        let mut sum_st = 0.0f64;
        let mut sum_sl_w1 = 0.0f64;
        let mut sum_st_w1 = 0.0f64;

        for w in 0..n_wins {
            let toks = &all_tokens[w * win_len..(w + 1) * win_len];
            let tgts = &all_targets[w * win_len..(w + 1) * win_len];
            let sl_loss = self.eval_loss(toks, tgts);

            // Stateful forward
            let l = win_len;
            let mut x = if vh == 0 {
                backend::embed_lookup(&self.tok_emb, toks, d)
            } else {
                let rt = self.cfg.tail_rank.max(64);
                let mut out = Buf::zeros(l * d);
                let mut hp = Vec::new();
                let mut hi = Vec::new();
                let mut tp = Vec::new();
                let mut ti = Vec::new();
                for (pos, &tok) in toks.iter().enumerate() {
                    let r = self.tok_to_rank[tok];
                    if r < vh {
                        hp.push(pos as i32);
                        hi.push(r as i32);
                    } else {
                        tp.push(pos as i32);
                        ti.push((r - vh) as i32);
                    }
                }
                if !hi.is_empty() {
                    let he = backend::gather_rows(&self.tok_emb, &hi, d);
                    backend::scatter_rows(&he, &hp, &mut out, d);
                }
                if !ti.is_empty() {
                    let te = backend::gather_rows(&self.w_tail, &ti, rt);
                    let tproj = backend::linear(&te, &self.p_tail, ti.len(), rt, d);
                    backend::scatter_rows(&tproj, &tp, &mut out, d);
                }
                out
            };
            let mut v_first: Option<Buf> = None;
            let t_base = w * win_len;
            for idx in 0..n_layers {
                let b = &self.blocks[idx];
                let h1 = backend::rmsnorm(&x, &b.norm1, l, d, 1e-6);
                let qkv = backend::linear(&h1, &b.qkv_w, l, d, 3 * d);
                let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, l, d);
                let mut v_raw_ret = Buf::uninit(v_raw.len());
                v_raw_ret.copy_range_from(0, &v_raw, 0, v_raw.len());
                let v_eff = if let Some(ref v1) = v_first {
                    let diff = backend::scaled_diff(v1, &v_raw, &b.v_res_alpha, l, d);
                    backend::axpy(&v_raw, &diff, 1.0)
                } else {
                    let mut vc = Buf::uninit(v_raw.len());
                    vc.copy_range_from(0, &v_raw, 0, v_raw.len());
                    vc
                };
                let mut q_rot = backend::rmsnorm(&q_raw, &b.q_norm, l * n_heads, hd, 1e-6);
                let mut k_rot = backend::rmsnorm(&k_raw, &b.k_norm, l * n_heads, hd, 1e-6);
                let o_lm = backend::kvmerge_stateful_fwd(
                    &q_rot,
                    &k_rot,
                    &v_eff,
                    &mut st_bk[idx],
                    &mut st_bv[idx],
                    &mut st_bs[idx],
                    &mut st_bp[idx],
                    &mut st_act[idx],
                    l,
                    n_heads,
                    hd,
                    256,
                    t_base,
                    max_cap,
                    tau,
                );
                backend::rope_inplace_batched(&mut q_rot, 1, l, n_heads, hd, 0, 10000.0);
                backend::rope_inplace_batched(&mut k_rot, 1, l, n_heads, hd, 0, 10000.0);
                let (o_swa, _) = backend::online_sdpa_fwd_lse_batched(
                    &q_rot,
                    &k_rot,
                    &v_eff,
                    1,
                    l,
                    n_heads,
                    hd,
                    Some(b.swa_window),
                );
                let gloc = backend::linear(&h1, &b.gate_loc_w, l, d, n_heads);
                let gglb = backend::linear(&h1, &b.gate_glb_w, l, d, n_heads);
                let g_swa = backend::head_gate_fwd(&o_swa, &gloc, l, n_heads, hd);
                let g_lm = backend::head_gate_fwd(&o_lm, &gglb, l, n_heads, hd);
                let attn_out = backend::axpy(&g_swa, &g_lm, 1.0);
                let proj = backend::linear(&attn_out, &b.out_proj_w, l, d, d);
                let x1 = backend::axpy(&x, &proj, 1.0);
                let h2 = backend::rmsnorm(&x1, &b.norm2, l, d, 1e-6);
                let u = backend::linear(&h2, &b.w1, l, d, b.spec.dense_w);
                let act = backend::relu2(&u);
                let mlp = backend::linear(&act, &b.w2, l, b.spec.dense_w, d);
                x = backend::axpy(&x1, &mlp, 1.0);
                if idx == 0 {
                    v_first = Some(v_raw_ret);
                }
            }
            let h_f = backend::rmsnorm(&x, &self.norm_f, l, d, 1e-6);
            let st_loss = if vh == 0 {
                let logits = backend::linear(&h_f, &self.tok_emb, l, d, self.cfg.vocab_size);
                backend::cross_entropy(&logits, tgts, l, self.cfg.vocab_size).0
            } else {
                let rt = self.cfg.tail_rank.max(64);
                let vt = self.cfg.vocab_size - vh;
                let mut head_tgts = Vec::with_capacity(l);
                let mut tail_pos = Vec::new();
                let mut tail_tgts = Vec::new();
                for (pos, &tgt) in tgts.iter().enumerate() {
                    let r = self.tok_to_rank[tgt];
                    if r < vh {
                        head_tgts.push(r);
                    } else {
                        head_tgts.push(vh);
                        tail_pos.push(pos as i32);
                        tail_tgts.push(r - vh);
                    }
                }
                let logits_h = backend::linear(&h_f, &self.tok_emb, l, d, vh + 1);
                let mut total_loss = backend::cross_entropy(&logits_h, &head_tgts, l, vh + 1).0;
                let n_tail = tail_pos.len();
                if n_tail > 0 {
                    let tail_frac = (n_tail as f32) / (l as f32);
                    let h_tail = backend::gather_rows(&h_f, &tail_pos, d);
                    let z_tail = backend::matmul_nn(&h_tail, &self.p_tail, n_tail, d, rt);
                    let logits_t = backend::linear(&z_tail, &self.w_tail, n_tail, rt, vt);
                    let t_loss = backend::cross_entropy(&logits_t, &tail_tgts, n_tail, vt).0;
                    total_loss += t_loss * tail_frac;
                }
                total_loss
            };

            println!(
                "{:6} | {:10.4} | {:10.4} | {:+9.4}",
                w,
                sl_loss,
                st_loss,
                st_loss - sl_loss
            );
            sum_sl += sl_loss as f64;
            sum_st += st_loss as f64;
            if w > 0 {
                sum_sl_w1 += sl_loss as f64;
                sum_st_w1 += st_loss as f64;
            }
        }
        println!("---------------------------------------------");
        println!(
            "Avg (all {} wins) : Stateless={:.4} | Stateful={:.4} | Delta={:+.4}",
            n_wins,
            sum_sl / n_wins as f64,
            sum_st / n_wins as f64,
            (sum_st - sum_sl) / n_wins as f64
        );
        if n_wins > 1 {
            let n1 = (n_wins - 1) as f64;
            println!(
                "Avg (wins 1..{}) : Stateless={:.4} | Stateful={:.4} | Delta={:+.4}",
                n_wins - 1,
                sum_sl_w1 / n1,
                sum_st_w1 / n1,
                (sum_st_w1 - sum_sl_w1) / n1
            );
        }
    }

    /// Forward pass returning final RMSNorm'd hidden states `[seq_len * dim]` and argmax token predictions `[seq_len]`.
    pub fn collect_hidden_and_preds(&mut self, tokens: &[usize]) -> (Vec<f32>, Vec<usize>) {
        let l = tokens.len();
        let d = self.cfg.dim;
        let v = self.cfg.vocab_size;
        let mut x = backend::embed_lookup(&self.tok_emb, tokens, d);
        let engram_raw = self.engram.as_ref().map(|eg| {
            let ids = hash_engram_ids(tokens, 1, l, eg.n_slots, eg.is_v2);
            gather_engram_raw(eg, &ids, l)
        });
        let mut v_first: Option<Buf> = None;
        let moe_ref = self.moe_bank.as_ref();
        let loop_mode = self.loop_mode;
        let loop_iters = self.loop_iters.max(1);
        for (idx, b) in self.blocks.iter_mut().enumerate() {
            let is_looped = loop_mode != LoopMode::None
                && loop_iters > 1
                && b.attn_kind == AttnKind::MesKv
                && !b.swa_only;
            if is_looped && loop_mode == LoopMode::SharedBank {
                let (nx, tape0, vr) = Self::forward_block_ex(
                    b,
                    moe_ref,
                    engram_raw.as_ref(),
                    &x,
                    1,
                    l,
                    if idx > 0 { v_first.as_ref() } else { None },
                    false,
                    None,
                    MesLoopFwdOpt::SharedWrite,
                );
                x = nx;
                if idx == 0 {
                    v_first = Some(vr);
                }
                let st = tape0.mes_shared_tape.as_ref().unwrap();
                for _ in 1..loop_iters {
                    let (nx_l, _, _) = Self::forward_block_ex(
                        b,
                        moe_ref,
                        engram_raw.as_ref(),
                        &x,
                        1,
                        l,
                        if idx > 0 { v_first.as_ref() } else { None },
                        false,
                        None,
                        MesLoopFwdOpt::SharedRead(st),
                    );
                    x = nx_l;
                }
            } else {
                let (nx, _tape, vr) = Self::forward_block(
                    b,
                    moe_ref,
                    engram_raw.as_ref(),
                    &x,
                    1,
                    l,
                    if idx > 0 { v_first.as_ref() } else { None },
                    false,
                    None,
                );
                x = nx;
                if idx == 0 {
                    v_first = Some(vr);
                }
            }
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, l, d, 1e-6);
        let logits = backend::linear(&h_f, &self.tok_emb, l, d, v);
        let h_host = h_f.to_vec();
        let l_host = logits.to_vec();
        let mut preds = Vec::with_capacity(l);
        for t in 0..l {
            let row = &l_host[t * v..(t + 1) * v];
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &val) in row.iter().enumerate() {
                if val > best_v {
                    best_v = val;
                    best_i = i;
                }
            }
            preds.push(best_i);
        }
        (h_host, preds)
    }

    /// Update ONLY `tok_emb` (frozen backbone $\phi$ for exact Proposition 1 verification).
    pub fn step_head_only(&mut self, lr: f32, wd: f32, max_grad_norm: f32) -> f32 {
        let refs = vec![&self.g_emb];
        let gnorm = if max_grad_norm > 0.0 {
            backend::global_grad_norm(&refs, 1.0)
        } else {
            0.0
        };
        let eff = if max_grad_norm > 0.0 && gnorm > max_grad_norm {
            max_grad_norm / (gnorm + 1e-6)
        } else {
            1.0
        };
        self.step_count += 1;
        let s = self.step_count;
        self.opt_emb
            .step(&mut self.tok_emb, &self.g_emb, lr, wd, s, eff);
        gnorm
    }

    /// Precompute `W_0 @ P` (for `tok_emb`) and `(P @ out_proj_w_0, P @ w2_0)` for every block.
    pub fn snapshot_protected_parts(&self, p_mat: &Buf) -> (Buf, Vec<(Buf, Buf)>) {
        let d = self.cfg.dim;
        let v = self.cfg.vocab_size;
        let w0_emb_p = backend::matmul_nn(&self.tok_emb, p_mat, v, d, d);
        let mut blk_p = Vec::with_capacity(self.blocks.len());
        for b in &self.blocks {
            let out_p = backend::matmul_nn(p_mat, &b.out_proj_w, d, d, d);
            let w2_p = backend::matmul_nn(p_mat, &b.w2, d, d, b.spec.dense_w);
            blk_p.push((out_p, w2_p));
        }
        (w0_emb_p, blk_p)
    }

    /// Exact post-step projection: `W <- W_0 P + W P_perp`, guaranteeing `(W - W_0) Q = 0`
    /// to machine precision even under AdamW / Muon preconditioning.
    pub fn project_weights_toward(
        &mut self,
        w0_emb_p: &Buf,
        p_perp: &Buf,
        w0_blocks_p: Option<&[(Buf, Buf)]>,
    ) {
        let d = self.cfg.dim;
        let v = self.cfg.vocab_size;
        let emb_free = backend::matmul_nn(&self.tok_emb, p_perp, v, d, d);
        self.tok_emb = backend::axpy(w0_emb_p, &emb_free, 1.0);
        if let Some(blk_p) = w0_blocks_p {
            for (b, (out_p, w2_p)) in self.blocks.iter_mut().zip(blk_p.iter()) {
                let out_free = backend::matmul_nn(p_perp, &b.out_proj_w, d, d, d);
                b.out_proj_w = backend::axpy(out_p, &out_free, 1.0);
                let w2_free = backend::matmul_nn(p_perp, &b.w2, d, d, b.spec.dense_w);
                b.w2 = backend::axpy(w2_p, &w2_free, 1.0);
            }
        }
    }
}
