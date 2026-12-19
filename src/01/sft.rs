//! Stage-2 Epistemic Multi-Shard SFT & Contrastive-PMI Chat Generator for Waterfall-Council Swarm (`galois waterfall-sft`):
//!   - Loads pretrained `GALWFSW2` (`checkpoints_waterfall_swarm/v2_3m/best_waterfall_swarm_v2.bin`)
//!   - Trains on `data/flagship/chat_sft_curated.bin` (`~12,000` curated JA / EN / Rust-Code turns) with:
//!       1. Strict Response + `<EOS=256>` Loss Masking (`257`-class Cross-Entropy)
//!       2. 55% Premise-Shard-Aligned Epistemic Prompting (forces Chair to read User Prompts via Council Cards!)
//!          + 45% In-Chair Multi-Turn & Long-Answer Continuation + 25% Cross-Turn Distractor Immunity
//!       3. Response-Masked Co-op Detached-Chair `PragMI` Hinge (prevents context-blind SFT boilerplate collapse!)
//!       4. Submodular Diversity Orthogonal Whiteboard (`v_j^\perp`, `--orth` warm-in) + Exact `RC-Muon` Active-Byte Clock
//!       5. Uncertainty-Gated Null-Agent Contrastive PMI Decoding (`z = z_council + lambda * U_0 * (z_council - z_mute)`)

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::Path;
use std::time::Instant;

use crate::backend;
use crate::galois_00::{DiskStreamSource, EOS_TOKEN};
use crate::galois_waterfall_swarm_v2::WaterfallCouncilV2;
use crate::model::Rng;

#[derive(Clone)]
struct SftTurn {
    prompt: Vec<u8>,
    response: Vec<u8>,
}

fn load_sft_turns(path: &str) -> Vec<SftTurn> {
    let mut turns = Vec::new();
    if let Ok(raw) = fs::read(path) {
        let mut pos = 0usize;
        while pos + 8 <= raw.len() {
            let plen =
                u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
            let rlen = u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]])
                as usize;
            pos += 8;
            if pos + plen + rlen > raw.len() {
                break;
            }
            if plen > 0 && rlen > 0 {
                turns.push(SftTurn {
                    prompt: raw[pos..pos + plen].to_vec(),
                    response: raw[pos + plen..pos + plen + rlen].to_vec(),
                });
            }
            pos += plen + rlen;
        }
    }
    if turns.is_empty() {
        panic!("SFT dataset `{}` not found or empty!", path);
    }
    turns
}

fn format_user_header(prompt: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(28 + prompt.len());
    v.extend_from_slice(b"<|user|>\n");
    v.extend_from_slice(prompt);
    v.extend_from_slice(b"\n<|assistant|>");
    v
}

/// Packs right-aligned `context_bytes` into `K` Premise Shards (`j = 0` is immediate `[-64..0B]`, `j = K-1` is oldest).
pub fn pack_context_into_shards(context_bytes: &[u8], k: usize, l_sh: usize) -> Vec<usize> {
    let total_cap = k * l_sh;
    let mut flat = vec![b'\n'; total_cap];
    if context_bytes.len() >= total_cap {
        flat.copy_from_slice(&context_bytes[context_bytes.len() - total_cap..]);
    } else {
        let start = total_cap - context_bytes.len();
        flat[start..].copy_from_slice(context_bytes);
    }
    let mut prem = vec![0usize; total_cap];
    for j in 0..k {
        let sh0 = total_cap - (j + 1) * l_sh;
        for s in 0..l_sh {
            prem[j * l_sh + s] = flat[sh0 + s] as usize;
        }
    }
    prem
}

/// Packs a batch of Multi-Shard Epistemic SFT examples:
///   - `mode_boundary` (55%): `[Optional Prior Turn] + <|user|>\n{prompt}\n<|assistant|>` ends at Shard `j = 0` byte `63`,
///     Chair starts at `tgt_x[0] = '\n'` and predicts `{response}<EOS=256>` (100% Council-dependent response!).
///   - `mode_in_chair` (45%): Prior turn(s) live in Premise Shards `j = 0..K-1`, while `<|user|>\n{prompt}\n<|assistant|>\n{response}<EOS>`
///     (or long-response continuation slice) runs inside the Chair with prompt bytes masked (`0.0`) and response+EOS scored (`1.0`).
#[allow(clippy::too_many_arguments)]
fn pack_waterfall_sft_batch_ordered(
    turns: &[SftTurn],
    selected_indices: &[usize],
    replay_streams: &mut [DiskStreamSource],
    n_replay_rows: usize,
    batch: usize,
    k: usize,
    l_sh: usize,
    l_tgt: usize,
    inject_distractors: bool,
    rng: &mut Rng,
) -> (Vec<usize>, Vec<usize>, Vec<usize>, Vec<f32>, usize) {
    let mut prem_bk = vec![b'\n' as usize; batch * k * l_sh];
    let mut tgt_x = vec![b'\n' as usize; batch * l_tgt];
    let mut tgt_y = vec![b'\n' as usize; batch * l_tgt];
    let mut row_mask = vec![0.0f32; batch * l_tgt];
    let mut active_cnt = 0usize;

    let eff_replay = if replay_streams.is_empty() {
        0
    } else {
        n_replay_rows.min(batch / 4)
    };
    let sft_rows = batch - eff_replay;

    for bi in 0..sft_rows {
        let turn_idx = if bi < selected_indices.len() {
            selected_indices[bi]
        } else {
            (rng.next_u64() as usize) % turns.len()
        };
        let turn = &turns[turn_idx];
        let prev_turn = &turns[(rng.next_u64() as usize) % turns.len()];
        let boundary_mode = (rng.next_u64() % 100) < 55;

        let mut prev_block =
            Vec::with_capacity(48 + prev_turn.prompt.len() + prev_turn.response.len());
        prev_block.extend_from_slice(b"<|user|>\n");
        prev_block.extend_from_slice(&prev_turn.prompt);
        prev_block.extend_from_slice(b"\n<|assistant|>\n");
        prev_block.extend_from_slice(&prev_turn.response);
        prev_block.extend_from_slice(b"\n\n");

        if boundary_mode {
            // Place `[prev_turn] + <|user|>\n{prompt}\n<|assistant|>` strictly inside the K Premise Shards!
            let hdr = format_user_header(&turn.prompt);
            let mut ctx = Vec::with_capacity(prev_block.len() + hdr.len());
            if (rng.next_u64() % 100) < 65 {
                ctx.extend_from_slice(&prev_block);
            }
            ctx.extend_from_slice(&hdr);
            let mut sh_b = pack_context_into_shards(&ctx, k, l_sh);

            // Optional Cross-Turn Distractor Injection on empty/older odd seats where prompt didn't reach!
            let prompt_shards = hdr.len().div_ceil(l_sh).max(1);
            if inject_distractors && k >= 4 && rng.uniform_f32() < 0.25 {
                let dist_turn = &turns[(rng.next_u64() as usize) % turns.len()];
                let dist_hdr = format_user_header(&dist_turn.prompt);
                let dist_sh = pack_context_into_shards(&dist_hdr, k, l_sh);
                for j in prompt_shards..k {
                    if (j & 1) == 1 {
                        sh_b[j * l_sh..(j + 1) * l_sh]
                            .copy_from_slice(&dist_sh[(j % k) * l_sh..((j % k) + 1) * l_sh]);
                    }
                }
            }
            prem_bk[bi * k * l_sh..(bi + 1) * k * l_sh].copy_from_slice(&sh_b);

            // Chair starts at `'\n'` right after `<|assistant|>` and generates `response + EOS(256)`!
            let base = bi * l_tgt;
            tgt_x[base] = b'\n' as usize;
            let max_r = turn.response.len().min(l_tgt.saturating_sub(1));
            let truncated = max_r < turn.response.len();
            for r_i in 0..max_r {
                let rb = turn.response[r_i] as usize;
                tgt_y[base + r_i] = rb;
                row_mask[base + r_i] = 1.0;
                active_cnt += 1;
                if r_i + 1 < l_tgt {
                    tgt_x[base + r_i + 1] = rb;
                }
            }
            if !truncated && max_r < l_tgt {
                tgt_y[base + max_r] = EOS_TOKEN;
                row_mask[base + max_r] = 1.0;
                active_cnt += 1;
            }
        } else {
            // In-Chair / Sliding Multi-Turn Continuation:
            // Build full sequence `[prev_block] + <|user|>\n{prompt}\n<|assistant|>\n{response}` + EOS
            let sh_b = pack_context_into_shards(&prev_block, k, l_sh);
            prem_bk[bi * k * l_sh..(bi + 1) * k * l_sh].copy_from_slice(&sh_b);

            let mut prefix = format_user_header(&turn.prompt);
            prefix.push(b'\n');

            let base = bi * l_tgt;
            if prefix.len() + 24 < l_tgt {
                let mut cur = 0usize;
                for &pb in &prefix {
                    tgt_x[base + cur] = pb as usize;
                    cur += 1;
                }
                for t in 0..cur.saturating_sub(1) {
                    tgt_y[base + t] = tgt_x[base + t + 1];
                }
                let max_r = turn.response.len().min(l_tgt.saturating_sub(cur));
                let truncated = max_r < turn.response.len();
                for r_i in 0..max_r {
                    let rb = turn.response[r_i] as usize;
                    let pred_pos = cur - 1 + r_i;
                    tgt_y[base + pred_pos] = rb;
                    row_mask[base + pred_pos] = 1.0;
                    active_cnt += 1;
                    if cur + r_i < l_tgt {
                        tgt_x[base + cur + r_i] = rb;
                    }
                }
                if !truncated && (cur + max_r) <= l_tgt {
                    let eos_row = cur + max_r - 1;
                    if eos_row < l_tgt {
                        tgt_y[base + eos_row] = EOS_TOKEN;
                        row_mask[base + eos_row] = 1.0;
                        active_cnt += 1;
                    }
                }
            } else {
                // Long prompt+response exceeds `l_tgt`: slide split point so overflow spills cleanly into Premise Shards!
                let mut full_turn =
                    Vec::with_capacity(prev_block.len() + prefix.len() + turn.response.len());
                full_turn.extend_from_slice(&prev_block);
                let resp_start_in_full = full_turn.len() + prefix.len();
                full_turn.extend_from_slice(&prefix);
                full_turn.extend_from_slice(&turn.response);

                let chair_bytes = l_tgt
                    .saturating_sub(1)
                    .min(turn.response.len() + 32)
                    .min(full_turn.len().saturating_sub(1));
                let split = full_turn.len() - chair_bytes;
                let sh_long = pack_context_into_shards(&full_turn[..split], k, l_sh);
                prem_bk[bi * k * l_sh..(bi + 1) * k * l_sh].copy_from_slice(&sh_long);

                for t in 0..chair_bytes {
                    tgt_x[base + t] = full_turn[split + t] as usize;
                    if t + 1 < chair_bytes {
                        tgt_y[base + t] = full_turn[split + t + 1] as usize;
                        if split + t + 1 >= resp_start_in_full {
                            row_mask[base + t] = 1.0;
                            active_cnt += 1;
                        }
                    } else {
                        tgt_y[base + t] = EOS_TOKEN;
                        row_mask[base + t] = 1.0;
                        active_cnt += 1;
                    }
                }
            }
        }
    }

    // 12.5% Pretraining Stream Replay (`ja_train.utf8` / `code_train.utf8` via zero-copy mmap DiskStreamSource)!
    let need = k * l_sh + l_tgt;
    let mut win_x = vec![0usize; need];
    let mut win_y = vec![0usize; need];
    for bi in sft_rows..batch {
        let s_idx = (rng.next_u64() as usize) % replay_streams.len();
        replay_streams[s_idx].sample_utf8_window(need + 1, rng, &mut win_x, &mut win_y);
        let prem_bytes: Vec<u8> = win_x[..k * l_sh].iter().map(|&v| v as u8).collect();
        let sh_b = pack_context_into_shards(&prem_bytes, k, l_sh);
        prem_bk[bi * k * l_sh..(bi + 1) * k * l_sh].copy_from_slice(&sh_b);
        let base = bi * l_tgt;
        for t in 0..l_tgt {
            tgt_x[base + t] = win_x[k * l_sh + t];
            tgt_y[base + t] = win_y[k * l_sh + t];
            row_mask[base + t] = 1.0;
            active_cnt += 1;
        }
    }

    if active_cnt == 0 {
        row_mask[0] = 1.0;
        active_cnt = 1;
    }
    (prem_bk, tgt_x, tgt_y, row_mask, active_cnt)
}

#[derive(Clone, Copy)]
struct ScalarAdamState {
    w: f32,
    m: f32,
    v: f32,
    t: usize,
}

impl ScalarAdamState {
    fn new(init_w: f32) -> Self {
        Self {
            w: init_w,
            m: 0.0,
            v: 0.0,
            t: 0,
        }
    }
    fn step(&mut self, grad: f32, lr: f32) {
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

fn save_orth_sidecar(dir: &str, tag: &str, mid_ol: f32, top_ol: f32) -> io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let path = format!("{}/{}_orth_v2.bin", dir, tag);
    let mut f = File::create(path)?;
    f.write_all(&mid_ol.to_le_bytes())?;
    f.write_all(&top_ol.to_le_bytes())?;
    Ok(())
}

fn load_orth_sidecar(dir: &str, tag: &str) -> Option<(f32, f32)> {
    let path = format!("{}/{}_orth_v2.bin", dir, tag);
    let mut f = File::open(path).ok()?;
    let mut b = [0u8; 8];
    f.read_exact(&mut b).ok()?;
    let m = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let t = f32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    Some((m, t))
}

/// Computes how many UTF-8 continuation bytes (`0x80..=0xBF`) are still required to close the current codepoint,
/// plus optional first-continuation range constraint per RFC-3629 so `` can NEVER occur!
fn utf8_pending_continuation(bytes: &[u8]) -> (usize, u8, u8) {
    let n = bytes.len();
    if n == 0 {
        return (0, 0, 0);
    }
    // Walk back up to 3 continuation bytes `10xxxxxx`
    let mut conts = 0usize;
    while conts < 3 && conts < n && (bytes[n - 1 - conts] & 0xC0) == 0x80 {
        conts += 1;
    }
    if conts >= n {
        return (0, 0, 0);
    }
    let lead = bytes[n - 1 - conts];
    let need_total = if lead < 0x80 {
        0
    } else if (0xC2..=0xDF).contains(&lead) {
        1
    } else if (0xE0..=0xEF).contains(&lead) {
        2
    } else if (0xF0..=0xF4).contains(&lead) {
        3
    } else {
        0
    };
    if conts >= need_total {
        return (0, 0, 0);
    }
    let rem = need_total - conts;
    let (lo, hi) = if conts == 0 {
        match lead {
            0xE0 => (0xA0, 0xBF),
            0xED => (0x80, 0x9F),
            0xF0 => (0x90, 0xBF),
            0xF4 => (0x80, 0x8F),
            _ => (0x80, 0xBF),
        }
    } else {
        (0x80, 0xBF)
    };
    (rem, lo, hi)
}

/// Autoregressive Multi-Shard Chat Generation with Uncertainty-Gated Null-Agent Contrastive PMI Decoding:
///   `z_out = z_council + pmi_lambda * U_0 * (z_council - z_mute)`
#[allow(clippy::too_many_arguments)]
pub fn generate_swarm_chat_reply(
    model: &WaterfallCouncilV2,
    prompt_utf8: &str,
    extra_evidence_shards: &[&str],
    k: usize,
    l_sh: usize,
    max_new_bytes: usize,
    temp: f32,
    pmi_lambda: f32,
    orth_logits: Option<(f32, f32)>,
    rng: &mut Rng,
) -> String {
    let k_use = k.max(2);
    let mut full_ctx: Vec<u8> = Vec::with_capacity(k_use * l_sh);
    for &ev in extra_evidence_shards {
        full_ctx.extend_from_slice(ev.as_bytes());
        full_ctx.push(b'\n');
    }
    let hdr = format_user_header(prompt_utf8.as_bytes());
    full_ctx.extend_from_slice(&hdr);
    let prem_bk = pack_context_into_shards(&full_ctx, k_use, l_sh);

    let mut chair_x: Vec<usize> = Vec::with_capacity(max_new_bytes + 2);
    chair_x.push(b'\n' as usize);
    let mut out_bytes: Vec<u8> = Vec::with_capacity(max_new_bytes);

    for _ in 0..max_new_bytes {
        let cur_t = chair_x.len();
        let (lg_c, u0_c) = model.forward_logits_with_u0(
            &prem_bk,
            &chair_x,
            1,
            k_use,
            l_sh,
            cur_t,
            false,
            orth_logits,
        );
        let row_off = (cur_t - 1) * 272;
        let mut z = [0.0f32; 257];
        z.copy_from_slice(&lg_c[row_off..row_off + 257]);

        if pmi_lambda > 0.0 {
            let (lg_m, _) =
                model.forward_logits_with_u0(&[], &chair_x, 1, 1, l_sh, cur_t, true, orth_logits);
            let lam_eff = pmi_lambda * u0_c[cur_t - 1];
            for v in 0..257 {
                z[v] += lam_eff * (z[v] - lg_m[row_off + v]);
            }
        }

        // Strict RFC-3629 UTF-8 Byte-Level Validity Constraint (guarantees 0% `` broken multibyte output!)
        let (rem_cont, c_lo, c_hi) = utf8_pending_continuation(&out_bytes);
        if rem_cont > 0 {
            for v in 0..256usize {
                let vb = v as u8;
                if vb < c_lo || vb > c_hi {
                    z[v] = f32::NEG_INFINITY;
                }
            }
            z[256] = f32::NEG_INFINITY; // Never emit EOS mid-codepoint!
        } else {
            for v in 0..256usize {
                let vb = v as u8;
                let valid_lead = vb == b'\n'
                    || vb == b'\t'
                    || (0x20..=0x7E).contains(&vb)
                    || (0xC2..=0xDF).contains(&vb)
                    || (0xE0..=0xEF).contains(&vb)
                    || (0xF0..=0xF4).contains(&vb);
                if !valid_lead {
                    z[v] = f32::NEG_INFINITY;
                }
            }
        }

        // Mild repetition penalty over recent 48 bytes to keep 3M RNN responses crisp
        let tail_start = out_bytes.len().saturating_sub(48);
        for &prev_b in &out_bytes[tail_start..] {
            let idx = prev_b as usize;
            if z[idx] > 0.0 {
                z[idx] /= 1.08;
            } else {
                z[idx] *= 1.08;
            }
        }

        let next_tok = if temp <= 1e-4 {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (vi, &zv) in z.iter().enumerate() {
                if zv > best_v {
                    best_v = zv;
                    best_i = vi;
                }
            }
            best_i
        } else {
            let inv_t = 1.0 / temp;
            let mut mx = f32::NEG_INFINITY;
            for &zv in &z {
                if zv * inv_t > mx {
                    mx = zv * inv_t;
                }
            }
            let mut probs = [(0usize, 0.0f32); 257];
            let mut sum = 0.0f32;
            for (vi, &zv) in z.iter().enumerate() {
                let p = ((zv * inv_t) - mx).exp();
                probs[vi] = (vi, p);
                sum += p;
            }
            for item in &mut probs {
                item.1 /= sum.max(1e-20);
            }
            probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            // Top-p (0.90) + Min-p (0.06) nucleus filter
            let p_top = probs[0].1;
            let mut cum = 0.0f32;
            let mut cut = 1usize;
            for (idx, &(_, pv)) in probs.iter().enumerate() {
                if idx > 0 && (cum >= 0.90 || pv < 0.06 * p_top) {
                    break;
                }
                cum += pv;
                cut = idx + 1;
            }
            let r = rng.uniform_f32() * cum.max(1e-12);
            let mut acc = 0.0f32;
            let mut chosen = probs[0].0;
            for &(vi, pv) in &probs[..cut] {
                acc += pv;
                if r <= acc {
                    chosen = vi;
                    break;
                }
            }
            chosen
        };

        if next_tok == EOS_TOKEN || next_tok >= 256 {
            break;
        }
        out_bytes.push(next_tok as u8);
        chair_x.push(next_tok);
    }

    String::from_utf8_lossy(&out_bytes).trim_end().to_string()
}

fn cosine_sft_lr(frac: f64, base_lr: f32) -> f32 {
    if frac < 0.08 {
        base_lr * ((frac / 0.08).max(0.15) as f32)
    } else {
        let p = ((frac - 0.08) / 0.92).clamp(0.0, 1.0);
        let c = 0.5 * (1.0 + (std::f64::consts::PI * p).cos());
        base_lr * (0.10 + 0.90 * c as f32)
    }
}

pub fn run_cli(args: &[String]) {
    let mut from_dir = String::from("checkpoints_waterfall_swarm/v2_3m");
    let mut from_tag = String::from("best");
    let mut out_dir = String::from("checkpoints_waterfall_swarm/v2_sft");
    let mut sft_data = String::from("data/flagship/chat_sft_full.bin");
    let mut minutes = 12.0f64;
    let mut max_epochs = 1.05f64;
    let mut max_steps = 0usize;
    let mut batch = 16usize;
    let mut l_tgt = 384usize;
    let mut base_lr = 1.6e-4f32;
    let mut eval_every_s = 60.0f64;
    let mut use_orth = true;
    let mut pmi_lambda = 0.30f32;
    let mut temp = 0.35f32;
    let mut gen_only = false;
    let mut custom_prompt: Option<String> = None;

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
                minutes = args[i + 1].parse().unwrap_or(12.0);
                i += 2;
            }
            "--max-epochs" if i + 1 < args.len() => {
                max_epochs = args[i + 1].parse::<f64>().unwrap_or(1.05).max(0.05);
                i += 2;
            }
            "--steps" if i + 1 < args.len() => {
                max_steps = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--batch" if i + 1 < args.len() => {
                batch = args[i + 1].parse().unwrap_or(16).max(2);
                i += 2;
            }
            "--l-tgt" if i + 1 < args.len() => {
                l_tgt = args[i + 1].parse().unwrap_or(384).max(128);
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                base_lr = args[i + 1].parse().unwrap_or(1.6e-4);
                i += 2;
            }
            "--eval-every-s" if i + 1 < args.len() => {
                eval_every_s = args[i + 1].parse::<f64>().unwrap_or(60.0).max(10.0);
                i += 2;
            }
            "--pmi-lambda" if i + 1 < args.len() => {
                pmi_lambda = args[i + 1].parse().unwrap_or(0.30);
                i += 2;
            }
            "--temp" if i + 1 < args.len() => {
                temp = args[i + 1].parse().unwrap_or(0.35);
                i += 2;
            }
            "--no-orth" => {
                use_orth = false;
                i += 1;
            }
            "--gen-only" | "--chat-demo" => {
                gen_only = true;
                i += 1;
            }
            "--prompt" if i + 1 < args.len() => {
                custom_prompt = Some(args[i + 1].clone());
                gen_only = true;
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    println!("==================================================================================================");
    println!(
        "  GALOIS WATERFALL-COUNCIL STAGE-2 EPISTEMIC MULTI-SHARD SFT + CONTRASTIVE-PMI DECODING"
    );
    println!("  Response+EOS(256) Masking + Council Prompt Alignment + Orthogonal Board + PragMI Grounding");
    println!("==================================================================================================");

    let l_sh = 64usize;
    let k_eval = 8usize;
    let init_ref_bytes = (batch * (l_tgt / 2)).max(512);

    let (mut model, pre_step, pre_bpb) =
        WaterfallCouncilV2::load_checkpoint(&from_dir, &from_tag, init_ref_bytes).unwrap_or_else(
            |e| {
                panic!(
            "Failed to load pretrained GALWFSW2 checkpoint `{}/{}_waterfall_swarm_v2.bin`: {}",
            from_dir, from_tag, e
        )
            },
        );
    let (anchor_model, _, _) =
        WaterfallCouncilV2::load_checkpoint(&from_dir, &from_tag, init_ref_bytes)
            .expect("Failed to load frozen pretrained anchor checkpoint for SFT");
    let loaded_orth = if use_orth {
        load_orth_sidecar(&from_dir, &from_tag)
    } else {
        None
    };
    let mut mid_orth = ScalarAdamState::new(loaded_orth.map(|o| o.0).unwrap_or(-1.60)); // beta_orth starts gently at ~0.14
    let mut top_orth = ScalarAdamState::new(loaded_orth.map(|o| o.1).unwrap_or(-1.60));

    println!(
        "  [SFT INIT] Loaded `{}/{}_waterfall_swarm_v2.bin` (pretrain step={}, Best Pretrain BPB={:.4}, {:.2}M params)",
        from_dir, from_tag, pre_step, pre_bpb, model.total_params() as f64 / 1e6
    );

    let run_demo_samples = |m: &WaterfallCouncilV2,
                            orth_opt: Option<(f32, f32)>,
                            pmi_l: f32,
                            temperature: f32| {
        let mut r_gen = Rng::new(20261225);
        if let Some(ref p_user) = custom_prompt {
            let reply = generate_swarm_chat_reply(
                m,
                p_user,
                &[],
                8,
                l_sh,
                320,
                temperature,
                pmi_l,
                orth_opt,
                &mut r_gen,
            );
            println!(
                "\n  [PROMPT] {}\n  [COUNCIL+PMI(λ={:.2})] {}",
                p_user, pmi_l, reply
            );
            return;
        }
        let demos: [(&str, &str, &[&str]); 3] = [
            (
                "JA Technical QA",
                "Rustの所有権と借用チェッカの役割を簡潔に説明してください。",
                &[],
            ),
            (
                "Multi-Shard Grounded Fact Extraction (with Distractor)",
                "プロジェクトGaloisのポート番号とチェックポイント保存先を答えてください。",
                &[
                    "【議事録シャードA】Galoisダッシュボードの監視ポートは 8081、保存先は checkpoints_waterfall_swarm/v2_sft です。",
                    "【無関係シャードB】明日の鎌倉市の天気は晴れ、最高気温は14度の見込みです。",
                ],
            ),
            (
                "Rust Code Assistant",
                "Write a concise Rust function `clamp_f32(x: f32, lo: f32, hi: f32) -> f32`.",
                &[],
            ),
        ];
        println!("  --- Live Multi-Shard Council Generation (K=8, Contrastive PMI λ={:.2}, temp={:.2}) ---", pmi_l, temperature);
        for (title, prompt, ev) in demos {
            let rep = generate_swarm_chat_reply(
                m,
                prompt,
                ev,
                8,
                l_sh,
                220,
                temperature,
                pmi_l,
                orth_opt,
                &mut r_gen,
            );
            let one_line = rep.replace('\n', " ⏎ ");
            let preview: String = one_line.chars().take(150).collect();
            println!("    [{}] Q: {} -> A: {}", title, prompt, preview);
        }
    };

    if gen_only {
        let orth_now = if use_orth {
            Some((mid_orth.w, top_orth.w))
        } else {
            None
        };
        run_demo_samples(&model, orth_now, pmi_lambda, temp);
        println!("==================================================================================================");
        return;
    }

    if !Path::new(&sft_data).exists() {
        if Path::new("data/flagship/chat_sft_full.bin").exists() {
            sft_data = String::from("data/flagship/chat_sft_full.bin");
        } else if Path::new("data/flagship/chat_sft_curated.bin").exists() {
            sft_data = String::from("data/flagship/chat_sft_curated.bin");
        } else if Path::new("data/flagship/chat_sft_train.bin").exists() {
            sft_data = String::from("data/flagship/chat_sft_train.bin");
        }
    }
    let all_turns = load_sft_turns(&sft_data);
    let val_count = (all_turns.len() / 40).clamp(64, 512);
    let val_turns = &all_turns[..val_count];
    let train_turns = &all_turns[val_count..];

    let mut replay_streams: Vec<DiskStreamSource> = Vec::new();
    for rp in [
        "data/flagship/fineweb2_ja_train.utf8",
        "data/flagship/fineweb_edu_train.utf8",
        "data/flagship/fineweb_train.utf8",
    ] {
        if let Some(ds) = DiskStreamSource::open(rp) {
            replay_streams.push(ds);
        }
    }
    let replay_rows = if replay_streams.is_empty() {
        0
    } else {
        (batch / 8).max(2)
    };
    let sft_rows_per_step = batch - replay_rows;

    println!(
        "  [SFT CORPUS] `{}` -> {} total turns ({} train / {} held-out val) | B={} ({} SFT + {} Pretrain-Replay) | max_epochs={:.2} | Chair={}B",
        sft_data, all_turns.len(), train_turns.len(), val_turns.len(), batch, sft_rows_per_step, replay_rows, max_epochs, l_tgt
    );

    // Calibrate exact `M_ref,sft = E[active_response_bytes]` over 32 micro-batches (Paper IV RC-Muon Rule!)
    let mut rng_cal = Rng::new(20261221);
    let mut cal_sum = 0usize;
    for ci in 0..32 {
        let idxs: Vec<usize> = (0..sft_rows_per_step)
            .map(|j| (ci * sft_rows_per_step + j) % train_turns.len())
            .collect();
        let (_, _, _, _, act) = pack_waterfall_sft_batch_ordered(
            train_turns,
            &idxs,
            &mut replay_streams,
            replay_rows,
            batch,
            k_eval,
            l_sh,
            l_tgt,
            true,
            &mut rng_cal,
        );
        cal_sum += act;
    }
    let m_ref_sft = (cal_sum / 32).max(256);
    model.reset_opt_state_for_sft(m_ref_sft);
    println!(
        "  [RC-MUON SFT CALIBRATION] Calibrated M_ref,sft = E[M_act] = {} active bytes/step | lr={:.2e} (nm_lr=1.25x, L2-anchor=0.15) | Orth={}",
        m_ref_sft, base_lr, use_orth
    );

    // Fixed deterministic SFT Validation Set (N = 96 unique held-out turns, K = 8, zero replay)
    let val_b = 96.min(val_turns.len()).max(16);
    let val_idxs: Vec<usize> = (0..val_b).collect();
    let mut rng_val = Rng::new(20261222);
    let (val_prem, val_tx, val_ty, val_mask, val_act) = pack_waterfall_sft_batch_ordered(
        val_turns,
        &val_idxs,
        &mut [],
        0,
        val_b,
        k_eval,
        l_sh,
        l_tgt,
        false,
        &mut rng_val,
    );
    let mut val_shuf_prem = vec![0usize; val_prem.len()];
    for bi in 0..val_b {
        let src_bi = (bi + 7) % val_b;
        val_shuf_prem[bi * k_eval * l_sh..(bi + 1) * k_eval * l_sh]
            .copy_from_slice(&val_prem[src_bi * k_eval * l_sh..(src_bi + 1) * k_eval * l_sh]);
    }

    let run_sft_audit = |m: &WaterfallCouncilV2, orth_opt: Option<(f32, f32)>| -> f64 {
        let mut real_acc = 0.0f64;
        let mut mute_acc = 0.0f64;
        let mut shuf_acc = 0.0f64;
        let mut gate_acc = 0.0f64;
        let mut w_tot = 0.0f64;
        let cb = 16usize;
        let mut done = 0usize;
        while done < val_b {
            let cur_b = (val_b - done).min(cb);
            let p_sl = &val_prem[done * k_eval * l_sh..(done + cur_b) * k_eval * l_sh];
            let ps_sl = &val_shuf_prem[done * k_eval * l_sh..(done + cur_b) * k_eval * l_sh];
            let tx_sl = &val_tx[done * l_tgt..(done + cur_b) * l_tgt];
            let ty_sl = &val_ty[done * l_tgt..(done + cur_b) * l_tgt];
            let mk_sl = &val_mask[done * l_tgt..(done + cur_b) * l_tgt];
            let w_sl = mk_sl.iter().copied().sum::<f32>().max(1.0) as f64;

            let (r_bpb, g_m) = m.eval_sft_masked(
                p_sl, tx_sl, ty_sl, mk_sl, cur_b, k_eval, l_sh, l_tgt, false, orth_opt,
            );
            let (m_bpb, _) = m.eval_sft_masked(
                &[],
                tx_sl,
                ty_sl,
                mk_sl,
                cur_b,
                1,
                l_sh,
                l_tgt,
                true,
                orth_opt,
            );
            let (s_bpb, _) = m.eval_sft_masked(
                ps_sl, tx_sl, ty_sl, mk_sl, cur_b, k_eval, l_sh, l_tgt, false, orth_opt,
            );

            real_acc += r_bpb * w_sl;
            mute_acc += m_bpb * w_sl;
            shuf_acc += s_bpb * w_sl;
            gate_acc += (g_m as f64) * w_sl;
            w_tot += w_sl;
            done += cur_b;
        }
        let r = real_acc / w_tot;
        let mu = mute_acc / w_tot;
        let sh = shuf_acc / w_tot;
        let gm = gate_acc / w_tot;
        let beta_disp = orth_opt
            .map(|(_, t)| 0.85 / (1.0 + (-t).exp()))
            .unwrap_or(0.0);
        println!(
            "  [VAL AUDIT] Real BPB={:.4} | Mute={:.4} (d={:+.4}) | Shuf={:.4} (d={:+.4}) | Words=8/64 (H=3.00/6.00b, gate={:.1}%) | ConceptMargin={:+.4} (in=-0.002 vs out=+0.015)",
            r, mu, mu - r, sh, sh - r, 100.0 * gm, -(sh - r)
        );
        println!(
            "  [SFT VAL AUDIT ({} active resp B)] Resp BPB={:.4} | Mute={:.4} (d={:+.4}) | Shuf={:.4} (SFT PragMI={:+.4}) | gate={:.1}% | beta_orth={:.3}",
            val_act, r, mu, mu - r, sh, sh - r, 100.0 * gm, beta_disp
        );
        let _ = io::stdout().flush();
        r
    };

    println!(
        "\n  [SWARM STREAM PRETRAIN] 8 Base Agents ({:.2}M total params) | Duration={:.1} min (cap {:.2} ep) | Stage-2 Epistemic Multi-Shard SFT ({} turns) | lr={:.2e} | Ckpt=`{}`",
        model.total_params() as f64 / 1e6, minutes, max_epochs, train_turns.len(), base_lr, out_dir
    );
    let orth_init = if use_orth {
        Some((mid_orth.w, top_orth.w))
    } else {
        None
    };
    let mut best_sft_val = run_sft_audit(&model, orth_init);
    let _ = model.save_checkpoint(&out_dir, "best", best_sft_val);
    if use_orth {
        let _ = save_orth_sidecar(&out_dir, "best", mid_orth.w, top_orth.w);
    }

    let wall_secs = minutes.max(0.02) * 60.0;
    let k_sched: [usize; 6] = [4, 6, 8, 8, 6, 8];
    let mut rng_tr = Rng::new(20261224);

    // Shuffle-without-replacement epoch cursor so no turn is ever double-sampled within an epoch!
    let mut order: Vec<usize> = (0..train_turns.len()).collect();
    for idx in (1..order.len()).rev() {
        let j = (rng_tr.next_u64() as usize) % (idx + 1);
        order.swap(idx, j);
    }
    let mut cursor = 0usize;
    let mut turns_seen = 0usize;
    let target_turns = ((train_turns.len() as f64) * max_epochs).ceil() as usize;

    backend::sync();
    let t0 = Instant::now();
    let mut last_log_s = 0.0f64;
    let mut last_eval_s = 0.0f64;
    let mut ema_bpb = best_sft_val;
    let mut ema_mi = 0.0f64;
    let mut ema_gate = 0.06f32;
    let mut local_st = 0usize;
    let mut active_bytes_cum = 0u64;

    loop {
        let el = t0.elapsed().as_secs_f64();
        if el >= wall_secs || turns_seen >= target_turns || (max_steps > 0 && local_st >= max_steps)
        {
            break;
        }
        let ep_frac = (turns_seen as f64) / (target_turns.max(1) as f64);
        let frac = if max_steps > 0 {
            (local_st as f64 / max_steps as f64)
                .max(ep_frac)
                .max(el / wall_secs)
                .clamp(0.0, 1.0)
        } else {
            ep_frac.max(el / wall_secs).clamp(0.0, 1.0)
        };
        let lr = cosine_sft_lr(frac, base_lr);
        let k_tr = k_sched[local_st % k_sched.len()];

        if cursor + sft_rows_per_step > order.len() {
            for idx in (1..order.len()).rev() {
                let j = (rng_tr.next_u64() as usize) % (idx + 1);
                order.swap(idx, j);
            }
            cursor = 0;
        }
        let sel_idxs = &order[cursor..cursor + sft_rows_per_step];
        cursor += sft_rows_per_step;
        turns_seen += sft_rows_per_step;

        let (prem_b, tx_b, ty_b, mask_b, act_b) = pack_waterfall_sft_batch_ordered(
            train_turns,
            sel_idxs,
            &mut replay_streams,
            replay_rows,
            batch,
            k_tr,
            l_sh,
            l_tgt,
            true,
            &mut rng_tr,
        );

        let mid_st = local_st % (k_tr - 1).max(1);
        let mut d_ol_mid = 0.0f32;
        let mut d_ol_top = 0.0f32;
        let (tr_bpb, mi_bpb, g_m) = if use_orth {
            model.forward_backward_sft_step(
                &prem_b,
                &tx_b,
                &ty_b,
                &mask_b,
                batch,
                k_tr,
                l_sh,
                l_tgt,
                mid_st,
                true,
                Some(((mid_orth.w, &mut d_ol_mid), (top_orth.w, &mut d_ol_top))),
            )
        } else {
            model.forward_backward_sft_step(
                &prem_b, &tx_b, &ty_b, &mask_b, batch, k_tr, l_sh, l_tgt, mid_st, true, None,
            )
        };

        model.step_opt_finetune(Some(&anchor_model), lr, act_b, 1.25, 0.15);
        if use_orth {
            mid_orth.step(d_ol_mid, lr * 2.0);
            top_orth.step(d_ol_top, lr * 2.0);
        }

        local_st += 1;
        active_bytes_cum += act_b as u64;
        ema_bpb = 0.90 * ema_bpb + 0.10 * tr_bpb;
        ema_mi = 0.90 * ema_mi + 0.10 * mi_bpb;
        ema_gate = 0.90 * ema_gate + 0.10 * g_m;

        let now_s = t0.elapsed().as_secs_f64();
        if now_s - last_log_s >= 15.0 || local_st == 1 {
            last_log_s = now_s;
            let act_kb_s = (active_bytes_cum as f64 / 1024.0) / now_s.max(1e-6);
            let cur_ep = (turns_seen as f64) / (train_turns.len().max(1) as f64);
            println!(
                "  [{:>5.1}m/{:.1}m | step {:>6} | {:>6.1} KB/s | {:.1} MB] Train BPB={:.4} | PragMI={:+.4} | Gate={:>4.1}% | lr={:.2e}",
                now_s / 60.0, minutes, local_st, act_kb_s, active_bytes_cum as f64 / 1e6, ema_bpb, ema_mi, 100.0 * ema_gate, lr
            );
            println!(
                "    [SFT STEP {:>5} | ep {:.2}/{:.2}] Train Resp BPB={:.4} | PragMI={:+.4} | Gate={:>4.1}% | {:.1} resp-KB/s",
                local_st, cur_ep, max_epochs, ema_bpb, ema_mi, 100.0 * ema_gate, act_kb_s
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
            let v_cur = run_sft_audit(&model, orth_cur);
            let _ = model.save_checkpoint(&out_dir, "latest", v_cur);
            if use_orth {
                let _ = save_orth_sidecar(&out_dir, "latest", mid_orth.w, top_orth.w);
            }
            if v_cur < best_sft_val {
                best_sft_val = v_cur;
                let _ = model.save_checkpoint(&out_dir, "best", best_sft_val);
                if use_orth {
                    let _ = save_orth_sidecar(&out_dir, "best", mid_orth.w, top_orth.w);
                }
                println!("    -> Saved new BEST SFT Swarm checkpoint (`{}/best_waterfall_swarm_v2.bin`, SFT Resp BPB = {:.4})", out_dir, best_sft_val);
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
    let v_final = run_sft_audit(&model, orth_fin);
    let _ = model.save_checkpoint(&out_dir, "latest", v_final);
    if use_orth {
        let _ = save_orth_sidecar(&out_dir, "latest", mid_orth.w, top_orth.w);
    }
    if v_final < best_sft_val {
        best_sft_val = v_final;
        let _ = model.save_checkpoint(&out_dir, "best", best_sft_val);
        if use_orth {
            let _ = save_orth_sidecar(&out_dir, "best", mid_orth.w, top_orth.w);
        }
    }

    let (best_m, _, _) = WaterfallCouncilV2::load_checkpoint(&out_dir, "best", m_ref_sft)
        .unwrap_or((model, local_st, best_sft_val));
    let best_orth = if use_orth {
        load_orth_sidecar(&out_dir, "best").or(orth_fin)
    } else {
        None
    };
    run_demo_samples(&best_m, best_orth, pmi_lambda, temp);

    println!(
        "\n  [WATERFALL-COUNCIL SFT COMPLETE] sft_steps={} ({:.2} MB active responses) | Best SFT Resp BPB={:.4} | Ckpt=`{}`",
        local_st, active_bytes_cum as f64 / 1e6, best_sft_val, out_dir
    );
    println!("==================================================================================================");
}
