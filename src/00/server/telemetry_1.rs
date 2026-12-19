#[allow(unused_imports)]
use super::*;

#[derive(Clone)]
pub(crate) struct ServerConfig {
    pub(crate) ckpt_root: String,
    pub(crate) explicit_logs: Vec<String>,
    pub(crate) csv_paths: Vec<String>,
}

pub(crate) struct CachedGpu {
    pub(crate) last_fetch: Instant,
    pub(crate) json: String,
}

pub(crate) fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

/// Extract a numeric field `"key":123.45` from a flat JSONL line without external crates.
pub(crate) fn extract_json_f64(line: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{}\":", key);
    let idx = line.find(&pat)? + pat.len();
    let rest = line[idx..].trim_start();
    let end = rest
        .find(|c: char| {
            !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E')
        })
        .unwrap_or(rest.len());
    rest[..end].parse::<f64>().ok()
}

pub(crate) fn extract_json_gates(line: &str) -> [f64; 4] {
    let mut out = [0.0; 4];
    if let Some(idx) = line.find("\"gates\":[") {
        let rest = &line[idx + 9..];
        if let Some(end) = rest.find(']') {
            for (i, part) in rest[..end].split(',').take(4).enumerate() {
                out[i] = part.trim().parse::<f64>().unwrap_or(0.0);
            }
        }
    }
    out
}

#[derive(Clone)]
pub(crate) struct EvalRow {
    pub(crate) step: u64,
    pub(crate) raw_elapsed_s: f64,
    pub(crate) cum_elapsed_s: f64,
    pub(crate) raw_mb: f64,
    pub(crate) cum_mb: f64,
    pub(crate) kb_s: f64,
    pub(crate) train_ema_bpb: f64,
    pub(crate) val_all: f64,
    pub(crate) val_en: f64,
    pub(crate) val_ja: f64,
    pub(crate) val_code: f64,
    pub(crate) chunk_b: f64,
    pub(crate) gates: [f64; 4],
}

pub(crate) fn parse_pretrain_jsonl(path: &Path) -> (Vec<EvalRow>, u64) {
    let mtime_secs = fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(_) => return (Vec::new(), mtime_secs),
    };

    let mut rows: Vec<EvalRow> = Vec::new();
    let mut base_elapsed = 0.0f64;
    let mut base_mb = 0.0f64;
    let mut prev_raw_elapsed = 0.0f64;
    let mut prev_raw_mb = 0.0f64;
    let mut prev_step = 0u64;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || !line.starts_with('{') {
            continue;
        }
        let Some(step_f) = extract_json_f64(line, "step") else {
            continue;
        };
        let step = step_f as u64;
        let elapsed_s = extract_json_f64(line, "elapsed_s").unwrap_or(0.0);
        let mb_seen = extract_json_f64(line, "mb_seen").unwrap_or(0.0);
        let train_ema_bpb = extract_json_f64(line, "train_ema_bpb").unwrap_or(0.0);
        let val_all = extract_json_f64(line, "val_all").unwrap_or(0.0);
        let val_en = extract_json_f64(line, "val_en").unwrap_or(0.0);
        let val_ja = extract_json_f64(line, "val_ja").unwrap_or(0.0);
        let val_code = extract_json_f64(line, "val_code").unwrap_or(0.0);
        let chunk_b = extract_json_f64(line, "chunk_b").unwrap_or(0.0);
        let gates = extract_json_gates(line);

        // If the log contains a fresh restart from step < prev_step, reset trajectory to the latest lineage
        if !rows.is_empty() && step <= prev_step {
            rows.retain(|r| r.step < step);
            if let Some(last) = rows.last() {
                base_elapsed = last.cum_elapsed_s - last.raw_elapsed_s;
                base_mb = last.cum_mb - last.raw_mb;
                prev_raw_elapsed = last.raw_elapsed_s;
                prev_raw_mb = last.raw_mb;
            } else {
                base_elapsed = 0.0;
                base_mb = 0.0;
                prev_raw_elapsed = 0.0;
                prev_raw_mb = 0.0;
            }
        }

        // Detect `--resume` session boundary where session `elapsed_s` / `mb_seen` reset near 0
        if !rows.is_empty() && (elapsed_s + 1.0 < prev_raw_elapsed || mb_seen + 0.05 < prev_raw_mb)
        {
            base_elapsed += prev_raw_elapsed;
            base_mb += prev_raw_mb;
        }

        let cum_elapsed_s = base_elapsed + elapsed_s;
        let cum_mb = base_mb + mb_seen;

        let kb_s = if let Some(prev) = rows.last() {
            let dt = (cum_elapsed_s - prev.cum_elapsed_s).max(1e-3);
            let dmb = (cum_mb - prev.cum_mb).max(0.0);
            if dmb > 0.0 && dt > 0.5 {
                (dmb * 1_000_000.0 / 1024.0) / dt
            } else if elapsed_s > 0.5 {
                (mb_seen * 1_000_000.0 / 1024.0) / elapsed_s
            } else {
                0.0
            }
        } else if elapsed_s > 0.5 {
            (mb_seen * 1_000_000.0 / 1024.0) / elapsed_s
        } else {
            0.0
        };

        prev_raw_elapsed = elapsed_s;
        prev_raw_mb = mb_seen;
        prev_step = step;

        rows.push(EvalRow {
            step,
            raw_elapsed_s: elapsed_s,
            cum_elapsed_s,
            raw_mb: mb_seen,
            cum_mb,
            kb_s,
            train_ema_bpb,
            val_all,
            val_en,
            val_ja,
            val_code,
            chunk_b,
            gates,
        });
    }
    (rows, mtime_secs)
}

pub(crate) fn discover_runs(ckpt_root: &str) -> Vec<(String, PathBuf)> {
    let mut out: Vec<(String, PathBuf)> = Vec::new();
    let root = Path::new(ckpt_root);
    if let Ok(entries) = fs::read_dir(root) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                let log_p = p.join("pretrain_log.jsonl");
                if log_p.exists() {
                    let name = p
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("run")
                        .to_string();
                    out.push((name, log_p));
                }
            }
        }
    }
    out.sort_by(|a, b| {
        let ma = fs::metadata(&a.1).and_then(|m| m.modified()).ok();
        let mb = fs::metadata(&b.1).and_then(|m| m.modified()).ok();
        mb.cmp(&ma).then_with(|| a.0.cmp(&b.0))
    });
    out
}

pub(crate) fn discover_live_logs(cfg: &ServerConfig) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = Vec::new();
    for p in &cfg.explicit_logs {
        let pb = PathBuf::from(p);
        if pb.exists() && !paths.contains(&pb) {
            paths.push(pb);
        }
    }
    for dir in ["/tmp", &cfg.ckpt_root] {
        if let Ok(entries) = fs::read_dir(dir) {
            for e in entries.flatten() {
                let p = e.path();
                if p.is_file() {
                    let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    if (fname.starts_with("galois") && fname.ends_with(".log"))
                        || fname == "train.log"
                        || fname == "pretrain.log"
                    {
                        if !paths.contains(&p) {
                            paths.push(p);
                        }
                    }
                }
            }
        }
    }
    paths.sort_by(|a, b| {
        let ma = fs::metadata(a).and_then(|m| m.modified()).ok();
        let mb = fs::metadata(b).and_then(|m| m.modified()).ok();
        mb.cmp(&ma)
    });
    paths
}

pub(crate) struct LiveStepPoint {
    pub(crate) step: u64,
    pub(crate) min: f64,
    pub(crate) mb: f64,
    pub(crate) kb_s: f64,
    pub(crate) train_bpb: f64,
    pub(crate) ema_bpb: f64,
    pub(crate) lr: f64,
    pub(crate) gn: f64,
    pub(crate) c1: f64,
    pub(crate) c2: f64,
    pub(crate) core_m: u64,
}

pub(crate) struct SampleEvent {
    pub(crate) step: u64,
    pub(crate) min: f64,
    pub(crate) val_bpb: f64,
    pub(crate) en: f64,
    pub(crate) ja: f64,
    pub(crate) code: f64,
    pub(crate) is_best: bool,
    pub(crate) stream_bps: f64,
    pub(crate) skip_pct: f64,
    pub(crate) sample: String,
}

pub(crate) struct SwarmStepPoint {
    pub(crate) step: u64,
    pub(crate) min: f64,
    pub(crate) target_min: f64,
    pub(crate) mb: f64,
    pub(crate) kb_s: f64,
    pub(crate) train_bpb: f64,
    pub(crate) prag_mi: f64,
    pub(crate) gate_pct: f64,
    pub(crate) lr: f64,
}

pub(crate) struct SwarmAuditEvent {
    pub(crate) step: u64,
    pub(crate) min: f64,
    pub(crate) mb: f64,
    pub(crate) real_bpb: f64,
    pub(crate) mute_bpb: f64,
    pub(crate) mute_delta: f64,
    pub(crate) shuf_bpb: f64,
    pub(crate) shuf_delta: f64,
    pub(crate) words_used: u64,
    pub(crate) words_cap: u64,
    pub(crate) entropy_b: f64,
    pub(crate) max_entropy_b: f64,
    pub(crate) gate_pct: f64,
    pub(crate) concept_margin: f64,
    pub(crate) cos_in: f64,
    pub(crate) cos_out: f64,
    pub(crate) is_best: bool,
}

#[derive(Default)]
pub(crate) struct SwarmLiveTelemetry {
    pub(crate) is_swarm: bool,
    pub(crate) agents: u64,
    pub(crate) total_params_m: f64,
    pub(crate) duration_min: f64,
    pub(crate) ckpt_dir: String,
    pub(crate) steps: Vec<SwarmStepPoint>,
    pub(crate) audits: Vec<SwarmAuditEvent>,
    pub(crate) concepts: Vec<String>,
}

pub(crate) fn after_prefix<'a>(s: &'a str, pat: &str) -> Option<&'a str> {
    let i = s.find(pat)?;
    Some(&s[i + pat.len()..])
}

pub(crate) fn parse_leading_f64(s: &str) -> Option<f64> {
    let t = s.trim_start();
    let end = t
        .find(|c: char| {
            !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E')
        })
        .unwrap_or(t.len());
    if end == 0 {
        None
    } else {
        t[..end].parse::<f64>().ok()
    }
}

pub(crate) fn parse_live_stdout(
    path: &Path,
    tail_max_lines: usize,
) -> (
    String,
    Vec<LiveStepPoint>,
    Vec<SampleEvent>,
    SwarmLiveTelemetry,
    Vec<String>,
) {
    let mut tier_hint = String::new();
    let mut steps: Vec<LiveStepPoint> = Vec::new();
    let mut samples: Vec<SampleEvent> = Vec::new();
    let mut swarm = SwarmLiveTelemetry::default();

    let raw = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(_) => return (tier_hint, steps, samples, swarm, Vec::new()),
    };

    let all_lines: Vec<&str> = raw.lines().collect();
    let mut pending_eval: Option<SampleEvent> = None;
    let mut swarm_base_min = 0.0f64;
    let mut swarm_prev_raw_min = 0.0f64;

    for &line in &all_lines {
        let trimmed = line.trim();
        if trimmed.contains("GALOIS FLAGSHIP PRETRAIN | Tier=") {
            if let Some(rest) = after_prefix(trimmed, "Tier=") {
                let end = rest
                    .find(|c: char| c.is_whitespace() || c == '(')
                    .unwrap_or(rest.len());
                tier_hint = rest[..end].to_lowercase();
            }
        } else if let Some(rest) = after_prefix(trimmed, "[SWARM STREAM PRETRAIN]") {
            if !swarm.steps.is_empty() {
                swarm_base_min += swarm_prev_raw_min;
                swarm_prev_raw_min = 0.0;
            }
            swarm.is_swarm = true;
            swarm.agents = parse_leading_f64(rest).unwrap_or(8.0) as u64;
            swarm.total_params_m = after_prefix(rest, "(")
                .and_then(parse_leading_f64)
                .unwrap_or(0.0);
            let seg_dur = after_prefix(rest, "Duration=")
                .and_then(parse_leading_f64)
                .unwrap_or(60.0);
            swarm.duration_min = swarm_base_min + seg_dur;
            if let Some(ck) = after_prefix(rest, "Ckpt=") {
                swarm.ckpt_dir = ck.trim().trim_matches('`').to_string();
            }
        } else if trimmed.starts_with('[')
            && trimmed.contains("Train BPB=")
            && trimmed.contains("PragMI=")
        {
            // Example:
            // [  7.1m/60.0m | step    860 |   12.2 KB/s | 5.3 MB] Train BPB=2.4266 | PragMI=+0.1829 | Gate=30.5% | lr=5.48e-4
            swarm.is_swarm = true;
            if let Some(bracket_end) = trimmed.find(']') {
                let head = &trimmed[1..bracket_end];
                let parts: Vec<&str> = head.split('|').collect();
                if parts.len() >= 4 {
                    let raw_min = parse_leading_f64(parts[0]).unwrap_or(0.0);
                    if raw_min + 0.25 < swarm_prev_raw_min {
                        swarm_base_min += swarm_prev_raw_min;
                    }
                    swarm_prev_raw_min = raw_min;
                    let min = swarm_base_min + raw_min;
                    let seg_target_min = after_prefix(parts[0], "/")
                        .and_then(parse_leading_f64)
                        .unwrap_or(60.0);
                    let target_min = swarm_base_min + seg_target_min;
                    if target_min > swarm.duration_min {
                        swarm.duration_min = target_min;
                    }
                    let step = after_prefix(parts[1], "step")
                        .and_then(parse_leading_f64)
                        .unwrap_or(0.0) as u64;
                    let kb_s = parse_leading_f64(parts[2]).unwrap_or(0.0);
                    let mb = parse_leading_f64(parts[3]).unwrap_or(0.0);
                    let body = &trimmed[bracket_end + 1..];
                    let train_bpb = after_prefix(body, "Train BPB=")
                        .and_then(parse_leading_f64)
                        .unwrap_or(0.0);
                    let prag_mi = after_prefix(body, "PragMI=")
                        .and_then(parse_leading_f64)
                        .unwrap_or(0.0);
                    let gate_pct = after_prefix(body, "Gate=")
                        .and_then(parse_leading_f64)
                        .unwrap_or(0.0);
                    let lr = after_prefix(body, "lr=")
                        .and_then(parse_leading_f64)
                        .unwrap_or(0.0);
                    if step > 0 {
                        swarm.steps.push(SwarmStepPoint {
                            step,
                            min,
                            target_min,
                            mb,
                            kb_s,
                            train_bpb,
                            prag_mi,
                            gate_pct,
                            lr,
                        });
                    }
                }
            }
        } else if trimmed.starts_with("[VAL AUDIT]") {
            // Example:
            // [VAL AUDIT] Real BPB=2.6254 | Mute=3.2217 (d=+0.5963) | Shuf=2.6926 (d=+0.0672) | Words=45/729 (H=3.26/9.51b, gate=37.6%) | ConceptMargin=-0.3750 (in=-0.192 vs out=+0.183)
            swarm.is_swarm = true;
            let (step, min, mb) = swarm
                .steps
                .last()
                .map(|s| (s.step, s.min, s.mb))
                .unwrap_or((0, 0.0, 0.0));
            let real_bpb = after_prefix(trimmed, "Real BPB=")
                .and_then(parse_leading_f64)
                .unwrap_or(0.0);
            let mute_bpb = after_prefix(trimmed, "Mute=")
                .and_then(parse_leading_f64)
                .unwrap_or(0.0);
            let mute_delta = after_prefix(trimmed, "Mute=")
                .and_then(|s| after_prefix(s, "(d="))
                .and_then(parse_leading_f64)
                .unwrap_or(mute_bpb - real_bpb);
            let shuf_bpb = after_prefix(trimmed, "Shuf=")
                .and_then(parse_leading_f64)
                .unwrap_or(0.0);
            let shuf_delta = after_prefix(trimmed, "Shuf=")
                .and_then(|s| after_prefix(s, "(d="))
                .and_then(parse_leading_f64)
                .unwrap_or(shuf_bpb - real_bpb);
            let words_used = after_prefix(trimmed, "Words=")
                .and_then(parse_leading_f64)
                .unwrap_or(0.0) as u64;
            let words_cap = after_prefix(trimmed, "Words=")
                .and_then(|s| after_prefix(s, "/"))
                .and_then(parse_leading_f64)
                .unwrap_or(729.0) as u64;
            let entropy_b = after_prefix(trimmed, "(H=")
                .and_then(parse_leading_f64)
                .unwrap_or(0.0);
            let max_entropy_b = after_prefix(trimmed, "(H=")
                .and_then(|s| after_prefix(s, "/"))
                .and_then(parse_leading_f64)
                .unwrap_or(9.51);
            let gate_pct = after_prefix(trimmed, "gate=")
                .and_then(parse_leading_f64)
                .unwrap_or(0.0);
            let concept_margin = after_prefix(trimmed, "ConceptMargin=")
                .and_then(parse_leading_f64)
                .unwrap_or(0.0);
            let cos_in = after_prefix(trimmed, "(in=")
                .and_then(parse_leading_f64)
                .unwrap_or(0.0);
            let cos_out = after_prefix(trimmed, "vs out=")
                .and_then(parse_leading_f64)
                .unwrap_or(0.0);
            swarm.audits.push(SwarmAuditEvent {
                step,
                min,
                mb,
                real_bpb,
                mute_bpb,
                mute_delta,
                shuf_bpb,
                shuf_delta,
                words_used,
                words_cap,
                entropy_b,
                max_entropy_b,
                gate_pct,
                concept_margin,
                cos_in,
                cos_out,
                is_best: false,
            });
        } else if trimmed.contains("Saved new BEST Swarm checkpoint") {
            if let Some(last_ev) = swarm.audits.last_mut() {
                last_ev.is_best = true;
            }
        } else if trimmed.starts_with("Concept [") {
            swarm.concepts.push(trimmed.to_string());
        } else if trimmed.starts_with("[step ") {
            // Example:
            // [step  4981 |   7.8m |   17.8 MB |  37.3 KB/s] train_bpb=1.5268 (ema=1.4729) | lr=4.20e-4 gn=0.25 | c1=3.26B c2=10.55B (4t M2=3106) | MoE=[...]
            if let Some(bracket_end) = trimmed.find(']') {
                let head = &trimmed[1..bracket_end];
                let parts: Vec<&str> = head.split('|').collect();
                if parts.len() >= 4 {
                    let step = after_prefix(parts[0], "step")
                        .and_then(parse_leading_f64)
                        .unwrap_or(0.0) as u64;
                    let min = parse_leading_f64(parts[1]).unwrap_or(0.0);
                    let mb = parse_leading_f64(parts[2]).unwrap_or(0.0);
                    let kb_s = parse_leading_f64(parts[3]).unwrap_or(0.0);
                    let body = &trimmed[bracket_end + 1..];
                    let train_bpb = after_prefix(body, "train_bpb=")
                        .and_then(parse_leading_f64)
                        .unwrap_or(0.0);
                    let ema_bpb = after_prefix(body, "ema=")
                        .and_then(parse_leading_f64)
                        .unwrap_or(train_bpb);
                    let lr = after_prefix(body, "lr=")
                        .and_then(parse_leading_f64)
                        .unwrap_or(0.0);
                    let gn = after_prefix(body, "gn=")
                        .and_then(parse_leading_f64)
                        .unwrap_or(0.0);
                    let c1 = after_prefix(body, "c1=")
                        .or_else(|| after_prefix(body, "chunk="))
                        .and_then(parse_leading_f64)
                        .unwrap_or(0.0);
                    let c2 = after_prefix(body, "c2=")
                        .and_then(parse_leading_f64)
                        .unwrap_or(0.0);
                    let core_m = after_prefix(body, "M2=")
                        .or_else(|| after_prefix(body, "M1="))
                        .and_then(parse_leading_f64)
                        .unwrap_or(0.0) as u64;
                    if step > 0 {
                        steps.push(LiveStepPoint {
                            step,
                            min,
                            mb,
                            kb_s,
                            train_bpb,
                            ema_bpb,
                            lr,
                            gn,
                            c1,
                            c2,
                            core_m,
                        });
                    }
                }
            }
        } else if trimmed.starts_with(">>> [EVAL step ") {
            if let Some(ev) = pending_eval.take() {
                samples.push(ev);
            }
            let step = after_prefix(trimmed, "[EVAL step ")
                .and_then(parse_leading_f64)
                .unwrap_or(0.0) as u64;
            let min = after_prefix(trimmed, "@ ")
                .and_then(parse_leading_f64)
                .unwrap_or(0.0);
            let val_bpb = after_prefix(trimmed, "Val BPB=")
                .and_then(parse_leading_f64)
                .unwrap_or(0.0);
            let en = after_prefix(trimmed, "EN=")
                .and_then(parse_leading_f64)
                .unwrap_or(0.0);
            let ja = after_prefix(trimmed, "JA=")
                .and_then(parse_leading_f64)
                .unwrap_or(0.0);
            let code = after_prefix(trimmed, "Code=")
                .and_then(parse_leading_f64)
                .unwrap_or(0.0);
            let is_best = trimmed.contains("*BEST*");
            let stream_bps = after_prefix(trimmed, "Stream ")
                .and_then(parse_leading_f64)
                .unwrap_or(0.0);
            let skip_pct = after_prefix(trimmed, "B/s (")
                .and_then(parse_leading_f64)
                .unwrap_or(0.0);
            pending_eval = Some(SampleEvent {
                step,
                min,
                val_bpb,
                en,
                ja,
                code,
                is_best,
                stream_bps,
                skip_pct,
                sample: String::new(),
            });
        } else if trimmed.starts_with("Sample:") {
            if let Some(mut ev) = pending_eval.take() {
                ev.sample = trimmed.trim_start_matches("Sample:").trim().to_string();
                samples.push(ev);
            }
        }
    }
    if let Some(ev) = pending_eval.take() {
        samples.push(ev);
    }

    let start_idx = all_lines.len().saturating_sub(tail_max_lines);
    let tail_lines: Vec<String> = all_lines[start_idx..]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    (tier_hint, steps, samples, swarm, tail_lines)
}

pub(crate) fn query_gpu_and_proc(cache: &Mutex<CachedGpu>) -> String {
    if let Ok(guard) = cache.lock() {
        if guard.last_fetch.elapsed() < Duration::from_millis(1800) && !guard.json.is_empty() {
            return guard.json.clone();
        }
    }

    let mut gpu_json = String::from("null");
    if let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,power.draw,power.limit,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,clocks.sm",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        if out.status.success() {
            let line = String::from_utf8_lossy(&out.stdout);
            let first = line.lines().next().unwrap_or("").trim();
            let cols: Vec<&str> = first.split(',').map(|s| s.trim()).collect();
            if cols.len() >= 9 {
                gpu_json = format!(
                    "{{\"name\":\"{}\",\"power_w\":{},\"power_limit_w\":{},\"gpu_util\":{},\"mem_util\":{},\"vram_used_mib\":{},\"vram_total_mib\":{},\"temp_c\":{},\"clock_mhz\":{}}}",
                    json_escape(cols[0]),
                    cols[1].parse::<f64>().unwrap_or(0.0),
                    cols[2].parse::<f64>().unwrap_or(0.0),
                    cols[3].parse::<f64>().unwrap_or(0.0),
                    cols[4].parse::<f64>().unwrap_or(0.0),
                    cols[5].parse::<f64>().unwrap_or(0.0),
                    cols[6].parse::<f64>().unwrap_or(0.0),
                    cols[7].parse::<f64>().unwrap_or(0.0),
                    cols[8].parse::<f64>().unwrap_or(0.0),
                );
            }
        }
    }

    // Check active training process via /proc without spawning ps
    let mut active_pid: u32 = 0;
    let mut active_cmd = String::new();
    if let Ok(proc_entries) = fs::read_dir("/proc") {
        for entry in proc_entries.flatten() {
            let fname = entry.file_name();
            let Some(pid_str) = fname.to_str() else {
                continue;
            };
            let Ok(pid) = pid_str.parse::<u32>() else {
                continue;
            };
            if let Ok(cmdline_bytes) = fs::read(entry.path().join("cmdline")) {
                if cmdline_bytes.is_empty() {
                    continue;
                }
                let cmdline: String = cmdline_bytes
                    .split(|&b| b == 0)
                    .filter(|s| !s.is_empty())
                    .map(|s| String::from_utf8_lossy(s).into_owned())
                    .collect::<Vec<_>>()
                    .join(" ");
                let is_galois_train = (cmdline.contains("flagship pretrain")
                    || (cmdline.contains("galois")
                        && (cmdline.contains(" swarm")
                            || cmdline.contains("rnn-swarm")
                            || cmdline.contains("gru-swarm")
                            || cmdline.contains("delta-swarm")
                            || cmdline.contains("waterfall-swarm")
                            || cmdline.contains("waterfall-sft")
                            || cmdline.contains("wf-sft")
                            || cmdline.contains("waterfall-dpo")
                            || cmdline.contains("wf-dpo")
                            || cmdline.contains("wf-v3")
                            || cmdline.contains("swarm-v2"))))
                    && !cmdline.contains("sh -c")
                    && !cmdline.contains("tee ")
                    && !cmdline.contains("galois_serve");
                if is_galois_train {
                    active_pid = pid;
                    active_cmd = cmdline;
                    break;
                }
            }
        }
    }

    let combined = format!(
        "{{\"gpu\":{},\"proc\":{{\"running\":{},\"pid\":{},\"cmd\":\"{}\"}}}}",
        gpu_json,
        if active_pid > 0 { "true" } else { "false" },
        active_pid,
        json_escape(&active_cmd)
    );

    if let Ok(mut guard) = cache.lock() {
        guard.last_fetch = Instant::now();
        guard.json = combined.clone();
    }
    combined
}

pub(crate) fn build_state_json(
    cfg: &ServerConfig,
    selected_log: Option<&str>,
    gpu_cache: &Mutex<CachedGpu>,
) -> String {
    let runs = discover_runs(&cfg.ckpt_root);
    let logs = discover_live_logs(cfg);
    let chosen_log: Option<PathBuf> = if let Some(req_log) = selected_log {
        logs.iter()
            .find(|p| p.to_string_lossy() == req_log)
            .cloned()
            .or_else(|| logs.first().cloned())
    } else {
        logs.first().cloned()
    };

    let (live_tier, live_steps, live_samples, live_swarm, live_lines) =
        if let Some(ref lp) = chosen_log {
            parse_live_stdout(lp, 400)
        } else {
            (
                String::new(),
                Vec::new(),
                Vec::new(),
                SwarmLiveTelemetry::default(),
                Vec::new(),
            )
        };

    let sys_json = query_gpu_and_proc(gpu_cache);

    let mut out = String::with_capacity(65536);
    out.push_str("{\"sys\":");
    out.push_str(&sys_json);

    // Runs array
    out.push_str(",\"runs\":[");
    let mut base_offset_for_live = (0.0f64, 0.0f64); // (base_min, base_mb) for live session alignment

    for (ri, (name, path)) in runs.iter().enumerate() {
        if ri > 0 {
            out.push(',');
        }
        let (rows, mtime) = parse_pretrain_jsonl(path);

        // If this run matches live_tier, compute the resume offset so live 15s step points align on cumulative axes!
        if (!live_tier.is_empty() && name.eq_ignore_ascii_case(&live_tier))
            || (live_tier.is_empty() && ri == 0)
        {
            if let (Some(first_live), Some(_last_eval)) = (live_steps.first(), rows.last()) {
                // Find the last eval row strictly prior to first_live.step
                let prior = rows.iter().rev().find(|r| r.step < first_live.step);
                if let Some(pr) = prior {
                    base_offset_for_live = (pr.cum_elapsed_s / 60.0, pr.cum_mb);
                }
            }
        }

        out.push_str("{\"name\":\"");
        out.push_str(&json_escape(name));
        out.push_str("\",\"path\":\"");
        out.push_str(&json_escape(&path.to_string_lossy()));
        out.push_str("\",\"mtime\":");
        out.push_str(&mtime.to_string());
        out.push_str(",\"rows\":[");
        for (i, r) in rows.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "[{},{:.2},{:.3},{:.2},{:.5},{:.5},{:.5},{:.5},{:.5},{:.3},[{:.4},{:.4},{:.4},{:.4}]]",
                r.step,
                r.cum_elapsed_s,
                r.cum_mb,
                r.kb_s,
                r.train_ema_bpb,
                r.val_all,
                r.val_en,
                r.val_ja,
                r.val_code,
                r.chunk_b,
                r.gates[0],
                r.gates[1],
                r.gates[2],
                r.gates[3]
            ));
        }
        out.push_str("]}");
    }
    out.push(']');

    // Available log files
    out.push_str(",\"log_files\":[");
    for (i, lp) in logs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(&json_escape(&lp.to_string_lossy()));
        out.push('"');
    }
    out.push(']');

    // Active live log payload
    out.push_str(",\"live\":{");
    out.push_str("\"path\":\"");
    if let Some(ref lp) = chosen_log {
        out.push_str(&json_escape(&lp.to_string_lossy()));
    }
    out.push_str("\",\"tier\":\"");
    out.push_str(&json_escape(&live_tier));
    out.push_str(&format!(
        "\",\"base_min\":{:.3},\"base_mb\":{:.3},\"steps\":[",
        base_offset_for_live.0, base_offset_for_live.1
    ));
    for (i, s) in live_steps.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "[{},{:.3},{:.3},{:.2},{:.5},{:.5},{:.3e},{:.3},{:.3},{:.3},{}]",
            s.step,
            base_offset_for_live.0 + s.min,
            base_offset_for_live.1 + s.mb,
            s.kb_s,
            s.train_bpb,
            s.ema_bpb,
            s.lr,
            s.gn,
            s.c1,
            s.c2,
            s.core_m
        ));
    }
    out.push_str("],\"samples\":[");
    for (i, ev) in live_samples.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"step\":{},\"min\":{:.2},\"val_bpb\":{:.4},\"en\":{:.4},\"ja\":{:.4},\"code\":{:.4},\"best\":{},\"bps\":{:.1},\"skip\":{:.1},\"text\":\"{}\"}}",
            ev.step,
            base_offset_for_live.0 + ev.min,
            ev.val_bpb,
            ev.en,
            ev.ja,
            ev.code,
            if ev.is_best { "true" } else { "false" },
            ev.stream_bps,
            ev.skip_pct,
            json_escape(&ev.sample)
        ));
    }
    out.push_str(&format!(
        "],\"swarm\":{{\"is_swarm\":{},\"agents\":{},\"total_params_m\":{:.2},\"duration_min\":{:.1},\"ckpt_dir\":\"{}\",\"steps\":[",
        if live_swarm.is_swarm { "true" } else { "false" },
        live_swarm.agents,
        live_swarm.total_params_m,
        live_swarm.duration_min,
        json_escape(&live_swarm.ckpt_dir),
    ));
    for (i, s) in live_swarm.steps.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "[{},{:.3},{:.1},{:.3},{:.2},{:.5},{:.5},{:.2},{:.3e}]",
            s.step, s.min, s.target_min, s.mb, s.kb_s, s.train_bpb, s.prag_mi, s.gate_pct, s.lr
        ));
    }
    out.push_str("],\"audits\":[");
    for (i, a) in live_swarm.audits.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"step\":{},\"min\":{:.2},\"mb\":{:.2},\"real_bpb\":{:.4},\"mute_bpb\":{:.4},\"mute_delta\":{:.4},\"shuf_bpb\":{:.4},\"shuf_delta\":{:.4},\"words_used\":{},\"words_cap\":{},\"entropy_b\":{:.3},\"max_entropy_b\":{:.2},\"gate_pct\":{:.2},\"concept_margin\":{:.4},\"cos_in\":{:.4},\"cos_out\":{:.4},\"best\":{}}}",
            a.step,
            a.min,
            a.mb,
            a.real_bpb,
            a.mute_bpb,
            a.mute_delta,
            a.shuf_bpb,
            a.shuf_delta,
            a.words_used,
            a.words_cap,
            a.entropy_b,
            a.max_entropy_b,
            a.gate_pct,
            a.concept_margin,
            a.cos_in,
            a.cos_out,
            if a.is_best { "true" } else { "false" }
        ));
    }
    out.push_str("],\"concepts\":[");
    for (i, c) in live_swarm.concepts.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(&json_escape(c));
        out.push('"');
    }
    out.push_str("]},\"lines\":[");
    for (i, ln) in live_lines.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(&json_escape(ln));
        out.push('"');
    }
    out.push_str("]}}");
    out
}
