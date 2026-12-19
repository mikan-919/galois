#[allow(unused_imports)]
use super::*;

pub fn run_chat_repl_with_babelea(
    ckpt_dir: &str,
    mut pmi_lambda: f32,
    mut early_exit_tau: f32,
    explicit_roots: &[PathBuf],
    mut babelea_enabled: bool,
) {
    let (model, loaded_dir, step, val_bpb) = load_best_or_fallback(ckpt_dir);
    let kb = LocalWaterfallKb::load_default();
    let alloc_p = model.total_params_allocated();
    let active_p = model.total_params_active();
    let mut max_pixels = 140usize; // 420 UTF-8 bytes
    let mut swarm_clones = SWARM_CLONES;
    let mut history: Vec<(String, String)> = Vec::new();
    let mut doc_text = String::new();
    let mut state_text = String::new();

    let bab_roots = discover_babelea_roots(explicit_roots);
    let bab_cache = default_cache_path_for_roots(&bab_roots);
    let bab_max_span = default_max_span_bytes();
    let mut bab_mmu = SessionMmu::new();
    let bab_cfg = MmuConfig {
        budget_tokens: 1024,
        ..MmuConfig::default()
    };
    let bab_init = if babelea_enabled && !bab_roots.is_empty() {
        MappedSpanIndex::open_or_sync(&bab_roots, &bab_cache, bab_max_span).ok()
    } else {
        None
    };

    println!("==================================================================================================");
    println!("  Waterfall-Council v3.2-1M (Dynamic B-Clone x 8-Seat Waterfall Swarm) — 対話モード");
    println!(
        "  Checkpoint: `{}/best_waterfall_1m.bin` (step={}, Unseen Val BPB={:.4})",
        loaded_dir, step, val_bpb
    );
    println!(
        "  Params    : Active = {} / Allocated = {} (< 993,905 minidora-1M!)",
        active_p, alloc_p
    );
    if let Some((_, ref st)) = bab_init {
        println!(
            "  Babelea   : ON ({} files / {} spans in {:.2} ms, cache={})",
            st.files_total,
            st.spans_total,
            (st.elapsed_us as f64) / 1000.0,
            bab_cache.display()
        );
    }
    println!("  Commands  : `/swarm <1..32>` スワーム台数変更 | `/clear` 履歴消去 | `/doc <参考文>` 手動参考文");
    println!("              `/state <エラー出力>` 受動エラースワップ | `/babelea on|off` | `/pmi` | `/tau` | `/quit`");
    println!("==================================================================================================");

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut line = String::new();

    loop {
        print!(
            "\n[Turn {} | {}-Clone Waterfall | babelea={} | pmi={:.2}] You > ",
            history.len() + 1,
            swarm_clones,
            if babelea_enabled { "on" } else { "off" },
            pmi_lambda
        );
        let _ = io::stdout().flush();
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "/quit" || trimmed == "/exit" {
            break;
        }
        if trimmed == "/clear" || trimmed == "/reset" {
            history.clear();
            bab_mmu = SessionMmu::new();
            state_text.clear();
            println!("  -> 会話履歴と Babelea セッション状態をクリアしました。");
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/babelea") {
            let arg = rest.trim();
            babelea_enabled = !matches!(arg, "off" | "0" | "false");
            println!("  -> babelea_enabled = {}", babelea_enabled);
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/state") {
            let arg = rest.trim();
            if arg.is_empty() || arg == "clear" {
                state_text.clear();
                println!("  -> 受動状態テキスト (--state) をクリアしました。");
            } else {
                state_text = arg.to_string();
                println!("  -> 受動状態テキスト (--state) を設定しました。");
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/swarm") {
            if let Ok(v) = rest.trim().parse::<usize>() {
                swarm_clones = v.clamp(1, 32);
                println!("  -> swarm_clones = {} 台", swarm_clones);
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/doc") {
            let arg = rest.trim();
            if arg.is_empty() || arg == "clear" {
                doc_text.clear();
                println!("  -> 手動参考テキストを解除し、自動ローカル検索 Seat 装填に戻しました。");
            } else {
                doc_text = arg.to_string();
                println!("  -> 手動参考テキストを設定しました。");
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/pmi") {
            if let Ok(v) = rest.trim().parse::<f32>() {
                pmi_lambda = v.clamp(0.0, 0.5);
                println!("  -> pmi_lambda = {:.2}", pmi_lambda);
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/tau") {
            if let Ok(v) = rest.trim().parse::<f32>() {
                early_exit_tau = v.clamp(0.0, 0.5);
                println!("  -> early_exit_tau = {:.2}", early_exit_tau);
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/max") {
            if let Ok(v) = rest.trim().parse::<usize>() {
                max_pixels = (v / 3).clamp(16, 384);
                println!("  -> max_bytes = {}", max_pixels * 3);
            }
            continue;
        }

        let is_pure_chat = state_text.is_empty() && is_short_greeting(trimmed);

        let mut bab_groups = Vec::new();
        let mut bab_evidence = Vec::new();
        if babelea_enabled && doc_text.is_empty() && !is_pure_chat && !bab_roots.is_empty() {
            if let Ok((idx, _)) =
                MappedSpanIndex::open_or_sync(&bab_roots, &bab_cache, bab_max_span)
            {
                let st_vec = if state_text.is_empty() {
                    Vec::new()
                } else {
                    vec![state_text.clone()]
                };
                let out = bab_mmu.execute_turn(&idx, trimmed, &st_vec, &[], &bab_cfg);
                println!(
                    "  [Babelea MMU] passthrough={} | tok={}/512 (res={}, tail={}) | kv_reused={} ({}B) | wand={}us",
                    out.passthrough,
                    out.total_tokens,
                    out.resident_tokens,
                    out.fleeting_tokens,
                    out.prefix_reused,
                    out.shared_prefix_bytes,
                    out.search_stats.elapsed_us
                );
                bab_groups = build_babelea_seat_groups(&out, !state_text.is_empty());
                if !bab_groups.is_empty() {
                    bab_evidence = collect_babelea_evidence_for_verifier(&idx, &out);
                }
            }
        }

        let res = run_waterfall_swarm_core(
            &kb,
            trimmed,
            &history,
            &doc_text,
            &bab_groups,
            swarm_clones,
            pmi_lambda,
            early_exit_tau,
            max_pixels,
            |sb, lsh, mp, pmi, tau, scb| {
                model.generate_batch_raw_seats_scored(sb, lsh, mp, pmi, tau, scb)
            },
        );
        let (eff_clone, eff_reply, ver_ok, ver_viols, ver_us) = verify_and_rerank_swarm_output(
            res.winning_clone,
            &res.reply,
            &res.clone_outputs,
            &bab_evidence,
        );

        println!(
            "\nGalois-0.98M [Clone #{}/{}] > {}",
            eff_clone, res.swarm_clones, eff_reply
        );
        println!(
            "  [{:.1} ms | {}-Clone x K={} Waterfall (avg {:.2}/{} spoken, AutoDoc={}) | verify={} (viols={}, {}us) | {}字 | EOS={}]",
            res.latency_ms,
            res.swarm_clones,
            res.council_k,
            res.avg_speakers,
            res.council_k,
            res.doc_seats_count,
            if ver_ok { "PASS" } else { "REPAIRED" },
            ver_viols,
            ver_us,
            eff_reply.chars().count(),
            if res.has_eos { "✓" } else { "max" }
        );

        history.push((trimmed.to_string(), eff_reply));
    }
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
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

pub(crate) fn decode_json_string_at(s: &str, start: usize) -> Option<(String, usize)> {
    let bytes = s.as_bytes();
    if start >= bytes.len() || bytes[start] != b'"' {
        return None;
    }
    let mut out = String::new();
    let mut i = start + 1;
    while i < s.len() {
        let b = bytes[i];
        if b == b'"' {
            return Some((out, i + 1));
        }
        if b == b'\\' {
            i += 1;
            if i >= bytes.len() {
                break;
            }
            match bytes[i] {
                b'"' => {
                    out.push('"');
                    i += 1;
                }
                b'\\' => {
                    out.push('\\');
                    i += 1;
                }
                b'/' => {
                    out.push('/');
                    i += 1;
                }
                b'n' => {
                    out.push('\n');
                    i += 1;
                }
                b'r' => {
                    out.push('\r');
                    i += 1;
                }
                b't' => {
                    out.push('\t');
                    i += 1;
                }
                b'b' => {
                    out.push('\u{0008}');
                    i += 1;
                }
                b'f' => {
                    out.push('\u{000c}');
                    i += 1;
                }
                b'u' if i + 4 < bytes.len() => {
                    let hex = &s[i + 1..i + 5];
                    if let Ok(code) = u16::from_str_radix(hex, 16) {
                        if let Some(ch) = char::from_u32(code as u32) {
                            out.push(ch);
                        }
                    }
                    i += 5;
                }
                _ => {
                    let ch = s[i..].chars().next().unwrap_or(' ');
                    out.push(ch);
                    i += ch.len_utf8();
                }
            }
        } else {
            let ch = s[i..].chars().next()?;
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    None
}

pub(crate) fn extract_json_str(body: &str, key: &str) -> Option<String> {
    let pat = format!("\"{}\"", key);
    let mut search_from = 0usize;
    while let Some(rel) = body[search_from..].find(&pat) {
        let after_key = search_from + rel + pat.len();
        let rest = body[after_key..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            let val_trimmed = after_colon.trim_start();
            let offset = body.len() - val_trimmed.len();
            if val_trimmed.starts_with('"') {
                return decode_json_string_at(body, offset).map(|(v, _)| v);
            }
        }
        search_from = after_key;
    }
    None
}

pub(crate) fn extract_json_num(body: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{}\"", key);
    let pos = body.find(&pat)? + pat.len();
    let rest = body[pos..].trim_start().strip_prefix(':')?.trim_start();
    let end = rest
        .find(|c: char| {
            !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E')
        })
        .unwrap_or(rest.len());
    if end == 0 {
        None
    } else {
        rest[..end].parse::<f64>().ok()
    }
}

pub(crate) fn extract_json_history_array(body: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let Some(hpos) = body.find("\"history\"") else {
        return out;
    };
    let rest = &body[hpos + 9..];
    let Some(b0) = rest.find('[') else {
        return out;
    };
    let arr = &rest[b0 + 1..];
    let mut cur = 0usize;
    while let Some(obj_rel) = arr[cur..].find('{') {
        let obj_start = cur + obj_rel;
        let Some(obj_end_rel) = arr[obj_start..].find('}') else {
            break;
        };
        let obj_slice = &arr[obj_start..=obj_start + obj_end_rel];
        if let (Some(u), Some(a)) = (
            extract_json_str(obj_slice, "user"),
            extract_json_str(obj_slice, "assistant"),
        ) {
            out.push((u, a));
        }
        cur = obj_start + obj_end_rel + 1;
    }
    out
}

pub(crate) fn read_http_request(stream: &mut TcpStream) -> Option<(String, String, String)> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let mut buf: Vec<u8> = Vec::with_capacity(8192);
    let mut tmp = [0u8; 4096];
    let header_end;

    loop {
        match stream.read(&mut tmp) {
            Ok(0) => return None,
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    header_end = pos + 4;
                    break;
                }
                if buf.len() > 65536 {
                    return None;
                }
            }
            Err(_) => return None,
        }
    }

    let header_str = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let first_line = header_str.lines().next()?;
    let mut parts = first_line.split_whitespace();
    let method = parts.next()?.to_uppercase();
    let path = parts.next()?.to_string();

    let mut content_len = 0usize;
    for line in header_str.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse::<usize>().unwrap_or(0).min(512 * 1024);
            }
        }
    }

    while buf.len() < header_end + content_len {
        match stream.read(&mut tmp) {
            Ok(0) | Err(_) => break,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
        }
    }

    let body_end = (header_end + content_len).min(buf.len());
    let body = String::from_utf8_lossy(&buf[header_end..body_end]).into_owned();
    Some((method, path, body))
}

pub(crate) fn send_http_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) {
    let header = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        status,
        content_type,
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

pub(crate) fn extract_json_bool(body: &str, key: &str) -> Option<bool> {
    let pat = format!("\"{}\"", key);
    let pos = body.find(&pat)? + pat.len();
    let rest = body[pos..].trim_start().strip_prefix(':')?.trim_start();
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

pub fn run_chat_web_server_with_babelea(
    host: &str,
    port: u16,
    ckpt_dir: &str,
    default_pmi: f32,
    explicit_roots: &[PathBuf],
    babelea_default_on: bool,
) {
    let (model, loaded_dir, step, val_bpb) = load_best_or_fallback(ckpt_dir);
    let kb = LocalWaterfallKb::load_default();
    let alloc_p = model.total_params_allocated();
    let active_p = model.total_params_active();
    let kb_len = kb.entries.len();

    let bab_roots = discover_babelea_roots(explicit_roots);
    let bab_cache = default_cache_path_for_roots(&bab_roots);
    let bab_stats_path = default_stats_path_for_cache(&bab_cache);
    let mut bab_stats = SidecarStatsStore::load_or_default(&bab_stats_path);
    let bab_max_span = default_max_span_bytes();
    let bab_cfg = MmuConfig {
        budget_tokens: 1024,
        ..MmuConfig::default()
    };
    let mut bab_sessions: HashMap<String, SessionMmu> = HashMap::new();
    let (mut bab_files, mut bab_spans) = (0usize, 0usize);
    if babelea_default_on && !bab_roots.is_empty() {
        if let Ok((_, st)) = MappedSpanIndex::open_or_sync(&bab_roots, &bab_cache, bab_max_span) {
            bab_files = st.files_total;
            bab_spans = st.spans_total;
        }
    }

    let addr = format!("{}:{}", host, port);
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| {
        panic!(
            "Failed to bind Waterfall-1M Chat Studio on `{}`: {}",
            addr, e
        )
    });

    println!("==================================================================================================");
    println!(
        "  Waterfall-Council v3.2-1M (8-Clone x 8-Seat Waterfall Swarm) — Web Chat Studio Ready!"
    );
    println!("  URL       : http://localhost:{}", port);
    println!(
        "  Checkpoint: `{}/best_waterfall_1m.bin` (step={}, Unseen Val BPB={:.4})",
        loaded_dir, step, val_bpb
    );
    println!(
        "  Params    : Active = {} / Allocated = {} (< 993,905 minidora-1M! 8台同一重みスワーム)",
        active_p, alloc_p
    );
    println!(
        "  Local KB  : {} Japanese passages indexed in RAM (Auto Seats 1..7)",
        kb_len
    );
    println!(
        "  Babelea   : {} ({} files / {} causal & AST spans via mmap, cache={})",
        if babelea_default_on && !bab_roots.is_empty() {
            "ON"
        } else {
            "OFF"
        },
        bab_files,
        bab_spans,
        bab_cache.display()
    );
    println!("==================================================================================================");
    let _ = io::stdout().flush();

    for incoming in listener.incoming() {
        let Ok(mut stream) = incoming else {
            continue;
        };
        let Some((method, path, body)) = read_http_request(&mut stream) else {
            continue;
        };

        if method == "OPTIONS" {
            send_http_response(
                &mut stream,
                "204 No Content",
                "text/plain; charset=utf-8",
                b"",
            );
            continue;
        }

        let clean_path = path.split('?').next().unwrap_or("/");
        match (method.as_str(), clean_path) {
            ("GET", "/") | ("GET", "/index.html") => {
                send_http_response(
                    &mut stream,
                    "200 OK",
                    "text/html; charset=utf-8",
                    CHAT_HTML.as_bytes(),
                );
            }
            ("GET", "/api/health") | ("GET", "/api/info") => {
                let roots_str: Vec<String> = bab_roots
                    .iter()
                    .map(|p| p.to_string_lossy().into_owned())
                    .collect();
                let info = format!(
                    "{{\"status\":\"ok\",\"model\":\"Waterfall-Council v3.2-1M (8x8 Waterfall Swarm)\",\"ckpt_dir\":\"{}\",\"step\":{},\"val_bpb\":{:.4},\"active_params\":{},\"allocated_params\":{},\"swarm_clones\":{},\"kb_passages\":{},\"minidora_1m_params\":993905,\"default_pmi\":{:.2},\"babelea_enabled\":{},\"babelea_files\":{},\"babelea_spans\":{},\"babelea_roots\":\"{}\"}}",
                    json_escape(&loaded_dir),
                    step,
                    val_bpb,
                    active_p,
                    alloc_p,
                    SWARM_CLONES,
                    kb_len,
                    default_pmi,
                    if babelea_default_on && !bab_roots.is_empty() { "true" } else { "false" },
                    bab_files,
                    bab_spans,
                    json_escape(&roots_str.join(", "))
                );
                send_http_response(
                    &mut stream,
                    "200 OK",
                    "application/json; charset=utf-8",
                    info.as_bytes(),
                );
            }
            ("POST", "/api/chat") => {
                let prompt = extract_json_str(&body, "prompt").unwrap_or_default();
                if prompt.trim().is_empty() {
                    send_http_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json; charset=utf-8",
                        b"{\"error\":\"empty prompt\"}",
                    );
                    continue;
                }
                let doc_text = extract_json_str(&body, "doc_text").unwrap_or_default();
                let state_text = extract_json_str(&body, "state_text").unwrap_or_default();
                let session_id = extract_json_str(&body, "session_id")
                    .unwrap_or_else(|| String::from("web_default"));
                let bab_req_on = extract_json_bool(&body, "babelea_enabled")
                    .unwrap_or(babelea_default_on && !bab_roots.is_empty());

                let history: Vec<(String, String)> =
                    if let Some(packed) = extract_json_str(&body, "history_packed") {
                        packed
                            .split('\u{001e}')
                            .filter(|s| !s.is_empty())
                            .filter_map(|pair| {
                                let (u, a) = pair.split_once('\u{001f}')?;
                                Some((u.to_string(), a.to_string()))
                            })
                            .collect()
                    } else {
                        extract_json_history_array(&body)
                    };

                // When browser history was cleared (`history.is_empty()`), reset that session's MMU!
                if history.is_empty() {
                    bab_sessions.insert(session_id.clone(), SessionMmu::new());
                }

                let n_clones_req = extract_json_num(&body, "swarm_clones")
                    .map(|v| v as usize)
                    .unwrap_or(SWARM_CLONES)
                    .clamp(1, 32);
                let pmi = extract_json_num(&body, "pmi_lambda")
                    .map(|v| v as f32)
                    .unwrap_or(default_pmi)
                    .clamp(0.0, 0.5);
                let tau = extract_json_num(&body, "early_exit_tau")
                    .map(|v| v as f32)
                    .unwrap_or(0.0)
                    .clamp(0.0, 0.5);
                let max_bytes = extract_json_num(&body, "max_bytes")
                    .map(|v| v as usize)
                    .unwrap_or(420)
                    .clamp(48, 1152);
                let max_pixels = (max_bytes + 2) / 3;

                let is_pure_chat = state_text.trim().is_empty() && is_short_greeting(&prompt);

                let mut bab_groups: Vec<(String, Vec<String>)> = Vec::new();
                let mut bab_evidence: Vec<(EpistemicTier, String, String)> = Vec::new();
                let mut bab_json_prefix: Option<String> = None;
                let mut bab_json = String::from("{\"enabled\":false}");

                if bab_req_on && !bab_roots.is_empty() && doc_text.trim().is_empty() {
                    if is_pure_chat {
                        let sess_turn = bab_sessions
                            .get(&session_id)
                            .map(|s| s.turn_index)
                            .unwrap_or(0);
                        bab_json = format!(
                            "{{\"enabled\":true,\"passthrough\":true,\"reason\":\"chat_greeting\",\"turn\":{},\"total_tokens\":0,\"resident_tokens\":0,\"fleeting_tokens\":0,\"prefix_reused\":false,\"shared_prefix_bytes\":0,\"wand_us\":0,\"sync_us\":0,\"slots\":[],\"state_keys\":[]}}",
                            sess_turn
                        );
                    } else if let Ok((idx, sync_st)) =
                        MappedSpanIndex::open_or_sync(&bab_roots, &bab_cache, bab_max_span)
                    {
                        bab_files = sync_st.files_total;
                        bab_spans = sync_st.spans_total;
                        let st_vec = if state_text.trim().is_empty() {
                            Vec::new()
                        } else {
                            vec![state_text.trim().to_string()]
                        };
                        let sess = bab_sessions.entry(session_id.clone()).or_default();
                        let mmu_out = sess.execute_turn_with_stats(
                            &idx,
                            &prompt,
                            &st_vec,
                            &[],
                            &bab_cfg,
                            Some(&mut bab_stats),
                        );
                        bab_groups = build_babelea_seat_groups(&mmu_out, !st_vec.is_empty());
                        let eff_pass = mmu_out.passthrough || bab_groups.is_empty();
                        if !eff_pass {
                            bab_evidence = collect_babelea_evidence_for_verifier(&idx, &mmu_out);
                        }

                        let mut slots_arr = String::from("[");
                        if !eff_pass {
                            let mut first = true;
                            for sl in &mmu_out.selected_headers {
                                if sl.contains("waterfall_1m_chat.rs")
                                    || sl.contains("galois_waterfall_sft.rs")
                                {
                                    continue;
                                }
                                if !first {
                                    slots_arr.push(',');
                                }
                                first = false;
                                slots_arr.push('"');
                                slots_arr.push_str(&json_escape(sl));
                                slots_arr.push('"');
                            }
                        }
                        slots_arr.push(']');

                        let mut sk_arr = String::from("[");
                        for (ki, sk) in mmu_out.extracted_state_keys.iter().enumerate() {
                            if ki > 0 {
                                sk_arr.push(',');
                            }
                            sk_arr.push('"');
                            sk_arr.push_str(&json_escape(sk));
                            sk_arr.push('"');
                        }
                        sk_arr.push(']');

                        bab_json_prefix = Some(format!(
                            "{{\"enabled\":true,\"passthrough\":{},\"turn\":{},\"total_tokens\":{},\"resident_tokens\":{},\"fleeting_tokens\":{},\"prefix_reused\":{},\"shared_prefix_bytes\":{},\"trap_guards\":{},\"wand_us\":{},\"sync_us\":{},\"slots\":{},\"state_keys\":{},\"resident_prefix\":\"{}\",\"fleeting_tail\":\"{}\"",
                            if eff_pass { "true" } else { "false" },
                            sess.turn_index,
                            if eff_pass { 0 } else { mmu_out.total_tokens },
                            if eff_pass { 0 } else { mmu_out.resident_tokens },
                            if eff_pass { 0 } else { mmu_out.fleeting_tokens },
                            if !eff_pass && mmu_out.prefix_reused { "true" } else { "false" },
                            if eff_pass { 0 } else { mmu_out.shared_prefix_bytes },
                            if eff_pass { 0 } else { mmu_out.trap_guards_injected },
                            mmu_out.search_stats.elapsed_us,
                            sync_st.elapsed_us,
                            slots_arr,
                            sk_arr,
                            if eff_pass { String::new() } else { json_escape(&mmu_out.resident_prefix_text) },
                            if eff_pass { String::new() } else { json_escape(&mmu_out.fleeting_tail_text) }
                        ));
                    }
                }

                let res = run_waterfall_swarm_core(
                    &kb,
                    &prompt,
                    &history,
                    &doc_text,
                    &bab_groups,
                    n_clones_req,
                    pmi,
                    tau,
                    max_pixels,
                    |sb, lsh, mp, pmi_v, tau_v, scb| {
                        model.generate_batch_raw_seats_scored(sb, lsh, mp, pmi_v, tau_v, scb)
                    },
                );
                let (eff_winning_clone, eff_reply, ver_ok, ver_viols, ver_us) =
                    verify_and_rerank_swarm_output(
                        res.winning_clone,
                        &res.reply,
                        &res.clone_outputs,
                        &bab_evidence,
                    );
                if let Some(pref) = bab_json_prefix {
                    bab_json = format!(
                        "{pref},\"verified\":{},\"verify_violations\":{},\"verify_us\":{}}}",
                        if ver_ok { "true" } else { "false" },
                        ver_viols,
                        ver_us
                    );
                }
                if !bab_groups.is_empty() {
                    if let Some(sess) = bab_sessions.get_mut(&session_id) {
                        let ver_signal = if bab_evidence.is_empty() {
                            None
                        } else {
                            Some(ver_ok)
                        };
                        let _ = sess.record_turn_outcome(&mut bab_stats, &eff_reply, ver_signal);
                        let _ = bab_stats.save_atomic(&bab_stats_path);
                    }
                }
                let n_chars = eff_reply.chars().count();

                let mut seats_json = String::from("[");
                for (si, sp) in res.seat_previews.iter().enumerate() {
                    if si > 0 {
                        seats_json.push(',');
                    }
                    seats_json.push('"');
                    seats_json.push_str(&json_escape(sp));
                    seats_json.push('"');
                }
                seats_json.push(']');

                let mut clones_json = String::from("[");
                for (ci, (id, sc, txt)) in res.clone_outputs.iter().enumerate() {
                    if ci > 0 {
                        clones_json.push(',');
                    }
                    clones_json.push_str(&format!(
                        "{{\"clone\":{},\"score\":{:.2},\"text\":\"{}\"}}",
                        id,
                        sc,
                        json_escape(txt)
                    ));
                }
                clones_json.push(']');

                let resp = format!(
                    "{{\"reply\":\"{}\",\"latency_ms\":{:.1},\"swarm_clones\":{},\"winning_clone\":{},\"council_k\":{},\"doc_seats\":{},\"history_turns\":{},\"avg_speakers\":{:.2},\"chars\":{},\"has_eos\":{},\"valid_utf8\":{},\"babelea\":{},\"seats\":{},\"clones\":{}}}",
                    json_escape(&eff_reply),
                    res.latency_ms,
                    res.swarm_clones,
                    eff_winning_clone,
                    res.council_k,
                    res.doc_seats_count,
                    res.history_turns,
                    res.avg_speakers,
                    n_chars,
                    if res.has_eos { "true" } else { "false" },
                    if res.valid_utf8 { "true" } else { "false" },
                    bab_json,
                    seats_json,
                    clones_json
                );
                send_http_response(
                    &mut stream,
                    "200 OK",
                    "application/json; charset=utf-8",
                    resp.as_bytes(),
                );
            }
            _ => {
                send_http_response(
                    &mut stream,
                    "404 Not Found",
                    "text/plain; charset=utf-8",
                    b"Not Found",
                );
            }
        }
    }
}
