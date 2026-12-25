#[allow(unused_imports)]
use super::*;

pub fn run_chat_repl(ckpt_dir: &str, mut pmi_lambda: f32, mut early_exit_tau: f32) {
    let (model, loaded_dir, step, val_bpb) = load_best_or_fallback(ckpt_dir);
    let kb = LocalWaterfallKb::load_default();
    let alloc_p = model.total_params_allocated();
    let active_p = model.total_params_active();
    let mut max_pixels = 140usize; // 420 UTF-8 bytes
    let mut swarm_clones = SWARM_CLONES;
    let mut history: Vec<(String, String)> = Vec::new();
    let mut doc_text = String::new();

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
    println!("  Commands  : `/swarm <1..32>` スワーム台数変更 | `/clear` 履歴消去 | `/doc <参考文>` 手動参考文 | `/pmi` | `/tau` | `/quit`");
    println!("==================================================================================================");

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut line = String::new();

    loop {
        print!(
            "\n[Turn {} | {}-Clone Waterfall | pmi={:.2}] You > ",
            history.len() + 1,
            swarm_clones,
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
            println!("  -> 会話履歴をクリアしました。");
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

        let res = run_waterfall_swarm_core(
            &kb,
            trimmed,
            &history,
            &doc_text,
            swarm_clones,
            pmi_lambda,
            early_exit_tau,
            max_pixels,
            |sb, lsh, mp, pmi, tau, scb| {
                model.generate_batch_raw_seats_scored(sb, lsh, mp, pmi, tau, scb)
            },
        );

        println!(
            "\nGalois-0.98M [Clone #{}/{}] > {}",
            res.winning_clone, res.swarm_clones, res.reply
        );
        println!(
            "  [{:.1} ms | {}-Clone x K={} Waterfall (avg {:.2}/{} spoken, AutoDoc={}) | {}字 | EOS={}]",
            res.latency_ms,
            res.swarm_clones,
            res.council_k,
            res.avg_speakers,
            res.council_k,
            res.doc_seats_count,
            res.reply.chars().count(),
            if res.has_eos { "✓" } else { "max" }
        );

        history.push((trimmed.to_string(), res.reply));
    }
}

pub(crate) use crate::shared::json::{
    extract_json_f64 as extract_json_num, extract_json_str, json_escape,
};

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

pub fn run_chat_web_server(host: &str, port: u16, ckpt_dir: &str, default_pmi: f32) {
    let (model, loaded_dir, step, val_bpb) = load_best_or_fallback(ckpt_dir);
    let kb = LocalWaterfallKb::load_default();
    let alloc_p = model.total_params_allocated();
    let active_p = model.total_params_active();
    let kb_len = kb.entries.len();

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
    println!("  Bind      : {}", addr);
    println!("  URL       : http://{}:{}", host, port);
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
                let info = format!(
                    "{{\"status\":\"ok\",\"model\":\"Waterfall-Council v3.2-1M (8x8 Waterfall Swarm)\",\"ckpt_dir\":\"{}\",\"step\":{},\"val_bpb\":{:.4},\"active_params\":{},\"allocated_params\":{},\"swarm_clones\":{},\"kb_passages\":{},\"minidora_1m_params\":993905,\"default_pmi\":{:.2}}}",
                    json_escape(&loaded_dir),
                    step,
                    val_bpb,
                    active_p,
                    alloc_p,
                    SWARM_CLONES,
                    kb_len,
                    default_pmi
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

                let res = run_waterfall_swarm_core(
                    &kb,
                    &prompt,
                    &history,
                    &doc_text,
                    n_clones_req,
                    pmi,
                    tau,
                    max_pixels,
                    |sb, lsh, mp, pmi_v, tau_v, scb| {
                        model.generate_batch_raw_seats_scored(sb, lsh, mp, pmi_v, tau_v, scb)
                    },
                );
                let n_chars = res.reply.chars().count();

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
                    "{{\"reply\":\"{}\",\"latency_ms\":{:.1},\"swarm_clones\":{},\"winning_clone\":{},\"council_k\":{},\"doc_seats\":{},\"history_turns\":{},\"avg_speakers\":{:.2},\"chars\":{},\"has_eos\":{},\"valid_utf8\":{},\"seats\":{},\"clones\":{}}}",
                    json_escape(&res.reply),
                    res.latency_ms,
                    res.swarm_clones,
                    res.winning_clone,
                    res.council_k,
                    res.doc_seats_count,
                    res.history_turns,
                    res.avg_speakers,
                    n_chars,
                    if res.has_eos { "true" } else { "false" },
                    if res.valid_utf8 { "true" } else { "false" },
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
