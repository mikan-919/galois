//! Unified Rust Hugging Face Hub HTTPS + Git-LFS (basic & multipart S3) & `rclone` uploader.
//!
//! Replaces `scripts/upload_hf.py`, `scripts/upload_hf_1m.py`, and `scripts/upload_hf_mes_moe.py`.

use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};

use crate::shared::sha256::{base64_encode, format_bytes, hex_encode, Sha256Hasher};

use super::net::{http_agent, url_encode_component};

const STREAM_CHUNK_BYTES: usize = 8 * 1024 * 1024;

fn hf_endpoint() -> String {
    env::var("HF_ENDPOINT")
        .unwrap_or_else(|_| "https://huggingface.co".to_string())
        .trim_end_matches('/')
        .to_string()
}

pub fn resolve_hf_token(explicit: Option<&str>) -> Option<String> {
    if let Some(t) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(t.to_string());
    }
    for key in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(v) = env::var(key) {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    let home = env::var("HOME").ok().map(PathBuf::from);
    let hf_home = env::var("HF_HOME")
        .ok()
        .map(PathBuf::from)
        .or_else(|| home.map(|h| h.join(".cache").join("huggingface")));
    let token_path = env::var("HF_TOKEN_PATH")
        .ok()
        .map(PathBuf::from)
        .or_else(|| hf_home.map(|h| h.join("token")));
    if let Some(tp) = token_path {
        if let Ok(raw) = fs::read_to_string(tp) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

fn sha256_and_sample(path: &Path) -> io::Result<(String, u64, String)> {
    let mut f = File::open(path)?;
    let mut h = Sha256Hasher::new();
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
    let mut total = 0u64;
    let mut sample = Vec::with_capacity(512);
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        if sample.len() < 512 {
            let take = (512 - sample.len()).min(n);
            sample.extend_from_slice(&buf[..take]);
        }
        h.update(&buf[..n]);
        total += n as u64;
    }
    Ok((hex_encode(&h.finalize()), total, base64_encode(&sample)))
}

struct FileSliceReader {
    file: File,
    remaining: u64,
}

impl FileSliceReader {
    fn open(path: &Path, start: u64, length: u64) -> io::Result<Self> {
        let mut file = File::open(path)?;
        file.seek(SeekFrom::Start(start))?;
        Ok(Self {
            file,
            remaining: length,
        })
    }
}

impl Read for FileSliceReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.remaining == 0 {
            return Ok(0);
        }
        let max_len = (self.remaining as usize).min(buf.len());
        let n = self.file.read(&mut buf[..max_len])?;
        self.remaining = self.remaining.saturating_sub(n as u64);
        Ok(n)
    }
}

fn http_request_raw(
    method: &str,
    url: &str,
    token: Option<&str>,
    payload: Option<&[u8]>,
    content_type: &str,
    accept: &str,
    extra_headers: &BTreeMap<String, String>,
) -> Result<(u16, String, BTreeMap<String, String>), String> {
    let agent = http_agent(300);
    let mut req = agent.request(method, url).set("Accept", accept);
    if payload.is_some() {
        req = req.set("Content-Type", content_type);
    }
    if let Some(tok) = token {
        req = req.set("Authorization", &format!("Bearer {}", tok));
    }
    for (k, v) in extra_headers {
        req = req.set(k, v);
    }
    let resp = match payload {
        Some(bytes) => req.send_bytes(bytes),
        None => req.call(),
    };
    match resp {
        Ok(r) => {
            let status = r.status();
            let mut hdrs = BTreeMap::new();
            for name in r.headers_names() {
                if let Some(val) = r.header(&name) {
                    hdrs.insert(name.to_ascii_lowercase(), val.to_string());
                }
            }
            let body = r
                .into_string()
                .map_err(|e| format!("read response {} {}: {}", method, url, e))?;
            Ok((status, body, hdrs))
        }
        Err(ureq::Error::Status(code, r)) => {
            let body = r.into_string().unwrap_or_default();
            Err(format!("HTTP {} for {} {}: {}", code, method, url, body))
        }
        Err(ureq::Error::Transport(t)) => Err(format!("transport error {} {}: {}", method, url, t)),
    }
}

fn http_request_json(
    method: &str,
    url: &str,
    token: Option<&str>,
    payload: Option<&Value>,
    content_type: &str,
    accept: &str,
    extra_headers: &BTreeMap<String, String>,
) -> Result<(u16, Value, BTreeMap<String, String>), String> {
    let body_bytes = payload.map(|v| serde_json::to_vec(v).unwrap_or_default());
    let (status, raw, hdrs) = http_request_raw(
        method,
        url,
        token,
        body_bytes.as_deref(),
        content_type,
        accept,
        extra_headers,
    )?;
    let parsed = if raw.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str(&raw).map_err(|e| format!("invalid JSON from {}: {}", url, e))?
    };
    Ok((status, parsed, hdrs))
}

fn put_file_slice(
    url: &str,
    path: &Path,
    start: u64,
    length: u64,
    headers: &BTreeMap<String, String>,
) -> Result<BTreeMap<String, String>, String> {
    let agent = http_agent(3600);
    let mut req = agent
        .put(url)
        .set("Content-Length", &length.to_string())
        .set("Content-Type", "application/octet-stream");
    for (k, v) in headers {
        req = req.set(k, v);
    }
    let reader = FileSliceReader::open(path, start, length)
        .map_err(|e| format!("open {} for PUT: {}", path.display(), e))?;
    match req.send(reader) {
        Ok(r) => {
            let mut out = BTreeMap::new();
            for name in r.headers_names() {
                if let Some(val) = r.header(&name) {
                    out.insert(name.to_ascii_lowercase(), val.to_string());
                }
            }
            let _ = r.into_string();
            Ok(out)
        }
        Err(ureq::Error::Status(code, r)) => {
            let body = r.into_string().unwrap_or_default();
            Err(format!("LFS PUT HTTP {} for {}: {}", code, url, body))
        }
        Err(ureq::Error::Transport(t)) => {
            Err(format!("LFS PUT transport error for {}: {}", url, t))
        }
    }
}

fn lfs_upload_object(
    endpoint: &str,
    repo_id: &str,
    revision: &str,
    local_path: &Path,
    oid: &str,
    size: u64,
    token: &str,
) -> Result<(), String> {
    let batch_url = format!("{}/{}.git/info/lfs/objects/batch", endpoint, repo_id);
    let batch_req = json!({
        "operation": "upload",
        "transfers": ["basic", "multipart"],
        "hash_algo": "sha_256",
        "ref": { "name": format!("refs/heads/{}", revision) },
        "objects": [{ "oid": oid, "size": size }],
    });
    let (_, batch_resp, _) = http_request_json(
        "POST",
        &batch_url,
        Some(token),
        Some(&batch_req),
        "application/vnd.git-lfs+json",
        "application/vnd.git-lfs+json",
        &BTreeMap::new(),
    )?;
    let transfer = batch_resp
        .get("transfer")
        .and_then(Value::as_str)
        .unwrap_or("basic");
    let obj = batch_resp
        .get("objects")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .ok_or_else(|| "missing objects[0] in LFS batch response".to_string())?;
    if let Some(err) = obj.get("error") {
        return Err(format!(
            "LFS batch error for {}: {}",
            local_path.display(),
            err
        ));
    }
    let Some(actions) = obj.get("actions").and_then(Value::as_object) else {
        println!(
            "[hf-lfs] Object {} already present on Hub LFS.",
            &oid[..oid.len().min(12)]
        );
        return Ok(());
    };
    let Some(upload_action) = actions.get("upload") else {
        println!(
            "[hf-lfs] Object {} already present on Hub LFS.",
            &oid[..oid.len().min(12)]
        );
        return Ok(());
    };
    let href = upload_action
        .get("href")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing upload.href".to_string())?;
    let mut action_headers = BTreeMap::new();
    if let Some(hm) = upload_action.get("header").and_then(Value::as_object) {
        for (k, v) in hm {
            if let Some(s) = v.as_str() {
                action_headers.insert(k.clone(), s.to_string());
            }
        }
    }

    if transfer == "multipart" {
        let chunk_size: u64 = action_headers
            .remove("chunk_size")
            .ok_or_else(|| "multipart transfer missing chunk_size header".to_string())?
            .parse()
            .map_err(|_| "invalid chunk_size in multipart header".to_string())?;
        let mut parts: Vec<(u64, String)> = action_headers
            .iter()
            .filter_map(|(k, v)| k.parse::<u64>().ok().map(|n| (n, v.clone())))
            .collect();
        parts.sort_by_key(|(n, _)| *n);
        let total_parts = parts.len();
        let mut completed = Vec::with_capacity(total_parts);
        for (idx, (part_num, part_url)) in parts.into_iter().enumerate() {
            let offset = (idx as u64) * chunk_size;
            let part_len = chunk_size.min(size.saturating_sub(offset));
            println!(
                "[hf-lfs]   part {}/{} ({}) ...",
                part_num,
                total_parts,
                format_bytes(part_len)
            );
            let resp_hdrs =
                put_file_slice(&part_url, local_path, offset, part_len, &BTreeMap::new())?;
            let etag = resp_hdrs
                .get("etag")
                .cloned()
                .ok_or_else(|| format!("missing ETag from multipart part {}", part_num))?;
            completed.push(json!({ "partNumber": part_num, "etag": etag }));
        }
        let complete_body = json!({ "oid": oid, "parts": completed });
        let bytes = serde_json::to_vec(&complete_body).unwrap_or_default();
        http_request_raw(
            "POST",
            href,
            None,
            Some(&bytes),
            "application/vnd.git-lfs+json",
            "application/vnd.git-lfs+json",
            &BTreeMap::new(),
        )?;
    } else {
        put_file_slice(href, local_path, 0, size, &action_headers)?;
    }

    if let Some(verify_action) = actions.get("verify") {
        if let Some(vhref) = verify_action.get("href").and_then(Value::as_str) {
            let mut vhdrs = BTreeMap::new();
            let mut has_auth = false;
            if let Some(hm) = verify_action.get("header").and_then(Value::as_object) {
                for (k, v) in hm {
                    if k.eq_ignore_ascii_case("authorization") {
                        has_auth = true;
                    }
                    if let Some(s) = v.as_str() {
                        vhdrs.insert(k.clone(), s.to_string());
                    }
                }
            }
            let vbody =
                serde_json::to_vec(&json!({ "oid": oid, "size": size })).unwrap_or_default();
            http_request_raw(
                "POST",
                vhref,
                if has_auth { None } else { Some(token) },
                Some(&vbody),
                "application/vnd.git-lfs+json",
                "application/vnd.git-lfs+json",
                &vhdrs,
            )?;
        }
    }
    Ok(())
}

pub fn upload_to_hf_hub(
    repo_id: &str,
    files: &[(PathBuf, String)],
    token: &str,
    private: bool,
    revision: &str,
    commit_summary: &str,
) -> Result<(), String> {
    let endpoint = hf_endpoint();
    let (namespace, repo_name) = match repo_id.split_once('/') {
        Some((ns, nm)) => (Some(ns), nm),
        None => (None, repo_id),
    };
    let (_, whoami, _) = http_request_json(
        "GET",
        &format!("{}/api/whoami-v2", endpoint),
        Some(token),
        None,
        "application/json",
        "application/json",
        &BTreeMap::new(),
    )?;
    let user_name = whoami.get("name").and_then(Value::as_str);

    let mut create_payload = json!({
        "name": repo_name,
        "type": "model",
        "private": private,
    });
    if let Some(ns) = namespace {
        if Some(ns) != user_name {
            create_payload["organization"] = json!(ns);
        }
    }
    match http_request_json(
        "POST",
        &format!("{}/api/repos/create", endpoint),
        Some(token),
        Some(&create_payload),
        "application/json",
        "application/json",
        &BTreeMap::new(),
    ) {
        Ok(_) => println!("[hf] Created repository: {}/{}", endpoint, repo_id),
        Err(e) if e.contains("HTTP 409") => {
            println!("[hf] Repository exists: {}/{}", endpoint, repo_id);
        }
        Err(e) => return Err(e),
    }

    let quoted_rev = url_encode_component(revision);
    let preupload_url = format!(
        "{}/api/models/{}/preupload/{}",
        endpoint, repo_id, quoted_rev
    );
    let commit_url = format!("{}/api/models/{}/commit/{}", endpoint, repo_id, quoted_rev);

    let mut ndjson_lines = vec![serde_json::to_string(&json!({
        "key": "header",
        "value": { "summary": commit_summary },
    }))
    .unwrap()];

    for (local_path, path_in_repo) in files {
        let (oid, size, sample_b64) = sha256_and_sample(local_path)
            .map_err(|e| format!("hash {}: {}", local_path.display(), e))?;
        let pre_req = json!({
            "files": [{ "path": path_in_repo, "size": size, "sample": sample_b64 }]
        });
        let (_, pre_resp, _) = http_request_json(
            "POST",
            &preupload_url,
            Some(token),
            Some(&pre_req),
            "application/json",
            "application/json",
            &BTreeMap::new(),
        )?;
        let upload_mode = pre_resp
            .get("files")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(|f| f.get("uploadMode"))
            .and_then(Value::as_str)
            .unwrap_or("lfs");

        if upload_mode == "lfs" || size > 5 * 1024 * 1024 {
            println!(
                "[hf-lfs] Uploading {} -> {} ({}) ...",
                local_path.display(),
                path_in_repo,
                format_bytes(size)
            );
            lfs_upload_object(&endpoint, repo_id, revision, local_path, &oid, size, token)?;
            ndjson_lines.push(
                serde_json::to_string(&json!({
                    "key": "lfsFile",
                    "value": { "path": path_in_repo, "algo": "sha256", "oid": oid, "size": size },
                }))
                .unwrap(),
            );
        } else {
            let raw = fs::read(local_path)
                .map_err(|e| format!("read {}: {}", local_path.display(), e))?;
            let b64 = base64_encode(&raw);
            ndjson_lines.push(
                serde_json::to_string(&json!({
                    "key": "file",
                    "value": { "content": b64, "path": path_in_repo, "encoding": "base64" },
                }))
                .unwrap(),
            );
        }
    }

    let mut commit_body = ndjson_lines.join("\n");
    commit_body.push('\n');
    let (_, raw_commit, _) = http_request_raw(
        "POST",
        &commit_url,
        Some(token),
        Some(commit_body.as_bytes()),
        "application/x-ndjson",
        "application/json",
        &BTreeMap::new(),
    )?;
    let preview: String = raw_commit.trim().chars().take(160).collect();
    println!(
        "[hf] Commit succeeded -> {}/{} ({})",
        endpoint, repo_id, preview
    );
    Ok(())
}

fn sync_to_gdrive_rclone(
    src_dir: &Path,
    files: &[(PathBuf, String)],
    gdrive_dest: &str,
) -> Result<(), String> {
    let dest_root = gdrive_dest.trim_end_matches('/');
    let mut cmd = Command::new("rclone");
    cmd.args([
        "copy",
        "--stats-one-line",
        "-v",
        &format!("{}/", src_dir.display()),
        &format!("{}/", dest_root),
    ]);
    for (_, dst_name) in files {
        cmd.arg("--include").arg(format!("/{}", dst_name));
    }
    println!("[rclone] Uploading to {}/ ...", dest_root);
    let status = cmd
        .status()
        .map_err(|e| format!("failed to launch rclone: {}", e))?;
    if !status.success() {
        return Err(format!("rclone copy exited with {}", status));
    }
    Ok(())
}

fn collect_dir_files(root: &Path, cur: &Path, out: &mut Vec<(PathBuf, String)>) -> io::Result<()> {
    let mut entries: Vec<_> = fs::read_dir(cur)?.filter_map(Result::ok).collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let p = entry.path();
        let name = entry.file_name();
        let name_s = name.to_string_lossy();
        if name_s.starts_with('.') {
            continue;
        }
        if p.is_dir() {
            collect_dir_files(root, &p, out)?;
        } else if p.is_file() {
            let rel = p
                .strip_prefix(root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            out.push((p, rel));
        }
    }
    Ok(())
}

pub fn run_upload_cli(args: &[String]) {
    if args.is_empty() || matches!(args[0].as_str(), "help" | "--help" | "-h") {
        println!(
            r#"Usage: galois upload [OPTIONS]

Presets:
  --preset galois-00       Upload Galois-00 255M artifacts -> `mikan-919/galois-00`
  --preset galois-1m       Upload `dist/hf_galois_1m/` -> `mikan-919/galois-1m`
  --preset galois-mes-moe  Upload 6-scale `dist/hf_galois_mes_moe/` -> `mikan-919/galois-01`
  --preset galois-04       Upload `dist/hf_galois_04/` -> `mikan-919/galois-04`

Generic Upload Options:
  --repo-id <owner/repo>   Target Hugging Face repository
  --dir <local_dir>        Recursively upload all files in `<local_dir>`
  --file <src:dst>         Add an explicit local file -> repo path mapping (repeatable)
  --ckpt-dir <dir>         Checkpoint dir for `galois-00` preset
  --dist-dir <dir>         Bundle dir for `galois-1m` / `galois-mes-moe` presets
  --model-card <path>      Explicit README.md source for `galois-00`
  --revision <branch>      Target branch (default: `main`)
  --commit-summary <msg>   Commit message
  --private                Create repository as private if missing
  --token <tok>            Explicit HF token (defaults to HF_TOKEN / ~/.cache/huggingface/token)
  --sync-gdrive            Also copy planned files via `rclone` to `--gdrive-dest`
  --gdrive-only            Only sync via `rclone`, skip Hugging Face Hub
  --gdrive-dest <remote>   rclone destination (default: `gdrive:Galois/galois-00`)
  --dry-run                Validate local files and print upload plan without uploading"#
        );
        return;
    }

    let mut preset = String::new();
    let mut repo_id = String::new();
    let mut dir: Option<PathBuf> = None;
    let mut ckpt_dir = PathBuf::from("checkpoints_flagship/255m");
    let mut dist_dir: Option<PathBuf> = None;
    let mut model_card: Option<PathBuf> = None;
    let mut explicit_files: Vec<(PathBuf, String)> = Vec::new();
    let mut revision = "main".to_string();
    let mut commit_summary: Option<String> = None;
    let mut private = false;
    let mut token_arg: Option<String> = None;
    let mut sync_gdrive = false;
    let mut gdrive_only = false;
    let mut gdrive_dest = "gdrive:Galois/galois-00".to_string();
    let mut dry_run = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" if i + 1 < args.len() => {
                preset = args[i + 1].clone();
                i += 2;
            }
            "--repo-id" | "--repo" if i + 1 < args.len() => {
                repo_id = args[i + 1].clone();
                i += 2;
            }
            "--dir" if i + 1 < args.len() => {
                dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--ckpt-dir" if i + 1 < args.len() => {
                ckpt_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--dist-dir" if i + 1 < args.len() => {
                dist_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--model-card" if i + 1 < args.len() => {
                model_card = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--file" if i + 1 < args.len() => {
                let raw = &args[i + 1];
                if let Some((s, d)) = raw.split_once(':') {
                    explicit_files.push((PathBuf::from(s), d.to_string()));
                } else {
                    let p = PathBuf::from(raw);
                    let dst = p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("file")
                        .to_string();
                    explicit_files.push((p, dst));
                }
                i += 2;
            }
            "--revision" if i + 1 < args.len() => {
                revision = args[i + 1].clone();
                i += 2;
            }
            "--commit-summary" if i + 1 < args.len() => {
                commit_summary = Some(args[i + 1].clone());
                i += 2;
            }
            "--token" if i + 1 < args.len() => {
                token_arg = Some(args[i + 1].clone());
                i += 2;
            }
            "--gdrive-dest" if i + 1 < args.len() => {
                gdrive_dest = args[i + 1].clone();
                i += 2;
            }
            "--private" => {
                private = true;
                i += 1;
            }
            "--sync-gdrive" => {
                sync_gdrive = true;
                i += 1;
            }
            "--gdrive-only" => {
                gdrive_only = true;
                i += 1;
            }
            "--dry-run" => {
                dry_run = true;
                i += 1;
            }
            _ => i += 1,
        }
    }

    let mut plan: Vec<(PathBuf, String)> = Vec::new();
    let default_summary: String;
    let rclone_root: PathBuf;

    match preset.as_str() {
        "galois-00" => {
            if repo_id.is_empty() {
                repo_id = "mikan-919/galois-00".to_string();
            }
            let readme = model_card.unwrap_or_else(|| {
                let cands = [
                    ckpt_dir.join("README.md"),
                    ckpt_dir.join("MODEL_CARD_TEMPLATE.md"),
                    PathBuf::from("MODEL_CARD.md"),
                ];
                cands
                    .iter()
                    .find(|p| p.is_file())
                    .cloned()
                    .unwrap_or_else(|| cands[0].clone())
            });
            plan.push((readme, "README.md".to_string()));
            for f in ["best.galois", "chat.galois", "pretrain_log.jsonl"] {
                plan.push((ckpt_dir.join(f), f.to_string()));
            }
            default_summary = "feat(release): release Galois 0.1 (255M)".to_string();
            rclone_root = ckpt_dir.clone();
        }
        "galois-1m" => {
            if repo_id.is_empty() {
                repo_id = "mikan-919/galois-1m".to_string();
            }
            let dd = dist_dir.unwrap_or_else(|| PathBuf::from("dist/hf_galois_1m"));
            for f in [
                "README.md",
                "config.json",
                "configuration_galois_1m.py",
                "modeling_galois_1m.py",
                "inference.py",
                "evaluation_summary.json",
                "model.safetensors",
            ] {
                plan.push((dd.join(f), f.to_string()));
            }
            default_summary =
                "feat(galois-1m): release Pure Galois Waterfall-Council v3.2-1M (983,658 params)"
                    .to_string();
            rclone_root = dd;
        }
        "galois-mes-moe" => {
            if repo_id.is_empty() {
                repo_id = "mikan-919/galois-01".to_string();
            }
            let dd = dist_dir.unwrap_or_else(|| PathBuf::from("dist/hf_galois_mes_moe"));
            for f in [
                "README.md",
                "config.json",
                "configuration_galois_mes_moe.py",
                "modeling_galois_mes_moe.py",
                "inference.py",
                "scaling_summary.json",
                "model.safetensors",
            ] {
                plan.push((dd.join(f), f.to_string()));
            }
            for sc in ["1m", "480k", "240k", "120k", "60k", "30k"] {
                for sf in [
                    "config.json",
                    "configuration_galois_mes_moe.py",
                    "modeling_galois_mes_moe.py",
                    "model.safetensors",
                    "best_wf_mes_moe.bin",
                ] {
                    let rel = format!("scales/{}/{}", sc, sf);
                    plan.push((dd.join(&rel), rel));
                }
            }
            for ef in [
                "experiments/waterfall_mes_moe_scaling.json",
                "experiments/waterfall_mes_moe_1m_conv.json",
                "experiments/waterfall_mes_moe_60k_conv.json",
            ] {
                if dd.join(ef).is_file() {
                    plan.push((dd.join(ef), ef.to_string()));
                }
            }
            default_summary =
                "feat(galois-01): release 6-scale Waterfall x 4-Expert MES-MoE ladder (981K -> 33K)"
                    .to_string();
            rclone_root = dd;
        }
        "galois-04" | "g04" | "04" => {
            if repo_id.is_empty() {
                repo_id = "mikan-919/galois-04".to_string();
            }
            let dd = dist_dir.unwrap_or_else(|| PathBuf::from("dist/hf_galois_04"));
            for req in ["README.md", "config.json", "model.safetensors"] {
                if !dd.join(req).is_file() {
                    eprintln!(
                        "[upload error] missing required Galois-04 bundle file `{}` in {}",
                        req,
                        dd.display()
                    );
                    std::process::exit(1);
                }
            }
            if let Err(e) = collect_dir_files(&dd, &dd, &mut plan) {
                eprintln!("[upload error] scan {}: {}", dd.display(), e);
                std::process::exit(1);
            }
            default_summary =
                "feat(galois-04): release Galois-04 base-200m (2-Stage ICENet x 3-Stage Loop Trunk x De-ICE)"
                    .to_string();
            rclone_root = dd;
        }
        "" => {
            if let Some(ref d) = dir {
                if let Err(e) = collect_dir_files(d, d, &mut plan) {
                    eprintln!("[upload error] scan {}: {}", d.display(), e);
                    std::process::exit(1);
                }
            }
            plan.extend(explicit_files);
            default_summary = "chore(release): upload artifacts via galois CLI".to_string();
            rclone_root = dir.unwrap_or_else(|| PathBuf::from("."));
        }
        other => {
            eprintln!("[upload error] unknown --preset `{}`", other);
            std::process::exit(1);
        }
    }

    if plan.is_empty() {
        eprintln!("[upload error] no files planned for upload; pass --preset, --dir, or --file");
        std::process::exit(1);
    }

    let mut total_bytes = 0u64;
    for (src, dst) in &plan {
        let Ok(md) = fs::metadata(src) else {
            eprintln!(
                "[error] Missing required file: {} (-> {})",
                src.display(),
                dst
            );
            std::process::exit(1);
        };
        if !md.is_file() {
            eprintln!("[error] Not a regular file: {}", src.display());
            std::process::exit(1);
        }
        total_bytes += md.len();
        println!(
            "  [plan] {} -> {} ({})",
            src.display(),
            dst,
            format_bytes(md.len())
        );
    }
    println!(
        "  [total] {} files, {}",
        plan.len(),
        format_bytes(total_bytes)
    );

    if dry_run {
        return;
    }

    if sync_gdrive || gdrive_only {
        if let Err(e) = sync_to_gdrive_rclone(&rclone_root, &plan, &gdrive_dest) {
            eprintln!("[rclone error] {}", e);
            std::process::exit(1);
        }
        if gdrive_only {
            return;
        }
    }

    if repo_id.is_empty() {
        eprintln!("[upload error] --repo-id <owner/repo> is required");
        std::process::exit(1);
    }
    let Some(token) = resolve_hf_token(token_arg.as_deref()) else {
        eprintln!(
            "[error] No Hugging Face token found in --token, HF_TOKEN, or ~/.cache/huggingface/token"
        );
        std::process::exit(2);
    };
    let summary = commit_summary.unwrap_or(default_summary);
    if let Err(e) = upload_to_hf_hub(&repo_id, &plan, &token, private, &revision, &summary) {
        eprintln!("[upload error] {}", e);
        std::process::exit(1);
    }
}
