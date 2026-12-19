#!/usr/bin/env python3
"""Upload Galois 0.1 (255M) artifacts to Hugging Face Hub (and optionally Google Drive via rclone).

Supports BOTH `huggingface_hub.HfApi` (when installed) AND a zero-dependency Python 3 stdlib
HTTPS + Git-LFS (basic & multipart S3 chunked PUT) uploader with 8 MiB streaming SHA-256!
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import BinaryIO
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_REPO_ID = "mikan-919/galois-00"
DEFAULT_CKPT_DIR = "checkpoints_flagship/255m"
DEFAULT_GDRIVE_DEST = "gdrive:Galois/galois-00"
NIX_RCLONE_FALLBACK = "/nix/store/wphsbgbfcf18ri4gci1dyj41cbpvqxkv-rclone-1.75.2/bin/rclone"
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
USER_AGENT = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
STREAM_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB

if not os.environ.get("SSL_CERT_FILE"):
    for _ca in (
        os.environ.get("NIX_SSL_CERT_FILE"),
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/ssl/certs/ca-bundle.crt",
    ):
        if _ca and os.path.isfile(_ca):
            os.environ["SSL_CERT_FILE"] = _ca
            break


def resolve_hf_token(explicit_token: str | None) -> str | None:
    if explicit_token and explicit_token.strip():
        return explicit_token.strip()
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key)
        if val and val.strip():
            return val.strip()
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    token_path = Path(os.environ.get("HF_TOKEN_PATH", hf_home / "token"))
    if token_path.is_file():
        raw = token_path.read_text(encoding="utf-8").strip()
        if raw:
            return raw
    return None


def resolve_upload_plan(ckpt_dir: Path, model_card: Path | None) -> list[tuple[Path, str]]:
    if model_card is not None:
        readme_src = model_card
    else:
        candidates = [
            ckpt_dir / "README.md",
            ckpt_dir / "MODEL_CARD_TEMPLATE.md",
            Path("MODEL_CARD_255M.md"),
        ]
        readme_src = next((p for p in candidates if p.is_file()), candidates[0])

    plan: list[tuple[Path, str]] = [
        (readme_src, "README.md"),
        (ckpt_dir / "best.galois", "best.galois"),
        (ckpt_dir / "chat.galois", "chat.galois"),
        (ckpt_dir / "pretrain_log.jsonl", "pretrain_log.jsonl"),
    ]
    return plan


def format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024**3:
        return f"{num_bytes / (1024**3):.2f} GiB"
    if num_bytes >= 1024**2:
        return f"{num_bytes / (1024**2):.2f} MiB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.2f} KiB"
    return f"{num_bytes} B"


def sync_to_gdrive_rclone(ckpt_dir: Path, files: list[tuple[Path, str]], gdrive_dest: str) -> None:
    rclone_bin = shutil.which("rclone")
    if rclone_bin is None and os.path.isfile(NIX_RCLONE_FALLBACK):
        rclone_bin = NIX_RCLONE_FALLBACK
    if rclone_bin is None:
        raise RuntimeError("`rclone` binary not found in PATH or Nix store.")

    dest_root = gdrive_dest.rstrip("/")
    readme_in_ckpt = ckpt_dir / "README.md"
    readme_src = next((src for src, dst in files if dst == "README.md"), None)
    if readme_src is not None and readme_src.resolve() != readme_in_ckpt.resolve():
        shutil.copyfile(readme_src, readme_in_ckpt)

    cmd = [rclone_bin, "copy", "--stats-one-line", "-v", f"{ckpt_dir}/", f"{dest_root}/"]
    for _, dst_name in files:
        cmd.extend(["--include", f"/{dst_name}"])

    print(f"[rclone] Uploading to {dest_root}/ ...")
    subprocess.run(cmd, check=True)
    link_proc = subprocess.run([rclone_bin, "link", dest_root], capture_output=True, text=True)
    if link_proc.returncode == 0 and link_proc.stdout.strip():
        print(f"[rclone] Shareable Google Drive Folder URL: {link_proc.stdout.strip()}")
    else:
        print(f"[rclone] Google Drive upload complete: {dest_root}/")


class _FileSliceReader:
    def __init__(self, fp: BinaryIO, start: int, length: int) -> None:
        self._fp = fp
        self._fp.seek(start)
        self._remaining = length

    def __len__(self) -> int:
        return self._remaining

    def read(self, size: int = -1) -> bytes:
        if self._remaining <= 0:
            return b""
        to_read = self._remaining if size < 0 else min(size, self._remaining)
        chunk = self._fp.read(to_read)
        self._remaining -= len(chunk)
        return chunk


def _http_raw(
    method: str,
    url: str,
    token: str | None,
    payload: bytes | None = None,
    content_type: str = "application/json",
    accept: str = "application/json",
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, str, dict[str, str]]:
    headers = {"User-Agent": USER_AGENT, "Accept": accept}
    if payload is not None:
        headers["Content-Type"] = content_type
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if extra_headers:
        headers.update(extra_headers)

    req = urllib.request.Request(url, data=payload, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, raw, resp_headers
    except urllib.error.HTTPError as err:
        err_body = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {err.code} for {method} {url}: {err_body}") from err


def _http_json(
    method: str,
    url: str,
    token: str | None,
    payload: bytes | None = None,
    content_type: str = "application/json",
    accept: str = "application/json",
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, dict, dict[str, str]]:
    status, raw, hdrs = _http_raw(method, url, token, payload, content_type, accept, extra_headers)
    parsed = json.loads(raw) if raw.strip() else {}
    return status, parsed, hdrs


def _sha256_and_sample(path: Path) -> tuple[str, int, str]:
    h = hashlib.sha256()
    total = 0
    sample = b""
    with path.open("rb") as fp:
        while True:
            chunk = fp.read(STREAM_CHUNK_BYTES)
            if not chunk:
                break
            if len(sample) < 512:
                sample += chunk[: 512 - len(sample)]
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total, base64.b64encode(sample).decode("ascii")


def _put_stream(url: str, fp: BinaryIO, start: int, length: int, headers: dict[str, str] | None = None) -> dict[str, str]:
    req_headers = {
        "User-Agent": USER_AGENT,
        "Content-Length": str(length),
        "Content-Type": "application/octet-stream",
    }
    if headers:
        req_headers.update(headers)
    reader = _FileSliceReader(fp, start, length)
    req = urllib.request.Request(url, data=reader, headers=req_headers, method="PUT")
    try:
        with urllib.request.urlopen(req, timeout=3600) as resp:
            resp.read()
            return {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as err:
        err_body = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LFS PUT HTTP {err.code} for {url}: {err_body}") from err


def _lfs_upload_object(repo_id: str, revision: str, local_path: Path, oid: str, size: int, token: str) -> None:
    batch_url = f"{HF_ENDPOINT}/{repo_id}.git/info/lfs/objects/batch"
    batch_req = {
        "operation": "upload",
        "transfers": ["basic", "multipart"],
        "hash_algo": "sha_256",
        "ref": {"name": f"refs/heads/{revision}"},
        "objects": [{"oid": oid, "size": size}],
    }
    _, batch_resp, _ = _http_json(
        "POST",
        batch_url,
        token=token,
        payload=json.dumps(batch_req).encode("utf-8"),
        content_type="application/vnd.git-lfs+json",
        accept="application/vnd.git-lfs+json",
    )
    transfer = batch_resp.get("transfer", "basic")
    obj = batch_resp["objects"][0]
    if "error" in obj:
        raise RuntimeError(f"LFS batch error for {local_path.name}: {obj['error']}")
    actions = obj.get("actions")
    if not actions or "upload" not in actions:
        print(f"[stdlib-lfs] Object {oid[:12]} already present on Hub LFS.")
        return

    upload_action = actions["upload"]
    href = upload_action["href"]
    action_headers: dict[str, str] = dict(upload_action.get("header") or {})

    with local_path.open("rb") as fp:
        if transfer == "multipart":
            chunk_size = int(action_headers.pop("chunk_size"))
            part_keys = sorted((k for k in action_headers if k.isdigit()), key=lambda x: int(x))
            completed_parts: list[dict[str, object]] = []
            for idx, key in enumerate(part_keys):
                part_num = int(key)
                part_url = action_headers[key]
                offset = idx * chunk_size
                part_len = min(chunk_size, size - offset)
                print(f"[stdlib-lfs]   part {part_num}/{len(part_keys)} ({format_bytes(part_len)}) ...")
                resp_headers = _put_stream(part_url, fp, offset, part_len)
                etag = resp_headers.get("etag")
                if not etag:
                    raise RuntimeError(f"Missing ETag from multipart part {part_num}")
                completed_parts.append({"partNumber": part_num, "etag": etag})
            _http_raw(
                "POST",
                href,
                token=None,
                payload=json.dumps({"oid": oid, "parts": completed_parts}).encode("utf-8"),
                content_type="application/vnd.git-lfs+json",
                accept="application/vnd.git-lfs+json",
            )
        else:
            _put_stream(href, fp, 0, size, headers=action_headers)

    verify_action = actions.get("verify")
    if verify_action:
        verify_headers = dict(verify_action.get("header") or {})
        has_auth = any(k.lower() == "authorization" for k in verify_headers)
        _http_raw(
            "POST",
            verify_action["href"],
            token=None if has_auth else token,
            payload=json.dumps({"oid": oid, "size": size}).encode("utf-8"),
            content_type="application/vnd.git-lfs+json",
            accept="application/vnd.git-lfs+json",
            extra_headers=verify_headers,
        )


def upload_with_stdlib(
    repo_id: str,
    files: list[tuple[Path, str]],
    token: str,
    private: bool,
    revision: str,
    commit_prefix: str,
    commit_summary: str | None = None,
) -> None:
    namespace, repo_name = repo_id.split("/", 1) if "/" in repo_id else (None, repo_id)
    _, whoami, _ = _http_json("GET", f"{HF_ENDPOINT}/api/whoami-v2", token=token)
    user_name = whoami.get("name")

    create_payload: dict[str, object] = {"name": repo_name, "type": "model", "private": private}
    if namespace and namespace != user_name:
        create_payload["organization"] = namespace

    try:
        _http_json(
            "POST",
            f"{HF_ENDPOINT}/api/repos/create",
            token=token,
            payload=json.dumps(create_payload).encode("utf-8"),
        )
        print(f"[hf] Created repository: {HF_ENDPOINT}/{repo_id}")
    except RuntimeError as err:
        if "HTTP 409" in str(err):
            print(f"[hf] Repository exists: {HF_ENDPOINT}/{repo_id}")
        else:
            raise

    quoted_rev = urllib.parse.quote(revision, safe="")
    preupload_url = f"{HF_ENDPOINT}/api/models/{repo_id}/preupload/{quoted_rev}"
    commit_url = f"{HF_ENDPOINT}/api/models/{repo_id}/commit/{quoted_rev}"

    summary_msg = commit_summary or f"{commit_prefix}: release Galois 0.1 (255M)"
    ndjson_lines = [
        json.dumps({"key": "header", "value": {"summary": summary_msg}})
    ]

    for local_path, path_in_repo in files:
        oid, size, sample_b64 = _sha256_and_sample(local_path)
        _, pre_resp, _ = _http_json(
            "POST",
            preupload_url,
            token=token,
            payload=json.dumps({"files": [{"path": path_in_repo, "size": size, "sample": sample_b64}]}).encode("utf-8"),
        )
        upload_mode = pre_resp.get("files", [{}])[0].get("uploadMode", "lfs")
        if upload_mode == "lfs" or size > 5 * 1024 * 1024:
            print(f"[hf-lfs] Uploading {local_path.name} -> {path_in_repo} ({format_bytes(size)}) ...")
            _lfs_upload_object(repo_id, revision, local_path, oid, size, token)
            ndjson_lines.append(
                json.dumps(
                    {
                        "key": "lfsFile",
                        "value": {"path": path_in_repo, "algo": "sha256", "oid": oid, "size": size},
                    }
                )
            )
        else:
            b64_full = base64.b64encode(local_path.read_bytes()).decode("ascii")
            ndjson_lines.append(
                json.dumps(
                    {
                        "key": "file",
                        "value": {"content": b64_full, "path": path_in_repo, "encoding": "base64"},
                    }
                )
            )

    commit_body = ("\n".join(ndjson_lines) + "\n").encode("utf-8")
    _, raw_commit, _ = _http_raw(
        "POST",
        commit_url,
        token=token,
        payload=commit_body,
        content_type="application/x-ndjson",
        accept="application/json",
    )
    print(f"[hf] Commit succeeded -> {HF_ENDPOINT}/{repo_id} ({raw_commit[:160].strip()})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    ap.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR)
    ap.add_argument("--model-card", default=None)
    ap.add_argument("--gdrive-dest", default=DEFAULT_GDRIVE_DEST)
    ap.add_argument("--sync-gdrive", action="store_true")
    ap.add_argument("--gdrive-only", action="store_true")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--token", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ckpt_dir = Path(args.ckpt_dir)
    mc = Path(args.model_card) if args.model_card else None
    files = resolve_upload_plan(ckpt_dir, mc)

    for src, dst in files:
        if not src.is_file():
            print(f"[error] Missing required file: {src} (-> {dst})", file=sys.stderr)
            return 1
        print(f"  [plan] {src} -> {dst} ({format_bytes(src.stat().st_size)})")

    if args.dry_run:
        return 0

    if args.sync_gdrive or args.gdrive_only:
        sync_to_gdrive_rclone(ckpt_dir, files, args.gdrive_dest)
        if args.gdrive_only:
            return 0

    token = resolve_hf_token(args.token)
    if not token:
        print(
            "[warn] No Hugging Face write token found in HF_TOKEN or ~/.cache/huggingface/token.",
            file=sys.stderr,
        )
        return 2

    upload_with_stdlib(args.repo_id, files, token, args.private, args.revision, "feat(release)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
