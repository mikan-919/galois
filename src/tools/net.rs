//! Shared HTTPS client, parallel shard downloader, seekable HTTP Range Parquet reader,
//! streaming `.jsonl` / `.jsonl.gz` readers, and Parquet row accessors (`--features tools`).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use bytes::Bytes;
use flate2::read::MultiGzDecoder;
use parquet::errors::ParquetError;
use parquet::file::reader::{ChunkReader, FileReader, Length, SerializedFileReader};
use parquet::record::{Field, Row};
use parquet::schema::types::Type;

pub const USER_AGENT: &str = "galois-tools/0.3.0 (+https://github.com/mikan-919/galois)";

pub fn http_agent(timeout_secs: u64) -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(30))
        .timeout_read(Duration::from_secs(timeout_secs))
        .timeout_write(Duration::from_secs(timeout_secs))
        .user_agent(USER_AGENT)
        .build()
}

pub fn fetch_json(url: &str, retries: usize) -> Result<serde_json::Value, String> {
    let agent = http_agent(60);
    for attempt in 0..retries.max(1) {
        match agent.get(url).set("Accept", "application/json").call() {
            Ok(resp) => {
                let txt = resp
                    .into_string()
                    .map_err(|e| format!("read response {}: {}", url, e))?;
                return serde_json::from_str(&txt)
                    .map_err(|e| format!("parse JSON {}: {}", url, e));
            }
            Err(e) => {
                if attempt + 1 >= retries.max(1) {
                    return Err(format!("GET {} failed: {}", url, e));
                }
                std::thread::sleep(Duration::from_millis(1000 * (attempt as u64 + 1)));
            }
        }
    }
    unreachable!()
}

pub fn list_parquet_urls(api_url: &str) -> Result<Vec<String>, String> {
    let val = fetch_json(api_url, 4)?;
    let arr = val
        .as_array()
        .ok_or_else(|| format!("expected JSON array of parquet URLs from {}", api_url))?;
    Ok(arr
        .iter()
        .filter_map(|v| v.as_str().map(|s| s.to_string()))
        .collect())
}

pub fn download_file(
    url: &str,
    dst: &Path,
    min_cached_bytes: u64,
    max_bytes: Option<u64>,
) -> Result<PathBuf, String> {
    if let Ok(md) = fs::metadata(dst) {
        if md.len() >= min_cached_bytes {
            return Ok(dst.to_path_buf());
        }
    }
    if let Some(parent) = dst.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {}", parent.display(), e))?;
    }
    let tmp = PathBuf::from(format!("{}.part.{}", dst.display(), std::process::id()));
    let agent = http_agent(300);

    for attempt in 0..4 {
        let t0 = Instant::now();
        let res = (|| -> Result<u64, String> {
            let resp = agent
                .get(url)
                .call()
                .map_err(|e| format!("GET {}: {}", url, e))?;
            let mut reader = resp.into_reader();
            let mut f =
                File::create(&tmp).map_err(|e| format!("create {}: {}", tmp.display(), e))?;
            let mut buf = vec![0u8; 4 * 1024 * 1024];
            let mut total = 0u64;
            loop {
                let n = reader
                    .read(&mut buf)
                    .map_err(|e| format!("read {}: {}", url, e))?;
                if n == 0 {
                    break;
                }
                if let Some(cap) = max_bytes {
                    if total + (n as u64) > cap {
                        let rem = (cap - total) as usize;
                        let slice = &buf[..rem.min(n)];
                        if let Some(nl) = slice.iter().rposition(|&b| b == b'\n') {
                            f.write_all(&slice[..=nl])
                                .map_err(|e| format!("write {}: {}", tmp.display(), e))?;
                            total += (nl + 1) as u64;
                        }
                        break;
                    }
                }
                f.write_all(&buf[..n])
                    .map_err(|e| format!("write {}: {}", tmp.display(), e))?;
                total += n as u64;
            }
            f.flush()
                .map_err(|e| format!("flush {}: {}", tmp.display(), e))?;
            Ok(total)
        })();

        match res {
            Ok(tot) => {
                fs::rename(&tmp, dst)
                    .map_err(|e| format!("rename {} -> {}: {}", tmp.display(), dst.display(), e))?;
                let dt = t0.elapsed().as_secs_f64().max(1e-3);
                let name = dst.file_name().and_then(|s| s.to_str()).unwrap_or("shard");
                println!(
                    "  [dl] {} ({:.1} MB in {:.1}s, {:.1} MB/s)",
                    name,
                    tot as f64 / 1e6,
                    dt,
                    (tot as f64 / 1e6) / dt
                );
                return Ok(dst.to_path_buf());
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp);
                if attempt == 3 {
                    return Err(format!("download failed for {}: {}", url, e));
                }
                std::thread::sleep(Duration::from_millis(1500 * (attempt as u64 + 1)));
            }
        }
    }
    unreachable!()
}

/// Download a batch of `(url, dst_path)` files in parallel with bounded worker threads.
pub fn download_many(
    jobs: &[(String, PathBuf)],
    workers: usize,
    min_cached_bytes: u64,
) -> Result<Vec<PathBuf>, String> {
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    let w = workers.max(1).min(jobs.len());
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let results: std::sync::Mutex<HashMap<usize, Result<PathBuf, String>>> =
        std::sync::Mutex::new(HashMap::new());

    std::thread::scope(|s| {
        for _ in 0..w {
            s.spawn(|| loop {
                let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= jobs.len() {
                    break;
                }
                let (ref url, ref dst) = jobs[i];
                let r = download_file(url, dst, min_cached_bytes, None);
                results.lock().unwrap().insert(i, r);
            });
        }
    });

    let mut map = results.into_inner().unwrap();
    let mut out = Vec::with_capacity(jobs.len());
    for i in 0..jobs.len() {
        out.push(map.remove(&i).unwrap()?);
    }
    Ok(out)
}

/// Stream UTF-8 lines directly from an HTTP(S) URL without buffering the full response.
pub fn stream_remote_lines(url: &str) -> Result<Box<dyn Iterator<Item = String>>, String> {
    let agent = http_agent(180);
    let resp = agent
        .get(url)
        .call()
        .map_err(|e| format!("GET {}: {}", url, e))?;
    let reader = BufReader::with_capacity(512 * 1024, resp.into_reader());
    Ok(Box::new(
        reader
            .lines()
            .map_while(Result::ok)
            .filter(|l| !l.trim().is_empty()),
    ))
}

/// Stream UTF-8 lines directly from a remote `.jsonl.gz` URL using streaming gzip decompression.
pub fn stream_remote_gz_lines(url: &str) -> Result<Box<dyn Iterator<Item = String>>, String> {
    let agent = http_agent(180);
    let resp = agent
        .get(url)
        .call()
        .map_err(|e| format!("GET {}: {}", url, e))?;
    let gz = MultiGzDecoder::new(resp.into_reader());
    let reader = BufReader::with_capacity(512 * 1024, gz);
    Ok(Box::new(
        reader
            .lines()
            .map_while(Result::ok)
            .filter(|l| !l.trim().is_empty()),
    ))
}

/// Seekable HTTP Range `ChunkReader` for column-pruned remote Parquet reading
/// (skips unrequested columns like 768-d embedding vectors!).
#[derive(Clone)]
pub struct HttpRangeReader {
    url: String,
    size: u64,
    agent: ureq::Agent,
}

impl HttpRangeReader {
    pub fn open(url: &str) -> Result<Self, String> {
        let agent = http_agent(60);
        for attempt in 0..4 {
            match agent.get(url).set("Range", "bytes=0-3").call() {
                Ok(resp) => {
                    let final_url = resp.get_url().to_string();
                    let size = resp
                        .header("content-range")
                        .and_then(|cr| cr.rsplit('/').next())
                        .and_then(|s| s.trim().parse::<u64>().ok())
                        .or_else(|| {
                            resp.header("content-length")
                                .and_then(|s| s.trim().parse::<u64>().ok())
                        })
                        .ok_or_else(|| format!("missing Content-Range/Length for {}", url))?;
                    return Ok(Self {
                        url: final_url,
                        size,
                        agent,
                    });
                }
                Err(e) => {
                    if attempt == 3 {
                        return Err(format!("Range probe failed for {}: {}", url, e));
                    }
                    std::thread::sleep(Duration::from_millis(1000 * (attempt as u64 + 1)));
                }
            }
        }
        unreachable!()
    }

    fn fetch_range(&self, start: u64, len: usize) -> io::Result<Vec<u8>> {
        if start >= self.size || len == 0 {
            return Ok(Vec::new());
        }
        let end = (start + len as u64 - 1).min(self.size - 1);
        let range_hdr = format!("bytes={}-{}", start, end);
        for attempt in 0..4 {
            match self.agent.get(&self.url).set("Range", &range_hdr).call() {
                Ok(resp) => {
                    let mut out = Vec::with_capacity((end - start + 1) as usize);
                    resp.into_reader().read_to_end(&mut out)?;
                    return Ok(out);
                }
                Err(e) => {
                    if attempt == 3 {
                        return Err(io::Error::new(
                            io::ErrorKind::Other,
                            format!("HTTP Range {} for {}: {}", range_hdr, self.url, e),
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(800 * (attempt as u64 + 1)));
                }
            }
        }
        unreachable!()
    }
}

pub struct HttpRangeStream {
    reader: HttpRangeReader,
    pos: u64,
    buf: Vec<u8>,
    buf_pos: usize,
}

impl Read for HttpRangeStream {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if self.buf_pos >= self.buf.len() {
            if self.pos >= self.reader.size {
                return Ok(0);
            }
            let chunk_len = dst.len().max(4 * 1024 * 1024);
            self.buf = self.reader.fetch_range(self.pos, chunk_len)?;
            self.buf_pos = 0;
            self.pos += self.buf.len() as u64;
            if self.buf.is_empty() {
                return Ok(0);
            }
        }
        let avail = self.buf.len() - self.buf_pos;
        let n = avail.min(dst.len());
        dst[..n].copy_from_slice(&self.buf[self.buf_pos..self.buf_pos + n]);
        self.buf_pos += n;
        Ok(n)
    }
}

impl Length for HttpRangeReader {
    fn len(&self) -> u64 {
        self.size
    }
}

impl ChunkReader for HttpRangeReader {
    type T = HttpRangeStream;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        Ok(HttpRangeStream {
            reader: self.clone(),
            pos: start,
            buf: Vec::new(),
            buf_pos: 0,
        })
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<Bytes> {
        let data = self
            .fetch_range(start, length)
            .map_err(|e| ParquetError::General(e.to_string()))?;
        Ok(Bytes::from(data))
    }
}

// =============================================================================
// Parquet Projection & Row Field Helpers
// =============================================================================

pub fn project_columns(reader: &dyn FileReader, cols: &[&str]) -> Option<Type> {
    let schema = reader.metadata().file_metadata().schema();
    let wanted: HashSet<&str> = cols.iter().copied().collect();
    let fields: Vec<_> = schema
        .get_fields()
        .iter()
        .filter(|f| wanted.contains(f.name()))
        .cloned()
        .collect();
    if fields.is_empty() {
        return None;
    }
    Type::group_type_builder(schema.name())
        .with_fields(fields)
        .build()
        .ok()
}

/// Iterate projected rows of a local Parquet file, stopping early if `f` returns `false`.
pub fn for_each_parquet_row<F>(path: &Path, cols: &[&str], mut f: F) -> Result<(), String>
where
    F: FnMut(&Row) -> bool,
{
    let file = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
    let reader = SerializedFileReader::new(file)
        .map_err(|e| format!("parquet {}: {}", path.display(), e))?;
    for_each_reader_row(&reader, cols, &mut f)
}

/// Iterate projected rows of a remote Parquet URL via seekable HTTP Range requests.
pub fn for_each_remote_parquet_row<F>(url: &str, cols: &[&str], mut f: F) -> Result<(), String>
where
    F: FnMut(&Row) -> bool,
{
    let range_reader = HttpRangeReader::open(url)?;
    let reader = SerializedFileReader::new(range_reader)
        .map_err(|e| format!("remote parquet {}: {}", url, e))?;
    for_each_reader_row(&reader, cols, &mut f)
}

fn for_each_reader_row<R: ChunkReader + 'static, F>(
    reader: &SerializedFileReader<R>,
    cols: &[&str],
    f: &mut F,
) -> Result<(), String>
where
    F: FnMut(&Row) -> bool,
{
    let proj = project_columns(reader, cols);
    for rg_idx in 0..reader.num_row_groups() {
        let rg = reader
            .get_row_group(rg_idx)
            .map_err(|e| format!("row_group {}: {}", rg_idx, e))?;
        let iter = rg
            .get_row_iter(proj.clone())
            .map_err(|e| format!("row_iter {}: {}", rg_idx, e))?;
        for row_res in iter {
            let row = row_res.map_err(|e| format!("row decode: {}", e))?;
            if !f(&row) {
                return Ok(());
            }
        }
    }
    Ok(())
}

pub fn row_field<'a>(row: &'a Row, name: &str) -> Option<&'a Field> {
    row.get_column_iter()
        .find(|(k, _)| k.as_str() == name)
        .map(|(_, v)| v)
}

pub fn field_as_str(field: &Field) -> Option<&str> {
    match field {
        Field::Str(s) => Some(s.as_str()),
        Field::Bytes(b) => std::str::from_utf8(b.data()).ok(),
        _ => None,
    }
}

pub fn row_str<'a>(row: &'a Row, name: &str) -> Option<&'a str> {
    row_field(row, name).and_then(field_as_str)
}

pub fn row_f64(row: &Row, name: &str) -> Option<f64> {
    match row_field(row, name)? {
        Field::Double(v) => Some(*v),
        Field::Float(v) => Some(*v as f64),
        Field::Int(v) => Some(*v as f64),
        Field::Long(v) => Some(*v as f64),
        Field::UInt(v) => Some(*v as f64),
        Field::ULong(v) => Some(*v as f64),
        Field::Short(v) => Some(*v as f64),
        Field::UShort(v) => Some(*v as f64),
        Field::Byte(v) => Some(*v as f64),
        Field::UByte(v) => Some(*v as f64),
        Field::Str(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    }
}

pub fn row_i64(row: &Row, name: &str) -> Option<i64> {
    match row_field(row, name)? {
        Field::Long(v) => Some(*v),
        Field::Int(v) => Some(*v as i64),
        Field::ULong(v) => Some(*v as i64),
        Field::UInt(v) => Some(*v as i64),
        Field::Short(v) => Some(*v as i64),
        Field::UShort(v) => Some(*v as i64),
        Field::Byte(v) => Some(*v as i64),
        Field::UByte(v) => Some(*v as i64),
        Field::Str(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    }
}

pub fn field_as_list(field: &Field) -> Option<&[Field]> {
    match field {
        Field::ListInternal(list) => Some(list.elements()),
        _ => None,
    }
}

pub fn field_as_group(field: &Field) -> Option<&Row> {
    match field {
        Field::Group(r) => Some(r),
        _ => None,
    }
}

pub fn field_as_bool(field: &Field) -> Option<bool> {
    match field {
        Field::Bool(b) => Some(*b),
        _ => None,
    }
}

/// Extract `(role, content)` turns from a Parquet `conversations` / `chosen` / `rejected` list-of-struct column.
pub fn extract_parquet_conv_turns(row: &Row, col: &str) -> Vec<(String, String)> {
    let Some(elems) = row_field(row, col).and_then(field_as_list) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(elems.len());
    for el in elems {
        let Some(grp) = field_as_group(el) else {
            continue;
        };
        let role = row_str(grp, "role")
            .or_else(|| row_str(grp, "from"))
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let content = row_str(grp, "content")
            .or_else(|| row_str(grp, "value"))
            .unwrap_or("")
            .trim()
            .to_string();
        out.push((role, content));
    }
    out
}

/// Extract a list of strings from a Parquet `List<Utf8>` column.
pub fn extract_parquet_str_list(row: &Row, col: &str) -> Vec<String> {
    let Some(elems) = row_field(row, col).and_then(field_as_list) else {
        return Vec::new();
    };
    elems
        .iter()
        .filter_map(|el| field_as_str(el).map(|s| s.to_string()))
        .collect()
}

/// Extract a list of optional booleans from a Parquet `List<Boolean>` column.
pub fn extract_parquet_bool_list(row: &Row, col: &str) -> Vec<Option<bool>> {
    let Some(elems) = row_field(row, col).and_then(field_as_list) else {
        return Vec::new();
    };
    elems.iter().map(field_as_bool).collect()
}

/// Percent-encode a URL path segment (RFC 3986 unreserved characters kept intact).
pub fn url_encode_component(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}
