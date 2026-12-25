//! Pure-Rust Hugging Face `.safetensors` binary serializer and inspector (`0` external crates).

use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;

use crate::shared::json::json_escape;

#[derive(Clone, Debug)]
pub struct TensorSlice<'a> {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: &'a [f32],
}

#[derive(Clone, Debug)]
pub struct TensorOwned {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// Write FP32 tensors and optional `__metadata__` entries to a valid `.safetensors` file atomically.
pub fn write_safetensors_f32(
    path: &Path,
    tensors: &[TensorOwned],
    metadata: &[(&str, &str)],
) -> io::Result<u64> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }

    let mut header = String::from("{");
    let mut first = true;
    if !metadata.is_empty() {
        header.push_str("\"__metadata__\":{");
        for (i, (k, v)) in metadata.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            header.push('"');
            header.push_str(&json_escape(k));
            header.push_str("\":\"");
            header.push_str(&json_escape(v));
            header.push('"');
        }
        header.push('}');
        first = false;
    }

    let mut offset: u64 = 0;
    for t in tensors {
        let expected_elems: usize = t.shape.iter().product();
        if expected_elems != t.data.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "tensor `{}` shape {:?} has {} elems, but buffer has {}",
                    t.name,
                    t.shape,
                    expected_elems,
                    t.data.len()
                ),
            ));
        }
        let byte_len = (t.data.len() as u64) * 4;
        let end = offset + byte_len;
        if !first {
            header.push(',');
        }
        first = false;
        header.push('"');
        header.push_str(&json_escape(&t.name));
        header.push_str("\":{\"dtype\":\"F32\",\"shape\":[");
        for (si, dim) in t.shape.iter().enumerate() {
            if si > 0 {
                header.push(',');
            }
            header.push_str(&dim.to_string());
        }
        header.push_str(&format!("],\"data_offsets\":[{},{}]}}", offset, end));
        offset = end;
    }
    header.push('}');

    // Safetensors spec aligns JSON header with trailing ASCII spaces if desired (optional, valid UTF-8 JSON).
    let header_bytes = header.as_bytes();
    let header_len = header_bytes.len() as u64;

    let tmp_path = path.with_extension("safetensors.tmp");
    {
        let file = File::create(&tmp_path)?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);
        w.write_all(&header_len.to_le_bytes())?;
        w.write_all(header_bytes)?;
        for t in tensors {
            let mut chunk = Vec::with_capacity(t.data.len().min(16384) * 4);
            for slice in t.data.chunks(16384) {
                chunk.clear();
                for &v in slice {
                    chunk.extend_from_slice(&v.to_le_bytes());
                }
                w.write_all(&chunk)?;
            }
        }
        w.flush()?;
    }
    fs::rename(&tmp_path, path)?;
    Ok(8 + header_len + offset)
}

#[derive(Debug)]
pub struct SafetensorsSummary {
    pub file_bytes: u64,
    pub header_bytes: u64,
    pub header_json: String,
    pub tensor_count: usize,
    pub data_bytes: u64,
}

/// Inspect and validate the header framing of any `.safetensors` file.
pub fn inspect_safetensors(path: &Path) -> io::Result<SafetensorsSummary> {
    let mut f = File::open(path)?;
    let file_bytes = f.metadata()?.len();
    if file_bytes < 8 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "file smaller than 8-byte safetensors header length",
        ));
    }
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let header_bytes = u64::from_le_bytes(len_buf);
    if header_bytes > 100 * 1024 * 1024 || 8 + header_bytes > file_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "invalid safetensors header length {} for file size {}",
                header_bytes, file_bytes
            ),
        ));
    }
    let mut hdr = vec![0u8; header_bytes as usize];
    f.read_exact(&mut hdr)?;
    let header_json = String::from_utf8(hdr).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("non-UTF8 header: {}", e),
        )
    })?;
    let tensor_count = header_json.matches("\"data_offsets\":").count();
    Ok(SafetensorsSummary {
        file_bytes,
        header_bytes,
        header_json,
        tensor_count,
        data_bytes: file_bytes - 8 - header_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_safetensors_write_and_inspect_roundtrip() {
        let dir = std::env::temp_dir().join(format!("galois_st_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.safetensors");

        let tensors = vec![
            TensorOwned {
                name: "w".to_string(),
                shape: vec![2, 3],
                data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            },
            TensorOwned {
                name: "b".to_string(),
                shape: vec![3],
                data: vec![0.5, -0.5, 1.5],
            },
        ];
        let written =
            write_safetensors_f32(&path, &tensors, &[("format", "pt"), ("test", "ok")]).unwrap();
        let summary = inspect_safetensors(&path).unwrap();
        assert_eq!(summary.file_bytes, written);
        assert_eq!(summary.tensor_count, 2);
        assert_eq!(summary.data_bytes, (6 + 3) * 4);
        assert!(summary.header_json.contains("\"__metadata__\""));
        assert!(summary.header_json.contains("\"shape\":[2,3]"));
        assert!(summary.header_json.contains("\"data_offsets\":[0,24]"));
        assert!(summary.header_json.contains("\"data_offsets\":[24,36]"));

        let _ = fs::remove_dir_all(&dir);
    }
}
