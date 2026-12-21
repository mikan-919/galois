//! Zero-dependency (`std`-only) Hugging Face `model.safetensors` and `config.json`
//! loader for official BF16 `LiquidAI/LFM3-1.7B` and Constant-Memory `LFM3-1.7B-MES-KV`.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use super::tokenizer::mini_json::{self, Value};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lfm3LayerType {
    ShortConv,
    SlidingAttention,
    FullAttention,
}

#[derive(Clone, Debug)]
pub struct Lfm3ModelConfig {
    pub model_name: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub sliding_window: usize,
    pub conv_l_cache: usize,
    pub norm_eps: f32,
    pub rope_theta_full: f32,
    pub rot_pairs_full: usize,
    pub rope_theta_swa: f32,
    pub rot_pairs_swa: usize,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub layer_types: Vec<Lfm3LayerType>,
    pub use_mes_kv: bool,
    pub mes_loc_window: usize,
    pub mes_chunk_sz: usize,
    pub mes_bank_cap: usize,
    pub mes_tau: f32,
}

impl Default for Lfm3ModelConfig {
    fn default() -> Self {
        let mut layer_types = Vec::with_capacity(24);
        for i in 0..24 {
            if i % 4 == 2 {
                layer_types.push(Lfm3LayerType::FullAttention);
            } else if i > 0 && i % 4 == 0 {
                layer_types.push(Lfm3LayerType::SlidingAttention);
            } else {
                layer_types.push(Lfm3LayerType::ShortConv);
            }
        }
        Self {
            model_name: "LFM3-1.7B-MES-KV".to_string(),
            hidden_size: 2048,
            intermediate_size: 7680,
            num_hidden_layers: 24,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            head_dim: 128,
            vocab_size: 128_000,
            max_position_embeddings: 262_144,
            sliding_window: 256,
            conv_l_cache: 7,
            norm_eps: 1e-5,
            rope_theta_full: 1_000_000.0,
            rot_pairs_full: 32,
            rope_theta_swa: 10_000.0,
            rot_pairs_swa: 64,
            bos_token_id: 124_894,
            eos_token_id: 124_900,
            pad_token_id: 124_893,
            layer_types,
            use_mes_kv: false,
            mes_loc_window: 256,
            mes_chunk_sz: 256,
            mes_bank_cap: 256,
            mes_tau: 0.85,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Lfm3StateBudget {
    pub conv_layers: usize,
    pub swa_layers: usize,
    pub full_layers: usize,
    pub conv_bytes: usize,
    pub swa_bytes: usize,
    pub mes_bytes: usize,
    pub total_const_bytes: usize,
}

impl Lfm3ModelConfig {
    pub fn from_model_dir(dir: &Path, has_mes_tensors: bool) -> io::Result<Self> {
        let mut cfg = Self::default();
        if let Some(name) = dir.file_name().and_then(|s| s.to_str()) {
            cfg.model_name = name.to_string();
        }
        let cfg_path = dir.join("config.json");
        if cfg_path.exists() {
            let text = fs::read_to_string(&cfg_path)?;
            let root = mini_json::parse(&text)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            if let Some(obj) = root.as_object() {
                if let Some(v) = obj.get("hidden_size").and_then(Value::as_u64) {
                    cfg.hidden_size = v as usize;
                }
                if let Some(v) = obj.get("intermediate_size").and_then(Value::as_u64) {
                    cfg.intermediate_size = v as usize;
                }
                if let Some(v) = obj.get("num_hidden_layers").and_then(Value::as_u64) {
                    cfg.num_hidden_layers = v as usize;
                }
                if let Some(v) = obj.get("num_attention_heads").and_then(Value::as_u64) {
                    cfg.num_attention_heads = v as usize;
                }
                if let Some(v) = obj.get("num_key_value_heads").and_then(Value::as_u64) {
                    cfg.num_key_value_heads = v as usize;
                }
                if let Some(v) = obj.get("head_dim").and_then(Value::as_u64) {
                    cfg.head_dim = v as usize;
                } else {
                    cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads.max(1);
                }
                if let Some(v) = obj.get("vocab_size").and_then(Value::as_u64) {
                    cfg.vocab_size = v as usize;
                }
                if let Some(v) = obj.get("max_position_embeddings").and_then(Value::as_u64) {
                    cfg.max_position_embeddings = v as usize;
                }
                if let Some(v) = obj.get("sliding_window").and_then(Value::as_u64) {
                    cfg.sliding_window = v as usize;
                }
                if let Some(v) = obj.get("conv_L_cache").and_then(Value::as_u64) {
                    cfg.conv_l_cache = v as usize;
                }
                if let Some(Value::Number(n)) = obj.get("norm_eps") {
                    cfg.norm_eps = *n as f32;
                }
                if let Some(v) = obj.get("bos_token_id").and_then(Value::as_u64) {
                    cfg.bos_token_id = v as u32;
                }
                if let Some(v) = obj.get("eos_token_id").and_then(Value::as_u64) {
                    cfg.eos_token_id = v as u32;
                }
                if let Some(v) = obj.get("pad_token_id").and_then(Value::as_u64) {
                    cfg.pad_token_id = v as u32;
                }
                if let Some(arr) = obj.get("layer_types").and_then(Value::as_array) {
                    let mut lt = Vec::with_capacity(arr.len());
                    for item in arr {
                        match item.as_str().unwrap_or("conv") {
                            "conv" => lt.push(Lfm3LayerType::ShortConv),
                            "sliding_attention" => lt.push(Lfm3LayerType::SlidingAttention),
                            "full_attention" => lt.push(Lfm3LayerType::FullAttention),
                            other => {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    format!("unknown LFM3 layer_type '{}'", other),
                                ));
                            }
                        }
                    }
                    if !lt.is_empty() {
                        cfg.num_hidden_layers = lt.len();
                        cfg.layer_types = lt;
                    }
                }
                if let Some(rope_params) = obj.get("rope_parameters").and_then(Value::as_object) {
                    if let Some(fa) = rope_params.get("full_attention").and_then(Value::as_object) {
                        if let Some(Value::Number(th)) = fa.get("rope_theta") {
                            cfg.rope_theta_full = *th as f32;
                        }
                        if let Some(Value::Number(prf)) = fa.get("partial_rotary_factor") {
                            cfg.rot_pairs_full =
                                (((cfg.head_dim as f64) * (*prf)) as usize / 2).max(1);
                        }
                    }
                    if let Some(sa) = rope_params
                        .get("sliding_attention")
                        .and_then(Value::as_object)
                    {
                        if let Some(Value::Number(th)) = sa.get("rope_theta") {
                            cfg.rope_theta_swa = *th as f32;
                        }
                        if let Some(Value::Number(prf)) = sa.get("partial_rotary_factor") {
                            cfg.rot_pairs_swa =
                                (((cfg.head_dim as f64) * (*prf)) as usize / 2).max(1);
                        } else {
                            cfg.rot_pairs_swa = cfg.head_dim / 2;
                        }
                    }
                }
                if let Some(b) = obj.get("use_mes_kv").and_then(Value::as_bool) {
                    cfg.use_mes_kv = b;
                }
                if let Some(v) = obj.get("mes_loc_window").and_then(Value::as_u64) {
                    cfg.mes_loc_window = v as usize;
                }
                if let Some(v) = obj.get("mes_chunk_sz").and_then(Value::as_u64) {
                    cfg.mes_chunk_sz = v as usize;
                }
                if let Some(v) = obj.get("mes_bank_cap").and_then(Value::as_u64) {
                    cfg.mes_bank_cap = v as usize;
                }
                if let Some(Value::Number(n)) = obj.get("mes_tau") {
                    cfg.mes_tau = *n as f32;
                }
            }
        }
        if has_mes_tensors {
            cfg.use_mes_kv = true;
        }
        if let Ok(s) = std::env::var("GALOIS_MES_CAP") {
            if let Ok(v) = s.trim().parse::<usize>() {
                if v >= 16 {
                    cfg.mes_bank_cap = v;
                }
            }
        }
        if let Ok(s) = std::env::var("GALOIS_MES_TAU") {
            if let Ok(v) = s.trim().parse::<f32>() {
                if (0.0..=2.0).contains(&v) {
                    cfg.mes_tau = v;
                }
            }
        }
        Ok(cfg)
    }

    pub fn const_state_budget(&self) -> Lfm3StateBudget {
        let mut conv_layers = 0usize;
        let mut swa_layers = 0usize;
        let mut full_layers = 0usize;
        for &lt in &self.layer_types {
            match lt {
                Lfm3LayerType::ShortConv => conv_layers += 1,
                Lfm3LayerType::SlidingAttention => swa_layers += 1,
                Lfm3LayerType::FullAttention => full_layers += 1,
            }
        }
        let pad_len = self.conv_l_cache.saturating_sub(1);
        let per_conv = pad_len * self.hidden_size * 4;
        let per_swa = 2 * self.sliding_window * self.num_key_value_heads * self.head_dim * 4;

        let nh = self.num_attention_heads;
        let hd = self.head_dim;
        let loc_bytes = 2 * self.mes_loc_window * nh * hd * 4;
        let pend_bytes = 2 * self.mes_chunk_sz * nh * hd * 4
            + self.mes_chunk_sz * nh * 4
            + self.mes_chunk_sz * 4;
        let prev_q_bytes = nh * hd * 4;
        let bank_f32_bytes = 2 * nh * self.mes_bank_cap * hd * 4;
        let bank_bf16_bytes = 2 * nh * self.mes_bank_cap * hd * 2;
        let bank_meta_bytes = 4 * nh * self.mes_bank_cap * 4 + nh * 4;
        let per_mes = loc_bytes
            + pend_bytes
            + prev_q_bytes
            + bank_f32_bytes
            + bank_bf16_bytes
            + bank_meta_bytes;

        let conv_bytes = conv_layers * per_conv;
        let swa_bytes = swa_layers * per_swa;
        let mes_bytes = full_layers * per_mes;
        Lfm3StateBudget {
            conv_layers,
            swa_layers,
            full_layers,
            conv_bytes,
            swa_bytes,
            mes_bytes,
            total_const_bytes: conv_bytes + swa_bytes + mes_bytes,
        }
    }

    /// Standard O(T) KV-cache bytes for vanilla LFM3 Teacher at sequence length `seq_len` (BF16 KV).
    pub fn teacher_kv_bytes_at(&self, seq_len: usize) -> usize {
        let mut conv_layers = 0usize;
        let mut swa_layers = 0usize;
        let mut full_layers = 0usize;
        for &lt in &self.layer_types {
            match lt {
                Lfm3LayerType::ShortConv => conv_layers += 1,
                Lfm3LayerType::SlidingAttention => swa_layers += 1,
                Lfm3LayerType::FullAttention => full_layers += 1,
            }
        }
        let conv_b = conv_layers * self.conv_l_cache.saturating_sub(1) * self.hidden_size * 2;
        let swa_t = seq_len.min(self.sliding_window);
        let swa_b = swa_layers * 2 * swa_t * self.num_key_value_heads * self.head_dim * 2;
        let full_b = full_layers * 2 * seq_len * self.num_key_value_heads * self.head_dim * 2;
        conv_b + swa_b + full_b
    }
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f32_to_bf16_rne(val: f32) -> u16 {
    let bits = val.to_bits();
    if (bits & 0x7F80_0000) == 0x7F80_0000 && (bits & 0x007F_FFFF) != 0 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x0000_7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

#[derive(Clone, Debug)]
pub struct SafeTensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: u64,
    pub end: u64,
}

pub struct SafeTensorsFile {
    file: File,
    data_base: u64,
    pub path: PathBuf,
    pub tensors: BTreeMap<String, SafeTensorMeta>,
}

pub fn resolve_safetensors_path(model_path: &Path) -> io::Result<(PathBuf, PathBuf)> {
    if model_path.is_dir() {
        let st = model_path.join("model.safetensors");
        if !st.exists() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("missing model.safetensors inside {}", model_path.display()),
            ));
        }
        Ok((model_path.to_path_buf(), st))
    } else if model_path.exists() {
        let dir = model_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        Ok((dir, model_path.to_path_buf()))
    } else {
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("model path '{}' does not exist", model_path.display()),
        ))
    }
}

fn parse_safetensors_header(hdr_json: &str) -> io::Result<BTreeMap<String, SafeTensorMeta>> {
    let root = mini_json::parse(hdr_json).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("safetensors header: {e}"),
        )
    })?;
    let obj = root.as_object().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "safetensors header must be JSON object",
        )
    })?;
    let mut out = BTreeMap::new();
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let Some(entry) = v.as_object() else {
            continue;
        };
        let dtype = entry
            .get("dtype")
            .and_then(Value::as_str)
            .unwrap_or("BF16")
            .to_string();
        let shape = entry
            .get("shape")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_u64)
                    .map(|n| n as usize)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let offsets = entry
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("missing data_offsets on tensor '{}'", k),
                )
            })?;
        if offsets.len() != 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid data_offsets on tensor '{}'", k),
            ));
        }
        let start = offsets[0].as_u64().unwrap_or(0);
        let end = offsets[1].as_u64().unwrap_or(0);
        out.insert(
            k.clone(),
            SafeTensorMeta {
                dtype,
                shape,
                start,
                end,
            },
        );
    }
    Ok(out)
}

impl SafeTensorsFile {
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)?;
        let hdr_len = u64::from_le_bytes(len_buf);
        let mut hdr_bytes = vec![0u8; hdr_len as usize];
        file.read_exact(&mut hdr_bytes)?;
        let hdr_str = std::str::from_utf8(&hdr_bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let tensors = parse_safetensors_header(hdr_str)?;
        Ok(Self {
            file,
            data_base: 8 + hdr_len,
            path: path.to_path_buf(),
            tensors,
        })
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn total_param_count(&self) -> usize {
        self.tensors
            .values()
            .map(|m| m.shape.iter().copied().product::<usize>())
            .sum()
    }

    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors
            .values()
            .map(|m| m.end.saturating_sub(m.start))
            .sum()
    }

    pub fn read_raw(&mut self, name: &str) -> io::Result<(String, Vec<u8>)> {
        let meta = self.tensors.get(name).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("safetensors missing tensor '{}'", name),
            )
        })?;
        let dtype = meta.dtype.clone();
        let len = (meta.end - meta.start) as usize;
        let mut raw = vec![0u8; len];
        self.file
            .seek(SeekFrom::Start(self.data_base + meta.start))?;
        self.file.read_exact(&mut raw)?;
        Ok((dtype, raw))
    }

    pub fn load_bf16_u16(&mut self, name: &str) -> io::Result<Vec<u16>> {
        let (dtype, raw) = self.read_raw(name)?;
        match dtype.as_str() {
            "BF16" => {
                let mut out = Vec::with_capacity(raw.len() / 2);
                for c in raw.chunks_exact(2) {
                    out.push(u16::from_le_bytes([c[0], c[1]]));
                }
                Ok(out)
            }
            "F32" => {
                let mut out = Vec::with_capacity(raw.len() / 4);
                for c in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    out.push(f32_to_bf16_rne(v));
                }
                Ok(out)
            }
            other => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("unsupported dtype '{}' on '{}'", other, name),
            )),
        }
    }

    pub fn load_f32(&mut self, name: &str) -> io::Result<Vec<f32>> {
        let (dtype, raw) = self.read_raw(name)?;
        match dtype.as_str() {
            "BF16" => {
                let mut out = Vec::with_capacity(raw.len() / 2);
                for c in raw.chunks_exact(2) {
                    out.push(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])));
                }
                Ok(out)
            }
            "F32" => {
                let mut out = Vec::with_capacity(raw.len() / 4);
                for c in raw.chunks_exact(4) {
                    out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                Ok(out)
            }
            other => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("unsupported dtype '{}' on '{}'", other, name),
            )),
        }
    }
}
