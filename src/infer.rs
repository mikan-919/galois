//! Ultra-fast zero-optimizer CUDA inference engine for Galois `16L SWA + 8L kvmerge_unb + relu2`.
//!
//! Key optimizations:
//! - Zero-dependency pure-Rust BPE tokenizer (`--tokenizer`, `--prompt`, `--chat`).
//! - Streaming `.ckpt` loader that seeks past all AdamW/Muon optimizer states (0 optimizer VRAM).
//! - Full-step **CUDA Graph** capture & replay for M=1 decode (~228 kernels in 1 driver call).
//! - **Batched Prefill** (`forward_prefill`) with tiled weight-reuse GEMM (4x fewer VRAM weight reads).
//! - **W4A16** (INT4 group-64), **W8A16** (INT8 per-row) hardware `__dp4a` GEMV/GEMM, and **BF16**.
//! - **Compressed KV Cache**: 24L BF16 SWA ring buffer (30 MiB fixed) + BF16-only `kvmerge_unb`
//!   centroids (eliminating FP32 sum duplicates, -60% bank VRAM).

#![allow(dead_code)]

#[cfg(feature = "cuda")]
use std::fs::File;
#[cfg(feature = "cuda")]
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
#[cfg(feature = "cuda")]
use std::time::Instant;

#[cfg(feature = "cuda")]
use crate::bpe::{BpeTokenizer, StreamUtf8Decoder};
#[cfg(feature = "cuda")]
use crate::model::Rng;

const CKPT_MAGIC: &[u8; 8] = b"GALOIS02";
const PREFILL_CHUNK: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantMode {
    Int4,
    Int8,
    Bf16,
}

#[inline]
pub fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let exp = bits & 0x7f80_0000;
    if exp == 0x7f80_0000 && (bits & 0x007f_ffff) != 0 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

#[inline]
pub fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

pub fn quantize_group64_i4(w: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(cols % 64, 0, "W4A16 requires cols % 64 == 0 (got {})", cols);
    let n_groups = cols / 64;
    let mut packed = vec![0u8; rows * (cols / 2)];
    let mut scales = vec![0.0f32; rows * n_groups];

    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let p_row = &mut packed[r * (cols / 2)..(r + 1) * (cols / 2)];
        let s_row = &mut scales[r * n_groups..(r + 1) * n_groups];
        for g in 0..n_groups {
            let grp = &row[g * 64..(g + 1) * 64];
            let mut max_abs = 0.0f32;
            for &v in grp {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            let scale = if max_abs > 1e-12 { max_abs / 7.0 } else { 1.0 };
            let inv_scale = if max_abs > 1e-12 { 7.0 / max_abs } else { 0.0 };
            s_row[g] = scale;

            let p_grp = &mut p_row[g * 32..(g + 1) * 32];
            for i in 0..32 {
                let q0 = (grp[2 * i] * inv_scale).round().clamp(-7.0, 7.0) as i32;
                let q1 = (grp[2 * i + 1] * inv_scale).round().clamp(-7.0, 7.0) as i32;
                let u0 = (q0 + 8) as u8;
                let u1 = (q1 + 8) as u8;
                p_grp[i] = (u0 & 0x0f) | ((u1 & 0x0f) << 4);
            }
        }
    }
    (packed, scales)
}

pub fn quantize_per_row_i8(w: &[f32], rows: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(w.len(), rows * cols);
    let mut q = vec![0i8; rows * cols];
    let mut scales = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut max_abs = 0.0f32;
        for &v in row {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale = if max_abs > 1e-12 { max_abs / 127.0 } else { 1.0 };
        let inv_scale = if max_abs > 1e-12 { 127.0 / max_abs } else { 0.0 };
        scales[r] = scale;
        let q_row = &mut q[r * cols..(r + 1) * cols];
        for c in 0..cols {
            q_row[c] = (row[c] * inv_scale).round().clamp(-127.0, 127.0) as i8;
        }
    }
    (q, scales)
}

pub fn f32_slice_to_bf16(w: &[f32]) -> Vec<u16> {
    w.iter().map(|&v| f32_to_bf16_bits(v)).collect()
}

// =============================================================================
// CUDA FFI & RAII Device Buffer
// =============================================================================
#[cfg(feature = "cuda")]
mod ffi {
    use std::ffi::c_void;

    extern "C" {
        pub fn galois_infer_malloc(bytes: usize) -> *mut c_void;
        pub fn galois_infer_free(p: *mut c_void);
        pub fn galois_infer_h2d(dst: *mut c_void, src: *const c_void, bytes: usize);
        pub fn galois_infer_h2d_async(dst: *mut c_void, src: *const c_void, bytes: usize);
        pub fn galois_infer_d2h(dst: *mut c_void, src: *const c_void, bytes: usize);
        pub fn galois_infer_memset_zero(dst: *mut c_void, bytes: usize);
        pub fn galois_infer_sync();

        pub fn galois_infer_graph_begin_capture();
        pub fn galois_infer_graph_end_capture() -> *mut c_void;
        pub fn galois_infer_graph_launch(exec: *mut c_void);
        pub fn galois_infer_graph_destroy(exec: *mut c_void);

        pub fn galois_infer_embed_bf16(tok_emb: *const u16, d_state: *const i32, out: *mut f32, dim: i32);
        pub fn galois_infer_embed_bf16_batched(tok_emb: *const u16, tok_ids: *const i32, out: *mut f32, m: i32, dim: i32);
        pub fn galois_infer_rmsnorm(x: *const f32, w: *const f32, out: *mut f32, dim: i32, eps: f32);
        pub fn galois_infer_rmsnorm_batched(x: *const f32, w: *const f32, out: *mut f32, m: i32, dim: i32, eps: f32);

        pub fn galois_infer_gemv_w4a16(w: *const u8, scales: *const f32, x: *const f32, y: *mut f32, n: i32, k: i32, act_mode: i32);
        pub fn galois_infer_gemv_w8a16(w: *const i8, scales: *const f32, x: *const f32, y: *mut f32, n: i32, k: i32, act_mode: i32);
        pub fn galois_infer_gemv_bf16(w: *const u16, x: *const f32, y: *mut f32, n: i32, k: i32, act_mode: i32);

        pub fn galois_infer_gemm_w4a16(w: *const u8, scales: *const f32, x: *const f32, y: *mut f32, m: i32, n: i32, k: i32, act_mode: i32);
        pub fn galois_infer_gemm_w8a16(w: *const i8, scales: *const f32, x: *const f32, y: *mut f32, m: i32, n: i32, k: i32, act_mode: i32);
        pub fn galois_infer_gemm_bf16(w: *const u16, x: *const f32, y: *mut f32, m: i32, n: i32, k: i32, act_mode: i32);

        pub fn galois_infer_qkv_prep_and_cache(
            qkv: *const f32, q_norm: *const f32, k_norm: *const f32, v_res_alpha: *const f32,
            d_state: *const i32, v_first: *mut f32, q_rot_out: *mut f32, q_nope_out: *mut f32,
            swa_k_ring: *mut u16, swa_v_ring: *mut u16, stage_k: *mut u16, stage_v: *mut u16,
            layer_idx: i32, swa_only: i32, n_heads: i32, head_dim: i32, swa_win: i32, rope_base: f32,
        );
        pub fn galois_infer_qkv_prep_and_cache_batched(
            qkv: *const f32, q_norm: *const f32, k_norm: *const f32, v_res_alpha: *const f32,
            v_first: *mut f32, q_rot_out: *mut f32, q_nope_out: *mut f32,
            swa_k_ring: *mut u16, swa_v_ring: *mut u16, stage_k: *mut u16, stage_v: *mut u16,
            layer_idx: i32, swa_only: i32, pos_start: i32, m: i32, n_heads: i32, head_dim: i32, swa_win: i32, rope_base: f32,
        );

        pub fn galois_infer_attn_decode(
            q_rot: *const f32, q_nope: *const f32,
            swa_k: *const u16, swa_v: *const u16,
            bk16: *const u16, bv16: *const u16,
            log_bs: *const f32, bp: *const i32, cur_active: *const i32,
            gloc: *const f32, gglb: *const f32, d_state: *const i32, attn_out: *mut f32,
            swa_only: i32, n_heads: i32, swa_win: i32, bank_cap: i32,
        );
        pub fn galois_infer_attn_prefill_batched(
            q_rot: *const f32, q_nope: *const f32,
            swa_k: *const u16, swa_v: *const u16,
            bk16: *const u16, bv16: *const u16,
            log_bs: *const f32, bp: *const i32, cur_active: *const i32,
            gloc: *const f32, gglb: *const f32, attn_out: *mut f32,
            swa_only: i32, pos_start: i32, m: i32, n_heads: i32, swa_win: i32, bank_cap: i32,
        );

        pub fn galois_infer_kvmerge_flush_chunk(
            stage_k: *const u16, stage_v: *const u16,
            bs: *mut f32, bp: *mut i32, cur_active: *mut i32,
            bk16: *mut u16, bv16: *mut u16, log_bs: *mut f32, bn_inv: *mut f32,
            n_heads: i32, t_start: i32, c_len: i32, bank_cap: i32, tau: f32,
        );

        pub fn galois_infer_argmax(logits: *const f32, out_idx: *mut i32, n: i32);
    }
}

#[cfg(feature = "cuda")]
struct DevBuf<T> {
    ptr: *mut T,
    len: usize,
}

#[cfg(feature = "cuda")]
impl<T: Copy> DevBuf<T> {
    fn zeros(len: usize) -> Self {
        if len == 0 {
            return Self { ptr: std::ptr::null_mut(), len: 0 };
        }
        let bytes = len * std::mem::size_of::<T>();
        let ptr = unsafe { ffi::galois_infer_malloc(bytes) } as *mut T;
        assert!(!ptr.is_null(), "CUDA malloc failed for {} bytes", bytes);
        unsafe { ffi::galois_infer_memset_zero(ptr as *mut std::ffi::c_void, bytes) };
        Self { ptr, len }
    }

    fn from_slice(src: &[T]) -> Self {
        if src.is_empty() {
            return Self { ptr: std::ptr::null_mut(), len: 0 };
        }
        let bytes = src.len() * std::mem::size_of::<T>();
        let ptr = unsafe { ffi::galois_infer_malloc(bytes) } as *mut T;
        assert!(!ptr.is_null(), "CUDA malloc failed for {} bytes", bytes);
        unsafe {
            ffi::galois_infer_h2d(
                ptr as *mut std::ffi::c_void,
                src.as_ptr() as *const std::ffi::c_void,
                bytes,
            );
        }
        Self { ptr, len: src.len() }
    }

    fn zero_fill(&mut self) {
        if self.len > 0 {
            let bytes = self.len * std::mem::size_of::<T>();
            unsafe { ffi::galois_infer_memset_zero(self.ptr as *mut std::ffi::c_void, bytes) };
        }
    }

    fn to_vec(&self) -> Vec<T>
    where
        T: Default,
    {
        let mut out = vec![T::default(); self.len];
        if self.len > 0 {
            let bytes = self.len * std::mem::size_of::<T>();
            unsafe {
                ffi::galois_infer_d2h(
                    out.as_mut_ptr() as *mut std::ffi::c_void,
                    self.ptr as *const std::ffi::c_void,
                    bytes,
                );
            }
        }
        out
    }

    fn bytes(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }
}

#[cfg(feature = "cuda")]
impl<T> Drop for DevBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ffi::galois_infer_free(self.ptr as *mut std::ffi::c_void) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

#[cfg(feature = "cuda")]
enum QuantWeight {
    W4A16 { data: DevBuf<u8>, scales: DevBuf<f32>, rows: usize, cols: usize },
    W8A16 { data: DevBuf<i8>, scales: DevBuf<f32>, rows: usize, cols: usize },
    Bf16 { data: DevBuf<u16>, rows: usize, cols: usize },
}

#[cfg(feature = "cuda")]
impl QuantWeight {
    fn from_f32(w: &[f32], rows: usize, cols: usize, mode: QuantMode) -> Self {
        match mode {
            QuantMode::Int4 => {
                let (packed, scales) = quantize_group64_i4(w, rows, cols);
                QuantWeight::W4A16 {
                    data: DevBuf::from_slice(&packed),
                    scales: DevBuf::from_slice(&scales),
                    rows,
                    cols,
                }
            }
            QuantMode::Int8 => {
                let (q, scales) = quantize_per_row_i8(w, rows, cols);
                QuantWeight::W8A16 {
                    data: DevBuf::from_slice(&q),
                    scales: DevBuf::from_slice(&scales),
                    rows,
                    cols,
                }
            }
            QuantMode::Bf16 => {
                let b = f32_slice_to_bf16(w);
                QuantWeight::Bf16 { data: DevBuf::from_slice(&b), rows, cols }
            }
        }
    }

    fn gemv(&self, x: *const f32, y: *mut f32, act_mode: i32) {
        unsafe {
            match self {
                QuantWeight::W4A16 { data, scales, rows, cols } => {
                    ffi::galois_infer_gemv_w4a16(data.ptr, scales.ptr, x, y, *rows as i32, *cols as i32, act_mode);
                }
                QuantWeight::W8A16 { data, scales, rows, cols } => {
                    ffi::galois_infer_gemv_w8a16(data.ptr, scales.ptr, x, y, *rows as i32, *cols as i32, act_mode);
                }
                QuantWeight::Bf16 { data, rows, cols } => {
                    ffi::galois_infer_gemv_bf16(data.ptr, x, y, *rows as i32, *cols as i32, act_mode);
                }
            }
        }
    }

    fn gemm(&self, x: *const f32, y: *mut f32, m: usize, act_mode: i32) {
        unsafe {
            match self {
                QuantWeight::W4A16 { data, scales, rows, cols } => {
                    ffi::galois_infer_gemm_w4a16(data.ptr, scales.ptr, x, y, m as i32, *rows as i32, *cols as i32, act_mode);
                }
                QuantWeight::W8A16 { data, scales, rows, cols } => {
                    ffi::galois_infer_gemm_w8a16(data.ptr, scales.ptr, x, y, m as i32, *rows as i32, *cols as i32, act_mode);
                }
                QuantWeight::Bf16 { data, rows, cols } => {
                    ffi::galois_infer_gemm_bf16(data.ptr, x, y, m as i32, *rows as i32, *cols as i32, act_mode);
                }
            }
        }
    }

    fn bytes(&self) -> usize {
        match self {
            QuantWeight::W4A16 { data, scales, .. } => data.bytes() + scales.bytes(),
            QuantWeight::W8A16 { data, scales, .. } => data.bytes() + scales.bytes(),
            QuantWeight::Bf16 { data, .. } => data.bytes(),
        }
    }
}

// =============================================================================
// Compressed BF16-Only kvmerge_unb Bank State (-60% VRAM vs FP32+BF16 double copy)
// =============================================================================
#[cfg(feature = "cuda")]
struct KvMergeBankState {
    stage_k: DevBuf<u16>,    // BF16 [n_heads, 256, head_dim]
    stage_v: DevBuf<u16>,    // BF16 [n_heads, 256, head_dim]
    bs: DevBuf<f32>,         // [n_heads, bank_cap]
    bp: DevBuf<i32>,         // [n_heads, bank_cap]
    cur_active: DevBuf<i32>, // [n_heads]
    bk16: DevBuf<u16>,       // BF16 [n_heads, bank_cap, head_dim]
    bv16: DevBuf<u16>,       // BF16 [n_heads, bank_cap, head_dim]
    log_bs: DevBuf<f32>,     // [n_heads, bank_cap]
    bn_inv: DevBuf<f32>,     // [n_heads, bank_cap]
}

#[cfg(feature = "cuda")]
impl KvMergeBankState {
    fn new(n_heads: usize, head_dim: usize, bank_cap: usize) -> Self {
        Self {
            stage_k: DevBuf::zeros(n_heads * 256 * head_dim),
            stage_v: DevBuf::zeros(n_heads * 256 * head_dim),
            bs: DevBuf::zeros(n_heads * bank_cap),
            bp: DevBuf::zeros(n_heads * bank_cap),
            cur_active: DevBuf::zeros(n_heads),
            bk16: DevBuf::zeros(n_heads * bank_cap * head_dim),
            bv16: DevBuf::zeros(n_heads * bank_cap * head_dim),
            log_bs: DevBuf::zeros(n_heads * bank_cap),
            bn_inv: DevBuf::zeros(n_heads * bank_cap),
        }
    }

    fn reset(&mut self) {
        self.bs.zero_fill();
        self.bp.zero_fill();
        self.cur_active.zero_fill();
        self.bk16.zero_fill();
        self.bv16.zero_fill();
        self.log_bs.zero_fill();
        self.bn_inv.zero_fill();
    }

    fn bytes(&self) -> usize {
        self.stage_k.bytes()
            + self.stage_v.bytes()
            + self.bs.bytes()
            + self.bp.bytes()
            + self.cur_active.bytes()
            + self.bk16.bytes()
            + self.bv16.bytes()
            + self.log_bs.bytes()
            + self.bn_inv.bytes()
    }
}

#[cfg(feature = "cuda")]
struct InferLayer {
    swa_only: bool,
    norm1: DevBuf<f32>,
    qkv_w: QuantWeight,
    q_norm: DevBuf<f32>,
    k_norm: DevBuf<f32>,
    v_res_alpha: DevBuf<f32>,
    gate_loc_w: QuantWeight,
    gate_glb_w: Option<QuantWeight>,
    out_proj_w: QuantWeight,
    norm2: DevBuf<f32>,
    w1: QuantWeight,
    w2: QuantWeight,

    swa_k: DevBuf<u16>,
    swa_v: DevBuf<u16>,
    bank: Option<KvMergeBankState>,
}

#[cfg(feature = "cuda")]
impl InferLayer {
    fn weight_bytes(&self) -> usize {
        self.norm1.bytes()
            + self.qkv_w.bytes()
            + self.q_norm.bytes()
            + self.k_norm.bytes()
            + self.v_res_alpha.bytes()
            + self.gate_loc_w.bytes()
            + self.gate_glb_w.as_ref().map_or(0, |w| w.bytes())
            + self.out_proj_w.bytes()
            + self.norm2.bytes()
            + self.w1.bytes()
            + self.w2.bytes()
    }

    fn cache_bytes(&self) -> usize {
        self.swa_k.bytes() + self.swa_v.bytes() + self.bank.as_ref().map_or(0, |b| b.bytes())
    }
}

#[cfg(feature = "cuda")]
pub struct KvMergeInferEngine {
    pub vocab_size: usize,
    pub dim: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub n_layers: usize,
    pub swa_prefix: usize,
    pub swa_win: usize,
    pub bank_cap: usize,
    pub d_ff: usize,
    pub rope_base: f32,
    pub tau: f32,
    pub step_ckpt: usize,
    pub pos: usize,
    pub use_cuda_graph: bool,

    tok_emb_bf16: DevBuf<u16>,
    lm_head: QuantWeight,
    norm_f: DevBuf<f32>,
    layers: Vec<InferLayer>,

    // Decode M=1 scratch (CUDA Graph bound)
    d_state: DevBuf<i32>,
    x: DevBuf<f32>,
    h1: DevBuf<f32>,
    qkv: DevBuf<f32>,
    v_first: DevBuf<f32>,
    q_rot: DevBuf<f32>,
    q_nope: DevBuf<f32>,
    gloc: DevBuf<f32>,
    gglb: DevBuf<f32>,
    attn_out: DevBuf<f32>,
    h2: DevBuf<f32>,
    u_ffn: DevBuf<f32>,
    logits: DevBuf<f32>,
    argmax_out: DevBuf<i32>,

    // Batched Prefill scratch (allocated lazily on first multi-token prompt)
    pf_tok_ids: DevBuf<i32>,
    pf_x: DevBuf<f32>,
    pf_h1: DevBuf<f32>,
    pf_qkv: DevBuf<f32>,
    pf_v_first: DevBuf<f32>,
    pf_q_rot: DevBuf<f32>,
    pf_q_nope: DevBuf<f32>,
    pf_gloc: DevBuf<f32>,
    pf_gglb: DevBuf<f32>,
    pf_attn_out: DevBuf<f32>,
    pf_h2: DevBuf<f32>,
    pf_u_ffn: DevBuf<f32>,

    graph_exec: *mut std::ffi::c_void,
}

#[cfg(feature = "cuda")]
impl Drop for KvMergeInferEngine {
    fn drop(&mut self) {
        if !self.graph_exec.is_null() {
            unsafe { ffi::galois_infer_graph_destroy(self.graph_exec) };
            self.graph_exec = std::ptr::null_mut();
        }
    }
}

#[cfg(feature = "cuda")]
fn read_tensor_f32(f: &mut BufReader<File>) -> std::io::Result<Vec<f32>> {
    let mut len_b = [0u8; 8];
    f.read_exact(&mut len_b)?;
    let len = u64::from_le_bytes(len_b) as usize;
    let mut floats = vec![0.0f32; len];
    if len > 0 {
        let raw = unsafe {
            std::slice::from_raw_parts_mut(floats.as_mut_ptr() as *mut u8, len * 4)
        };
        f.read_exact(raw)?;
    }
    Ok(floats)
}

#[cfg(feature = "cuda")]
fn skip_tensors(f: &mut BufReader<File>, count: usize) -> std::io::Result<()> {
    let mut len_b = [0u8; 8];
    for _ in 0..count {
        f.read_exact(&mut len_b)?;
        let len = u64::from_le_bytes(len_b);
        if len > 0 {
            f.seek(SeekFrom::Current((len * 4) as i64))?;
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
impl KvMergeInferEngine {
    pub fn load_from_ckpt(
        path: &str,
        vocab_size: usize,
        dim: usize,
        n_heads: usize,
        n_layers: usize,
        swa_prefix: usize,
        swa_win: usize,
        bank_cap: usize,
        quant: QuantMode,
        use_cuda_graph: bool,
    ) -> std::io::Result<Self> {
        let t0 = Instant::now();
        let head_dim = dim / n_heads;
        assert_eq!(head_dim, 64, "Fast inference kernels require head_dim == 64 (got {})", head_dim);

        let file = File::open(path)?;
        let mut f = BufReader::with_capacity(16 * 1024 * 1024, file);

        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        assert_eq!(&magic, CKPT_MAGIC, "Invalid .ckpt magic header");

        let mut u64_b = [0u8; 8];
        f.read_exact(&mut u64_b)?;
        let step_ckpt = u64::from_le_bytes(u64_b) as usize;
        f.read_exact(&mut u64_b)?;

        let mut cnt_b = [0u8; 4];
        f.read_exact(&mut cnt_b)?;
        let tensor_cnt = u32::from_le_bytes(cnt_b) as usize;
        let expected_cnt = 12 + n_layers * 84;
        assert_eq!(
            tensor_cnt, expected_cnt,
            "Checkpoint tensor count {} != expected {} for {}L kvmerge_unb+relu2",
            tensor_cnt, expected_cnt, n_layers
        );

        let tok_emb_f32 = read_tensor_f32(&mut f)?;
        assert_eq!(tok_emb_f32.len(), vocab_size * dim, "tok_emb shape mismatch");
        let tok_emb_bf16 = DevBuf::from_slice(&f32_slice_to_bf16(&tok_emb_f32));
        let head_quant = if quant == QuantMode::Int4 { QuantMode::Int8 } else { quant };
        let lm_head = QuantWeight::from_f32(&tok_emb_f32, vocab_size, dim, head_quant);
        drop(tok_emb_f32);

        skip_tensors(&mut f, 2)?;
        let norm_f_f32 = read_tensor_f32(&mut f)?;
        assert_eq!(norm_f_f32.len(), dim);
        let norm_f = DevBuf::from_slice(&norm_f_f32);
        skip_tensors(&mut f, 8)?;

        let mut layers = Vec::with_capacity(n_layers);
        let mut d_ff_detected = 0usize;

        for l in 0..n_layers {
            let swa_only = l < swa_prefix;

            let norm1 = DevBuf::from_slice(&read_tensor_f32(&mut f)?);
            let qkv_f32 = read_tensor_f32(&mut f)?;
            let qkv_w = QuantWeight::from_f32(&qkv_f32, 3 * dim, dim, quant);
            drop(qkv_f32);

            let q_norm = DevBuf::from_slice(&read_tensor_f32(&mut f)?);
            let k_norm = DevBuf::from_slice(&read_tensor_f32(&mut f)?);
            let v_res_alpha = DevBuf::from_slice(&read_tensor_f32(&mut f)?);

            skip_tensors(&mut f, 3)?;

            let gloc_f32 = read_tensor_f32(&mut f)?;
            let gate_loc_w = QuantWeight::from_f32(&gloc_f32, n_heads, dim, head_quant);
            drop(gloc_f32);

            let gate_glb_w = if swa_only {
                skip_tensors(&mut f, 1)?;
                None
            } else {
                let gglb_f32 = read_tensor_f32(&mut f)?;
                Some(QuantWeight::from_f32(&gglb_f32, n_heads, dim, head_quant))
            };

            let out_f32 = read_tensor_f32(&mut f)?;
            let out_proj_w = QuantWeight::from_f32(&out_f32, dim, dim, quant);
            drop(out_f32);

            let norm2 = DevBuf::from_slice(&read_tensor_f32(&mut f)?);

            let w1_f32 = read_tensor_f32(&mut f)?;
            let d_ff = w1_f32.len() / dim;
            assert_eq!(w1_f32.len(), d_ff * dim);
            if l == 0 {
                d_ff_detected = d_ff;
            }
            let w1 = QuantWeight::from_f32(&w1_f32, d_ff, dim, quant);
            drop(w1_f32);

            let w2_f32 = read_tensor_f32(&mut f)?;
            assert_eq!(w2_f32.len(), dim * d_ff);
            let w2 = QuantWeight::from_f32(&w2_f32, dim, d_ff, quant);
            drop(w2_f32);

            skip_tensors(&mut f, 14 + 56)?;

            let swa_k = DevBuf::zeros(n_heads * swa_win * head_dim);
            let swa_v = DevBuf::zeros(n_heads * swa_win * head_dim);
            let bank = if swa_only {
                None
            } else {
                Some(KvMergeBankState::new(n_heads, head_dim, bank_cap))
            };

            layers.push(InferLayer {
                swa_only, norm1, qkv_w, q_norm, k_norm, v_res_alpha,
                gate_loc_w, gate_glb_w, out_proj_w, norm2, w1, w2,
                swa_k, swa_v, bank,
            });
        }

        let engine = Self {
            vocab_size, dim, n_heads, head_dim, n_layers, swa_prefix, swa_win, bank_cap,
            d_ff: d_ff_detected, rope_base: 10000.0, tau: 0.80, step_ckpt, pos: 0, use_cuda_graph,
            tok_emb_bf16, lm_head, norm_f, layers,
            d_state: DevBuf::zeros(2),
            x: DevBuf::zeros(dim),
            h1: DevBuf::zeros(dim),
            qkv: DevBuf::zeros(3 * dim),
            v_first: DevBuf::zeros(dim),
            q_rot: DevBuf::zeros(dim),
            q_nope: DevBuf::zeros(dim),
            gloc: DevBuf::zeros(n_heads),
            gglb: DevBuf::zeros(n_heads),
            attn_out: DevBuf::zeros(dim),
            h2: DevBuf::zeros(dim),
            u_ffn: DevBuf::zeros(d_ff_detected),
            logits: DevBuf::zeros(vocab_size),
            argmax_out: DevBuf::zeros(1),
            pf_tok_ids: DevBuf::zeros(0),
            pf_x: DevBuf::zeros(0),
            pf_h1: DevBuf::zeros(0),
            pf_qkv: DevBuf::zeros(0),
            pf_v_first: DevBuf::zeros(0),
            pf_q_rot: DevBuf::zeros(0),
            pf_q_nope: DevBuf::zeros(0),
            pf_gloc: DevBuf::zeros(0),
            pf_gglb: DevBuf::zeros(0),
            pf_attn_out: DevBuf::zeros(0),
            pf_h2: DevBuf::zeros(0),
            pf_u_ffn: DevBuf::zeros(0),
            graph_exec: std::ptr::null_mut(),
        };

        let w_mb = engine.total_weight_bytes() as f64 / (1024.0 * 1024.0);
        let c_mb = engine.total_cache_bytes() as f64 / (1024.0 * 1024.0);
        eprintln!(
            "[galois-infer] Loaded {} (step {}, {}L: {} SWA + {} kvmerge_unb, d={}, d_ff={}, quant={:?}, graph={}) in {:.2}s | Weights {:.1} MiB + Cache {:.1} MiB = {:.1} MiB VRAM",
            path, step_ckpt, n_layers, swa_prefix, n_layers.saturating_sub(swa_prefix),
            dim, d_ff_detected, quant, use_cuda_graph, t0.elapsed().as_secs_f64(), w_mb, c_mb, w_mb + c_mb
        );

        Ok(engine)
    }

    pub fn total_weight_bytes(&self) -> usize {
        self.tok_emb_bf16.bytes()
            + self.lm_head.bytes()
            + self.norm_f.bytes()
            + self.layers.iter().map(|l| l.weight_bytes()).sum::<usize>()
    }

    pub fn total_cache_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.cache_bytes()).sum::<usize>()
    }

    pub fn reset_cache(&mut self) {
        self.pos = 0;
        for l in &mut self.layers {
            l.swa_k.zero_fill();
            l.swa_v.zero_fill();
            if let Some(ref mut b) = l.bank {
                b.reset();
            }
        }
    }

    fn ensure_prefill_scratch(&mut self, max_m: usize) {
        if self.pf_tok_ids.len >= max_m {
            return;
        }
        let m = max_m.max(PREFILL_CHUNK);
        self.pf_tok_ids  = DevBuf::zeros(m);
        self.pf_x        = DevBuf::zeros(m * self.dim);
        self.pf_h1       = DevBuf::zeros(m * self.dim);
        self.pf_qkv      = DevBuf::zeros(m * 3 * self.dim);
        self.pf_v_first  = DevBuf::zeros(m * self.dim);
        self.pf_q_rot    = DevBuf::zeros(m * self.dim);
        self.pf_q_nope   = DevBuf::zeros(m * self.dim);
        self.pf_gloc     = DevBuf::zeros(m * self.n_heads);
        self.pf_gglb     = DevBuf::zeros(m * self.n_heads);
        self.pf_attn_out = DevBuf::zeros(m * self.dim);
        self.pf_h2       = DevBuf::zeros(m * self.dim);
        self.pf_u_ffn    = DevBuf::zeros(m * self.d_ff);
    }

    fn flush_kvmerge_banks(&mut self, chunk_t_start: usize, c_len: usize) {
        let n_heads = self.n_heads as i32;
        let bank_cap = self.bank_cap as i32;
        unsafe {
            for layer in &mut self.layers {
                if let Some(ref mut bank) = layer.bank {
                    ffi::galois_infer_kvmerge_flush_chunk(
                        bank.stage_k.ptr,
                        bank.stage_v.ptr,
                        bank.bs.ptr,
                        bank.bp.ptr,
                        bank.cur_active.ptr,
                        bank.bk16.ptr,
                        bank.bv16.ptr,
                        bank.log_bs.ptr,
                        bank.bn_inv.ptr,
                        n_heads,
                        chunk_t_start as i32,
                        c_len as i32,
                        bank_cap,
                        self.tau,
                    );
                }
            }
        }
    }

    /// Batched Prefill for prompt tokens (processes chunks <= 64 without crossing 256-tok flush boundaries).
    /// Leaves logits for the final token in `self.logits` and argmax in `self.argmax_out`.
    pub fn forward_prefill(&mut self, tokens: &[usize]) {
        if tokens.is_empty() {
            return;
        }
        if tokens.len() == 1 {
            self.forward_token(tokens[0]);
            return;
        }

        self.ensure_prefill_scratch(PREFILL_CHUNK);
        let dim = self.dim as i32;
        let n_heads = self.n_heads as i32;
        let head_dim = self.head_dim as i32;
        let swa_win = self.swa_win as i32;
        let bank_cap = self.bank_cap as i32;

        let mut offset = 0usize;
        while offset < tokens.len() {
            let pos_start = self.pos;
            let until_boundary = 256 - (pos_start % 256);
            let m = (tokens.len() - offset).min(PREFILL_CHUNK).min(until_boundary);
            let is_last_chunk = offset + m == tokens.len();

            let host_ids: Vec<i32> = tokens[offset..offset + m].iter().map(|&t| t as i32).collect();
            unsafe {
                ffi::galois_infer_h2d_async(
                    self.pf_tok_ids.ptr as *mut std::ffi::c_void,
                    host_ids.as_ptr() as *const std::ffi::c_void,
                    m * 4,
                );
                ffi::galois_infer_embed_bf16_batched(
                    self.tok_emb_bf16.ptr,
                    self.pf_tok_ids.ptr,
                    self.pf_x.ptr,
                    m as i32,
                    dim,
                );

                for (l_idx, layer) in self.layers.iter().enumerate() {
                    ffi::galois_infer_rmsnorm_batched(self.pf_x.ptr, layer.norm1.ptr, self.pf_h1.ptr, m as i32, dim, 1e-6);

                    layer.qkv_w.gemm(self.pf_h1.ptr, self.pf_qkv.ptr, m, 0);
                    layer.gate_loc_w.gemm(self.pf_h1.ptr, self.pf_gloc.ptr, m, 0);
                    if let Some(ref gglb_w) = layer.gate_glb_w {
                        gglb_w.gemm(self.pf_h1.ptr, self.pf_gglb.ptr, m, 0);
                    }

                    let (q_nope_ptr, stage_k_ptr, stage_v_ptr) = if let Some(ref bank) = layer.bank {
                        (self.pf_q_nope.ptr, bank.stage_k.ptr, bank.stage_v.ptr)
                    } else {
                        (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut())
                    };
                    ffi::galois_infer_qkv_prep_and_cache_batched(
                        self.pf_qkv.ptr, layer.q_norm.ptr, layer.k_norm.ptr, layer.v_res_alpha.ptr,
                        self.pf_v_first.ptr, self.pf_q_rot.ptr, q_nope_ptr,
                        layer.swa_k.ptr, layer.swa_v.ptr, stage_k_ptr, stage_v_ptr,
                        l_idx as i32, if layer.swa_only { 1 } else { 0 },
                        pos_start as i32, m as i32, n_heads, head_dim, swa_win, self.rope_base,
                    );

                    if let Some(ref bank) = layer.bank {
                        ffi::galois_infer_attn_prefill_batched(
                            self.pf_q_rot.ptr, self.pf_q_nope.ptr,
                            layer.swa_k.ptr, layer.swa_v.ptr,
                            bank.bk16.ptr, bank.bv16.ptr,
                            bank.log_bs.ptr, bank.bp.ptr, bank.cur_active.ptr,
                            self.pf_gloc.ptr, self.pf_gglb.ptr, self.pf_attn_out.ptr,
                            0, pos_start as i32, m as i32, n_heads, swa_win, bank_cap,
                        );
                    } else {
                        ffi::galois_infer_attn_prefill_batched(
                            self.pf_q_rot.ptr, std::ptr::null(),
                            layer.swa_k.ptr, layer.swa_v.ptr,
                            std::ptr::null(), std::ptr::null(),
                            std::ptr::null(), std::ptr::null(), std::ptr::null(),
                            self.pf_gloc.ptr, std::ptr::null(), self.pf_attn_out.ptr,
                            1, pos_start as i32, m as i32, n_heads, swa_win, bank_cap,
                        );
                    }

                    layer.out_proj_w.gemm(self.pf_attn_out.ptr, self.pf_x.ptr, m, 2);
                    ffi::galois_infer_rmsnorm_batched(self.pf_x.ptr, layer.norm2.ptr, self.pf_h2.ptr, m as i32, dim, 1e-6);
                    layer.w1.gemm(self.pf_h2.ptr, self.pf_u_ffn.ptr, m, 1);
                    layer.w2.gemm(self.pf_u_ffn.ptr, self.pf_x.ptr, m, 2);
                }

                if is_last_chunk {
                    let last_x = self.pf_x.ptr.add((m - 1) * self.dim);
                    ffi::galois_infer_rmsnorm(last_x, self.norm_f.ptr, self.h1.ptr, dim, 1e-6);
                    self.lm_head.gemv(self.h1.ptr, self.logits.ptr, 0);
                    ffi::galois_infer_argmax(self.logits.ptr, self.argmax_out.ptr, self.vocab_size as i32);
                }
            }

            self.pos += m;
            offset += m;
            if self.pos % 256 == 0 {
                self.flush_kvmerge_banks(self.pos - 256, 256);
            }
        }
    }

    fn emit_decode_kernels(&self) {
        let dim = self.dim as i32;
        let n_heads = self.n_heads as i32;
        let head_dim = self.head_dim as i32;
        let swa_win = self.swa_win as i32;
        let bank_cap = self.bank_cap as i32;

        unsafe {
            ffi::galois_infer_embed_bf16(self.tok_emb_bf16.ptr, self.d_state.ptr, self.x.ptr, dim);

            for (l_idx, layer) in self.layers.iter().enumerate() {
                ffi::galois_infer_rmsnorm(self.x.ptr, layer.norm1.ptr, self.h1.ptr, dim, 1e-6);

                layer.qkv_w.gemv(self.h1.ptr, self.qkv.ptr, 0);
                layer.gate_loc_w.gemv(self.h1.ptr, self.gloc.ptr, 0);
                if let Some(ref gglb_w) = layer.gate_glb_w {
                    gglb_w.gemv(self.h1.ptr, self.gglb.ptr, 0);
                }

                let (q_nope_ptr, stage_k_ptr, stage_v_ptr) = if let Some(ref bank) = layer.bank {
                    (self.q_nope.ptr, bank.stage_k.ptr, bank.stage_v.ptr)
                } else {
                    (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut())
                };
                ffi::galois_infer_qkv_prep_and_cache(
                    self.qkv.ptr, layer.q_norm.ptr, layer.k_norm.ptr, layer.v_res_alpha.ptr,
                    self.d_state.ptr, self.v_first.ptr, self.q_rot.ptr, q_nope_ptr,
                    layer.swa_k.ptr, layer.swa_v.ptr, stage_k_ptr, stage_v_ptr,
                    l_idx as i32, if layer.swa_only { 1 } else { 0 },
                    n_heads, head_dim, swa_win, self.rope_base,
                );

                if let Some(ref bank) = layer.bank {
                    ffi::galois_infer_attn_decode(
                        self.q_rot.ptr, self.q_nope.ptr,
                        layer.swa_k.ptr, layer.swa_v.ptr,
                        bank.bk16.ptr, bank.bv16.ptr,
                        bank.log_bs.ptr, bank.bp.ptr, bank.cur_active.ptr,
                        self.gloc.ptr, self.gglb.ptr, self.d_state.ptr, self.attn_out.ptr,
                        0, n_heads, swa_win, bank_cap,
                    );
                } else {
                    ffi::galois_infer_attn_decode(
                        self.q_rot.ptr, std::ptr::null(),
                        layer.swa_k.ptr, layer.swa_v.ptr,
                        std::ptr::null(), std::ptr::null(),
                        std::ptr::null(), std::ptr::null(), std::ptr::null(),
                        self.gloc.ptr, std::ptr::null(), self.d_state.ptr, self.attn_out.ptr,
                        1, n_heads, swa_win, bank_cap,
                    );
                }

                layer.out_proj_w.gemv(self.attn_out.ptr, self.x.ptr, 2);
                ffi::galois_infer_rmsnorm(self.x.ptr, layer.norm2.ptr, self.h2.ptr, dim, 1e-6);
                layer.w1.gemv(self.h2.ptr, self.u_ffn.ptr, 1);
                layer.w2.gemv(self.u_ffn.ptr, self.x.ptr, 2);
            }

            ffi::galois_infer_rmsnorm(self.x.ptr, self.norm_f.ptr, self.h1.ptr, dim, 1e-6);
            self.lm_head.gemv(self.h1.ptr, self.logits.ptr, 0);
            ffi::galois_infer_argmax(self.logits.ptr, self.argmax_out.ptr, self.vocab_size as i32);
        }
    }

    pub fn forward_token(&mut self, token_id: usize) {
        let host_state = [token_id as i32, self.pos as i32];
        unsafe {
            ffi::galois_infer_h2d_async(
                self.d_state.ptr as *mut std::ffi::c_void,
                host_state.as_ptr() as *const std::ffi::c_void,
                8,
            );
        }

        if self.use_cuda_graph {
            if self.graph_exec.is_null() {
                unsafe {
                    ffi::galois_infer_sync();
                    ffi::galois_infer_graph_begin_capture();
                }
                self.emit_decode_kernels();
                let exec = unsafe { ffi::galois_infer_graph_end_capture() };
                if !exec.is_null() {
                    self.graph_exec = exec;
                    unsafe { ffi::galois_infer_graph_launch(self.graph_exec) };
                } else {
                    self.use_cuda_graph = false;
                    self.emit_decode_kernels();
                }
            } else {
                unsafe { ffi::galois_infer_graph_launch(self.graph_exec) };
            }
        } else {
            self.emit_decode_kernels();
        }

        if (self.pos + 1) % 256 == 0 {
            self.flush_kvmerge_banks((self.pos + 1) - 256, 256);
        }

        self.pos += 1;
    }

    pub fn sample_from_logits(
        &mut self,
        temp: f32,
        top_k: usize,
        rep_penalty: f32,
        recent_toks: &[usize],
        rng: &mut Rng,
    ) -> usize {
        if temp <= 1e-4 && (rep_penalty - 1.0).abs() < 1e-4 {
            let idx = self.argmax_out.to_vec()[0];
            return idx.max(0) as usize;
        }
        let mut logits = self.logits.to_vec();
        if (rep_penalty - 1.0).abs() >= 1e-4 {
            let start = recent_toks.len().saturating_sub(64);
            for &t in &recent_toks[start..] {
                if t < logits.len() {
                    if logits[t] > 0.0 {
                        logits[t] /= rep_penalty;
                    } else {
                        logits[t] *= rep_penalty;
                    }
                }
            }
        }
        if temp <= 1e-4 {
            return logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap_or(0);
        }
        let mut pairs: Vec<(usize, f32)> = logits
            .into_iter()
            .enumerate()
            .map(|(i, z)| (i, z / temp))
            .collect();
        let k = top_k.min(pairs.len()).max(1);
        pairs.select_nth_unstable_by(k - 1, |a, b| b.1.partial_cmp(&a.1).unwrap());
        pairs.truncate(k);
        let mx = pairs.iter().map(|&(_, s)| s).fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = pairs.iter().map(|&(_, s)| (s - mx).exp()).collect();
        let sum: f32 = weights.iter().sum();
        let mut r = rng.uniform_f32() * sum;
        for (idx, &w) in weights.iter().enumerate() {
            r -= w;
            if r <= 0.0 {
                return pairs[idx].0;
            }
        }
        pairs[0].0
    }

    pub fn sync(&self) {
        unsafe { ffi::galois_infer_sync() };
    }
}

pub fn run_infer_cli(args: &[String]) {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = args;
        panic!("`galois-rs infer` requires building with `--features cuda`");
    }

    #[cfg(feature = "cuda")]
    {
        let mut ckpt_path = "checkpoints_ja/kvmerge_unb_05b_ja.ckpt".to_string();
        let mut tok_path = "data/tokenizer_ja.json".to_string();
        let mut vocab_size = 32768usize;
        let mut dim = 1280usize;
        let mut n_heads = 20usize;
        let mut n_layers = 24usize;
        let mut swa_prefix = 16usize;
        let mut swa_win = 256usize;
        let mut bank_cap = 512usize;
        let mut quant = QuantMode::Int8;
        let mut use_cuda_graph = true;
        let mut prompt_ids_str = String::new();
        let mut prompt_text = String::new();
        let mut chat_mode = false;
        let mut max_tokens = 128usize;
        let mut temp = 0.7f32;
        let mut top_k = 40usize;
        let mut rep_penalty = 1.1f32;
        let mut seed = 42u64;
        let mut bench_decode = 0usize;
        let mut bench_prefill = 0usize;

        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--ckpt" if i + 1 < args.len() => { ckpt_path = args[i + 1].clone(); i += 2; }
                "--tokenizer" if i + 1 < args.len() => { tok_path = args[i + 1].clone(); i += 2; }
                "--vocab" if i + 1 < args.len() => { vocab_size = args[i + 1].parse().unwrap(); i += 2; }
                "--dim" if i + 1 < args.len() => { dim = args[i + 1].parse().unwrap(); i += 2; }
                "--heads" if i + 1 < args.len() => { n_heads = args[i + 1].parse().unwrap(); i += 2; }
                "--layers" if i + 1 < args.len() => { n_layers = args[i + 1].parse().unwrap(); i += 2; }
                "--swa-prefix" if i + 1 < args.len() => { swa_prefix = args[i + 1].parse().unwrap(); i += 2; }
                "--swa-win" if i + 1 < args.len() => { swa_win = args[i + 1].parse().unwrap(); i += 2; }
                "--bank-cap" if i + 1 < args.len() => { bank_cap = args[i + 1].parse().unwrap(); i += 2; }
                "--quant" if i + 1 < args.len() => {
                    quant = match args[i + 1].as_str() {
                        "bf16" => QuantMode::Bf16,
                        "int8" | "w8a16" => QuantMode::Int8,
                        "int4" | "w4a16" => QuantMode::Int4,
                        other => panic!("Unknown --quant: {} (use int4, int8, or bf16)", other),
                    };
                    i += 2;
                }
                "--no-graph" => { use_cuda_graph = false; i += 1; }
                "--prompt-ids" if i + 1 < args.len() => { prompt_ids_str = args[i + 1].clone(); i += 2; }
                "--prompt" if i + 1 < args.len() => { prompt_text = args[i + 1].clone(); i += 2; }
                "--chat" => { chat_mode = true; i += 1; }
                "--max-tokens" if i + 1 < args.len() => { max_tokens = args[i + 1].parse().unwrap(); i += 2; }
                "--temp" if i + 1 < args.len() => { temp = args[i + 1].parse().unwrap(); i += 2; }
                "--top-k" if i + 1 < args.len() => { top_k = args[i + 1].parse().unwrap(); i += 2; }
                "--rep-penalty" if i + 1 < args.len() => { rep_penalty = args[i + 1].parse().unwrap(); i += 2; }
                "--seed" if i + 1 < args.len() => { seed = args[i + 1].parse().unwrap(); i += 2; }
                "--bench-decode" if i + 1 < args.len() => { bench_decode = args[i + 1].parse().unwrap(); i += 2; }
                "--bench-prefill" if i + 1 < args.len() => { bench_prefill = args[i + 1].parse().unwrap(); i += 2; }
                _ => { i += 1; }
            }
        }

        let mut eng = KvMergeInferEngine::load_from_ckpt(
            &ckpt_path, vocab_size, dim, n_heads, n_layers, swa_prefix, swa_win, bank_cap, quant, use_cuda_graph,
        ).expect("Failed to load checkpoint for inference");

        if bench_prefill > 0 {
            let prompt: Vec<usize> = (0..bench_prefill).map(|k| (k * 37 + 1) % vocab_size).collect();
            eng.forward_prefill(&prompt[..bench_prefill.min(64)]);
            eng.sync();
            eng.reset_cache();

            let t0 = Instant::now();
            eng.forward_prefill(&prompt);
            eng.sync();
            let secs = t0.elapsed().as_secs_f64();
            println!(
                "PREFILL_BENCH: {} tokens in {:.3}s | {:.1} tok/s ({:.1} ms TTFT) | quant={:?}",
                bench_prefill, secs, bench_prefill as f64 / secs, secs * 1000.0, quant
            );
            if bench_decode == 0 {
                return;
            }
            eng.reset_cache();
        }

        if bench_decode > 0 {
            let mut tok = 1usize;
            let mut rng = Rng::new(seed);
            for _ in 0..16 {
                eng.forward_token(tok);
                tok = eng.sample_from_logits(0.0, 1, 1.0, &[], &mut rng);
            }
            eng.sync();
            let t0 = Instant::now();
            for _ in 0..bench_decode {
                eng.forward_token(tok);
                tok = eng.sample_from_logits(0.0, 1, 1.0, &[], &mut rng);
            }
            eng.sync();
            let secs = t0.elapsed().as_secs_f64();
            let tps = bench_decode as f64 / secs;
            let ms_tok = 1000.0 * secs / bench_decode as f64;
            let bw_gb_s = (eng.total_weight_bytes() as f64 / 1e9) * tps;
            println!(
                "DECODE_BENCH: {} tokens in {:.3}s | {:.1} tok/s ({:.2} ms/tok) | eff_bw = {:.1} GB/s | quant={:?} | graph={}",
                bench_decode, secs, tps, ms_tok, bw_gb_s, quant, eng.use_cuda_graph
            );
            return;
        }

        if chat_mode {
            let tokenizer = BpeTokenizer::load_from_json(&tok_path).expect("Failed to load --tokenizer");
            let eot = tokenizer.eot_id.map(|v| v as usize);
            eprintln!("[galois-infer] Interactive pure-Rust REPL ready (empty line or Ctrl+D to exit, `/reset` to clear KV cache).");
            let stdin = io::stdin();
            let mut stdout = io::stdout();
            let mut rng = Rng::new(seed);
            let mut history_toks: Vec<usize> = Vec::new();
            loop {
                print!("\n> ");
                let _ = stdout.flush();
                let mut line = String::new();
                if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
                if trimmed.is_empty() {
                    continue;
                }
                if trimmed == "/reset" {
                    eng.reset_cache();
                    history_toks.clear();
                    println!("[cache reset]");
                    continue;
                }
                let prompt_toks = tokenizer.encode(trimmed);
                if prompt_toks.is_empty() {
                    continue;
                }
                let t_pf = Instant::now();
                eng.forward_prefill(&prompt_toks);
                eng.sync();
                let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
                history_toks.extend_from_slice(&prompt_toks);

                let mut decoder = StreamUtf8Decoder::new();
                let t_dec = Instant::now();
                let mut gen = 0usize;
                for _ in 0..max_tokens {
                    let next = eng.sample_from_logits(temp, top_k, rep_penalty, &history_toks, &mut rng);
                    if Some(next) == eot {
                        break;
                    }
                    history_toks.push(next);
                    let piece = decoder.push_bytes(tokenizer.token_bytes(next));
                    print!("{}", piece);
                    let _ = stdout.flush();
                    gen += 1;
                    if gen < max_tokens {
                        eng.forward_token(next);
                    }
                }
                eng.sync();
                let dec_s = t_dec.elapsed().as_secs_f64();
                eprintln!(
                    "\n[prefill {} tok: {:.1} ms | decode {} tok: {:.1} tok/s | pos={}]",
                    prompt_toks.len(), pf_ms, gen, gen as f64 / dec_s.max(1e-6), eng.pos
                );
            }
            return;
        }

        if !prompt_text.is_empty() {
            let tokenizer = BpeTokenizer::load_from_json(&tok_path).expect("Failed to load --tokenizer");
            let eot = tokenizer.eot_id.map(|v| v as usize);
            let mut toks = tokenizer.encode(&prompt_text);
            if toks.is_empty() {
                toks.push(1);
            }
            let n_prompt = toks.len();
            let t_pf = Instant::now();
            eng.forward_prefill(&toks);
            eng.sync();
            let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

            print!("{}", prompt_text);
            let mut stdout = io::stdout();
            let _ = stdout.flush();
            let mut decoder = StreamUtf8Decoder::new();
            let mut rng = Rng::new(seed);
            let t_dec = Instant::now();
            let mut generated = 0usize;
            for _ in 0..max_tokens {
                let next = eng.sample_from_logits(temp, top_k, rep_penalty, &toks, &mut rng);
                if Some(next) == eot {
                    break;
                }
                toks.push(next);
                let piece = decoder.push_bytes(tokenizer.token_bytes(next));
                print!("{}", piece);
                let _ = stdout.flush();
                generated += 1;
                if generated < max_tokens {
                    eng.forward_token(next);
                }
            }
            eng.sync();
            println!();
            let dec_s = t_dec.elapsed().as_secs_f64();
            eprintln!(
                "[galois-infer] Prefill {} tok ({:.1} ms, {:.0} tok/s) | Decode {} tok in {:.3}s ({:.1} tok/s, {:.2} ms/tok)",
                n_prompt, pf_ms, n_prompt as f64 / (pf_ms / 1000.0).max(1e-6),
                generated, dec_s, generated as f64 / dec_s.max(1e-6), 1000.0 * dec_s / (generated.max(1) as f64)
            );
            return;
        }

        let mut toks: Vec<usize> = if prompt_ids_str.is_empty() {
            vec![1]
        } else {
            prompt_ids_str
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| s.parse().unwrap())
                .collect()
        };
        let n_prompt = toks.len();
        let t_prefill = Instant::now();
        eng.forward_prefill(&toks);
        eng.sync();
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let mut rng = Rng::new(seed);
        let t_dec = Instant::now();
        let mut generated = 0usize;
        for _ in 0..max_tokens {
            let next = eng.sample_from_logits(temp, top_k, rep_penalty, &toks, &mut rng);
            toks.push(next);
            generated += 1;
            if generated < max_tokens {
                eng.forward_token(next);
            }
        }
        eng.sync();
        let dec_secs = t_dec.elapsed().as_secs_f64();
        eprintln!(
            "[galois-infer] Prefill {} tok ({:.1} ms) | Decode {} tok in {:.3}s ({:.1} tok/s, {:.2} ms/tok)",
            n_prompt, prefill_ms, generated, dec_secs,
            generated as f64 / dec_secs.max(1e-6), 1000.0 * dec_secs / (generated.max(1) as f64)
        );
        let out_str: Vec<String> = toks.iter().map(|t| t.to_string()).collect();
        println!("TOKENS:{}", out_str.join(","));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bf16_roundtrip() {
        for &v in &[0.0f32, 1.0, -1.0, 3.1415926, -0.001234, 42.5] {
            let b = f32_to_bf16_bits(v);
            let r = bf16_bits_to_f32(b);
            let rel = (v - r).abs() / v.abs().max(1e-6);
            assert!(rel < 0.01, "bf16 roundtrip err too large for {}: got {}", v, r);
        }
    }

    #[test]
    fn test_quantize_per_row_i8() {
        let w = vec![
            0.0, 0.5, -1.0, 0.25,
            10.0, -5.0, 2.5, 0.0,
        ];
        let (q, scales) = quantize_per_row_i8(&w, 2, 4);
        assert_eq!(q[2], -127);
        assert_eq!(q[4], 127);
        for r in 0..2 {
            for c in 0..4 {
                let recon = (q[r * 4 + c] as f32) * scales[r];
                let err = (recon - w[r * 4 + c]).abs();
                assert!(err <= scales[r] * 0.51, "row {} col {} err {}", r, c, err);
            }
        }
    }

    #[test]
    fn test_quantize_group64_i4() {
        let mut w = vec![0.0f32; 128];
        for i in 0..64 {
            w[i] = ((i as f32) - 32.0) / 32.0;
        }
        for i in 0..64 {
            w[64 + i] = ((i as f32) - 32.0) * 0.1;
        }
        let (packed, scales) = quantize_group64_i4(&w, 1, 128);
        assert_eq!(packed.len(), 64);
        assert_eq!(scales.len(), 2);
        for g in 0..2 {
            for i in 0..32 {
                let b = packed[g * 32 + i];
                let q0 = (b & 0x0f) as i32 - 8;
                let q1 = ((b >> 4) & 0x0f) as i32 - 8;
                let r0 = (q0 as f32) * scales[g];
                let r1 = (q1 as f32) * scales[g];
                assert!((r0 - w[g * 64 + 2 * i]).abs() <= scales[g] * 0.51);
                assert!((r1 - w[g * 64 + 2 * i + 1]).abs() <= scales[g] * 0.51);
            }
        }
    }
}
