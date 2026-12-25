//! GPU-resident BF16/FP32 inference engine and strictly $O(1)$ `Lfm3ConstState`
//! for `galois lfm` (`run`, `chat`, `serve`, `bench`, `info`).
//!
//! Supports both:
//! - Constant-Memory $O(1)$ `LFM3-1.7B-MES-KV` (`13` ShortConv + `5` `SWA-256` + `6` `MES-KV-256`)
//! - Official BF16 `LiquidAI/LFM3-1.7B` Teacher (`teacher_max_ctx` exact window cache for paired benchmarks)

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use super::openai_server::{GenerationStats, Lfm3Backend, SamplingParams, SessionPrefixCache};
#[cfg(not(feature = "cuda"))]
use super::safetensors::{bf16_to_f32, f32_to_bf16_rne};
use super::safetensors::{
    resolve_safetensors_path, Lfm3LayerType, Lfm3ModelConfig, SafeTensorsFile,
};
use super::tokenizer::Lfm3Tokenizer;

const PREFILL_BLOCK_TOKENS: usize = 2048;

#[cfg(feature = "cuda")]
mod ffi {
    use std::ffi::c_void;

    extern "C" {
        pub fn lfm_cuda_vram_info(free_bytes: *mut usize, total_bytes: *mut usize);
        pub fn lfm_cuda_alloc_bytes(bytes: usize) -> *mut c_void;
        pub fn lfm_cuda_free_bytes(ptr: *mut c_void);
        pub fn lfm_cuda_zero_bytes(ptr: *mut c_void, bytes: usize);
        pub fn lfm_cuda_h2d_bytes(dst: *mut c_void, src: *const c_void, bytes: usize);
        pub fn lfm_cuda_d2h_bytes(dst: *mut c_void, src: *const c_void, bytes: usize);
        pub fn lfm_cuda_d2d_bytes(dst: *mut c_void, src: *const c_void, bytes: usize);

        pub fn lfm_cuda_gather_bf16_to_f32(
            emb_bf16: *const u16,
            ids_host: *const i32,
            out_f32: *mut f32,
            n_tokens: i32,
            dim: i32,
        );
        pub fn lfm_cuda_linear_bf16w_f32(
            x_f32: *const f32,
            w_bf16: *const u16,
            bias_opt: *const f32,
            y_f32: *mut f32,
            m: i32,
            k: i32,
            n: i32,
        );
        pub fn lfm_cuda_rmsnorm_f32(
            x: *const f32,
            w: *const f32,
            y: *mut f32,
            rows: i32,
            dim: i32,
            eps: f32,
        );
        pub fn lfm_cuda_neox_rope_inplace_f32(
            x: *mut f32,
            seq_len: i32,
            n_heads: i32,
            head_dim: i32,
            rot_pairs: i32,
            pos_offset: i32,
            rope_base: f32,
        );
        pub fn lfm_cuda_repeat_kv_f32(
            kv_in: *const f32,
            kv_out: *mut f32,
            seq_len: i32,
            h_q: i32,
            h_kv: i32,
            hd: i32,
        );
        pub fn lfm_cuda_swiglu_f32(gate: *const f32, up: *const f32, out: *mut f32, n: usize);
        pub fn lfm_cuda_add_inplace_f32(dst: *mut f32, src: *const f32, n: usize);
        pub fn lfm_cuda_head_sigmoid_gate_f32(
            attn: *const f32,
            gate_logit: *const f32,
            out: *mut f32,
            rows: i32,
            n_heads: i32,
            head_dim: i32,
        );
        pub fn lfm_cuda_shortconv_stateful_f32(
            bcx: *const f32,
            conv_w: *const f32,
            conv_state: *mut f32,
            y_out: *mut f32,
            seq_len: i32,
            dim: i32,
            l_cache: i32,
        );
        pub fn lfm_cuda_window_attn_stateful_f32(
            q: *const f32,
            k_new: *const f32,
            v_new: *const f32,
            k_cache: *mut f32,
            v_cache: *mut f32,
            o_out: *mut f32,
            lse_out: *mut f32,
            prev_len: i32,
            cache_cap: i32,
            seq_len: i32,
            h_q: i32,
            h_kv: i32,
            head_dim: i32,
            window: i32,
        ) -> i32;
        pub fn lfm_cuda_mes_key_shift_stateful_f32(
            k_in: *const f32,
            q_in: *const f32,
            prev_q_state: *mut f32,
            ks_logit: *const f32,
            k_out: *mut f32,
            seq_len: i32,
            n_heads: i32,
            head_dim: i32,
            has_prev_q: i32,
        );
        pub fn lfm_cuda_mes_bank_query_stateful_f32(
            q_span: *const f32,
            bk16: *const u16,
            bv16: *const u16,
            bmass: *const f32,
            bpos: *const i32,
            act_arr: *const i32,
            udelta: *mut f32,
            o_lm_span: *mut f32,
            lse_lm_span: *mut f32,
            span_len: i32,
            n_heads: i32,
            bank_cap: i32,
            pos_start: i32,
        );
        pub fn lfm_cuda_mes_append_pending_f32(
            k_span: *const f32,
            v_span: *const f32,
            beta_span: *const f32,
            pend_k: *mut f32,
            pend_v: *mut f32,
            pend_beta: *mut f32,
            pend_pos: *mut i32,
            pend_offset: i32,
            span_len: i32,
            n_heads: i32,
            head_dim: i32,
            pos_start: i32,
        );
        pub fn lfm_cuda_mes_commit_chunk_f32(
            pend_k: *const f32,
            pend_v: *const f32,
            pend_beta: *const f32,
            pend_pos: *const i32,
            bk: *mut f32,
            bv: *mut f32,
            bk16: *mut u16,
            bv16: *mut u16,
            bmass: *mut f32,
            butil: *mut f32,
            udelta: *mut f32,
            bpos: *mut i32,
            act_arr: *mut i32,
            c_len: i32,
            chunk_sz: i32,
            n_heads: i32,
            head_dim: i32,
            bank_cap: i32,
            tau: f32,
        );
        pub fn lfm_cuda_mes_lse_merge_f32(
            o_swa: *const f32,
            lse_swa: *const f32,
            o_lm: *const f32,
            lse_lm: *const f32,
            gloc: *const f32,
            gglb: *const f32,
            out: *mut f32,
            seq_len: i32,
            n_heads: i32,
            head_dim: i32,
        );
    }
}

pub fn query_vram_mib() -> Option<(f64, f64)> {
    #[cfg(feature = "cuda")]
    unsafe {
        let mut free_b = 0usize;
        let mut tot_b = 0usize;
        ffi::lfm_cuda_vram_info(&mut free_b, &mut tot_b);
        if tot_b == 0 {
            None
        } else {
            let used_mib = (tot_b.saturating_sub(free_b)) as f64 / (1024.0 * 1024.0);
            let tot_mib = tot_b as f64 / (1024.0 * 1024.0);
            Some((used_mib, tot_mib))
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        None
    }
}

// ============================================================================
// Device Buffers (`DevF32`, `DevBf16`, `DevI32`) with O(1) Snapshot `Clone`
// ============================================================================

pub struct DevF32 {
    #[cfg(feature = "cuda")]
    ptr: *mut f32,
    #[cfg(not(feature = "cuda"))]
    data: Vec<f32>,
    len: usize,
}

unsafe impl Send for DevF32 {}
unsafe impl Sync for DevF32 {}

#[cfg(feature = "cuda")]
impl Drop for DevF32 {
    fn drop(&mut self) {
        unsafe { ffi::lfm_cuda_free_bytes(self.ptr as *mut std::ffi::c_void) };
    }
}

impl Clone for DevF32 {
    fn clone(&self) -> Self {
        #[cfg(feature = "cuda")]
        unsafe {
            let bytes = self.len * 4;
            let p = ffi::lfm_cuda_alloc_bytes(bytes.max(4)) as *mut f32;
            if bytes > 0 {
                ffi::lfm_cuda_d2d_bytes(
                    p as *mut std::ffi::c_void,
                    self.ptr as *const std::ffi::c_void,
                    bytes,
                );
            }
            Self {
                ptr: p,
                len: self.len,
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            Self {
                data: self.data.clone(),
                len: self.len,
            }
        }
    }
}

impl DevF32 {
    pub fn zeros(len: usize) -> Self {
        #[cfg(feature = "cuda")]
        unsafe {
            let bytes = len * 4;
            let p = ffi::lfm_cuda_alloc_bytes(bytes.max(4)) as *mut f32;
            ffi::lfm_cuda_zero_bytes(p as *mut std::ffi::c_void, bytes.max(4));
            Self { ptr: p, len }
        }
        #[cfg(not(feature = "cuda"))]
        {
            Self {
                data: vec![0.0; len],
                len,
            }
        }
    }

    pub fn uninit(len: usize) -> Self {
        #[cfg(feature = "cuda")]
        unsafe {
            let bytes = len * 4;
            let p = ffi::lfm_cuda_alloc_bytes(bytes.max(4)) as *mut f32;
            Self { ptr: p, len }
        }
        #[cfg(not(feature = "cuda"))]
        {
            Self {
                data: vec![0.0; len],
                len,
            }
        }
    }

    pub fn from_slice(src: &[f32]) -> Self {
        #[cfg(feature = "cuda")]
        unsafe {
            let out = Self::uninit(src.len());
            if !src.is_empty() {
                ffi::lfm_cuda_h2d_bytes(
                    out.ptr as *mut std::ffi::c_void,
                    src.as_ptr() as *const std::ffi::c_void,
                    src.len() * 4,
                );
            }
            out
        }
        #[cfg(not(feature = "cuda"))]
        {
            Self {
                data: src.to_vec(),
                len: src.len(),
            }
        }
    }

    pub fn to_vec(&self) -> Vec<f32> {
        #[cfg(feature = "cuda")]
        unsafe {
            let mut v = vec![0.0f32; self.len];
            if self.len > 0 {
                ffi::lfm_cuda_d2h_bytes(
                    v.as_mut_ptr() as *mut std::ffi::c_void,
                    self.ptr as *const std::ffi::c_void,
                    self.len * 4,
                );
            }
            v
        }
        #[cfg(not(feature = "cuda"))]
        {
            self.data.clone()
        }
    }

    pub fn slice_last_row(&self, rows: usize, cols: usize) -> DevF32 {
        assert!(rows >= 1 && rows * cols <= self.len);
        let start = (rows - 1) * cols;
        #[cfg(feature = "cuda")]
        unsafe {
            let out = DevF32::uninit(cols);
            ffi::lfm_cuda_d2d_bytes(
                out.ptr as *mut std::ffi::c_void,
                self.ptr.add(start) as *const std::ffi::c_void,
                cols * 4,
            );
            out
        }
        #[cfg(not(feature = "cuda"))]
        {
            DevF32::from_slice(&self.data[start..start + cols])
        }
    }

    pub fn zero_fill(&mut self) {
        #[cfg(feature = "cuda")]
        unsafe {
            if self.len > 0 {
                ffi::lfm_cuda_zero_bytes(self.ptr as *mut std::ffi::c_void, self.len * 4);
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            self.data.fill(0.0);
        }
    }

    pub fn nbytes(&self) -> usize {
        self.len * 4
    }
}

pub struct DevBf16 {
    #[cfg(feature = "cuda")]
    ptr: *mut u16,
    #[cfg(not(feature = "cuda"))]
    data: Vec<u16>,
    len: usize,
}

unsafe impl Send for DevBf16 {}
unsafe impl Sync for DevBf16 {}

#[cfg(feature = "cuda")]
impl Drop for DevBf16 {
    fn drop(&mut self) {
        unsafe { ffi::lfm_cuda_free_bytes(self.ptr as *mut std::ffi::c_void) };
    }
}

impl Clone for DevBf16 {
    fn clone(&self) -> Self {
        #[cfg(feature = "cuda")]
        unsafe {
            let bytes = self.len * 2;
            let p = ffi::lfm_cuda_alloc_bytes(bytes.max(4)) as *mut u16;
            if bytes > 0 {
                ffi::lfm_cuda_d2d_bytes(
                    p as *mut std::ffi::c_void,
                    self.ptr as *const std::ffi::c_void,
                    bytes,
                );
            }
            Self {
                ptr: p,
                len: self.len,
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            Self {
                data: self.data.clone(),
                len: self.len,
            }
        }
    }
}

impl DevBf16 {
    pub fn zeros(len: usize) -> Self {
        #[cfg(feature = "cuda")]
        unsafe {
            let bytes = len * 2;
            let p = ffi::lfm_cuda_alloc_bytes(bytes.max(4)) as *mut u16;
            ffi::lfm_cuda_zero_bytes(p as *mut std::ffi::c_void, bytes.max(4));
            Self { ptr: p, len }
        }
        #[cfg(not(feature = "cuda"))]
        {
            Self {
                data: vec![0u16; len],
                len,
            }
        }
    }

    pub fn from_slice(src: &[u16]) -> Self {
        #[cfg(feature = "cuda")]
        unsafe {
            let bytes = src.len() * 2;
            let p = ffi::lfm_cuda_alloc_bytes(bytes.max(4)) as *mut u16;
            if bytes > 0 {
                ffi::lfm_cuda_h2d_bytes(
                    p as *mut std::ffi::c_void,
                    src.as_ptr() as *const std::ffi::c_void,
                    bytes,
                );
            }
            Self {
                ptr: p,
                len: src.len(),
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            Self {
                data: src.to_vec(),
                len: src.len(),
            }
        }
    }

    pub fn zero_fill(&mut self) {
        #[cfg(feature = "cuda")]
        unsafe {
            if self.len > 0 {
                ffi::lfm_cuda_zero_bytes(self.ptr as *mut std::ffi::c_void, self.len * 2);
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            self.data.fill(0);
        }
    }

    pub fn nbytes(&self) -> usize {
        self.len * 2
    }
}

pub struct DevI32 {
    #[cfg(feature = "cuda")]
    ptr: *mut i32,
    #[cfg(not(feature = "cuda"))]
    data: Vec<i32>,
    len: usize,
}

unsafe impl Send for DevI32 {}
unsafe impl Sync for DevI32 {}

#[cfg(feature = "cuda")]
impl Drop for DevI32 {
    fn drop(&mut self) {
        unsafe { ffi::lfm_cuda_free_bytes(self.ptr as *mut std::ffi::c_void) };
    }
}

impl Clone for DevI32 {
    fn clone(&self) -> Self {
        #[cfg(feature = "cuda")]
        unsafe {
            let bytes = self.len * 4;
            let p = ffi::lfm_cuda_alloc_bytes(bytes.max(4)) as *mut i32;
            if bytes > 0 {
                ffi::lfm_cuda_d2d_bytes(
                    p as *mut std::ffi::c_void,
                    self.ptr as *const std::ffi::c_void,
                    bytes,
                );
            }
            Self {
                ptr: p,
                len: self.len,
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            Self {
                data: self.data.clone(),
                len: self.len,
            }
        }
    }
}

impl DevI32 {
    pub fn zeros(len: usize) -> Self {
        #[cfg(feature = "cuda")]
        unsafe {
            let bytes = len * 4;
            let p = ffi::lfm_cuda_alloc_bytes(bytes.max(4)) as *mut i32;
            ffi::lfm_cuda_zero_bytes(p as *mut std::ffi::c_void, bytes.max(4));
            Self { ptr: p, len }
        }
        #[cfg(not(feature = "cuda"))]
        {
            Self {
                data: vec![0; len],
                len,
            }
        }
    }

    pub fn to_vec(&self) -> Vec<i32> {
        #[cfg(feature = "cuda")]
        unsafe {
            let mut v = vec![0i32; self.len];
            if self.len > 0 {
                ffi::lfm_cuda_d2h_bytes(
                    v.as_mut_ptr() as *mut std::ffi::c_void,
                    self.ptr as *const std::ffi::c_void,
                    self.len * 4,
                );
            }
            v
        }
        #[cfg(not(feature = "cuda"))]
        {
            self.data.clone()
        }
    }

    pub fn zero_fill(&mut self) {
        #[cfg(feature = "cuda")]
        unsafe {
            if self.len > 0 {
                ffi::lfm_cuda_zero_bytes(self.ptr as *mut std::ffi::c_void, self.len * 4);
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            self.data.fill(0);
        }
    }

    pub fn nbytes(&self) -> usize {
        self.len * 4
    }
}

// ============================================================================
// Weights & Constant-Memory State Structures
// ============================================================================

pub struct Lfm3MesGates {
    pub beta_w: DevBf16,
    pub beta_b: DevF32,
    pub ks_w: DevBf16,
    pub ks_b: DevF32,
    pub gloc_w: DevBf16,
    pub gloc_b: DevF32,
    pub gglb_w: DevBf16,
    pub gglb_b: DevF32,
}

pub enum Lfm3OpWeights {
    ShortConv {
        in_proj: DevBf16,
        conv_w: DevF32,
        out_proj: DevBf16,
    },
    Attention {
        q_proj: DevBf16,
        k_proj: DevBf16,
        v_proj: DevBf16,
        o_proj: DevBf16,
        gate_proj: DevBf16,
        q_norm: DevF32,
        k_norm: DevF32,
        is_sliding: bool,
        mes_gates: Option<Lfm3MesGates>,
    },
}

pub struct Lfm3LayerWeights {
    pub operator_norm: DevF32,
    pub post_operator_norm: DevF32,
    pub ffn_norm: DevF32,
    pub post_ffn_norm: DevF32,
    pub op: Lfm3OpWeights,
    pub ffn_w1: DevBf16,
    pub ffn_w3: DevBf16,
    pub ffn_w2: DevBf16,
}

#[derive(Clone)]
pub enum Lfm3LayerState {
    ShortConv {
        state: DevF32,
    },
    WindowKv {
        k_cache: DevF32,
        v_cache: DevF32,
        valid_len: usize,
        cap: usize,
        window: usize,
    },
    MesKv {
        loc_k: DevF32,
        loc_v: DevF32,
        loc_len: usize,
        loc_window: usize,
        prev_q_rope: DevF32,
        has_prev_q: bool,
        pend_k: DevF32,
        pend_v: DevF32,
        pend_beta: DevF32,
        pend_pos: DevI32,
        pend_len: usize,
        chunk_sz: usize,
        bank_cap: usize,
        tau: f32,
        bk: DevF32,
        bv: DevF32,
        bk16: DevBf16,
        bv16: DevBf16,
        bmass: DevF32,
        butil: DevF32,
        udelta: DevF32,
        bpos: DevI32,
        act: DevI32,
    },
}

#[derive(Clone)]
pub struct Lfm3ConstState {
    pub seen_tokens: usize,
    pub layers: Vec<Lfm3LayerState>,
}

impl Lfm3ConstState {
    pub fn new(cfg: &Lfm3ModelConfig, teacher_full_cap: usize) -> Self {
        let pad_len = cfg.conv_l_cache.saturating_sub(1);
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for &lt in &cfg.layer_types {
            match lt {
                Lfm3LayerType::ShortConv => {
                    layers.push(Lfm3LayerState::ShortConv {
                        state: DevF32::zeros(pad_len * cfg.hidden_size),
                    });
                }
                Lfm3LayerType::SlidingAttention => {
                    let w = cfg.sliding_window;
                    layers.push(Lfm3LayerState::WindowKv {
                        k_cache: DevF32::zeros(w * nkv * hd),
                        v_cache: DevF32::zeros(w * nkv * hd),
                        valid_len: 0,
                        cap: w,
                        window: w,
                    });
                }
                Lfm3LayerType::FullAttention => {
                    if cfg.use_mes_kv {
                        let w_loc = cfg.mes_loc_window;
                        let c_sz = cfg.mes_chunk_sz;
                        let b_cap = cfg.mes_bank_cap;
                        layers.push(Lfm3LayerState::MesKv {
                            loc_k: DevF32::zeros(w_loc * nh * hd),
                            loc_v: DevF32::zeros(w_loc * nh * hd),
                            loc_len: 0,
                            loc_window: w_loc,
                            prev_q_rope: DevF32::zeros(nh * hd),
                            has_prev_q: false,
                            pend_k: DevF32::zeros(c_sz * nh * hd),
                            pend_v: DevF32::zeros(c_sz * nh * hd),
                            pend_beta: DevF32::zeros(c_sz * nh),
                            pend_pos: DevI32::zeros(c_sz),
                            pend_len: 0,
                            chunk_sz: c_sz,
                            bank_cap: b_cap,
                            tau: cfg.mes_tau,
                            bk: DevF32::zeros(nh * b_cap * hd),
                            bv: DevF32::zeros(nh * b_cap * hd),
                            bk16: DevBf16::zeros(nh * b_cap * hd),
                            bv16: DevBf16::zeros(nh * b_cap * hd),
                            bmass: DevF32::zeros(nh * b_cap),
                            butil: DevF32::zeros(nh * b_cap),
                            udelta: DevF32::zeros(nh * b_cap),
                            bpos: DevI32::zeros(nh * b_cap),
                            act: DevI32::zeros(nh),
                        });
                    } else {
                        let cap = teacher_full_cap.max(256);
                        layers.push(Lfm3LayerState::WindowKv {
                            k_cache: DevF32::zeros(cap * nkv * hd),
                            v_cache: DevF32::zeros(cap * nkv * hd),
                            valid_len: 0,
                            cap,
                            window: cap,
                        });
                    }
                }
            }
        }
        Self {
            seen_tokens: 0,
            layers,
        }
    }

    pub fn reset(&mut self) {
        self.seen_tokens = 0;
        for st in &mut self.layers {
            match st {
                Lfm3LayerState::ShortConv { state } => state.zero_fill(),
                Lfm3LayerState::WindowKv {
                    k_cache,
                    v_cache,
                    valid_len,
                    ..
                } => {
                    k_cache.zero_fill();
                    v_cache.zero_fill();
                    *valid_len = 0;
                }
                Lfm3LayerState::MesKv {
                    loc_k,
                    loc_v,
                    loc_len,
                    prev_q_rope,
                    has_prev_q,
                    pend_k,
                    pend_v,
                    pend_beta,
                    pend_pos,
                    pend_len,
                    bk,
                    bv,
                    bk16,
                    bv16,
                    bmass,
                    butil,
                    udelta,
                    bpos,
                    act,
                    ..
                } => {
                    loc_k.zero_fill();
                    loc_v.zero_fill();
                    *loc_len = 0;
                    prev_q_rope.zero_fill();
                    *has_prev_q = false;
                    pend_k.zero_fill();
                    pend_v.zero_fill();
                    pend_beta.zero_fill();
                    pend_pos.zero_fill();
                    *pend_len = 0;
                    bk.zero_fill();
                    bv.zero_fill();
                    bk16.zero_fill();
                    bv16.zero_fill();
                    bmass.zero_fill();
                    butil.zero_fill();
                    udelta.zero_fill();
                    bpos.zero_fill();
                    act.zero_fill();
                }
            }
        }
    }

    pub fn allocated_bytes(&self) -> usize {
        let mut sum = 0usize;
        for st in &self.layers {
            match st {
                Lfm3LayerState::ShortConv { state } => sum += state.nbytes(),
                Lfm3LayerState::WindowKv {
                    k_cache, v_cache, ..
                } => {
                    sum += k_cache.nbytes() + v_cache.nbytes();
                }
                Lfm3LayerState::MesKv {
                    loc_k,
                    loc_v,
                    prev_q_rope,
                    pend_k,
                    pend_v,
                    pend_beta,
                    pend_pos,
                    bk,
                    bv,
                    bk16,
                    bv16,
                    bmass,
                    butil,
                    udelta,
                    bpos,
                    act,
                    ..
                } => {
                    sum += loc_k.nbytes()
                        + loc_v.nbytes()
                        + prev_q_rope.nbytes()
                        + pend_k.nbytes()
                        + pend_v.nbytes()
                        + pend_beta.nbytes()
                        + pend_pos.nbytes()
                        + bk.nbytes()
                        + bv.nbytes()
                        + bk16.nbytes()
                        + bv16.nbytes()
                        + bmass.nbytes()
                        + butil.nbytes()
                        + udelta.nbytes()
                        + bpos.nbytes()
                        + act.nbytes();
                }
            }
        }
        sum
    }

    pub fn active_mes_slots_per_layer(&self) -> Vec<(usize, f32)> {
        let mut out = Vec::new();
        for (il, st) in self.layers.iter().enumerate() {
            if let Lfm3LayerState::MesKv { act, .. } = st {
                let v = act.to_vec();
                let mean = if v.is_empty() {
                    0.0
                } else {
                    v.iter().map(|&x| x as f32).sum::<f32>() / (v.len() as f32)
                };
                out.push((il, mean));
            }
        }
        out
    }
}

// ============================================================================
// Tensor Ops Dispatch (`cuda` feature vs pure `std` CPU fallback)
// ============================================================================

fn op_gather_bf16(emb: &DevBf16, ids: &[u32], dim: usize) -> DevF32 {
    let n = ids.len();
    #[cfg(feature = "cuda")]
    unsafe {
        let out = DevF32::uninit(n * dim);
        let ids_i32: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
        ffi::lfm_cuda_gather_bf16_to_f32(emb.ptr, ids_i32.as_ptr(), out.ptr, n as i32, dim as i32);
        out
    }
    #[cfg(not(feature = "cuda"))]
    {
        let mut v = vec![0.0f32; n * dim];
        for (t, &id) in ids.iter().enumerate() {
            let base = (id as usize) * dim;
            for d in 0..dim {
                v[t * dim + d] = bf16_to_f32(emb.data[base + d]);
            }
        }
        DevF32 {
            data: v,
            len: n * dim,
        }
    }
}

fn op_linear_bf16w(
    x: &DevF32,
    w: &DevBf16,
    bias_opt: Option<&DevF32>,
    m: usize,
    k: usize,
    n: usize,
) -> DevF32 {
    #[cfg(feature = "cuda")]
    unsafe {
        let out = DevF32::uninit(m * n);
        let b_ptr = bias_opt
            .map(|b| b.ptr as *const f32)
            .unwrap_or(std::ptr::null());
        ffi::lfm_cuda_linear_bf16w_f32(x.ptr, w.ptr, b_ptr, out.ptr, m as i32, k as i32, n as i32);
        out
    }
    #[cfg(not(feature = "cuda"))]
    {
        let mut v = vec![0.0f32; m * n];
        for r in 0..m {
            let xr = &x.data[r * k..(r + 1) * k];
            for c in 0..n {
                let wr = &w.data[c * k..(c + 1) * k];
                let mut acc = bias_opt.map(|b| b.data[c]).unwrap_or(0.0);
                for j in 0..k {
                    acc += xr[j] * bf16_to_f32(wr[j]);
                }
                v[r * n + c] = acc;
            }
        }
        DevF32 {
            data: v,
            len: m * n,
        }
    }
}

fn op_rmsnorm(x: &DevF32, w: &DevF32, rows: usize, dim: usize, eps: f32) -> DevF32 {
    #[cfg(feature = "cuda")]
    unsafe {
        let out = DevF32::uninit(rows * dim);
        ffi::lfm_cuda_rmsnorm_f32(x.ptr, w.ptr, out.ptr, rows as i32, dim as i32, eps);
        out
    }
    #[cfg(not(feature = "cuda"))]
    {
        let mut v = vec![0.0f32; rows * dim];
        for r in 0..rows {
            let xr = &x.data[r * dim..(r + 1) * dim];
            let mut sq = 0.0f32;
            for &val in xr {
                sq += val * val;
            }
            let inv = 1.0 / (sq / (dim as f32) + eps).sqrt();
            for d in 0..dim {
                v[r * dim + d] = xr[d] * inv * w.data[d];
            }
        }
        DevF32 {
            data: v,
            len: rows * dim,
        }
    }
}

fn op_neox_rope_inplace(
    x: &mut DevF32,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    rot_pairs: usize,
    pos_offset: usize,
    rope_base: f32,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::lfm_cuda_neox_rope_inplace_f32(
            x.ptr,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
            rot_pairs as i32,
            pos_offset as i32,
            rope_base,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let half = head_dim / 2;
        for t in 0..seq_len {
            let pos = (pos_offset + t) as f32;
            for h in 0..n_heads {
                let base = (t * n_heads + h) * head_dim;
                for p in 0..rot_pairs.min(half) {
                    let inv_freq = rope_base.powf(-2.0 * (p as f32) / (head_dim as f32));
                    let (sn, cs) = (pos * inv_freq).sin_cos();
                    let x0 = x.data[base + p];
                    let x1 = x.data[base + half + p];
                    x.data[base + p] = x0 * cs - x1 * sn;
                    x.data[base + half + p] = x0 * sn + x1 * cs;
                }
            }
        }
    }
}

fn op_repeat_kv(kv: &DevF32, seq_len: usize, h_q: usize, h_kv: usize, hd: usize) -> DevF32 {
    #[cfg(feature = "cuda")]
    unsafe {
        let out = DevF32::uninit(seq_len * h_q * hd);
        ffi::lfm_cuda_repeat_kv_f32(
            kv.ptr,
            out.ptr,
            seq_len as i32,
            h_q as i32,
            h_kv as i32,
            hd as i32,
        );
        out
    }
    #[cfg(not(feature = "cuda"))]
    {
        let group = h_q / h_kv;
        let mut out = vec![0.0f32; seq_len * h_q * hd];
        for t in 0..seq_len {
            for hq in 0..h_q {
                let hk = hq / group;
                let src = (t * h_kv + hk) * hd;
                let dst = (t * h_q + hq) * hd;
                out[dst..dst + hd].copy_from_slice(&kv.data[src..src + hd]);
            }
        }
        DevF32 {
            data: out,
            len: seq_len * h_q * hd,
        }
    }
}

fn op_swiglu(gate: &DevF32, up: &DevF32) -> DevF32 {
    let n = gate.len;
    #[cfg(feature = "cuda")]
    unsafe {
        let out = DevF32::uninit(n);
        ffi::lfm_cuda_swiglu_f32(gate.ptr, up.ptr, out.ptr, n);
        out
    }
    #[cfg(not(feature = "cuda"))]
    {
        let mut out = vec![0.0f32; n];
        for i in 0..n {
            let g = gate.data[i];
            out[i] = (g / (1.0 + (-g).exp())) * up.data[i];
        }
        DevF32 { data: out, len: n }
    }
}

fn op_add_inplace(dst: &mut DevF32, src: &DevF32) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::lfm_cuda_add_inplace_f32(dst.ptr, src.ptr, dst.len);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for (d, &s) in dst.data.iter_mut().zip(src.data.iter()) {
            *d += s;
        }
    }
}

fn op_head_sigmoid_gate(
    attn: &DevF32,
    gate_logit: &DevF32,
    rows: usize,
    nh: usize,
    hd: usize,
) -> DevF32 {
    #[cfg(feature = "cuda")]
    unsafe {
        let out = DevF32::uninit(rows * nh * hd);
        ffi::lfm_cuda_head_sigmoid_gate_f32(
            attn.ptr,
            gate_logit.ptr,
            out.ptr,
            rows as i32,
            nh as i32,
            hd as i32,
        );
        out
    }
    #[cfg(not(feature = "cuda"))]
    {
        let mut out = vec![0.0f32; rows * nh * hd];
        for rh in 0..(rows * nh) {
            let g = 1.0 / (1.0 + (-gate_logit.data[rh]).exp());
            for d in 0..hd {
                out[rh * hd + d] = attn.data[rh * hd + d] * g;
            }
        }
        DevF32 {
            data: out,
            len: rows * nh * hd,
        }
    }
}

fn op_shortconv_stateful(
    bcx: &DevF32,
    conv_w: &DevF32,
    conv_state: &mut DevF32,
    seq_len: usize,
    dim: usize,
    l_cache: usize,
) -> DevF32 {
    #[cfg(feature = "cuda")]
    unsafe {
        let out = DevF32::uninit(seq_len * dim);
        ffi::lfm_cuda_shortconv_stateful_f32(
            bcx.ptr,
            conv_w.ptr,
            conv_state.ptr,
            out.ptr,
            seq_len as i32,
            dim as i32,
            l_cache as i32,
        );
        out
    }
    #[cfg(not(feature = "cuda"))]
    {
        let pad_len = l_cache.saturating_sub(1);
        let mut out = vec![0.0f32; seq_len * dim];
        for t in 0..seq_len {
            for d in 0..dim {
                let mut sum = 0.0f32;
                for k in 0..l_cache {
                    let lag = (pad_len as isize) - (k as isize);
                    let t_src = (t as isize) - lag;
                    let bx = if t_src >= 0 {
                        let r = (t_src as usize) * 3 * dim;
                        bcx.data[r + d] * bcx.data[r + 2 * dim + d]
                    } else {
                        let sr = (pad_len as isize) + t_src;
                        if sr >= 0 {
                            conv_state.data[(sr as usize) * dim + d]
                        } else {
                            0.0
                        }
                    };
                    sum += bx * conv_w.data[d * l_cache + k];
                }
                let c_val = bcx.data[t * 3 * dim + dim + d];
                out[t * dim + d] = c_val * sum;
            }
        }
        if pad_len > 0 {
            let mut next_st = vec![0.0f32; pad_len * dim];
            for s in 0..pad_len {
                let t_src = (seq_len as isize) + (s as isize) - (pad_len as isize);
                for d in 0..dim {
                    next_st[s * dim + d] = if t_src >= 0 {
                        let r = (t_src as usize) * 3 * dim;
                        bcx.data[r + d] * bcx.data[r + 2 * dim + d]
                    } else {
                        let sr = (pad_len as isize) + t_src;
                        if sr >= 0 {
                            conv_state.data[(sr as usize) * dim + d]
                        } else {
                            0.0
                        }
                    };
                }
            }
            conv_state.data = next_st;
        }
        DevF32 {
            data: out,
            len: seq_len * dim,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn op_window_attn_stateful(
    q: &DevF32,
    k_new: &DevF32,
    v_new: &DevF32,
    k_cache: &mut DevF32,
    v_cache: &mut DevF32,
    prev_len: usize,
    cache_cap: usize,
    seq_len: usize,
    h_q: usize,
    h_kv: usize,
    hd: usize,
    window: usize,
    want_lse: bool,
) -> (DevF32, Option<DevF32>, usize) {
    #[cfg(feature = "cuda")]
    unsafe {
        let o_out = DevF32::uninit(seq_len * h_q * hd);
        let lse_opt = if want_lse {
            Some(DevF32::uninit(seq_len * h_q))
        } else {
            None
        };
        let lse_ptr = lse_opt
            .as_ref()
            .map(|b| b.ptr)
            .unwrap_or(std::ptr::null_mut());
        let new_len = ffi::lfm_cuda_window_attn_stateful_f32(
            q.ptr,
            k_new.ptr,
            v_new.ptr,
            k_cache.ptr,
            v_cache.ptr,
            o_out.ptr,
            lse_ptr,
            prev_len as i32,
            cache_cap as i32,
            seq_len as i32,
            h_q as i32,
            h_kv as i32,
            hd as i32,
            window as i32,
        ) as usize;
        (o_out, lse_opt, new_len)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let scale = 1.0 / (hd as f32).sqrt();
        let group = h_q / h_kv;
        let mut o_out = vec![0.0f32; seq_len * h_q * hd];
        let mut lse_vec = if want_lse {
            vec![-1e30f32; seq_len * h_q]
        } else {
            Vec::new()
        };
        for t in 0..seq_len {
            let q_virt = prev_len + t;
            let j_start = (q_virt + 1).saturating_sub(window);
            for hq in 0..h_q {
                let hk = hq / group;
                let qs = &q.data[(t * h_q + hq) * hd..(t * h_q + hq + 1) * hd];
                let mut m_max = -1e30f32;
                let mut scores = Vec::with_capacity(q_virt - j_start + 1);
                for j in j_start..=q_virt {
                    let ks = if j < prev_len {
                        &k_cache.data[(j * h_kv + hk) * hd..(j * h_kv + hk + 1) * hd]
                    } else {
                        let nj = j - prev_len;
                        &k_new.data[(nj * h_kv + hk) * hd..(nj * h_kv + hk + 1) * hd]
                    };
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qs[d] * ks[d];
                    }
                    let sc = dot * scale;
                    if sc > m_max {
                        m_max = sc;
                    }
                    scores.push((j, sc));
                }
                let mut l_sum = 0.0f32;
                let os = &mut o_out[(t * h_q + hq) * hd..(t * h_q + hq + 1) * hd];
                for &(j, sc) in &scores {
                    let p = (sc - m_max).exp();
                    l_sum += p;
                    let vs = if j < prev_len {
                        &v_cache.data[(j * h_kv + hk) * hd..(j * h_kv + hk + 1) * hd]
                    } else {
                        let nj = j - prev_len;
                        &v_new.data[(nj * h_kv + hk) * hd..(nj * h_kv + hk + 1) * hd]
                    };
                    for d in 0..hd {
                        os[d] += p * vs[d];
                    }
                }
                let inv = if l_sum > 0.0 { 1.0 / l_sum } else { 0.0 };
                for v in os.iter_mut() {
                    *v *= inv;
                }
                if want_lse {
                    lse_vec[t * h_q + hq] = m_max + l_sum.max(1e-30).ln();
                }
            }
        }
        let stride = h_kv * hd;
        let keep = (prev_len + seq_len).min(cache_cap);
        let mut next_k = vec![0.0f32; cache_cap * stride];
        let mut next_v = vec![0.0f32; cache_cap * stride];
        for s in 0..keep {
            let virt = (prev_len + seq_len - keep) + s;
            if virt < prev_len {
                next_k[s * stride..(s + 1) * stride]
                    .copy_from_slice(&k_cache.data[virt * stride..(virt + 1) * stride]);
                next_v[s * stride..(s + 1) * stride]
                    .copy_from_slice(&v_cache.data[virt * stride..(virt + 1) * stride]);
            } else {
                let nj = virt - prev_len;
                next_k[s * stride..(s + 1) * stride]
                    .copy_from_slice(&k_new.data[nj * stride..(nj + 1) * stride]);
                next_v[s * stride..(s + 1) * stride]
                    .copy_from_slice(&v_new.data[nj * stride..(nj + 1) * stride]);
            }
        }
        k_cache.data = next_k;
        v_cache.data = next_v;
        let lse_opt = if want_lse {
            Some(DevF32 {
                data: lse_vec,
                len: seq_len * h_q,
            })
        } else {
            None
        };
        (
            DevF32 {
                data: o_out,
                len: seq_len * h_q * hd,
            },
            lse_opt,
            keep,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn op_mes_kv_forward_stateful(
    q_rope: &DevF32,
    k_rope: &DevF32,
    v_rep: &DevF32,
    beta_logit: &DevF32,
    ks_logit: &DevF32,
    gloc: &DevF32,
    gglb: &DevF32,
    st: &mut Lfm3LayerState,
    seq_len: usize,
    nh: usize,
    hd: usize,
    pos_offset: usize,
) -> DevF32 {
    let Lfm3LayerState::MesKv {
        loc_k,
        loc_v,
        loc_len,
        loc_window,
        prev_q_rope,
        has_prev_q,
        pend_k,
        pend_v,
        pend_beta,
        pend_pos,
        pend_len,
        chunk_sz,
        bank_cap,
        tau,
        bk,
        bv,
        bk16,
        bv16,
        bmass,
        butil,
        udelta,
        bpos,
        act,
    } = st
    else {
        panic!("expected MesKv state");
    };

    let (o_swa, lse_swa_opt, new_loc_len) = op_window_attn_stateful(
        q_rope,
        k_rope,
        v_rep,
        loc_k,
        loc_v,
        *loc_len,
        *loc_window,
        seq_len,
        nh,
        nh,
        hd,
        *loc_window,
        true,
    );
    *loc_len = new_loc_len;
    let lse_swa = lse_swa_opt.expect("lse_swa required");

    #[cfg(feature = "cuda")]
    unsafe {
        let k_ks = DevF32::uninit(seq_len * nh * hd);
        ffi::lfm_cuda_mes_key_shift_stateful_f32(
            k_rope.ptr,
            q_rope.ptr,
            prev_q_rope.ptr,
            ks_logit.ptr,
            k_ks.ptr,
            seq_len as i32,
            nh as i32,
            hd as i32,
            if *has_prev_q { 1 } else { 0 },
        );
        *has_prev_q = true;

        let o_lm = DevF32::uninit(seq_len * nh * hd);
        let lse_lm = DevF32::uninit(seq_len * nh);

        let mut cursor = 0usize;
        while cursor < seq_len {
            let rem_in_chunk = (*chunk_sz).saturating_sub(*pend_len).max(1);
            let take = (seq_len - cursor).min(rem_in_chunk);
            let pos_start = pos_offset + cursor;

            ffi::lfm_cuda_mes_bank_query_stateful_f32(
                q_rope.ptr.add(cursor * nh * hd),
                bk16.ptr,
                bv16.ptr,
                bmass.ptr,
                bpos.ptr,
                act.ptr,
                udelta.ptr,
                o_lm.ptr.add(cursor * nh * hd),
                lse_lm.ptr.add(cursor * nh),
                take as i32,
                nh as i32,
                *bank_cap as i32,
                pos_start as i32,
            );

            ffi::lfm_cuda_mes_append_pending_f32(
                k_ks.ptr.add(cursor * nh * hd),
                v_rep.ptr.add(cursor * nh * hd),
                beta_logit.ptr.add(cursor * nh),
                pend_k.ptr,
                pend_v.ptr,
                pend_beta.ptr,
                pend_pos.ptr,
                *pend_len as i32,
                take as i32,
                nh as i32,
                hd as i32,
                pos_start as i32,
            );
            *pend_len += take;

            if *pend_len == *chunk_sz {
                ffi::lfm_cuda_mes_commit_chunk_f32(
                    pend_k.ptr,
                    pend_v.ptr,
                    pend_beta.ptr,
                    pend_pos.ptr,
                    bk.ptr,
                    bv.ptr,
                    bk16.ptr,
                    bv16.ptr,
                    bmass.ptr,
                    butil.ptr,
                    udelta.ptr,
                    bpos.ptr,
                    act.ptr,
                    *pend_len as i32,
                    *chunk_sz as i32,
                    nh as i32,
                    hd as i32,
                    *bank_cap as i32,
                    *tau,
                );
                *pend_len = 0;
            }
            cursor += take;
        }

        let y_merged = DevF32::uninit(seq_len * nh * hd);
        ffi::lfm_cuda_mes_lse_merge_f32(
            o_swa.ptr,
            lse_swa.ptr,
            o_lm.ptr,
            lse_lm.ptr,
            gloc.ptr,
            gglb.ptr,
            y_merged.ptr,
            seq_len as i32,
            nh as i32,
            hd as i32,
        );
        y_merged
    }

    #[cfg(not(feature = "cuda"))]
    {
        let mut k_ks = vec![0.0f32; seq_len * nh * hd];
        for t in 0..seq_len {
            for h in 0..nh {
                let rh = t * nh + h;
                if t == 0 && !*has_prev_q {
                    let s0 = rh * hd;
                    k_ks[s0..s0 + hd].copy_from_slice(&k_rope.data[s0..s0 + hd]);
                } else {
                    let sb = if h < (nh / 2) { -4.0f32 } else { -0.5f32 };
                    let s = 1.0 / (1.0 + (-(ks_logit.data[rh] + sb)).exp());
                    let (sn, cs) = (std::f32::consts::FRAC_PI_2 * s).sin_cos();
                    for d in 0..hd {
                        let qp = if t == 0 {
                            prev_q_rope.data[h * hd + d]
                        } else {
                            q_rope.data[((t - 1) * nh + h) * hd + d]
                        };
                        k_ks[rh * hd + d] = cs * k_rope.data[rh * hd + d] + sn * qp;
                    }
                }
            }
        }
        prev_q_rope
            .data
            .copy_from_slice(&q_rope.data[(seq_len - 1) * nh * hd..seq_len * nh * hd]);
        *has_prev_q = true;

        let scale = 1.0 / (hd as f32).sqrt();
        let mut o_lm = vec![0.0f32; seq_len * nh * hd];
        let mut lse_lm = vec![-1e30f32; seq_len * nh];

        let mut cursor = 0usize;
        while cursor < seq_len {
            let take = (seq_len - cursor).min((*chunk_sz).saturating_sub(*pend_len).max(1));
            for s in 0..take {
                let t = cursor + s;
                let cur_pos = (pos_offset + t) as i32;
                for h in 0..nh {
                    let act_h = act.data[h].max(0) as usize;
                    if act_h == 0 {
                        continue;
                    }
                    let rec_slope = if h < (nh / 2) { 0.0f32 } else { 0.08f32 };
                    let qs = &q_rope.data[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                    let mut gmax = -1e30f32;
                    let mut scs = vec![-1e30f32; act_h];
                    for m in 0..act_h {
                        if bmass.data[h * *bank_cap + m] <= 0.0 {
                            continue;
                        }
                        let mut dot = 0.0f32;
                        let bk_off = (h * *bank_cap + m) * hd;
                        for d in 0..hd {
                            dot += qs[d] * bf16_to_f32(bk16.data[bk_off + d]);
                        }
                        let age = (cur_pos - bpos.data[h * *bank_cap + m]).max(0) as f32;
                        let sc = dot * scale - rec_slope * (1.0 + age).ln();
                        scs[m] = sc;
                        if sc > gmax {
                            gmax = sc;
                        }
                    }
                    if gmax < -1e20 {
                        continue;
                    }
                    let mut gsum = 0.0f32;
                    for &sc in &scs {
                        if sc > -1e20 {
                            gsum += (sc - gmax).exp();
                        }
                    }
                    let inv = if gsum > 0.0 { 1.0 / gsum } else { 0.0 };
                    for (m, &sc) in scs.iter().enumerate() {
                        if sc <= -1e20 {
                            continue;
                        }
                        let p = (sc - gmax).exp() * inv;
                        if p > 1e-4 {
                            udelta.data[h * *bank_cap + m] += p;
                        }
                        let bv_off = (h * *bank_cap + m) * hd;
                        for d in 0..hd {
                            o_lm[(t * nh + h) * hd + d] += p * bf16_to_f32(bv16.data[bv_off + d]);
                        }
                    }
                    lse_lm[t * nh + h] = gmax + gsum.max(1e-30).ln();
                }
            }

            for s in 0..take {
                let t = cursor + s;
                let dst = *pend_len + s;
                pend_k.data[dst * nh * hd..(dst + 1) * nh * hd]
                    .copy_from_slice(&k_ks[t * nh * hd..(t + 1) * nh * hd]);
                pend_v.data[dst * nh * hd..(dst + 1) * nh * hd]
                    .copy_from_slice(&v_rep.data[t * nh * hd..(t + 1) * nh * hd]);
                pend_beta.data[dst * nh..(dst + 1) * nh]
                    .copy_from_slice(&beta_logit.data[t * nh..(t + 1) * nh]);
                pend_pos.data[dst] = (pos_offset + t) as i32;
            }
            *pend_len += take;

            if *pend_len == *chunk_sz {
                for h in 0..nh {
                    let mut act_h = act.data[h].max(0) as usize;
                    for m in 0..act_h {
                        let idx = h * *bank_cap + m;
                        butil.data[idx] =
                            0.92 * butil.data[idx] + udelta.data[idx] / (*chunk_sz as f32);
                        udelta.data[idx] = 0.0;
                    }
                    for i in 0..*pend_len {
                        let kt = &pend_k.data[(i * nh + h) * hd..(i * nh + h + 1) * hd];
                        let vt = &pend_v.data[(i * nh + h) * hd..(i * nh + h + 1) * hd];
                        let beta = 1.0 / (1.0 + (-pend_beta.data[i * nh + h]).exp());
                        let kn = kt.iter().map(|x| x * x).sum::<f32>().sqrt();
                        let mut sim_best = -2.0f32;
                        let mut m_best = 0usize;
                        for m in 0..act_h {
                            let bo = (h * *bank_cap + m) * hd;
                            let bs = &bk.data[bo..bo + hd];
                            let bn = bs.iter().map(|x| x * x).sum::<f32>().sqrt();
                            let dot: f32 = kt.iter().zip(bs.iter()).map(|(a, b)| a * b).sum();
                            let sim = dot / (kn * bn + 1e-12);
                            if sim > sim_best {
                                sim_best = sim;
                                m_best = m;
                            }
                        }
                        let (m_sel, is_new) = if act_h > 0 && sim_best >= *tau {
                            (m_best as isize, false)
                        } else if act_h < *bank_cap {
                            let m = act_h;
                            act_h += 1;
                            (m as isize, true)
                        } else {
                            let mut ev = 0usize;
                            let mut min_u = butil.data[h * *bank_cap];
                            let mut min_p = bpos.data[h * *bank_cap];
                            for m in 1..*bank_cap {
                                let u = butil.data[h * *bank_cap + m];
                                let p = bpos.data[h * *bank_cap + m];
                                if u < min_u - 1e-6 || ((u - min_u).abs() <= 1e-6 && p < min_p) {
                                    min_u = u;
                                    min_p = p;
                                    ev = m;
                                }
                            }
                            if 0.10 + 0.40 * beta >= min_u {
                                (ev as isize, true)
                            } else {
                                (-1, false)
                            }
                        };
                        if m_sel < 0 {
                            continue;
                        }
                        let m = m_sel as usize;
                        let bo = (h * *bank_cap + m) * hd;
                        let meta = h * *bank_cap + m;
                        if is_new {
                            for d in 0..hd {
                                bk.data[bo + d] = kt[d];
                                bv.data[bo + d] = 2.0 * beta * vt[d];
                                bk16.data[bo + d] = f32_to_bf16_rne(bk.data[bo + d]);
                                bv16.data[bo + d] = f32_to_bf16_rne(bv.data[bo + d]);
                            }
                            bmass.data[meta] = beta;
                            butil.data[meta] = 0.10 + 0.40 * beta;
                        } else {
                            let alpha = beta / (1.0 + (-8.0 * (sim_best - (*tau - 0.15))).exp());
                            for d in 0..hd {
                                bk.data[bo + d] = (1.0 - alpha) * bk.data[bo + d] + alpha * kt[d];
                                bv.data[bo + d] = (1.0 - alpha) * bv.data[bo + d] + alpha * vt[d];
                                bk16.data[bo + d] = f32_to_bf16_rne(bk.data[bo + d]);
                                bv16.data[bo + d] = f32_to_bf16_rne(bv.data[bo + d]);
                            }
                            bmass.data[meta] = (1.0 - alpha) * bmass.data[meta] + alpha * beta;
                            butil.data[meta] += 0.10 * alpha;
                        }
                        bpos.data[meta] = pend_pos.data[i];
                    }
                    act.data[h] = act_h as i32;
                }
                *pend_len = 0;
            }
            cursor += take;
        }

        let mut y_merged = vec![0.0f32; seq_len * nh * hd];
        for rh in 0..(seq_len * nh) {
            let l1 = lse_swa.data[rh];
            let l2 = lse_lm[rh];
            let w2 = if l2 > -1e20 {
                let diff = (l2 - l1 + gglb.data[rh]).clamp(-50.0, 50.0);
                1.0 / (1.0 + (-diff).exp())
            } else {
                0.0
            };
            let w1 = 1.0 - w2;
            let sig_out = 1.0 / (1.0 + (-gloc.data[rh]).exp());
            for d in 0..hd {
                y_merged[rh * hd + d] =
                    sig_out * (w1 * o_swa.data[rh * hd + d] + w2 * o_lm[rh * hd + d]);
            }
        }
        DevF32 {
            data: y_merged,
            len: seq_len * nh * hd,
        }
    }
}

// ============================================================================
// `Lfm3Engine` — Full 24-Layer Inference, NLL Audit & `Lfm3Backend` Server Impl
// ============================================================================

pub struct Lfm3Engine {
    pub model_dir: PathBuf,
    pub cfg: Lfm3ModelConfig,
    pub tokenizer: Lfm3Tokenizer,
    pub embed_tokens: DevBf16,
    pub embedding_norm: DevF32,
    pub layers: Vec<Lfm3LayerWeights>,
    pub weight_bytes: usize,
    pub teacher_full_cap: usize,
    session_cache: Mutex<SessionPrefixCache<Lfm3ConstState>>,
    rng_seed: Mutex<u64>,
    infer_lock: Mutex<()>,
}

impl Lfm3Engine {
    pub fn load(
        model_path: &Path,
        max_sessions: usize,
        teacher_full_cap: usize,
    ) -> io::Result<Self> {
        Self::load_with_mes_opts(model_path, max_sessions, teacher_full_cap, None, None)
    }

    pub fn load_with_mes_opts(
        model_path: &Path,
        max_sessions: usize,
        teacher_full_cap: usize,
        bank_cap_opt: Option<usize>,
        tau_opt: Option<f32>,
    ) -> io::Result<Self> {
        let (dir, st_path) = resolve_safetensors_path(model_path)?;
        let mut st = SafeTensorsFile::open(&st_path)?;
        let has_mes = st.has_tensor("model.layers.2.self_attn.mes_beta_proj.weight");
        let mut cfg = Lfm3ModelConfig::from_model_dir(&dir, has_mes)?;
        if let Some(bc) = bank_cap_opt {
            if bc >= 16 {
                cfg.mes_bank_cap = bc;
            }
        }
        if let Some(t) = tau_opt {
            if (0.0..=2.0).contains(&t) {
                cfg.mes_tau = t;
            }
        }

        let tok_path = dir.join("tokenizer.json");
        let tokenizer = Lfm3Tokenizer::from_tokenizer_json_path(&tok_path)?;

        let mut weight_bytes = 0usize;
        let embed_tokens = DevBf16::from_slice(&st.load_bf16_u16("model.embed_tokens.weight")?);
        weight_bytes += embed_tokens.nbytes();
        let embedding_norm = DevF32::from_slice(&st.load_f32("model.embedding_norm.weight")?);
        weight_bytes += embedding_norm.nbytes();

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for il in 0..cfg.num_hidden_layers {
            let pfx = format!("model.layers.{}", il);
            let operator_norm =
                DevF32::from_slice(&st.load_f32(&format!("{}.operator_norm.weight", pfx))?);
            let post_operator_norm =
                DevF32::from_slice(&st.load_f32(&format!("{}.post_operator_norm.weight", pfx))?);
            let ffn_norm = DevF32::from_slice(&st.load_f32(&format!("{}.ffn_norm.weight", pfx))?);
            let post_ffn_norm =
                DevF32::from_slice(&st.load_f32(&format!("{}.post_ffn_norm.weight", pfx))?);
            weight_bytes += operator_norm.nbytes()
                + post_operator_norm.nbytes()
                + ffn_norm.nbytes()
                + post_ffn_norm.nbytes();

            let op = match cfg.layer_types[il] {
                Lfm3LayerType::ShortConv => {
                    let in_proj = DevBf16::from_slice(
                        &st.load_bf16_u16(&format!("{}.conv.in_proj.weight", pfx))?,
                    );
                    let conv_w =
                        DevF32::from_slice(&st.load_f32(&format!("{}.conv.conv.weight", pfx))?);
                    let out_proj = DevBf16::from_slice(
                        &st.load_bf16_u16(&format!("{}.conv.out_proj.weight", pfx))?,
                    );
                    weight_bytes += in_proj.nbytes() + conv_w.nbytes() + out_proj.nbytes();
                    Lfm3OpWeights::ShortConv {
                        in_proj,
                        conv_w,
                        out_proj,
                    }
                }
                lt => {
                    let q_proj = DevBf16::from_slice(
                        &st.load_bf16_u16(&format!("{}.self_attn.q_proj.weight", pfx))?,
                    );
                    let k_proj = DevBf16::from_slice(
                        &st.load_bf16_u16(&format!("{}.self_attn.k_proj.weight", pfx))?,
                    );
                    let v_proj = DevBf16::from_slice(
                        &st.load_bf16_u16(&format!("{}.self_attn.v_proj.weight", pfx))?,
                    );
                    let o_proj = DevBf16::from_slice(
                        &st.load_bf16_u16(&format!("{}.self_attn.o_proj.weight", pfx))?,
                    );
                    let gate_proj = DevBf16::from_slice(
                        &st.load_bf16_u16(&format!("{}.self_attn.gate_proj.weight", pfx))?,
                    );
                    let q_norm = DevF32::from_slice(
                        &st.load_f32(&format!("{}.self_attn.q_norm.weight", pfx))?,
                    );
                    let k_norm = DevF32::from_slice(
                        &st.load_f32(&format!("{}.self_attn.k_norm.weight", pfx))?,
                    );
                    weight_bytes += q_proj.nbytes()
                        + k_proj.nbytes()
                        + v_proj.nbytes()
                        + o_proj.nbytes()
                        + gate_proj.nbytes()
                        + q_norm.nbytes()
                        + k_norm.nbytes();

                    let is_sliding = lt == Lfm3LayerType::SlidingAttention;
                    let mes_gates = if !is_sliding && cfg.use_mes_kv {
                        let beta_w = DevBf16::from_slice(
                            &st.load_bf16_u16(&format!("{}.self_attn.mes_beta_proj.weight", pfx))?,
                        );
                        let beta_b = DevF32::from_slice(
                            &st.load_f32(&format!("{}.self_attn.mes_beta_proj.bias", pfx))?,
                        );
                        let ks_w = DevBf16::from_slice(
                            &st.load_bf16_u16(&format!("{}.self_attn.mes_ks_proj.weight", pfx))?,
                        );
                        let ks_b = DevF32::from_slice(
                            &st.load_f32(&format!("{}.self_attn.mes_ks_proj.bias", pfx))?,
                        );
                        let gloc_w = DevBf16::from_slice(
                            &st.load_bf16_u16(&format!("{}.self_attn.mes_gloc_proj.weight", pfx))?,
                        );
                        let gloc_b = DevF32::from_slice(
                            &st.load_f32(&format!("{}.self_attn.mes_gloc_proj.bias", pfx))?,
                        );
                        let gglb_w = DevBf16::from_slice(
                            &st.load_bf16_u16(&format!("{}.self_attn.mes_gglb_proj.weight", pfx))?,
                        );
                        let gglb_b = DevF32::from_slice(
                            &st.load_f32(&format!("{}.self_attn.mes_gglb_proj.bias", pfx))?,
                        );
                        weight_bytes += beta_w.nbytes()
                            + beta_b.nbytes()
                            + ks_w.nbytes()
                            + ks_b.nbytes()
                            + gloc_w.nbytes()
                            + gloc_b.nbytes()
                            + gglb_w.nbytes()
                            + gglb_b.nbytes();
                        Some(Lfm3MesGates {
                            beta_w,
                            beta_b,
                            ks_w,
                            ks_b,
                            gloc_w,
                            gloc_b,
                            gglb_w,
                            gglb_b,
                        })
                    } else {
                        None
                    };

                    Lfm3OpWeights::Attention {
                        q_proj,
                        k_proj,
                        v_proj,
                        o_proj,
                        gate_proj,
                        q_norm,
                        k_norm,
                        is_sliding,
                        mes_gates,
                    }
                }
            };

            let ffn_w1 =
                DevBf16::from_slice(&st.load_bf16_u16(&format!("{}.feed_forward.w1.weight", pfx))?);
            let ffn_w3 =
                DevBf16::from_slice(&st.load_bf16_u16(&format!("{}.feed_forward.w3.weight", pfx))?);
            let ffn_w2 =
                DevBf16::from_slice(&st.load_bf16_u16(&format!("{}.feed_forward.w2.weight", pfx))?);
            weight_bytes += ffn_w1.nbytes() + ffn_w3.nbytes() + ffn_w2.nbytes();

            layers.push(Lfm3LayerWeights {
                operator_norm,
                post_operator_norm,
                ffn_norm,
                post_ffn_norm,
                op,
                ffn_w1,
                ffn_w3,
                ffn_w2,
            });
        }

        Ok(Self {
            model_dir: dir,
            cfg,
            tokenizer,
            embed_tokens,
            embedding_norm,
            layers,
            weight_bytes,
            teacher_full_cap,
            session_cache: Mutex::new(SessionPrefixCache::new(max_sessions)),
            rng_seed: Mutex::new(0x9E37_79B9_7F4A_7C15),
            infer_lock: Mutex::new(()),
        })
    }

    pub fn new_state(&self) -> Lfm3ConstState {
        Lfm3ConstState::new(&self.cfg, self.teacher_full_cap)
    }

    /// Runs a contiguous block (`1 <= block_tokens.len() <= PREFILL_BLOCK_TOKENS`) through all 24 layers,
    /// mutating `state` in place and returning normalized final hidden states `[T, hidden_size]`.
    pub fn forward_hidden_block(&self, block_tokens: &[u32], state: &mut Lfm3ConstState) -> DevF32 {
        assert!(!block_tokens.is_empty());
        let t_len = block_tokens.len();
        let dim = self.cfg.hidden_size;
        let ffn_dim = self.cfg.intermediate_size;
        let nh = self.cfg.num_attention_heads;
        let nkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let eps = self.cfg.norm_eps;
        let pos_offset = state.seen_tokens;

        let mut h = op_gather_bf16(&self.embed_tokens, block_tokens, dim);

        for (il, lw) in self.layers.iter().enumerate() {
            let h_in = op_rmsnorm(&h, &lw.operator_norm, t_len, dim, eps);
            let op_raw = match &lw.op {
                Lfm3OpWeights::ShortConv {
                    in_proj,
                    conv_w,
                    out_proj,
                } => {
                    let bcx = op_linear_bf16w(&h_in, in_proj, None, t_len, dim, 3 * dim);
                    let Lfm3LayerState::ShortConv {
                        state: ref mut conv_st,
                    } = state.layers[il]
                    else {
                        panic!("expected ShortConv state on layer {}", il);
                    };
                    let y_conv = op_shortconv_stateful(
                        &bcx,
                        conv_w,
                        conv_st,
                        t_len,
                        dim,
                        self.cfg.conv_l_cache,
                    );
                    op_linear_bf16w(&y_conv, out_proj, None, t_len, dim, dim)
                }
                Lfm3OpWeights::Attention {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    gate_proj,
                    q_norm,
                    k_norm,
                    is_sliding,
                    mes_gates,
                } => {
                    let q_raw = op_linear_bf16w(&h_in, q_proj, None, t_len, dim, q_dim);
                    let k_raw = op_linear_bf16w(&h_in, k_proj, None, t_len, dim, kv_dim);
                    let v_raw = op_linear_bf16w(&h_in, v_proj, None, t_len, dim, kv_dim);

                    let mut q_n = op_rmsnorm(&q_raw, q_norm, t_len * nh, hd, eps);
                    let mut k_n = op_rmsnorm(&k_raw, k_norm, t_len * nkv, hd, eps);

                    let (rot_pairs, rope_base) = if *is_sliding {
                        (self.cfg.rot_pairs_swa, self.cfg.rope_theta_swa)
                    } else {
                        (self.cfg.rot_pairs_full, self.cfg.rope_theta_full)
                    };
                    op_neox_rope_inplace(&mut q_n, t_len, nh, hd, rot_pairs, pos_offset, rope_base);
                    op_neox_rope_inplace(
                        &mut k_n, t_len, nkv, hd, rot_pairs, pos_offset, rope_base,
                    );

                    let y_attn = if let Some(mg) = mes_gates {
                        let k_rope = op_repeat_kv(&k_n, t_len, nh, nkv, hd);
                        let v_rep = op_repeat_kv(&v_raw, t_len, nh, nkv, hd);

                        let beta_logit =
                            op_linear_bf16w(&h_in, &mg.beta_w, Some(&mg.beta_b), t_len, dim, nh);
                        let ks_logit =
                            op_linear_bf16w(&h_in, &mg.ks_w, Some(&mg.ks_b), t_len, dim, nh);
                        let gloc =
                            op_linear_bf16w(&h_in, &mg.gloc_w, Some(&mg.gloc_b), t_len, dim, nh);
                        let gglb =
                            op_linear_bf16w(&h_in, &mg.gglb_w, Some(&mg.gglb_b), t_len, dim, nh);

                        op_mes_kv_forward_stateful(
                            &q_n,
                            &k_rope,
                            &v_rep,
                            &beta_logit,
                            &ks_logit,
                            &gloc,
                            &gglb,
                            &mut state.layers[il],
                            t_len,
                            nh,
                            hd,
                            pos_offset,
                        )
                    } else {
                        let Lfm3LayerState::WindowKv {
                            ref mut k_cache,
                            ref mut v_cache,
                            ref mut valid_len,
                            cap,
                            window,
                        } = state.layers[il]
                        else {
                            panic!("expected WindowKv state on layer {}", il);
                        };
                        let (o_win, _, new_len) = op_window_attn_stateful(
                            &q_n, &k_n, &v_raw, k_cache, v_cache, *valid_len, cap, t_len, nh, nkv,
                            hd, window, false,
                        );
                        *valid_len = new_len;
                        o_win
                    };

                    let gate_logit = op_linear_bf16w(&h_in, gate_proj, None, t_len, dim, nh);
                    let y_gated = op_head_sigmoid_gate(&y_attn, &gate_logit, t_len, nh, hd);
                    op_linear_bf16w(&y_gated, o_proj, None, t_len, q_dim, dim)
                }
            };

            let op_normed = op_rmsnorm(&op_raw, &lw.post_operator_norm, t_len, dim, eps);
            op_add_inplace(&mut h, &op_normed);

            let ffn_in = op_rmsnorm(&h, &lw.ffn_norm, t_len, dim, eps);
            let gate = op_linear_bf16w(&ffn_in, &lw.ffn_w1, None, t_len, dim, ffn_dim);
            let up = op_linear_bf16w(&ffn_in, &lw.ffn_w3, None, t_len, dim, ffn_dim);
            let act = op_swiglu(&gate, &up);
            let ffn_raw = op_linear_bf16w(&act, &lw.ffn_w2, None, t_len, ffn_dim, dim);
            let ffn_normed = op_rmsnorm(&ffn_raw, &lw.post_ffn_norm, t_len, dim, eps);
            op_add_inplace(&mut h, &ffn_normed);
        }

        state.seen_tokens += t_len;
        op_rmsnorm(&h, &self.embedding_norm, t_len, dim, eps)
    }

    /// Prefills an arbitrarily long token slice in bounded `PREFILL_BLOCK_TOKENS` chunks
    /// (keeping activation workspace $O(1)$ regardless of prompt length!) and returns last-token logits.
    pub fn forward_last_logits(&self, tokens: &[u32], state: &mut Lfm3ConstState) -> Vec<f32> {
        assert!(!tokens.is_empty());
        let mut cursor = 0usize;
        let mut last_h_opt: Option<DevF32> = None;
        while cursor < tokens.len() {
            let end = (cursor + PREFILL_BLOCK_TOKENS).min(tokens.len());
            let h_blk = self.forward_hidden_block(&tokens[cursor..end], state);
            if end == tokens.len() {
                last_h_opt = Some(h_blk.slice_last_row(end - cursor, self.cfg.hidden_size));
            }
            cursor = end;
        }
        let last_h = last_h_opt.expect("non-empty tokens");
        let logits_dev = op_linear_bf16w(
            &last_h,
            &self.embed_tokens,
            None,
            1,
            self.cfg.hidden_size,
            self.cfg.vocab_size,
        );
        logits_dev.to_vec()
    }

    /// Evaluates exact causal negative log-likelihood (`sum_nll`, `token_count`) over `tokens`
    /// in streaming blocks of `128` tokens so memory stays strictly bounded even at `8K..32K`.
    pub fn eval_nll_sequence(&self, tokens: &[u32], state: &mut Lfm3ConstState) -> (f64, usize) {
        if tokens.len() < 2 {
            return (0.0, 0);
        }
        let inputs = &tokens[..tokens.len() - 1];
        let targets = &tokens[1..];
        let vocab = self.cfg.vocab_size;
        let dim = self.cfg.hidden_size;
        let blk_sz = 128usize;

        let mut total_nll = 0.0f64;
        let mut count = 0usize;
        let mut cursor = 0usize;

        while cursor < inputs.len() {
            let end = (cursor + blk_sz).min(inputs.len());
            let b_len = end - cursor;
            let h_blk = self.forward_hidden_block(&inputs[cursor..end], state);
            let logits_blk =
                op_linear_bf16w(&h_blk, &self.embed_tokens, None, b_len, dim, vocab).to_vec();

            for i in 0..b_len {
                let row = &logits_blk[i * vocab..(i + 1) * vocab];
                let tgt = targets[cursor + i] as usize;
                let mut m_max = f32::NEG_INFINITY;
                for &v in row {
                    if v > m_max {
                        m_max = v;
                    }
                }
                let mut sum_exp = 0.0f64;
                for &v in row {
                    sum_exp += ((v - m_max) as f64).exp();
                }
                let log_z = (m_max as f64) + sum_exp.ln();
                total_nll += log_z - (row[tgt] as f64);
                count += 1;
            }
            cursor = end;
        }
        (total_nll, count)
    }

    fn next_rand_f32(&self) -> f32 {
        let mut g = self.rng_seed.lock().unwrap();
        let mut x = *g;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *g = x;
        let r = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((r >> 40) as u32) as f32 / ((1u32 << 24) as f32)
    }

    pub fn sample_token(
        &self,
        logits: &mut [f32],
        recent_ids: &[u32],
        params: &SamplingParams,
    ) -> u32 {
        if (params.repetition_penalty - 1.0).abs() > 1e-4 || params.presence_penalty.abs() > 1e-4 {
            let mut seen = Vec::with_capacity(recent_ids.len().min(256));
            for &id in recent_ids.iter().rev().take(256) {
                if !seen.contains(&id) {
                    seen.push(id);
                }
            }
            for id in seen {
                let idx = id as usize;
                if idx < logits.len() {
                    if logits[idx] > 0.0 {
                        logits[idx] /= params.repetition_penalty.max(1.0);
                    } else {
                        logits[idx] *= params.repetition_penalty.max(1.0);
                    }
                    logits[idx] -= params.presence_penalty;
                }
            }
        }

        if params.temperature <= 1e-5 {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            return best_i as u32;
        }

        let k = params.top_k.clamp(1, 128).min(logits.len());
        let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
        let mut min_in_top = f32::NEG_INFINITY;

        for (i, &v) in logits.iter().enumerate() {
            if top.len() < k {
                top.push((i, v));
                if top.len() == k {
                    top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    min_in_top = top[k - 1].1;
                }
            } else if v > min_in_top {
                top[k - 1] = (i, v);
                top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                min_in_top = top[k - 1].1;
            }
        }

        let inv_t = 1.0 / params.temperature;
        let max_v = top[0].1;
        let mut probs: Vec<(usize, f32)> = top
            .into_iter()
            .map(|(i, v)| (i, ((v - max_v) * inv_t).exp()))
            .collect();
        let sum_p: f32 = probs.iter().map(|x| x.1).sum();
        if sum_p <= 0.0 {
            return probs[0].0 as u32;
        }
        for p in &mut probs {
            p.1 /= sum_p;
        }

        if params.top_p < 0.9999 && params.top_p > 0.0 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for p in &probs {
                cum += p.1;
                keep += 1;
                if cum >= params.top_p {
                    break;
                }
            }
            probs.truncate(keep.max(1));
            let renorm: f32 = probs.iter().map(|x| x.1).sum();
            for p in &mut probs {
                p.1 /= renorm.max(1e-12);
            }
        }

        let u = self.next_rand_f32();
        let mut acc = 0.0f32;
        for &(idx, p) in &probs {
            acc += p;
            if u <= acc {
                return idx as u32;
            }
        }
        probs.last().map(|x| x.0 as u32).unwrap_or(0)
    }

    pub fn generate_on_state(
        &self,
        state: &mut Lfm3ConstState,
        new_prompt_ids: &[u32],
        params: &SamplingParams,
        on_token: &mut dyn FnMut(u32, &str) -> bool,
    ) -> (Vec<u32>, String, String) {
        assert!(!new_prompt_ids.is_empty());
        let mut logits = self.forward_last_logits(new_prompt_ids, state);
        let mut gen_ids: Vec<u32> = Vec::with_capacity(params.max_tokens);
        let mut history: Vec<u32> = new_prompt_ids.to_vec();
        let mut raw_text = String::new();
        let mut finish_reason = "length".to_string();
        let eos_id = self.cfg.eos_token_id;

        for step in 0..params.max_tokens {
            if step > 0 {
                let prev = *gen_ids.last().unwrap();
                logits = self.forward_last_logits(&[prev], state);
            }
            let next_id = self.sample_token(&mut logits, &history, params);
            if next_id == eos_id {
                finish_reason = "stop".to_string();
                break;
            }
            gen_ids.push(next_id);
            history.push(next_id);

            let piece = self.tokenizer.decode(&[next_id], false);
            raw_text.push_str(&piece);

            if !params.stop.is_empty()
                && params
                    .stop
                    .iter()
                    .any(|s| !s.is_empty() && raw_text.ends_with(s))
            {
                for s in &params.stop {
                    if !s.is_empty() && raw_text.ends_with(s) {
                        let new_len = raw_text.len() - s.len();
                        raw_text.truncate(new_len);
                        break;
                    }
                }
                finish_reason = "stop".to_string();
                break;
            }

            if !on_token(next_id, &piece) {
                finish_reason = "stop".to_string();
                break;
            }
        }
        (gen_ids, raw_text, finish_reason)
    }
}

impl Lfm3Backend for Lfm3Engine {
    fn model_id(&self) -> &str {
        &self.cfg.model_name
    }

    fn state_memory_mib(&self) -> f64 {
        self.cfg.const_state_budget().total_const_bytes as f64 / (1024.0 * 1024.0)
    }

    fn bank_cap(&self) -> usize {
        self.cfg.mes_bank_cap
    }

    fn loc_window(&self) -> usize {
        self.cfg.mes_loc_window
    }

    fn tokenize(&self, text: &str, add_bos: bool) -> Vec<u32> {
        self.tokenizer.encode(text, add_bos)
    }

    fn decode_tokens(&self, ids: &[u32], skip_special: bool) -> String {
        self.tokenizer.decode(ids, skip_special)
    }

    fn eos_token_id(&self) -> u32 {
        self.cfg.eos_token_id
    }

    fn generate_with_session(
        &self,
        session_key: Option<&str>,
        prompt_ids: &[u32],
        params: &SamplingParams,
        on_token: &mut dyn FnMut(u32, &str) -> bool,
    ) -> GenerationStats {
        if prompt_ids.is_empty() {
            return GenerationStats {
                finish_reason: "stop".to_string(),
                ..Default::default()
            };
        }

        // Serialize CUDA inference across concurrent HTTP worker threads because
        // `kernels/02/lfm_kernels.cu` and `kernels/00/common.cu` share global GPU scratch buffers
        // and the default CUDA stream / cuBLAS handle.
        let _infer_guard = self.infer_lock.lock().unwrap_or_else(|e| e.into_inner());

        // Reuse longest cached O(1) state prefix strictly shorter than `prompt_ids`
        // so at least 1 trailing token is evaluated to produce next-token logits.
        let cached =
            self.session_cache.lock().ok().and_then(|mut c| {
                c.lookup_prefix(session_key, &prompt_ids[..prompt_ids.len() - 1])
            });

        let (reused_prefix_tokens, mut state) = match cached {
            Some((lcp, st)) if lcp > 0 && lcp < prompt_ids.len() => (lcp, st),
            _ => (0, self.new_state()),
        };

        let delta_prompt = &prompt_ids[reused_prefix_tokens..];
        let (gen_ids, raw_output, finish_reason) =
            self.generate_on_state(&mut state, delta_prompt, params, on_token);

        // Snapshot updated O(1) state covering `prompt_ids ++ gen_ids` into SessionPrefixCache
        if self.cfg.use_mes_kv {
            let mut full_seq = Vec::with_capacity(prompt_ids.len() + gen_ids.len());
            full_seq.extend_from_slice(prompt_ids);
            full_seq.extend_from_slice(&gen_ids);
            full_seq.truncate(state.seen_tokens);
            let key = session_key
                .map(ToString::to_string)
                .unwrap_or_else(|| format!("anon_{}", full_seq.len()));
            if let Ok(mut cache) = self.session_cache.lock() {
                cache.insert(key, full_seq, state);
            }
        }

        GenerationStats {
            prompt_tokens: prompt_ids.len(),
            completion_tokens: gen_ids.len(),
            reused_prefix_tokens,
            finish_reason,
            raw_output,
        }
    }
}
