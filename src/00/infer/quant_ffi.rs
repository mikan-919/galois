#[allow(unused_imports)]
use super::*;

pub(crate) const CKPT_MAGIC: &[u8; 8] = b"GALOIS02";
pub(crate) const PREFILL_CHUNK: usize = 64;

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
        let scale = if max_abs > 1e-12 {
            max_abs / 127.0
        } else {
            1.0
        };
        let inv_scale = if max_abs > 1e-12 {
            127.0 / max_abs
        } else {
            0.0
        };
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
pub(crate) mod ffi {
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

        pub fn galois_infer_embed_bf16(
            tok_emb: *const u16,
            d_state: *const i32,
            out: *mut f32,
            dim: i32,
        );
        pub fn galois_infer_embed_bf16_batched(
            tok_emb: *const u16,
            tok_ids: *const i32,
            out: *mut f32,
            m: i32,
            dim: i32,
        );
        pub fn galois_infer_rmsnorm(
            x: *const f32,
            w: *const f32,
            out: *mut f32,
            dim: i32,
            eps: f32,
        );
        pub fn galois_infer_rmsnorm_batched(
            x: *const f32,
            w: *const f32,
            out: *mut f32,
            m: i32,
            dim: i32,
            eps: f32,
        );

        pub fn galois_infer_gemv_w4a16(
            w: *const u8,
            scales: *const f32,
            x: *const f32,
            y: *mut f32,
            n: i32,
            k: i32,
            act_mode: i32,
        );
        pub fn galois_infer_gemv_w8a16(
            w: *const i8,
            scales: *const f32,
            x: *const f32,
            y: *mut f32,
            n: i32,
            k: i32,
            act_mode: i32,
        );
        pub fn galois_infer_gemv_bf16(
            w: *const u16,
            x: *const f32,
            y: *mut f32,
            n: i32,
            k: i32,
            act_mode: i32,
        );

        pub fn galois_infer_gemm_w4a16(
            w: *const u8,
            scales: *const f32,
            x: *const f32,
            y: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            act_mode: i32,
        );
        pub fn galois_infer_gemm_w8a16(
            w: *const i8,
            scales: *const f32,
            x: *const f32,
            y: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            act_mode: i32,
        );
        pub fn galois_infer_gemm_bf16(
            w: *const u16,
            x: *const f32,
            y: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            act_mode: i32,
        );

        pub fn galois_infer_qkv_prep_and_cache(
            qkv: *const f32,
            q_norm: *const f32,
            k_norm: *const f32,
            v_res_alpha: *const f32,
            d_state: *const i32,
            v_first: *mut f32,
            q_rot_out: *mut f32,
            q_nope_out: *mut f32,
            swa_k_ring: *mut u16,
            swa_v_ring: *mut u16,
            stage_k: *mut u16,
            stage_v: *mut u16,
            layer_idx: i32,
            swa_only: i32,
            n_heads: i32,
            head_dim: i32,
            swa_win: i32,
            rope_base: f32,
        );
        pub fn galois_infer_qkv_prep_and_cache_batched(
            qkv: *const f32,
            q_norm: *const f32,
            k_norm: *const f32,
            v_res_alpha: *const f32,
            v_first: *mut f32,
            q_rot_out: *mut f32,
            q_nope_out: *mut f32,
            swa_k_ring: *mut u16,
            swa_v_ring: *mut u16,
            stage_k: *mut u16,
            stage_v: *mut u16,
            layer_idx: i32,
            swa_only: i32,
            pos_start: i32,
            m: i32,
            n_heads: i32,
            head_dim: i32,
            swa_win: i32,
            rope_base: f32,
        );

        pub fn galois_infer_attn_decode(
            q_rot: *const f32,
            q_nope: *const f32,
            swa_k: *const u16,
            swa_v: *const u16,
            bk16: *const u16,
            bv16: *const u16,
            log_bs: *const f32,
            bp: *const i32,
            cur_active: *const i32,
            gloc: *const f32,
            gglb: *const f32,
            d_state: *const i32,
            attn_out: *mut f32,
            swa_only: i32,
            n_heads: i32,
            swa_win: i32,
            bank_cap: i32,
        );
        pub fn galois_infer_attn_prefill_batched(
            q_rot: *const f32,
            q_nope: *const f32,
            swa_k: *const u16,
            swa_v: *const u16,
            bk16: *const u16,
            bv16: *const u16,
            log_bs: *const f32,
            bp: *const i32,
            cur_active: *const i32,
            gloc: *const f32,
            gglb: *const f32,
            attn_out: *mut f32,
            swa_only: i32,
            pos_start: i32,
            m: i32,
            n_heads: i32,
            swa_win: i32,
            bank_cap: i32,
        );

        pub fn galois_infer_kvmerge_flush_chunk(
            stage_k: *const u16,
            stage_v: *const u16,
            bs: *mut f32,
            bp: *mut i32,
            cur_active: *mut i32,
            bk16: *mut u16,
            bv16: *mut u16,
            log_bs: *mut f32,
            bn_inv: *mut f32,
            n_heads: i32,
            t_start: i32,
            c_len: i32,
            bank_cap: i32,
            tau: f32,
        );

        pub fn galois_infer_argmax(logits: *const f32, out_idx: *mut i32, n: i32);
    }
}

#[cfg(feature = "cuda")]
pub(crate) struct DevBuf<T> {
    pub(crate) ptr: *mut T,
    pub(crate) len: usize,
}

#[cfg(feature = "cuda")]
impl<T: Copy> DevBuf<T> {
    pub(crate) fn zeros(len: usize) -> Self {
        if len == 0 {
            return Self {
                ptr: std::ptr::null_mut(),
                len: 0,
            };
        }
        let bytes = len * std::mem::size_of::<T>();
        let ptr = unsafe { ffi::galois_infer_malloc(bytes) } as *mut T;
        assert!(!ptr.is_null(), "CUDA malloc failed for {} bytes", bytes);
        unsafe { ffi::galois_infer_memset_zero(ptr as *mut std::ffi::c_void, bytes) };
        Self { ptr, len }
    }

    pub(crate) fn from_slice(src: &[T]) -> Self {
        if src.is_empty() {
            return Self {
                ptr: std::ptr::null_mut(),
                len: 0,
            };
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
        Self {
            ptr,
            len: src.len(),
        }
    }

    pub(crate) fn zero_fill(&mut self) {
        if self.len > 0 {
            let bytes = self.len * std::mem::size_of::<T>();
            unsafe { ffi::galois_infer_memset_zero(self.ptr as *mut std::ffi::c_void, bytes) };
        }
    }

    pub(crate) fn to_vec(&self) -> Vec<T>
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

    pub(crate) fn bytes(&self) -> usize {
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
pub(crate) enum QuantWeight {
    W4A16 {
        data: DevBuf<u8>,
        scales: DevBuf<f32>,
        rows: usize,
        cols: usize,
    },
    W8A16 {
        data: DevBuf<i8>,
        scales: DevBuf<f32>,
        rows: usize,
        cols: usize,
    },
    Bf16 {
        data: DevBuf<u16>,
        rows: usize,
        cols: usize,
    },
}

#[cfg(feature = "cuda")]
impl QuantWeight {
    pub(crate) fn from_f32(w: &[f32], rows: usize, cols: usize, mode: QuantMode) -> Self {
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
                QuantWeight::Bf16 {
                    data: DevBuf::from_slice(&b),
                    rows,
                    cols,
                }
            }
        }
    }

    pub(crate) fn gemv(&self, x: *const f32, y: *mut f32, act_mode: i32) {
        unsafe {
            match self {
                QuantWeight::W4A16 {
                    data,
                    scales,
                    rows,
                    cols,
                } => {
                    ffi::galois_infer_gemv_w4a16(
                        data.ptr,
                        scales.ptr,
                        x,
                        y,
                        *rows as i32,
                        *cols as i32,
                        act_mode,
                    );
                }
                QuantWeight::W8A16 {
                    data,
                    scales,
                    rows,
                    cols,
                } => {
                    ffi::galois_infer_gemv_w8a16(
                        data.ptr,
                        scales.ptr,
                        x,
                        y,
                        *rows as i32,
                        *cols as i32,
                        act_mode,
                    );
                }
                QuantWeight::Bf16 { data, rows, cols } => {
                    ffi::galois_infer_gemv_bf16(
                        data.ptr,
                        x,
                        y,
                        *rows as i32,
                        *cols as i32,
                        act_mode,
                    );
                }
            }
        }
    }

    pub(crate) fn gemm(&self, x: *const f32, y: *mut f32, m: usize, act_mode: i32) {
        unsafe {
            match self {
                QuantWeight::W4A16 {
                    data,
                    scales,
                    rows,
                    cols,
                } => {
                    ffi::galois_infer_gemm_w4a16(
                        data.ptr,
                        scales.ptr,
                        x,
                        y,
                        m as i32,
                        *rows as i32,
                        *cols as i32,
                        act_mode,
                    );
                }
                QuantWeight::W8A16 {
                    data,
                    scales,
                    rows,
                    cols,
                } => {
                    ffi::galois_infer_gemm_w8a16(
                        data.ptr,
                        scales.ptr,
                        x,
                        y,
                        m as i32,
                        *rows as i32,
                        *cols as i32,
                        act_mode,
                    );
                }
                QuantWeight::Bf16 { data, rows, cols } => {
                    ffi::galois_infer_gemm_bf16(
                        data.ptr,
                        x,
                        y,
                        m as i32,
                        *rows as i32,
                        *cols as i32,
                        act_mode,
                    );
                }
            }
        }
    }

    pub(crate) fn bytes(&self) -> usize {
        match self {
            QuantWeight::W4A16 { data, scales, .. } => data.bytes() + scales.bytes(),
            QuantWeight::W8A16 { data, scales, .. } => data.bytes() + scales.bytes(),
            QuantWeight::Bf16 { data, .. } => data.bytes(),
        }
    }
}
