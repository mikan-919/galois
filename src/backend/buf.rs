#[cfg(feature = "cuda")]
use super::ffi;

/// Device-resident contiguous f32 buffer (`Vec<f32>` on CPU, pooled RAII CUDA buffer on GPU).
pub struct Buf {
    #[cfg(not(feature = "cuda"))]
    pub data: Vec<f32>,
    #[cfg(feature = "cuda")]
    pub(super) ptr: *mut f32,
    pub(super) len: usize,
}

#[cfg(feature = "cuda")]
impl Drop for Buf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ffi::galois_cuda_free(self.ptr as *mut std::ffi::c_void) };
        }
    }
}

impl Buf {
    /// Allocate uninitialized device memory (zero cudaMemset overhead for overwritten outputs;
    /// zero-allocation null sentinel when `len == 0`).
    pub fn uninit(len: usize) -> Self {
        #[cfg(not(feature = "cuda"))]
        {
            Self {
                data: vec![0.0; len],
                len,
            }
        }
        #[cfg(feature = "cuda")]
        {
            if len == 0 {
                return Self {
                    ptr: std::ptr::null_mut(),
                    len: 0,
                };
            }
            let bytes = len * std::mem::size_of::<f32>();
            let ptr = unsafe { ffi::galois_cuda_malloc(bytes) as *mut f32 };
            Self { ptr, len }
        }
    }

    pub fn zeros(len: usize) -> Self {
        #[cfg(not(feature = "cuda"))]
        {
            Self {
                data: vec![0.0; len],
                len,
            }
        }
        #[cfg(feature = "cuda")]
        {
            if len == 0 {
                return Self {
                    ptr: std::ptr::null_mut(),
                    len: 0,
                };
            }
            let bytes = len * std::mem::size_of::<f32>();
            let ptr = unsafe {
                let p = ffi::galois_cuda_malloc(bytes);
                ffi::galois_cuda_memset_zero(p, bytes);
                p as *mut f32
            };
            Self { ptr, len }
        }
    }

    /// Ensures persistent scratch buffer holds at least `min_len` elements without zeroing.
    pub fn ensure_uninit(&mut self, min_len: usize) {
        #[cfg(not(feature = "cuda"))]
        {
            self.data.resize(min_len, 0.0);
            self.len = min_len;
        }
        #[cfg(feature = "cuda")]
        {
            if self.len < min_len {
                *self = Self::uninit(min_len);
            }
        }
    }

    /// Ensures persistent scratch buffer holds at least `count` elements and zeros the active `[0..count]` prefix.
    pub fn ensure_zero_prefix(&mut self, count: usize) {
        #[cfg(not(feature = "cuda"))]
        {
            self.data.clear();
            self.data.resize(count, 0.0);
            self.len = count;
        }
        #[cfg(feature = "cuda")]
        {
            if self.len < count {
                *self = Self::zeros(count);
            } else if count > 0 {
                unsafe {
                    ffi::galois_cuda_memset_zero(
                        self.ptr as *mut std::ffi::c_void,
                        count * std::mem::size_of::<f32>(),
                    );
                }
            }
        }
    }

    pub fn from_slice(src: &[f32]) -> Self {
        #[cfg(not(feature = "cuda"))]
        {
            Self {
                data: src.to_vec(),
                len: src.len(),
            }
        }
        #[cfg(feature = "cuda")]
        {
            let b = Self::uninit(src.len());
            if !src.is_empty() {
                unsafe {
                    ffi::galois_cuda_h2d(
                        b.ptr as *mut std::ffi::c_void,
                        src.as_ptr() as *const std::ffi::c_void,
                        src.len() * std::mem::size_of::<f32>(),
                    );
                }
            }
            b
        }
    }

    pub fn to_vec(&self) -> Vec<f32> {
        #[cfg(not(feature = "cuda"))]
        {
            self.data.clone()
        }
        #[cfg(feature = "cuda")]
        {
            let mut out = vec![0.0f32; self.len];
            if self.len > 0 {
                unsafe {
                    ffi::galois_cuda_d2h(
                        out.as_mut_ptr() as *mut std::ffi::c_void,
                        self.ptr as *const std::ffi::c_void,
                        self.len * std::mem::size_of::<f32>(),
                    );
                }
            }
            out
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn zero_fill(&mut self) {
        #[cfg(not(feature = "cuda"))]
        {
            self.data.fill(0.0);
        }
        #[cfg(feature = "cuda")]
        {
            if self.len > 0 {
                unsafe {
                    ffi::galois_cuda_memset_zero(self.ptr as *mut std::ffi::c_void, self.len * 4)
                };
            }
        }
    }

    pub fn copy_range_from(&mut self, dst_off: usize, src: &Buf, src_off: usize, count: usize) {
        if count == 0 {
            return;
        }
        #[cfg(not(feature = "cuda"))]
        {
            self.data[dst_off..dst_off + count]
                .copy_from_slice(&src.data[src_off..src_off + count]);
        }
        #[cfg(feature = "cuda")]
        unsafe {
            ffi::galois_cuda_d2d(
                self.ptr.add(dst_off) as *mut std::ffi::c_void,
                src.ptr.add(src_off) as *const std::ffi::c_void,
                count * std::mem::size_of::<f32>(),
            );
        }
    }

    pub fn copy_range_within(&mut self, dst_off: usize, src_off: usize, count: usize) {
        if count == 0 || dst_off == src_off {
            return;
        }
        #[cfg(not(feature = "cuda"))]
        {
            self.data.copy_within(src_off..src_off + count, dst_off);
        }
        #[cfg(feature = "cuda")]
        {
            let mut tmp = Buf::uninit(count);
            tmp.copy_range_from(0, self, src_off, count);
            self.copy_range_from(dst_off, &tmp, 0, count);
        }
    }

    pub fn as_ptr(&self) -> *const f32 {
        #[cfg(feature = "cuda")]
        {
            self.ptr
        }
        #[cfg(not(feature = "cuda"))]
        {
            self.data.as_ptr()
        }
    }

    pub fn as_mut_ptr(&mut self) -> *mut f32 {
        #[cfg(feature = "cuda")]
        {
            self.ptr
        }
        #[cfg(not(feature = "cuda"))]
        {
            self.data.as_mut_ptr()
        }
    }
}

pub fn backend_name() -> &'static str {
    #[cfg(feature = "cuda")]
    {
        "CUDA v6 (SMEM-Softmax C=512 BF16 SDPA + Zero-Div Bwd + Fast SFU)"
    }
    #[cfg(not(feature = "cuda"))]
    {
        "CPU (pure Rust reference)"
    }
}

pub fn sync() {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_sync();
    }
}

pub fn loss_reset() {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_loss_reset();
    }
}

#[allow(dead_code)]
pub fn loss_read() -> f32 {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_loss_read()
    }
    #[cfg(not(feature = "cuda"))]
    {
        0.0
    }
}

pub fn set_tf32(enabled: bool) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_set_tf32(if enabled { 1 } else { 0 });
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = enabled;
    }
}

pub fn clear_pool() {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_pool_clear();
    }
}
