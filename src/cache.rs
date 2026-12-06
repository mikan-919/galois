//! Static KV Cache (Full & Sliding-Window Ring) and Recursive Lifting Stage Cache.

use crate::backend::Buf;

pub struct StaticKVCache {
    pub k: Buf, // [buf_len, dim]
    pub v: Buf, // [buf_len, dim]
    pub dim: usize,
    pub buf_len: usize,
    pub window_size: Option<usize>,
    pub total_pos: usize,
    pub valid_len: usize,
}

impl StaticKVCache {
    pub fn new(max_len: usize, dim: usize, window_size: Option<usize>) -> Self {
        let buf_len = match window_size {
            Some(w) => max_len.min(w),
            None => max_len,
        };
        Self {
            k: Buf::zeros(buf_len * dim),
            v: Buf::zeros(buf_len * dim),
            dim,
            buf_len,
            window_size,
            total_pos: 0,
            valid_len: 0,
        }
    }

    /// Appends `seq_len` new tokens (k_new, v_new: [seq_len, dim]) and returns
    /// `(valid_len, k_start_logical)` for the cached window.
    pub fn update(&mut self, k_new: &Buf, v_new: &Buf, seq_len: usize) -> (usize, usize) {
        let d = self.dim;
        if self.window_size.is_none() {
            let dst_off = self.total_pos * d;
            self.k.copy_range_from(dst_off, k_new, 0, seq_len * d);
            self.v.copy_range_from(dst_off, v_new, 0, seq_len * d);
            self.total_pos += seq_len;
            self.valid_len = self.total_pos;
            return (self.valid_len, 0);
        }

        let w = self.buf_len;
        if seq_len >= w {
            let src_off = (seq_len - w) * d;
            self.k.copy_range_from(0, k_new, src_off, w * d);
            self.v.copy_range_from(0, v_new, src_off, w * d);
            self.valid_len = w;
        } else if self.valid_len + seq_len <= w {
            let dst_off = self.valid_len * d;
            self.k.copy_range_from(dst_off, k_new, 0, seq_len * d);
            self.v.copy_range_from(dst_off, v_new, 0, seq_len * d);
            self.valid_len += seq_len;
        } else {
            let keep = w - seq_len;
            if keep > 0 {
                let src_off = (self.valid_len - keep) * d;
                self.k.copy_range_within(0, src_off, keep * d);
                self.v.copy_range_within(0, src_off, keep * d);
            }
            self.k.copy_range_from(keep * d, k_new, 0, seq_len * d);
            self.v.copy_range_from(keep * d, v_new, 0, seq_len * d);
            self.valid_len = w;
        }

        self.total_pos += seq_len;
        let k_start_logical = self.total_pos - self.valid_len;
        (self.valid_len, k_start_logical)
    }

    pub fn active_bytes(&self) -> usize {
        2 * self.valid_len * self.dim * std::mem::size_of::<f32>()
    }
}

pub struct LiftingStageCache {
    pub conv_buf: Buf,     // [4, dim]
    pub pending_even: Buf, // [dim]
    pub last_delta_c: Buf, // [dim]
    pub coarse_kvs: Vec<StaticKVCache>,
    pub sub_cache: Option<Box<LiftingStageCache>>,
    pub step: usize,
}

impl LiftingStageCache {
    pub fn active_bytes(&self) -> usize {
        let mut total = (self.conv_buf.len() + self.pending_even.len() + self.last_delta_c.len())
            * std::mem::size_of::<f32>();
        for kv in &self.coarse_kvs {
            total += kv.active_bytes();
        }
        if let Some(sub) = &self.sub_cache {
            total += sub.active_bytes();
        }
        total
    }
}
