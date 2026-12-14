use super::buf::Buf;
#[cfg(feature = "cuda")]
use super::ffi;

// =============================================================================
// Core Tensor Operations (CPU Reference & CUDA Kernel Dispatch)
// =============================================================================

pub fn linear(x: &Buf, w: &Buf, m: usize, k: usize, n: usize) -> Buf {
    let mut out = Buf::uninit(m * n);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_linear_f32(x.as_ptr(), w.as_ptr(), out.as_mut_ptr(), m as i32, k as i32, n as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for i in 0..m {
            let xr = &x.data[i * k..(i + 1) * k];
            let orow = &mut out.data[i * n..(i + 1) * n];
            for j in 0..n {
                let wr = &w.data[j * k..(j + 1) * k];
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += xr[p] * wr[p];
                }
                orow[j] = acc;
            }
        }
    }
    out
}

pub fn rmsnorm(x: &Buf, w: &Buf, rows: usize, dim: usize, eps: f32) -> Buf {
    let mut out = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_rmsnorm_f32(x.as_ptr(), w.as_ptr(), out.as_mut_ptr(), rows as i32, dim as i32, eps);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            let xr = &x.data[r * dim..(r + 1) * dim];
            let orow = &mut out.data[r * dim..(r + 1) * dim];
            let mut sq = 0.0f32;
            for &v in xr {
                sq += v * v;
            }
            let inv = 1.0 / (sq / (dim as f32) + eps).sqrt();
            for c in 0..dim {
                orow[c] = xr[c] * inv * w.data[c];
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn rope_qk_inplace_batched(q: &mut Buf, k: &mut Buf, batch: usize, seq_len: usize, n_heads: usize, head_dim: usize, offset: usize, rope_base: f32) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_rope_qk_batched_f32(
            q.as_mut_ptr(), k.as_mut_ptr(), batch as i32, seq_len as i32, n_heads as i32, head_dim as i32, offset as i32, rope_base,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        rope_inplace_batched(q, batch, seq_len, n_heads, head_dim, offset, rope_base);
        rope_inplace_batched(k, batch, seq_len, n_heads, head_dim, offset, rope_base);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn rope_qk_backward_inplace_batched(dq: &mut Buf, dk: &mut Buf, batch: usize, seq_len: usize, n_heads: usize, head_dim: usize, offset: usize, rope_base: f32) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_rope_qk_bwd_batched_f32(
            dq.as_mut_ptr(), dk.as_mut_ptr(), batch as i32, seq_len as i32, n_heads as i32, head_dim as i32, offset as i32, rope_base,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        rope_backward_inplace_batched(dq, batch, seq_len, n_heads, head_dim, offset, rope_base);
        rope_backward_inplace_batched(dk, batch, seq_len, n_heads, head_dim, offset, rope_base);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn rope_qk_yarn_inplace_batched(
    q: &mut Buf, k: &mut Buf, batch: usize, seq_len: usize, n_heads: usize, head_dim: usize,
    offset: usize, rope_base: f32, scale: f32, orig_max_pos: usize,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_rope_qk_yarn_batched_f32(
            q.as_mut_ptr(), k.as_mut_ptr(), batch as i32, seq_len as i32, n_heads as i32, head_dim as i32,
            offset as i32, rope_base, scale, orig_max_pos as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let half = head_dim / 2;
        for b in 0..batch {
            for t in 0..seq_len {
                for h in 0..n_heads {
                    let base = ((b * seq_len + t) * n_heads + h) * head_dim;
                    for p in 0..half {
                        let mut inv_freq = rope_base.powf(-2.0 * (p as f32) / (head_dim as f32));
                        let mut m_scale = 1.0f32;
                        if scale > 1.0001 {
                            let rot = (orig_max_pos as f32 * inv_freq) / (2.0 * std::f32::consts::PI);
                            let gamma = ((rot - 1.0) / 31.0).clamp(0.0, 1.0);
                            inv_freq = (1.0 - gamma) * (inv_freq / scale) + gamma * inv_freq;
                            m_scale = 0.1 * scale.ln() + 1.0;
                        }
                        let ang = ((offset + t) as f32) * inv_freq;
                        let (sn, cs) = ang.sin_cos();
                        let (sn, cs) = (sn * m_scale, cs * m_scale);
                        let q0 = q.data[base + 2 * p];
                        let q1 = q.data[base + 2 * p + 1];
                        q.data[base + 2 * p] = q0 * cs - q1 * sn;
                        q.data[base + 2 * p + 1] = q0 * sn + q1 * cs;
                        let k0 = k.data[base + 2 * p];
                        let k1 = k.data[base + 2 * p + 1];
                        k.data[base + 2 * p] = k0 * cs - k1 * sn;
                        k.data[base + 2 * p + 1] = k0 * sn + k1 * cs;
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn rope_qk_yarn_backward_inplace_batched(
    dq: &mut Buf, dk: &mut Buf, batch: usize, seq_len: usize, n_heads: usize, head_dim: usize,
    offset: usize, rope_base: f32, scale: f32, orig_max_pos: usize,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_rope_qk_yarn_bwd_batched_f32(
            dq.as_mut_ptr(), dk.as_mut_ptr(), batch as i32, seq_len as i32, n_heads as i32, head_dim as i32,
            offset as i32, rope_base, scale, orig_max_pos as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let half = head_dim / 2;
        for b in 0..batch {
            for t in 0..seq_len {
                for h in 0..n_heads {
                    let base = ((b * seq_len + t) * n_heads + h) * head_dim;
                    for p in 0..half {
                        let mut inv_freq = rope_base.powf(-2.0 * (p as f32) / (head_dim as f32));
                        let mut m_scale = 1.0f32;
                        if scale > 1.0001 {
                            let rot = (orig_max_pos as f32 * inv_freq) / (2.0 * std::f32::consts::PI);
                            let gamma = ((rot - 1.0) / 31.0).clamp(0.0, 1.0);
                            inv_freq = (1.0 - gamma) * (inv_freq / scale) + gamma * inv_freq;
                            m_scale = 0.1 * scale.ln() + 1.0;
                        }
                        let ang = ((offset + t) as f32) * inv_freq;
                        let (sn, cs) = ang.sin_cos();
                        let (sn, cs) = (sn * m_scale, cs * m_scale);
                        let q0 = dq.data[base + 2 * p];
                        let q1 = dq.data[base + 2 * p + 1];
                        dq.data[base + 2 * p] = q0 * cs + q1 * sn;
                        dq.data[base + 2 * p + 1] = -q0 * sn + q1 * cs;
                        let k0 = dk.data[base + 2 * p];
                        let k1 = dk.data[base + 2 * p + 1];
                        dk.data[base + 2 * p] = k0 * cs + k1 * sn;
                        dk.data[base + 2 * p + 1] = -k0 * sn + k1 * cs;
                    }
                }
            }
        }
    }
}

pub fn rope_inplace_batched(x: &mut Buf, batch: usize, seq_len: usize, n_heads: usize, head_dim: usize, offset: usize, rope_base: f32) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_rope_batched_f32(
            x.as_mut_ptr(), batch as i32, seq_len as i32, n_heads as i32, head_dim as i32, offset as i32, rope_base,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let half = head_dim / 2;
        for b in 0..batch {
            for t in 0..seq_len {
                for h in 0..n_heads {
                    let base = ((b * seq_len + t) * n_heads + h) * head_dim;
                    for p in 0..half {
                        let inv_freq = rope_base.powf(-2.0 * (p as f32) / (head_dim as f32));
                        let ang = ((offset + t) as f32) * inv_freq;
                        let (sn, cs) = ang.sin_cos();
                        let x0 = x.data[base + 2 * p];
                        let x1 = x.data[base + 2 * p + 1];
                        x.data[base + 2 * p] = x0 * cs - x1 * sn;
                        x.data[base + 2 * p + 1] = x0 * sn + x1 * cs;
                    }
                }
            }
        }
    }
}

pub fn rope_inplace(x: &mut Buf, seq_len: usize, n_heads: usize, head_dim: usize, offset: usize, rope_base: f32) {
    rope_inplace_batched(x, 1, seq_len, n_heads, head_dim, offset, rope_base);
}

pub fn swiglu(ab: &Buf, rows: usize, hidden: usize) -> Buf {
    let mut out = Buf::uninit(rows * hidden);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_swiglu_f32(ab.as_ptr(), out.as_mut_ptr(), rows as i32, hidden as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            let base = r * 2 * hidden;
            for c in 0..hidden {
                let a = ab.data[base + c];
                let b = ab.data[base + hidden + c];
                let silu = a / (1.0 + (-a).exp());
                out.data[r * hidden + c] = silu * b;
            }
        }
    }
    out
}

pub fn qkv_split(qkv: &Buf, rows: usize, dim: usize) -> (Buf, Buf, Buf) {
    let mut q = Buf::uninit(rows * dim);
    let mut k = Buf::uninit(rows * dim);
    let mut v = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_qkv_split_f32(qkv.as_ptr(), q.as_mut_ptr(), k.as_mut_ptr(), v.as_mut_ptr(), rows as i32, dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for t in 0..rows {
            let base = t * 3 * dim;
            q.data[t * dim..(t + 1) * dim].copy_from_slice(&qkv.data[base..base + dim]);
            k.data[t * dim..(t + 1) * dim].copy_from_slice(&qkv.data[base + dim..base + 2 * dim]);
            v.data[t * dim..(t + 1) * dim].copy_from_slice(&qkv.data[base + 2 * dim..base + 3 * dim]);
        }
    }
    (q, k, v)
}

pub fn online_sdpa(
    q: &Buf, k: &Buf, v: &Buf,
    lq: usize, lk: usize, n_heads: usize, head_dim: usize,
    q_offset: usize, k_start_logical: usize, window_size: Option<usize>,
) -> Buf {
    let mut out = Buf::uninit(lq * n_heads * head_dim);
    let win = window_size.map(|w| w as i32).unwrap_or(0);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_online_sdpa_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), out.as_mut_ptr(),
            lq as i32, lk as i32, n_heads as i32, head_dim as i32,
            q_offset as i32, k_start_logical as i32, win,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let scale = 1.0 / (head_dim as f32).sqrt();
        for qi in 0..lq {
            let q_log = (q_offset + qi) as isize;
            let j_lo_log = if win > 0 { (q_log - win as isize + 1).max(0) } else { 0 };
            let j_start = (j_lo_log - k_start_logical as isize).max(0) as usize;
            let j_end_signed = (q_log - k_start_logical as isize).min(lk as isize - 1);
            if j_end_signed < j_start as isize {
                continue;
            }
            let j_end = j_end_signed as usize;
            for h in 0..n_heads {
                let qbase = (qi * n_heads + h) * head_dim;
                let mut m = -1e30f32;
                let mut l = 0.0f32;
                let mut acc = vec![0.0f32; head_dim];
                for j in j_start..=j_end {
                    let kbase = (j * n_heads + h) * head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q.data[qbase + d] * k.data[kbase + d];
                    }
                    let score = dot * scale;
                    let m_new = m.max(score);
                    let alpha = (m - m_new).exp();
                    let p = (score - m_new).exp();
                    l = l * alpha + p;
                    for d in 0..head_dim {
                        acc[d] = acc[d] * alpha + p * v.data[kbase + d];
                    }
                    m = m_new;
                }
                if l > 0.0 {
                    for d in 0..head_dim {
                        out.data[qbase + d] = acc[d] / l;
                    }
                }
            }
        }
    }
    out
}

pub fn causal_conv5_prefill_batched(x: &Buf, w: &Buf, scale: &Buf, mut conv_buf: Option<&mut Buf>, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(batch * seq_len * dim);
    if let Some(cb) = conv_buf.as_mut() {
        cb.zero_fill();
    }
    #[cfg(feature = "cuda")]
    unsafe {
        let cb_ptr = conv_buf.map(|b| b.as_mut_ptr()).unwrap_or(std::ptr::null_mut());
        ffi::galois_cuda_conv5_prefill_batched_f32(
            x.as_ptr(), w.as_ptr(), scale.as_ptr(), out.as_mut_ptr(), cb_ptr,
            batch as i32, seq_len as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for b in 0..batch {
            let b_off = b * seq_len * dim;
            for t in 0..seq_len {
                for d in 0..dim {
                    let mut sum = 0.0f32;
                    for k in 0..5usize {
                        let src_t = t as isize - (4 - k as isize);
                        if src_t >= 0 {
                            sum += x.data[b_off + (src_t as usize) * dim + d] * w.data[d * 5 + k];
                        }
                    }
                    out.data[b_off + t * dim + d] = x.data[b_off + t * dim + d] + scale.data[d] * sum;
                }
            }
        }
        if let Some(cb) = conv_buf {
            let start = seq_len.saturating_sub(4);
            let count = seq_len - start;
            let dst_off = (4 - count) * dim;
            cb.data[dst_off..dst_off + count * dim].copy_from_slice(&x.data[start * dim..seq_len * dim]);
        }
    }
    out
}

pub fn causal_conv5_prefill(x: &Buf, w: &Buf, scale: &Buf, conv_buf: Option<&mut Buf>, seq_len: usize, dim: usize) -> Buf {
    causal_conv5_prefill_batched(x, w, scale, conv_buf, 1, seq_len, dim)
}

pub fn causal_conv5_step(x_t: &Buf, w: &Buf, scale: &Buf, conv_buf: &mut Buf, dim: usize) -> Buf {
    let mut out = Buf::uninit(dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_conv5_step_f32(x_t.as_ptr(), w.as_ptr(), scale.as_ptr(), conv_buf.as_mut_ptr(), out.as_mut_ptr(), dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for d in 0..dim {
            let b0 = conv_buf.data[0 * dim + d];
            let b1 = conv_buf.data[1 * dim + d];
            let b2 = conv_buf.data[2 * dim + d];
            let b3 = conv_buf.data[3 * dim + d];
            let xt = x_t.data[d];
            let sum = b0 * w.data[d * 5] + b1 * w.data[d * 5 + 1] + b2 * w.data[d * 5 + 2] + b3 * w.data[d * 5 + 3] + xt * w.data[d * 5 + 4];
            out.data[d] = xt + scale.data[d] * sum;
            conv_buf.data[0 * dim + d] = b1;
            conv_buf.data[1 * dim + d] = b2;
            conv_buf.data[2 * dim + d] = b3;
            conv_buf.data[3 * dim + d] = xt;
        }
    }
    out
}

pub fn split_even_odd_batched(x: &Buf, batch: usize, seq_len: usize, n_pairs: usize, dim: usize) -> (Buf, Buf) {
    let mut xe = Buf::uninit(batch * n_pairs * dim);
    let mut xo = Buf::uninit(batch * n_pairs * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_split_even_odd_batched_f32(x.as_ptr(), xe.as_mut_ptr(), xo.as_mut_ptr(), batch as i32, seq_len as i32, n_pairs as i32, dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for b in 0..batch {
            let bx = b * seq_len * dim;
            let bp = b * n_pairs * dim;
            for k in 0..n_pairs {
                xe.data[bp + k * dim..bp + (k + 1) * dim].copy_from_slice(&x.data[bx + (2 * k) * dim..bx + (2 * k + 1) * dim]);
                xo.data[bp + k * dim..bp + (k + 1) * dim].copy_from_slice(&x.data[bx + (2 * k + 1) * dim..bx + (2 * k + 2) * dim]);
            }
        }
    }
    (xe, xo)
}

pub fn split_even_odd(x: &Buf, n_pairs: usize, dim: usize) -> (Buf, Buf) {
    split_even_odd_batched(x, 1, 2 * n_pairs, n_pairs, dim)
}

pub fn interleave_lifting_batched(
    x_even: &Buf, x_odd_out: &Buf, delta_c: &Buf,
    even_gate: &Buf, even_bias: &Buf, odd_bias: &Buf,
    batch: usize, seq_len: usize, n_pairs: usize, dim: usize,
) -> Buf {
    let mut out = Buf::uninit(batch * seq_len * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_interleave_lifting_batched_f32(
            x_even.as_ptr(), x_odd_out.as_ptr(), delta_c.as_ptr(),
            even_gate.as_ptr(), even_bias.as_ptr(), odd_bias.as_ptr(),
            out.as_mut_ptr(), batch as i32, seq_len as i32, n_pairs as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for b in 0..batch {
            let bo = b * seq_len * dim;
            let bp = b * n_pairs * dim;
            for k in 0..n_pairs {
                for d in 0..dim {
                    let dc_prev = if k > 0 { delta_c.data[bp + (k - 1) * dim + d] } else { 0.0 };
                    out.data[bo + (2 * k) * dim + d] = x_even.data[bp + k * dim + d] + even_gate.data[d] * dc_prev + even_bias.data[d];
                    out.data[bo + (2 * k + 1) * dim + d] = x_odd_out.data[bp + k * dim + d] + odd_bias.data[d];
                }
            }
        }
    }
    out
}

pub fn interleave_lifting(
    x_even: &Buf, x_odd_out: &Buf, delta_c: &Buf,
    even_gate: &Buf, even_bias: &Buf, odd_bias: &Buf,
    n_pairs: usize, dim: usize,
) -> Buf {
    interleave_lifting_batched(x_even, x_odd_out, delta_c, even_gate, even_bias, odd_bias, 1, 2 * n_pairs, n_pairs, dim)
}

pub fn axpy(a: &Buf, b: &Buf, alpha: f32) -> Buf {
    let n = a.len();
    let mut out = Buf::uninit(n);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_axpy_f32(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), alpha, n);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for i in 0..n {
            out.data[i] = a.data[i] + alpha * b.data[i];
        }
    }
    out
}

pub fn scaled_diff(a: &Buf, b: &Buf, scale: &Buf, rows: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_scaled_diff_f32(a.as_ptr(), b.as_ptr(), scale.as_ptr(), out.as_mut_ptr(), rows as i32, dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            for d in 0..dim {
                let idx = r * dim + d;
                out.data[idx] = (a.data[idx] - b.data[idx]) * scale.data[d];
            }
        }
    }
    out
}

pub fn even_inject(x: &Buf, dc: &Buf, gate: &Buf, bias: &Buf, dim: usize) -> Buf {
    let mut out = Buf::uninit(dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_even_inject_f32(x.as_ptr(), dc.as_ptr(), gate.as_ptr(), bias.as_ptr(), out.as_mut_ptr(), dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for d in 0..dim {
            out.data[d] = x.data[d] + gate.data[d] * dc.data[d] + bias.data[d];
        }
    }
    out
}

pub fn add_bias(x: &Buf, bias: &Buf, dim: usize) -> Buf {
    let mut out = Buf::uninit(dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_add_bias_f32(x.as_ptr(), bias.as_ptr(), out.as_mut_ptr(), dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for d in 0..dim {
            out.data[d] = x.data[d] + bias.data[d];
        }
    }
    out
}

pub fn silu_inplace(x: &mut Buf) {
    #[cfg(not(feature = "cuda"))]
    {
        for v in &mut x.data {
            *v = *v / (1.0 + (-*v).exp());
        }
    }
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_silu_inplace_f32(x.as_mut_ptr(), x.len());
    }
}

/// Fused GPU gather kernel (1 kernel launch instead of L separate cudaMemcpy calls!).
pub fn embed_lookup(table: &Buf, tokens: &[usize], dim: usize) -> Buf {
    let mut out = Buf::uninit(tokens.len() * dim);
    #[cfg(feature = "cuda")]
    {
        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        unsafe {
            ffi::galois_cuda_embed_fwd_f32(table.as_ptr(), tok_i32.as_ptr(), out.as_mut_ptr(), tokens.len() as i32, dim as i32);
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        for (i, &tok) in tokens.iter().enumerate() {
            out.data[i * dim..(i + 1) * dim].copy_from_slice(&table.data[tok * dim..(tok + 1) * dim]);
        }
    }
    out
}

// =============================================================================
// Backward, Chunked In-Place LM-Head+CE, and AdamW Operations
// =============================================================================

pub fn linear_backward(dy: &Buf, x: &Buf, w: &Buf, dw: &mut Buf, m: usize, k: usize, n: usize) -> Buf {
    let mut dx = Buf::uninit(m * k);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_linear_bwd_f32(dy.as_ptr(), x.as_ptr(), w.as_ptr(), dx.as_mut_ptr(), dw.as_mut_ptr(), m as i32, k as i32, n as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for i in 0..m {
            let dyr = &dy.data[i * n..(i + 1) * n];
            let xr = &x.data[i * k..(i + 1) * k];
            let dxr = &mut dx.data[i * k..(i + 1) * k];
            for j in 0..n {
                let g = dyr[j];
                let wr = &w.data[j * k..(j + 1) * k];
                let dwr = &mut dw.data[j * k..(j + 1) * k];
                for p in 0..k {
                    dxr[p] += g * wr[p];
                    dwr[p] += g * xr[p];
                }
            }
        }
    }
    dx
}

/// Chunked in-place LM-Head + Cross-Entropy + Backward with single-cast cached w_emb.
/// Accumulates `loss * loss_scale` asynchronously on GPU without stalling the pipeline!
pub fn lm_head_cross_entropy_backward_weighted(
    h_f: &Buf,
    w_emb: &Buf,
    targets: &[usize],
    g_emb: &mut Buf,
    total_rows: usize,
    dim: usize,
    vocab: usize,
    loss_scale: f32,
    grad_mult: f32,
) -> (f32, Buf) {
    let mut dh_f = Buf::uninit(total_rows * dim);

    #[cfg(feature = "cuda")]
    {
        let tgt_i32: Vec<i32> = targets.iter().map(|&t| t as i32).collect();
        unsafe {
            ffi::galois_cuda_lm_head_ce_bwd_f32(
                h_f.as_ptr(),
                w_emb.as_ptr(),
                tgt_i32.as_ptr(),
                dh_f.as_mut_ptr(),
                g_emb.as_mut_ptr(),
                total_rows as i32,
                dim as i32,
                vocab as i32,
                loss_scale,
                grad_mult,
            );
        }
        (0.0, dh_f)
    }

    #[cfg(not(feature = "cuda"))]
    {
        let chunk_rows = 1024usize.min(total_rows).max(1);
        let inv_total = 1.0f32 / (total_rows as f32);
        let grad_scale = grad_mult * inv_total;
        let mut loss_sum = 0.0f32;
        let mut logits_chunk = vec![0.0f32; chunk_rows * vocab];
        let mut start = 0usize;
        while start < total_rows {
            let cur = chunk_rows.min(total_rows - start);
            for i in 0..cur {
                let xr = &h_f.data[(start + i) * dim..(start + i + 1) * dim];
                let orow = &mut logits_chunk[i * vocab..(i + 1) * vocab];
                for j in 0..vocab {
                    let wr = &w_emb.data[j * dim..(j + 1) * dim];
                    let mut acc = 0.0f32;
                    for p in 0..dim {
                        acc += xr[p] * wr[p];
                    }
                    orow[j] = acc;
                }
                let tgt = targets[start + i];
                let mut mx = f32::NEG_INFINITY;
                for &v in orow.iter() {
                    mx = mx.max(v);
                }
                let tgt_val = orow[tgt];
                let mut sm = 0.0f32;
                for v in 0..vocab {
                    let e = (orow[v] - mx).exp();
                    orow[v] = e;
                    sm += e;
                }
                loss_sum += (mx + sm.ln() - tgt_val) * inv_total * loss_scale;
                let inv_sm = 1.0 / sm;
                for v in 0..vocab {
                    orow[v] = (orow[v] * inv_sm - if v == tgt { 1.0 } else { 0.0 }) * grad_scale;
                }
                let dxr = &mut dh_f.data[(start + i) * dim..(start + i + 1) * dim];
                for j in 0..vocab {
                    let g = orow[j];
                    let wr = &w_emb.data[j * dim..(j + 1) * dim];
                    let dwr = &mut g_emb.data[j * dim..(j + 1) * dim];
                    for p in 0..dim {
                        dxr[p] += g * wr[p];
                        dwr[p] += g * xr[p];
                    }
                }
            }
            start += cur;
        }
        (loss_sum, dh_f)
    }
}

pub fn lm_head_cross_entropy_backward_accum(
    h_f: &Buf,
    w_emb: &Buf,
    targets: &[usize],
    g_emb: &mut Buf,
    total_rows: usize,
    dim: usize,
    vocab: usize,
    loss_scale: f32,
) -> (f32, Buf) {
    lm_head_cross_entropy_backward_weighted(h_f, w_emb, targets, g_emb, total_rows, dim, vocab, loss_scale, 1.0)
}

pub fn rmsnorm_backward(x: &Buf, w: &Buf, dy: &Buf, dw: &mut Buf, rows: usize, dim: usize, eps: f32) -> Buf {
    let mut dx = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_rmsnorm_bwd_f32(x.as_ptr(), w.as_ptr(), dy.as_ptr(), dx.as_mut_ptr(), dw.as_mut_ptr(), rows as i32, dim as i32, eps);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            let xr = &x.data[r * dim..(r + 1) * dim];
            let dyr = &dy.data[r * dim..(r + 1) * dim];
            let dxr = &mut dx.data[r * dim..(r + 1) * dim];
            let mut sq = 0.0f32;
            let mut dot = 0.0f32;
            for c in 0..dim {
                sq += xr[c] * xr[c];
                dot += dyr[c] * w.data[c] * xr[c];
            }
            let inv = 1.0 / (sq / (dim as f32) + eps).sqrt();
            let coeff = (dot * inv * inv) / (dim as f32);
            for c in 0..dim {
                dxr[c] = inv * (dyr[c] * w.data[c] - xr[c] * coeff);
                dw.data[c] += dyr[c] * xr[c] * inv;
            }
        }
    }
    dx
}

pub fn rope_backward_inplace_batched(dx: &mut Buf, batch: usize, seq_len: usize, n_heads: usize, head_dim: usize, offset: usize, rope_base: f32) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_rope_bwd_batched_f32(dx.as_mut_ptr(), batch as i32, seq_len as i32, n_heads as i32, head_dim as i32, offset as i32, rope_base);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let half = head_dim / 2;
        for b in 0..batch {
            for t in 0..seq_len {
                for h in 0..n_heads {
                    let base = ((b * seq_len + t) * n_heads + h) * head_dim;
                    for p in 0..half {
                        let inv_freq = rope_base.powf(-2.0 * (p as f32) / (head_dim as f32));
                        let ang = ((offset + t) as f32) * inv_freq;
                        let (sn, cs) = ang.sin_cos();
                        let g0 = dx.data[base + 2 * p];
                        let g1 = dx.data[base + 2 * p + 1];
                        dx.data[base + 2 * p] = g0 * cs + g1 * sn;
                        dx.data[base + 2 * p + 1] = -g0 * sn + g1 * cs;
                    }
                }
            }
        }
    }
}

pub fn swiglu_backward(ab: &Buf, dout: &Buf, rows: usize, hidden: usize) -> Buf {
    let mut dab = Buf::uninit(rows * 2 * hidden);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_swiglu_bwd_f32(ab.as_ptr(), dout.as_ptr(), dab.as_mut_ptr(), rows as i32, hidden as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            let base = r * 2 * hidden;
            for c in 0..hidden {
                let a = ab.data[base + c];
                let b = ab.data[base + hidden + c];
                let g = dout.data[r * hidden + c];
                let sig = 1.0 / (1.0 + (-a).exp());
                let silu = a * sig;
                let dsilu = sig * (1.0 + a * (1.0 - sig));
                dab.data[base + c] = g * b * dsilu;
                dab.data[base + hidden + c] = g * silu;
            }
        }
    }
    dab
}

pub fn silu_backward(x: &Buf, dout: &Buf) -> Buf {
    let n = x.len();
    let mut dx = Buf::uninit(n);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_silu_bwd_f32(x.as_ptr(), dout.as_ptr(), dx.as_mut_ptr(), n);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for i in 0..n {
            let a = x.data[i];
            let sig = 1.0 / (1.0 + (-a).exp());
            dx.data[i] = dout.data[i] * sig * (1.0 + a * (1.0 - sig));
        }
    }
    dx
}

pub fn online_sdpa_fwd_lse_batched(q: &Buf, k: &Buf, v: &Buf, batch: usize, seq_len: usize, n_heads: usize, head_dim: usize, window_size: Option<usize>) -> (Buf, Buf) {
    let mut out = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut lse = Buf::uninit(batch * seq_len * n_heads);
    let win = window_size.map(|w| w as i32).unwrap_or(0);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_online_sdpa_fwd_lse_batched_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), out.as_mut_ptr(), lse.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32, win,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let scale = 1.0 / (head_dim as f32).sqrt();
        for b in 0..batch {
            let b_off = b * seq_len * n_heads * head_dim;
            let bl_off = b * seq_len * n_heads;
            for i in 0..seq_len {
                let j_start = if win > 0 { i.saturating_sub(win as usize - 1) } else { 0 };
                for h in 0..n_heads {
                    let ibase = b_off + (i * n_heads + h) * head_dim;
                    let mut m = -1e30f32;
                    let mut l = 0.0f32;
                    let mut acc = vec![0.0f32; head_dim];
                    for j in j_start..=i {
                        let jbase = b_off + (j * n_heads + h) * head_dim;
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += q.data[ibase + d] * k.data[jbase + d];
                        }
                        let score = dot * scale;
                        let m_new = m.max(score);
                        let alpha = (m - m_new).exp();
                        let p = (score - m_new).exp();
                        l = l * alpha + p;
                        for d in 0..head_dim {
                            acc[d] = acc[d] * alpha + p * v.data[jbase + d];
                        }
                        m = m_new;
                    }
                    for d in 0..head_dim {
                        out.data[ibase + d] = if l > 0.0 { acc[d] / l } else { 0.0 };
                    }
                    lse.data[bl_off + i * n_heads + h] = m + l.max(1e-30).ln();
                }
            }
        }
    }
    (out, lse)
}

pub fn online_sdpa_backward_batched(
    q: &Buf, k: &Buf, v: &Buf, o: &Buf, dout: &Buf, lse: &Buf,
    batch: usize, seq_len: usize, n_heads: usize, head_dim: usize, window_size: Option<usize>,
) -> (Buf, Buf, Buf) {
    let total = batch * seq_len * n_heads * head_dim;
    let mut dq = Buf::uninit(total);
    let mut dk = Buf::uninit(total);
    let mut dv = Buf::uninit(total);
    let win = window_size.map(|w| w as i32).unwrap_or(0);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_online_sdpa_bwd_batched_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), o.as_ptr(), dout.as_ptr(), lse.as_ptr(),
            dq.as_mut_ptr(), dk.as_mut_ptr(), dv.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32, win,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let scale = 1.0 / (head_dim as f32).sqrt();
        for b in 0..batch {
            let b_off = b * seq_len * n_heads * head_dim;
            let bl_off = b * seq_len * n_heads;
            for i in 0..seq_len {
                let j_start = if win > 0 { i.saturating_sub(win as usize - 1) } else { 0 };
                for h in 0..n_heads {
                    let ibase = b_off + (i * n_heads + h) * head_dim;
                    let mut di = 0.0f32;
                    for d in 0..head_dim {
                        di += dout.data[ibase + d] * o.data[ibase + d];
                    }
                    let lsei = lse.data[bl_off + i * n_heads + h];
                    for j in j_start..=i {
                        let jbase = b_off + (j * n_heads + h) * head_dim;
                        let mut dot = 0.0f32;
                        let mut dp = 0.0f32;
                        for d in 0..head_dim {
                            dot += q.data[ibase + d] * k.data[jbase + d];
                            dp += dout.data[ibase + d] * v.data[jbase + d];
                        }
                        let p = (dot * scale - lsei).exp();
                        let ds = p * (dp - di) * scale;
                        for d in 0..head_dim {
                            dv.data[jbase + d] += p * dout.data[ibase + d];
                            dq.data[ibase + d] += ds * k.data[jbase + d];
                            dk.data[jbase + d] += ds * q.data[ibase + d];
                        }
                    }
                }
            }
        }
    }
    (dq, dk, dv)
}

pub fn causal_conv5_backward_batched(x: &Buf, w: &Buf, scale: &Buf, dy: &Buf, dw: &mut Buf, dscale: &mut Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let mut dx = Buf::uninit(batch * seq_len * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_conv5_bwd_batched_f32(
            x.as_ptr(), w.as_ptr(), scale.as_ptr(), dy.as_ptr(),
            dx.as_mut_ptr(), dw.as_mut_ptr(), dscale.as_mut_ptr(),
            batch as i32, seq_len as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for b in 0..batch {
            let b_off = b * seq_len * dim;
            for d in 0..dim {
                let s = scale.data[d];
                for t in 0..seq_len {
                    let dyv = dy.data[b_off + t * dim + d];
                    let mut conv_raw = 0.0f32;
                    for k in 0..5usize {
                        let src_t = t as isize - (4 - k as isize);
                        if src_t >= 0 {
                            let xv = x.data[b_off + (src_t as usize) * dim + d];
                            conv_raw += xv * w.data[d * 5 + k];
                            dw.data[d * 5 + k] += s * dyv * xv;
                        }
                    }
                    dscale.data[d] += dyv * conv_raw;
                    let mut dxv = dyv;
                    for k in 0..5usize {
                        let dst_t = t + (4 - k);
                        if dst_t < seq_len {
                            dxv += s * w.data[d * 5 + k] * dy.data[b_off + dst_t * dim + d];
                        }
                    }
                    dx.data[b_off + t * dim + d] = dxv;
                }
            }
        }
    }
    dx
}

pub fn cross_entropy(logits: &Buf, targets: &[usize], rows: usize, vocab: usize) -> (f32, Buf) {
    let mut dlogits = Buf::uninit(rows * vocab);
    dlogits.copy_range_from(0, logits, 0, rows * vocab);
    let inv_rows = 1.0f32 / (rows as f32);
    #[cfg(feature = "cuda")]
    {
        let tgt_i32: Vec<i32> = targets.iter().map(|&t| t as i32).collect();
        unsafe {
            ffi::galois_cuda_loss_reset();
            ffi::galois_cuda_cross_entropy_inplace_f32(dlogits.as_mut_ptr(), tgt_i32.as_ptr(), rows as i32, vocab as i32, inv_rows);
            (ffi::galois_cuda_loss_read(), dlogits)
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let mut loss_sum = 0.0f32;
        for r in 0..rows {
            let lr = &mut dlogits.data[r * vocab..(r + 1) * vocab];
            let tgt = targets[r];
            let mut mx = f32::NEG_INFINITY;
            for &v in lr.iter() {
                mx = mx.max(v);
            }
            let tgt_val = lr[tgt];
            let mut sm = 0.0f32;
            for v in 0..vocab {
                let e = (lr[v] - mx).exp();
                lr[v] = e;
                sm += e;
            }
            loss_sum += (mx + sm.ln() - tgt_val) * inv_rows;
            let inv_sm = 1.0 / sm;
            for v in 0..vocab {
                lr[v] = (lr[v] * inv_sm - if v == tgt { 1.0 } else { 0.0 }) * inv_rows;
            }
        }
        (loss_sum, dlogits)
    }
}

pub fn adamw_step(p: &mut Buf, g: &Buf, m: &mut Buf, v: &mut Buf, lr: f32, beta1: f32, beta2: f32, eps: f32, wd: f32, step: usize, gscale: f32) {
    let bc1 = 1.0 - beta1.powi(step as i32);
    let bc2 = 1.0 - beta2.powi(step as i32);
    let n = p.len();
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_adamw_f32(p.as_mut_ptr(), g.as_ptr(), m.as_mut_ptr(), v.as_mut_ptr(), n as i32, lr, beta1, beta2, eps, wd, bc1, bc2, gscale);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for i in 0..n {
            let gi = g.data[i] * gscale;
            let mi = beta1 * m.data[i] + (1.0 - beta1) * gi;
            let vi = beta2 * v.data[i] + (1.0 - beta2) * gi * gi;
            m.data[i] = mi;
            v.data[i] = vi;
            let pi = p.data[i];
            p.data[i] = pi - lr * ((mi / bc1) / ((vi / bc2).sqrt() + eps) + wd * pi);
        }
    }
}

pub fn qkv_merge(dq: &Buf, dk: &Buf, dv: &Buf, rows: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(rows * 3 * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_qkv_merge_f32(dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), out.as_mut_ptr(), rows as i32, dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for t in 0..rows {
            let base = t * 3 * dim;
            out.data[base..base + dim].copy_from_slice(&dq.data[t * dim..(t + 1) * dim]);
            out.data[base + dim..base + 2 * dim].copy_from_slice(&dk.data[t * dim..(t + 1) * dim]);
            out.data[base + 2 * dim..base + 3 * dim].copy_from_slice(&dv.data[t * dim..(t + 1) * dim]);
        }
    }
    out
}

pub fn embed_backward(dout: &Buf, tokens: &[usize], dtable: &mut Buf, dim: usize) {
    #[cfg(feature = "cuda")]
    {
        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        unsafe {
            ffi::galois_cuda_embed_bwd_f32(dout.as_ptr(), tok_i32.as_ptr(), dtable.as_mut_ptr(), tokens.len() as i32, dim as i32);
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        for (t, &tok) in tokens.iter().enumerate() {
            for d in 0..dim {
                dtable.data[tok * dim + d] += dout.data[t * dim + d];
            }
        }
    }
}

pub fn interleave_lifting_backward_batched(
    dout: &Buf, delta_c: &Buf, even_gate: &Buf,
    d_delta_c: &mut Buf, d_even_gate: &mut Buf, d_even_bias: &mut Buf, d_odd_bias: &mut Buf,
    batch: usize, seq_len: usize, n_pairs: usize, dim: usize,
) -> (Buf, Buf) {
    let mut dx_even = Buf::uninit(batch * n_pairs * dim);
    let mut dx_odd_out = Buf::uninit(batch * n_pairs * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_interleave_bwd_batched_f32(
            dout.as_ptr(), delta_c.as_ptr(), even_gate.as_ptr(),
            dx_even.as_mut_ptr(), dx_odd_out.as_mut_ptr(), d_delta_c.as_mut_ptr(),
            d_even_gate.as_mut_ptr(), d_even_bias.as_mut_ptr(), d_odd_bias.as_mut_ptr(),
            batch as i32, seq_len as i32, n_pairs as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for b in 0..batch {
            let bo = b * seq_len * dim;
            let bp = b * n_pairs * dim;
            for d in 0..dim {
                let eg = even_gate.data[d];
                for k in 0..n_pairs {
                    let dye = dout.data[bo + (2 * k) * dim + d];
                    let dyo = dout.data[bo + (2 * k + 1) * dim + d];
                    dx_even.data[bp + k * dim + d] = dye;
                    dx_odd_out.data[bp + k * dim + d] = dyo;
                    d_even_bias.data[d] += dye;
                    d_odd_bias.data[d] += dyo;
                    if k > 0 {
                        d_delta_c.data[bp + (k - 1) * dim + d] += dye * eg;
                        d_even_gate.data[d] += dye * delta_c.data[bp + (k - 1) * dim + d];
                    }
                }
            }
        }
    }
    (dx_even, dx_odd_out)
}

pub fn merge_even_odd_batched(xe: &Buf, xo: &Buf, out: &mut Buf, batch: usize, seq_len: usize, n_pairs: usize, dim: usize) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_merge_even_odd_batched_f32(xe.as_ptr(), xo.as_ptr(), out.as_mut_ptr(), batch as i32, seq_len as i32, n_pairs as i32, dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for b in 0..batch {
            let bo = b * seq_len * dim;
            let bp = b * n_pairs * dim;
            for k in 0..n_pairs {
                out.data[bo + (2 * k) * dim..bo + (2 * k + 1) * dim].copy_from_slice(&xe.data[bp + k * dim..bp + (k + 1) * dim]);
                out.data[bo + (2 * k + 1) * dim..bo + (2 * k + 2) * dim].copy_from_slice(&xo.data[bp + k * dim..bp + (k + 1) * dim]);
            }
        }
    }
}

pub fn scaled_diff_backward(a: &Buf, b: &Buf, scale: &Buf, dout: &Buf, dscale: &mut Buf, rows: usize, dim: usize) -> Buf {
    let mut da = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_scaled_diff_bwd_f32(a.as_ptr(), b.as_ptr(), scale.as_ptr(), dout.as_ptr(), da.as_mut_ptr(), dscale.as_mut_ptr(), rows as i32, dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for d in 0..dim {
            let s = scale.data[d];
            for r in 0..rows {
                let idx = r * dim + d;
                let dv = dout.data[idx];
                da.data[idx] = dv * s;
                dscale.data[d] += dv * (a.data[idx] - b.data[idx]);
            }
        }
    }
    da
}

pub fn tail_even_inject_backward(
    dy_tail: &Buf, last_dc: &Buf, even_gate: &Buf,
    d_last_dc: &mut Buf, d_even_gate: &mut Buf, d_even_bias: &mut Buf,
    dim: usize,
) -> Buf {
    let dy = dy_tail.to_vec();
    let ldc = last_dc.to_vec();
    let eg = even_gate.to_vec();
    let mut g_ldc = d_last_dc.to_vec();
    let mut g_eg = d_even_gate.to_vec();
    let mut g_eb = d_even_bias.to_vec();
    for d in 0..dim {
        g_ldc[d] += dy[d] * eg[d];
        g_eg[d] += dy[d] * ldc[d];
        g_eb[d] += dy[d];
    }
    *d_last_dc = Buf::from_slice(&g_ldc);
    *d_even_gate = Buf::from_slice(&g_eg);
    *d_even_bias = Buf::from_slice(&g_eb);
    Buf::from_slice(&dy)
}

pub fn global_grad_norm(grads: &[&Buf], grad_scale: f32) -> f32 {
    #[cfg(feature = "cuda")]
    {
        unsafe {
            ffi::galois_cuda_norm_sq_reset();
            for g in grads {
                ffi::galois_cuda_norm_sq_accum(g.as_ptr(), g.len() as i32);
            }
            ffi::galois_cuda_norm_sq_read().sqrt() * grad_scale
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let mut sum_sq = 0.0f64;
        for g in grads {
            for &v in &g.data {
                sum_sq += (v as f64) * (v as f64);
            }
        }
        (sum_sq.sqrt() as f32) * grad_scale
    }
}

pub fn head_gate_fwd(x: &Buf, gate_logits: &Buf, rows: usize, n_heads: usize, head_dim: usize) -> Buf {
    let mut out = Buf::uninit(rows * n_heads * head_dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_head_gate_fwd_f32(x.as_ptr(), gate_logits.as_ptr(), out.as_mut_ptr(), rows as i32, n_heads as i32, head_dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            for h in 0..n_heads {
                let g = 1.0 / (1.0 + (-gate_logits.data[r * n_heads + h]).exp());
                let base = (r * n_heads + h) * head_dim;
                for d in 0..head_dim {
                    out.data[base + d] = x.data[base + d] * g;
                }
            }
        }
    }
    out
}

pub fn head_gate_bwd(x: &Buf, gate_logits: &Buf, dout: &Buf, rows: usize, n_heads: usize, head_dim: usize) -> (Buf, Buf) {
    let mut dx = Buf::uninit(rows * n_heads * head_dim);
    let mut dgate = Buf::uninit(rows * n_heads);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_head_gate_bwd_f32(
            x.as_ptr(), gate_logits.as_ptr(), dout.as_ptr(),
            dx.as_mut_ptr(), dgate.as_mut_ptr(),
            rows as i32, n_heads as i32, head_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            for h in 0..n_heads {
                let rh = r * n_heads + h;
                let sig = 1.0 / (1.0 + (-gate_logits.data[rh]).exp());
                let base = rh * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    let dy = dout.data[base + d];
                    dx.data[base + d] = dy * sig;
                    dot += dy * x.data[base + d];
                }
                dgate.data[rh] = dot * sig * (1.0 - sig);
            }
        }
    }
    (dx, dgate)
}

pub fn prepend_token_batched(x: &Buf, init_tok: &Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(batch * (seq_len + 1) * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_prepend_token_batched_f32(x.as_ptr(), init_tok.as_ptr(), out.as_mut_ptr(), batch as i32, seq_len as i32, dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let l1 = seq_len + 1;
        for b in 0..batch {
            out.data[(b * l1) * dim..(b * l1 + 1) * dim].copy_from_slice(&init_tok.data[0..dim]);
            out.data[(b * l1 + 1) * dim..(b * l1 + l1) * dim].copy_from_slice(&x.data[b * seq_len * dim..(b + 1) * seq_len * dim]);
        }
    }
    out
}

pub fn slice_drop_first_batched(x: &Buf, mut d_init_opt: Option<&mut Buf>, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(batch * seq_len * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        let di_ptr = d_init_opt.as_mut().map(|b| b.as_mut_ptr()).unwrap_or(std::ptr::null_mut());
        ffi::galois_cuda_slice_drop_first_batched_f32(x.as_ptr(), out.as_mut_ptr(), di_ptr, batch as i32, seq_len as i32, dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let l1 = seq_len + 1;
        for b in 0..batch {
            out.data[b * seq_len * dim..(b + 1) * seq_len * dim].copy_from_slice(&x.data[(b * l1 + 1) * dim..(b * l1 + l1) * dim]);
            if let Some(di) = d_init_opt.as_deref_mut() {
                for d in 0..dim {
                    di.data[d] += x.data[(b * l1) * dim + d];
                }
            }
        }
    }
    out
}

pub fn prepend_zero_batched(x: &Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(batch * (seq_len + 1) * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_prepend_zero_batched_f32(x.as_ptr(), out.as_mut_ptr(), batch as i32, seq_len as i32, dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let l1 = seq_len + 1;
        for b in 0..batch {
            for d in 0..dim {
                out.data[(b * l1) * dim + d] = 0.0;
            }
            out.data[(b * l1 + 1) * dim..(b * l1 + l1) * dim].copy_from_slice(&x.data[b * seq_len * dim..(b + 1) * seq_len * dim]);
        }
    }
    out
}

/// Drop the last token of each sequence in [B, L, D] -> [B, L-1, D] (for MTP t+2 prediction).
pub fn slice_drop_last_batched(x: &Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let l1 = seq_len - 1;
    let mut out = Buf::uninit(batch * l1 * dim);
    for b in 0..batch {
        out.copy_range_from(b * l1 * dim, x, b * seq_len * dim, l1 * dim);
    }
    out
}

/// Pad a zero token at the end of each sequence in [B, L-1, D] -> [B, L, D] (for MTP backward).
pub fn pad_zero_last_batched(dx: &Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let l1 = seq_len - 1;
    let mut out = Buf::zeros(batch * seq_len * dim);
    for b in 0..batch {
        out.copy_range_from(b * seq_len * dim, dx, b * l1 * dim, l1 * dim);
    }
    out
}

pub fn vram_used_mb() -> f32 {
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_vram_used_mb() }
    #[cfg(not(feature = "cuda"))]
    { 0.0 }
}

#[cfg(feature = "cuda")]
pub use super::ffi::CudaAdamWDesc;

#[cfg(feature = "cuda")]
impl CudaAdamWDesc {
    #[inline]
    pub fn new(p: &mut Buf, g: &Buf, m: &mut Buf, v: &mut Buf, lr: f32, wd: f32, use_aux_norm: i32) -> Self {
        Self {
            p: p.as_mut_ptr(), g: g.as_ptr(), m: m.as_mut_ptr(), v: v.as_mut_ptr(),
            bf16_w: std::ptr::null_mut(), n: p.len() as i32, lr, wd, use_aux_norm, start_blk: 0, _pad: 0,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn linear_backward_accum(
    dy: &Buf, x: &Buf, w: &Buf, dx_inout: &mut Buf, dw: &mut Buf, m: usize, k: usize, n: usize, dx_beta: f32,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_linear_bwd_accum_f32(
            dy.as_ptr(), x.as_ptr(), w.as_ptr(), dx_inout.as_mut_ptr(), dw.as_mut_ptr(),
            m as i32, k as i32, n as i32, dx_beta,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        if dx_beta == 0.0 {
            dx_inout.data[..m * k].fill(0.0);
        } else if (dx_beta - 1.0).abs() > 1e-8 {
            for v in &mut dx_inout.data[..m * k] { *v *= dx_beta; }
        }
        for i in 0..m {
            let dyr = &dy.data[i * n..(i + 1) * n];
            let xr = &x.data[i * k..(i + 1) * k];
            let dxr = &mut dx_inout.data[i * k..(i + 1) * k];
            for j in 0..n {
                let g = dyr[j];
                let wr = &w.data[j * k..(j + 1) * k];
                let dwr = &mut dw.data[j * k..(j + 1) * k];
                for p in 0..k { dxr[p] += g * wr[p]; dwr[p] += g * xr[p]; }
            }
        }
    }
}

pub fn multi_zero_grad(grads: &mut [&mut Buf]) {
    #[cfg(feature = "cuda")]
    {
        let mut ptrs = Vec::with_capacity(grads.len());
        let mut lens = Vec::with_capacity(grads.len());
        for g in grads.iter_mut() { ptrs.push(g.as_mut_ptr()); lens.push(g.len() as i32); }
        unsafe { ffi::galois_cuda_multi_zero_f32(ptrs.as_ptr(), lens.as_ptr(), ptrs.len() as i32); }
    }
    #[cfg(not(feature = "cuda"))]
    { for g in grads.iter_mut() { g.zero_fill(); } }
}

#[cfg(feature = "cuda")]
#[inline]
pub fn multi_zero_ptrs(ptrs: &[*mut f32], lens: &[i32]) {
    if !ptrs.is_empty() {
        unsafe { ffi::galois_cuda_multi_zero_f32(ptrs.as_ptr(), lens.as_ptr(), ptrs.len() as i32); }
    }
}

#[cfg(feature = "cuda")]
#[inline]
pub fn multi_grad_norm2_ptrs(main_ptrs: &[*const f32], main_lens: &[i32], aux_ptrs: &[*const f32], aux_lens: &[i32]) -> *const f32 {
    unsafe {
        let dev_ptr = ffi::galois_cuda_grad_norm2_dev_ptr();
        ffi::galois_cuda_multi_grad_norm2_f32(
            main_ptrs.as_ptr(), main_lens.as_ptr(), main_ptrs.len() as i32,
            aux_ptrs.as_ptr(), aux_lens.as_ptr(), aux_ptrs.len() as i32, dev_ptr as *mut f32,
        );
        dev_ptr
    }
}

#[inline]
pub fn read_grad_norm2(grad_scale: f32) -> (f32, f32) {
    #[cfg(feature = "cuda")]
    unsafe {
        let (mut m, mut a) = (0.0f32, 0.0f32);
        ffi::galois_cuda_read_grad_norm2_f32(&mut m, &mut a);
        (m.max(0.0).sqrt() * grad_scale, a.max(0.0).sqrt() * grad_scale)
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = grad_scale; (0.0, 0.0) }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn multi_adamw_clipped(
    descs: &[CudaAdamWDesc], norm_sq_dev_ptr: *const f32, beta1: f32, beta2: f32, eps: f32,
    step: usize, grad_scale: f32, max_grad_norm: f32, aux_weight: f32, aux_max_norm: f32,
) {
    if descs.is_empty() { return; }
    let st = step.max(1) as i32;
    let (bc1, bc2) = (1.0 - beta1.powi(st), 1.0 - beta2.powi(st));
    unsafe {
        ffi::galois_cuda_multi_adamw_f32(
            descs.as_ptr(), descs.len() as i32, norm_sq_dev_ptr, beta1, beta2, eps, bc1, bc2,
            grad_scale, max_grad_norm, aux_weight, aux_max_norm,
        );
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn normuon_step_batched_clipped(
    p_ptrs: &[*mut f32], g_ptrs: &[*const f32], m_ptrs: &[*mut f32], v_ptrs: &[*mut f32],
    rows: usize, cols: usize, lr: f32, wd: f32, step: usize,
    norm_sq_dev_ptr: *const f32, grad_scale: f32, max_grad_norm: f32,
) {
    normuon_step_batched_clipped_ex(
        p_ptrs, g_ptrs, m_ptrs, v_ptrs, rows, cols, lr, wd, step,
        norm_sq_dev_ptr, grad_scale, max_grad_norm, false, false,
    );
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn multi_adamw_clipped_bc(
    descs: &[CudaAdamWDesc], norm_sq_dev_ptr: *const f32, beta1: f32, beta2: f32, eps: f32,
    bc1: f32, bc2: f32, grad_scale: f32, max_grad_norm: f32, aux_weight: f32, aux_max_norm: f32,
) {
    if descs.is_empty() { return; }
    unsafe {
        ffi::galois_cuda_multi_adamw_f32(
            descs.as_ptr(), descs.len() as i32, norm_sq_dev_ptr, beta1, beta2, eps,
            bc1.max(1e-6), bc2.max(1e-6),
            grad_scale, max_grad_norm, aux_weight, aux_max_norm,
        );
    }
}

#[inline]
pub fn rc_muon_reset_telemetry() {
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_rc_muon_reset_telemetry(); }
}

#[inline]
pub fn rc_muon_read_telemetry() -> (f32, f32, f32) {
    #[cfg(feature = "cuda")]
    unsafe {
        let (mut m, mut c, mut a) = (1.0f32, 0.0f32, 0.0f32);
        ffi::galois_cuda_rc_muon_read_telemetry(&mut m, &mut c, &mut a);
        (m, c, a)
    }
    #[cfg(not(feature = "cuda"))]
    { (1.0, 0.0, 0.0) }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn rc_muon_step_batched_clipped_ex(
    p_ptrs: &[*mut f32], g_ptrs: &[*const f32], m_ptrs: &[*mut f32], v_ptrs: &[*mut f32],
    rows: usize, cols: usize, lr: f32, wd_base_lr: f32, wd: f32, dtau: f32,
    norm_sq_dev_ptr: *const f32, grad_scale: f32, max_grad_norm: f32,
    g_is_bf16: bool, m_is_bf16: bool,
) {
    if p_ptrs.is_empty() { return; }
    unsafe {
        ffi::galois_cuda_rc_muon_batched_clipped_ex(
            p_ptrs.as_ptr(),
            g_ptrs.as_ptr() as *const *const _,
            m_ptrs.as_ptr() as *const *mut _,
            v_ptrs.as_ptr(),
            p_ptrs.len() as i32, rows as i32, cols as i32, lr, wd_base_lr, wd, dtau,
            norm_sq_dev_ptr, grad_scale, max_grad_norm,
            i32::from(g_is_bf16), i32::from(m_is_bf16),
        );
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn rc_muon_step_multi_dtau_clipped_ex(
    p_ptrs: &[*mut f32], g_ptrs: &[*const f32], m_ptrs: &[*mut f32], v_ptrs: &[*mut f32],
    dtau_slice: &[f32],
    rows: usize, cols: usize, lr: f32, wd_base_lr: f32, wd: f32, rc_mode: i32,
    norm_sq_dev_ptr: *const f32, grad_scale: f32, max_grad_norm: f32,
    g_is_bf16: bool, m_is_bf16: bool,
) {
    if p_ptrs.is_empty() { return; }
    debug_assert_eq!(p_ptrs.len(), dtau_slice.len());
    unsafe {
        ffi::galois_cuda_rc_muon_multi_dtau_clipped_ex(
            p_ptrs.as_ptr(),
            g_ptrs.as_ptr() as *const *const _,
            m_ptrs.as_ptr() as *const *mut _,
            v_ptrs.as_ptr(),
            dtau_slice.as_ptr(),
            p_ptrs.len() as i32, rows as i32, cols as i32, lr, wd_base_lr, wd, rc_mode,
            norm_sq_dev_ptr, grad_scale, max_grad_norm,
            i32::from(g_is_bf16), i32::from(m_is_bf16),
        );
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn normuon_step_batched_clipped_ex(
    p_ptrs: &[*mut f32], g_ptrs: &[*const f32], m_ptrs: &[*mut f32], v_ptrs: &[*mut f32],
    rows: usize, cols: usize, lr: f32, wd: f32, step: usize,
    norm_sq_dev_ptr: *const f32, grad_scale: f32, max_grad_norm: f32,
    g_is_bf16: bool, m_is_bf16: bool,
) {
    if p_ptrs.is_empty() { return; }
    let (beta1, beta2) = (0.95f32, 0.95f32);
    let bc2 = 1.0 - beta2.powi(step.max(1) as i32);
    unsafe {
        ffi::galois_cuda_normuon_batched_clipped_ex(
            p_ptrs.as_ptr(),
            g_ptrs.as_ptr() as *const *const _,
            m_ptrs.as_ptr() as *const *mut _,
            v_ptrs.as_ptr(),
            p_ptrs.len() as i32, rows as i32, cols as i32, lr, beta1, beta2, wd, bc2,
            norm_sq_dev_ptr, grad_scale, max_grad_norm,
            i32::from(g_is_bf16), i32::from(m_is_bf16),
        );
    }
}

