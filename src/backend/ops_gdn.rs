use super::buf::Buf;
#[cfg(feature = "cuda")]
use super::ffi;

pub fn relu2(x: &Buf) -> Buf {
    let n = x.len();
    let mut out = Buf::uninit(n);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_relu2_f32(x.as_ptr(), out.as_mut_ptr(), n);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for i in 0..n {
            let v = x.data[i];
            out.data[i] = if v > 0.0 { v * v } else { 0.0 };
        }
    }
    out
}

pub fn relu2_backward(x: &Buf, dout: &Buf) -> Buf {
    let n = x.len();
    let mut dx = Buf::uninit(n);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_relu2_bwd_f32(x.as_ptr(), dout.as_ptr(), dx.as_mut_ptr(), n);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for i in 0..n {
            let v = x.data[i];
            dx.data[i] = if v > 0.0 { 2.0 * v * dout.data[i] } else { 0.0 };
        }
    }
    dx
}

pub fn canon4_fwd_batched(x: &Buf, w: &Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(batch * seq_len * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_canon4_fwd_batched_f32(
            x.as_ptr(),
            w.as_ptr(),
            out.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for b in 0..batch {
            for t in 0..seq_len {
                for d in 0..dim {
                    let mut acc = w.data[d] * x.data[(b * seq_len + t) * dim + d];
                    for k in 1..4 {
                        if t >= k {
                            acc += w.data[k * dim + d] * x.data[(b * seq_len + t - k) * dim + d];
                        }
                    }
                    out.data[(b * seq_len + t) * dim + d] = acc;
                }
            }
        }
    }
    out
}

pub fn canon4_bwd_batched(
    x: &Buf,
    w: &Buf,
    dy: &Buf,
    dw: &mut Buf,
    batch: usize,
    seq_len: usize,
    dim: usize,
) -> Buf {
    let mut dx = Buf::uninit(batch * seq_len * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_canon4_bwd_batched_f32(
            x.as_ptr(),
            w.as_ptr(),
            dy.as_ptr(),
            dx.as_mut_ptr(),
            dw.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for b in 0..batch {
            for t in 0..seq_len {
                for d in 0..dim {
                    let mut acc = w.data[d] * dy.data[(b * seq_len + t) * dim + d];
                    for k in 1..4 {
                        if t + k < seq_len {
                            acc += w.data[k * dim + d] * dy.data[(b * seq_len + t + k) * dim + d];
                        }
                    }
                    dx.data[(b * seq_len + t) * dim + d] = acc;
                    for k in 0..4 {
                        if t >= k {
                            dw.data[k * dim + d] += dy.data[(b * seq_len + t) * dim + d]
                                * x.data[(b * seq_len + t - k) * dim + d];
                        }
                    }
                }
            }
        }
    }
    dx
}

pub fn gather_rows(src: &Buf, indices: &[i32], dim: usize) -> Buf {
    let n_idx = indices.len();
    let mut dst = Buf::uninit(n_idx * dim);
    if n_idx == 0 {
        return dst;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_gather_rows_f32(
            src.as_ptr(),
            indices.as_ptr(),
            dst.as_mut_ptr(),
            n_idx as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for (r, &src_r) in indices.iter().enumerate() {
            let sr = src_r as usize;
            dst.data[r * dim..(r + 1) * dim].copy_from_slice(&src.data[sr * dim..(sr + 1) * dim]);
        }
    }
    dst
}

pub fn scatter_rows(src: &Buf, indices: &[i32], dst: &mut Buf, dim: usize) {
    let n_idx = indices.len();
    if n_idx == 0 {
        return;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_scatter_rows_f32(
            src.as_ptr(),
            indices.as_ptr(),
            dst.as_mut_ptr(),
            n_idx as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for (r, &dst_r) in indices.iter().enumerate() {
            let dr = dst_r as usize;
            dst.data[dr * dim..(dr + 1) * dim].copy_from_slice(&src.data[r * dim..(r + 1) * dim]);
        }
    }
}

pub fn scatter_add_rows(src: &Buf, indices: &[i32], dst: &mut Buf, dim: usize) {
    let n_idx = indices.len();
    if n_idx == 0 {
        return;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_scatter_add_rows_f32(
            src.as_ptr(),
            indices.as_ptr(),
            dst.as_mut_ptr(),
            n_idx as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for (r, &dst_r) in indices.iter().enumerate() {
            let dr = dst_r as usize;
            for d in 0..dim {
                dst.data[dr * dim + d] += src.data[r * dim + d];
            }
        }
    }
}

/// Computes C [M, N] = A [M, K] @ B [K, N]
pub fn matmul_nn(a: &Buf, b: &Buf, m: usize, k: usize, n: usize) -> Buf {
    let mut c = Buf::uninit(m * n);
    if m == 0 {
        return c;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_matmul_nn_f32(
            a.as_ptr(),
            b.as_ptr(),
            c.as_mut_ptr(),
            m as i32,
            k as i32,
            n as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += a.data[i * k + p] * b.data[p * n + j];
                }
                c.data[i * n + j] = acc;
            }
        }
    }
    c
}

#[allow(clippy::too_many_arguments)]
pub fn normuon_step(
    p: &mut Buf,
    g: &Buf,
    m: &mut Buf,
    v_row: &mut Buf,
    rows: usize,
    cols: usize,
    lr: f32,
    wd: f32,
    step: usize,
    gscale: f32,
) {
    let beta1 = 0.95f32;
    let beta2 = 0.95f32;
    let bc2 = 1.0 - beta2.powi(step as i32);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_normuon_f32(
            p.as_mut_ptr(),
            g.as_ptr(),
            m.as_mut_ptr(),
            v_row.as_mut_ptr(),
            rows as i32,
            cols as i32,
            lr,
            beta1,
            beta2,
            wd,
            bc2,
            gscale,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (v_row, rows, cols, bc2);
        // Simple momentum fallback on CPU
        for i in 0..p.len() {
            let gi = g.data[i] * gscale;
            m.data[i] = beta1 * m.data[i] + (1.0 - beta1) * gi;
            p.data[i] = p.data[i] * (1.0 - lr * wd) - lr * m.data[i];
        }
    }
}

pub fn is_fast_gemm() -> bool {
    #[cfg(feature = "cuda")]
    {
        unsafe { ffi::galois_cuda_is_fast_gemm() != 0 }
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

pub fn ffn_relu2_fwd_bf16(
    h2: &Buf,
    w1: &Buf,
    w2: &Buf,
    x2: &mut Buf,
    rows: usize,
    d: usize,
    w: usize,
) -> Buf {
    let mut u_bf16 = Buf::uninit((rows * w).div_ceil(2));
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_ffn_relu2_fwd_bf16(
            h2.as_ptr(),
            w1.as_ptr(),
            w2.as_ptr(),
            x2.as_mut_ptr(),
            u_bf16.as_mut_ptr(),
            rows as i32,
            d as i32,
            w as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (h2, w1, w2, x2, rows, d, w);
        panic!("ffn_relu2_fwd_bf16 requires cuda feature");
    }
    u_bf16
}

#[allow(clippy::too_many_arguments)]
pub fn ffn_relu2_bwd_bf16(
    dx2: &Buf,
    h2: &Buf,
    u_bf16: &Buf,
    w1: &Buf,
    w2: &Buf,
    gw1: &mut Buf,
    gw2: &mut Buf,
    rows: usize,
    d: usize,
    w: usize,
) -> Buf {
    let mut dh2 = Buf::uninit(rows * d);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_ffn_relu2_bwd_bf16(
            dx2.as_ptr(),
            h2.as_ptr(),
            u_bf16.as_ptr(),
            w1.as_ptr(),
            w2.as_ptr(),
            dh2.as_mut_ptr(),
            gw1.as_mut_ptr(),
            gw2.as_mut_ptr(),
            rows as i32,
            d as i32,
            w as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dx2, h2, u_bf16, w1, w2, gw1, gw2, rows, d, w);
        panic!("ffn_relu2_bwd_bf16 requires cuda feature");
    }
    dh2
}

#[allow(clippy::too_many_arguments)]
pub fn normuon_step_batched(
    p_ptrs: &[*mut f32],
    g_ptrs: &[*const f32],
    m_ptrs: &[*mut f32],
    v_ptrs: &[*mut f32],
    rows: usize,
    cols: usize,
    lr: f32,
    wd: f32,
    step: usize,
    gscale: f32,
) {
    let count = p_ptrs.len();
    if count == 0 {
        return;
    }
    let beta1 = 0.95f32;
    let beta2 = 0.95f32;
    let bc2 = 1.0 - beta2.powi(step as i32);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_normuon_batched_f32(
            p_ptrs.as_ptr(),
            g_ptrs.as_ptr(),
            m_ptrs.as_ptr(),
            v_ptrs.as_ptr(),
            count as i32,
            rows as i32,
            cols as i32,
            lr,
            beta1,
            beta2,
            wd,
            bc2,
            gscale,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            p_ptrs, g_ptrs, m_ptrs, v_ptrs, rows, cols, lr, wd, bc2, gscale,
        );
        panic!("normuon_step_batched requires cuda feature");
    }
}

pub fn delta_fwp_fwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    alpha: &Buf,
    beta: &Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
) -> (Buf, Buf) {
    let mut out = Buf::uninit(batch * seq_len * n_heads * 64);
    // BF16 h_hist every 64 steps -> 2x smaller VRAM, 100% BF16-IO Tensor Core WY!
    let n_ckpt = (seq_len + 63) / 64;
    let mut s_ckpt = Buf::uninit(batch * n_heads * n_ckpt * 64 * 32);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_wy_bf16_fwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            alpha.as_ptr(),
            beta.as_ptr(),
            out.as_mut_ptr(),
            s_ckpt.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, alpha, beta, &mut out, &mut s_ckpt);
    }
    (out, s_ckpt)
}

#[allow(clippy::too_many_arguments)]
pub fn delta_fwp_bwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    alpha: &Buf,
    beta: &Buf,
    dout: &Buf,
    s_ckpt: &Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
) -> (Buf, Buf, Buf, Buf, Buf) {
    let n = batch * seq_len * n_heads * 64;
    let nab = batch * seq_len * n_heads;
    let mut dq = Buf::uninit(n);
    let mut dk = Buf::uninit(n);
    let mut dv = Buf::uninit(n);
    let mut da = Buf::uninit(nab);
    let mut db = Buf::uninit(nab);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_wy_bf16_bwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            alpha.as_ptr(),
            beta.as_ptr(),
            dout.as_ptr(),
            s_ckpt.as_ptr(),
            dq.as_mut_ptr(),
            dk.as_mut_ptr(),
            dv.as_mut_ptr(),
            da.as_mut_ptr(),
            db.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, alpha, beta, dout, s_ckpt);
    }
    (dq, dk, dv, da, db)
}

#[allow(clippy::too_many_arguments)]
pub fn landmark_attn_fwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    blk_sz: usize,
) -> (Buf, Buf, Buf, Buf) {
    let n_blk = seq_len / blk_sz;
    let mut kb = Buf::uninit(batch * n_blk * n_heads * head_dim);
    let mut vb = Buf::uninit(batch * n_blk * n_heads * head_dim);
    let mut out = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut lse = Buf::uninit(batch * seq_len * n_heads);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_landmark_attn_fwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            kb.as_mut_ptr(),
            vb.as_mut_ptr(),
            out.as_mut_ptr(),
            lse.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
            blk_sz as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, &mut kb, &mut vb, &mut out, &mut lse);
    }
    (kb, vb, out, lse)
}

#[allow(clippy::too_many_arguments)]
pub fn landmark_attn_bwd(
    q: &Buf,
    kb: &Buf,
    vb: &Buf,
    out: &Buf,
    dout: &Buf,
    lse: &Buf,
    dk: &mut Buf,
    dv: &mut Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    blk_sz: usize,
) -> Buf {
    let mut dq = Buf::uninit(batch * seq_len * n_heads * head_dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_landmark_attn_bwd_f32(
            q.as_ptr(),
            kb.as_ptr(),
            vb.as_ptr(),
            out.as_ptr(),
            dout.as_ptr(),
            lse.as_ptr(),
            dq.as_mut_ptr(),
            dk.as_mut_ptr(),
            dv.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
            blk_sz as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, kb, vb, out, dout, lse, dk, dv);
    }
    dq
}

pub fn sigmoid(x: &Buf) -> Buf {
    let mut out = Buf::uninit(x.len());
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_sigmoid_f32(x.as_ptr(), out.as_mut_ptr(), x.len());
    }
    #[cfg(not(feature = "cuda"))]
    {
        for i in 0..x.len() {
            out.data[i] = 1.0 / (1.0 + (-x.data[i]).exp());
        }
    }
    out
}

pub fn sigmoid_bwd(y: &Buf, dy: &Buf) -> Buf {
    let mut dx = Buf::uninit(y.len());
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_sigmoid_bwd_f32(y.as_ptr(), dy.as_ptr(), dx.as_mut_ptr(), y.len());
    }
    #[cfg(not(feature = "cuda"))]
    {
        for i in 0..y.len() {
            dx.data[i] = dy.data[i] * y.data[i] * (1.0 - y.data[i]);
        }
    }
    dx
}

pub fn mul_silu_fwd(a: &Buf, g: &Buf) -> Buf {
    let mut out = Buf::uninit(a.len());
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mul_silu_fwd_f32(a.as_ptr(), g.as_ptr(), out.as_mut_ptr(), a.len());
    }
    #[cfg(not(feature = "cuda"))]
    {
        for i in 0..a.len() {
            let gi = g.data[i];
            out.data[i] = a.data[i] * gi / (1.0 + (-gi).exp());
        }
    }
    out
}

pub fn mul_silu_bwd(a: &Buf, g: &Buf, dout: &Buf) -> (Buf, Buf) {
    let mut da = Buf::uninit(a.len());
    let mut dg = Buf::uninit(a.len());
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mul_silu_bwd_f32(
            a.as_ptr(),
            g.as_ptr(),
            dout.as_ptr(),
            da.as_mut_ptr(),
            dg.as_mut_ptr(),
            a.len(),
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for i in 0..a.len() {
            let gi = g.data[i];
            let sig = 1.0 / (1.0 + (-gi).exp());
            da.data[i] = dout.data[i] * gi * sig;
            dg.data[i] = dout.data[i] * a.data[i] * sig * (1.0 + gi * (1.0 - sig));
        }
    }
    (da, dg)
}

pub fn split_half(x: &Buf, rows: usize, half_d: usize) -> (Buf, Buf) {
    let mut u = Buf::uninit(rows * half_d);
    let mut v = Buf::uninit(rows * half_d);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_split_half_f32(
            x.as_ptr(),
            u.as_mut_ptr(),
            v.as_mut_ptr(),
            rows as i32,
            half_d as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            u.data[r * half_d..(r + 1) * half_d]
                .copy_from_slice(&x.data[r * 2 * half_d..r * 2 * half_d + half_d]);
            v.data[r * half_d..(r + 1) * half_d]
                .copy_from_slice(&x.data[r * 2 * half_d + half_d..(r + 1) * 2 * half_d]);
        }
    }
    (u, v)
}

pub fn merge_half(u: &Buf, v: &Buf, rows: usize, half_d: usize) -> Buf {
    let mut x = Buf::uninit(rows * 2 * half_d);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_merge_half_f32(
            u.as_ptr(),
            v.as_ptr(),
            x.as_mut_ptr(),
            rows as i32,
            half_d as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            x.data[r * 2 * half_d..r * 2 * half_d + half_d]
                .copy_from_slice(&u.data[r * half_d..(r + 1) * half_d]);
            x.data[r * 2 * half_d + half_d..(r + 1) * 2 * half_d]
                .copy_from_slice(&v.data[r * half_d..(r + 1) * half_d]);
        }
    }
    x
}

pub fn qkvg_split(qkvg: &Buf, rows: usize, dim: usize) -> (Buf, Buf, Buf, Buf) {
    let mut q = Buf::uninit(rows * dim);
    let mut k = Buf::uninit(rows * dim);
    let mut v = Buf::uninit(rows * dim);
    let mut g = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_qkvg_split_f32(
            qkvg.as_ptr(),
            q.as_mut_ptr(),
            k.as_mut_ptr(),
            v.as_mut_ptr(),
            g.as_mut_ptr(),
            rows as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            let b = r * 4 * dim;
            q.data[r * dim..(r + 1) * dim].copy_from_slice(&qkvg.data[b..b + dim]);
            k.data[r * dim..(r + 1) * dim].copy_from_slice(&qkvg.data[b + dim..b + 2 * dim]);
            v.data[r * dim..(r + 1) * dim].copy_from_slice(&qkvg.data[b + 2 * dim..b + 3 * dim]);
            g.data[r * dim..(r + 1) * dim].copy_from_slice(&qkvg.data[b + 3 * dim..b + 4 * dim]);
        }
    }
    (q, k, v, g)
}

pub fn qkvg_merge(dq: &Buf, dk: &Buf, dv: &Buf, dg: &Buf, rows: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(rows * 4 * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_qkvg_merge_f32(
            dq.as_ptr(),
            dk.as_ptr(),
            dv.as_ptr(),
            dg.as_ptr(),
            out.as_mut_ptr(),
            rows as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            let b = r * 4 * dim;
            out.data[b..b + dim].copy_from_slice(&dq.data[r * dim..(r + 1) * dim]);
            out.data[b + dim..b + 2 * dim].copy_from_slice(&dk.data[r * dim..(r + 1) * dim]);
            out.data[b + 2 * dim..b + 3 * dim].copy_from_slice(&dv.data[r * dim..(r + 1) * dim]);
            out.data[b + 3 * dim..b + 4 * dim].copy_from_slice(&dg.data[r * dim..(r + 1) * dim]);
        }
    }
    out
}

pub fn sigmoid_bias(x: &Buf, bias: &Buf, rows: usize, cols: usize) -> Buf {
    let mut out = Buf::uninit(rows * cols);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_sigmoid_bias_f32(
            x.as_ptr(),
            bias.as_ptr(),
            out.as_mut_ptr(),
            rows as i32,
            cols as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            for c in 0..cols {
                let v = x.data[r * cols + c] + bias.data[c];
                out.data[r * cols + c] = 1.0 / (1.0 + (-v).exp());
            }
        }
    }
    out
}

pub fn sigmoid_bias_bwd(y: &Buf, dy: &Buf, dbias: &mut Buf, rows: usize, cols: usize) -> Buf {
    let mut dx = Buf::uninit(rows * cols);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_sigmoid_bias_bwd_f32(
            y.as_ptr(),
            dy.as_ptr(),
            dx.as_mut_ptr(),
            dbias.as_mut_ptr(),
            rows as i32,
            cols as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            for c in 0..cols {
                let yi = y.data[r * cols + c];
                let dxi = dy.data[r * cols + c] * yi * (1.0 - yi);
                dx.data[r * cols + c] = dxi;
                dbias.data[c] += dxi;
            }
        }
    }
    dx
}

#[allow(clippy::too_many_arguments)]
pub fn lifting_landmark_attn_fwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    lift_w: &Buf,
    lift_pos: &Buf,
    lift_gamma: &Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    blk_sz: usize,
) -> (Buf, Buf, Buf, Buf, Buf) {
    let n_blk = seq_len / blk_sz;
    let mut kb = Buf::uninit(batch * n_blk * n_heads * head_dim);
    let mut vb = Buf::uninit(batch * n_blk * n_heads * head_dim);
    let mut pi = Buf::uninit(batch * n_blk * n_heads * blk_sz);
    let mut out = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut lse = Buf::uninit(batch * seq_len * n_heads);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_lifting_landmark_attn_fwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            lift_w.as_ptr(),
            lift_pos.as_ptr(),
            lift_gamma.as_ptr(),
            kb.as_mut_ptr(),
            vb.as_mut_ptr(),
            pi.as_mut_ptr(),
            out.as_mut_ptr(),
            lse.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
            blk_sz as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q, k, v, lift_w, lift_pos, lift_gamma, &mut kb, &mut vb, &mut pi, &mut out, &mut lse,
        );
    }
    (kb, vb, pi, out, lse)
}

#[allow(clippy::too_many_arguments)]
pub fn lifting_landmark_attn_bwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    kb: &Buf,
    vb: &Buf,
    pi: &Buf,
    lift_w: &Buf,
    lift_gamma: &Buf,
    out: &Buf,
    dout: &Buf,
    lse: &Buf,
    dk: &mut Buf,
    dv: &mut Buf,
    d_lift_w: &mut Buf,
    d_lift_pos: &mut Buf,
    d_lift_gamma: &mut Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    blk_sz: usize,
) -> Buf {
    let mut dq = Buf::uninit(batch * seq_len * n_heads * head_dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_lifting_landmark_attn_bwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            kb.as_ptr(),
            vb.as_ptr(),
            pi.as_ptr(),
            lift_w.as_ptr(),
            lift_gamma.as_ptr(),
            out.as_ptr(),
            dout.as_ptr(),
            lse.as_ptr(),
            dq.as_mut_ptr(),
            dk.as_mut_ptr(),
            dv.as_mut_ptr(),
            d_lift_w.as_mut_ptr(),
            d_lift_pos.as_mut_ptr(),
            d_lift_gamma.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
            blk_sz as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q,
            k,
            v,
            kb,
            vb,
            pi,
            lift_w,
            lift_gamma,
            out,
            dout,
            lse,
            dk,
            dv,
            d_lift_w,
            d_lift_pos,
            d_lift_gamma,
        );
    }
    dq
}

pub fn film_fwd(x: &Buf, gamma: &Buf, beta: &Buf, rows: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_film_fwd_f32(
            x.as_ptr(),
            gamma.as_ptr(),
            beta.as_ptr(),
            out.as_mut_ptr(),
            rows as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, gamma, beta, &mut out);
    }
    out
}

pub fn film_bwd(
    x: &Buf,
    gamma: &Buf,
    dout: &Buf,
    dgamma: &mut Buf,
    dbeta: &mut Buf,
    rows: usize,
    dim: usize,
) -> Buf {
    let mut dx = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_film_bwd_f32(
            x.as_ptr(),
            gamma.as_ptr(),
            dout.as_ptr(),
            dx.as_mut_ptr(),
            dgamma.as_mut_ptr(),
            dbeta.as_mut_ptr(),
            rows as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, gamma, dout, dgamma, dbeta, &mut dx);
    }
    dx
}

pub fn vec_scale_add_fwd(a: &Buf, b: &Buf, scale: &Buf, rows: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_vec_scale_add_fwd_f32(
            a.as_ptr(),
            b.as_ptr(),
            scale.as_ptr(),
            out.as_mut_ptr(),
            rows as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (a, b, scale, &mut out);
    }
    out
}

pub fn vec_scale_bwd(
    b: &Buf,
    scale: &Buf,
    dout: &Buf,
    dscale: &mut Buf,
    rows: usize,
    dim: usize,
) -> Buf {
    let mut db = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_vec_scale_bwd_f32(
            b.as_ptr(),
            scale.as_ptr(),
            dout.as_ptr(),
            db.as_mut_ptr(),
            dscale.as_mut_ptr(),
            rows as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (b, scale, dout, dscale, &mut db);
    }
    db
}

#[allow(dead_code)]
pub fn scale_rows_fwd(x: &Buf, w: &Buf, rows: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(rows * dim);
    if rows == 0 {
        return out;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_scale_rows_fwd_f32(
            x.as_ptr(),
            w.as_ptr(),
            out.as_mut_ptr(),
            rows as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, w, &mut out);
    }
    out
}

#[allow(dead_code)]
pub fn scale_rows_bwd(x: &Buf, w: &Buf, dout: &Buf, rows: usize, dim: usize) -> (Buf, Buf) {
    let mut dx = Buf::uninit(rows * dim);
    let mut dw = Buf::uninit(rows);
    if rows == 0 {
        return (dx, dw);
    }
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_scale_rows_bwd_f32(
            x.as_ptr(),
            w.as_ptr(),
            dout.as_ptr(),
            dx.as_mut_ptr(),
            dw.as_mut_ptr(),
            rows as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, w, dout, &mut dx, &mut dw);
    }
    (dx, dw)
}

pub fn split_halves(x: &Buf, rows: usize, half_d: usize) -> (Buf, Buf) {
    let mut x1 = Buf::uninit(rows * half_d);
    let mut x2 = Buf::uninit(rows * half_d);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_split_halves_f32(
            x.as_ptr(),
            x1.as_mut_ptr(),
            x2.as_mut_ptr(),
            rows as i32,
            half_d as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, &mut x1, &mut x2);
    }
    (x1, x2)
}

pub fn concat_halves(x1: &Buf, x2: &Buf, rows: usize, half_d: usize) -> Buf {
    let mut out = Buf::uninit(rows * 2 * half_d);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_concat_halves_f32(
            x1.as_ptr(),
            x2.as_ptr(),
            out.as_mut_ptr(),
            rows as i32,
            half_d as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x1, x2, &mut out);
    }
    out
}

pub fn pkm_fwd(
    s1: &Buf,
    s2: &Buf,
    val_bank: &Buf,
    u: &Buf,
    rows: usize,
    dim: usize,
    m: usize,
    r_rank: usize,
) -> (Buf, Buf, Buf) {
    let mut idx = Buf::uninit(rows * 8);
    let mut w = Buf::uninit(rows * 8);
    let mut out = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_pkm_fwd_f32(
            s1.as_ptr(),
            s2.as_ptr(),
            val_bank.as_ptr(),
            u.as_ptr(),
            idx.as_mut_ptr() as *mut i32,
            w.as_mut_ptr(),
            out.as_mut_ptr(),
            rows as i32,
            dim as i32,
            m as i32,
            r_rank as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (s1, s2, val_bank, u, &mut idx, &mut w, &mut out);
    }
    (idx, w, out)
}

#[allow(clippy::too_many_arguments)]
pub fn pkm_bwd(
    val_bank: &Buf,
    idx: &Buf,
    w: &Buf,
    u: &Buf,
    dout: &Buf,
    d_val_bank: &mut Buf,
    rows: usize,
    dim: usize,
    m: usize,
    r_rank: usize,
) -> (Buf, Buf, Buf) {
    let mut du = Buf::uninit(rows * r_rank);
    let mut ds1 = Buf::uninit(rows * m);
    let mut ds2 = Buf::uninit(rows * m);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_pkm_bwd_f32(
            val_bank.as_ptr(),
            idx.as_ptr() as *const i32,
            w.as_ptr(),
            u.as_ptr(),
            dout.as_ptr(),
            d_val_bank.as_mut_ptr(),
            du.as_mut_ptr(),
            ds1.as_mut_ptr(),
            ds2.as_mut_ptr(),
            rows as i32,
            dim as i32,
            m as i32,
            r_rank as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            val_bank, idx, w, u, dout, d_val_bank, &mut du, &mut ds1, &mut ds2,
        );
    }
    (du, ds1, ds2)
}
