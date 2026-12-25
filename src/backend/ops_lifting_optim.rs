use super::buf::Buf;
#[cfg(feature = "cuda")]
use super::ffi;

pub fn adamw_step(
    p: &mut Buf,
    g: &Buf,
    m: &mut Buf,
    v: &mut Buf,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    wd: f32,
    step: usize,
    gscale: f32,
) {
    let bc1 = 1.0 - beta1.powi(step as i32);
    let bc2 = 1.0 - beta2.powi(step as i32);
    let n = p.len();
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_adamw_f32(
            p.as_mut_ptr(),
            g.as_ptr(),
            m.as_mut_ptr(),
            v.as_mut_ptr(),
            n as i32,
            lr,
            beta1,
            beta2,
            eps,
            wd,
            bc1,
            bc2,
            gscale,
        );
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
        ffi::galois_cuda_qkv_merge_f32(
            dq.as_ptr(),
            dk.as_ptr(),
            dv.as_ptr(),
            out.as_mut_ptr(),
            rows as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for t in 0..rows {
            let base = t * 3 * dim;
            out.data[base..base + dim].copy_from_slice(&dq.data[t * dim..(t + 1) * dim]);
            out.data[base + dim..base + 2 * dim].copy_from_slice(&dk.data[t * dim..(t + 1) * dim]);
            out.data[base + 2 * dim..base + 3 * dim]
                .copy_from_slice(&dv.data[t * dim..(t + 1) * dim]);
        }
    }
    out
}

pub fn embed_backward(dout: &Buf, tokens: &[usize], dtable: &mut Buf, dim: usize) {
    #[cfg(feature = "cuda")]
    {
        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        unsafe {
            ffi::galois_cuda_embed_bwd_f32(
                dout.as_ptr(),
                tok_i32.as_ptr(),
                dtable.as_mut_ptr(),
                tokens.len() as i32,
                dim as i32,
            );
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
    dout: &Buf,
    delta_c: &Buf,
    even_gate: &Buf,
    d_delta_c: &mut Buf,
    d_even_gate: &mut Buf,
    d_even_bias: &mut Buf,
    d_odd_bias: &mut Buf,
    batch: usize,
    seq_len: usize,
    n_pairs: usize,
    dim: usize,
) -> (Buf, Buf) {
    let mut dx_even = Buf::uninit(batch * n_pairs * dim);
    let mut dx_odd_out = Buf::uninit(batch * n_pairs * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_interleave_bwd_batched_f32(
            dout.as_ptr(),
            delta_c.as_ptr(),
            even_gate.as_ptr(),
            dx_even.as_mut_ptr(),
            dx_odd_out.as_mut_ptr(),
            d_delta_c.as_mut_ptr(),
            d_even_gate.as_mut_ptr(),
            d_even_bias.as_mut_ptr(),
            d_odd_bias.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_pairs as i32,
            dim as i32,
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

pub fn merge_even_odd_batched(
    xe: &Buf,
    xo: &Buf,
    out: &mut Buf,
    batch: usize,
    seq_len: usize,
    n_pairs: usize,
    dim: usize,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_merge_even_odd_batched_f32(
            xe.as_ptr(),
            xo.as_ptr(),
            out.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_pairs as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for b in 0..batch {
            let bo = b * seq_len * dim;
            let bp = b * n_pairs * dim;
            for k in 0..n_pairs {
                out.data[bo + (2 * k) * dim..bo + (2 * k + 1) * dim]
                    .copy_from_slice(&xe.data[bp + k * dim..bp + (k + 1) * dim]);
                out.data[bo + (2 * k + 1) * dim..bo + (2 * k + 2) * dim]
                    .copy_from_slice(&xo.data[bp + k * dim..bp + (k + 1) * dim]);
            }
        }
    }
}

pub fn scaled_diff_backward(
    a: &Buf,
    b: &Buf,
    scale: &Buf,
    dout: &Buf,
    dscale: &mut Buf,
    rows: usize,
    dim: usize,
) -> Buf {
    let mut da = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_scaled_diff_bwd_f32(
            a.as_ptr(),
            b.as_ptr(),
            scale.as_ptr(),
            dout.as_ptr(),
            da.as_mut_ptr(),
            dscale.as_mut_ptr(),
            rows as i32,
            dim as i32,
        );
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
    dy_tail: &Buf,
    last_dc: &Buf,
    even_gate: &Buf,
    d_last_dc: &mut Buf,
    d_even_gate: &mut Buf,
    d_even_bias: &mut Buf,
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

pub fn head_gate_fwd(
    x: &Buf,
    gate_logits: &Buf,
    rows: usize,
    n_heads: usize,
    head_dim: usize,
) -> Buf {
    let mut out = Buf::uninit(rows * n_heads * head_dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_head_gate_fwd_f32(
            x.as_ptr(),
            gate_logits.as_ptr(),
            out.as_mut_ptr(),
            rows as i32,
            n_heads as i32,
            head_dim as i32,
        );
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

pub fn head_gate_bwd(
    x: &Buf,
    gate_logits: &Buf,
    dout: &Buf,
    rows: usize,
    n_heads: usize,
    head_dim: usize,
) -> (Buf, Buf) {
    let mut dx = Buf::uninit(rows * n_heads * head_dim);
    let mut dgate = Buf::uninit(rows * n_heads);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_head_gate_bwd_f32(
            x.as_ptr(),
            gate_logits.as_ptr(),
            dout.as_ptr(),
            dx.as_mut_ptr(),
            dgate.as_mut_ptr(),
            rows as i32,
            n_heads as i32,
            head_dim as i32,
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

pub fn prepend_token_batched(
    x: &Buf,
    init_tok: &Buf,
    batch: usize,
    seq_len: usize,
    dim: usize,
) -> Buf {
    let mut out = Buf::uninit(batch * (seq_len + 1) * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_prepend_token_batched_f32(
            x.as_ptr(),
            init_tok.as_ptr(),
            out.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let l1 = seq_len + 1;
        for b in 0..batch {
            out.data[(b * l1) * dim..(b * l1 + 1) * dim].copy_from_slice(&init_tok.data[0..dim]);
            out.data[(b * l1 + 1) * dim..(b * l1 + l1) * dim]
                .copy_from_slice(&x.data[b * seq_len * dim..(b + 1) * seq_len * dim]);
        }
    }
    out
}

pub fn slice_drop_first_batched(
    x: &Buf,
    mut d_init_opt: Option<&mut Buf>,
    batch: usize,
    seq_len: usize,
    dim: usize,
) -> Buf {
    let mut out = Buf::uninit(batch * seq_len * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        let di_ptr = d_init_opt
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        ffi::galois_cuda_slice_drop_first_batched_f32(
            x.as_ptr(),
            out.as_mut_ptr(),
            di_ptr,
            batch as i32,
            seq_len as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let l1 = seq_len + 1;
        for b in 0..batch {
            out.data[b * seq_len * dim..(b + 1) * seq_len * dim]
                .copy_from_slice(&x.data[(b * l1 + 1) * dim..(b * l1 + l1) * dim]);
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
        ffi::galois_cuda_prepend_zero_batched_f32(
            x.as_ptr(),
            out.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let l1 = seq_len + 1;
        for b in 0..batch {
            for d in 0..dim {
                out.data[(b * l1) * dim + d] = 0.0;
            }
            out.data[(b * l1 + 1) * dim..(b * l1 + l1) * dim]
                .copy_from_slice(&x.data[b * seq_len * dim..(b + 1) * seq_len * dim]);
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
    unsafe {
        ffi::galois_cuda_vram_used_mb()
    }
    #[cfg(not(feature = "cuda"))]
    {
        0.0
    }
}

#[cfg(feature = "cuda")]
pub use super::ffi::CudaAdamWDesc;

#[cfg(not(feature = "cuda"))]
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CudaAdamWDesc {
    pub p: *mut f32,
    pub g: *const f32,
    pub m: *mut f32,
    pub v: *mut f32,
    pub bf16_w: *mut std::ffi::c_void,
    pub n: i32,
    pub lr: f32,
    pub wd: f32,
    pub use_aux_norm: i32,
    pub start_blk: i32,
    pub _pad: i32,
}

impl CudaAdamWDesc {
    #[inline]
    pub fn new(
        p: &mut Buf,
        g: &Buf,
        m: &mut Buf,
        v: &mut Buf,
        lr: f32,
        wd: f32,
        use_aux_norm: i32,
    ) -> Self {
        Self {
            p: p.as_mut_ptr(),
            g: g.as_ptr(),
            m: m.as_mut_ptr(),
            v: v.as_mut_ptr(),
            bf16_w: std::ptr::null_mut(),
            n: p.len() as i32,
            lr,
            wd,
            use_aux_norm,
            start_blk: 0,
            _pad: 0,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn linear_backward_accum(
    dy: &Buf,
    x: &Buf,
    w: &Buf,
    dx_inout: &mut Buf,
    dw: &mut Buf,
    m: usize,
    k: usize,
    n: usize,
    dx_beta: f32,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_linear_bwd_accum_f32(
            dy.as_ptr(),
            x.as_ptr(),
            w.as_ptr(),
            dx_inout.as_mut_ptr(),
            dw.as_mut_ptr(),
            m as i32,
            k as i32,
            n as i32,
            dx_beta,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        if dx_beta == 0.0 {
            dx_inout.data[..m * k].fill(0.0);
        } else if (dx_beta - 1.0).abs() > 1e-8 {
            for v in &mut dx_inout.data[..m * k] {
                *v *= dx_beta;
            }
        }
        for i in 0..m {
            let dyr = &dy.data[i * n..(i + 1) * n];
            let xr = &x.data[i * k..(i + 1) * k];
            let dxr = &mut dx_inout.data[i * k..(i + 1) * k];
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
}

pub fn multi_zero_grad(grads: &mut [&mut Buf]) {
    #[cfg(feature = "cuda")]
    {
        let mut ptrs = Vec::with_capacity(grads.len());
        let mut lens = Vec::with_capacity(grads.len());
        for g in grads.iter_mut() {
            ptrs.push(g.as_mut_ptr());
            lens.push(g.len() as i32);
        }
        unsafe {
            ffi::galois_cuda_multi_zero_f32(ptrs.as_ptr(), lens.as_ptr(), ptrs.len() as i32);
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        for g in grads.iter_mut() {
            g.zero_fill();
        }
    }
}

#[inline]
pub fn multi_zero_ptrs(ptrs: &[*mut f32], lens: &[i32]) {
    #[cfg(feature = "cuda")]
    if !ptrs.is_empty() {
        unsafe {
            ffi::galois_cuda_multi_zero_f32(ptrs.as_ptr(), lens.as_ptr(), ptrs.len() as i32);
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (ptrs, lens);
        unimplemented!("multi_zero_ptrs requires --features cuda");
    }
}

/// Opaque device-side pointer to `[main_norm_sq, aux_norm_sq]` produced by [`multi_grad_norm2_ptrs`].
/// Wrapping the raw pointer prevents arbitrary pointer forgery across the safe backend API.
#[derive(Clone, Copy)]
pub struct DeviceNormSqPtr(*const f32);

impl DeviceNormSqPtr {
    #[cfg(feature = "cuda")]
    #[inline]
    pub(crate) fn as_ptr(self) -> *const f32 {
        self.0
    }

    /// Returns a pointer to the auxiliary slot (`norm_sq_dev[1]`) of the 2-element
    /// `[main_norm_sq, aux_norm_sq]` device buffer returned by [`multi_grad_norm2_ptrs`].
    #[inline]
    pub fn aux(self) -> Self {
        #[cfg(feature = "cuda")]
        unsafe {
            Self(self.0.add(1))
        }
        #[cfg(not(feature = "cuda"))]
        {
            self
        }
    }
}

#[inline]
pub fn multi_grad_norm2_ptrs(
    main_ptrs: &[*const f32],
    main_lens: &[i32],
    aux_ptrs: &[*const f32],
    aux_lens: &[i32],
) -> DeviceNormSqPtr {
    #[cfg(feature = "cuda")]
    unsafe {
        let dev_ptr = ffi::galois_cuda_grad_norm2_dev_ptr();
        ffi::galois_cuda_multi_grad_norm2_f32(
            main_ptrs.as_ptr(),
            main_lens.as_ptr(),
            main_ptrs.len() as i32,
            aux_ptrs.as_ptr(),
            aux_lens.as_ptr(),
            aux_ptrs.len() as i32,
            dev_ptr as *mut f32,
        );
        DeviceNormSqPtr(dev_ptr)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (main_ptrs, main_lens, aux_ptrs, aux_lens);
        unimplemented!("multi_grad_norm2_ptrs requires --features cuda");
    }
}

#[inline]
pub fn read_grad_norm2(grad_scale: f32) -> (f32, f32) {
    #[cfg(feature = "cuda")]
    unsafe {
        let (mut m, mut a) = (0.0f32, 0.0f32);
        ffi::galois_cuda_read_grad_norm2_f32(&mut m, &mut a);
        (
            m.max(0.0).sqrt() * grad_scale,
            a.max(0.0).sqrt() * grad_scale,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = grad_scale;
        (0.0, 0.0)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn multi_adamw_clipped(
    descs: &[CudaAdamWDesc],
    norm_sq_dev_ptr: DeviceNormSqPtr,
    beta1: f32,
    beta2: f32,
    eps: f32,
    step: usize,
    grad_scale: f32,
    max_grad_norm: f32,
    aux_weight: f32,
    aux_max_norm: f32,
) {
    #[cfg(feature = "cuda")]
    {
        if descs.is_empty() {
            return;
        }
        let st = step.max(1) as i32;
        let (bc1, bc2) = (1.0 - beta1.powi(st), 1.0 - beta2.powi(st));
        unsafe {
            ffi::galois_cuda_multi_adamw_f32(
                descs.as_ptr(),
                descs.len() as i32,
                norm_sq_dev_ptr.as_ptr(),
                beta1,
                beta2,
                eps,
                bc1,
                bc2,
                grad_scale,
                max_grad_norm,
                aux_weight,
                aux_max_norm,
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            descs,
            norm_sq_dev_ptr,
            beta1,
            beta2,
            eps,
            step,
            grad_scale,
            max_grad_norm,
            aux_weight,
            aux_max_norm,
        );
        unimplemented!("multi_adamw_clipped requires --features cuda");
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn multi_adamw_clipped_bc(
    descs: &[CudaAdamWDesc],
    norm_sq_dev_ptr: DeviceNormSqPtr,
    beta1: f32,
    beta2: f32,
    eps: f32,
    bc1: f32,
    bc2: f32,
    grad_scale: f32,
    max_grad_norm: f32,
    aux_weight: f32,
    aux_max_norm: f32,
) {
    #[cfg(feature = "cuda")]
    {
        if descs.is_empty() {
            return;
        }
        unsafe {
            ffi::galois_cuda_multi_adamw_f32(
                descs.as_ptr(),
                descs.len() as i32,
                norm_sq_dev_ptr.as_ptr(),
                beta1,
                beta2,
                eps,
                bc1.max(1e-6),
                bc2.max(1e-6),
                grad_scale,
                max_grad_norm,
                aux_weight,
                aux_max_norm,
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            descs,
            norm_sq_dev_ptr,
            beta1,
            beta2,
            eps,
            bc1,
            bc2,
            grad_scale,
            max_grad_norm,
            aux_weight,
            aux_max_norm,
        );
        unimplemented!("multi_adamw_clipped_bc requires --features cuda");
    }
}

#[inline]
pub fn rc_muon_reset_telemetry() {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_rc_muon_reset_telemetry();
    }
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
    {
        (1.0, 0.0, 0.0)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn rc_muon_step_batched_clipped_ex(
    p_ptrs: &[*mut f32],
    g_ptrs: &[*const f32],
    m_ptrs: &[*mut f32],
    v_ptrs: &[*mut f32],
    rows: usize,
    cols: usize,
    lr: f32,
    wd_base_lr: f32,
    wd: f32,
    dtau: f32,
    norm_sq_dev_ptr: DeviceNormSqPtr,
    grad_scale: f32,
    max_grad_norm: f32,
    g_is_bf16: bool,
    m_is_bf16: bool,
) {
    #[cfg(feature = "cuda")]
    {
        if p_ptrs.is_empty() {
            return;
        }
        unsafe {
            ffi::galois_cuda_rc_muon_batched_clipped_ex(
                p_ptrs.as_ptr(),
                g_ptrs.as_ptr() as *const *const _,
                m_ptrs.as_ptr() as *const *mut _,
                v_ptrs.as_ptr(),
                p_ptrs.len() as i32,
                rows as i32,
                cols as i32,
                lr,
                wd_base_lr,
                wd,
                dtau,
                norm_sq_dev_ptr.as_ptr(),
                grad_scale,
                max_grad_norm,
                i32::from(g_is_bf16),
                i32::from(m_is_bf16),
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            p_ptrs,
            g_ptrs,
            m_ptrs,
            v_ptrs,
            rows,
            cols,
            lr,
            wd_base_lr,
            wd,
            dtau,
            norm_sq_dev_ptr,
            grad_scale,
            max_grad_norm,
            g_is_bf16,
            m_is_bf16,
        );
        unimplemented!("rc_muon_step_batched_clipped_ex requires --features cuda");
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn rc_muon_step_multi_dtau_clipped_ex(
    p_ptrs: &[*mut f32],
    g_ptrs: &[*const f32],
    m_ptrs: &[*mut f32],
    v_ptrs: &[*mut f32],
    dtau_slice: &[f32],
    rows: usize,
    cols: usize,
    lr: f32,
    wd_base_lr: f32,
    wd: f32,
    rc_mode: i32,
    norm_sq_dev_ptr: DeviceNormSqPtr,
    grad_scale: f32,
    max_grad_norm: f32,
    g_is_bf16: bool,
    m_is_bf16: bool,
) {
    #[cfg(feature = "cuda")]
    {
        if p_ptrs.is_empty() {
            return;
        }
        debug_assert_eq!(p_ptrs.len(), dtau_slice.len());
        unsafe {
            ffi::galois_cuda_rc_muon_multi_dtau_clipped_ex(
                p_ptrs.as_ptr(),
                g_ptrs.as_ptr() as *const *const _,
                m_ptrs.as_ptr() as *const *mut _,
                v_ptrs.as_ptr(),
                dtau_slice.as_ptr(),
                p_ptrs.len() as i32,
                rows as i32,
                cols as i32,
                lr,
                wd_base_lr,
                wd,
                rc_mode,
                norm_sq_dev_ptr.as_ptr(),
                grad_scale,
                max_grad_norm,
                i32::from(g_is_bf16),
                i32::from(m_is_bf16),
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            p_ptrs,
            g_ptrs,
            m_ptrs,
            v_ptrs,
            dtau_slice,
            rows,
            cols,
            lr,
            wd_base_lr,
            wd,
            rc_mode,
            norm_sq_dev_ptr,
            grad_scale,
            max_grad_norm,
            g_is_bf16,
            m_is_bf16,
        );
        unimplemented!("rc_muon_step_multi_dtau_clipped_ex requires --features cuda");
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn normuon_step_batched_clipped_ex(
    p_ptrs: &[*mut f32],
    g_ptrs: &[*const f32],
    m_ptrs: &[*mut f32],
    v_ptrs: &[*mut f32],
    rows: usize,
    cols: usize,
    lr: f32,
    wd: f32,
    step: usize,
    norm_sq_dev_ptr: DeviceNormSqPtr,
    grad_scale: f32,
    max_grad_norm: f32,
    g_is_bf16: bool,
    m_is_bf16: bool,
) {
    #[cfg(feature = "cuda")]
    {
        if p_ptrs.is_empty() {
            return;
        }
        let (beta1, beta2) = (0.95f32, 0.95f32);
        let bc2 = 1.0 - beta2.powi(step.max(1) as i32);
        unsafe {
            ffi::galois_cuda_normuon_batched_clipped_ex(
                p_ptrs.as_ptr(),
                g_ptrs.as_ptr() as *const *const _,
                m_ptrs.as_ptr() as *const *mut _,
                v_ptrs.as_ptr(),
                p_ptrs.len() as i32,
                rows as i32,
                cols as i32,
                lr,
                beta1,
                beta2,
                wd,
                bc2,
                norm_sq_dev_ptr.as_ptr(),
                grad_scale,
                max_grad_norm,
                i32::from(g_is_bf16),
                i32::from(m_is_bf16),
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            p_ptrs,
            g_ptrs,
            m_ptrs,
            v_ptrs,
            rows,
            cols,
            lr,
            wd,
            step,
            norm_sq_dev_ptr,
            grad_scale,
            max_grad_norm,
            g_is_bf16,
            m_is_bf16,
        );
        unimplemented!("normuon_step_batched_clipped_ex requires --features cuda");
    }
}
