use super::buf::Buf;
#[cfg(feature = "cuda")]
use super::ffi;

#[allow(clippy::too_many_arguments)]
pub fn moe_experts_fwd(
    h2: &Buf, tok_ids: &[i32], tok_wts: &[f32], offs: &[i32],
    w1: &[Buf], w2: &[Buf], rows: usize, dim: usize, d_e: usize,
) -> Buf {
    let mut ffn_out = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        let w1_ptrs: Vec<*const f32> = w1.iter().map(|b| b.as_ptr()).collect();
        let w2_ptrs: Vec<*const f32> = w2.iter().map(|b| b.as_ptr()).collect();
        ffi::galois_cuda_moe_experts_fwd_f32(
            h2.as_ptr(), tok_ids.as_ptr(), tok_wts.as_ptr(), offs.as_ptr(),
            w1_ptrs.as_ptr(), w2_ptrs.as_ptr(), ffn_out.as_mut_ptr(),
            rows as i32, dim as i32, d_e as i32, w1.len() as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (h2, tok_ids, tok_wts, offs, w1, w2, &mut ffn_out); }
    ffn_out
}

#[allow(clippy::too_many_arguments)]
pub fn moe_experts_bwd(
    h2: &Buf, dffn: &Buf, tok_ids: &[i32], tok_wts: &[f32], offs: &[i32],
    w1: &[Buf], w2: &[Buf], gw1: &mut [Buf], gw2: &mut [Buf],
    rows: usize, dim: usize, d_e: usize,
) -> (Buf, Vec<f32>) {
    let total = *offs.last().unwrap_or(&0) as usize;
    let mut dh2 = Buf::uninit(rows * dim);
    let mut dw_host = vec![0.0f32; total];
    #[cfg(feature = "cuda")]
    unsafe {
        let w1_ptrs: Vec<*const f32> = w1.iter().map(|b| b.as_ptr()).collect();
        let w2_ptrs: Vec<*const f32> = w2.iter().map(|b| b.as_ptr()).collect();
        let gw1_ptrs: Vec<*mut f32> = gw1.iter_mut().map(|b| b.as_mut_ptr()).collect();
        let gw2_ptrs: Vec<*mut f32> = gw2.iter_mut().map(|b| b.as_mut_ptr()).collect();
        ffi::galois_cuda_moe_experts_bwd_f32(
            h2.as_ptr(), dffn.as_ptr(), tok_ids.as_ptr(), tok_wts.as_ptr(), offs.as_ptr(),
            w1_ptrs.as_ptr(), w2_ptrs.as_ptr(), gw1_ptrs.as_ptr(), gw2_ptrs.as_ptr(),
            dh2.as_mut_ptr(), dw_host.as_mut_ptr(),
            rows as i32, dim as i32, d_e as i32, w1.len() as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (h2, dffn, tok_ids, tok_wts, offs, w1, w2, gw1, gw2, &mut dh2, &mut dw_host); }
    (dh2, dw_host)
}

pub fn clifford3_fwd(u: &Buf, v: &Buf) -> Buf {
    let n_mv = u.len() / 8;
    let mut out = Buf::uninit(u.len());
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_clifford3_fwd_f32(u.as_ptr(), v.as_ptr(), out.as_mut_ptr(), n_mv as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (u, v, &mut out); }
    out
}

pub fn clifford3_bwd(u: &Buf, v: &Buf, dout: &Buf) -> (Buf, Buf) {
    let n_mv = u.len() / 8;
    let mut du = Buf::uninit(u.len());
    let mut dv = Buf::uninit(v.len());
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_clifford3_bwd_f32(u.as_ptr(), v.as_ptr(), dout.as_ptr(), du.as_mut_ptr(), dv.as_mut_ptr(), n_mv as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (u, v, dout, &mut du, &mut dv); }
    (du, dv)
}

pub fn quant2_per_row(w: &Buf, rows: usize, cols: usize) -> Buf {
    let mut wq = Buf::uninit(w.len());
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_quant2_per_row_f32(w.as_ptr(), wq.as_mut_ptr(), rows as i32, cols as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (w, &mut wq); }
    wq
}

pub fn ctx_gate_add_fwd(x: &Buf, h: &Buf, e: &Buf, scale: &Buf, rows: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_ctx_gate_add_fwd_f32(x.as_ptr(), h.as_ptr(), e.as_ptr(), scale.as_ptr(), out.as_mut_ptr(), rows as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, h, e, scale, &mut out); }
    out
}

pub fn ctx_gate_bwd(h: &Buf, e: &Buf, scale: &Buf, dout: &Buf, dscale: &mut Buf, rows: usize, dim: usize) -> (Buf, Buf) {
    let mut dh = Buf::uninit(rows * dim);
    let mut de = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_ctx_gate_bwd_f32(h.as_ptr(), e.as_ptr(), scale.as_ptr(), dout.as_ptr(), dh.as_mut_ptr(), de.as_mut_ptr(), dscale.as_mut_ptr(), rows as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (h, e, scale, dout, dscale, &mut dh, &mut de); }
    (dh, de)
}

pub fn causal_diff_fwd(x: &Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(batch * seq_len * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_causal_diff_fwd_f32(x.as_ptr(), out.as_mut_ptr(), batch as i32, seq_len as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, &mut out); }
    out
}

pub fn causal_diff_bwd(dout: &Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let mut dx = Buf::uninit(batch * seq_len * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_causal_diff_bwd_f32(dout.as_ptr(), dx.as_mut_ptr(), batch as i32, seq_len as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (dout, &mut dx); }
    dx
}

pub fn cos_boundary_fwd(q: &Buf, k: &Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let mut p = Buf::uninit(batch * seq_len);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_cos_boundary_fwd_f32(q.as_ptr(), k.as_ptr(), p.as_mut_ptr(), batch as i32, seq_len as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, &mut p); }
    p
}

pub fn cos_boundary_bwd(q: &Buf, k: &Buf, dp: &Buf, batch: usize, seq_len: usize, dim: usize) -> (Buf, Buf) {
    let mut dq = Buf::uninit(batch * seq_len * dim);
    let mut dk = Buf::uninit(batch * seq_len * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_cos_boundary_bwd_f32(q.as_ptr(), k.as_ptr(), dp.as_ptr(), dq.as_mut_ptr(), dk.as_mut_ptr(), batch as i32, seq_len as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, dp, &mut dq, &mut dk); }
    (dq, dk)
}

pub fn hnet_ema_fwd(c_in: &Buf, p_sel: &Buf, seq_offs: &[i32], batch: usize, dim: usize) -> Buf {
    let mut c_bar = Buf::uninit(c_in.len());
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_hnet_ema_fwd_f32(c_in.as_ptr(), p_sel.as_ptr(), seq_offs.as_ptr(), c_bar.as_mut_ptr(), batch as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (c_in, p_sel, seq_offs, &mut c_bar); }
    c_bar
}

#[allow(clippy::too_many_arguments)]
pub fn hnet_ema_bwd(c_in: &Buf, c_bar: &Buf, p_sel: &Buf, seq_offs: &[i32], d_cbar: &Buf, batch: usize, n_sel: usize, dim: usize) -> (Buf, Buf) {
    let mut dc_in = Buf::uninit(c_in.len());
    let mut dp_sel = Buf::uninit(n_sel);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_hnet_ema_bwd_f32(
            c_in.as_ptr(), c_bar.as_ptr(), p_sel.as_ptr(), seq_offs.as_ptr(),
            d_cbar.as_ptr(), dc_in.as_mut_ptr(), dp_sel.as_mut_ptr(),
            batch as i32, n_sel as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (c_in, c_bar, p_sel, seq_offs, d_cbar, &mut dc_in, &mut dp_sel); }
    (dc_in, dp_sel)
}

#[allow(clippy::too_many_arguments)]
pub fn adaptive_landmark_attn_fwd(
    q: &Buf, k: &Buf, v: &Buf, p_bnd: &Buf, chunk_id: &[i32], chunk_start: &[i32],
    batch: usize, seq_len: usize, n_blk: usize, n_heads: usize, head_dim: usize,
) -> (Buf, Buf, Buf, Buf, Buf) {
    let mut kb = Buf::uninit(batch * n_blk * n_heads * head_dim);
    let mut vb = Buf::uninit(batch * n_blk * n_heads * head_dim);
    let mut wsum = Buf::uninit(batch * n_blk);
    let mut out = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut lse = Buf::uninit(batch * seq_len * n_heads);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_adaptive_landmark_attn_fwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), p_bnd.as_ptr(),
            chunk_id.as_ptr(), chunk_start.as_ptr(),
            kb.as_mut_ptr(), vb.as_mut_ptr(), wsum.as_mut_ptr(), out.as_mut_ptr(), lse.as_mut_ptr(),
            batch as i32, seq_len as i32, n_blk as i32, n_heads as i32, head_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, p_bnd, chunk_id, chunk_start, &mut kb, &mut vb, &mut wsum, &mut out, &mut lse); }
    (kb, vb, wsum, out, lse)
}

#[allow(clippy::too_many_arguments)]
pub fn adaptive_landmark_attn_bwd(
    q: &Buf, k: &Buf, v: &Buf, p_bnd: &Buf, chunk_id: &[i32], chunk_start: &[i32],
    kb: &Buf, vb: &Buf, wsum: &Buf, out: &Buf, dout: &Buf, lse: &Buf,
    dk: &mut Buf, dv: &mut Buf, dp_bnd: &mut Buf,
    batch: usize, seq_len: usize, n_blk: usize, n_heads: usize, head_dim: usize,
) -> Buf {
    let mut dq = Buf::uninit(q.len());
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_adaptive_landmark_attn_bwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), p_bnd.as_ptr(),
            chunk_id.as_ptr(), chunk_start.as_ptr(), kb.as_ptr(), vb.as_ptr(), wsum.as_ptr(),
            out.as_ptr(), dout.as_ptr(), lse.as_ptr(),
            dq.as_mut_ptr(), dk.as_mut_ptr(), dv.as_mut_ptr(), dp_bnd.as_mut_ptr(),
            batch as i32, seq_len as i32, n_blk as i32, n_heads as i32, head_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, p_bnd, chunk_id, chunk_start, kb, vb, wsum, out, dout, lse, dk, dv, dp_bnd, &mut dq); }
    dq
}

pub fn mhc_pre_fwd(x: &Buf, h_pre: &[f32; 4], rows: usize, dim: usize) -> Buf {
    let mut x_in = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_mhc_pre_fwd_f32(x.as_ptr(), h_pre.as_ptr(), x_in.as_mut_ptr(), rows as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, h_pre, &mut x_in); }
    x_in
}

pub fn mhc_pre_bwd(x: &Buf, dx_in: &Buf, h_pre: &[f32; 4], dx: &mut Buf, rows: usize, dim: usize) -> [f32; 4] {
    let mut dh = [0.0f32; 4];
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_mhc_pre_bwd_f32(x.as_ptr(), dx_in.as_ptr(), h_pre.as_ptr(), dx.as_mut_ptr(), dh.as_mut_ptr(), rows as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, dx_in, h_pre, dx, &mut dh); }
    dh
}

pub fn mhc_post_fwd(x: &Buf, y: &Buf, h_and_hp: &[f32; 20], rows: usize, dim: usize) -> Buf {
    let mut x_new = Buf::uninit(rows * 4 * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_mhc_post_fwd_f32(x.as_ptr(), y.as_ptr(), h_and_hp.as_ptr(), x_new.as_mut_ptr(), rows as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, y, h_and_hp, &mut x_new); }
    x_new
}

pub fn mhc_post_bwd(x: &Buf, y: &Buf, dx_new: &Buf, h_and_hp: &[f32; 20], rows: usize, dim: usize) -> (Buf, Buf, [f32; 20]) {
    let mut dx = Buf::uninit(rows * 4 * dim);
    let mut dy = Buf::uninit(rows * dim);
    let mut dg = [0.0f32; 20];
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mhc_post_bwd_f32(
            x.as_ptr(), y.as_ptr(), dx_new.as_ptr(), h_and_hp.as_ptr(),
            dx.as_mut_ptr(), dy.as_mut_ptr(), dg.as_mut_ptr(), rows as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, y, dx_new, h_and_hp, &mut dx, &mut dy, &mut dg); }
    (dx, dy, dg)
}

pub fn mhc_pre_bwd_dev(x: &Buf, dx_in: &Buf, h_pre: &[f32; 4], dx: &mut Buf, grad_buf: &mut Buf, offset: usize, rows: usize, dim: usize) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mhc_pre_bwd_dev_f32(
            x.as_ptr(), dx_in.as_ptr(), h_pre.as_ptr(), dx.as_mut_ptr(),
            grad_buf.as_mut_ptr().add(offset), rows as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, dx_in, h_pre, dx, grad_buf, offset, rows, dim); }
}

pub fn mhc_post_bwd_dev(x: &Buf, y: &Buf, dx_new: &Buf, h_and_hp: &[f32; 20], grad_buf: &mut Buf, offset: usize, rows: usize, dim: usize) -> (Buf, Buf) {
    let mut dx = Buf::uninit(rows * 4 * dim);
    let mut dy = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mhc_post_bwd_dev_f32(
            x.as_ptr(), y.as_ptr(), dx_new.as_ptr(), h_and_hp.as_ptr(),
            dx.as_mut_ptr(), dy.as_mut_ptr(), grad_buf.as_mut_ptr().add(offset), rows as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, y, dx_new, h_and_hp, &mut dx, &mut dy, grad_buf, offset); }
    (dx, dy)
}

pub fn engram4_gather(tables: &[Buf], idx4: &[i32], rows: usize, hd: usize) -> Buf {
    let mut out = Buf::uninit(rows * 4 * hd);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_engram4_gather_f32(
            tables[0].as_ptr(), tables[1].as_ptr(), tables[2].as_ptr(), tables[3].as_ptr(),
            idx4.as_ptr(), out.as_mut_ptr(), rows as i32, hd as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (tables, idx4, &mut out); }
    out
}

pub fn engram4_scatter_add(gtables: &mut [Buf], idx4: &[i32], d_out: &Buf, rows: usize, hd: usize) {
    #[cfg(feature = "cuda")]
    unsafe {
        let (left, right) = gtables.split_at_mut(2);
        let (g0, g1) = left.split_at_mut(1);
        let (g2, g3) = right.split_at_mut(1);
        ffi::galois_cuda_engram4_scatter_add_f32(
            g0[0].as_mut_ptr(), g1[0].as_mut_ptr(), g2[0].as_mut_ptr(), g3[0].as_mut_ptr(),
            idx4.as_ptr(), d_out.as_ptr(), rows as i32, hd as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (gtables, idx4, d_out, rows, hd); }
}

pub fn pack_bf16(src: &Buf) -> (Buf, usize) {
    let n = src.len();
    let mut dst = Buf::uninit((n + 1) / 2);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_pack_bf16_f32(src.as_ptr(), dst.as_mut_ptr(), n); }
    #[cfg(not(feature = "cuda"))]
    { dst.copy_range_from(0, src, 0, dst.len()); }
    (dst, n)
}

pub fn unpack_bf16(packed: &(Buf, usize)) -> Buf {
    let n = packed.1;
    let mut dst = Buf::uninit(n);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_unpack_bf16_f32(packed.0.as_ptr(), dst.as_mut_ptr(), n); }
    #[cfg(not(feature = "cuda"))]
    { let _ = packed; }
    dst
}

pub fn linear_backward_bf16_x(dy: &Buf, x_bf16: &(Buf, usize), w: &Buf, dw: &mut Buf, m: usize, k: usize, n: usize) -> Buf {
    let mut dx = Buf::uninit(m * k);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_linear_bwd_x_bf16(dy.as_ptr(), x_bf16.0.as_ptr(), w.as_ptr(), dx.as_mut_ptr(), dw.as_mut_ptr(), m as i32, k as i32, n as i32);
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (dy, x_bf16, w, dw, &mut dx); }
    dx
}

pub fn mhc_pre_fwd_bf16(x_bf16: &Buf, h_pre: &[f32; 4], rows: usize, dim: usize) -> Buf {
    let mut x_in = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_mhc_pre_fwd_bf16(x_bf16.as_ptr(), h_pre.as_ptr(), x_in.as_mut_ptr(), rows as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x_bf16, h_pre, &mut x_in); }
    x_in
}

pub fn mhc_post_fwd_bf16(x_bf16: &Buf, y: &Buf, h_and_hp: &[f32; 20], rows: usize, dim: usize) -> Buf {
    let mut x_new_bf16 = Buf::uninit((rows * 4 * dim + 1) / 2);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_mhc_post_fwd_bf16(x_bf16.as_ptr(), y.as_ptr(), h_and_hp.as_ptr(), x_new_bf16.as_mut_ptr(), rows as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x_bf16, y, h_and_hp, &mut x_new_bf16); }
    x_new_bf16
}

pub fn mhc_pre_bwd_bf16(x_bf16: &Buf, dx_in: &Buf, h_pre: &[f32; 4], dx_bf16: &mut Buf, grad_buf: &mut Buf, offset: usize, rows: usize, dim: usize) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mhc_pre_bwd_bf16(
            x_bf16.as_ptr(), dx_in.as_ptr(), h_pre.as_ptr(), dx_bf16.as_mut_ptr(),
            grad_buf.as_mut_ptr().add(offset), rows as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x_bf16, dx_in, h_pre, dx_bf16, grad_buf, offset, rows, dim); }
}

pub fn mhc_post_bwd_bf16(x_bf16: &Buf, y: &Buf, dx_new_bf16: &Buf, h_and_hp: &[f32; 20], grad_buf: &mut Buf, offset: usize, rows: usize, dim: usize) -> (Buf, Buf) {
    let mut dx_bf16 = Buf::uninit((rows * 4 * dim + 1) / 2);
    let mut dy = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mhc_post_bwd_bf16(
            x_bf16.as_ptr(), y.as_ptr(), dx_new_bf16.as_ptr(), h_and_hp.as_ptr(),
            dx_bf16.as_mut_ptr(), dy.as_mut_ptr(), grad_buf.as_mut_ptr().add(offset), rows as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x_bf16, y, dx_new_bf16, h_and_hp, &mut dx_bf16, &mut dy, grad_buf, offset); }
    (dx_bf16, dy)
}

/// GPU-fused strictly causal byte surprisal: s_t = clamp(-log P(x_t | h_{t-1}), 0, 8).
/// Returns a host Vec<f32> of length batch * seq_len (256x less D2H than copying aux_logits).
pub fn byte_surprisal_causal(aux_logits: &Buf, tokens: &[usize], batch: usize, seq_len: usize) -> Vec<f32> {
    let rows = batch * seq_len;
    #[cfg(feature = "cuda")]
    {
        let mut out = Buf::uninit(rows);
        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        unsafe {
            ffi::galois_cuda_byte_surprisal_f32(
                aux_logits.as_ptr(), tok_i32.as_ptr(), out.as_mut_ptr(),
                batch as i32, seq_len as i32,
            );
        }
        out.to_vec()
    }
    #[cfg(not(feature = "cuda"))]
    {
        let mut out = vec![0.0f32; rows];
        for bi in 0..batch {
            let base = bi * seq_len;
            for t in 1..seq_len {
                let row = base + t;
                let off = (row - 1) * 256;
                let logits = &aux_logits.data[off..off + 256];
                let mut mx = f32::NEG_INFINITY;
                for &v in logits { if v > mx { mx = v; } }
                let mut sum_e = 0.0f32;
                for &v in logits { sum_e += (v - mx).exp(); }
                let tgt = tokens[row] & 0xFF;
                out[row] = (-(logits[tgt] - mx - (sum_e + 1e-12).ln())).clamp(0.0, 8.0);
            }
        }
        out
    }
}

/// Hadamard-Monarch FFN forward (BF16 Tensor Core StridedBatched):
/// x2_inout += FWHT( BlockDiag(W2) * ReLU^2( BlockDiag(W1) * FWHT(h2) ) )
/// Returns `(z_bf16, u_bf16)` packed as f32 buffers (half length).
pub fn monarch_ffn_fwd_bf16(
    h2: &Buf, w1: &Buf, w2: &Buf, x2_inout: &mut Buf,
    rows: usize, d: usize, g: usize, h_g: usize,
) -> (Buf, Buf) {
    let mut z_bf16 = Buf::uninit((rows * d + 1) / 2);
    let mut u_bf16 = Buf::uninit((g * rows * h_g + 1) / 2);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_monarch_ffn_fwd_bf16(
            h2.as_ptr(), w1.as_ptr(), w2.as_ptr(),
            x2_inout.as_mut_ptr(), z_bf16.as_mut_ptr(), u_bf16.as_mut_ptr(),
            rows as i32, d as i32, g as i32, h_g as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (h2, w1, w2, x2_inout, &mut z_bf16, &mut u_bf16); }
    (z_bf16, u_bf16)
}

pub fn monarch_ffn_bwd_bf16(
    dx2: &Buf, z_bf16: &Buf, u_bf16: &Buf,
    w1: &Buf, w2: &Buf, gw1: &mut Buf, gw2: &mut Buf,
    rows: usize, d: usize, g: usize, h_g: usize,
) -> Buf {
    let mut dh2 = Buf::uninit(rows * d);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_monarch_ffn_bwd_bf16(
            dx2.as_ptr(), z_bf16.as_ptr(), u_bf16.as_ptr(),
            w1.as_ptr(), w2.as_ptr(),
            dh2.as_mut_ptr(), gw1.as_mut_ptr(), gw2.as_mut_ptr(),
            rows as i32, d as i32, g as i32, h_g as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (dx2, z_bf16, u_bf16, w1, w2, gw1, gw2, &mut dh2); }
    dh2
}

pub fn monarch_linear_fwd_bf16(
    x_in: &Buf, w: &Buf, x_inout: &mut Buf, rows: usize, d: usize, g: usize,
) -> Buf {
    let mut z_bf16 = Buf::uninit((rows * d + 1) / 2);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_monarch_linear_fwd_bf16(
            x_in.as_ptr(), w.as_ptr(), x_inout.as_mut_ptr(), z_bf16.as_mut_ptr(),
            rows as i32, d as i32, g as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x_in, w, x_inout, &mut z_bf16); }
    z_bf16
}

pub fn monarch_linear_bwd_bf16(
    dout: &Buf, z_bf16: &Buf, w: &Buf, gw: &mut Buf, rows: usize, d: usize, g: usize,
) -> Buf {
    let mut dx = Buf::uninit(rows * d);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_monarch_linear_bwd_bf16(
            dout.as_ptr(), z_bf16.as_ptr(), w.as_ptr(),
            dx.as_mut_ptr(), gw.as_mut_ptr(),
            rows as i32, d as i32, g as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (dout, z_bf16, w, gw, &mut dx); }
    dx
}

pub struct HMonMoeTape {
    pub z_pack_bf16: Buf,
    pub u_pack_bf16: Buf,
    pub y_pack_bf16: Buf,
    pub tok_route: Buf, // i32 bit-stored in f32 Buf
    pub tok_gate: Buf,
    pub slot_tok: Buf,  // i32 bit-stored in f32 Buf
    pub cap: usize,
}

pub fn hmon_moe_ffn_fwd_bf16(
    h2: &Buf, w1: &Buf, w2: &Buf, w_r: &Buf, b_r: &mut Buf, x2_inout: &mut Buf,
    rows: usize, d: usize, g: usize, e_sub: usize, h_e: usize, update_bias: bool,
) -> HMonMoeTape {
    let d_g = d / g;
    let total_ge = g * e_sub;
    let cap = ((((rows * 11 + 8 * e_sub - 1) / (8 * e_sub)) + 63) / 64 * 64).max(64);
    let mut z_pack_bf16 = Buf::uninit((total_ge * cap * d_g + 1) / 2);
    let mut u_pack_bf16 = Buf::uninit((total_ge * cap * h_e + 1) / 2);
    let mut y_pack_bf16 = Buf::uninit((total_ge * cap * d_g + 1) / 2);
    let mut tok_route = Buf::uninit(rows * g);
    let mut tok_gate = Buf::uninit(rows * g);
    let mut slot_tok = Buf::uninit(total_ge * cap);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_hmon_moe_ffn_fwd_bf16(
            h2.as_ptr(), w1.as_ptr(), w2.as_ptr(), w_r.as_ptr(),
            b_r.as_mut_ptr(), x2_inout.as_mut_ptr(),
            z_pack_bf16.as_mut_ptr(), u_pack_bf16.as_mut_ptr(), y_pack_bf16.as_mut_ptr(),
            tok_route.as_mut_ptr() as *mut i32, tok_gate.as_mut_ptr(), slot_tok.as_mut_ptr() as *mut i32,
            rows as i32, d as i32, g as i32, e_sub as i32, h_e as i32, cap as i32,
            if update_bias { 1 } else { 0 },
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (h2, w1, w2, w_r, b_r, x2_inout, update_bias); }
    HMonMoeTape { z_pack_bf16, u_pack_bf16, y_pack_bf16, tok_route, tok_gate, slot_tok, cap }
}

pub fn hmon_moe_ffn_bwd_bf16(
    dx2: &Buf, tape: &HMonMoeTape, w1: &Buf, w2: &Buf, w_r: &Buf,
    gw1: &mut Buf, gw2: &mut Buf, gw_r: &mut Buf,
    rows: usize, d: usize, g: usize, e_sub: usize, h_e: usize,
) -> Buf {
    let mut dh2 = Buf::uninit(rows * d);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_hmon_moe_ffn_bwd_bf16(
            dx2.as_ptr(),
            tape.z_pack_bf16.as_ptr(), tape.u_pack_bf16.as_ptr(), tape.y_pack_bf16.as_ptr(),
            tape.tok_route.as_ptr() as *const i32, tape.tok_gate.as_ptr(), tape.slot_tok.as_ptr() as *const i32,
            w1.as_ptr(), w2.as_ptr(), w_r.as_ptr(),
            dh2.as_mut_ptr(), gw1.as_mut_ptr(), gw2.as_mut_ptr(), gw_r.as_mut_ptr(),
            rows as i32, d as i32, g as i32, e_sub as i32, h_e as i32, tape.cap as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (dx2, tape, w1, w2, w_r, gw1, gw2, gw_r, &mut dh2); }
    dh2
}

pub fn phasor_pack_fwd(x: &Buf, omega: &Buf, span_start: &[i32], span_end: &[i32], total_slots: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(total_slots * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_phasor_pack_fwd_f32(
            x.as_ptr(), omega.as_ptr(), span_start.as_ptr(), span_end.as_ptr(),
            out.as_mut_ptr(), total_slots as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, omega, span_start, span_end, &mut out); }
    out
}

pub fn phasor_pack_bwd(
    x: &Buf, omega: &Buf, span_start: &[i32], span_end: &[i32],
    dout: &Buf, dx_inout: &mut Buf, domega_inout: &mut Buf, total_slots: usize, dim: usize,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_phasor_pack_bwd_f32(
            x.as_ptr(), omega.as_ptr(), span_start.as_ptr(), span_end.as_ptr(),
            dout.as_ptr(), dx_inout.as_mut_ptr(), domega_inout.as_mut_ptr(),
            total_slots as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, omega, span_start, span_end, dout, dx_inout, domega_inout, total_slots, dim); }
}

pub fn phasor_unbind_fwd(c_in: &Buf, omega: &Buf, chunk_of_tok: &[i32], chunk_pos: &[i32], rows: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_phasor_unbind_fwd_f32(
            c_in.as_ptr(), omega.as_ptr(), chunk_of_tok.as_ptr(), chunk_pos.as_ptr(),
            out.as_mut_ptr(), rows as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (c_in, omega, chunk_of_tok, chunk_pos, &mut out); }
    out
}

pub fn phasor_unbind_bwd(
    c_in: &Buf, omega: &Buf, dec_start: &[i32], dec_end: &[i32],
    dout: &Buf, domega_inout: &mut Buf, total_slots: usize, dim: usize,
) -> Buf {
    let mut dc_in = Buf::uninit(total_slots * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_phasor_unbind_bwd_f32(
            c_in.as_ptr(), omega.as_ptr(), dec_start.as_ptr(), dec_end.as_ptr(),
            dout.as_ptr(), dc_in.as_mut_ptr(), domega_inout.as_mut_ptr(),
            total_slots as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (c_in, omega, dec_start, dec_end, dout, domega_inout, &mut dc_in); }
    dc_in
}

#[allow(clippy::too_many_arguments)]
pub fn pixel_pack_fwd(
    tokens: &[i32], byte_emb: &Buf, eraw: &Buf,
    batch: usize, seq_len: usize, m_pad: usize, m_act: usize, k: usize, d_b: usize, d_e: usize,
) -> Buf {
    let mut out = Buf::uninit(batch * m_pad * k * (d_b + d_e));
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_pixel_pack_fwd_f32(
            tokens.as_ptr(), byte_emb.as_ptr(), eraw.as_ptr(), out.as_mut_ptr(),
            batch as i32, seq_len as i32, m_pad as i32, m_act as i32, k as i32, d_b as i32, d_e as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (tokens, byte_emb, eraw, m_act, &mut out); }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn pixel_pack_bwd(
    d_pack: &Buf, tokens: &[i32], g_byte_emb: &mut Buf, d_eraw_inout: &mut Buf,
    batch: usize, seq_len: usize, m_pad: usize, m_act: usize, k: usize, d_b: usize, d_e: usize,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_pixel_pack_bwd_f32(
            d_pack.as_ptr(), tokens.as_ptr(), g_byte_emb.as_mut_ptr(), d_eraw_inout.as_mut_ptr(),
            batch as i32, seq_len as i32, m_pad as i32, m_act as i32, k as i32, d_b as i32, d_e as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (d_pack, tokens, g_byte_emb, d_eraw_inout, batch, seq_len, m_pad, m_act, k, d_b, d_e); }
}

#[allow(clippy::too_many_arguments)]
pub fn pixel_cond_fwd(
    z_slot: &Buf, e_cond: &Buf, cond_emb: &Buf, targets: &[i32],
    batch: usize, seq_len: usize, m_pad: usize, k: usize, d_h: usize,
) -> Buf {
    let mut out = Buf::uninit(batch * seq_len * d_h);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_pixel_cond_fwd_f32(
            z_slot.as_ptr(), e_cond.as_ptr(), cond_emb.as_ptr(), targets.as_ptr(),
            out.as_mut_ptr(), batch as i32, seq_len as i32, m_pad as i32, k as i32, d_h as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (z_slot, e_cond, cond_emb, targets, m_pad, k, &mut out); }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn pixel_cond_bwd(
    du: &Buf, z_slot: &Buf, e_cond: &Buf, cond_emb: &Buf, targets: &[i32],
    g_cond_emb: &mut Buf,
    batch: usize, seq_len: usize, m_pad: usize, k: usize, d_h: usize,
) -> (Buf, Buf) {
    let mut dz_slot = Buf::uninit(batch * m_pad * k * d_h);
    let mut de_cond = Buf::uninit(batch * seq_len * d_h);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_pixel_cond_bwd_f32(
            du.as_ptr(), z_slot.as_ptr(), e_cond.as_ptr(), cond_emb.as_ptr(), targets.as_ptr(),
            dz_slot.as_mut_ptr(), de_cond.as_mut_ptr(), g_cond_emb.as_mut_ptr(),
            batch as i32, seq_len as i32, m_pad as i32, k as i32, d_h as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (du, z_slot, e_cond, cond_emb, targets, g_cond_emb, &mut dz_slot, &mut de_cond); }
    (dz_slot, de_cond)
}

#[allow(clippy::too_many_arguments)]
pub fn comm_pool_fwd(x: &Buf, w: &Buf, batch: usize, seq_len: usize, m: usize, k: usize, d: usize) -> Buf {
    let mut out = Buf::uninit(batch * m * d);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_comm_pool_fwd_f32(x.as_ptr(), w.as_ptr(), out.as_mut_ptr(), batch as i32, seq_len as i32, m as i32, k as i32, d as i32);
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, w, seq_len, k, &mut out); }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn comm_pool_bwd(dout: &Buf, x: &Buf, w: &Buf, gw: &mut Buf, batch: usize, seq_len: usize, m: usize, k: usize, d: usize) -> Buf {
    let mut dx = Buf::uninit(batch * seq_len * d);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_comm_pool_bwd_f32(dout.as_ptr(), x.as_ptr(), w.as_ptr(), dx.as_mut_ptr(), gw.as_mut_ptr(), batch as i32, seq_len as i32, m as i32, k as i32, d as i32);
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (dout, x, w, gw, m, k, &mut dx); }
    dx
}

#[allow(clippy::too_many_arguments)]
pub fn comm_bcast_fwd(a: &Buf, w: &Buf, batch: usize, seq_len: usize, m: usize, k: usize, d: usize) -> Buf {
    let mut out = Buf::uninit(batch * seq_len * d);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_comm_bcast_fwd_f32(a.as_ptr(), w.as_ptr(), out.as_mut_ptr(), batch as i32, seq_len as i32, m as i32, k as i32, d as i32);
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (a, w, m, k, &mut out); }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn comm_bcast_bwd(dout: &Buf, a: &Buf, w: &Buf, gw: &mut Buf, batch: usize, seq_len: usize, m: usize, k: usize, d: usize) -> Buf {
    let mut da = Buf::uninit(batch * m * d);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_comm_bcast_bwd_f32(dout.as_ptr(), a.as_ptr(), w.as_ptr(), da.as_mut_ptr(), gw.as_mut_ptr(), batch as i32, seq_len as i32, m as i32, k as i32, d as i32);
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (dout, a, w, gw, seq_len, k, &mut da); }
    da
}

pub fn add_row_vec_fwd(x: &Buf, vec: &Buf, rows: usize, d: usize) -> Buf {
    let mut out = Buf::uninit(rows * d);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_add_row_vec_fwd_f32(x.as_ptr(), vec.as_ptr(), out.as_mut_ptr(), rows as i32, d as i32);
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, vec, &mut out); }
    out
}

pub fn add_row_vec_bwd(dout: &Buf, gvec: &mut Buf, rows: usize, d: usize) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_add_row_vec_bwd_f32(dout.as_ptr(), gvec.as_mut_ptr(), rows as i32, d as i32);
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (dout, gvec, rows, d); }
}

/// Causal Request-Board forward (S=16 slots, HD=64, checkpoint stride=4).
/// Returns `(out, ckpt_k, ckpt_v, ckpt_o)`.
#[allow(clippy::too_many_arguments)]
pub fn reqboard_fwd(
    rk: &Buf, rv: &Buf, ak: &Buf, post_logit: &Buf, res_logit: &Buf,
    batch: usize, seq_len: usize, n_heads: usize,
) -> (Buf, Buf, Buf, Buf) {
    let n_ckpt = (seq_len + 3) / 4;
    let bh = batch * n_heads;
    let mut out = Buf::uninit(batch * seq_len * n_heads * 64);
    let mut ckpt_k = Buf::uninit(bh * n_ckpt * 16 * 64);
    let mut ckpt_v = Buf::uninit(bh * n_ckpt * 16 * 64);
    let mut ckpt_o = Buf::uninit(bh * n_ckpt * 16);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_reqboard_fwd_f32(
            rk.as_ptr(), rv.as_ptr(), ak.as_ptr(),
            post_logit.as_ptr(), res_logit.as_ptr(),
            out.as_mut_ptr(), ckpt_k.as_mut_ptr(), ckpt_v.as_mut_ptr(), ckpt_o.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, n_ckpt as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (rk, rv, ak, post_logit, res_logit, &mut out, &mut ckpt_k, &mut ckpt_v, &mut ckpt_o); }
    (out, ckpt_k, ckpt_v, ckpt_o)
}

/// Causal Request-Board exact BPTT backward.
/// Returns `(drk, drv, dak, dpost_logit, dres_logit)`.
#[allow(clippy::too_many_arguments)]
pub fn reqboard_bwd(
    dout: &Buf, rk: &Buf, rv: &Buf, ak: &Buf, post_logit: &Buf, res_logit: &Buf,
    ckpt_k: &Buf, ckpt_v: &Buf, ckpt_o: &Buf,
    batch: usize, seq_len: usize, n_heads: usize,
) -> (Buf, Buf, Buf, Buf, Buf) {
    let n_ckpt = (seq_len + 3) / 4;
    let rows_d = batch * seq_len * n_heads * 64;
    let rows_h = batch * seq_len * n_heads;
    let mut drk = Buf::uninit(rows_d);
    let mut drv = Buf::uninit(rows_d);
    let mut dak = Buf::uninit(rows_d);
    let mut dpost_logit = Buf::uninit(rows_h);
    let mut dres_logit = Buf::uninit(rows_h);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_reqboard_bwd_f32(
            dout.as_ptr(), rk.as_ptr(), rv.as_ptr(), ak.as_ptr(),
            post_logit.as_ptr(), res_logit.as_ptr(),
            ckpt_k.as_ptr(), ckpt_v.as_ptr(), ckpt_o.as_ptr(),
            drk.as_mut_ptr(), drv.as_mut_ptr(), dak.as_mut_ptr(),
            dpost_logit.as_mut_ptr(), dres_logit.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, n_ckpt as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (dout, rk, rv, ak, post_logit, res_logit, ckpt_k, ckpt_v, ckpt_o, &mut drk, &mut drv, &mut dak, &mut dpost_logit, &mut dres_logit); }
    (drk, drv, dak, dpost_logit, dres_logit)
}

/// Block-TopK Request-Response: causal Top-4 routing + pair gather.
/// Returns `(idx_buf_as_f32, w_route, pair_in)`. (`idx_buf` stores raw `i32` bits in a `Buf`.)
#[allow(clippy::too_many_arguments)]
pub fn block_rr_route_gather_fwd(
    h: &Buf, h_k: &Buf, r_src: &Buf, r_q: &Buf,
    batch: usize, m: usize, ds: usize,
) -> (Buf, Buf, Buf) {
    let bm4 = batch * m * 4;
    let mut idx_buf = Buf::uninit(bm4);
    let mut w_route = Buf::uninit(bm4);
    let mut pair_in = Buf::uninit(bm4 * 2 * ds);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_block_rr_route_gather_fwd_f32(
            h.as_ptr(), h_k.as_ptr(), r_src.as_ptr(), r_q.as_ptr(),
            idx_buf.as_mut_ptr() as *mut i32, w_route.as_mut_ptr(), pair_in.as_mut_ptr(),
            batch as i32, m as i32, ds as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (h, h_k, r_src, r_q, &mut idx_buf, &mut w_route, &mut pair_in); }
    (idx_buf, w_route, pair_in)
}

#[allow(clippy::too_many_arguments)]
pub fn block_rr_route_gather_bwd(
    d_pair_in: &Buf, d_w_route: &Buf, idx_buf: &Buf, w_route: &Buf,
    h_k: &Buf, r_q: &Buf, batch: usize, m: usize, ds: usize,
) -> (Buf, Buf, Buf, Buf) {
    let n = batch * m * ds;
    let mut dh = Buf::zeros(n);
    let mut dh_k = Buf::zeros(n);
    let mut dr_src = Buf::zeros(n);
    let mut dr_q = Buf::zeros(n);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_block_rr_route_gather_bwd_f32(
            d_pair_in.as_ptr(), d_w_route.as_ptr(), idx_buf.as_ptr() as *const i32, w_route.as_ptr(),
            h_k.as_ptr(), r_q.as_ptr(),
            dh.as_mut_ptr(), dh_k.as_mut_ptr(), dr_src.as_mut_ptr(), dr_q.as_mut_ptr(),
            batch as i32, m as i32, ds as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (d_pair_in, d_w_route, idx_buf, w_route, h_k, r_q, &mut dh, &mut dh_k, &mut dr_src, &mut dr_q); }
    (dh, dh_k, dr_src, dr_q)
}

#[allow(clippy::too_many_arguments)]
pub fn block_rr_read_fwd(
    tq: &Buf, ans: &Buf, w_route: &Buf, idx_buf: &Buf,
    batch: usize, seq_len: usize, m: usize, p: usize, ds: usize,
) -> (Buf, Buf) {
    let mut out = Buf::uninit(batch * seq_len * ds);
    let mut alpha = Buf::uninit(batch * seq_len * 4);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_block_rr_read_fwd_f32(
            tq.as_ptr(), ans.as_ptr(), w_route.as_ptr(), idx_buf.as_ptr() as *const i32,
            out.as_mut_ptr(), alpha.as_mut_ptr(),
            batch as i32, seq_len as i32, m as i32, p as i32, ds as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (tq, ans, w_route, idx_buf, m, p, &mut out, &mut alpha); }
    (out, alpha)
}

#[allow(clippy::too_many_arguments)]
pub fn block_rr_read_bwd(
    dout: &Buf, tq: &Buf, ans: &Buf, w_route: &Buf, alpha: &Buf, idx_buf: &Buf,
    batch: usize, seq_len: usize, m: usize, p: usize, ds: usize,
) -> (Buf, Buf, Buf) {
    let mut dtq = Buf::uninit(batch * seq_len * ds);
    let mut dans = Buf::zeros(batch * m * 4 * ds);
    let mut dw_route = Buf::zeros(batch * m * 4);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_block_rr_read_bwd_f32(
            dout.as_ptr(), tq.as_ptr(), ans.as_ptr(), w_route.as_ptr(),
            alpha.as_ptr(), idx_buf.as_ptr() as *const i32,
            dtq.as_mut_ptr(), dans.as_mut_ptr(), dw_route.as_mut_ptr(),
            batch as i32, seq_len as i32, m as i32, p as i32, ds as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (dout, tq, ans, w_route, alpha, idx_buf, p, &mut dtq, &mut dans, &mut dw_route); }
    (dtq, dans, dw_route)
}


