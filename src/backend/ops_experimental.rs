use super::buf::Buf;
#[cfg(feature = "cuda")]
use super::ffi;

#[allow(clippy::too_many_arguments)]
pub fn moe_experts_fwd(
    h2: &Buf,
    tok_ids: &[i32],
    tok_wts: &[f32],
    offs: &[i32],
    w1: &[Buf],
    w2: &[Buf],
    rows: usize,
    dim: usize,
    d_e: usize,
) -> Buf {
    let mut ffn_out = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        let w1_ptrs: Vec<*const f32> = w1.iter().map(|b| b.as_ptr()).collect();
        let w2_ptrs: Vec<*const f32> = w2.iter().map(|b| b.as_ptr()).collect();
        ffi::galois_cuda_moe_experts_fwd_f32(
            h2.as_ptr(),
            tok_ids.as_ptr(),
            tok_wts.as_ptr(),
            offs.as_ptr(),
            w1_ptrs.as_ptr(),
            w2_ptrs.as_ptr(),
            ffn_out.as_mut_ptr(),
            rows as i32,
            dim as i32,
            d_e as i32,
            w1.len() as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (h2, tok_ids, tok_wts, offs, w1, w2, &mut ffn_out);
    }
    ffn_out
}

#[allow(clippy::too_many_arguments)]
pub fn moe_experts_bwd(
    h2: &Buf,
    dffn: &Buf,
    tok_ids: &[i32],
    tok_wts: &[f32],
    offs: &[i32],
    w1: &[Buf],
    w2: &[Buf],
    gw1: &mut [Buf],
    gw2: &mut [Buf],
    rows: usize,
    dim: usize,
    d_e: usize,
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
            h2.as_ptr(),
            dffn.as_ptr(),
            tok_ids.as_ptr(),
            tok_wts.as_ptr(),
            offs.as_ptr(),
            w1_ptrs.as_ptr(),
            w2_ptrs.as_ptr(),
            gw1_ptrs.as_ptr(),
            gw2_ptrs.as_ptr(),
            dh2.as_mut_ptr(),
            dw_host.as_mut_ptr(),
            rows as i32,
            dim as i32,
            d_e as i32,
            w1.len() as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            h2,
            dffn,
            tok_ids,
            tok_wts,
            offs,
            w1,
            w2,
            gw1,
            gw2,
            &mut dh2,
            &mut dw_host,
        );
    }
    (dh2, dw_host)
}

pub fn clifford3_fwd(u: &Buf, v: &Buf) -> Buf {
    let n_mv = u.len() / 8;
    let mut out = Buf::uninit(u.len());
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_clifford3_fwd_f32(u.as_ptr(), v.as_ptr(), out.as_mut_ptr(), n_mv as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (u, v, &mut out);
    }
    out
}

pub fn clifford3_bwd(u: &Buf, v: &Buf, dout: &Buf) -> (Buf, Buf) {
    let n_mv = u.len() / 8;
    let mut du = Buf::uninit(u.len());
    let mut dv = Buf::uninit(v.len());
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_clifford3_bwd_f32(
            u.as_ptr(),
            v.as_ptr(),
            dout.as_ptr(),
            du.as_mut_ptr(),
            dv.as_mut_ptr(),
            n_mv as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (u, v, dout, &mut du, &mut dv);
    }
    (du, dv)
}

pub fn quant2_per_row(w: &Buf, rows: usize, cols: usize) -> Buf {
    let mut wq = Buf::uninit(w.len());
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_quant2_per_row_f32(w.as_ptr(), wq.as_mut_ptr(), rows as i32, cols as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (w, &mut wq);
    }
    wq
}

pub fn ctx_gate_add_fwd(x: &Buf, h: &Buf, e: &Buf, scale: &Buf, rows: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_ctx_gate_add_fwd_f32(
            x.as_ptr(),
            h.as_ptr(),
            e.as_ptr(),
            scale.as_ptr(),
            out.as_mut_ptr(),
            rows as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, h, e, scale, &mut out);
    }
    out
}

pub fn ctx_gate_bwd(
    h: &Buf,
    e: &Buf,
    scale: &Buf,
    dout: &Buf,
    dscale: &mut Buf,
    rows: usize,
    dim: usize,
) -> (Buf, Buf) {
    let mut dh = Buf::uninit(rows * dim);
    let mut de = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_ctx_gate_bwd_f32(
            h.as_ptr(),
            e.as_ptr(),
            scale.as_ptr(),
            dout.as_ptr(),
            dh.as_mut_ptr(),
            de.as_mut_ptr(),
            dscale.as_mut_ptr(),
            rows as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (h, e, scale, dout, dscale, &mut dh, &mut de);
    }
    (dh, de)
}

pub fn hnet_ema_fwd(c_in: &Buf, p_sel: &Buf, seq_offs: &[i32], batch: usize, dim: usize) -> Buf {
    let mut c_bar = Buf::uninit(c_in.len());
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_hnet_ema_fwd_f32(
            c_in.as_ptr(),
            p_sel.as_ptr(),
            seq_offs.as_ptr(),
            c_bar.as_mut_ptr(),
            batch as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (c_in, p_sel, seq_offs, &mut c_bar);
    }
    c_bar
}

#[allow(clippy::too_many_arguments)]
pub fn hnet_ema_bwd(
    c_in: &Buf,
    c_bar: &Buf,
    p_sel: &Buf,
    seq_offs: &[i32],
    d_cbar: &Buf,
    batch: usize,
    n_sel: usize,
    dim: usize,
) -> (Buf, Buf) {
    let mut dc_in = Buf::uninit(c_in.len());
    let mut dp_sel = Buf::uninit(n_sel);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_hnet_ema_bwd_f32(
            c_in.as_ptr(),
            c_bar.as_ptr(),
            p_sel.as_ptr(),
            seq_offs.as_ptr(),
            d_cbar.as_ptr(),
            dc_in.as_mut_ptr(),
            dp_sel.as_mut_ptr(),
            batch as i32,
            n_sel as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            c_in,
            c_bar,
            p_sel,
            seq_offs,
            d_cbar,
            &mut dc_in,
            &mut dp_sel,
        );
    }
    (dc_in, dp_sel)
}

pub fn engram4_gather(tables: &[Buf], idx4: &[i32], rows: usize, hd: usize) -> Buf {
    let mut out = Buf::uninit(rows * 4 * hd);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_engram4_gather_f32(
            tables[0].as_ptr(),
            tables[1].as_ptr(),
            tables[2].as_ptr(),
            tables[3].as_ptr(),
            idx4.as_ptr(),
            out.as_mut_ptr(),
            rows as i32,
            hd as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (tables, idx4, &mut out);
    }
    out
}

pub fn engram4_scatter_add(gtables: &mut [Buf], idx4: &[i32], d_out: &Buf, rows: usize, hd: usize) {
    #[cfg(feature = "cuda")]
    unsafe {
        let (left, right) = gtables.split_at_mut(2);
        let (g0, g1) = left.split_at_mut(1);
        let (g2, g3) = right.split_at_mut(1);
        ffi::galois_cuda_engram4_scatter_add_f32(
            g0[0].as_mut_ptr(),
            g1[0].as_mut_ptr(),
            g2[0].as_mut_ptr(),
            g3[0].as_mut_ptr(),
            idx4.as_ptr(),
            d_out.as_ptr(),
            rows as i32,
            hd as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (gtables, idx4, d_out, rows, hd);
    }
}

pub fn pack_bf16(src: &Buf) -> (Buf, usize) {
    let n = src.len();
    let mut dst = Buf::uninit((n + 1) / 2);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_pack_bf16_f32(src.as_ptr(), dst.as_mut_ptr(), n);
    }
    #[cfg(not(feature = "cuda"))]
    {
        dst.copy_range_from(0, src, 0, dst.len());
    }
    (dst, n)
}

pub fn unpack_bf16(packed: &(Buf, usize)) -> Buf {
    let n = packed.1;
    let mut dst = Buf::uninit(n);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_unpack_bf16_f32(packed.0.as_ptr(), dst.as_mut_ptr(), n);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = packed;
    }
    dst
}

/// GPU-fused strictly causal byte surprisal: s_t = clamp(-log P(x_t | h_{t-1}), 0, 8).
/// Returns a host `Vec<f32>` of length batch * seq_len (256x less D2H than copying aux_logits).
pub fn byte_surprisal_causal(
    aux_logits: &Buf,
    tokens: &[usize],
    batch: usize,
    seq_len: usize,
) -> Vec<f32> {
    let rows = batch * seq_len;
    #[cfg(feature = "cuda")]
    {
        let mut out = Buf::uninit(rows);
        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        unsafe {
            ffi::galois_cuda_byte_surprisal_f32(
                aux_logits.as_ptr(),
                tok_i32.as_ptr(),
                out.as_mut_ptr(),
                batch as i32,
                seq_len as i32,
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
                for &v in logits {
                    if v > mx {
                        mx = v;
                    }
                }
                let mut sum_e = 0.0f32;
                for &v in logits {
                    sum_e += (v - mx).exp();
                }
                let tgt = tokens[row] & 0xFF;
                out[row] = (-(logits[tgt] - mx - (sum_e + 1e-12).ln())).clamp(0.0, 8.0);
            }
        }
        out
    }
}
