use super::buf::Buf;
#[cfg(feature = "cuda")]
use super::ffi;

// Flagship Fast Training Pipeline Wrappers (flagship_train_fast.cu)
// =============================================================================

pub fn ffn_relu2_nores_fwd_bf16(
    h2: &Buf,
    w1: &Buf,
    w2: &Buf,
    rows: usize,
    d: usize,
    w: usize,
) -> (Buf, Buf) {
    #[cfg(feature = "cuda")]
    {
        let (mut f2, mut u) = (Buf::uninit(rows * d), Buf::uninit((rows * w + 1) / 2));
        unsafe {
            ffi::galois_cuda_ffn_relu2_nores_fwd_bf16(
                h2.as_ptr(),
                w1.as_ptr(),
                w2.as_ptr(),
                f2.as_mut_ptr(),
                u.as_mut_ptr() as *mut _,
                rows as i32,
                d as i32,
                w as i32,
            );
        }
        (f2, u)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let f1 = super::linear(h2, w1, rows, d, w);
        let fa = super::relu2(&f1);
        let f2 = super::linear(&fa, w2, rows, w, d);
        (f2, f1)
    }
}

pub fn linear_backward_opt_bf16g(
    dy: &Buf,
    x: &Buf,
    w: &Buf,
    dw: &mut Buf,
    m: usize,
    k: usize,
    n: usize,
    dw_is_bf16: bool,
) -> Buf {
    #[cfg(feature = "cuda")]
    if dw_is_bf16 {
        let mut dx = Buf::uninit(m * k);
        unsafe {
            ffi::galois_cuda_linear_bwd_bf16g(
                dy.as_ptr(),
                x.as_ptr(),
                w.as_ptr(),
                dx.as_mut_ptr(),
                dw.as_mut_ptr() as *mut _,
                m as i32,
                k as i32,
                n as i32,
            );
        }
        return dx;
    }
    let _ = dw_is_bf16;
    super::linear_backward(dy, x, w, dw, m, k, n)
}

#[allow(clippy::too_many_arguments)]
pub fn ffn_relu2_nores_bwd_bf16_ex(
    df2: &Buf,
    h2: &Buf,
    u: &Buf,
    w1: &Buf,
    w2: &Buf,
    gw1: &mut Buf,
    gw2: &mut Buf,
    rows: usize,
    d: usize,
    w: usize,
    gw_is_bf16: bool,
) -> Buf {
    #[cfg(feature = "cuda")]
    {
        let mut dh2 = Buf::uninit(rows * d);
        unsafe {
            ffi::galois_cuda_ffn_relu2_nores_bwd_bf16_ex(
                df2.as_ptr(),
                h2.as_ptr(),
                u.as_ptr() as *const _,
                w1.as_ptr(),
                w2.as_ptr(),
                dh2.as_mut_ptr(),
                gw1.as_mut_ptr() as *mut _,
                gw2.as_mut_ptr() as *mut _,
                rows as i32,
                d as i32,
                w as i32,
                i32::from(gw_is_bf16),
            );
        }
        dh2
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = gw_is_bf16;
        let fa = super::relu2(u);
        let dfa = super::linear_backward(df2, &fa, w2, gw2, rows, w, d);
        let df1 = super::relu2_backward(u, &dfa);
        super::linear_backward(&df1, h2, w1, gw1, rows, d, w)
    }
}

pub fn rmsnorm_add(x: &Buf, w: &Buf, residual: &Buf, rows: usize, dim: usize, eps: f32) -> Buf {
    #[cfg(feature = "cuda")]
    {
        let mut out = Buf::uninit(rows * dim);
        unsafe {
            ffi::galois_cuda_rmsnorm_add_fwd_f32(
                x.as_ptr(),
                w.as_ptr(),
                residual.as_ptr(),
                out.as_mut_ptr(),
                rows as i32,
                dim as i32,
                eps,
            );
        }
        out
    }
    #[cfg(not(feature = "cuda"))]
    {
        let xn = super::rmsnorm(x, w, rows, dim, eps);
        super::axpy(residual, &xn, 1.0)
    }
}

pub fn multi_linear_fwd_bf16(
    x: &Buf,
    ws: &[(&Buf, usize)],
    os: &mut [(&mut Buf, usize)],
    rows: usize,
    in_d: usize,
) {
    #[cfg(feature = "cuda")]
    {
        let (mut wp, mut wd) = ([core::ptr::null(); 12], [0i32; 12]);
        let (mut op, mut od) = ([core::ptr::null_mut(); 12], [0i32; 12]);
        for (i, (w, d)) in ws.iter().enumerate() {
            wp[i] = w.as_ptr();
            wd[i] = *d as i32;
        }
        for (j, (o, d)) in os.iter_mut().enumerate() {
            op[j] = o.as_mut_ptr();
            od[j] = *d as i32;
        }
        unsafe {
            ffi::galois_cuda_multi_linear_fwd_bf16(
                x.as_ptr(),
                ws.len() as i32,
                wp.as_ptr(),
                wd.as_ptr(),
                os.len() as i32,
                op.as_ptr(),
                od.as_ptr(),
                rows as i32,
                in_d as i32,
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let tot: usize = ws.iter().map(|(_, d)| *d).sum();
        let mut cat = vec![0.0f32; rows * tot];
        let mut col_off = 0usize;
        for (w, d) in ws {
            let y = super::linear(x, w, rows, in_d, *d);
            for r in 0..rows {
                cat[r * tot + col_off..r * tot + col_off + *d]
                    .copy_from_slice(&y.data[r * *d..(r + 1) * *d]);
            }
            col_off += *d;
        }
        let mut out_off = 0usize;
        for (o, d) in os {
            for r in 0..rows {
                o.data[r * *d..(r + 1) * *d]
                    .copy_from_slice(&cat[r * tot + out_off..r * tot + out_off + *d]);
            }
            out_off += *d;
        }
    }
}

pub fn multi_linear_bwd_bf16(
    x: &Buf,
    wg: &mut [(&Buf, &mut Buf, usize)],
    douts: &[(&Buf, usize)],
    dx: &mut Buf,
    dx_beta: f32,
    rows: usize,
    in_d: usize,
) {
    multi_linear_bwd_bf16_ex(x, wg, douts, dx, dx_beta, rows, in_d, 0);
}

#[allow(clippy::too_many_arguments)]
pub fn multi_linear_bwd_bf16_ex(
    x: &Buf,
    wg: &mut [(&Buf, &mut Buf, usize)],
    douts: &[(&Buf, usize)],
    dx: &mut Buf,
    dx_beta: f32,
    rows: usize,
    in_d: usize,
    dw_bf16_mask: u32,
) {
    #[cfg(feature = "cuda")]
    {
        let (mut wp, mut dwp, mut wd) = (
            [core::ptr::null(); 12],
            [core::ptr::null_mut(); 12],
            [0i32; 12],
        );
        let (mut dop, mut dod) = ([core::ptr::null(); 12], [0i32; 12]);
        for (i, (w, dw, d)) in wg.iter_mut().enumerate() {
            wp[i] = w.as_ptr();
            dwp[i] = dw.as_mut_ptr();
            wd[i] = *d as i32;
        }
        for (j, (db, d)) in douts.iter().enumerate() {
            dop[j] = db.as_ptr();
            dod[j] = *d as i32;
        }
        unsafe {
            ffi::galois_cuda_multi_linear_bwd_bf16_ex(
                x.as_ptr(),
                wg.len() as i32,
                wp.as_ptr(),
                dwp.as_ptr(),
                wd.as_ptr(),
                douts.len() as i32,
                dop.as_ptr(),
                dod.as_ptr(),
                dx.as_mut_ptr(),
                dx_beta,
                rows as i32,
                in_d as i32,
                dw_bf16_mask,
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = dw_bf16_mask;
        if dx_beta == 0.0 {
            dx.data[..rows * in_d].fill(0.0);
        } else if (dx_beta - 1.0).abs() > 1e-8 {
            for v in &mut dx.data[..rows * in_d] {
                *v *= dx_beta;
            }
        }
        let tot: usize = douts.iter().map(|(_, d)| *d).sum();
        let mut dy_cat = vec![0.0f32; rows * tot];
        let mut off = 0usize;
        for (db, d) in douts {
            for r in 0..rows {
                dy_cat[r * tot + off..r * tot + off + *d]
                    .copy_from_slice(&db.data[r * *d..(r + 1) * *d]);
            }
            off += *d;
        }
        let mut w_off = 0usize;
        for (w, dw, d) in wg {
            let mut dy_s = Buf::zeros(rows * *d);
            for r in 0..rows {
                dy_s.data[r * *d..(r + 1) * *d]
                    .copy_from_slice(&dy_cat[r * tot + w_off..r * tot + w_off + *d]);
            }
            super::linear_backward_accum(&dy_s, x, w, dx, dw, rows, in_d, *d, 1.0);
            w_off += *d;
        }
    }
}

pub fn stage_tokens_targets_reuse(
    tokens: &[usize],
    targets: &[usize],
    vocab_valid: usize,
    tok_s: &mut Vec<i32>,
    tgt_s: &mut Vec<i32>,
) -> usize {
    tok_s.clear();
    tgt_s.clear();
    let mut vm = 0usize;
    for (&tk, &tg) in tokens.iter().zip(targets.iter()) {
        tok_s.push(tk as i32);
        if tg < vocab_valid {
            vm += 1;
            tgt_s.push(tg as i32);
        } else {
            tgt_s.push(-1);
        }
    }
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_stage_tokens_targets(tok_s.as_ptr(), tgt_s.as_ptr(), tokens.len() as i32);
    }
    vm
}

pub fn embed_lookup_staged(
    tbl: &Buf,
    tokens: &[usize],
    rows: usize,
    dim: usize,
    vocab: usize,
) -> Buf {
    #[cfg(feature = "cuda")]
    {
        let _ = tokens;
        let mut out = Buf::uninit(rows * dim);
        unsafe {
            ffi::galois_cuda_embed_lookup_staged_f32(
                tbl.as_ptr(),
                out.as_mut_ptr(),
                rows as i32,
                dim as i32,
                vocab as i32,
            );
        }
        out
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (rows, vocab);
        super::embed_lookup(tbl, tokens, dim)
    }
}

pub fn embed_bwd_staged(
    dout: &Buf,
    tokens: &[usize],
    dtbl: &mut Buf,
    rows: usize,
    dim: usize,
    vocab: usize,
) {
    #[cfg(feature = "cuda")]
    {
        let _ = tokens;
        unsafe {
            ffi::galois_cuda_embed_bwd_staged_f32(
                dout.as_ptr(),
                dtbl.as_mut_ptr(),
                rows as i32,
                dim as i32,
                vocab as i32,
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (rows, vocab);
        super::embed_backward(dout, tokens, dtbl, dim);
    }
}

pub fn engram4_build_and_gather_4tbl_staged(
    tables: &[Buf],
    tokens: &[usize],
    batch: usize,
    seq_len: usize,
    hd: usize,
    slots: usize,
) -> Buf {
    #[cfg(feature = "cuda")]
    {
        let _ = tokens;
        let mut out = Buf::uninit(batch * seq_len * 4 * hd);
        unsafe {
            ffi::galois_cuda_engram4_build_and_gather_4tbl_f32(
                tables[0].as_ptr(),
                tables[1].as_ptr(),
                tables[2].as_ptr(),
                tables[3].as_ptr(),
                out.as_mut_ptr(),
                batch as i32,
                seq_len as i32,
                hd as i32,
                slots as i32,
            );
        }
        out
    }
    #[cfg(not(feature = "cuda"))]
    {
        let rows = batch * seq_len;
        let mask = (slots - 1) as u64;
        let mut idx4 = vec![0i32; 4 * rows];
        for bi in 0..batch {
            let base = bi * seq_len;
            for t in 0..seq_len {
                let row = base + t;
                let b0 = tokens[row] as u64;
                let b1 = if t >= 1 { tokens[row - 1] as u64 } else { 256 };
                let b2 = if t >= 2 { tokens[row - 2] as u64 } else { 257 };
                let b3 = if t >= 3 { tokens[row - 3] as u64 } else { 258 };
                let b4 = if t >= 4 { tokens[row - 4] as u64 } else { 259 };
                let b5 = if t >= 5 { tokens[row - 5] as u64 } else { 260 };
                let v2 = ((b1 & 0xFF) << 8) | (b0 & 0xFF);
                let v3 = (b2.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ b1.wrapping_mul(0xBF58_476D_1CE4_E5B9)
                    ^ b0.wrapping_mul(0x94D0_49BB_1331_11EB))
                .wrapping_mul(0xD6E8_FEB8_6659_FD93);
                let v4 = ((b3 << 24) | (b2 << 16) | (b1 << 8) | b0)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                let v6 = (((b5 << 40) | (b4 << 32) | (b3 << 24) | (b2 << 16) | (b1 << 8) | b0)
                    .wrapping_mul(0x94D0_49BB_1331_11EB)
                    ^ 0xA076_1D64_78BD_642F)
                    .wrapping_mul(0xE703_7ED1_A0B4_28DB);
                idx4[row] = (v2 & mask) as i32;
                idx4[rows + row] = ((v3 >> 16) & mask) as i32;
                idx4[2 * rows + row] = ((v4 >> 16) & mask) as i32;
                idx4[3 * rows + row] = ((v6 >> 16) & mask) as i32;
            }
        }
        super::engram4_gather(tables, &idx4, rows, hd)
    }
}

pub fn engram4_scatter_add_4tbl_staged(
    g_tables: &mut [Buf],
    tokens: &[usize],
    dout: &Buf,
    batch: usize,
    seq_len: usize,
    hd: usize,
    slots: usize,
) {
    #[cfg(feature = "cuda")]
    {
        let _ = (tokens, slots);
        let rows = batch * seq_len;
        let (g0, rest) = g_tables.split_at_mut(1);
        let (g1, rest) = rest.split_at_mut(1);
        let (g2, g3) = rest.split_at_mut(1);
        unsafe {
            ffi::galois_cuda_engram4_scatter_add_staged_4tbl_f32(
                dout.as_ptr(),
                g0[0].as_mut_ptr(),
                g1[0].as_mut_ptr(),
                g2[0].as_mut_ptr(),
                g3[0].as_mut_ptr(),
                rows as i32,
                hd as i32,
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let rows = batch * seq_len;
        let mask = (slots - 1) as u64;
        let mut idx4 = vec![0i32; 4 * rows];
        for bi in 0..batch {
            let base = bi * seq_len;
            for t in 0..seq_len {
                let row = base + t;
                let b0 = tokens[row] as u64;
                let b1 = if t >= 1 { tokens[row - 1] as u64 } else { 256 };
                let b2 = if t >= 2 { tokens[row - 2] as u64 } else { 257 };
                let b3 = if t >= 3 { tokens[row - 3] as u64 } else { 258 };
                let b4 = if t >= 4 { tokens[row - 4] as u64 } else { 259 };
                let b5 = if t >= 5 { tokens[row - 5] as u64 } else { 260 };
                let v2 = ((b1 & 0xFF) << 8) | (b0 & 0xFF);
                let v3 = (b2.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ b1.wrapping_mul(0xBF58_476D_1CE4_E5B9)
                    ^ b0.wrapping_mul(0x94D0_49BB_1331_11EB))
                .wrapping_mul(0xD6E8_FEB8_6659_FD93);
                let v4 = ((b3 << 24) | (b2 << 16) | (b1 << 8) | b0)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                let v6 = (((b5 << 40) | (b4 << 32) | (b3 << 24) | (b2 << 16) | (b1 << 8) | b0)
                    .wrapping_mul(0x94D0_49BB_1331_11EB)
                    ^ 0xA076_1D64_78BD_642F)
                    .wrapping_mul(0xE703_7ED1_A0B4_28DB);
                idx4[row] = (v2 & mask) as i32;
                idx4[rows + row] = ((v3 >> 16) & mask) as i32;
                idx4[2 * rows + row] = ((v4 >> 16) & mask) as i32;
                idx4[3 * rows + row] = ((v6 >> 16) & mask) as i32;
            }
        }
        super::engram4_scatter_add(g_tables, &idx4, dout, rows, hd);
    }
}

pub fn router1_prep_into(
    h_aux: &Buf,
    w_aux: &Buf,
    w_r1: Option<&Buf>,
    tokens: &[usize],
    batch: usize,
    seq_len: usize,
    dl: usize,
    out: &mut Vec<f32>,
) {
    let rows = batch * seq_len;
    out.resize(if w_r1.is_some() { rows * 5 } else { rows }, 0.0);
    #[cfg(feature = "cuda")]
    {
        let _ = tokens;
        unsafe {
            ffi::galois_cuda_router1_prep_f32(
                h_aux.as_ptr(),
                w_aux.as_ptr(),
                w_r1.map_or(core::ptr::null(), |b| b.as_ptr()),
                out.as_mut_ptr(),
                batch as i32,
                seq_len as i32,
                dl as i32,
                w_r1.is_some() as i32,
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let aux_lg = super::linear(h_aux, w_aux, rows, dl, 256);
        let surp = super::byte_surprisal_causal(&aux_lg, tokens, batch, seq_len);
        out[..rows].copy_from_slice(&surp);
        if let Some(wr) = w_r1 {
            let p4 = super::linear(h_aux, wr, rows, dl, 4);
            out[rows..rows * 5].copy_from_slice(&p4.data[..rows * 4]);
        }
    }
}

pub fn aux_ce_bwd_from_cached(
    h_aux: &Buf,
    w_aux: &Buf,
    targets: &[usize],
    gw_aux: &mut Buf,
    rows: usize,
    dl: usize,
    grad_mult: f32,
) -> Buf {
    #[cfg(feature = "cuda")]
    {
        let _ = targets;
        let mut dh_aux = Buf::uninit(rows * dl);
        unsafe {
            ffi::galois_cuda_aux_ce_from_cached_logits(
                h_aux.as_ptr(),
                w_aux.as_ptr(),
                dh_aux.as_mut_ptr(),
                0.0,
                gw_aux.as_mut_ptr(),
                rows as i32,
                dl as i32,
                grad_mult,
            );
        }
        dh_aux
    }
    #[cfg(not(feature = "cuda"))]
    {
        let aux_t: Vec<usize> = targets
            .iter()
            .map(|&t| if t < 256 { t } else { b'\n' as usize })
            .collect();
        super::lm_head_cross_entropy_backward_weighted(
            h_aux, w_aux, &aux_t, gw_aux, rows, dl, 256, 0.0, grad_mult,
        )
        .1
    }
}

pub fn lm_logits_surp_into(
    h_f: &Buf,
    lm_head: &Buf,
    tokens: &[usize],
    batch: usize,
    seq_len: usize,
    dl: usize,
    vocab_pad: usize,
    out: &mut Vec<f32>,
) {
    let rows = batch * seq_len;
    out.resize(rows, 0.0);
    #[cfg(feature = "cuda")]
    {
        let _ = tokens;
        unsafe {
            ffi::galois_cuda_lm_logits_surp_f32(
                h_f.as_ptr(),
                lm_head.as_ptr(),
                out.as_mut_ptr(),
                batch as i32,
                seq_len as i32,
                dl as i32,
                vocab_pad as i32,
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let lg = super::linear(h_f, lm_head, rows, dl, vocab_pad);
        for bi in 0..batch {
            let base = bi * seq_len;
            out[base] = 0.0;
            for t in 1..seq_len {
                let r = base + t;
                let prev = &lg.data[(r - 1) * vocab_pad..(r - 1) * vocab_pad + 256];
                let mx = prev.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let se: f32 = prev.iter().map(|&v| (v - mx).exp()).sum();
                out[r] = (-(prev[tokens[r] & 0xFF] - mx - (se + 1e-12).ln())).clamp(0.0, 8.0);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn lm_ce_bwd_reuse(
    h_f: &Buf,
    lm_head: &Buf,
    targets: &[usize],
    g_lm: &mut Buf,
    rows: usize,
    dl: usize,
    vocab_valid: usize,
    vocab_pad: usize,
    loss_s: f32,
    grad_s: f32,
) -> (f32, Buf) {
    #[cfg(feature = "cuda")]
    {
        let _ = targets;
        let mut dh_f = Buf::uninit(rows * dl);
        unsafe {
            ffi::galois_cuda_lm_ce_bwd_reuse_f32(
                h_f.as_ptr(),
                lm_head.as_ptr(),
                dh_f.as_mut_ptr(),
                g_lm.as_mut_ptr(),
                rows as i32,
                dl as i32,
                vocab_valid as i32,
                vocab_pad as i32,
                loss_s,
                grad_s,
            );
        }
        (0.0, dh_f)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = vocab_valid;
        let r = rows as f32;
        super::lm_head_cross_entropy_backward_weighted(
            h_f,
            lm_head,
            targets,
            g_lm,
            rows,
            dl,
            vocab_pad,
            loss_s * r,
            grad_s * r,
        )
    }
}

#[inline]
pub fn invalidate_multi_w_cache() {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_invalidate_multi_w_cache();
    }
}

#[inline]
pub fn fast_loss_reset() {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_fast_loss_reset();
    }
}

#[inline]
pub fn fast_loss_read() -> f32 {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_fast_loss_read()
    }
    #[cfg(not(feature = "cuda"))]
    {
        0.0
    }
}

#[inline]
pub fn moe4_gates_reset() {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_moe4_gates_reset();
    }
}

#[inline]
pub fn moe4_gates_accum_async(g: &Buf, rows: usize, l: usize) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_moe4_gates_accum_async(g.as_ptr(), rows as i32, l as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (g, rows, l);
    }
}

pub fn moe4_gates_sync_read(n_layers: usize) -> (Vec<[f32; 4]>, Vec<i32>) {
    let (mut flat, mut cnts) = (vec![0.0f32; n_layers * 4], vec![0i32; n_layers]);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_moe4_gates_sync_read(
            flat.as_mut_ptr(),
            cnts.as_mut_ptr(),
            n_layers as i32,
        );
    }
    let means = (0..n_layers)
        .map(|l| {
            [
                flat[l * 4],
                flat[l * 4 + 1],
                flat[l * 4 + 2],
                flat[l * 4 + 3],
            ]
        })
        .collect();
    (means, cnts)
}

// =============================================================================
// 100% GPU-Resident Router-1 / Router-2 / Tiled Stage-0 / Device Gather-Scatter
// =============================================================================

#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
pub struct GpuRoute1Dev {
    pub m1_step: usize,
    pub uncapped_fires: usize,
    pub d_sel_idx: *const i32,
    pub d_p_sel: *const f32,
    pub d_pool_dst: *const i32,
    pub d_span_h0: *const i32,
    pub d_span_h1: *const i32,
    pub d_chunk_pos: *const i32,
    pub d_subslot_idx: *const i32,
    pub d_seq_offs: *const i32,
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
pub struct GpuRoute2Dev {
    pub m2_step: usize,
    pub uncapped_fires2: usize,
    pub tot_act1: usize,
    pub d_sel2_idx: *const i32,
    pub d_p2_sel: *const f32,
    pub d_pool2_dst: *const i32,
    pub d_span2_h0: *const i32,
    pub d_span2_h1: *const i32,
    pub d_chunk2_pos: *const i32,
    pub d_subslot2_idx: *const i32,
    pub d_seq2_offs: *const i32,
}

#[cfg(feature = "cuda")]
pub fn stage_tiles_begin(n_tiles: usize, tile_rows: usize, b_tile: usize) {
    unsafe {
        ffi::galois_cuda_stage_tiles_begin(n_tiles as i32, tile_rows as i32, b_tile as i32);
    }
}

#[cfg(feature = "cuda")]
pub fn stage_tile_tokens_reuse(
    tile_idx: usize,
    tokens: &[usize],
    targets: &[usize],
    vocab_valid: usize,
    tok_s: &mut Vec<i32>,
    tgt_s: &mut Vec<i32>,
) {
    tok_s.clear();
    tgt_s.clear();
    tok_s.reserve(tokens.len());
    tgt_s.reserve(targets.len());
    for (&tk, &tg) in tokens.iter().zip(targets.iter()) {
        tok_s.push(tk as i32);
        tgt_s.push(if tg < vocab_valid { tg as i32 } else { -1 });
    }
    unsafe {
        ffi::galois_cuda_stage_tile_tokens(
            tile_idx as i32,
            tok_s.as_ptr(),
            tgt_s.as_ptr(),
            tokens.len() as i32,
        );
    }
}

#[cfg(feature = "cuda")]
pub fn bind_staged_tile(tile_idx: usize, tile_rows: usize) {
    unsafe {
        ffi::galois_cuda_bind_staged_tile(tile_idx as i32, tile_rows as i32);
    }
}

#[cfg(feature = "cuda")]
pub unsafe fn gather_rows_dev(
    src: &Buf,
    d_idx: *const i32,
    idx_offset: usize,
    n_idx: usize,
    dim: usize,
) -> Buf {
    let mut dst = Buf::uninit(n_idx * dim);
    unsafe {
        ffi::galois_cuda_gather_rows_dev_f32(
            src.as_ptr(),
            d_idx.add(idx_offset),
            dst.as_mut_ptr(),
            n_idx as i32,
            dim as i32,
        );
    }
    dst
}

#[cfg(feature = "cuda")]
pub unsafe fn scatter_add_rows_dev(
    src: &Buf,
    d_idx: *const i32,
    idx_offset: usize,
    dst: &mut Buf,
    n_idx: usize,
    dim: usize,
) {
    unsafe {
        ffi::galois_cuda_scatter_add_rows_dev_f32(
            src.as_ptr(),
            d_idx.add(idx_offset),
            dst.as_mut_ptr(),
            n_idx as i32,
            dim as i32,
        );
    }
}

#[cfg(feature = "cuda")]
pub unsafe fn embed_lookup_dev(
    tbl: &Buf,
    d_idx: *const i32,
    idx_offset: usize,
    rows: usize,
    dim: usize,
    vocab: usize,
) -> Buf {
    let mut out = Buf::uninit(rows * dim);
    unsafe {
        ffi::galois_cuda_embed_fwd_dev_f32(
            tbl.as_ptr(),
            d_idx.add(idx_offset),
            out.as_mut_ptr(),
            rows as i32,
            dim as i32,
            vocab as i32,
        );
    }
    out
}

#[cfg(feature = "cuda")]
pub unsafe fn embed_bwd_dev(
    dout: &Buf,
    d_idx: *const i32,
    idx_offset: usize,
    dtbl: &mut Buf,
    rows: usize,
    dim: usize,
    vocab: usize,
) {
    unsafe {
        ffi::galois_cuda_embed_bwd_dev_f32(
            dout.as_ptr(),
            d_idx.add(idx_offset),
            dtbl.as_mut_ptr(),
            rows as i32,
            dim as i32,
            vocab as i32,
        );
    }
}

#[cfg(feature = "cuda")]
pub unsafe fn hnet_ema_fwd_dev(
    c_in: &Buf,
    d_p_sel: *const f32,
    d_seq_offs: *const i32,
    batch: usize,
    total_m: usize,
    dim: usize,
) -> Buf {
    let mut c_bar = Buf::uninit(total_m * dim);
    unsafe {
        ffi::galois_cuda_hnet_ema_fwd_dev_f32(
            c_in.as_ptr(),
            d_p_sel,
            d_seq_offs,
            c_bar.as_mut_ptr(),
            batch as i32,
            dim as i32,
        );
    }
    c_bar
}

#[cfg(feature = "cuda")]
pub unsafe fn hnet_ema_bwd_dev_nodp(
    d_p_sel: *const f32,
    d_seq_offs: *const i32,
    d_cbar: &Buf,
    batch: usize,
    total_m: usize,
    dim: usize,
) -> Buf {
    let mut dc_in = Buf::uninit(total_m * dim);
    unsafe {
        ffi::galois_cuda_hnet_ema_bwd_dev_nodp_f32(
            d_p_sel,
            d_seq_offs,
            d_cbar.as_ptr(),
            dc_in.as_mut_ptr(),
            batch as i32,
            dim as i32,
        );
    }
    dc_in
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn gpu_router1_tile_prep_and_scan(
    tile_idx: usize,
    h_aux: &Buf,
    w_aux: &Buf,
    w_r1: Option<&Buf>,
    d_mlp1_state: &Buf,
    b_tile: usize,
    seq_len: usize,
    dl: usize,
    span_slots: usize,
    h1_bits: f32,
    use_toll: bool,
) {
    unsafe {
        ffi::galois_cuda_gpu_router1_tile_prep_and_scan(
            tile_idx as i32,
            h_aux.as_ptr(),
            w_aux.as_ptr(),
            w_r1.map_or(core::ptr::null(), |b| b.as_ptr()),
            d_mlp1_state.as_ptr(),
            b_tile as i32,
            seq_len as i32,
            dl as i32,
            span_slots as i32,
            h1_bits,
            (use_toll && w_r1.is_some()) as i32,
        );
    }
}

#[cfg(feature = "cuda")]
pub fn gpu_router1_finalize(
    b_super: usize,
    seq_len: usize,
    align1: usize,
    dechunk_slots: usize,
) -> GpuRoute1Dev {
    let mut raw = ffi::CudaRoute1Layout {
        m1_step: 0,
        uncapped_fires: 0,
        d_sel_idx: core::ptr::null(),
        d_p_sel: core::ptr::null(),
        d_pool_dst: core::ptr::null(),
        d_span_h0: core::ptr::null(),
        d_span_h1: core::ptr::null(),
        d_chunk_pos: core::ptr::null(),
        d_subslot_idx: core::ptr::null(),
        d_seq_offs: core::ptr::null(),
    };
    unsafe {
        ffi::galois_cuda_gpu_router1_finalize(
            b_super as i32,
            seq_len as i32,
            align1 as i32,
            dechunk_slots as i32,
            &mut raw,
        );
    }
    GpuRoute1Dev {
        m1_step: raw.m1_step as usize,
        uncapped_fires: raw.uncapped_fires as usize,
        d_sel_idx: raw.d_sel_idx,
        d_p_sel: raw.d_p_sel,
        d_pool_dst: raw.d_pool_dst,
        d_span_h0: raw.d_span_h0,
        d_span_h1: raw.d_span_h1,
        d_chunk_pos: raw.d_chunk_pos,
        d_subslot_idx: raw.d_subslot_idx,
        d_seq_offs: raw.d_seq_offs,
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn gpu_router2_run(
    r2_proj8: Option<&Buf>,
    d_mlp2_state: Option<&Buf>,
    b_super: usize,
    m1_step: usize,
    align2: usize,
    dechunk2_slots: usize,
    span_slots: usize,
    h1_bits: f32,
    h2_bits: f32,
    use_toll: bool,
) -> GpuRoute2Dev {
    let mut raw = ffi::CudaRoute2Layout {
        m2_step: 0,
        uncapped_fires2: 0,
        tot_act1: 0,
        d_sel2_idx: core::ptr::null(),
        d_p2_sel: core::ptr::null(),
        d_pool2_dst: core::ptr::null(),
        d_span2_h0: core::ptr::null(),
        d_span2_h1: core::ptr::null(),
        d_chunk2_pos: core::ptr::null(),
        d_subslot2_idx: core::ptr::null(),
        d_seq2_offs: core::ptr::null(),
    };
    unsafe {
        ffi::galois_cuda_gpu_router2_run(
            r2_proj8.map_or(core::ptr::null(), |b| b.as_ptr()),
            d_mlp2_state.map_or(core::ptr::null(), |b| b.as_ptr()),
            b_super as i32,
            m1_step as i32,
            align2 as i32,
            dechunk2_slots as i32,
            span_slots as i32,
            h1_bits,
            h2_bits,
            (use_toll && r2_proj8.is_some() && d_mlp2_state.is_some()) as i32,
            &mut raw,
        );
    }
    GpuRoute2Dev {
        m2_step: raw.m2_step as usize,
        uncapped_fires2: raw.uncapped_fires2 as usize,
        tot_act1: raw.tot_act1 as usize,
        d_sel2_idx: raw.d_sel2_idx,
        d_p2_sel: raw.d_p2_sel,
        d_pool2_dst: raw.d_pool2_dst,
        d_span2_h0: raw.d_span2_h0,
        d_span2_h1: raw.d_span2_h1,
        d_chunk2_pos: raw.d_chunk2_pos,
        d_subslot2_idx: raw.d_subslot2_idx,
        d_seq2_offs: raw.d_seq2_offs,
    }
}

#[cfg(feature = "cuda")]
pub fn gpu_route_sup_reset(total_rows: usize) {
    unsafe {
        ffi::galois_cuda_gpu_route_sup_reset(total_rows as i32);
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn gpu_route1_sup_tile(
    tile_idx: usize,
    h_f: &Buf,
    lm_head: &Buf,
    h_aux: &Buf,
    g_w_route1: &mut Buf,
    d_mlp1_state: &Buf,
    n_tiles: usize,
    b_tile: usize,
    seq_len: usize,
    dl: usize,
    vocab_pad: usize,
    eff_l1: f32,
) {
    unsafe {
        ffi::galois_cuda_gpu_route1_sup_tile(
            tile_idx as i32,
            h_f.as_ptr(),
            lm_head.as_ptr(),
            h_aux.as_ptr(),
            g_w_route1.as_mut_ptr(),
            d_mlp1_state.as_ptr(),
            n_tiles as i32,
            b_tile as i32,
            seq_len as i32,
            dl as i32,
            vocab_pad as i32,
            eff_l1,
        );
    }
}

#[cfg(feature = "cuda")]
pub fn gpu_route1_adam_step(d_mlp1_state: &mut Buf, b_super: usize, seq_len: usize, step: usize) {
    unsafe {
        ffi::galois_cuda_gpu_route1_adam_step(
            d_mlp1_state.as_mut_ptr(),
            b_super as i32,
            seq_len as i32,
            step as i32,
        );
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn gpu_route2_sup_and_adam(
    r2_proj8: &Buf,
    hr2: &Buf,
    w_route2: &Buf,
    g_w_route2: &mut Buf,
    d_mlp2_state: &mut Buf,
    b_super: usize,
    m1_step: usize,
    total_rows: usize,
    dm: usize,
    eff_l2: f32,
    step: usize,
) -> Buf {
    let mut dhr2 = Buf::uninit(b_super * m1_step * dm);
    unsafe {
        ffi::galois_cuda_gpu_route2_sup_and_adam(
            r2_proj8.as_ptr(),
            hr2.as_ptr(),
            w_route2.as_ptr(),
            dhr2.as_mut_ptr(),
            g_w_route2.as_mut_ptr(),
            d_mlp2_state.as_mut_ptr(),
            b_super as i32,
            m1_step as i32,
            total_rows as i32,
            dm as i32,
            eff_l2,
            step as i32,
        );
    }
    dhr2
}
