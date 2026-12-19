//! Safe CUDA FFI wrappers for Galois-01 Waterfall Council Primitives (`kernels/01/waterfall_primitives.cu`).

use crate::backend::Buf;

#[cfg(feature = "cuda")]
extern "C" {
    fn galois_cuda_batched_linear_f32(
        a: *const f32,
        w: *const f32,
        c: *mut f32,
        batch_k: i32,
        m: i32,
        k_in: i32,
        n: i32,
    );
    fn galois_cuda_batched_linear_bwd_f32(
        dy: *const f32,
        x: *const f32,
        w: *const f32,
        dx: *mut f32,
        dw: *mut f32,
        batch_k: i32,
        m: i32,
        k_in: i32,
        n: i32,
        dx_beta: f32,
    );
    fn galois_cuda_batched_rmsnorm_fwd_f32(
        x: *const f32,
        gamma: *const f32,
        y: *mut f32,
        rstd_out: *mut f32,
        k_ag: i32,
        m: i32,
        d: i32,
        eps: f32,
    );
    fn galois_cuda_batched_rmsnorm_bwd_f32(
        dy: *const f32,
        x: *const f32,
        gamma: *const f32,
        rstd: *const f32,
        dx: *mut f32,
        dgamma: *mut f32,
        k_ag: i32,
        m: i32,
        d: i32,
        dx_beta: f32,
    );
    fn galois_cuda_rnn_swiglu_fwd_f32(gu: *const f32, y: *mut f32, rows: i32, d_ffn: i32);
    fn galois_cuda_rnn_swiglu_bwd_f32(
        gu: *const f32,
        dy: *const f32,
        dgu: *mut f32,
        rows: i32,
        d_ffn: i32,
    );
    fn galois_cuda_rnn_vec_add_f32(a: *const f32, b: *const f32, out: *mut f32, n: usize);

    fn galois_cuda_delta_embed_conv4_fwd_f32(
        tokens_dev: *const f32,
        emb: *const f32,
        conv_w: *const f32,
        conv_b: *const f32,
        role_vec: *const f32,
        out: *mut f32,
        n_seq: i32,
        t: i32,
        d: i32,
    );
    fn galois_cuda_delta_embed_conv4_bwd_f32(
        tokens_dev: *const f32,
        emb: *const f32,
        conv_w: *const f32,
        dy: *const f32,
        demb: *mut f32,
        dconv_w: *mut f32,
        dconv_b: *mut f32,
        drole_vec: *mut f32,
        n_seq: i32,
        t: i32,
        d: i32,
    );
    fn galois_cuda_delta_weighted_ce_256_f32(
        logits: *const f32,
        targets_dev: *const f32,
        row_weights: *const f32,
        per_row_nll_out: *mut f32,
        dlogits_out: *mut f32,
        loss_acc_out: *mut f64,
        rows: i32,
        vocab: i32,
        inv_rows: f32,
        grad_scale: f32,
    );

    fn galois_cuda_extrap_gru_scan_d_fwd_f32(
        wx: *const f32,
        r_gru: *const f32,
        b_gru_base: *const f32,
        dbgru_k: *const f32,
        h_prev_tape: *mut f32,
        gate_tape: *mut f32,
        h_out: *mut f32,
        b: i32,
        k: i32,
        t: i32,
        d: i32,
        clock_span: f32,
    );
    fn galois_cuda_extrap_gru_scan_d_bwd_f32(
        r_gru: *const f32,
        h_prev_tape: *const f32,
        gate_tape: *const f32,
        dh_out: *const f32,
        dwx_out: *mut f32,
        dr_gru: *mut f32,
        db_gru_base: *mut f32,
        ddbgru_k_out: *mut f32,
        b: i32,
        k: i32,
        t: i32,
        d: i32,
    );
    fn galois_cuda_extrap_scale_add_fwd_f32(
        h_in: *const f32,
        bus_proj: *const f32,
        gamma_bus: *const f32,
        out: *mut f32,
        rows: i32,
        d: i32,
    );
    fn galois_cuda_extrap_scale_bwd_f32(
        dout: *const f32,
        bus_proj: *const f32,
        gamma_bus: *const f32,
        dbus_proj_out: *mut f32,
        dgamma_accum: *mut f32,
        rows: i32,
        d: i32,
    );
}

pub struct ExtrapGruScanTape {
    pub h_prev_tape: Buf,
    pub gate_tape: Buf,
    pub h_out: Buf,
}

pub fn rnn_batched_linear_fwd(
    a: &Buf,
    w: &Buf,
    k_ag: usize,
    m: usize,
    k_in: usize,
    n: usize,
) -> Buf {
    let mut c = Buf::uninit(k_ag * m * n);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_batched_linear_f32(
            a.as_ptr(),
            w.as_ptr(),
            c.as_mut_ptr(),
            k_ag as i32,
            m as i32,
            k_in as i32,
            n as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (a, w, k_in);
        panic!("waterfall primitives require --features cuda");
    }
    c
}

#[allow(clippy::too_many_arguments)]
pub fn rnn_batched_linear_bwd(
    dy: &Buf,
    x: &Buf,
    w: &Buf,
    dx_opt: Option<&mut Buf>,
    dw_accum: &mut Buf,
    k_ag: usize,
    m: usize,
    k_in: usize,
    n: usize,
    dx_beta: f32,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        let dx_ptr = dx_opt
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        galois_cuda_batched_linear_bwd_f32(
            dy.as_ptr(),
            x.as_ptr(),
            w.as_ptr(),
            dx_ptr,
            dw_accum.as_mut_ptr(),
            k_ag as i32,
            m as i32,
            k_in as i32,
            n as i32,
            dx_beta,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dy, x, w, dx_opt, dw_accum, k_ag, m, k_in, n, dx_beta);
        panic!("waterfall primitives require --features cuda");
    }
}

pub fn rnn_batched_rmsnorm_fwd(
    x: &Buf,
    gamma: &Buf,
    k_ag: usize,
    m: usize,
    d: usize,
    eps: f32,
) -> (Buf, Buf) {
    let mut y = Buf::uninit(k_ag * m * d);
    let mut rstd = Buf::uninit(k_ag * m);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_batched_rmsnorm_fwd_f32(
            x.as_ptr(),
            gamma.as_ptr(),
            y.as_mut_ptr(),
            rstd.as_mut_ptr(),
            k_ag as i32,
            m as i32,
            d as i32,
            eps,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, gamma, eps);
        panic!("waterfall primitives require --features cuda");
    }
    (y, rstd)
}

#[allow(clippy::too_many_arguments)]
pub fn rnn_batched_rmsnorm_bwd(
    dy: &Buf,
    x: &Buf,
    gamma: &Buf,
    rstd: &Buf,
    dx: &mut Buf,
    dgamma: &mut Buf,
    k_ag: usize,
    m: usize,
    d: usize,
    dx_beta: f32,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_batched_rmsnorm_bwd_f32(
            dy.as_ptr(),
            x.as_ptr(),
            gamma.as_ptr(),
            rstd.as_ptr(),
            dx.as_mut_ptr(),
            dgamma.as_mut_ptr(),
            k_ag as i32,
            m as i32,
            d as i32,
            dx_beta,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dy, x, gamma, rstd, dx, dgamma, k_ag, m, d, dx_beta);
        panic!("waterfall primitives require --features cuda");
    }
}

pub fn rnn_swiglu_fwd(gu: &Buf, rows: usize, d_ffn: usize) -> Buf {
    let mut y = Buf::uninit(rows * d_ffn);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_rnn_swiglu_fwd_f32(gu.as_ptr(), y.as_mut_ptr(), rows as i32, d_ffn as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = gu;
        panic!("waterfall primitives require --features cuda");
    }
    y
}

pub fn rnn_swiglu_bwd(gu: &Buf, dy: &Buf, rows: usize, d_ffn: usize) -> Buf {
    let mut dgu = Buf::uninit(rows * 2 * d_ffn);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_rnn_swiglu_bwd_f32(
            gu.as_ptr(),
            dy.as_ptr(),
            dgu.as_mut_ptr(),
            rows as i32,
            d_ffn as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (gu, dy);
        panic!("waterfall primitives require --features cuda");
    }
    dgu
}

pub fn rnn_vec_add(a: &Buf, b: &Buf) -> Buf {
    assert_eq!(a.len(), b.len());
    let mut out = Buf::uninit(a.len());
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_rnn_vec_add_f32(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len());
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = b;
        panic!("waterfall primitives require --features cuda");
    }
    out
}

pub fn delta_embed_conv4_fwd(
    tokens_dev: &Buf,
    emb: &Buf,
    conv_w: &Buf,
    conv_b: &Buf,
    role_vec: &Buf,
    n_seq: usize,
    t: usize,
    d: usize,
) -> Buf {
    let mut out = Buf::uninit(n_seq * t * d);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_delta_embed_conv4_fwd_f32(
            tokens_dev.as_ptr(),
            emb.as_ptr(),
            conv_w.as_ptr(),
            conv_b.as_ptr(),
            role_vec.as_ptr(),
            out.as_mut_ptr(),
            n_seq as i32,
            t as i32,
            d as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (tokens_dev, emb, conv_w, conv_b, role_vec);
        panic!("waterfall primitives require --features cuda");
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn delta_embed_conv4_bwd(
    tokens_dev: &Buf,
    emb: &Buf,
    conv_w: &Buf,
    dy: &Buf,
    demb: &mut Buf,
    dconv_w: &mut Buf,
    dconv_b: &mut Buf,
    drole_vec: &mut Buf,
    n_seq: usize,
    t: usize,
    d: usize,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_delta_embed_conv4_bwd_f32(
            tokens_dev.as_ptr(),
            emb.as_ptr(),
            conv_w.as_ptr(),
            dy.as_ptr(),
            demb.as_mut_ptr(),
            dconv_w.as_mut_ptr(),
            dconv_b.as_mut_ptr(),
            drole_vec.as_mut_ptr(),
            n_seq as i32,
            t as i32,
            d as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            tokens_dev, emb, conv_w, dy, demb, dconv_w, dconv_b, drole_vec, n_seq, t, d,
        );
        panic!("waterfall primitives require --features cuda");
    }
}

#[allow(clippy::too_many_arguments)]
pub fn delta_weighted_ce_256_dev(
    logits: &Buf,
    targets_dev: &Buf,
    row_weights_opt: Option<&Buf>,
    need_per_row_nll: bool,
    loss_acc_opt: Option<(&mut Buf, usize)>,
    rows: usize,
    vocab: usize,
    grad_scale: f32,
    need_dlogits: bool,
) -> (Option<Buf>, Option<Buf>) {
    let mut nll_opt = if need_per_row_nll {
        Some(Buf::uninit(rows))
    } else {
        None
    };
    let mut dlog_opt = if need_dlogits {
        Some(Buf::uninit(rows * vocab))
    } else {
        None
    };
    let inv_rows = 1.0f32 / (rows.max(1) as f32);
    #[cfg(feature = "cuda")]
    unsafe {
        let rw_ptr = row_weights_opt
            .map(|b| b.as_ptr())
            .unwrap_or(std::ptr::null());
        let nll_ptr = nll_opt
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        let d_ptr = dlog_opt
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        let l_ptr = match loss_acc_opt {
            Some((lbuf, slot)) => lbuf.as_mut_ptr().add(slot * 2) as *mut f64,
            None => std::ptr::null_mut(),
        };
        galois_cuda_delta_weighted_ce_256_f32(
            logits.as_ptr(),
            targets_dev.as_ptr(),
            rw_ptr,
            nll_ptr,
            d_ptr,
            l_ptr,
            rows as i32,
            vocab as i32,
            inv_rows,
            grad_scale,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            logits,
            targets_dev,
            row_weights_opt,
            loss_acc_opt,
            inv_rows,
            grad_scale,
        );
        panic!("waterfall primitives require --features cuda");
    }
    (nll_opt, dlog_opt)
}

pub fn extrap_gru_scan_d_fwd(
    wx: &Buf,
    r_gru: &Buf,
    b_gru_base: &Buf,
    dbgru_k: &Buf,
    b: usize,
    k: usize,
    t: usize,
    d: usize,
    clock_span: f32,
) -> ExtrapGruScanTape {
    assert!(
        d == 128 || d == 256,
        "extrap_gru_scan_d_fwd supports d in {{128, 256}}, got {}",
        d
    );
    let rows = b * k * t;
    let mut h_prev_tape = Buf::uninit(rows * d);
    let mut gate_tape = Buf::uninit(rows * 4 * d);
    let mut h_out = Buf::uninit(rows * d);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_extrap_gru_scan_d_fwd_f32(
            wx.as_ptr(),
            r_gru.as_ptr(),
            b_gru_base.as_ptr(),
            dbgru_k.as_ptr(),
            h_prev_tape.as_mut_ptr(),
            gate_tape.as_mut_ptr(),
            h_out.as_mut_ptr(),
            b as i32,
            k as i32,
            t as i32,
            d as i32,
            clock_span,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (wx, r_gru, b_gru_base, dbgru_k, clock_span);
        panic!("waterfall primitives require --features cuda");
    }
    ExtrapGruScanTape {
        h_prev_tape,
        gate_tape,
        h_out,
    }
}

pub fn extrap_gru_scan_d_bwd_fast(
    r_gru: &Buf,
    tape: &ExtrapGruScanTape,
    dh_out: &Buf,
    weight_grads_opt: Option<(&mut Buf, &mut Buf)>,
    n_seq: usize,
    t: usize,
    d: usize,
) -> Buf {
    assert!(
        d == 128 || d == 256,
        "extrap_gru_scan_d_bwd_fast supports d in {{128, 256}}, got {}",
        d
    );
    let rows = n_seq * t;
    let mut dwx = Buf::uninit(rows * 3 * d);
    #[cfg(feature = "cuda")]
    unsafe {
        let (dr_ptr, db_ptr) = match weight_grads_opt {
            Some((dr, db)) => (dr.as_mut_ptr(), db.as_mut_ptr()),
            None => (std::ptr::null_mut(), std::ptr::null_mut()),
        };
        galois_cuda_extrap_gru_scan_d_bwd_f32(
            r_gru.as_ptr(),
            tape.h_prev_tape.as_ptr(),
            tape.gate_tape.as_ptr(),
            dh_out.as_ptr(),
            dwx.as_mut_ptr(),
            dr_ptr,
            db_ptr,
            std::ptr::null_mut(),
            n_seq as i32,
            1,
            t as i32,
            d as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (r_gru, tape, dh_out, weight_grads_opt);
        panic!("waterfall primitives require --features cuda");
    }
    dwx
}

pub fn extrap_gru_scan_fwd(
    wx: &Buf,
    r_gru: &Buf,
    b_gru_base: &Buf,
    dbgru_k: &Buf,
    b: usize,
    k: usize,
    t: usize,
    clock_span: f32,
) -> ExtrapGruScanTape {
    extrap_gru_scan_d_fwd(wx, r_gru, b_gru_base, dbgru_k, b, k, t, 256, clock_span)
}

pub fn extrap_gru_scan_bwd_fast(
    r_gru: &Buf,
    tape: &ExtrapGruScanTape,
    dh_out: &Buf,
    weight_grads_opt: Option<(&mut Buf, &mut Buf)>,
    n_seq: usize,
    t: usize,
) -> Buf {
    extrap_gru_scan_d_bwd_fast(r_gru, tape, dh_out, weight_grads_opt, n_seq, t, 256)
}

pub fn extrap_scale_add_fwd(
    h_in: &Buf,
    bus_proj: &Buf,
    gamma_bus: &Buf,
    rows: usize,
    d: usize,
) -> Buf {
    let mut out = Buf::uninit(rows * d);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_extrap_scale_add_fwd_f32(
            h_in.as_ptr(),
            bus_proj.as_ptr(),
            gamma_bus.as_ptr(),
            out.as_mut_ptr(),
            rows as i32,
            d as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (h_in, bus_proj, gamma_bus);
        panic!("waterfall primitives require --features cuda");
    }
    out
}

pub fn extrap_scale_bwd(
    dout: &Buf,
    bus_proj: &Buf,
    gamma_bus: &Buf,
    dgamma_accum: &mut Buf,
    rows: usize,
    d: usize,
) -> Buf {
    let mut dbus_proj = Buf::uninit(rows * d);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_extrap_scale_bwd_f32(
            dout.as_ptr(),
            bus_proj.as_ptr(),
            gamma_bus.as_ptr(),
            dbus_proj.as_mut_ptr(),
            dgamma_accum.as_mut_ptr(),
            rows as i32,
            d as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dout, bus_proj, gamma_bus, dgamma_accum);
        panic!("waterfall primitives require --features cuda");
    }
    dbus_proj
}

pub fn swarm_stage_targets_i32(targets: &[usize]) -> Buf {
    let tgts_f32: Vec<f32> = targets.iter().map(|&t| t as f32).collect();
    Buf::from_slice(&tgts_f32)
}

pub fn swarm_unpack_losses_f64(loss_buf: &Buf, count: usize) -> Vec<f64> {
    let raw = loss_buf.to_vec();
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let lo = raw[i * 2].to_bits() as u64;
        let hi = raw[i * 2 + 1].to_bits() as u64;
        out.push(f64::from_bits(lo | (hi << 32)));
    }
    out
}
