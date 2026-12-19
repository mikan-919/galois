//! Exact ALiBi & PaTH Attention (Accumulated Householder) CUDA Baseline Operators.

use crate::backend::Buf;

#[cfg(feature = "cuda")]
extern "C" {
    fn galois_cuda_alibi_sdpa_fwd_f32(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        o: *mut f32,
        lse: *mut f32,
        batch: i32,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
    );
    fn galois_cuda_alibi_sdpa_bwd_f32(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        o: *const f32,
        do_out: *const f32,
        lse: *const f32,
        d_buf: *mut f32,
        dq: *mut f32,
        dk: *mut f32,
        dv: *mut f32,
        batch: i32,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
    );
    fn galois_cuda_path_sdpa_fwd_f32(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        w_raw: *const f32,
        beta_raw: *const f32,
        w_hat: *mut f32,
        beta_val: *mut f32,
        r_inv_buf: *mut f32,
        o: *mut f32,
        lse: *mut f32,
        u_tape: *mut f32,
        batch: i32,
        seq_len: i32,
        n_heads: i32,
        w_heads: i32,
        head_dim: i32,
        fixed_beta: f32,
    );
    fn galois_cuda_path_sdpa_bwd_f32(
        k: *const f32,
        v: *const f32,
        beta_raw: *const f32,
        w_hat: *const f32,
        beta_val: *const f32,
        r_inv_buf: *const f32,
        o: *const f32,
        do_out: *const f32,
        lse: *const f32,
        u_tape: *const f32,
        d_buf: *mut f32,
        dw_hat: *mut f32,
        dbeta_val: *mut f32,
        dq: *mut f32,
        dk: *mut f32,
        dv: *mut f32,
        dw_raw: *mut f32,
        dbeta_raw: *mut f32,
        batch: i32,
        seq_len: i32,
        n_heads: i32,
        w_heads: i32,
        head_dim: i32,
        fixed_beta: f32,
    );
    fn galois_cuda_path2h_sdpa_fwd_f32(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        w_raw: *const f32,
        beta_raw: *const f32,
        w_hat: *mut f32,
        beta_val: *mut f32,
        r_inv_buf: *mut f32,
        o: *mut f32,
        lse: *mut f32,
        u_tape: *mut f32,
        batch: i32,
        seq_len: i32,
        n_heads: i32,
        w_heads: i32,
        head_dim: i32,
        fixed_beta: f32,
    );
    fn galois_cuda_path2h_sdpa_bwd_f32(
        k: *const f32,
        v: *const f32,
        beta_raw: *const f32,
        w_hat: *const f32,
        beta_val: *const f32,
        r_inv_buf: *const f32,
        o: *const f32,
        do_out: *const f32,
        lse: *const f32,
        u_tape: *const f32,
        d_buf: *mut f32,
        dw_hat: *mut f32,
        dbeta_val: *mut f32,
        dq: *mut f32,
        dk: *mut f32,
        dv: *mut f32,
        dw_raw: *mut f32,
        dbeta_raw: *mut f32,
        batch: i32,
        seq_len: i32,
        n_heads: i32,
        w_heads: i32,
        head_dim: i32,
        fixed_beta: f32,
    );
    fn galois_cuda_rope_partial_planes_f32(
        x: *mut f32,
        batch: i32,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
        rope_base: f32,
        k_cut: i32,
        inverse: i32,
    );

}

pub struct PathAttnTape {
    pub w_hat: Buf,
    pub beta_val: Buf,
    pub r_inv_buf: Buf,
    pub lse: Buf,
    pub u_tape: Buf,
}

#[allow(clippy::too_many_arguments)]

pub fn alibi_sdpa_fwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
) -> (Buf, Buf) {
    assert!(head_dim <= 128);
    let total = batch * seq_len * n_heads * head_dim;
    let mut o = Buf::uninit(total);
    let mut lse = Buf::uninit(batch * n_heads * seq_len);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_alibi_sdpa_fwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            o.as_mut_ptr(),
            lse.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v);
        panic!("ALiBi SDPA requires --features cuda");
    }
    (o, lse)
}

pub fn alibi_sdpa_bwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    o: &Buf,
    do_out: &Buf,
    lse: &Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
) -> (Buf, Buf, Buf) {
    assert!(head_dim <= 128);
    let total = batch * seq_len * n_heads * head_dim;
    let mut d_buf = Buf::uninit(batch * n_heads * seq_len);
    let mut dq = Buf::uninit(total);
    let mut dk = Buf::uninit(total);
    let mut dv = Buf::uninit(total);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_alibi_sdpa_bwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            o.as_ptr(),
            do_out.as_ptr(),
            lse.as_ptr(),
            d_buf.as_mut_ptr(),
            dq.as_mut_ptr(),
            dk.as_mut_ptr(),
            dv.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, o, do_out, lse);
        panic!("ALiBi SDPA requires --features cuda");
    }
    (dq, dk, dv)
}

#[allow(clippy::too_many_arguments)]
pub fn path_sdpa_fwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    w_raw: &Buf,
    beta_raw: &Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    w_heads: usize,
    head_dim: usize,
    fixed_beta: f32,
    keep_tape: bool,
) -> (Buf, Option<PathAttnTape>) {
    assert!(head_dim <= 128);
    assert!(w_heads == 1 || n_heads % w_heads == 0);
    let total = batch * seq_len * n_heads * head_dim;
    let total_wb = batch * seq_len * w_heads;
    assert_eq!(q.len(), total);
    assert_eq!(k.len(), total);
    assert_eq!(v.len(), total);
    assert_eq!(w_raw.len(), total_wb * head_dim);
    assert_eq!(beta_raw.len(), total_wb);

    let mut w_hat = Buf::uninit(total_wb * head_dim);
    let mut beta_val = Buf::uninit(total_wb);
    let mut r_inv_buf = Buf::uninit(total_wb);
    let mut o = Buf::uninit(total);
    let mut lse = Buf::uninit(batch * n_heads * seq_len);
    let t_tri = seq_len * (seq_len + 1) / 2;
    let mut u_tape = if keep_tape {
        Buf::uninit(batch * n_heads * t_tri * head_dim)
    } else {
        Buf::uninit(0)
    };

    #[cfg(feature = "cuda")]
    unsafe {
        let u_ptr = if keep_tape {
            u_tape.as_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        galois_cuda_path_sdpa_fwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            w_raw.as_ptr(),
            beta_raw.as_ptr(),
            w_hat.as_mut_ptr(),
            beta_val.as_mut_ptr(),
            r_inv_buf.as_mut_ptr(),
            o.as_mut_ptr(),
            lse.as_mut_ptr(),
            u_ptr,
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            w_heads as i32,
            head_dim as i32,
            fixed_beta,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (fixed_beta, keep_tape);
        panic!("PaTH SDPA requires --features cuda");
    }

    let tape = if keep_tape {
        Some(PathAttnTape {
            w_hat,
            beta_val,
            r_inv_buf,
            lse,
            u_tape,
        })
    } else {
        None
    };
    (o, tape)
}

#[allow(clippy::too_many_arguments)]
pub fn path_sdpa_bwd(
    k: &Buf,
    v: &Buf,
    beta_raw: &Buf,
    o: &Buf,
    do_out: &Buf,
    tape: &PathAttnTape,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    w_heads: usize,
    head_dim: usize,
    fixed_beta: f32,
) -> (Buf, Buf, Buf, Buf, Buf) {
    let total = batch * seq_len * n_heads * head_dim;
    let total_wb = batch * seq_len * w_heads;
    let mut d_buf = Buf::uninit(batch * n_heads * seq_len);
    let mut dw_hat = Buf::zeros(total_wb * head_dim);
    let mut dbeta_val = Buf::zeros(total_wb);
    let mut dq = Buf::uninit(total);
    let mut dk = Buf::zeros(total);
    let mut dv = Buf::zeros(total);
    let mut dw_raw = Buf::uninit(total_wb * head_dim);
    let mut dbeta_raw = Buf::uninit(total_wb);

    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_path_sdpa_bwd_f32(
            k.as_ptr(),
            v.as_ptr(),
            beta_raw.as_ptr(),
            tape.w_hat.as_ptr(),
            tape.beta_val.as_ptr(),
            tape.r_inv_buf.as_ptr(),
            o.as_ptr(),
            do_out.as_ptr(),
            tape.lse.as_ptr(),
            tape.u_tape.as_ptr(),
            d_buf.as_mut_ptr(),
            dw_hat.as_mut_ptr(),
            dbeta_val.as_mut_ptr(),
            dq.as_mut_ptr(),
            dk.as_mut_ptr(),
            dv.as_mut_ptr(),
            dw_raw.as_mut_ptr(),
            dbeta_raw.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            w_heads as i32,
            head_dim as i32,
            fixed_beta,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (k, v, beta_raw, o, do_out, tape, fixed_beta);
        panic!("PaTH SDPA requires --features cuda");
    }
    (dq, dk, dv, dw_raw, dbeta_raw)
}

#[allow(clippy::too_many_arguments)]
pub fn path2h_sdpa_fwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    w_raw: &Buf,
    beta_raw: &Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    w_heads: usize,
    head_dim: usize,
    fixed_beta: f32,
    keep_tape: bool,
) -> (Buf, Option<PathAttnTape>) {
    assert!(head_dim <= 128);
    assert!(w_heads == 1 || n_heads % w_heads == 0);
    let total = batch * seq_len * n_heads * head_dim;
    let total_wb = batch * seq_len * w_heads * 2;
    assert_eq!(q.len(), total);
    assert_eq!(k.len(), total);
    assert_eq!(v.len(), total);
    assert_eq!(w_raw.len(), total_wb * head_dim);
    assert_eq!(beta_raw.len(), total_wb);

    let mut w_hat = Buf::uninit(total_wb * head_dim);
    let mut beta_val = Buf::uninit(total_wb);
    let mut r_inv_buf = Buf::uninit(total_wb);
    let mut o = Buf::uninit(total);
    let mut lse = Buf::uninit(batch * n_heads * seq_len);
    let t_tri = seq_len * (seq_len + 1) / 2;
    let mut u_tape = if keep_tape {
        Buf::uninit(batch * n_heads * t_tri * 2 * head_dim)
    } else {
        Buf::uninit(0)
    };

    #[cfg(feature = "cuda")]
    unsafe {
        let u_ptr = if keep_tape {
            u_tape.as_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        galois_cuda_path2h_sdpa_fwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            w_raw.as_ptr(),
            beta_raw.as_ptr(),
            w_hat.as_mut_ptr(),
            beta_val.as_mut_ptr(),
            r_inv_buf.as_mut_ptr(),
            o.as_mut_ptr(),
            lse.as_mut_ptr(),
            u_ptr,
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            w_heads as i32,
            head_dim as i32,
            fixed_beta,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (fixed_beta, keep_tape);
        panic!("PaTH-2H SDPA requires --features cuda");
    }

    let tape = if keep_tape {
        Some(PathAttnTape {
            w_hat,
            beta_val,
            r_inv_buf,
            lse,
            u_tape,
        })
    } else {
        None
    };
    (o, tape)
}

#[allow(clippy::too_many_arguments)]
pub fn path2h_sdpa_bwd(
    k: &Buf,
    v: &Buf,
    beta_raw: &Buf,
    o: &Buf,
    do_out: &Buf,
    tape: &PathAttnTape,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    w_heads: usize,
    head_dim: usize,
    fixed_beta: f32,
) -> (Buf, Buf, Buf, Buf, Buf) {
    let total = batch * seq_len * n_heads * head_dim;
    let total_wb = batch * seq_len * w_heads * 2;
    let mut d_buf = Buf::uninit(batch * n_heads * seq_len);
    let mut dw_hat = Buf::zeros(total_wb * head_dim);
    let mut dbeta_val = Buf::zeros(total_wb);
    let mut dq = Buf::uninit(total);
    let mut dk = Buf::zeros(total);
    let mut dv = Buf::zeros(total);
    let mut dw_raw = Buf::uninit(total_wb * head_dim);
    let mut dbeta_raw = Buf::uninit(total_wb);

    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_path2h_sdpa_bwd_f32(
            k.as_ptr(),
            v.as_ptr(),
            beta_raw.as_ptr(),
            tape.w_hat.as_ptr(),
            tape.beta_val.as_ptr(),
            tape.r_inv_buf.as_ptr(),
            o.as_ptr(),
            do_out.as_ptr(),
            tape.lse.as_ptr(),
            tape.u_tape.as_ptr(),
            d_buf.as_mut_ptr(),
            dw_hat.as_mut_ptr(),
            dbeta_val.as_mut_ptr(),
            dq.as_mut_ptr(),
            dk.as_mut_ptr(),
            dv.as_mut_ptr(),
            dw_raw.as_mut_ptr(),
            dbeta_raw.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            w_heads as i32,
            head_dim as i32,
            fixed_beta,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (k, v, beta_raw, o, do_out, tape, fixed_beta);
        panic!("PaTH-2H SDPA requires --features cuda");
    }
    (dq, dk, dv, dw_raw, dbeta_raw)
}

#[allow(clippy::too_many_arguments)]
pub fn rope_partial_planes_inplace(
    buf: &mut Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    rope_base: f32,
    k_cut: usize,
    inverse: bool,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_rope_partial_planes_f32(
            buf.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
            rope_base,
            k_cut as i32,
            if inverse { 1 } else { 0 },
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let half = (head_dim / 2).min(k_cut);
        let mut v = buf.to_vec();
        let sign = if inverse { -1.0f32 } else { 1.0f32 };
        for b in 0..batch {
            for t in 0..seq_len {
                for h in 0..n_heads {
                    let base = ((b * seq_len + t) * n_heads + h) * head_dim;
                    for p in 0..half {
                        let inv_freq = rope_base.powf(-2.0 * (p as f32) / (head_dim as f32));
                        let ang = sign * (t as f32) * inv_freq;
                        let (sn, cs) = ang.sin_cos();
                        let x0 = v[base + 2 * p];
                        let x1 = v[base + 2 * p + 1];
                        v[base + 2 * p] = x0 * cs - x1 * sn;
                        v[base + 2 * p + 1] = x0 * sn + x1 * cs;
                    }
                }
            }
        }
        *buf = Buf::from_slice(&v);
    }
}
