use super::buf::Buf;
#[cfg(feature = "cuda")]
use super::ffi;

/// Non-Abelian SO(8) 2-Householder Gauge Pullback:
/// Returns `(q_tilde, k_tilde, v_tilde, u_all)` where `u_all` has shape `[B, T, G, 64]`.
pub fn gga_fwd(
    q: &Buf, k: &Buf, v: &Buf, u_raw: &Buf,
    batch: usize, seq_len: usize, dim: usize,
) -> (Buf, Buf, Buf, Buf) {
    assert_eq!(dim % 8, 0, "GGA requires dim % 8 == 0");
    let g = dim / 8;
    let total = batch * seq_len * dim;
    let mut q_tilde = Buf::uninit(total);
    let mut k_tilde = Buf::uninit(total);
    let mut v_tilde = Buf::uninit(total);
    let mut u_all = Buf::uninit(batch * seq_len * g * 64);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_gga_fwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), u_raw.as_ptr(),
            q_tilde.as_mut_ptr(), k_tilde.as_mut_ptr(), v_tilde.as_mut_ptr(), u_all.as_mut_ptr(),
            batch as i32, seq_len as i32, g as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, u_raw, &mut q_tilde, &mut k_tilde, &mut v_tilde, &mut u_all);
    }
    (q_tilde, k_tilde, v_tilde, u_all)
}

/// Gauge Pushforward: `o = U * o_tilde`.
pub fn gga_push_fwd(u_all: &Buf, o_tilde: &Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let g = dim / 8;
    let mut o = Buf::uninit(batch * seq_len * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_gga_push_fwd_f32(
            u_all.as_ptr(), o_tilde.as_ptr(), o.as_mut_ptr(),
            batch as i32, seq_len as i32, g as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (u_all, o_tilde, &mut o); }
    o
}

/// Gauge Pushforward Backward: `d_o_tilde = U^T * d_o`.
pub fn gga_push_bwd(u_all: &Buf, d_o: &Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let g = dim / 8;
    let mut d_o_tilde = Buf::uninit(batch * seq_len * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_gga_push_bwd_f32(
            u_all.as_ptr(), d_o.as_ptr(), d_o_tilde.as_mut_ptr(),
            batch as i32, seq_len as i32, g as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (u_all, d_o, &mut d_o_tilde); }
    d_o_tilde
}

/// Exact Reverse Adjoint Scan for GGA Backward.
/// Returns `(d_q, d_k, d_v, d_u_raw)`.
#[allow(clippy::too_many_arguments)]
pub fn gga_bwd(
    q: &Buf, k: &Buf, v: &Buf, o_tilde: &Buf, u_raw: &Buf, u_all: &Buf,
    d_o: &Buf, d_q_tilde: &Buf, d_k_tilde: &Buf, d_v_tilde: &Buf,
    batch: usize, seq_len: usize, dim: usize,
) -> (Buf, Buf, Buf, Buf) {
    let g = dim / 8;
    let total = batch * seq_len * dim;
    let mut d_q = Buf::uninit(total);
    let mut d_k = Buf::uninit(total);
    let mut d_v = Buf::uninit(total);
    let mut d_u_raw = Buf::uninit(batch * seq_len * g * 16);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_gga_bwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), o_tilde.as_ptr(), u_raw.as_ptr(), u_all.as_ptr(),
            d_o.as_ptr(), d_q_tilde.as_ptr(), d_k_tilde.as_ptr(), d_v_tilde.as_ptr(),
            d_q.as_mut_ptr(), d_k.as_mut_ptr(), d_v.as_mut_ptr(), d_u_raw.as_mut_ptr(),
            batch as i32, seq_len as i32, g as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, o_tilde, u_raw, u_all, d_o, d_q_tilde, d_k_tilde, d_v_tilde, &mut d_q, &mut d_k, &mut d_v, &mut d_u_raw);
    }
    (d_q, d_k, d_v, d_u_raw)
}
