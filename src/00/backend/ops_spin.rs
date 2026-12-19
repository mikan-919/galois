//! Safe backend wrappers for Galois-00 Spin-Gauge RoPE (Spin(4) = SU(2)_L x SU(2)_R).

use super::buf::Buf;
#[cfg(feature = "cuda")]
use super::ffi;

pub struct SpinRopeTape {
    pub tape_state: Buf,
}

pub fn spin_qkv_fwd_mode(
    q_in: &Buf,
    k_in: &Buf,
    v_in: &Buf,
    omega_raw: &Buf,
    init_state: Option<&Buf>,
    mut final_state: Option<&mut Buf>,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    om_heads: usize,
    head_dim: usize,
    rope_base: f32,
    clock_mode: i32, // 0: no clock, 1: decoupled base clock, 2: proper-time coupled curvature
    na_scale: f32,
    transport_v_mode: i32, // 0: QK-only, 1: Spin-Gauge QKVO, 2: Proper-Time VO-RoPE (p=q), 3: Spin-VO-RoPE (Fixed RoPE QK + Spin(4) VO)
) -> (Buf, Buf, Buf, SpinRopeTape) {
    assert_eq!(
        head_dim % 4,
        0,
        "Spin-RoPE requires head_dim divisible by 4"
    );
    assert!(om_heads == 1 || n_heads % om_heads == 0);
    let b4 = head_dim / 4;
    let total_qk = batch * seq_len * n_heads * head_dim;
    assert_eq!(q_in.len(), total_qk);
    assert_eq!(k_in.len(), total_qk);
    assert_eq!(v_in.len(), total_qk);
    assert_eq!(omega_raw.len(), batch * seq_len * om_heads * b4 * 8);

    let mut q_out = Buf::uninit(total_qk);
    let mut k_out = Buf::uninit(total_qk);
    let mut v_out = Buf::uninit(total_qk);
    let mut tape_state = Buf::uninit(batch * seq_len * n_heads * b4 * 16);

    #[cfg(feature = "cuda")]
    unsafe {
        let init_ptr = init_state.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        let final_ptr = final_state
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        ffi::galois_cuda_spin_qkv_fwd_f32(
            q_in.as_ptr(),
            k_in.as_ptr(),
            v_in.as_ptr(),
            omega_raw.as_ptr(),
            init_ptr,
            q_out.as_mut_ptr(),
            k_out.as_mut_ptr(),
            v_out.as_mut_ptr(),
            tape_state.as_mut_ptr(),
            final_ptr,
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            om_heads as i32,
            head_dim as i32,
            rope_base,
            clock_mode,
            na_scale,
            transport_v_mode,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            init_state,
            &mut final_state,
            rope_base,
            clock_mode,
            na_scale,
            transport_v_mode,
        );
        panic!("Spin-RoPE requires --features cuda");
    }

    (q_out, k_out, v_out, SpinRopeTape { tape_state })
}

#[allow(clippy::too_many_arguments)]
pub fn spin_qkv_fwd_ex(
    q_in: &Buf,
    k_in: &Buf,
    v_in: &Buf,
    omega_raw: &Buf,
    init_state: Option<&Buf>,
    final_state: Option<&mut Buf>,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    om_heads: usize,
    head_dim: usize,
    rope_base: f32,
    clock_mode: i32,
    na_scale: f32,
    transport_v: bool,
) -> (Buf, Buf, Buf, SpinRopeTape) {
    spin_qkv_fwd_mode(
        q_in,
        k_in,
        v_in,
        omega_raw,
        init_state,
        final_state,
        batch,
        seq_len,
        n_heads,
        om_heads,
        head_dim,
        rope_base,
        clock_mode,
        na_scale,
        if transport_v { 1 } else { 0 },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn spin_qkv_fwd(
    q_in: &Buf,
    k_in: &Buf,
    v_in: &Buf,
    omega_raw: &Buf,
    init_state: Option<&Buf>,
    final_state: Option<&mut Buf>,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    om_heads: usize,
    head_dim: usize,
    rope_base: f32,
    use_base_clock: bool,
    na_scale: f32,
    transport_v: bool,
) -> (Buf, Buf, Buf, SpinRopeTape) {
    spin_qkv_fwd_ex(
        q_in,
        k_in,
        v_in,
        omega_raw,
        init_state,
        final_state,
        batch,
        seq_len,
        n_heads,
        om_heads,
        head_dim,
        rope_base,
        if use_base_clock { 1 } else { 0 },
        na_scale,
        transport_v,
    )
}

pub fn spin_o_pullback_fwd(
    o_attn: &Buf,
    tape: &SpinRopeTape,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
) -> Buf {
    let mut o_out = Buf::uninit(o_attn.len());
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_spin_o_pullback_fwd_f32(
            o_attn.as_ptr(),
            tape.tape_state.as_ptr(),
            o_out.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (tape, batch, seq_len, n_heads, head_dim);
        panic!("Spin-RoPE requires --features cuda");
    }
    o_out
}

pub fn spin_o_pullback_bwd_pre(
    do_out: &Buf,
    tape: &SpinRopeTape,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
) -> Buf {
    let mut do_attn = Buf::uninit(do_out.len());
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_spin_o_pullback_bwd_pre_f32(
            do_out.as_ptr(),
            tape.tape_state.as_ptr(),
            do_attn.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (tape, batch, seq_len, n_heads, head_dim);
        panic!("Spin-RoPE requires --features cuda");
    }
    do_attn
}

#[allow(clippy::too_many_arguments)]
pub fn spin_qkv_bwd_mode(
    q_in: &Buf,
    k_in: &Buf,
    v_in: &Buf,
    o_attn: Option<&Buf>,
    do_out: Option<&Buf>,
    omega_raw: &Buf,
    init_state: Option<&Buf>,
    tape: &SpinRopeTape,
    dq_out: &Buf,
    dk_out: &Buf,
    dv_out: &Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    om_heads: usize,
    head_dim: usize,
    rope_base: f32,
    clock_mode: i32,
    na_scale: f32,
    transport_v_mode: i32,
) -> (Buf, Buf, Buf, Buf) {
    assert!(om_heads == 1 || n_heads % om_heads == 0);
    let b4 = head_dim / 4;
    let total_qk = batch * seq_len * n_heads * head_dim;
    let mut dq_in = Buf::uninit(total_qk);
    let mut dk_in = Buf::uninit(total_qk);
    let mut dv_in = Buf::uninit(total_qk);
    let mut domega = Buf::zeros(batch * seq_len * om_heads * b4 * 8);

    #[cfg(feature = "cuda")]
    unsafe {
        let init_ptr = init_state.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        let oa_ptr = o_attn.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        let do_ptr = do_out.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        ffi::galois_cuda_spin_qkv_bwd_f32(
            q_in.as_ptr(),
            k_in.as_ptr(),
            v_in.as_ptr(),
            oa_ptr,
            do_ptr,
            omega_raw.as_ptr(),
            init_ptr,
            tape.tape_state.as_ptr(),
            dq_out.as_ptr(),
            dk_out.as_ptr(),
            dv_out.as_ptr(),
            dq_in.as_mut_ptr(),
            dk_in.as_mut_ptr(),
            dv_in.as_mut_ptr(),
            domega.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            om_heads as i32,
            head_dim as i32,
            rope_base,
            clock_mode,
            na_scale,
            transport_v_mode,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q_in,
            k_in,
            v_in,
            o_attn,
            do_out,
            omega_raw,
            init_state,
            tape,
            dq_out,
            dk_out,
            dv_out,
            rope_base,
            clock_mode,
            na_scale,
            transport_v_mode,
        );
        panic!("Spin-RoPE requires --features cuda");
    }

    (dq_in, dk_in, dv_in, domega)
}

#[allow(clippy::too_many_arguments)]
pub fn spin_qkv_bwd_ex(
    q_in: &Buf,
    k_in: &Buf,
    v_in: &Buf,
    o_attn: Option<&Buf>,
    do_out: Option<&Buf>,
    omega_raw: &Buf,
    init_state: Option<&Buf>,
    tape: &SpinRopeTape,
    dq_out: &Buf,
    dk_out: &Buf,
    dv_out: &Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    om_heads: usize,
    head_dim: usize,
    rope_base: f32,
    clock_mode: i32,
    na_scale: f32,
    transport_v: bool,
) -> (Buf, Buf, Buf, Buf) {
    spin_qkv_bwd_mode(
        q_in,
        k_in,
        v_in,
        o_attn,
        do_out,
        omega_raw,
        init_state,
        tape,
        dq_out,
        dk_out,
        dv_out,
        batch,
        seq_len,
        n_heads,
        om_heads,
        head_dim,
        rope_base,
        clock_mode,
        na_scale,
        if transport_v { 1 } else { 0 },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn spin_qkv_bwd(
    q_in: &Buf,
    k_in: &Buf,
    v_in: &Buf,
    o_attn: Option<&Buf>,
    do_out: Option<&Buf>,
    omega_raw: &Buf,
    init_state: Option<&Buf>,
    tape: &SpinRopeTape,
    dq_out: &Buf,
    dk_out: &Buf,
    dv_out: &Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    om_heads: usize,
    head_dim: usize,
    rope_base: f32,
    use_base_clock: bool,
    na_scale: f32,
    transport_v: bool,
) -> (Buf, Buf, Buf, Buf) {
    spin_qkv_bwd_ex(
        q_in,
        k_in,
        v_in,
        o_attn,
        do_out,
        omega_raw,
        init_state,
        tape,
        dq_out,
        dk_out,
        dv_out,
        batch,
        seq_len,
        n_heads,
        om_heads,
        head_dim,
        rope_base,
        if use_base_clock { 1 } else { 0 },
        na_scale,
        transport_v,
    )
}
