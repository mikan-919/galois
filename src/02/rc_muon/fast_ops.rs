#[allow(unused_imports)]
use super::*;
use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) static RC_FAST_ENABLED: AtomicBool = AtomicBool::new(true);

#[inline]
pub(crate) fn is_rc_fast() -> bool {
    cfg!(feature = "cuda") && RC_FAST_ENABLED.load(Ordering::Relaxed)
}

pub(crate) struct MoeGpuPackTape {
    pub(crate) h2_bf16: Buf,
    pub(crate) h_packed_bf16: Buf,
    pub(crate) ab_packed_bf16: Buf,
    pub(crate) out_packed: Buf,
    pub(crate) chosen_i32: Buf,
    pub(crate) dst_pos_i32: Buf,
    pub(crate) gate_f32: Buf,
    pub(crate) offs9: [i32; 9],
}

thread_local! {
    static HOST_I32_SCRATCH: RefCell<(Vec<i32>, Vec<i32>, Vec<i32>)> =
        const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

#[cfg(feature = "cuda")]
extern "C" {
    fn galois_cuda_multi_zero_f32(ptrs_host: *const *mut f32, lens_host: *const i32, count: i32);
    fn galois_cuda_loss_reset();
    fn galois_cuda_loss_read() -> f32;

    fn galois_rc_stage_u8_pair(
        x_host: *const u8,
        y_host: *const u8,
        rows: i32,
        out_d_tok: *mut *const i32,
        out_d_tgt: *mut *const i32,
    );
    fn galois_rc_stage_i32_pair(
        tok_host: *const i32,
        tgt_host: *const i32,
        rows: i32,
        out_d_tok: *mut *const i32,
        out_d_tgt: *mut *const i32,
    );
    fn galois_rc_stage_i32_masked(
        tok_host: *const i32,
        tgt_act_host: *const i32,
        act_rows_host: *const i32,
        rows: i32,
        m_act: i32,
        out_d_tok: *mut *const i32,
        out_d_act: *mut *const i32,
        out_d_tgt_act: *mut *const i32,
    );
    fn galois_rc_embed_fwd_dev(
        table: *const f32,
        d_tok: *const i32,
        out: *mut f32,
        n_tokens: i32,
        dim: i32,
    );
    fn galois_rc_embed_bwd_vocab256_dev(
        dout: *const f32,
        d_tok: *const i32,
        dtable: *mut f32,
        n_tokens: i32,
        dim: i32,
    );
    fn galois_rc_scatter_unique_rows_dev(
        src: *const f32,
        d_rows: *const i32,
        dst_zeroed: *mut f32,
        m_act: i32,
        dim: i32,
    );
    fn galois_rc_rmsnorm_f32(
        x: *const f32,
        w: *const f32,
        out: *mut f32,
        rows: i32,
        dim: i32,
        eps: f32,
    );
    fn galois_rc_axpy_inplace_f32(dst_inout: *mut f32, add_src: *const f32, alpha: f32, n: usize);
    fn galois_rc_ce_v256_train_async(logits_inout: *mut f32, d_tgt: *const i32, rows: i32);
    fn galois_cuda_linear_f32(x: *const f32, w: *const f32, out: *mut f32, m: i32, k: i32, n: i32);
    fn galois_cuda_linear_bwd_f32(
        dy: *const f32,
        x: *const f32,
        w: *const f32,
        dx: *mut f32,
        dw: *mut f32,
        m: i32,
        k: i32,
        n: i32,
    );
    fn galois_rc_ce_v256_eval_accum(
        logits_scratch: *mut f32,
        d_tgt: *const i32,
        rows: i32,
        loss_weight: f32,
    );
    fn galois_rc_moe_combine_fwd(
        x_mid: *const f32,
        sh_out: *const f32,
        out_packed: *const f32,
        dst_pos: *const i32,
        gate: *const f32,
        x_out: *mut f32,
        rows: i32,
        dim: i32,
    );
    fn galois_rc_moe_bwd_prep(
        dout: *const f32,
        out_packed: *const f32,
        chosen: *const i32,
        dst_pos: *const i32,
        gate: *const f32,
        dy_packed_out: *mut f32,
        dr_logits_out: *mut f32,
        rows: i32,
        dim: i32,
    );
    fn galois_rc_moe_bwd_add_dh(
        dh2_sh_inout: *mut f32,
        dh_packed: *const f32,
        dst_pos: *const i32,
        rows: i32,
        dim: i32,
    );

    fn galois_rc_rmsnorm_to_bf16_res_d384(
        x: *const f32,
        w: *const f32,
        h_bf16_out: *mut c_void,
        res_copy_out: *mut f32,
        rows: i32,
        dim: i32,
        eps: f32,
    );
    fn galois_rc_qkv_bf16_fwd_d64(
        h1_bf16: *const c_void,
        wqkv: *const f32,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        qkv_bf16_out: *mut c_void,
        q_rot_out: *mut f32,
        k_rot_out: *mut f32,
        v_raw_out: *mut f32,
        rows: i32,
        seq_len: i32,
        n_heads: i32,
        eps: f32,
        rope_base: f32,
    );
    fn galois_rc_wo_res_fwd_bf16(
        o_attn: *const f32,
        wo: *const f32,
        x_mid_inout: *mut f32,
        rows: i32,
        dim: i32,
    );
    fn galois_rc_ffn_swiglu_fwd_bf16(
        h2_bf16: *const c_void,
        w_up: *const f32,
        w_down: *const f32,
        ab_bf16_out: *mut c_void,
        x_out_inout: *mut f32,
        rows: i32,
        dim: i32,
        ffn_d: i32,
        out_beta: f32,
    );
    fn galois_rc_ffn_swiglu_bwd_bf16(
        dout: *const f32,
        h2_bf16: *const c_void,
        ab_bf16: *const c_void,
        w_up: *const f32,
        w_down: *const f32,
        dh2_out: *mut f32,
        gw_up: *mut f32,
        gw_down: *mut f32,
        rows: i32,
        dim: i32,
        ffn_d: i32,
        dh2_beta: f32,
    );
    fn galois_rc_qkv_bf16_bwd_d64(
        h1_bf16: *const c_void,
        qkv_bf16: *const c_void,
        wqkv: *const f32,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        dq_rot: *const f32,
        dk_rot: *const f32,
        dv_raw: *const f32,
        dh1_out: *mut f32,
        gw_qkv: *mut f32,
        dq_norm_g: *mut f32,
        dk_norm_g: *mut f32,
        rows: i32,
        seq_len: i32,
        n_heads: i32,
        eps: f32,
        rope_base: f32,
    );
    fn galois_rc_moe_route_gather_bf16_fwd(
        r_logits: *const f32,
        h2_bf16: *const c_void,
        h_packed_bf16_out: *mut c_void,
        chosen_out: *mut i32,
        dst_pos_out: *mut i32,
        gate_out: *mut f32,
        host_offs9_out: *mut i32,
        rows: i32,
        dim: i32,
    );
    fn galois_rc_router_fwd_bf16(
        h2_bf16: *const c_void,
        w_router: *const f32,
        r_logits_out: *mut f32,
        rows: i32,
        dim: i32,
        n_routed: i32,
    );
    fn galois_rc_router_bwd_add_bf16(
        dr_logits: *const f32,
        h2_bf16: *const c_void,
        w_router: *const f32,
        dh2_inout: *mut f32,
        gw_router: *mut f32,
        rows: i32,
        dim: i32,
        n_routed: i32,
    );
}

#[inline]
pub(crate) fn alloc_bf16_buf(n_elems: usize) -> Buf {
    Buf::uninit(n_elems.div_ceil(2))
}

#[cfg(feature = "cuda")]
pub(crate) fn fast_multi_zero_params(ptrs: &[*mut f32], lens: &[i32]) {
    if ptrs.is_empty() {
        return;
    }
    unsafe {
        galois_cuda_multi_zero_f32(ptrs.as_ptr(), lens.as_ptr(), ptrs.len() as i32);
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn fast_rmsnorm(x: &Buf, w: &Buf, rows: usize, dim: usize, eps: f32) -> Buf {
    let mut out = Buf::uninit(rows * dim);
    unsafe {
        galois_rc_rmsnorm_f32(
            x.as_ptr(),
            w.as_ptr(),
            out.as_mut_ptr(),
            rows as i32,
            dim as i32,
            eps,
        );
    }
    out
}

#[cfg(feature = "cuda")]
pub(crate) fn fast_rmsnorm_bf16_and_res_d384(
    x: &Buf,
    w: &Buf,
    rows: usize,
    dim: usize,
    eps: f32,
    make_res_copy: bool,
) -> (Buf, Option<Buf>) {
    assert!(dim > 0 && dim <= 1024 && (dim & 127) == 0);
    let mut h_bf16 = alloc_bf16_buf(rows * dim);
    let mut res = if make_res_copy {
        Some(Buf::uninit(rows * dim))
    } else {
        None
    };
    let res_ptr = res
        .as_mut()
        .map(|b| b.as_mut_ptr())
        .unwrap_or(std::ptr::null_mut());
    unsafe {
        galois_rc_rmsnorm_to_bf16_res_d384(
            x.as_ptr(),
            w.as_ptr(),
            h_bf16.as_mut_ptr() as *mut c_void,
            res_ptr,
            rows as i32,
            dim as i32,
            eps,
        );
    }
    (h_bf16, res)
}

#[cfg(feature = "cuda")]
pub(crate) fn fast_qkv_bf16_fwd_d64(
    h1_bf16: &Buf,
    wqkv: &Buf,
    q_norm_w: &Buf,
    k_norm_w: &Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
) -> (Buf, Buf, Buf, Buf) {
    let rows = batch * seq_len;
    let dim = n_heads * 64;
    let mut qkv_bf16 = alloc_bf16_buf(rows * 3 * dim);
    let mut q_rot = Buf::uninit(rows * dim);
    let mut k_rot = Buf::uninit(rows * dim);
    let mut v_raw = Buf::uninit(rows * dim);
    unsafe {
        galois_rc_qkv_bf16_fwd_d64(
            h1_bf16.as_ptr() as *const c_void,
            wqkv.as_ptr(),
            q_norm_w.as_ptr(),
            k_norm_w.as_ptr(),
            qkv_bf16.as_mut_ptr() as *mut c_void,
            q_rot.as_mut_ptr(),
            k_rot.as_mut_ptr(),
            v_raw.as_mut_ptr(),
            rows as i32,
            seq_len as i32,
            n_heads as i32,
            1e-5,
            2000.0,
        );
    }
    (qkv_bf16, q_rot, k_rot, v_raw)
}

#[cfg(feature = "cuda")]
pub(crate) fn fast_wo_res_fwd_bf16(
    o_attn: &Buf,
    wo: &Buf,
    x_mid_inout: &mut Buf,
    rows: usize,
    dim: usize,
) {
    unsafe {
        galois_rc_wo_res_fwd_bf16(
            o_attn.as_ptr(),
            wo.as_ptr(),
            x_mid_inout.as_mut_ptr(),
            rows as i32,
            dim as i32,
        );
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn fast_ffn_swiglu_res_fwd_bf16(
    h2_bf16: &Buf,
    w_up: &Buf,
    w_down: &Buf,
    x_out_inout: &mut Buf,
    rows: usize,
    dim: usize,
    ffn_d: usize,
    out_beta: f32,
) -> Buf {
    let mut ab_bf16 = alloc_bf16_buf(rows * 2 * ffn_d);
    unsafe {
        galois_rc_ffn_swiglu_fwd_bf16(
            h2_bf16.as_ptr() as *const c_void,
            w_up.as_ptr(),
            w_down.as_ptr(),
            ab_bf16.as_mut_ptr() as *mut c_void,
            x_out_inout.as_mut_ptr(),
            rows as i32,
            dim as i32,
            ffn_d as i32,
            out_beta,
        );
    }
    ab_bf16
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fast_ffn_swiglu_bwd_bf16(
    dout: &Buf,
    h2_bf16: &Buf,
    ab_bf16: &Buf,
    w_up: &Buf,
    w_down: &Buf,
    gw_up: &mut Buf,
    gw_down: &mut Buf,
    rows: usize,
    dim: usize,
    ffn_d: usize,
) -> Buf {
    let mut dh2 = Buf::uninit(rows * dim);
    unsafe {
        galois_rc_ffn_swiglu_bwd_bf16(
            dout.as_ptr(),
            h2_bf16.as_ptr() as *const c_void,
            ab_bf16.as_ptr() as *const c_void,
            w_up.as_ptr(),
            w_down.as_ptr(),
            dh2.as_mut_ptr(),
            gw_up.as_mut_ptr(),
            gw_down.as_mut_ptr(),
            rows as i32,
            dim as i32,
            ffn_d as i32,
            0.0,
        );
    }
    dh2
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fast_qkv_bf16_bwd_d64(
    h1_bf16: &Buf,
    qkv_bf16: &Buf,
    wqkv: &Buf,
    q_norm_w: &Buf,
    k_norm_w: &Buf,
    dq_rot: &Buf,
    dk_rot: &Buf,
    dv_raw: &Buf,
    gw_qkv: &mut Buf,
    dq_norm_g: &mut Buf,
    dk_norm_g: &mut Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
) -> Buf {
    let rows = batch * seq_len;
    let dim = n_heads * 64;
    let mut dh1 = Buf::uninit(rows * dim);
    unsafe {
        galois_rc_qkv_bf16_bwd_d64(
            h1_bf16.as_ptr() as *const c_void,
            qkv_bf16.as_ptr() as *const c_void,
            wqkv.as_ptr(),
            q_norm_w.as_ptr(),
            k_norm_w.as_ptr(),
            dq_rot.as_ptr(),
            dk_rot.as_ptr(),
            dv_raw.as_ptr(),
            dh1.as_mut_ptr(),
            gw_qkv.as_mut_ptr(),
            dq_norm_g.as_mut_ptr(),
            dk_norm_g.as_mut_ptr(),
            rows as i32,
            seq_len as i32,
            n_heads as i32,
            1e-5,
            2000.0,
        );
    }
    dh1
}

#[cfg(feature = "cuda")]
pub(crate) fn fast_axpy_inplace(dst: &mut Buf, add_src: &Buf, alpha: f32) {
    unsafe {
        galois_rc_axpy_inplace_f32(dst.as_mut_ptr(), add_src.as_ptr(), alpha, dst.len());
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn fast_stage_usize_pair(
    tokens: &[usize],
    targets: &[usize],
) -> (*const i32, *const i32) {
    let rows = tokens.len();
    assert_eq!(rows, targets.len());
    HOST_I32_SCRATCH.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let (tok_v, tgt_v, _) = &mut *borrow;
        tok_v.clear();
        tgt_v.clear();
        tok_v.extend(tokens.iter().map(|&t| t as i32));
        tgt_v.extend(targets.iter().map(|&t| t as i32));
        let mut d_tok: *const i32 = std::ptr::null();
        let mut d_tgt: *const i32 = std::ptr::null();
        unsafe {
            galois_rc_stage_i32_pair(
                tok_v.as_ptr(),
                tgt_v.as_ptr(),
                rows as i32,
                &mut d_tok,
                &mut d_tgt,
            );
        }
        (d_tok, d_tgt)
    })
}

#[cfg(feature = "cuda")]
pub(crate) fn fast_stage_u8_pair(x_u8: &[u8], y_u8: &[u8]) -> (*const i32, *const i32) {
    let rows = x_u8.len();
    assert_eq!(rows, y_u8.len());
    let mut d_tok: *const i32 = std::ptr::null();
    let mut d_tgt: *const i32 = std::ptr::null();
    unsafe {
        galois_rc_stage_u8_pair(
            x_u8.as_ptr(),
            y_u8.as_ptr(),
            rows as i32,
            &mut d_tok,
            &mut d_tgt,
        );
    }
    (d_tok, d_tgt)
}

#[cfg(feature = "cuda")]
pub(crate) fn fast_stage_usize_masked(
    tokens: &[usize],
    targets: &[usize],
    active_rows: &[usize],
) -> (*const i32, *const i32, *const i32) {
    let rows = tokens.len();
    let m_act = active_rows.len();
    HOST_I32_SCRATCH.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let (tok_v, tgt_v, act_v) = &mut *borrow;
        tok_v.clear();
        tgt_v.clear();
        act_v.clear();
        tok_v.extend(tokens.iter().map(|&t| t as i32));
        act_v.extend(active_rows.iter().map(|&r| r as i32));
        tgt_v.extend(active_rows.iter().map(|&r| targets[r] as i32));
        let mut d_tok: *const i32 = std::ptr::null();
        let mut d_act: *const i32 = std::ptr::null();
        let mut d_tgt_act: *const i32 = std::ptr::null();
        unsafe {
            galois_rc_stage_i32_masked(
                tok_v.as_ptr(),
                tgt_v.as_ptr(),
                act_v.as_ptr(),
                rows as i32,
                m_act as i32,
                &mut d_tok,
                &mut d_act,
                &mut d_tgt_act,
            );
        }
        (d_tok, d_act, d_tgt_act)
    })
}

#[cfg(feature = "cuda")]
pub(crate) fn fast_embed_fwd_dev(table: &Buf, d_tok: *const i32, rows: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(rows * dim);
    unsafe {
        galois_rc_embed_fwd_dev(
            table.as_ptr(),
            d_tok,
            out.as_mut_ptr(),
            rows as i32,
            dim as i32,
        );
    }
    out
}

#[cfg(feature = "cuda")]
pub(crate) fn fast_embed_bwd_vocab256_dev(
    dout: &Buf,
    d_tok: *const i32,
    dtable: &mut Buf,
    rows: usize,
    dim: usize,
) {
    unsafe {
        galois_rc_embed_bwd_vocab256_dev(
            dout.as_ptr(),
            d_tok,
            dtable.as_mut_ptr(),
            rows as i32,
            dim as i32,
        );
    }
}

#[cfg(feature = "cuda")]
#[allow(dead_code)]
pub(crate) fn fast_scatter_unique_rows_dev(
    src: &Buf,
    d_rows: *const i32,
    rows_total: usize,
    m_act: usize,
    dim: usize,
) -> Buf {
    let mut dst = Buf::zeros(rows_total * dim);
    unsafe {
        galois_rc_scatter_unique_rows_dev(
            src.as_ptr(),
            d_rows,
            dst.as_mut_ptr(),
            m_act as i32,
            dim as i32,
        );
    }
    dst
}

#[cfg(feature = "cuda")]
pub(crate) fn fast_ce_v256_train_async(logits_inout: &mut Buf, d_tgt: *const i32, rows: usize) {
    unsafe {
        galois_rc_ce_v256_train_async(logits_inout.as_mut_ptr(), d_tgt, rows as i32);
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fast_masked_head_ce_fwd_bwd_bucketed(
    xf: &Buf,
    head_w: &Buf,
    head_g: &mut Buf,
    d_act: *const i32,
    d_tgt_act: *const i32,
    rows: usize,
    m_act: usize,
    dim: usize,
) -> Buf {
    let m_cap = (m_act + 4095) & !4095;
    let mut xf_act = Buf::uninit(m_cap * dim);
    let mut logits_act = Buf::uninit(m_cap * 256);
    let mut dxf_act = Buf::uninit(m_cap * dim);
    let mut dxf = Buf::zeros(rows * dim);
    unsafe {
        galois_rc_embed_fwd_dev(
            xf.as_ptr(),
            d_act,
            xf_act.as_mut_ptr(),
            m_act as i32,
            dim as i32,
        );
        galois_cuda_linear_f32(
            xf_act.as_ptr(),
            head_w.as_ptr(),
            logits_act.as_mut_ptr(),
            m_act as i32,
            dim as i32,
            256,
        );
        galois_rc_ce_v256_train_async(logits_act.as_mut_ptr(), d_tgt_act, m_act as i32);
        galois_cuda_linear_bwd_f32(
            logits_act.as_ptr(),
            xf_act.as_ptr(),
            head_w.as_ptr(),
            dxf_act.as_mut_ptr(),
            head_g.as_mut_ptr(),
            m_act as i32,
            dim as i32,
            256,
        );
        galois_rc_scatter_unique_rows_dev(
            dxf_act.as_ptr(),
            d_act,
            dxf.as_mut_ptr(),
            m_act as i32,
            dim as i32,
        );
    }
    dxf
}

#[cfg(feature = "cuda")]
pub(crate) fn fast_loss_reset_dev() {
    unsafe {
        galois_cuda_loss_reset();
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn fast_loss_read_dev() -> f32 {
    unsafe { galois_cuda_loss_read() }
}

#[cfg(feature = "cuda")]
pub(crate) fn fast_ce_v256_eval_add(
    logits_scratch: &mut Buf,
    d_tgt: *const i32,
    rows: usize,
    loss_weight: f32,
) {
    unsafe {
        galois_rc_ce_v256_eval_accum(logits_scratch.as_mut_ptr(), d_tgt, rows as i32, loss_weight);
    }
}

// =============================================================================
// 100% GPU-Resident Direct-BF16 Top-1 Sparse MoE Forward, Inference, and Backward
// =============================================================================

#[cfg(feature = "cuda")]
pub(crate) fn fast_moe_ffn_fwd_bf16(
    layer: &mut MoeLayer,
    x_mid: &Buf,
    h2_bf16: Buf,
    sh_out: &Buf,
    rows: usize,
) -> (Buf, MoeGpuPackTape) {
    let dim = layer.dim;
    let ffn_d = layer.ffn_d;
    let mut r_logits = Buf::uninit(rows * N_ROUTED);
    let mut h_packed_bf16 = alloc_bf16_buf(rows * dim);
    let mut ab_packed_bf16 = alloc_bf16_buf(rows * 2 * ffn_d);
    let mut out_packed = Buf::uninit(rows * dim);
    let mut chosen_i32 = Buf::uninit(rows);
    let mut dst_pos_i32 = Buf::uninit(rows);
    let mut gate_f32 = Buf::uninit(rows);
    let mut offs9 = [0i32; 9];

    unsafe {
        galois_rc_router_fwd_bf16(
            h2_bf16.as_ptr() as *const c_void,
            layer.w_router.w.as_ptr(),
            r_logits.as_mut_ptr(),
            rows as i32,
            dim as i32,
            N_ROUTED as i32,
        );
        galois_rc_moe_route_gather_bf16_fwd(
            r_logits.as_ptr(),
            h2_bf16.as_ptr() as *const c_void,
            h_packed_bf16.as_mut_ptr() as *mut c_void,
            chosen_i32.as_mut_ptr() as *mut i32,
            dst_pos_i32.as_mut_ptr() as *mut i32,
            gate_f32.as_mut_ptr(),
            offs9.as_mut_ptr(),
            rows as i32,
            dim as i32,
        );
        drop(r_logits);

        let h_base_u16 = h_packed_bf16.as_ptr() as *const u16;
        let ab_base_u16 = ab_packed_bf16.as_mut_ptr() as *mut u16;
        for e in 0..N_ROUTED {
            let off = offs9[e] as usize;
            let m_e = (offs9[e + 1] - offs9[e]) as usize;
            layer.last_counts[e] = m_e;
            if m_e == 0 {
                continue;
            }
            galois_rc_ffn_swiglu_fwd_bf16(
                h_base_u16.add(off * dim) as *const c_void,
                layer.routed_exps[e].w_up.w.as_ptr(),
                layer.routed_exps[e].w_down.w.as_ptr(),
                ab_base_u16.add(off * 2 * ffn_d) as *mut c_void,
                out_packed.as_mut_ptr().add(off * dim),
                m_e as i32,
                dim as i32,
                ffn_d as i32,
                0.0,
            );
        }

        let mut x_out = Buf::uninit(rows * dim);
        galois_rc_moe_combine_fwd(
            x_mid.as_ptr(),
            sh_out.as_ptr(),
            out_packed.as_ptr(),
            dst_pos_i32.as_ptr() as *const i32,
            gate_f32.as_ptr(),
            x_out.as_mut_ptr(),
            rows as i32,
            dim as i32,
        );

        (
            x_out,
            MoeGpuPackTape {
                h2_bf16,
                h_packed_bf16,
                ab_packed_bf16,
                out_packed,
                chosen_i32,
                dst_pos_i32,
                gate_f32,
                offs9,
            },
        )
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn fast_moe_ffn_eval_bf16(
    layer: &MoeLayer,
    x_mid: &Buf,
    h2_bf16: &Buf,
    sh_out: &Buf,
    rows: usize,
) -> Buf {
    let dim = layer.dim;
    let ffn_d = layer.ffn_d;
    let mut r_logits = Buf::uninit(rows * N_ROUTED);
    let mut h_packed_bf16 = alloc_bf16_buf(rows * dim);
    let mut ab_packed_bf16 = alloc_bf16_buf(rows * 2 * ffn_d);
    let mut out_packed = Buf::uninit(rows * dim);
    let mut chosen_i32 = Buf::uninit(rows);
    let mut dst_pos_i32 = Buf::uninit(rows);
    let mut gate_f32 = Buf::uninit(rows);
    let mut offs9 = [0i32; 9];

    unsafe {
        galois_rc_router_fwd_bf16(
            h2_bf16.as_ptr() as *const c_void,
            layer.w_router.w.as_ptr(),
            r_logits.as_mut_ptr(),
            rows as i32,
            dim as i32,
            N_ROUTED as i32,
        );
        galois_rc_moe_route_gather_bf16_fwd(
            r_logits.as_ptr(),
            h2_bf16.as_ptr() as *const c_void,
            h_packed_bf16.as_mut_ptr() as *mut c_void,
            chosen_i32.as_mut_ptr() as *mut i32,
            dst_pos_i32.as_mut_ptr() as *mut i32,
            gate_f32.as_mut_ptr(),
            offs9.as_mut_ptr(),
            rows as i32,
            dim as i32,
        );
        drop(r_logits);

        let h_base_u16 = h_packed_bf16.as_ptr() as *const u16;
        let ab_base_u16 = ab_packed_bf16.as_mut_ptr() as *mut u16;
        for e in 0..N_ROUTED {
            let off = offs9[e] as usize;
            let m_e = (offs9[e + 1] - offs9[e]) as usize;
            if m_e == 0 {
                continue;
            }
            galois_rc_ffn_swiglu_fwd_bf16(
                h_base_u16.add(off * dim) as *const c_void,
                layer.routed_exps[e].w_up.w.as_ptr(),
                layer.routed_exps[e].w_down.w.as_ptr(),
                ab_base_u16.add(off * 2 * ffn_d) as *mut c_void,
                out_packed.as_mut_ptr().add(off * dim),
                m_e as i32,
                dim as i32,
                ffn_d as i32,
                0.0,
            );
        }

        let mut x_out = Buf::uninit(rows * dim);
        galois_rc_moe_combine_fwd(
            x_mid.as_ptr(),
            sh_out.as_ptr(),
            out_packed.as_ptr(),
            dst_pos_i32.as_ptr() as *const i32,
            gate_f32.as_ptr(),
            x_out.as_mut_ptr(),
            rows as i32,
            dim as i32,
        );
        x_out
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn fast_moe_ffn_bwd_bf16(
    layer: &mut MoeLayer,
    dout: &Buf,
    mut dh2_sh_tot: Buf,
    gp: MoeGpuPackTape,
    rows: usize,
) -> Buf {
    let dim = layer.dim;
    let ffn_d = layer.ffn_d;
    let mut dy_packed = Buf::uninit(rows * dim);
    let mut dr_logits = Buf::uninit(rows * N_ROUTED);
    let mut dh_packed = Buf::uninit(rows * dim);

    unsafe {
        galois_rc_moe_bwd_prep(
            dout.as_ptr(),
            gp.out_packed.as_ptr(),
            gp.chosen_i32.as_ptr() as *const i32,
            gp.dst_pos_i32.as_ptr() as *const i32,
            gp.gate_f32.as_ptr(),
            dy_packed.as_mut_ptr(),
            dr_logits.as_mut_ptr(),
            rows as i32,
            dim as i32,
        );

        let h_base_u16 = gp.h_packed_bf16.as_ptr() as *const u16;
        let ab_base_u16 = gp.ab_packed_bf16.as_ptr() as *const u16;
        for e in 0..N_ROUTED {
            let off = gp.offs9[e] as usize;
            let m_e = (gp.offs9[e + 1] - gp.offs9[e]) as usize;
            if m_e == 0 {
                continue;
            }
            let exp = &mut layer.routed_exps[e];
            galois_rc_ffn_swiglu_bwd_bf16(
                dy_packed.as_ptr().add(off * dim),
                h_base_u16.add(off * dim) as *const c_void,
                ab_base_u16.add(off * 2 * ffn_d) as *const c_void,
                exp.w_up.w.as_ptr(),
                exp.w_down.w.as_ptr(),
                dh_packed.as_mut_ptr().add(off * dim),
                exp.w_up.g.as_mut_ptr(),
                exp.w_down.g.as_mut_ptr(),
                m_e as i32,
                dim as i32,
                ffn_d as i32,
                0.0,
            );
        }

        galois_rc_moe_bwd_add_dh(
            dh2_sh_tot.as_mut_ptr(),
            dh_packed.as_ptr(),
            gp.dst_pos_i32.as_ptr() as *const i32,
            rows as i32,
            dim as i32,
        );

        galois_rc_router_bwd_add_bf16(
            dr_logits.as_ptr(),
            gp.h2_bf16.as_ptr() as *const c_void,
            layer.w_router.w.as_ptr(),
            dh2_sh_tot.as_mut_ptr(),
            layer.w_router.g.as_mut_ptr(),
            rows as i32,
            dim as i32,
            N_ROUTED as i32,
        );
    }
    dh2_sh_tot
}

// =============================================================================
// Head-to-Head Legacy vs. Optimized Speed & Numerical Parity Benchmark
// =============================================================================

pub(crate) fn run_speed_and_parity_bench(
    corpora: &[&[u8]; 3],
    en_val: &[u8],
    ja_va: &[u8],
    cd_va: &[u8],
) {
    let seq_len = 256usize;
    let tile_b = 32usize;
    let tile_bytes = tile_b * seq_len;

    println!("\n==========================================================================================");
    println!(
        "  RC-MUON TRAINING EFFICIENCY & NUMERICAL PARITY BENCHMARK (LEGACY vs. OPTIMIZED CUDA)"
    );
    println!("==========================================================================================");

    // -------------------------------------------------------------------------
    // 1. Dense 10.82M Multi-Rate [1t, 4t, 2t, 3t] (80 steps = 200 tiles = 1.64 MB + Full 192K Eval)
    // -------------------------------------------------------------------------
    {
        let mut r = Rng::new(20261214);
        let total_tiles = 200usize;
        let mut sx = Vec::with_capacity(total_tiles * tile_bytes);
        let mut sy = Vec::with_capacity(total_tiles * tile_bytes);
        for _ in 0..total_tiles {
            let (tx, ty) = sample_utf8_batch(corpora, tile_b, seq_len, &mut r);
            sx.extend_from_slice(&tx);
            sy.extend_from_slice(&ty);
        }
        let sched = [1usize, 4, 2, 3];

        let run_dense = |fast: bool| -> (f64, f64, f32) {
            RC_FAST_ENABLED.store(fast, Ordering::Relaxed);
            backend::clear_pool();
            let mut m = DenseTransformer::new(384, 6, 6, 1024, 20261214);
            backend::sync();
            let t0 = Instant::now();
            let mut bo = 0usize;
            for sti in 0..80usize {
                if !fast && sti % 32 == 0 {
                    backend::clear_pool();
                }
                let nt = sched[sti % 4];
                let sb = nt * tile_bytes;
                let frac = bo as f32 / (total_tiles * tile_bytes) as f32;
                let lr = 2.0e-3 * (0.2 + 0.8 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
                let _ = m.train_step_full(
                    &sx[bo..bo + sb],
                    &sy[bo..bo + sb],
                    nt * tile_b,
                    seq_len,
                    lr,
                    0.05,
                    OptKind::RcMuon(8),
                    nt as f32,
                    false,
                );
                bo += sb;
            }
            backend::sync();
            let train_s = t0.elapsed().as_secs_f64();
            let te0 = Instant::now();
            let bpb_en = m.eval_bpb(en_val, 256, 128);
            let bpb_ja = m.eval_bpb(ja_va, 256, 128);
            let bpb_cd = m.eval_bpb(cd_va, 256, 512);
            backend::sync();
            let eval_s = te0.elapsed().as_secs_f64();
            (train_s, eval_s, (bpb_en + bpb_ja + bpb_cd) / 3.0)
        };

        let (tr_leg, ev_leg, bpb_leg) = run_dense(false);
        let (tr_opt, ev_opt, bpb_opt) = run_dense(true);
        let bytes = (200 * tile_bytes) as f64;
        println!("  [1] Dense 10.82M Multi-Rate [1,4,2,3]t (80 steps, 1.64 MB + 192K Eval):");
        println!(
            "      Legacy   : train={:.3}s ({:.0} KB/s) | eval={:.3}s | total={:.3}s | Val BPB={:.6}",
            tr_leg, (bytes / 1024.0) / tr_leg, ev_leg, tr_leg + ev_leg, bpb_leg
        );
        println!(
            "      Optimized: train={:.3}s ({:.0} KB/s) | eval={:.3}s | total={:.3}s | Val BPB={:.6}",
            tr_opt, (bytes / 1024.0) / tr_opt, ev_opt, tr_opt + ev_opt, bpb_opt
        );
        println!(
            "      Speedup  : Train {:.2}x | Eval {:.2}x | Total {:.2}x | |dBPB|={:.6}",
            tr_leg / tr_opt,
            ev_leg / ev_opt,
            (tr_leg + ev_leg) / (tr_opt + ev_opt),
            (bpb_leg - bpb_opt).abs()
        );
    }

    // -------------------------------------------------------------------------
    // 2. Masked SFT 10.82M (80 variable-load steps, 33.5x swing + 192K Eval)
    // -------------------------------------------------------------------------
    {
        let specs_2a: [(usize, usize); 4] = [(1, 230), (4, 38), (1, 225), (2, 89)];
        let mut rng_s = Rng::new(20261214 ^ 0x7772026);
        let mut batches = Vec::with_capacity(80);
        for st in 0..80 {
            let (nt, ptoks) = specs_2a[st % 4];
            let b_sz = nt * tile_b;
            let mut x = Vec::with_capacity(b_sz * seq_len);
            let mut y = Vec::with_capacity(b_sz * seq_len);
            let mut act = Vec::new();
            for b in 0..b_sz {
                let dom = (rng_s.next_u64() % 3) as usize;
                let data = corpora[dom];
                let start = (rng_s.next_u64() as usize) % (data.len() - seq_len - 2);
                for i in 0..seq_len {
                    x.push(data[start + i] as usize);
                    y.push(data[start + i + 1] as usize);
                    if i >= ptoks {
                        act.push(b * seq_len + i);
                    }
                }
            }
            batches.push((x, y, act, b_sz));
        }

        let run_sft = |fast: bool| -> (f64, f64, f32) {
            RC_FAST_ENABLED.store(fast, Ordering::Relaxed);
            backend::clear_pool();
            let mut m = DenseTransformer::new(384, 6, 6, 1024, 20261214);
            backend::sync();
            let t0 = Instant::now();
            for (bi, (x, y, act, b_sz)) in batches.iter().enumerate() {
                if !fast && bi % 32 == 0 {
                    backend::clear_pool();
                }
                let dtau = (act.len() as f32) / 5052.0;
                let _ = m.train_step_masked(
                    x,
                    y,
                    act,
                    *b_sz,
                    seq_len,
                    2.5e-4,
                    0.05,
                    OptKind::RcMuon(8),
                    dtau,
                    false,
                );
            }
            backend::sync();
            let tr_s = t0.elapsed().as_secs_f64();
            let te0 = Instant::now();
            let bpb = (m.eval_response_bpb(en_val, 256, 96, 128)
                + m.eval_response_bpb(ja_va, 256, 96, 128)
                + m.eval_response_bpb(cd_va, 256, 96, 512))
                / 3.0;
            backend::sync();
            let ev_s = te0.elapsed().as_secs_f64();
            (tr_s, ev_s, bpb)
        };

        let (tr_leg, ev_leg, bpb_leg) = run_sft(false);
        let (tr_opt, ev_opt, bpb_opt) = run_sft(true);
        println!(
            "  [2] Masked SFT 10.82M (80 variable-load steps, 33.5x swing + Response-192K Eval):"
        );
        println!(
            "      Legacy   : train={:.3}s | eval={:.3}s | total={:.3}s | Resp BPB={:.6}",
            tr_leg,
            ev_leg,
            tr_leg + ev_leg,
            bpb_leg
        );
        println!(
            "      Optimized: train={:.3}s | eval={:.3}s | total={:.3}s | Resp BPB={:.6}",
            tr_opt,
            ev_opt,
            tr_opt + ev_opt,
            bpb_opt
        );
        println!(
            "      Speedup  : Train {:.2}x | Eval {:.2}x | Total {:.2}x | |dBPB|={:.6}",
            tr_leg / tr_opt,
            ev_leg / ev_opt,
            (tr_leg + ev_leg) / (tr_opt + ev_opt),
            (bpb_leg - bpb_opt).abs()
        );
    }

    // -------------------------------------------------------------------------
    // 3. Sparse MoE 11.81M (Shared + 8-Routed Top-1, 60 steps on [1,3,2]t + 192K Eval)
    // -------------------------------------------------------------------------
    {
        let mut r = Rng::new(20261215);
        let sched = [1usize, 3, 2];
        let mut batches = Vec::with_capacity(60);
        let mut tot_bytes = 0usize;
        for st in 0..60 {
            let nt = sched[st % 3];
            let (x, y) = sample_utf8_batch(corpora, nt * tile_b, seq_len, &mut r);
            tot_bytes += x.len();
            batches.push((x, y, nt * tile_b));
        }

        let run_moe = |fast: bool| -> (f64, f64, f32) {
            RC_FAST_ENABLED.store(fast, Ordering::Relaxed);
            backend::clear_pool();
            let mut m = SparseMoeTransformer::new(384, 6, 4, 768, 20261215);
            backend::sync();
            let t0 = Instant::now();
            for (bi, (x, y, b_sz)) in batches.iter().enumerate() {
                if !fast && bi % 30 == 0 {
                    backend::clear_pool();
                }
                let _ = m.train_step(
                    x,
                    y,
                    *b_sz,
                    seq_len,
                    1.5e-3,
                    0.05,
                    OptKind::RcMuon(8),
                    8192.0,
                    1024.0,
                );
            }
            backend::sync();
            let tr_s = t0.elapsed().as_secs_f64();
            let te0 = Instant::now();
            let bpb = (m.eval_bpb(en_val, 256, 128)
                + m.eval_bpb(ja_va, 256, 128)
                + m.eval_bpb(cd_va, 256, 512))
                / 3.0;
            backend::sync();
            let ev_s = te0.elapsed().as_secs_f64();
            (tr_s, ev_s, bpb)
        };

        let (tr_leg, ev_leg, bpb_leg) = run_moe(false);
        let (tr_opt, ev_opt, bpb_opt) = run_moe(true);
        println!(
            "  [3] Sparse MoE 11.81M Shared+8-Routed Top-1 (60 steps [1,3,2]t, {:.2} MB + 192K Eval):",
            tot_bytes as f64 / (1024.0 * 1024.0)
        );
        println!(
            "      Legacy (PCIe CPU Route) : train={:.3}s ({:.0} KB/s) | eval={:.3}s | total={:.3}s | Val BPB={:.6}",
            tr_leg, (tot_bytes as f64 / 1024.0) / tr_leg, ev_leg, tr_leg + ev_leg, bpb_leg
        );
        println!(
            "      Optimized (100% GPU MoE): train={:.3}s ({:.0} KB/s) | eval={:.3}s | total={:.3}s | Val BPB={:.6}",
            tr_opt, (tot_bytes as f64 / 1024.0) / tr_opt, ev_opt, tr_opt + ev_opt, bpb_opt
        );
        println!(
            "      Speedup                 : Train {:.2}x | Eval {:.2}x | Total {:.2}x | |dBPB|={:.6}",
            tr_leg / tr_opt, ev_leg / ev_opt, (tr_leg + ev_leg) / (tr_opt + ev_opt),
            (bpb_leg - bpb_opt).abs()
        );
    }

    // -------------------------------------------------------------------------
    // 4. Suite-3 Sparse MoE 3.98M (dim=256, 4H, 4L, ffn=384; 60 steps [1,3,2]t + 192K Eval)
    // -------------------------------------------------------------------------
    {
        let mut r = Rng::new(20261216);
        let sched = [1usize, 3, 2];
        let mut batches = Vec::with_capacity(60);
        let mut tot_bytes = 0usize;
        for st in 0..60 {
            let nt = sched[st % 3];
            let (x, y) = sample_utf8_batch(corpora, nt * tile_b, seq_len, &mut r);
            tot_bytes += x.len();
            batches.push((x, y, nt * tile_b));
        }

        let run_moe256 = |fast: bool| -> (f64, f64, f32) {
            RC_FAST_ENABLED.store(fast, Ordering::Relaxed);
            backend::clear_pool();
            let mut m = SparseMoeTransformer::new(256, 4, 4, 384, 20261216);
            backend::sync();
            let t0 = Instant::now();
            for (bi, (x, y, b_sz)) in batches.iter().enumerate() {
                if !fast && bi % 30 == 0 {
                    backend::clear_pool();
                }
                let _ = m.train_step(
                    x,
                    y,
                    *b_sz,
                    seq_len,
                    1.2e-3,
                    0.05,
                    OptKind::RcMuon(8),
                    8192.0,
                    1024.0,
                );
            }
            backend::sync();
            let tr_s = t0.elapsed().as_secs_f64();
            let te0 = Instant::now();
            let bpb = (m.eval_bpb(en_val, 256, 128)
                + m.eval_bpb(ja_va, 256, 128)
                + m.eval_bpb(cd_va, 256, 512))
                / 3.0;
            backend::sync();
            let ev_s = te0.elapsed().as_secs_f64();
            (tr_s, ev_s, bpb)
        };

        let (tr_leg, ev_leg, bpb_leg) = run_moe256(false);
        let (tr_opt, ev_opt, bpb_opt) = run_moe256(true);
        println!(
            "  [4] Suite-3 Sparse MoE (dim=256, 4L, 60 steps [1,3,2]t, {:.2} MB + 192K Eval):",
            tot_bytes as f64 / (1024.0 * 1024.0)
        );
        println!(
            "      Legacy (PCIe CPU Route) : train={:.3}s ({:.0} KB/s) | eval={:.3}s | total={:.3}s | Val BPB={:.6}",
            tr_leg, (tot_bytes as f64 / 1024.0) / tr_leg, ev_leg, tr_leg + ev_leg, bpb_leg
        );
        println!(
            "      Optimized (100% GPU MoE): train={:.3}s ({:.0} KB/s) | eval={:.3}s | total={:.3}s | Val BPB={:.6}",
            tr_opt, (tot_bytes as f64 / 1024.0) / tr_opt, ev_opt, tr_opt + ev_opt, bpb_opt
        );
        println!(
            "      Speedup                 : Train {:.2}x | Eval {:.2}x | Total {:.2}x | |dBPB|={:.6}",
            tr_leg / tr_opt, ev_leg / ev_opt, (tr_leg + ev_leg) / (tr_opt + ev_opt),
            (bpb_leg - bpb_opt).abs()
        );
    }

    // -------------------------------------------------------------------------
    // 5. IEEE-754 Bit-Exact dtau=1.0 Degeneracy Verification (RC-Muon vs NorMuon)
    // -------------------------------------------------------------------------
    RC_FAST_ENABLED.store(true, Ordering::Relaxed);
    {
        let mut rng_g = Rng::new(20261218);
        let (gx, gy) = sample_utf8_batch(corpora, tile_b, seq_len, &mut rng_g);
        backend::clear_pool();
        let mut m_ref = DenseTransformer::new(384, 6, 6, 1024, 20261214);
        let mut grad_snaps: Vec<Vec<Vec<f32>>> = Vec::with_capacity(10);
        for _ in 0..10 {
            let _ = m_ref.forward_backward_masked(
                &gx,
                &gy,
                &(0..tile_bytes).collect::<Vec<_>>(),
                tile_b,
                seq_len,
            );
            let mut snap = Vec::new();
            m_ref.for_each_param_mut(|p| snap.push(p.g.to_vec()));
            grad_snaps.push(snap);
            let _ = m_ref.apply_optimizer(2.0e-3, 0.05, OptKind::NorMuon, 1.0, false);
        }
        let mut ref_w = Vec::new();
        m_ref.for_each_param_mut(|p| ref_w.extend_from_slice(&p.w.to_vec()));
        for &rm in &[8i32, 16] {
            backend::clear_pool();
            let mut m_t = DenseTransformer::new(384, 6, 6, 1024, 20261214);
            for st in 0..10 {
                let mut idx = 0usize;
                m_t.for_each_param_mut(|p| {
                    p.g = Buf::from_slice(&grad_snaps[st][idx]);
                    idx += 1;
                });
                let _ = m_t.apply_optimizer(2.0e-3, 0.05, OptKind::RcMuon(rm), 1.0, false);
            }
            let mut tw = Vec::new();
            m_t.for_each_param_mut(|p| tw.extend_from_slice(&p.w.to_vec()));
            let diff_bits = ref_w
                .iter()
                .zip(&tw)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            println!(
                "  [5] IEEE-754 dtau=1.0 Invariance (rc_mode={:2} vs NorMuon, 10 steps): differing_f32_bits = {} / {}",
                rm, diff_bits, ref_w.len()
            );
            assert_eq!(diff_bits, 0);
        }
    }

    let _ = io::stdout().flush();
}
