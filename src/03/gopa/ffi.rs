//! Safe Rust FFI wrappers for `kernels/next/gopa.cu`.

use std::ffi::c_void;

use crate::backend::Buf;

use super::super::galois_02::ffi::TreeBatchDev;

#[cfg(feature = "cuda")]
extern "C" {
    fn galois02_cuda_upload_raw(host_src: *const c_void, n_bytes: usize) -> *mut c_void;
    fn galois02_cuda_free_raw(dev_ptr: *mut c_void);

    fn gopa_cuda_download_raw(host_dst: *mut c_void, dev_src: *const c_void, n_bytes: usize);
    fn gopa_cuda_memset_zero_raw(dev_ptr: *mut c_void, n_bytes: usize);

    fn gopa_cuda_clause_attn_pool_fwd_f32(
        w_in: *const f32,
        q_pool: *const f32,
        b_slot: *const f32,
        d_macro_word_offs: *const i32,
        d_word_slot: *const i32,
        pooled_out: *mut f32,
        alpha_out: *mut f32,
        n_macros: i32,
        d2: i32,
    );

    fn gopa_cuda_clause_attn_pool_bwd_f32(
        dpooled: *const f32,
        w_in: *const f32,
        q_pool: *const f32,
        alpha_in: *const f32,
        d_macro_word_offs: *const i32,
        d_word_slot: *const i32,
        dw_in: *mut f32,
        dq_pool: *mut f32,
        db_slot: *mut f32,
        n_macros: i32,
        n_words: i32,
        d2: i32,
    );

    fn gopa_cuda_sphere2_norm_fwd_f32(u_in: *const f32, e_out: *mut f32, n_blocks_tot: i32);

    fn gopa_cuda_sphere2_norm_bwd_f32(
        u_in: *const f32,
        de_in: *const f32,
        du_out: *mut f32,
        n_blocks_tot: i32,
    );

    fn gopa_cuda_spin4_operator_fwd_f32(
        z_in: *const f32,
        op_raw: *const f32,
        gamma: *const f32,
        e_hat_out: *mut f32,
        n_rows: i32,
        k_hyp: i32,
        n_blocks: i32,
    );

    fn gopa_cuda_spin4_operator_bwd_f32(
        z_in: *const f32,
        op_raw: *const f32,
        gamma: *const f32,
        de_hat: *const f32,
        dz_in: *mut f32,
        dop_raw: *mut f32,
        dgamma: *mut f32,
        n_rows: i32,
        k_hyp: i32,
        n_blocks: i32,
    );

    fn gopa_cuda_mixture_loss_fwd_bwd_f32(
        e_hat: *const f32,
        e_target: *const f32,
        mode_logits: *const f32,
        valid_mask: *const f32,
        tau_op: f32,
        bal_weight: f32,
        loss_scale: f32,
        compute_grad: i32,
        pi_out: *mut f32,
        resp_out: *mut f32,
        de_hat: *mut f32,
        dmode_logits: *mut f32,
        out_lop: *mut f64,
        out_lbal: *mut f64,
        n_rows: i32,
        k_hyp: i32,
        d3: i32,
    );

    fn gopa_cuda_sigreg_ep17_fwd_bwd_f32(
        x_in: *const f32,
        u_mat: *const f32,
        valid_mask: *const f32,
        loss_scale: f32,
        compute_grad: i32,
        read_loss: i32,
        proj_scratch: *mut f32,
        dproj_scratch: *mut f32,
        dx_inout: *mut f32,
        n_rows: i32,
        d3: i32,
        d_u: i32,
    ) -> f64;

    fn gopa_cuda_revbank_step_fwd_f32(
        q_in: *const f32,
        k_in: *const f32,
        v_in: *const f32,
        theta_qaks: *const f32,
        router_logits: *const f32,
        write_raw: *const f32,
        beta_write_loop: *const f32,
        bk: *mut f32,
        bv: *mut f32,
        mass: *mut f32,
        util: *mut f32,
        pos: *mut i32,
        act_count: *mut i32,
        btpr: *mut f32,
        undo_idx: i32,
        record_undo: i32,
        undo_assign: *mut i32,
        undo_k_old: *mut f32,
        undo_v_old: *mut f32,
        undo_mass_old: *mut f32,
        undo_util_old: *mut f32,
        undo_pos_old: *mut i32,
        undo_btpr_old: *mut f32,
        y_out: *mut f32,
        probs4_out: *mut f32,
        virtual_pos: i32,
        n_heads: i32,
    ) -> f32;

    fn gopa_cuda_revbank_rewind_f32(
        bk: *mut f32,
        bv: *mut f32,
        mass: *mut f32,
        util: *mut f32,
        pos: *mut i32,
        act_count: *mut i32,
        btpr: *mut f32,
        undo_assign: *const i32,
        undo_k_old: *const f32,
        undo_v_old: *const f32,
        undo_mass_old: *const f32,
        undo_util_old: *const f32,
        undo_pos_old: *const i32,
        undo_btpr_old: *const f32,
        cur_undo_ptr: i32,
        target_undo_ptr: i32,
        n_heads: i32,
    );

    fn gopa_cuda_mode_mix_fwd_f32(
        e_hat: *const f32,
        weights: *const f32,
        u_mix_out: *mut f32,
        n_rows: i32,
        k_hyp: i32,
        d3: i32,
    );

    fn gopa_cuda_mode_mix_bwd_f32(
        du_mix: *const f32,
        e_hat: *const f32,
        weights: *const f32,
        e_target_sg: *const f32,
        is_posterior: i32,
        tau_op: f32,
        de_hat_inout: *mut f32,
        dlogits_inout: *mut f32,
        n_rows: i32,
        k_hyp: i32,
        d3: i32,
    );

    fn gopa_cuda_scale_rows_f32(
        x_in: *const f32,
        row_scales: *const f32,
        y_out: *mut f32,
        n_rows: i32,
        dim: i32,
    );

    fn gopa_cuda_blend_rows_f32(
        a_in: *const f32,
        b_in: *const f32,
        choose_b: *const f32,
        y_out: *mut f32,
        n_rows: i32,
        dim: i32,
    );

    fn gopa_cuda_mode_st1hot_fwd_f32(
        e_hat: *const f32,
        weights: *const f32,
        z_hard_out: *mut f32,
        n_rows: i32,
        k_hyp: i32,
        d3: i32,
    );

    fn gopa_cuda_verifier_infonce_fwd_bwd_f32(
        gram: *const f32,
        valid_mask: *const f32,
        tau_ver: f32,
        loss_scale: f32,
        compute_grad: i32,
        dgram_out: *mut f32,
        out_loss: *mut f64,
        n_rows: i32,
        d3: i32,
    );
}

/// Device-resident `i32` buffer for Reversible Shared-Bank `pos`, `act_count`, and `undo_assign`.
pub struct GopaDevI32 {
    #[cfg(feature = "cuda")]
    ptr: *mut c_void,
    len: usize,
}

impl GopaDevI32 {
    pub fn zeros(len: usize) -> Self {
        #[cfg(feature = "cuda")]
        {
            let ptr = unsafe { galois02_cuda_upload_raw(std::ptr::null(), len.max(1) * 4) };
            Self { ptr, len }
        }
        #[cfg(not(feature = "cuda"))]
        {
            Self { len }
        }
    }

    pub fn zero_fill(&mut self) {
        #[cfg(feature = "cuda")]
        unsafe {
            gopa_cuda_memset_zero_raw(self.ptr, self.len * 4);
        }
    }

    pub fn to_vec(&self) -> Vec<i32> {
        let mut out = vec![0i32; self.len];
        #[cfg(feature = "cuda")]
        if self.len > 0 {
            unsafe {
                gopa_cuda_download_raw(out.as_mut_ptr() as *mut c_void, self.ptr, self.len * 4);
            }
        }
        out
    }

    #[cfg(feature = "cuda")]
    #[inline]
    pub fn as_ptr(&self) -> *const i32 {
        self.ptr as *const i32
    }

    #[cfg(feature = "cuda")]
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut i32 {
        self.ptr as *mut i32
    }
}

#[cfg(feature = "cuda")]
impl Drop for GopaDevI32 {
    fn drop(&mut self) {
        unsafe { galois02_cuda_free_raw(self.ptr) };
    }
}

pub fn clause_attn_pool_fwd(
    w_in: &Buf,
    q_pool: &Buf,
    b_slot: &Buf,
    tdev: &TreeBatchDev,
    n_macros: usize,
    n_words: usize,
    d2: usize,
) -> (Buf, Buf) {
    let mut pooled = Buf::uninit(n_macros * d2);
    let mut alpha = Buf::zeros(n_words);
    #[cfg(feature = "cuda")]
    unsafe {
        gopa_cuda_clause_attn_pool_fwd_f32(
            w_in.as_ptr(),
            q_pool.as_ptr(),
            b_slot.as_ptr(),
            tdev.macro_word_offs.as_i32(),
            tdev.word_slot.as_i32(),
            pooled.as_mut_ptr(),
            alpha.as_mut_ptr(),
            n_macros as i32,
            d2 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (w_in, q_pool, b_slot, tdev, &mut pooled, &mut alpha);
        panic!("GOPA requires --features cuda");
    }
    (pooled, alpha)
}

#[allow(clippy::too_many_arguments)]
pub fn clause_attn_pool_bwd(
    dpooled: &Buf,
    w_in: &Buf,
    q_pool: &Buf,
    alpha: &Buf,
    tdev: &TreeBatchDev,
    dq_pool: &mut Buf,
    db_slot: &mut Buf,
    n_macros: usize,
    n_words: usize,
    d2: usize,
) -> Buf {
    let mut dw_in = Buf::uninit(n_words * d2);
    #[cfg(feature = "cuda")]
    unsafe {
        gopa_cuda_clause_attn_pool_bwd_f32(
            dpooled.as_ptr(),
            w_in.as_ptr(),
            q_pool.as_ptr(),
            alpha.as_ptr(),
            tdev.macro_word_offs.as_i32(),
            tdev.word_slot.as_i32(),
            dw_in.as_mut_ptr(),
            dq_pool.as_mut_ptr(),
            db_slot.as_mut_ptr(),
            n_macros as i32,
            n_words as i32,
            d2 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            dpooled, w_in, q_pool, alpha, tdev, dq_pool, db_slot, n_macros, &mut dw_in,
        );
        panic!("GOPA requires --features cuda");
    }
    dw_in
}

pub fn sphere2_norm_fwd(u_in: &Buf, n_blocks_tot: usize) -> Buf {
    assert_eq!(u_in.len(), n_blocks_tot * 4);
    let mut e_out = Buf::uninit(n_blocks_tot * 4);
    #[cfg(feature = "cuda")]
    unsafe {
        gopa_cuda_sphere2_norm_fwd_f32(u_in.as_ptr(), e_out.as_mut_ptr(), n_blocks_tot as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (u_in, &mut e_out);
        panic!("GOPA requires --features cuda");
    }
    e_out
}

pub fn sphere2_norm_bwd(u_in: &Buf, de_in: &Buf, n_blocks_tot: usize) -> Buf {
    assert_eq!(u_in.len(), n_blocks_tot * 4);
    assert_eq!(de_in.len(), n_blocks_tot * 4);
    let mut du_out = Buf::uninit(n_blocks_tot * 4);
    #[cfg(feature = "cuda")]
    unsafe {
        gopa_cuda_sphere2_norm_bwd_f32(
            u_in.as_ptr(),
            de_in.as_ptr(),
            du_out.as_mut_ptr(),
            n_blocks_tot as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (u_in, de_in, &mut du_out);
        panic!("GOPA requires --features cuda");
    }
    du_out
}

pub fn spin4_operator_fwd(
    z_in: &Buf,
    op_raw: &Buf,
    gamma: &Buf,
    n_rows: usize,
    k_hyp: usize,
    n_blocks: usize,
) -> Buf {
    assert_eq!(z_in.len(), n_rows * n_blocks * 4);
    assert_eq!(op_raw.len(), n_rows * k_hyp * n_blocks * 10);
    assert_eq!(gamma.len(), k_hyp * n_blocks);
    let mut e_hat = Buf::uninit(n_rows * k_hyp * n_blocks * 4);
    #[cfg(feature = "cuda")]
    unsafe {
        gopa_cuda_spin4_operator_fwd_f32(
            z_in.as_ptr(),
            op_raw.as_ptr(),
            gamma.as_ptr(),
            e_hat.as_mut_ptr(),
            n_rows as i32,
            k_hyp as i32,
            n_blocks as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (z_in, op_raw, gamma, &mut e_hat);
        panic!("GOPA requires --features cuda");
    }
    e_hat
}

pub fn spin4_operator_bwd(
    z_in: &Buf,
    op_raw: &Buf,
    gamma: &Buf,
    de_hat: &Buf,
    dgamma: &mut Buf,
    n_rows: usize,
    k_hyp: usize,
    n_blocks: usize,
) -> (Buf, Buf) {
    let mut dz_in = Buf::uninit(n_rows * n_blocks * 4);
    let mut dop_raw = Buf::uninit(n_rows * k_hyp * n_blocks * 10);
    #[cfg(feature = "cuda")]
    unsafe {
        gopa_cuda_spin4_operator_bwd_f32(
            z_in.as_ptr(),
            op_raw.as_ptr(),
            gamma.as_ptr(),
            de_hat.as_ptr(),
            dz_in.as_mut_ptr(),
            dop_raw.as_mut_ptr(),
            dgamma.as_mut_ptr(),
            n_rows as i32,
            k_hyp as i32,
            n_blocks as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            z_in,
            op_raw,
            gamma,
            de_hat,
            dgamma,
            &mut dz_in,
            &mut dop_raw,
        );
        panic!("GOPA requires --features cuda");
    }
    (dz_in, dop_raw)
}

#[allow(clippy::too_many_arguments)]
pub fn mixture_loss_fwd_bwd(
    e_hat: &Buf,
    e_target_sg: &Buf,
    mode_logits: &Buf,
    valid_mask: Option<&Buf>,
    tau_op: f32,
    bal_weight: f32,
    loss_scale: f32,
    compute_grad: bool,
    n_rows: usize,
    k_hyp: usize,
    d3: usize,
) -> (f64, f64, Buf, Buf, Option<(Buf, Buf)>) {
    mixture_loss_fwd_bwd_ex(
        e_hat,
        e_target_sg,
        mode_logits,
        valid_mask,
        tau_op,
        bal_weight,
        loss_scale,
        compute_grad,
        true,
        n_rows,
        k_hyp,
        d3,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn mixture_loss_fwd_bwd_ex(
    e_hat: &Buf,
    e_target_sg: &Buf,
    mode_logits: &Buf,
    valid_mask: Option<&Buf>,
    tau_op: f32,
    bal_weight: f32,
    loss_scale: f32,
    compute_grad: bool,
    read_stats: bool,
    n_rows: usize,
    k_hyp: usize,
    d3: usize,
) -> (f64, f64, Buf, Buf, Option<(Buf, Buf)>) {
    assert_eq!(e_hat.len(), n_rows * k_hyp * d3);
    assert_eq!(e_target_sg.len(), n_rows * d3);
    assert_eq!(mode_logits.len(), n_rows * k_hyp);

    let mut pi_out = Buf::uninit(n_rows * k_hyp);
    let mut resp_out = Buf::uninit(n_rows * k_hyp);
    let mut de_opt = if compute_grad {
        Some(Buf::uninit(n_rows * k_hyp * d3))
    } else {
        None
    };
    let mut dl_opt = if compute_grad {
        Some(Buf::uninit(n_rows * k_hyp))
    } else {
        None
    };
    let mut lop = 0.0f64;
    let mut lbal = 0.0f64;

    #[cfg(feature = "cuda")]
    unsafe {
        let vm_ptr = valid_mask.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        let de_ptr = de_opt
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        let dl_ptr = dl_opt
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        let lop_ptr = if read_stats {
            &mut lop as *mut f64
        } else {
            std::ptr::null_mut()
        };
        let lbal_ptr = if read_stats {
            &mut lbal as *mut f64
        } else {
            std::ptr::null_mut()
        };
        gopa_cuda_mixture_loss_fwd_bwd_f32(
            e_hat.as_ptr(),
            e_target_sg.as_ptr(),
            mode_logits.as_ptr(),
            vm_ptr,
            tau_op,
            bal_weight,
            loss_scale,
            i32::from(compute_grad),
            pi_out.as_mut_ptr(),
            resp_out.as_mut_ptr(),
            de_ptr,
            dl_ptr,
            lop_ptr,
            lbal_ptr,
            n_rows as i32,
            k_hyp as i32,
            d3 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            e_hat,
            e_target_sg,
            mode_logits,
            valid_mask,
            tau_op,
            bal_weight,
            loss_scale,
            read_stats,
            &mut pi_out,
            &mut resp_out,
            &mut de_opt,
            &mut dl_opt,
            &mut lop,
            &mut lbal,
        );
        panic!("GOPA requires --features cuda");
    }

    let grads = match (de_opt, dl_opt) {
        (Some(de), Some(dl)) => Some((de, dl)),
        _ => None,
    };
    (lop, lbal, pi_out, resp_out, grads)
}

pub fn sigreg_ep17_fwd_bwd(
    x_in: &Buf,
    u_mat: &Buf,
    valid_mask: Option<&Buf>,
    loss_scale: f32,
    dx_inout: Option<&mut Buf>,
    n_rows: usize,
    d3: usize,
    d_u: usize,
) -> f64 {
    sigreg_ep17_fwd_bwd_ex(
        x_in, u_mat, valid_mask, loss_scale, dx_inout, true, n_rows, d3, d_u,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn sigreg_ep17_fwd_bwd_ex(
    x_in: &Buf,
    u_mat: &Buf,
    valid_mask: Option<&Buf>,
    loss_scale: f32,
    mut dx_inout: Option<&mut Buf>,
    read_loss: bool,
    n_rows: usize,
    d3: usize,
    d_u: usize,
) -> f64 {
    assert_eq!(x_in.len(), n_rows * d3);
    assert_eq!(u_mat.len(), d_u * d3);
    let compute_grad = dx_inout.is_some();
    let mut proj_scratch = Buf::uninit(n_rows * d_u);
    let mut dproj_scratch = if compute_grad {
        Some(Buf::uninit(n_rows * d_u))
    } else {
        None
    };

    #[cfg(feature = "cuda")]
    unsafe {
        let vm_ptr = valid_mask.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        let dp_ptr = dproj_scratch
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        let dx_ptr = dx_inout
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        gopa_cuda_sigreg_ep17_fwd_bwd_f32(
            x_in.as_ptr(),
            u_mat.as_ptr(),
            vm_ptr,
            loss_scale,
            i32::from(compute_grad),
            i32::from(read_loss),
            proj_scratch.as_mut_ptr(),
            dp_ptr,
            dx_ptr,
            n_rows as i32,
            d3 as i32,
            d_u as i32,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x_in,
            u_mat,
            valid_mask,
            loss_scale,
            read_loss,
            &mut dx_inout,
            &mut proj_scratch,
            &mut dproj_scratch,
        );
        panic!("GOPA requires --features cuda");
    }
}

#[allow(clippy::too_many_arguments)]
pub fn revbank_step_fwd(
    q_in: &Buf,
    k_in: &Buf,
    v_in: &Buf,
    theta_qaks: &Buf,
    router_logits: &Buf,
    write_raw: &Buf,
    beta_write_loop: &Buf,
    bk: &mut Buf,
    bv: &mut Buf,
    mass: &mut Buf,
    util: &mut Buf,
    pos: &mut GopaDevI32,
    act_count: &mut GopaDevI32,
    btpr: &mut Buf,
    undo_idx: usize,
    record_undo: bool,
    undo_assign: &mut GopaDevI32,
    undo_k_old: &mut Buf,
    undo_v_old: &mut Buf,
    undo_mass_old: &mut Buf,
    undo_util_old: &mut Buf,
    undo_pos_old: &mut GopaDevI32,
    undo_btpr_old: &mut Buf,
    virtual_pos: i32,
    n_heads: usize,
) -> (Buf, [f32; 4], f32) {
    let mut y_out = Buf::uninit(n_heads * 16);
    let mut p4 = Buf::zeros(4);
    #[cfg(feature = "cuda")]
    let ovw_cost = unsafe {
        gopa_cuda_revbank_step_fwd_f32(
            q_in.as_ptr(),
            k_in.as_ptr(),
            v_in.as_ptr(),
            theta_qaks.as_ptr(),
            router_logits.as_ptr(),
            write_raw.as_ptr(),
            beta_write_loop.as_ptr(),
            bk.as_mut_ptr(),
            bv.as_mut_ptr(),
            mass.as_mut_ptr(),
            util.as_mut_ptr(),
            pos.as_mut_ptr(),
            act_count.as_mut_ptr(),
            btpr.as_mut_ptr(),
            undo_idx as i32,
            i32::from(record_undo),
            undo_assign.as_mut_ptr(),
            undo_k_old.as_mut_ptr(),
            undo_v_old.as_mut_ptr(),
            undo_mass_old.as_mut_ptr(),
            undo_util_old.as_mut_ptr(),
            undo_pos_old.as_mut_ptr(),
            undo_btpr_old.as_mut_ptr(),
            y_out.as_mut_ptr(),
            p4.as_mut_ptr(),
            virtual_pos,
            n_heads as i32,
        )
    };
    #[cfg(not(feature = "cuda"))]
    let ovw_cost = {
        let _ = (
            q_in,
            k_in,
            v_in,
            theta_qaks,
            router_logits,
            write_raw,
            beta_write_loop,
            bk,
            bv,
            mass,
            util,
            pos,
            act_count,
            btpr,
            undo_idx,
            record_undo,
            undo_assign,
            undo_k_old,
            undo_v_old,
            undo_mass_old,
            undo_util_old,
            undo_pos_old,
            undo_btpr_old,
            virtual_pos,
            &mut y_out,
            &mut p4,
        );
        panic!("GOPA requires --features cuda");
    };
    let pv = p4.to_vec();
    (y_out, [pv[0], pv[1], pv[2], pv[3]], ovw_cost)
}

#[allow(clippy::too_many_arguments)]
pub fn revbank_rewind(
    bk: &mut Buf,
    bv: &mut Buf,
    mass: &mut Buf,
    util: &mut Buf,
    pos: &mut GopaDevI32,
    act_count: &mut GopaDevI32,
    btpr: &mut Buf,
    undo_assign: &GopaDevI32,
    undo_k_old: &Buf,
    undo_v_old: &Buf,
    undo_mass_old: &Buf,
    undo_util_old: &Buf,
    undo_pos_old: &GopaDevI32,
    undo_btpr_old: &Buf,
    cur_undo_ptr: usize,
    target_undo_ptr: usize,
    n_heads: usize,
) {
    if cur_undo_ptr <= target_undo_ptr {
        return;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        gopa_cuda_revbank_rewind_f32(
            bk.as_mut_ptr(),
            bv.as_mut_ptr(),
            mass.as_mut_ptr(),
            util.as_mut_ptr(),
            pos.as_mut_ptr(),
            act_count.as_mut_ptr(),
            btpr.as_mut_ptr(),
            undo_assign.as_ptr(),
            undo_k_old.as_ptr(),
            undo_v_old.as_ptr(),
            undo_mass_old.as_ptr(),
            undo_util_old.as_ptr(),
            undo_pos_old.as_ptr(),
            undo_btpr_old.as_ptr(),
            cur_undo_ptr as i32,
            target_undo_ptr as i32,
            n_heads as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            bk,
            bv,
            mass,
            util,
            pos,
            act_count,
            btpr,
            undo_assign,
            undo_k_old,
            undo_v_old,
            undo_mass_old,
            undo_util_old,
            undo_pos_old,
            undo_btpr_old,
            n_heads,
        );
        panic!("GOPA requires --features cuda");
    }
}

pub fn mode_mix_fwd(e_hat: &Buf, weights: &Buf, n_rows: usize, k_hyp: usize, d3: usize) -> Buf {
    let mut u_mix = Buf::uninit(n_rows * d3);
    #[cfg(feature = "cuda")]
    unsafe {
        gopa_cuda_mode_mix_fwd_f32(
            e_hat.as_ptr(),
            weights.as_ptr(),
            u_mix.as_mut_ptr(),
            n_rows as i32,
            k_hyp as i32,
            d3 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (e_hat, weights, k_hyp, &mut u_mix);
        panic!("GOPA requires --features cuda");
    }
    u_mix
}

#[allow(clippy::too_many_arguments)]
pub fn mode_mix_bwd(
    du_mix: &Buf,
    e_hat: &Buf,
    weights: &Buf,
    e_target_sg: Option<&Buf>,
    is_posterior: bool,
    tau_op: f32,
    de_hat_inout: &mut Buf,
    dlogits_inout: &mut Buf,
    n_rows: usize,
    k_hyp: usize,
    d3: usize,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        let tg_ptr = e_target_sg.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        gopa_cuda_mode_mix_bwd_f32(
            du_mix.as_ptr(),
            e_hat.as_ptr(),
            weights.as_ptr(),
            tg_ptr,
            i32::from(is_posterior),
            tau_op,
            de_hat_inout.as_mut_ptr(),
            dlogits_inout.as_mut_ptr(),
            n_rows as i32,
            k_hyp as i32,
            d3 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            du_mix,
            e_hat,
            weights,
            e_target_sg,
            is_posterior,
            tau_op,
            de_hat_inout,
            dlogits_inout,
            n_rows,
            k_hyp,
            d3,
        );
        panic!("GOPA requires --features cuda");
    }
}

pub fn scale_rows(x_in: &Buf, row_scales: &Buf, n_rows: usize, dim: usize) -> Buf {
    let mut y = Buf::uninit(n_rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        gopa_cuda_scale_rows_f32(
            x_in.as_ptr(),
            row_scales.as_ptr(),
            y.as_mut_ptr(),
            n_rows as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x_in, row_scales, &mut y);
        panic!("GOPA requires --features cuda");
    }
    y
}

pub fn blend_rows(a_in: &Buf, b_in: &Buf, choose_b: &Buf, n_rows: usize, dim: usize) -> Buf {
    let mut y = Buf::uninit(n_rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        gopa_cuda_blend_rows_f32(
            a_in.as_ptr(),
            b_in.as_ptr(),
            choose_b.as_ptr(),
            y.as_mut_ptr(),
            n_rows as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (a_in, b_in, choose_b, &mut y);
        panic!("GOPA requires --features cuda");
    }
    y
}

pub fn mode_st1hot_fwd(e_hat: &Buf, weights: &Buf, n_rows: usize, k_hyp: usize, d3: usize) -> Buf {
    let mut z_hard = Buf::uninit(n_rows * d3);
    #[cfg(feature = "cuda")]
    unsafe {
        gopa_cuda_mode_st1hot_fwd_f32(
            e_hat.as_ptr(),
            weights.as_ptr(),
            z_hard.as_mut_ptr(),
            n_rows as i32,
            k_hyp as i32,
            d3 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (e_hat, weights, n_rows, k_hyp, d3, &mut z_hard);
        panic!("GOPA requires --features cuda");
    }
    z_hard
}

pub fn verifier_infonce_fwd_bwd(
    gram: &Buf,
    valid_mask: Option<&Buf>,
    tau_ver: f32,
    loss_scale: f32,
    compute_grad: bool,
    read_loss: bool,
    n_rows: usize,
    d3: usize,
) -> (f64, Option<Buf>) {
    let mut dgram = if compute_grad {
        Some(Buf::uninit(n_rows * n_rows))
    } else {
        None
    };
    let mut l_ver = 0.0f64;
    #[cfg(feature = "cuda")]
    unsafe {
        let vm_ptr = valid_mask.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        let dg_ptr = dgram
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        let out_ptr = if read_loss {
            &mut l_ver as *mut f64
        } else {
            std::ptr::null_mut()
        };
        gopa_cuda_verifier_infonce_fwd_bwd_f32(
            gram.as_ptr(),
            vm_ptr,
            tau_ver,
            loss_scale,
            i32::from(compute_grad),
            dg_ptr,
            out_ptr,
            n_rows as i32,
            d3 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            gram, valid_mask, tau_ver, loss_scale, read_loss, n_rows, d3, &mut dgram, &mut l_ver,
        );
        panic!("GOPA requires --features cuda");
    }
    (l_ver, dgram)
}
