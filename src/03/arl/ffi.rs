//! Safe Rust FFI wrappers for `kernels/next/arl.cu`.

use crate::backend::Buf;

use super::super::galois_02::ffi::{G02RawDev, TreeBatchDev};

#[cfg(feature = "cuda")]
extern "C" {
    fn arl_cuda_per_word_bpb_from_lp256_f32(
        logprobs256: *const f32,
        targets: *const u8,
        byte_to_word: *const i32,
        word_bpb_out: *mut f32,
        nb: i32,
        nw: i32,
    );

    fn arl_cuda_scale_inplace_f32(buf: *mut f32, scale: f32, n: i32);

    fn arl_cuda_gather_rows_f32(
        src: *const f32,
        idx_dev: *const i32,
        dst: *mut f32,
        n_act: i32,
        dim: i32,
    );

    fn arl_cuda_scatter_add_rows_f32(
        src: *const f32,
        idx_dev: *const i32,
        dst: *mut f32,
        n_act: i32,
        dim: i32,
    );

    fn arl_cuda_silu_fwd_f32(x: *const f32, y: *mut f32, n: i32);
    fn arl_cuda_silu_bwd_f32(x: *const f32, dy: *const f32, dx: *mut f32, n: i32);

    fn arl_cuda_z_update_fwd_f32(
        z_prev: *const f32,
        z_core: *const f32,
        surv: *const f32,
        alpha_z: *const f32,
        r_idx: i32,
        z_new: *mut f32,
        dz_step_out: *mut f32,
        n_pad: i32,
        d3: i32,
    );

    fn arl_cuda_z_update_bwd_f32(
        dz_new_tot: *const f32,
        ddz_ext: *const f32,
        z_prev: *const f32,
        z_core: *const f32,
        surv: *const f32,
        alpha_z: *const f32,
        r_idx: i32,
        dz_bypass: *mut f32,
        dz_core: *mut f32,
        dalpha_z: *mut f32,
        n_pad: i32,
        d3: i32,
    );

    fn arl_cuda_commit_fwd_f32(
        y_prev: *const f32,
        z_new: *const f32,
        p_in: *const f32,
        surv: *const f32,
        w_commit_p: *const f32,
        w_commit_d: *const f32,
        b_commit: *const f32,
        seq_offs: *const i32,
        r_idx: i32,
        y_new: *mut f32,
        c_tilde_out: *mut f32,
        bsz: i32,
        w_max: i32,
        d3: i32,
    );

    fn arl_cuda_commit_bwd_f32(
        dy_new: *const f32,
        y_prev: *const f32,
        z_new: *const f32,
        p_in: *const f32,
        surv: *const f32,
        c_tilde_in: *const f32,
        w_commit_p: *const f32,
        w_commit_d: *const f32,
        seq_offs: *const i32,
        r_idx: i32,
        dy_prev: *mut f32,
        dp_out: *mut f32,
        dz_from_v: *mut f32,
        dw_commit_p: *mut f32,
        dw_commit_d: *mut f32,
        db_commit: *mut f32,
        bsz: i32,
        w_max: i32,
        d3: i32,
    );

    fn arl_cuda_router_fwd_f32(
        z_prev: *const f32,
        y_prev: *const f32,
        w_route_z: *const f32,
        w_route_gap: *const f32,
        scale_gap: *const f32,
        bias_route: *const f32,
        seq_offs: *const i32,
        r_idx: i32,
        q_out: *mut f32,
        delta_hat_out: *mut f32,
        bsz: i32,
        w_max: i32,
        d3: i32,
    );

    fn arl_cuda_init_surv_f32(surv_out: *mut f32, seq_offs: *const i32, bsz: i32, w_max: i32);

    fn arl_cuda_update_surv_inplace_f32(
        surv_inout: *mut f32,
        delta_hat: *const f32,
        seq_offs: *const i32,
        bias_off: f32,
        tau_thresh: f32,
        read_stats: i32,
        host_occ_sum_out: *mut f32,
        host_dh_sum_out: *mut f32,
        bsz: i32,
        w_max: i32,
    );

    fn arl_cuda_build_oracle_target_pad_f32(
        p0: *const f32,
        p1: *const f32,
        p2: *const f32,
        p3: *const f32,
        p4: *const f32,
        p5: *const f32,
        r_idx: i32,
        r_active: i32,
        seq_offs: *const i32,
        tgt_pad_out: *mut f32,
        bsz: i32,
        w_max: i32,
    );

    fn arl_cuda_router_loss_bwd_ex_f32(
        z_prev: *const f32,
        y_prev: *const f32,
        q_in: *const f32,
        delta_hat: *const f32,
        target_pad: *const f32,
        seq_offs: *const i32,
        r_idx: i32,
        loss_scale: f32,
        read_loss: i32,
        dw_route_z: *mut f32,
        dw_route_gap: *mut f32,
        dscale_gap: *mut f32,
        dbias_route: *mut f32,
        bsz: i32,
        w_max: i32,
        d3: i32,
    ) -> f64;
}

pub fn per_word_bpb_from_lp256(lp256: &Buf, tdev: &TreeBatchDev, nb: usize, nw: usize) -> Buf {
    let mut out = Buf::zeros(nw.max(1));
    #[cfg(feature = "cuda")]
    unsafe {
        arl_cuda_per_word_bpb_from_lp256_f32(
            lp256.as_ptr(),
            tdev.targets_u8.as_u8(),
            tdev.byte_to_word.as_i32(),
            out.as_mut_ptr(),
            nb as i32,
            nw as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (lp256, tdev, nb, nw, &mut out);
        panic!("ARL requires --features cuda");
    }
    out
}

pub fn scale_inplace(buf: &mut Buf, scale: f32) {
    let n = buf.len();
    if n == 0 || (scale - 1.0).abs() < 1e-12 {
        return;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        arl_cuda_scale_inplace_f32(buf.as_mut_ptr(), scale, n as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (buf, scale);
        panic!("ARL requires --features cuda");
    }
}

pub fn gather_rows(src: &Buf, d_idx: &G02RawDev, n_act: usize, dim: usize) -> Buf {
    let mut dst = Buf::uninit((n_act * dim).max(1));
    #[cfg(feature = "cuda")]
    if n_act > 0 && dim > 0 {
        unsafe {
            arl_cuda_gather_rows_f32(
                src.as_ptr(),
                d_idx.as_i32(),
                dst.as_mut_ptr(),
                n_act as i32,
                dim as i32,
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (src, d_idx, n_act, dim, &mut dst);
        panic!("ARL requires --features cuda");
    }
    dst
}

pub fn scatter_add_rows(src: &Buf, d_idx: &G02RawDev, dst: &mut Buf, n_act: usize, dim: usize) {
    #[cfg(feature = "cuda")]
    if n_act > 0 && dim > 0 {
        unsafe {
            arl_cuda_scatter_add_rows_f32(
                src.as_ptr(),
                d_idx.as_i32(),
                dst.as_mut_ptr(),
                n_act as i32,
                dim as i32,
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (src, d_idx, dst, n_act, dim);
        panic!("ARL requires --features cuda");
    }
}

pub fn silu_fwd(x: &Buf) -> Buf {
    let n = x.len();
    let mut y = Buf::uninit(n.max(1));
    #[cfg(feature = "cuda")]
    if n > 0 {
        unsafe {
            arl_cuda_silu_fwd_f32(x.as_ptr(), y.as_mut_ptr(), n as i32);
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, &mut y);
        panic!("ARL requires --features cuda");
    }
    y
}

pub fn silu_bwd(x: &Buf, dy: &Buf) -> Buf {
    let n = x.len();
    let mut dx = Buf::uninit(n.max(1));
    #[cfg(feature = "cuda")]
    if n > 0 {
        unsafe {
            arl_cuda_silu_bwd_f32(x.as_ptr(), dy.as_ptr(), dx.as_mut_ptr(), n as i32);
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, dy, &mut dx);
        panic!("ARL requires --features cuda");
    }
    dx
}

pub fn z_update_fwd(
    z_prev: &Buf,
    z_core: &Buf,
    surv: &Buf,
    alpha_z: &Buf,
    r_idx: usize,
    n_pad: usize,
    d3: usize,
) -> (Buf, Buf) {
    let len = (n_pad * d3).max(1);
    let mut z_new = Buf::uninit(len);
    let mut dz_step = Buf::uninit(len);
    #[cfg(feature = "cuda")]
    if n_pad > 0 && d3 > 0 {
        unsafe {
            arl_cuda_z_update_fwd_f32(
                z_prev.as_ptr(),
                z_core.as_ptr(),
                surv.as_ptr(),
                alpha_z.as_ptr(),
                r_idx as i32,
                z_new.as_mut_ptr(),
                dz_step.as_mut_ptr(),
                n_pad as i32,
                d3 as i32,
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            z_prev,
            z_core,
            surv,
            alpha_z,
            r_idx,
            n_pad,
            d3,
            &mut z_new,
            &mut dz_step,
        );
        panic!("ARL requires --features cuda");
    }
    (z_new, dz_step)
}

#[allow(clippy::too_many_arguments)]
pub fn z_update_bwd(
    dz_new_tot: &Buf,
    ddz_ext: &Buf,
    z_prev: &Buf,
    z_core: &Buf,
    surv: &Buf,
    alpha_z: &Buf,
    dalpha_z: &mut Buf,
    r_idx: usize,
    n_pad: usize,
    d3: usize,
) -> (Buf, Buf) {
    let len = (n_pad * d3).max(1);
    let mut dz_bypass = Buf::uninit(len);
    let mut dz_core = Buf::uninit(len);
    #[cfg(feature = "cuda")]
    if n_pad > 0 && d3 > 0 {
        unsafe {
            arl_cuda_z_update_bwd_f32(
                dz_new_tot.as_ptr(),
                ddz_ext.as_ptr(),
                z_prev.as_ptr(),
                z_core.as_ptr(),
                surv.as_ptr(),
                alpha_z.as_ptr(),
                r_idx as i32,
                dz_bypass.as_mut_ptr(),
                dz_core.as_mut_ptr(),
                dalpha_z.as_mut_ptr(),
                n_pad as i32,
                d3 as i32,
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            dz_new_tot,
            ddz_ext,
            z_prev,
            z_core,
            surv,
            alpha_z,
            dalpha_z,
            r_idx,
            &mut dz_bypass,
            &mut dz_core,
        );
        panic!("ARL requires --features cuda");
    }
    (dz_bypass, dz_core)
}

#[allow(clippy::too_many_arguments)]
pub fn commit_fwd(
    y_prev: &Buf,
    z_new: &Buf,
    p_in: &Buf,
    surv: &Buf,
    w_commit_p: &Buf,
    w_commit_d: &Buf,
    b_commit: &Buf,
    d_seq_offs: &G02RawDev,
    r_idx: usize,
    bsz: usize,
    w_max: usize,
    d3: usize,
) -> (Buf, Buf) {
    let n_pad = bsz * w_max;
    let mut y_new = Buf::uninit((n_pad * d3).max(1));
    let mut c_tilde = Buf::uninit(n_pad.max(1));
    #[cfg(feature = "cuda")]
    if n_pad > 0 && d3 > 0 {
        unsafe {
            arl_cuda_commit_fwd_f32(
                y_prev.as_ptr(),
                z_new.as_ptr(),
                p_in.as_ptr(),
                surv.as_ptr(),
                w_commit_p.as_ptr(),
                w_commit_d.as_ptr(),
                b_commit.as_ptr(),
                d_seq_offs.as_i32(),
                r_idx as i32,
                y_new.as_mut_ptr(),
                c_tilde.as_mut_ptr(),
                bsz as i32,
                w_max as i32,
                d3 as i32,
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            y_prev,
            z_new,
            p_in,
            surv,
            w_commit_p,
            w_commit_d,
            b_commit,
            d_seq_offs,
            r_idx,
            &mut y_new,
            &mut c_tilde,
        );
        panic!("ARL requires --features cuda");
    }
    (y_new, c_tilde)
}

#[allow(clippy::too_many_arguments)]
pub fn commit_bwd(
    dy_new: &Buf,
    y_prev: &Buf,
    z_new: &Buf,
    p_in: &Buf,
    surv: &Buf,
    c_tilde: &Buf,
    w_commit_p: &Buf,
    w_commit_d: &Buf,
    dw_commit_p: &mut Buf,
    dw_commit_d: &mut Buf,
    db_commit: &mut Buf,
    d_seq_offs: &G02RawDev,
    r_idx: usize,
    bsz: usize,
    w_max: usize,
    d3: usize,
) -> (Buf, Buf, Buf) {
    let n_pad = bsz * w_max;
    let len = (n_pad * d3).max(1);
    let mut dy_prev = Buf::uninit(len);
    let mut dp = Buf::uninit(len);
    let mut dz_from_v = Buf::uninit(len);
    #[cfg(feature = "cuda")]
    if n_pad > 0 && d3 > 0 {
        unsafe {
            arl_cuda_commit_bwd_f32(
                dy_new.as_ptr(),
                y_prev.as_ptr(),
                z_new.as_ptr(),
                p_in.as_ptr(),
                surv.as_ptr(),
                c_tilde.as_ptr(),
                w_commit_p.as_ptr(),
                w_commit_d.as_ptr(),
                d_seq_offs.as_i32(),
                r_idx as i32,
                dy_prev.as_mut_ptr(),
                dp.as_mut_ptr(),
                dz_from_v.as_mut_ptr(),
                dw_commit_p.as_mut_ptr(),
                dw_commit_d.as_mut_ptr(),
                db_commit.as_mut_ptr(),
                bsz as i32,
                w_max as i32,
                d3 as i32,
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            dy_new,
            y_prev,
            z_new,
            p_in,
            surv,
            c_tilde,
            w_commit_p,
            w_commit_d,
            dw_commit_p,
            dw_commit_d,
            db_commit,
            d_seq_offs,
            r_idx,
            &mut dy_prev,
            &mut dp,
            &mut dz_from_v,
        );
        panic!("ARL requires --features cuda");
    }
    (dy_prev, dp, dz_from_v)
}

#[allow(clippy::too_many_arguments)]
pub fn router_fwd(
    z_prev: &Buf,
    y_prev: &Buf,
    w_route_z: &Buf,
    w_route_gap: &Buf,
    scale_gap: &Buf,
    bias_route: &Buf,
    d_seq_offs: &G02RawDev,
    r_idx: usize,
    bsz: usize,
    w_max: usize,
    d3: usize,
) -> (Buf, Buf) {
    let n_pad = bsz * w_max;
    let mut q_out = Buf::zeros(n_pad.max(1));
    let mut delta_hat = Buf::zeros(n_pad.max(1));
    #[cfg(feature = "cuda")]
    if n_pad > 0 && d3 > 0 {
        unsafe {
            arl_cuda_router_fwd_f32(
                z_prev.as_ptr(),
                y_prev.as_ptr(),
                w_route_z.as_ptr(),
                w_route_gap.as_ptr(),
                scale_gap.as_ptr(),
                bias_route.as_ptr(),
                d_seq_offs.as_i32(),
                r_idx as i32,
                q_out.as_mut_ptr(),
                delta_hat.as_mut_ptr(),
                bsz as i32,
                w_max as i32,
                d3 as i32,
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            z_prev,
            y_prev,
            w_route_z,
            w_route_gap,
            scale_gap,
            bias_route,
            d_seq_offs,
            r_idx,
            &mut q_out,
            &mut delta_hat,
        );
        panic!("ARL requires --features cuda");
    }
    (q_out, delta_hat)
}

pub fn init_surv_gpu(d_seq_offs: &G02RawDev, bsz: usize, w_max: usize) -> Buf {
    let mut out = Buf::uninit(bsz * w_max);
    #[cfg(feature = "cuda")]
    unsafe {
        arl_cuda_init_surv_f32(
            out.as_mut_ptr(),
            d_seq_offs.as_i32(),
            bsz as i32,
            w_max as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (d_seq_offs, bsz, w_max, &mut out);
        panic!("ARL requires --features cuda");
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn update_surv_inplace_gpu(
    surv_inout: &mut Buf,
    delta_hat: &Buf,
    d_seq_offs: &G02RawDev,
    bias_off: f32,
    tau_thresh: f32,
    read_stats: bool,
    bsz: usize,
    w_max: usize,
) -> (f32, f32) {
    let mut occ_sum = 0.0f32;
    let mut dh_sum = 0.0f32;
    #[cfg(feature = "cuda")]
    unsafe {
        arl_cuda_update_surv_inplace_f32(
            surv_inout.as_mut_ptr(),
            delta_hat.as_ptr(),
            d_seq_offs.as_i32(),
            bias_off,
            tau_thresh,
            i32::from(read_stats),
            &mut occ_sum,
            &mut dh_sum,
            bsz as i32,
            w_max as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            surv_inout,
            delta_hat,
            d_seq_offs,
            bias_off,
            tau_thresh,
            read_stats,
            bsz,
            w_max,
            &mut occ_sum,
            &mut dh_sum,
        );
        panic!("ARL requires --features cuda");
    }
    (occ_sum, dh_sum)
}

pub fn build_oracle_target_pad_gpu(
    wbpb_devs: &[Buf],
    r_idx: usize,
    d_seq_offs: &G02RawDev,
    bsz: usize,
    w_max: usize,
) -> Buf {
    let r_active = wbpb_devs.len();
    assert!(r_idx >= 1 && r_idx < r_active && r_active <= 6);
    let mut out = Buf::uninit(bsz * w_max);
    #[cfg(feature = "cuda")]
    unsafe {
        let mut ps = [std::ptr::null(); 6];
        for (i, b) in wbpb_devs.iter().enumerate() {
            ps[i] = b.as_ptr();
        }
        arl_cuda_build_oracle_target_pad_f32(
            ps[0],
            ps[1],
            ps[2],
            ps[3],
            ps[4],
            ps[5],
            r_idx as i32,
            r_active as i32,
            d_seq_offs.as_i32(),
            out.as_mut_ptr(),
            bsz as i32,
            w_max as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (wbpb_devs, r_idx, d_seq_offs, bsz, w_max, &mut out);
        panic!("ARL requires --features cuda");
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn router_loss_bwd(
    z_prev: &Buf,
    y_prev: &Buf,
    q_in: &Buf,
    delta_hat: &Buf,
    target_pad: &Buf,
    d_seq_offs: &G02RawDev,
    r_idx: usize,
    loss_scale: f32,
    dw_route_z: &mut Buf,
    dw_route_gap: &mut Buf,
    dscale_gap: &mut Buf,
    dbias_route: &mut Buf,
    bsz: usize,
    w_max: usize,
    d3: usize,
) -> f64 {
    router_loss_bwd_ex(
        z_prev,
        y_prev,
        q_in,
        delta_hat,
        target_pad,
        d_seq_offs,
        r_idx,
        loss_scale,
        true,
        dw_route_z,
        dw_route_gap,
        dscale_gap,
        dbias_route,
        bsz,
        w_max,
        d3,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn router_loss_bwd_ex(
    z_prev: &Buf,
    y_prev: &Buf,
    q_in: &Buf,
    delta_hat: &Buf,
    target_pad: &Buf,
    d_seq_offs: &G02RawDev,
    r_idx: usize,
    loss_scale: f32,
    read_loss: bool,
    dw_route_z: &mut Buf,
    dw_route_gap: &mut Buf,
    dscale_gap: &mut Buf,
    dbias_route: &mut Buf,
    bsz: usize,
    w_max: usize,
    d3: usize,
) -> f64 {
    #[cfg(feature = "cuda")]
    unsafe {
        arl_cuda_router_loss_bwd_ex_f32(
            z_prev.as_ptr(),
            y_prev.as_ptr(),
            q_in.as_ptr(),
            delta_hat.as_ptr(),
            target_pad.as_ptr(),
            d_seq_offs.as_i32(),
            r_idx as i32,
            loss_scale,
            i32::from(read_loss),
            dw_route_z.as_mut_ptr(),
            dw_route_gap.as_mut_ptr(),
            dscale_gap.as_mut_ptr(),
            dbias_route.as_mut_ptr(),
            bsz as i32,
            w_max as i32,
            d3 as i32,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            z_prev,
            y_prev,
            q_in,
            delta_hat,
            target_pad,
            d_seq_offs,
            r_idx,
            loss_scale,
            read_loss,
            dw_route_z,
            dw_route_gap,
            dscale_gap,
            dbias_route,
            bsz,
            w_max,
            d3,
        );
        panic!("ARL requires --features cuda");
    }
}
