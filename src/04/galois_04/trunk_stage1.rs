//! Trunk Stage 1: `GOPA Spin(4)` (`S^3` Isometric Rotation + `K_hyp = 4` + `SIGReg` + `< 20 us` BF16 Undo Rewind)
//! & `O(1)` `128 KB` Chunked Gated-Delta Matrix Whiteboard `S` (`W = 32` WY Lower-Triangular Solve, BF16/FP32, NO FP8).
//! Placed BEFORE `MES-MoE` so `Loop 1` already reads historical context and variable bindings.

use std::time::Instant;

use crate::backend::{self, Buf, Rng};

use super::de_ice::{
    whiteboard_batched_readonly_lookup_bwd, whiteboard_batched_readonly_lookup_fwd,
};
use super::ice::{seg_conv5_opt_bwd, seg_conv5_opt_fwd};
use super::spec::Galois04Config;
use super::types::{
    clone_buf_d2d, i32_slice_to_buf, GateReport, ParamGradRef, ParamKind, WhiteboardBank,
};

const WY_W: usize = 32;

/// Multi-sequence batching descriptor for parallel `B x H` `WY32` Whiteboard solve & `Loop 2+` per-seq lookup.
pub struct Stage1BatchSpec<'a> {
    pub n_seqs: usize,
    pub total_wy_chunks: usize,
    pub seq_phrase_offs: &'a [i32],
    pub seq_phrase_offs_dev: &'a Buf,
    pub seq_chunk_offs_dev: &'a Buf,
    pub active_seq_ids: &'a [i32],
    pub active_seq_ids_dev: &'a Buf,
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn g04_rowwise_softmax_fwd_f32(logits: *const f32, probs: *mut f32, rows: i32, cols: i32);
    fn g04_rowwise_softmax_bwd_f32(
        probs: *const f32,
        d_probs: *const f32,
        d_logits: *mut f32,
        rows: i32,
        cols: i32,
    );
    fn g04_gopa_spin4_fwd_f32(
        z_in: *const f32,
        quat_params: *const f32,
        branch_probs: *const f32,
        z_rot_out: *mut f32,
        rows: i32,
        dim: i32,
        k_hyp: i32,
    );
    fn g04_gopa_spin4_bwd_f32(
        z_in: *const f32,
        quat_params: *const f32,
        branch_probs: *const f32,
        dz_rot: *const f32,
        dz_in: *mut f32,
        d_quat_params: *mut f32,
        d_branch_probs: *mut f32,
        rows: i32,
        dim: i32,
        k_hyp: i32,
    );
    fn g04_wb_pack_bf16(s_f32: *const f32, s_bf16_packed: *mut std::ffi::c_void, n_elems: i32);
    fn g04_wb_unpack_bf16(s_bf16_packed: *const std::ffi::c_void, s_f32: *mut f32, n_elems: i32);
    fn g04_wb_recurrent_seq_bf16(
        q_all: *const f32,
        k_all: *const f32,
        v_all: *const f32,
        alpha_all: *const f32,
        beta_all: *const f32,
        s_bank: *mut f32,
        mem_out: *mut f32,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
    );
    fn g04_wb_wy32_fwd_bf16(
        q_all: *const f32,
        k_all: *const f32,
        v_all: *const f32,
        alpha_all: *const f32,
        beta_all: *const f32,
        s_bank: *mut f32,
        s_ckpts: *mut f32,
        u_tape: *mut f32,
        mem_out: *mut f32,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
    );
    fn g04_wb_wy32_bwd_bf16(
        q_all: *const f32,
        k_all: *const f32,
        v_all: *const f32,
        alpha_all: *const f32,
        beta_all: *const f32,
        s_ckpts: *const f32,
        d_mem_out: *const f32,
        dq_all: *mut f32,
        dk_all: *mut f32,
        dv_all: *mut f32,
        dalpha_all: *mut f32,
        dbeta_all: *mut f32,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
    );
    fn g04_wb_wy32_varlen_fwd_bf16(
        q_all: *const f32,
        k_all: *const f32,
        v_all: *const f32,
        alpha_all: *const f32,
        beta_all: *const f32,
        seq_phrase_offs_dev: *const i32,
        seq_chunk_offs_dev: *const i32,
        s_bank: *mut f32,
        s_ckpts: *mut f32,
        u_tape: *mut f32,
        mem_out: *mut f32,
        n_seqs: i32,
        n_heads: i32,
        head_dim: i32,
    );
    fn g04_wb_wy32_varlen_bwd_bf16(
        q_all: *const f32,
        k_all: *const f32,
        v_all: *const f32,
        alpha_all: *const f32,
        beta_all: *const f32,
        seq_phrase_offs_dev: *const i32,
        seq_chunk_offs_dev: *const i32,
        s_ckpts: *const f32,
        d_mem_out: *const f32,
        dq_all: *mut f32,
        dk_all: *mut f32,
        dv_all: *mut f32,
        dalpha_all: *mut f32,
        dbeta_all: *mut f32,
        n_seqs: i32,
        n_heads: i32,
        head_dim: i32,
    );
    fn g04_wb_causal_step_readout_fwd_bf16(
        s_ckpts: *const f32,
        k_all: *const f32,
        alpha_all: *const f32,
        u_tape: *const f32,
        phrase_chunk_ids_dev: *const i32,
        phrase_chunk_pos_dev: *const i32,
        q_rows: *const f32,
        query_phrase_ids_dev: *const i32,
        mem_out: *mut f32,
        n_queries: i32,
        n_heads: i32,
        head_dim: i32,
    );
    fn g04_wb_causal_step_readout_bwd_bf16(
        s_ckpts: *const f32,
        k_all: *const f32,
        alpha_all: *const f32,
        u_tape: *const f32,
        phrase_chunk_ids_dev: *const i32,
        phrase_chunk_pos_dev: *const i32,
        q_rows: *const f32,
        d_mem: *const f32,
        query_phrase_ids_dev: *const i32,
        dq_rows: *mut f32,
        n_queries: i32,
        n_heads: i32,
        head_dim: i32,
    );
    fn g04_swa32_varlen_fwd_f32(
        q_all: *const f32,
        k_all: *const f32,
        v_all: *const f32,
        log_tau: *const f32,
        alibi_raw: *const f32,
        head_scale: *const f32,
        row_seq_ids_dev: *const i32,
        out: *mut f32,
        total_rows: i32,
        n_heads: i32,
        head_dim: i32,
        accum_out: i32,
    );
    fn g04_swa32_varlen_bwd_f32(
        q_all: *const f32,
        k_all: *const f32,
        v_all: *const f32,
        log_tau: *const f32,
        alibi_raw: *const f32,
        head_scale: *const f32,
        d_out: *const f32,
        row_seq_ids_dev: *const i32,
        dq_all: *mut f32,
        dk_all: *mut f32,
        dv_all: *mut f32,
        d_log_tau: *mut f32,
        d_alibi_raw: *mut f32,
        d_head_scale: *mut f32,
        total_rows: i32,
        n_heads: i32,
        head_dim: i32,
        accum_dq: i32,
    );
    fn g04_swa32_indexed_readout_fwd_f32(
        k_all: *const f32,
        v_all: *const f32,
        log_tau: *const f32,
        alibi_raw: *const f32,
        head_scale: *const f32,
        kv_seq_ids_dev: *const i32,
        q_rows: *const f32,
        query_kv_ids_dev: *const i32,
        mem_out: *mut f32,
        total_kv_rows: i32,
        n_queries: i32,
        n_heads: i32,
        head_dim: i32,
        accum_out: i32,
    );
    fn g04_swa32_indexed_readout_bwd_f32(
        k_all: *const f32,
        v_all: *const f32,
        log_tau: *const f32,
        alibi_raw: *const f32,
        head_scale: *const f32,
        kv_seq_ids_dev: *const i32,
        q_rows: *const f32,
        d_mem: *const f32,
        query_kv_ids_dev: *const i32,
        dq_rows: *mut f32,
        total_kv_rows: i32,
        n_queries: i32,
        n_heads: i32,
        head_dim: i32,
        accum_dq: i32,
    );
}

pub const SWA_WIN: usize = 32;

/// Initializes per-head multi-scale geometric ALiBi slopes (`softplus^{-1}(slope_h)`).
pub fn make_alibi_raw_init(n_heads: usize) -> Buf {
    let denom = n_heads.max(1) as f32;
    let vals: Vec<f32> = (0..n_heads)
        .map(|h| {
            let slope = 1.5_f32 * 2.0_f32.powf(-6.0 * (h as f32) / denom);
            (slope.exp() - 1.0).max(1e-4).ln()
        })
        .collect();
    Buf::from_slice(&vals)
}

#[allow(clippy::too_many_arguments)]
pub fn swa32_varlen_fwd_into(
    q_all: &Buf,
    k_all: &Buf,
    v_all: &Buf,
    log_tau: &Buf,
    alibi_raw: &Buf,
    head_scale: Option<&Buf>,
    row_seq_ids: Option<(&Buf, &[i32])>,
    out: &mut Buf,
    total_rows: usize,
    n_heads: usize,
    head_dim: usize,
    accum_out: bool,
) {
    if total_rows == 0 || n_heads == 0 || head_dim == 0 {
        return;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        let scale_ptr = head_scale.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        let seq_ptr = row_seq_ids
            .map(|(dev, _)| dev.as_ptr() as *const i32)
            .unwrap_or(std::ptr::null());
        g04_swa32_varlen_fwd_f32(
            q_all.as_ptr(),
            k_all.as_ptr(),
            v_all.as_ptr(),
            log_tau.as_ptr(),
            alibi_raw.as_ptr(),
            scale_ptr,
            seq_ptr,
            out.as_mut_ptr(),
            total_rows as i32,
            n_heads as i32,
            head_dim as i32,
            if accum_out { 1 } else { 0 },
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let qv = q_all.to_vec();
        let kv = k_all.to_vec();
        let vv = v_all.to_vec();
        let ltv = log_tau.to_vec();
        let arv = alibi_raw.to_vec();
        let scv = head_scale
            .map(|b| b.to_vec())
            .unwrap_or_else(|| vec![1.0; n_heads]);
        let mut ov = if accum_out {
            out.to_vec()
        } else {
            vec![0.0f32; total_rows * n_heads * head_dim]
        };
        for r in 0..total_rows {
            let my_seq = row_seq_ids.map(|(_, h)| h[r]).unwrap_or(0);
            let max_lag = r.min(SWA_WIN - 1);
            for h in 0..n_heads {
                let lt = ltv[h].clamp(-2.0, 4.0);
                let tau = lt.exp();
                let ar = arv[h];
                let slope = if ar >= 10.0 {
                    ar
                } else {
                    (1.0 + ar.exp()).ln()
                };
                let scale_h = scv[h];
                let q_off = (r * n_heads + h) * head_dim;
                let q_sq: f32 = (0..head_dim).map(|d| qv[q_off + d] * qv[q_off + d]).sum();
                let qin = 1.0 / (q_sq + 1e-6).sqrt();

                let mut scores = [f32::NEG_INFINITY; SWA_WIN];
                let mut valid_cnt = 0usize;
                for lag in 0..=max_lag {
                    let j = r - lag;
                    let j_seq = row_seq_ids.map(|(_, hs)| hs[j]).unwrap_or(0);
                    if j_seq != my_seq {
                        break;
                    }
                    let k_off = (j * n_heads + h) * head_dim;
                    let k_sq: f32 = (0..head_dim).map(|d| kv[k_off + d] * kv[k_off + d]).sum();
                    let kin = 1.0 / (k_sq + 1e-6).sqrt();
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += (qv[q_off + d] * qin) * (kv[k_off + d] * kin);
                    }
                    scores[lag] = tau * dot - slope * (lag as f32);
                    valid_cnt = lag + 1;
                }
                let mx = scores[..valid_cnt]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max);
                let mut sm = 0.0f32;
                let mut probs = [0.0f32; SWA_WIN];
                for lag in 0..valid_cnt {
                    let e = (scores[lag] - mx).exp();
                    probs[lag] = e;
                    sm += e;
                }
                let inv_sm = 1.0 / sm.max(1e-30);
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for lag in 0..valid_cnt {
                        let v_off = ((r - lag) * n_heads + h) * head_dim;
                        acc += (probs[lag] * inv_sm) * vv[v_off + d];
                    }
                    if accum_out {
                        ov[q_off + d] += scale_h * acc;
                    } else {
                        ov[q_off + d] = scale_h * acc;
                    }
                }
            }
        }
        *out = Buf::from_slice(&ov);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn swa32_varlen_bwd_into(
    q_all: &Buf,
    k_all: &Buf,
    v_all: &Buf,
    log_tau: &Buf,
    alibi_raw: &Buf,
    head_scale: Option<&Buf>,
    d_out: &Buf,
    row_seq_ids_dev: Option<&Buf>,
    dq_all: &mut Buf,
    dk_all: &mut Buf,
    dv_all: &mut Buf,
    d_log_tau: &mut Buf,
    d_alibi_raw: &mut Buf,
    d_head_scale: Option<&mut Buf>,
    total_rows: usize,
    n_heads: usize,
    head_dim: usize,
    accum_dq: bool,
) {
    if total_rows == 0 || n_heads == 0 || head_dim == 0 {
        return;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        let scale_ptr = head_scale.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        let seq_ptr = row_seq_ids_dev
            .map(|dev| dev.as_ptr() as *const i32)
            .unwrap_or(std::ptr::null());
        let d_scale_ptr = d_head_scale
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        g04_swa32_varlen_bwd_f32(
            q_all.as_ptr(),
            k_all.as_ptr(),
            v_all.as_ptr(),
            log_tau.as_ptr(),
            alibi_raw.as_ptr(),
            scale_ptr,
            d_out.as_ptr(),
            seq_ptr,
            dq_all.as_mut_ptr(),
            dk_all.as_mut_ptr(),
            dv_all.as_mut_ptr(),
            d_log_tau.as_mut_ptr(),
            d_alibi_raw.as_mut_ptr(),
            d_scale_ptr,
            total_rows as i32,
            n_heads as i32,
            head_dim as i32,
            if accum_dq { 1 } else { 0 },
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let qv = q_all.to_vec();
        let kv = k_all.to_vec();
        let vv = v_all.to_vec();
        let dov = d_out.to_vec();
        let ltv = log_tau.to_vec();
        let arv = alibi_raw.to_vec();
        let scv = head_scale
            .map(|b| b.to_vec())
            .unwrap_or_else(|| vec![1.0; n_heads]);
        let seq_ids: Option<Vec<i32>> =
            row_seq_ids_dev.map(|b| b.to_vec().into_iter().map(|f| f.to_bits() as i32).collect());

        let mut dqv = if accum_dq {
            dq_all.to_vec()
        } else {
            vec![0.0f32; total_rows * n_heads * head_dim]
        };
        let mut dkv = dk_all.to_vec();
        let mut dvv = dv_all.to_vec();
        let mut dltv = d_log_tau.to_vec();
        let mut darv = d_alibi_raw.to_vec();
        let mut dscv = d_head_scale.as_ref().map(|b| b.to_vec());

        for r in 0..total_rows {
            let my_seq = seq_ids.as_ref().map(|s| s[r]).unwrap_or(0);
            let max_lag = r.min(SWA_WIN - 1);
            for h in 0..n_heads {
                let raw_lt = ltv[h];
                let lt = raw_lt.clamp(-2.0, 4.0);
                let lt_mask = if (-2.0..=4.0).contains(&raw_lt) {
                    1.0f32
                } else {
                    0.0f32
                };
                let tau = lt.exp();
                let ar = arv[h];
                let (slope, dslope_dar) = if ar >= 10.0 {
                    (ar, 1.0f32)
                } else {
                    ((1.0 + ar.exp()).ln(), 1.0 / (1.0 + (-ar).exp()))
                };
                let scale_h = scv[h];
                let q_off = (r * n_heads + h) * head_dim;
                let q_sq: f32 = (0..head_dim).map(|d| qv[q_off + d] * qv[q_off + d]).sum();
                let qin = 1.0 / (q_sq + 1e-6).sqrt();

                let mut scores = [f32::NEG_INFINITY; SWA_WIN];
                let mut dots = [0.0f32; SWA_WIN];
                let mut kins = [0.0f32; SWA_WIN];
                let mut valid_cnt = 0usize;
                for lag in 0..=max_lag {
                    let j = r - lag;
                    let j_seq = seq_ids.as_ref().map(|s| s[j]).unwrap_or(0);
                    if j_seq != my_seq {
                        break;
                    }
                    let k_off = (j * n_heads + h) * head_dim;
                    let k_sq: f32 = (0..head_dim).map(|d| kv[k_off + d] * kv[k_off + d]).sum();
                    let kin = 1.0 / (k_sq + 1e-6).sqrt();
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += (qv[q_off + d] * qin) * (kv[k_off + d] * kin);
                    }
                    dots[lag] = dot;
                    kins[lag] = kin;
                    scores[lag] = tau * dot - slope * (lag as f32);
                    valid_cnt = lag + 1;
                }
                let mx = scores[..valid_cnt]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max);
                let mut sm = 0.0f32;
                let mut probs = [0.0f32; SWA_WIN];
                for lag in 0..valid_cnt {
                    let e = (scores[lag] - mx).exp();
                    probs[lag] = e;
                    sm += e;
                }
                let inv_sm = 1.0 / sm.max(1e-30);
                for p in probs.iter_mut().take(valid_cnt) {
                    *p *= inv_sm;
                }

                if let Some(ref mut ds_vec) = dscv {
                    let mut ds_acc = 0.0f32;
                    for d in 0..head_dim {
                        let mut acc = 0.0f32;
                        for (lag, &p) in probs.iter().enumerate().take(valid_cnt) {
                            let v_off = ((r - lag) * n_heads + h) * head_dim;
                            acc += p * vv[v_off + d];
                        }
                        ds_acc += dov[q_off + d] * acc;
                    }
                    ds_vec[h] += ds_acc;
                }

                let mut dp = [0.0f32; SWA_WIN];
                for (lag, &p) in probs.iter().enumerate().take(valid_cnt) {
                    let v_off = ((r - lag) * n_heads + h) * head_dim;
                    let mut dp_lag = 0.0f32;
                    for d in 0..head_dim {
                        let d_acc = scale_h * dov[q_off + d];
                        dvv[v_off + d] += p * d_acc;
                        dp_lag += d_acc * vv[v_off + d];
                    }
                    dp[lag] = dp_lag;
                }
                let mut p_dot_dp = 0.0f32;
                for lag in 0..valid_cnt {
                    p_dot_dp += probs[lag] * dp[lag];
                }

                let mut dq_hat = vec![0.0f32; head_dim];
                for lag in 0..valid_cnt {
                    let dscore = probs[lag] * (dp[lag] - p_dot_dp);
                    dltv[h] += lt_mask * tau * dots[lag] * dscore;
                    darv[h] -= dslope_dar * (lag as f32) * dscore;
                    let ddot = tau * dscore;
                    let j = r - lag;
                    let k_off = (j * n_heads + h) * head_dim;
                    let kin = kins[lag];
                    let mut dk_dot_khat = 0.0f32;
                    for d in 0..head_dim {
                        let qh = qv[q_off + d] * qin;
                        let kh = kv[k_off + d] * kin;
                        dq_hat[d] += ddot * kh;
                        dk_dot_khat += (ddot * qh) * kh;
                    }
                    for d in 0..head_dim {
                        let qh = qv[q_off + d] * qin;
                        let kh = kv[k_off + d] * kin;
                        dkv[k_off + d] += kin * (ddot * qh - kh * dk_dot_khat);
                    }
                }
                let mut dq_dot_qhat = 0.0f32;
                for d in 0..head_dim {
                    dq_dot_qhat += dq_hat[d] * (qv[q_off + d] * qin);
                }
                for d in 0..head_dim {
                    let qh = qv[q_off + d] * qin;
                    dqv[q_off + d] += qin * (dq_hat[d] - qh * dq_dot_qhat);
                }
            }
        }

        *dq_all = Buf::from_slice(&dqv);
        *dk_all = Buf::from_slice(&dkv);
        *dv_all = Buf::from_slice(&dvv);
        *d_log_tau = Buf::from_slice(&dltv);
        *d_alibi_raw = Buf::from_slice(&darv);
        if let (Some(dst), Some(sv)) = (d_head_scale, dscv) {
            *dst = Buf::from_slice(&sv);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn swa32_indexed_readout_fwd_into(
    k_all: &Buf,
    v_all: &Buf,
    log_tau: &Buf,
    alibi_raw: &Buf,
    head_scale: Option<&Buf>,
    kv_seq_ids: Option<(&Buf, &[i32])>,
    q_rows: &Buf,
    query_kv_ids_dev: &Buf,
    query_kv_ids_host: &[i32],
    mem_out: &mut Buf,
    total_kv_rows: usize,
    n_queries: usize,
    n_heads: usize,
    head_dim: usize,
    accum_out: bool,
) {
    if n_queries == 0 || n_heads == 0 || head_dim == 0 {
        return;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        let _ = query_kv_ids_host;
        let scale_ptr = head_scale.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        let seq_ptr = kv_seq_ids
            .map(|(dev, _)| dev.as_ptr() as *const i32)
            .unwrap_or(std::ptr::null());
        g04_swa32_indexed_readout_fwd_f32(
            k_all.as_ptr(),
            v_all.as_ptr(),
            log_tau.as_ptr(),
            alibi_raw.as_ptr(),
            scale_ptr,
            seq_ptr,
            q_rows.as_ptr(),
            query_kv_ids_dev.as_ptr() as *const i32,
            mem_out.as_mut_ptr(),
            total_kv_rows as i32,
            n_queries as i32,
            n_heads as i32,
            head_dim as i32,
            if accum_out { 1 } else { 0 },
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = query_kv_ids_dev;
        let kv = k_all.to_vec();
        let vv = v_all.to_vec();
        let qv = q_rows.to_vec();
        let ltv = log_tau.to_vec();
        let arv = alibi_raw.to_vec();
        let scv = head_scale
            .map(|b| b.to_vec())
            .unwrap_or_else(|| vec![1.0; n_heads]);
        let mut ov = if accum_out {
            mem_out.to_vec()
        } else {
            vec![0.0f32; n_queries * n_heads * head_dim]
        };
        for qi in 0..n_queries {
            let p = query_kv_ids_host[qi];
            if p < 0 || (p as usize) >= total_kv_rows {
                continue;
            }
            let pu = p as usize;
            let my_seq = kv_seq_ids.map(|(_, hs)| hs[pu]).unwrap_or(0);
            let max_lag = pu.min(SWA_WIN - 1);
            for h in 0..n_heads {
                let lt = ltv[h].clamp(-2.0, 4.0);
                let tau = lt.exp();
                let ar = arv[h];
                let slope = if ar >= 10.0 {
                    ar
                } else {
                    (1.0 + ar.exp()).ln()
                };
                let scale_h = scv[h];
                let q_off = (qi * n_heads + h) * head_dim;
                let q_sq: f32 = (0..head_dim).map(|d| qv[q_off + d] * qv[q_off + d]).sum();
                let qin = 1.0 / (q_sq + 1e-6).sqrt();
                let mut scores = [f32::NEG_INFINITY; SWA_WIN];
                let mut valid_cnt = 0usize;
                for lag in 0..=max_lag {
                    let j = pu - lag;
                    let j_seq = kv_seq_ids.map(|(_, hs)| hs[j]).unwrap_or(0);
                    if j_seq != my_seq {
                        break;
                    }
                    let k_off = (j * n_heads + h) * head_dim;
                    let k_sq: f32 = (0..head_dim).map(|d| kv[k_off + d] * kv[k_off + d]).sum();
                    let kin = 1.0 / (k_sq + 1e-6).sqrt();
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += (qv[q_off + d] * qin) * (kv[k_off + d] * kin);
                    }
                    scores[lag] = tau * dot - slope * (lag as f32);
                    valid_cnt = lag + 1;
                }
                let mx = scores[..valid_cnt]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max);
                let mut sm = 0.0f32;
                let mut probs = [0.0f32; SWA_WIN];
                for lag in 0..valid_cnt {
                    let e = (scores[lag] - mx).exp();
                    probs[lag] = e;
                    sm += e;
                }
                let inv_sm = 1.0 / sm.max(1e-30);
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for lag in 0..valid_cnt {
                        let v_off = ((pu - lag) * n_heads + h) * head_dim;
                        acc += (probs[lag] * inv_sm) * vv[v_off + d];
                    }
                    if accum_out {
                        ov[q_off + d] += scale_h * acc;
                    } else {
                        ov[q_off + d] = scale_h * acc;
                    }
                }
            }
        }
        *mem_out = Buf::from_slice(&ov);
    }
}

/// Strictly causal `O(1)`-state Whiteboard + `W_LOC=32` Phrase-SWA32 tape (`s_ckpts` every `W=32` phrases + `u_tape` rank-1 deltas)
/// allowing `Loop 2+` and `De-ICE` to query exact `S_p @ q + scale * SWA32_p(q)` at any phrase `p` (`p = -1` -> `0`) with 0 future leakage.
#[derive(Clone, Copy)]
pub struct CausalWhiteboardTape<'a> {
    pub s_ckpts: &'a Buf,
    pub k_all: &'a Buf,
    pub v_all: &'a Buf,
    pub alpha_all: &'a Buf,
    pub u_tape: &'a Buf,
    pub phrase_chunk_ids_dev: &'a Buf,
    pub phrase_chunk_pos_dev: &'a Buf,
    pub phrase_chunk_ids: &'a [i32],
    pub phrase_chunk_pos: &'a [i32],
    pub phrase_seq_ids_dev: &'a Buf,
    pub phrase_seq_ids: &'a [i32],
    pub total_phrases: usize,
    pub swa_log_tau: &'a Buf,
    pub swa_alibi: &'a Buf,
    pub swa_scale: &'a Buf,
    pub n_heads: usize,
    pub head_dim: usize,
}

pub fn causal_step_readout_fwd(
    ct: &CausalWhiteboardTape<'_>,
    q_rows: &Buf,
    query_phrase_ids_dev: &Buf,
    query_phrase_ids_host: &[i32],
    n_queries: usize,
) -> Buf {
    let attn_dim = ct.n_heads * ct.head_dim;
    let mut mem = Buf::zeros(n_queries * attn_dim);
    if n_queries == 0 {
        return mem;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        let _ = query_phrase_ids_host;
        g04_wb_causal_step_readout_fwd_bf16(
            ct.s_ckpts.as_ptr(),
            ct.k_all.as_ptr(),
            ct.alpha_all.as_ptr(),
            ct.u_tape.as_ptr(),
            ct.phrase_chunk_ids_dev.as_ptr() as *const i32,
            ct.phrase_chunk_pos_dev.as_ptr() as *const i32,
            q_rows.as_ptr(),
            query_phrase_ids_dev.as_ptr() as *const i32,
            mem.as_mut_ptr(),
            n_queries as i32,
            ct.n_heads as i32,
            ct.head_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = query_phrase_ids_dev;
        let nh = ct.n_heads;
        let hd = ct.head_dim;
        let ck = ct.s_ckpts.to_vec();
        let kv = ct.k_all.to_vec();
        let av = ct.alpha_all.to_vec();
        let uv = ct.u_tape.to_vec();
        let qv = q_rows.to_vec();
        let mut out = vec![0.0f32; n_queries * attn_dim];
        for r in 0..n_queries {
            let p = query_phrase_ids_host[r];
            if p < 0 {
                continue;
            }
            let pu = p as usize;
            let cg = ct.phrase_chunk_ids[pu] as usize;
            let il = ct.phrase_chunk_pos[pu] as usize;
            let t0 = pu - il;
            for h in 0..nh {
                let q_off = (r * nh + h) * hd;
                let q_sq: f32 = (0..hd).map(|d| qv[q_off + d] * qv[q_off + d]).sum();
                let qi = 1.0 / (q_sq + 1e-6).sqrt();
                let mut lam = vec![0.0f32; il + 1];
                let mut cum = 0.0f32;
                for j in 0..=il {
                    cum += av[(t0 + j) * nh + h].max(1e-6).ln();
                    lam[j] = cum;
                }
                let ck_off = (cg * nh + h) * hd * hd;
                let g_init = lam[il].exp();
                for vi in 0..hd {
                    let mut sq = 0.0f32;
                    for d in 0..hd {
                        sq += ck[ck_off + vi * hd + d] * (qv[q_off + d] * qi);
                    }
                    let mut acc = g_init * sq;
                    for j in 0..=il {
                        let k_off = ((t0 + j) * nh + h) * hd;
                        let k_sq: f32 = (0..hd).map(|d| kv[k_off + d] * kv[k_off + d]).sum();
                        let ki = 1.0 / (k_sq + 1e-6).sqrt();
                        let mut kq = 0.0f32;
                        for d in 0..hd {
                            kq += (kv[k_off + d] * ki) * (qv[q_off + d] * qi);
                        }
                        let gamma = if j == il {
                            1.0
                        } else {
                            (lam[il] - lam[j]).exp()
                        };
                        acc += (gamma * kq) * uv[k_off + vi];
                    }
                    out[q_off + vi] = acc;
                }
            }
        }
        mem = Buf::from_slice(&out);
    }
    if ct.total_phrases > 0 && ct.v_all.len() > 0 && ct.swa_log_tau.len() == ct.n_heads {
        swa32_indexed_readout_fwd_into(
            ct.k_all,
            ct.v_all,
            ct.swa_log_tau,
            ct.swa_alibi,
            Some(ct.swa_scale),
            Some((ct.phrase_seq_ids_dev, ct.phrase_seq_ids)),
            q_rows,
            query_phrase_ids_dev,
            query_phrase_ids_host,
            &mut mem,
            ct.total_phrases,
            n_queries,
            ct.n_heads,
            ct.head_dim,
            true,
        );
    }
    mem
}

pub fn causal_step_readout_bwd(
    ct: &CausalWhiteboardTape<'_>,
    q_rows: &Buf,
    d_mem: &Buf,
    query_phrase_ids_dev: &Buf,
    query_phrase_ids_host: &[i32],
    n_queries: usize,
) -> Buf {
    let attn_dim = ct.n_heads * ct.head_dim;
    let mut dq = Buf::zeros(n_queries * attn_dim);
    if n_queries == 0 {
        return dq;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        let _ = query_phrase_ids_host;
        g04_wb_causal_step_readout_bwd_bf16(
            ct.s_ckpts.as_ptr(),
            ct.k_all.as_ptr(),
            ct.alpha_all.as_ptr(),
            ct.u_tape.as_ptr(),
            ct.phrase_chunk_ids_dev.as_ptr() as *const i32,
            ct.phrase_chunk_pos_dev.as_ptr() as *const i32,
            q_rows.as_ptr(),
            d_mem.as_ptr(),
            query_phrase_ids_dev.as_ptr() as *const i32,
            dq.as_mut_ptr(),
            n_queries as i32,
            ct.n_heads as i32,
            ct.head_dim as i32,
        );
        if ct.total_phrases > 0 && ct.v_all.len() > 0 && ct.swa_log_tau.len() == ct.n_heads {
            g04_swa32_indexed_readout_bwd_f32(
                ct.k_all.as_ptr(),
                ct.v_all.as_ptr(),
                ct.swa_log_tau.as_ptr(),
                ct.swa_alibi.as_ptr(),
                ct.swa_scale.as_ptr(),
                ct.phrase_seq_ids_dev.as_ptr() as *const i32,
                q_rows.as_ptr(),
                d_mem.as_ptr(),
                query_phrase_ids_dev.as_ptr() as *const i32,
                dq.as_mut_ptr(),
                ct.total_phrases as i32,
                n_queries as i32,
                ct.n_heads as i32,
                ct.head_dim as i32,
                1,
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = query_phrase_ids_dev;
        let nh = ct.n_heads;
        let hd = ct.head_dim;
        let ck = ct.s_ckpts.to_vec();
        let kv = ct.k_all.to_vec();
        let vv = ct.v_all.to_vec();
        let av = ct.alpha_all.to_vec();
        let uv = ct.u_tape.to_vec();
        let qv = q_rows.to_vec();
        let dmv = d_mem.to_vec();
        let has_swa =
            ct.total_phrases > 0 && ct.v_all.len() > 0 && ct.swa_log_tau.len() == ct.n_heads;
        let ltv = if has_swa {
            ct.swa_log_tau.to_vec()
        } else {
            Vec::new()
        };
        let arv = if has_swa {
            ct.swa_alibi.to_vec()
        } else {
            Vec::new()
        };
        let scv = if has_swa {
            ct.swa_scale.to_vec()
        } else {
            Vec::new()
        };
        let mut dqv = vec![0.0f32; n_queries * attn_dim];

        for r in 0..n_queries {
            let p = query_phrase_ids_host[r];
            if p < 0 {
                continue;
            }
            let pu = p as usize;
            let cg = ct.phrase_chunk_ids[pu] as usize;
            let il = ct.phrase_chunk_pos[pu] as usize;
            let t0 = pu - il;

            for h in 0..nh {
                let q_off = (r * nh + h) * hd;
                let q_sq: f32 = (0..hd).map(|d| qv[q_off + d] * qv[q_off + d]).sum();
                let qi = 1.0 / (q_sq + 1e-6).sqrt();
                let mut dq_hat = vec![0.0f32; hd];

                // 1. Exact pullback through reconstructed causal Whiteboard state `S_pu @ q_hat`:
                let mut lam = vec![0.0f32; il + 1];
                let mut cum = 0.0f32;
                for (j, slot) in lam.iter_mut().enumerate() {
                    cum += av[(t0 + j) * nh + h].max(1e-6).ln();
                    *slot = cum;
                }
                let ck_off = (cg * nh + h) * hd * hd;
                let g_init = lam[il].exp();
                for vi in 0..hd {
                    let dm_vi = dmv[q_off + vi];
                    for d in 0..hd {
                        dq_hat[d] += g_init * ck[ck_off + vi * hd + d] * dm_vi;
                    }
                }
                for j in 0..=il {
                    let k_off = ((t0 + j) * nh + h) * hd;
                    let k_sq: f32 = (0..hd).map(|d| kv[k_off + d] * kv[k_off + d]).sum();
                    let ki = 1.0 / (k_sq + 1e-6).sqrt();
                    let gamma = if j == il {
                        1.0
                    } else {
                        (lam[il] - lam[j]).exp()
                    };
                    let mut u_dot_dm = 0.0f32;
                    for vi in 0..hd {
                        u_dot_dm += uv[k_off + vi] * dmv[q_off + vi];
                    }
                    let coeff = gamma * u_dot_dm;
                    for d in 0..hd {
                        dq_hat[d] += coeff * (kv[k_off + d] * ki);
                    }
                }

                // 2. Pullback through indexed SWA32 readout if enabled:
                if has_swa && pu < ct.total_phrases {
                    let my_seq = ct.phrase_seq_ids.get(pu).copied().unwrap_or(0);
                    let max_lag = pu.min(SWA_WIN - 1);
                    let tau = ltv[h].clamp(-2.0, 4.0).exp();
                    let ar = arv[h];
                    let slope = if ar >= 10.0 {
                        ar
                    } else {
                        (1.0 + ar.exp()).ln()
                    };
                    let scale_h = scv[h];
                    let mut scores = [f32::NEG_INFINITY; SWA_WIN];
                    let mut kins = [0.0f32; SWA_WIN];
                    let mut valid_cnt = 0usize;
                    for lag in 0..=max_lag {
                        let j = pu - lag;
                        let j_seq = ct.phrase_seq_ids.get(j).copied().unwrap_or(0);
                        if j_seq != my_seq {
                            break;
                        }
                        let k_off = (j * nh + h) * hd;
                        let k_sq: f32 = (0..hd).map(|d| kv[k_off + d] * kv[k_off + d]).sum();
                        let kin = 1.0 / (k_sq + 1e-6).sqrt();
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += (qv[q_off + d] * qi) * (kv[k_off + d] * kin);
                        }
                        kins[lag] = kin;
                        scores[lag] = tau * dot - slope * (lag as f32);
                        valid_cnt = lag + 1;
                    }
                    let mx = scores[..valid_cnt]
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    let mut sm = 0.0f32;
                    let mut probs = [0.0f32; SWA_WIN];
                    for lag in 0..valid_cnt {
                        let e = (scores[lag] - mx).exp();
                        probs[lag] = e;
                        sm += e;
                    }
                    let inv_sm = 1.0 / sm.max(1e-30);
                    let mut dp = [0.0f32; SWA_WIN];
                    let mut p_dot_dp = 0.0f32;
                    for lag in 0..valid_cnt {
                        probs[lag] *= inv_sm;
                        let v_off = ((pu - lag) * nh + h) * hd;
                        let mut dpl = 0.0f32;
                        for d in 0..hd {
                            dpl += (scale_h * dmv[q_off + d]) * vv[v_off + d];
                        }
                        dp[lag] = dpl;
                        p_dot_dp += probs[lag] * dpl;
                    }
                    for lag in 0..valid_cnt {
                        let ddot = tau * probs[lag] * (dp[lag] - p_dot_dp);
                        let k_off = ((pu - lag) * nh + h) * hd;
                        let kin = kins[lag];
                        for d in 0..hd {
                            dq_hat[d] += ddot * (kv[k_off + d] * kin);
                        }
                    }
                }

                let mut dq_dot_qhat = 0.0f32;
                for d in 0..hd {
                    dq_dot_qhat += dq_hat[d] * (qv[q_off + d] * qi);
                }
                for d in 0..hd {
                    let qh = qv[q_off + d] * qi;
                    dqv[q_off + d] = qi * (dq_hat[d] - qh * dq_dot_qhat);
                }
            }
        }
        dq = Buf::from_slice(&dqv);
    }
    dq
}

/// Packs `wb.s_f32` into `wb.s_bf16_packed` (`128 KiB/stream` on `base-1b`) in `< 20 us` for GOPA Undo Rewind.
pub fn snapshot_bf16(wb: &mut WhiteboardBank) {
    let n = wb.n_seqs * wb.n_heads * wb.head_dim * wb.head_dim;
    #[cfg(feature = "cuda")]
    unsafe {
        g04_wb_pack_bf16(
            wb.s_f32.as_ptr(),
            wb.s_bf16_packed.as_mut_ptr() as *mut std::ffi::c_void,
            n as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        wb.s_bf16_packed = Buf::from_slice(&wb.s_f32.to_vec());
    }
}

/// Restores `wb.s_f32` from `wb.s_bf16_packed` in `< 20 us` (GOPA Shared-Bank Undo Rewind).
pub fn rewind_from_bf16(wb: &mut WhiteboardBank) {
    let n = wb.n_seqs * wb.n_heads * wb.head_dim * wb.head_dim;
    #[cfg(feature = "cuda")]
    unsafe {
        g04_wb_unpack_bf16(
            wb.s_bf16_packed.as_ptr() as *const std::ffi::c_void,
            wb.s_f32.as_mut_ptr(),
            n as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        wb.s_f32 = Buf::from_slice(&wb.s_bf16_packed.to_vec()[..n]);
    }
}

pub(crate) fn rowwise_softmax_fwd(logits: &Buf, rows: usize, cols: usize) -> Buf {
    let mut out = Buf::uninit(rows * cols);
    if rows == 0 || cols == 0 {
        return out;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        g04_rowwise_softmax_fwd_f32(logits.as_ptr(), out.as_mut_ptr(), rows as i32, cols as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let lv = logits.to_vec();
        let mut probs = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let row = &lv[r * cols..(r + 1) * cols];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut s = 0.0f32;
            for c in 0..cols {
                let e = (row[c] - mx).exp();
                probs[r * cols + c] = e;
                s += e;
            }
            let inv = 1.0 / s.max(1e-12);
            for c in 0..cols {
                probs[r * cols + c] *= inv;
            }
        }
        out = Buf::from_slice(&probs);
    }
    out
}

fn rowwise_softmax_bwd(probs: &Buf, d_probs: &Buf, rows: usize, cols: usize) -> Buf {
    let mut out = Buf::uninit(rows * cols);
    if rows == 0 || cols == 0 {
        return out;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        g04_rowwise_softmax_bwd_f32(
            probs.as_ptr(),
            d_probs.as_ptr(),
            out.as_mut_ptr(),
            rows as i32,
            cols as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let pv = probs.to_vec();
        let dp = d_probs.to_vec();
        let mut dl = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let mut dot = 0.0f32;
            for c in 0..cols {
                dot += pv[r * cols + c] * dp[r * cols + c];
            }
            for c in 0..cols {
                let p = pv[r * cols + c];
                dl[r * cols + c] = p * (dp[r * cols + c] - dot);
            }
        }
        out = Buf::from_slice(&dl);
    }
    out
}

/// Computes SIGReg isotropy diagnostic loss on rotated S^3 blocks (`Var(\|z_b\|^2)` dispersion).
pub(crate) fn compute_sigreg_loss(z_rot: &Buf, rows: usize, dim: usize) -> f32 {
    if rows == 0 || dim == 0 {
        return 0.0;
    }
    let zv = z_rot.to_vec();
    let mut col_var_err = 0.0f32;
    let inv_r = 1.0 / (rows as f32);
    let sample_cols = dim.min(64);
    for d in 0..sample_cols {
        let mut mean = 0.0f32;
        let mut sq = 0.0f32;
        for r in 0..rows {
            let v = zv[r * dim + d];
            mean += v;
            sq += v * v;
        }
        mean *= inv_r;
        let var = (sq * inv_r - mean * mean).max(0.0);
        let diff = var - 1.0;
        col_var_err += diff * diff;
    }
    col_var_err / (sample_cols as f32)
}

pub struct Stage1Cache {
    pub rows: usize,
    pub n_seqs: usize,
    pub loop_idx: usize,
    pub sigreg_loss: f32,
    pub seq_phrase_offs_host: Vec<i32>,
    pub seq_phrase_offs_dev: Option<Buf>,
    pub seq_chunk_offs_dev: Option<Buf>,
    pub loop0_seq_ids_dev: Option<Buf>,
    pub active_seq_ids: Vec<i32>,
    pub active_seq_ids_dev: Option<Buf>,
    pub z_in: Buf,
    pub z_norm: Buf,
    pub branch_probs: Buf,
    pub z_rot: Buf,
    pub q: Buf,
    pub k: Buf,
    pub v: Buf,
    pub alpha: Buf,
    pub beta: Buf,
    pub s_ckpts: Buf,
    pub u_tape: Buf,
    pub swa_log_tau_snap: Buf,
    pub swa_alibi_snap: Buf,
    pub swa_scale_snap: Buf,
    pub query_phrase_ids: Vec<i32>,
    pub query_phrase_ids_dev: Option<Buf>,
    pub wb_readonly_snap: Option<WhiteboardBank>,
    pub mem_out: Buf,
}

impl Stage1Cache {
    pub fn as_causal_tape<'a>(
        &'a self,
        ice_tape: &'a super::types::IceHierarchyTape,
        n_heads: usize,
        head_dim: usize,
    ) -> CausalWhiteboardTape<'a> {
        debug_assert_eq!(self.loop_idx, 0);
        CausalWhiteboardTape {
            s_ckpts: &self.s_ckpts,
            k_all: &self.k,
            v_all: &self.v,
            alpha_all: &self.alpha,
            u_tape: &self.u_tape,
            phrase_chunk_ids_dev: &ice_tape.phrase_chunk_ids_dev,
            phrase_chunk_pos_dev: &ice_tape.phrase_chunk_pos_dev,
            phrase_chunk_ids: &ice_tape.phrase_chunk_ids,
            phrase_chunk_pos: &ice_tape.phrase_chunk_pos,
            phrase_seq_ids_dev: &ice_tape.phrase_seq_ids_dev,
            phrase_seq_ids: &ice_tape.phrase_seq_ids,
            total_phrases: self.rows,
            swa_log_tau: &self.swa_log_tau_snap,
            swa_alibi: &self.swa_alibi_snap,
            swa_scale: &self.swa_scale_snap,
            n_heads,
            head_dim,
        }
    }
}

pub struct TrunkStage1GopaWhiteboard {
    pub d3: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub attn_dim: usize,
    pub k_hyp: usize,
    pub rms_w: Buf,
    pub g_rms_w: Buf,
    // GOPA Spin(4) unit-quaternion bank `[k_hyp, d3/4, 4]` + branch gate `[k_hyp, d3]`
    pub quat_params: Buf,
    pub g_quat_params: Buf,
    pub w_branch: Buf,
    pub g_w_branch: Buf,
    // Causal Phrase ShortConv5 (`K = 5`) on Loop-0 Whiteboard `(K, V)` write path (enables 1-layer phrase induction heads!)
    pub kv_conv_w: Buf,
    pub g_kv_conv_w: Buf,
    pub kv_conv_scale: Buf,
    pub g_kv_conv_scale: Buf,
    // Gated-Delta Whiteboard S projections
    pub w_q: Buf, // [attn_dim, d3]
    pub g_w_q: Buf,
    pub w_k: Buf, // [attn_dim, d3]
    pub g_w_k: Buf,
    pub w_v: Buf, // [attn_dim, d3]
    pub g_w_v: Buf,
    pub w_alpha: Buf, // [n_heads, d3]
    pub g_w_alpha: Buf,
    pub b_alpha: Buf, // [n_heads] (initialized positive -> alpha ~ 0.92 retention)
    pub g_b_alpha: Buf,
    pub w_beta: Buf, // [n_heads, d3]
    pub g_w_beta: Buf,
    pub b_beta: Buf, // [n_heads] (initialized -> beta ~ 0.45 delta write rate)
    pub g_b_beta: Buf,
    // Parallel O(1) W_LOC=32 Local Softmax Phrase-SWA32 parameters (eliminates linear superposition blur on recent 32 phrases)
    pub swa_log_tau: Buf, // [n_heads]
    pub g_swa_log_tau: Buf,
    pub swa_alibi: Buf, // [n_heads]
    pub g_swa_alibi: Buf,
    pub swa_scale: Buf, // [n_heads]
    pub g_swa_scale: Buf,
    pub w_o: Buf, // [d3, attn_dim]
    pub g_w_o: Buf,
}

impl TrunkStage1GopaWhiteboard {
    pub fn new(cfg: &Galois04Config, rng: &mut Rng) -> Self {
        let d3 = cfg.d3_phrase;
        let nh = cfg.n_heads;
        let hd = cfg.head_dim;
        let ad = nh * hd;
        let kh = cfg.gopa_k_hyp;
        let n_blk4 = d3 / 4;

        // Initialize Spin(4) quaternions near identity (1, 0, 0, 0) + small perturbation
        let mut q_init = rng.normal_buf(kh * n_blk4 * 4, 0.08).to_vec();
        for i in 0..(kh * n_blk4) {
            q_init[i * 4] += 1.0;
        }
        let depth_scale =
            1.0 / ((2 * cfg.trunk_blocks.max(1) * cfg.max_arl_loops_train.max(2)) as f32).sqrt();
        let std_d3 = (1.0 / (d3 as f32)).sqrt();
        let std_ad = (1.0 / (ad as f32)).sqrt() * depth_scale;

        Self {
            d3,
            n_heads: nh,
            head_dim: hd,
            attn_dim: ad,
            k_hyp: kh,
            rms_w: Buf::from_slice(&vec![1.0; d3]),
            g_rms_w: Buf::zeros(d3),
            quat_params: Buf::from_slice(&q_init),
            g_quat_params: Buf::zeros(kh * n_blk4 * 4),
            w_branch: rng.normal_buf(kh * d3, std_d3),
            g_w_branch: Buf::zeros(kh * d3),
            kv_conv_w: rng.normal_buf(5 * d3, 0.15),
            g_kv_conv_w: Buf::zeros(5 * d3),
            kv_conv_scale: Buf::from_slice(&vec![0.20; d3]),
            g_kv_conv_scale: Buf::zeros(d3),
            w_q: rng.normal_buf(ad * d3, std_d3),
            g_w_q: Buf::zeros(ad * d3),
            w_k: rng.normal_buf(ad * d3, std_d3),
            g_w_k: Buf::zeros(ad * d3),
            w_v: rng.normal_buf(ad * d3, std_d3),
            g_w_v: Buf::zeros(ad * d3),
            w_alpha: rng.normal_buf(nh * d3, std_d3 * 0.3),
            g_w_alpha: Buf::zeros(nh * d3),
            b_alpha: Buf::from_slice(&vec![2.4; nh]), // sigmoid(2.4) ~ 0.917
            g_b_alpha: Buf::zeros(nh),
            w_beta: rng.normal_buf(nh * d3, std_d3 * 0.3),
            g_w_beta: Buf::zeros(nh * d3),
            b_beta: Buf::from_slice(&vec![-0.2; nh]), // sigmoid(-0.2) ~ 0.450
            g_b_beta: Buf::zeros(nh),
            swa_log_tau: Buf::from_slice(&vec![2.0; nh]),
            g_swa_log_tau: Buf::zeros(nh),
            swa_alibi: make_alibi_raw_init(nh),
            g_swa_alibi: Buf::zeros(nh),
            swa_scale: Buf::from_slice(&vec![0.5; nh]),
            g_swa_scale: Buf::zeros(nh),
            w_o: rng.normal_buf(d3 * ad, std_ad),
            g_w_o: Buf::zeros(d3 * ad),
        }
    }

    pub(crate) fn gopa_spin4_fwd(&self, z_norm: &Buf, branch_probs: &Buf, rows: usize) -> Buf {
        let mut z_rot = Buf::zeros(rows * self.d3);
        if rows == 0 {
            return z_rot;
        }
        #[cfg(feature = "cuda")]
        unsafe {
            g04_gopa_spin4_fwd_f32(
                z_norm.as_ptr(),
                self.quat_params.as_ptr(),
                branch_probs.as_ptr(),
                z_rot.as_mut_ptr(),
                rows as i32,
                self.d3 as i32,
                self.k_hyp as i32,
            );
        }
        #[cfg(not(feature = "cuda"))]
        {
            let zv = z_norm.to_vec();
            let qv = self.quat_params.to_vec();
            let bv = branch_probs.to_vec();
            let n_blk4 = self.d3 / 4;
            let mut out = vec![0.0f32; rows * self.d3];
            for r in 0..rows {
                for b in 0..n_blk4 {
                    let mut qw = 0.0f32;
                    let mut qx = 0.0f32;
                    let mut qy = 0.0f32;
                    let mut qz = 0.0f32;
                    for k in 0..self.k_hyp {
                        let wk = bv[r * self.k_hyp + k];
                        let o = (k * n_blk4 + b) * 4;
                        let inv = 1.0
                            / (qv[o] * qv[o]
                                + qv[o + 1] * qv[o + 1]
                                + qv[o + 2] * qv[o + 2]
                                + qv[o + 3] * qv[o + 3]
                                + 1e-8)
                                .sqrt();
                        qw += wk * qv[o] * inv;
                        qx += wk * qv[o + 1] * inv;
                        qy += wk * qv[o + 2] * inv;
                        qz += wk * qv[o + 3] * inv;
                    }
                    let inv_q = 1.0 / (qw * qw + qx * qx + qy * qy + qz * qz + 1e-8).sqrt();
                    qw *= inv_q;
                    qx *= inv_q;
                    qy *= inv_q;
                    qz *= inv_q;
                    let uo = r * self.d3 + b * 4;
                    let (u0, u1, u2, u3) = (zv[uo], zv[uo + 1], zv[uo + 2], zv[uo + 3]);
                    out[uo] = qw * u0 - qx * u1 - qy * u2 - qz * u3;
                    out[uo + 1] = qw * u1 + qx * u0 - qy * u3 + qz * u2;
                    out[uo + 2] = qw * u2 + qx * u3 + qy * u0 - qz * u1;
                    out[uo + 3] = qw * u3 - qx * u2 + qy * u1 + qz * u0;
                }
            }
            z_rot = Buf::from_slice(&out);
        }
        z_rot
    }

    pub fn wy32_whiteboard_fwd_raw(
        q: &Buf,
        k: &Buf,
        v: &Buf,
        alpha: &Buf,
        beta: &Buf,
        wb: &mut WhiteboardBank,
        seq_len: usize,
    ) -> (Buf, Buf, Buf) {
        let nh = wb.n_heads;
        let hd = wb.head_dim;
        let n_chunks = seq_len.div_ceil(WY_W);
        let mut s_ckpts = Buf::zeros(n_chunks * nh * hd * hd);
        let mut u_tape = Buf::zeros(seq_len * nh * hd);
        let mut mem_out = Buf::zeros(seq_len * nh * hd);
        if seq_len == 0 {
            return (mem_out, s_ckpts, u_tape);
        }
        #[cfg(feature = "cuda")]
        unsafe {
            g04_wb_wy32_fwd_bf16(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                alpha.as_ptr(),
                beta.as_ptr(),
                wb.s_f32.as_mut_ptr(),
                s_ckpts.as_mut_ptr(),
                u_tape.as_mut_ptr(),
                mem_out.as_mut_ptr(),
                seq_len as i32,
                nh as i32,
                hd as i32,
            );
        }
        #[cfg(not(feature = "cuda"))]
        {
            mem_out = Self::sequential_whiteboard_cpu_with_tape(
                q,
                k,
                v,
                alpha,
                beta,
                wb,
                seq_len,
                Some(&mut s_ckpts),
                Some(&mut u_tape),
            );
        }
        snapshot_bf16(wb);
        (mem_out, s_ckpts, u_tape)
    }

    pub fn sequential_whiteboard_fwd_raw(
        q: &Buf,
        k: &Buf,
        v: &Buf,
        alpha: &Buf,
        beta: &Buf,
        wb: &mut WhiteboardBank,
        seq_len: usize,
    ) -> Buf {
        let nh = wb.n_heads;
        let hd = wb.head_dim;
        let mut mem_out = Buf::zeros(seq_len * nh * hd);
        if seq_len == 0 {
            return mem_out;
        }
        #[cfg(feature = "cuda")]
        unsafe {
            g04_wb_recurrent_seq_bf16(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                alpha.as_ptr(),
                beta.as_ptr(),
                wb.s_f32.as_mut_ptr(),
                mem_out.as_mut_ptr(),
                seq_len as i32,
                nh as i32,
                hd as i32,
            );
        }
        #[cfg(not(feature = "cuda"))]
        {
            mem_out = Self::sequential_whiteboard_cpu(q, k, v, alpha, beta, wb, seq_len, None);
        }
        snapshot_bf16(wb);
        mem_out
    }

    #[cfg(not(feature = "cuda"))]
    fn sequential_whiteboard_cpu(
        q: &Buf,
        k: &Buf,
        v: &Buf,
        alpha: &Buf,
        beta: &Buf,
        wb: &mut WhiteboardBank,
        seq_len: usize,
        ckpts: Option<&mut Buf>,
    ) -> Buf {
        Self::sequential_whiteboard_cpu_with_tape(q, k, v, alpha, beta, wb, seq_len, ckpts, None)
    }

    #[cfg(not(feature = "cuda"))]
    #[allow(clippy::too_many_arguments)]
    fn sequential_whiteboard_cpu_with_tape(
        q: &Buf,
        k: &Buf,
        v: &Buf,
        alpha: &Buf,
        beta: &Buf,
        wb: &mut WhiteboardBank,
        seq_len: usize,
        mut ckpts: Option<&mut Buf>,
        mut u_tape_out: Option<&mut Buf>,
    ) -> Buf {
        let nh = wb.n_heads;
        let hd = wb.head_dim;
        let qv = q.to_vec();
        let kv = k.to_vec();
        let vv = v.to_vec();
        let av = alpha.to_vec();
        let bv = beta.to_vec();
        let mut s = wb.s_f32.to_vec();
        let state_sz = nh * hd * hd;
        let mut out = vec![0.0f32; seq_len * nh * hd];
        let want_ck = ckpts.is_some();
        let want_u = u_tape_out.is_some();
        let mut ck_vec = if want_ck {
            vec![0.0f32; seq_len.div_ceil(WY_W) * state_sz]
        } else {
            Vec::new()
        };
        let mut u_vec = if want_u {
            vec![0.0f32; seq_len * nh * hd]
        } else {
            Vec::new()
        };
        for t in 0..seq_len {
            if want_ck && t % WY_W == 0 {
                let c = t / WY_W;
                ck_vec[c * state_sz..(c + 1) * state_sz].copy_from_slice(&s[..state_sz]);
            }
            for h in 0..nh {
                let base = (t * nh + h) * hd;
                let k_sq: f32 = (0..hd).map(|d| kv[base + d] * kv[base + d]).sum();
                let q_sq: f32 = (0..hd).map(|d| qv[base + d] * qv[base + d]).sum();
                let ki = 1.0 / (k_sq + 1e-6).sqrt();
                let qi = 1.0 / (q_sq + 1e-6).sqrt();
                let al = av[t * nh + h];
                let be = bv[t * nh + h];
                let s_off = h * hd * hd;
                for vi in 0..hd {
                    let mut old_v = 0.0f32;
                    for kd in 0..hd {
                        old_v += (al * s[s_off + vi * hd + kd]) * (kv[base + kd] * ki);
                    }
                    let u = be * (vv[base + vi] - old_v);
                    if want_u {
                        u_vec[base + vi] = u;
                    }
                    let mut mo = 0.0f32;
                    for kd in 0..hd {
                        let sn = al * s[s_off + vi * hd + kd] + u * (kv[base + kd] * ki);
                        s[s_off + vi * hd + kd] = sn;
                        mo += sn * (qv[base + kd] * qi);
                    }
                    out[base + vi] = mo;
                }
            }
        }
        wb.s_f32 = Buf::from_slice(&s);
        if let Some(ck) = ckpts.as_mut() {
            **ck = Buf::from_slice(&ck_vec);
        }
        if let Some(ut) = u_tape_out.as_mut() {
            **ut = Buf::from_slice(&u_vec);
        }
        Buf::from_slice(&out)
    }

    pub fn forward_seq(
        &self,
        z_in: &Buf,
        rows: usize,
        loop_idx: usize,
        wb: &mut WhiteboardBank,
        compute_diag: bool,
    ) -> (Buf, Stage1Cache) {
        self.forward_batched(z_in, rows, loop_idx, None, wb, compute_diag)
    }

    /// Batched `W = 32` WY-Chunked Gated-Delta Whiteboard `S` update (`S_p = alpha * S_{p-1} + beta * (v - alpha S_{p-1} k) k^T`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn wy32_gated_delta_batched(
        &self,
        q: &Buf,
        k: &Buf,
        v: &Buf,
        alpha: &Buf,
        beta: &Buf,
        batch_spec: Option<&Stage1BatchSpec<'_>>,
        wb: &mut WhiteboardBank,
        rows: usize,
    ) -> (Buf, Buf, Buf, usize, Option<Buf>, Option<Buf>) {
        if let Some(bs) = batch_spec.filter(|b| b.n_seqs > 1) {
            let nh = wb.n_heads;
            let hd = wb.head_dim;
            let mut s_ck = Buf::zeros(bs.total_wy_chunks * nh * hd * hd);
            let mut u_tp = Buf::zeros(rows * nh * hd);
            let mut mem = Buf::zeros(rows * nh * hd);
            #[cfg(feature = "cuda")]
            unsafe {
                let _ = bs.seq_phrase_offs;
                g04_wb_wy32_varlen_fwd_bf16(
                    q.as_ptr(),
                    k.as_ptr(),
                    v.as_ptr(),
                    alpha.as_ptr(),
                    beta.as_ptr(),
                    bs.seq_phrase_offs_dev.as_ptr() as *const i32,
                    bs.seq_chunk_offs_dev.as_ptr() as *const i32,
                    wb.s_f32.as_mut_ptr(),
                    s_ck.as_mut_ptr(),
                    u_tp.as_mut_ptr(),
                    mem.as_mut_ptr(),
                    bs.n_seqs as i32,
                    nh as i32,
                    hd as i32,
                );
            }
            #[cfg(not(feature = "cuda"))]
            {
                let state_sz = nh * hd * hd;
                let qv = q.to_vec();
                let kv = k.to_vec();
                let vv = v.to_vec();
                let av = alpha.to_vec();
                let bv = beta.to_vec();
                let c_offs: Vec<usize> = bs
                    .seq_chunk_offs_dev
                    .to_vec()
                    .into_iter()
                    .map(|f| (f.to_bits() as i32).max(0) as usize)
                    .collect();
                let mut s_all = wb.s_f32.to_vec();
                if s_all.len() < bs.n_seqs * state_sz {
                    s_all.resize(bs.n_seqs * state_sz, 0.0);
                }
                let mut ck_vec = vec![0.0f32; bs.total_wy_chunks * state_sz];
                let mut u_vec = vec![0.0f32; rows * nh * hd];
                let mut out = vec![0.0f32; rows * nh * hd];
                for seq_id in 0..bs.n_seqs {
                    let p_st = (bs.seq_phrase_offs[seq_id] as usize).min(rows);
                    let p_en = (bs.seq_phrase_offs[seq_id + 1] as usize).min(rows);
                    let c_st = c_offs.get(seq_id).copied().unwrap_or(0);
                    let s_seq = &mut s_all[seq_id * state_sz..(seq_id + 1) * state_sz];
                    for t in p_st..p_en {
                        let local_t = t - p_st;
                        if local_t % WY_W == 0 {
                            let cg = c_st + local_t / WY_W;
                            if (cg + 1) * state_sz <= ck_vec.len() {
                                ck_vec[cg * state_sz..(cg + 1) * state_sz].copy_from_slice(s_seq);
                            }
                        }
                        for h in 0..nh {
                            let base = (t * nh + h) * hd;
                            let k_sq: f32 = (0..hd).map(|d| kv[base + d] * kv[base + d]).sum();
                            let q_sq: f32 = (0..hd).map(|d| qv[base + d] * qv[base + d]).sum();
                            let ki = 1.0 / (k_sq + 1e-6).sqrt();
                            let qi = 1.0 / (q_sq + 1e-6).sqrt();
                            let al = av[t * nh + h];
                            let be = bv[t * nh + h];
                            let s_off = h * hd * hd;
                            for vi in 0..hd {
                                let mut old_v = 0.0f32;
                                for kd in 0..hd {
                                    old_v +=
                                        (al * s_seq[s_off + vi * hd + kd]) * (kv[base + kd] * ki);
                                }
                                let u = be * (vv[base + vi] - old_v);
                                u_vec[base + vi] = u;
                                let mut mo = 0.0f32;
                                for kd in 0..hd {
                                    let sn =
                                        al * s_seq[s_off + vi * hd + kd] + u * (kv[base + kd] * ki);
                                    s_seq[s_off + vi * hd + kd] = sn;
                                    mo += sn * (qv[base + kd] * qi);
                                }
                                out[base + vi] = mo;
                            }
                        }
                    }
                }
                wb.s_f32 = Buf::from_slice(&s_all);
                s_ck = Buf::from_slice(&ck_vec);
                u_tp = Buf::from_slice(&u_vec);
                mem = Buf::from_slice(&out);
            }
            snapshot_bf16(wb);
            (
                mem,
                s_ck,
                u_tp,
                bs.n_seqs,
                Some(clone_buf_d2d(bs.seq_phrase_offs_dev)),
                Some(clone_buf_d2d(bs.seq_chunk_offs_dev)),
            )
        } else {
            let (mem, s_ck, u_tp) = Self::wy32_whiteboard_fwd_raw(q, k, v, alpha, beta, wb, rows);
            (mem, s_ck, u_tp, 1, None, None)
        }
    }

    pub fn forward_batched(
        &self,
        z_in: &Buf,
        rows: usize,
        loop_idx: usize,
        batch_spec: Option<&Stage1BatchSpec<'_>>,
        wb: &mut WhiteboardBank,
        compute_diag: bool,
    ) -> (Buf, Stage1Cache) {
        if loop_idx == 0 {
            return super::blueprint::trunk_stage1_loop0_forward(
                self,
                z_in,
                rows,
                batch_spec,
                wb,
                compute_diag,
            );
        }
        let z_copy = clone_buf_d2d(z_in);
        let z_norm = backend::rmsnorm(z_in, &self.rms_w, rows, self.d3, 1e-5);
        let branch_logits = backend::linear(&z_norm, &self.w_branch, rows, self.d3, self.k_hyp);
        let branch_probs = rowwise_softmax_fwd(&branch_logits, rows, self.k_hyp);
        let z_rot = self.gopa_spin4_fwd(&z_norm, &branch_probs, rows);
        let sigreg_loss = if compute_diag {
            compute_sigreg_loss(&z_rot, rows, self.d3)
        } else {
            0.0
        };
        let q = backend::linear(&z_rot, &self.w_q, rows, self.d3, self.attn_dim);
        let mut snap = WhiteboardBank::new_batched_zeros(wb.n_seqs, wb.n_heads, wb.head_dim);
        snap.s_f32.copy_range_from(0, &wb.s_f32, 0, wb.s_f32.len());
        let (seq_arg, act_h, act_d) = if let Some(bs) = batch_spec.filter(|b| b.n_seqs > 1) {
            (
                Some((bs.active_seq_ids_dev, bs.active_seq_ids)),
                bs.active_seq_ids.to_vec(),
                Some(clone_buf_d2d(bs.active_seq_ids_dev)),
            )
        } else {
            (None, Vec::new(), None)
        };
        let mem_out = whiteboard_batched_readonly_lookup_fwd(wb, &q, seq_arg, rows);
        let mem_proj = backend::linear(&mem_out, &self.w_o, rows, self.attn_dim, self.d3);
        let z_base = backend::axpy(z_in, &z_rot, 0.25);
        let z_out = backend::axpy(&z_base, &mem_proj, 1.0);
        (
            z_out,
            Stage1Cache {
                rows,
                n_seqs: wb.n_seqs,
                loop_idx,
                sigreg_loss,
                seq_phrase_offs_host: Vec::new(),
                seq_phrase_offs_dev: None,
                seq_chunk_offs_dev: None,
                loop0_seq_ids_dev: None,
                active_seq_ids: act_h,
                active_seq_ids_dev: act_d,
                z_in: z_copy,
                z_norm,
                branch_probs,
                z_rot,
                q,
                k: Buf::zeros(0),
                v: Buf::zeros(0),
                alpha: Buf::zeros(0),
                beta: Buf::zeros(0),
                s_ckpts: Buf::zeros(0),
                u_tape: Buf::zeros(0),
                swa_log_tau_snap: Buf::zeros(0),
                swa_alibi_snap: Buf::zeros(0),
                swa_scale_snap: Buf::zeros(0),
                query_phrase_ids: Vec::new(),
                query_phrase_ids_dev: None,
                wb_readonly_snap: Some(snap),
                mem_out,
            },
        )
    }

    /// Strictly causal `Loop 2+` (`loop_idx >= 1`) Stage 1 pass:
    /// Each active phrase `p = active_indices[r]` queries its own causal Whiteboard state `S_p @ q_r`
    /// (reconstructed on-the-fly from `Loop 1`'s `W=32` `s_ckpts` + `u_tape`, ZERO future phrase leakage!).
    /// Strictly causal `Loop 2+` (`loop_idx >= 1`) Stage 1 pass:
    /// Each active phrase `p = active_indices[r]` queries its own causal Whiteboard state `S_p @ q_r`
    /// (reconstructed on-the-fly from `Loop 1`'s `W=32` `s_ckpts` + `u_tape`, ZERO future phrase leakage!).
    pub fn forward_loop_ge1(
        &self,
        z_in: &Buf,
        rows: usize,
        loop_idx: usize,
        causal_tape: &CausalWhiteboardTape<'_>,
        active_indices: &[i32],
        active_indices_dev: &Buf,
    ) -> (Buf, Stage1Cache) {
        debug_assert!(loop_idx >= 1);
        super::blueprint::trunk_stage1_loop_ge1_forward(
            self,
            z_in,
            rows,
            loop_idx,
            causal_tape,
            active_indices,
            active_indices_dev,
        )
    }

    pub fn backward_seq(
        &mut self,
        cache: &Stage1Cache,
        d_z_out: &Buf,
        d_mem_extra: Option<&Buf>,
    ) -> Buf {
        self.backward_with_causal_tape(cache, None, d_z_out, d_mem_extra)
    }

    pub fn backward_with_causal_tape(
        &mut self,
        cache: &Stage1Cache,
        loop0_tape: Option<&CausalWhiteboardTape<'_>>,
        d_z_out: &Buf,
        d_mem_extra: Option<&Buf>,
    ) -> Buf {
        let rows = cache.rows;
        let d_mem_proj = backend::linear_backward(
            d_z_out,
            &cache.mem_out,
            &self.w_o,
            &mut self.g_w_o,
            rows,
            self.attn_dim,
            self.d3,
        );
        let d_mem_total = if let Some(ext) = d_mem_extra {
            backend::axpy(&d_mem_proj, ext, 1.0)
        } else {
            d_mem_proj
        };

        let mut dz_rot = backend::axpy(&Buf::zeros(rows * self.d3), d_z_out, 0.25);

        if cache.loop_idx == 0 {
            let n = rows * self.attn_dim;
            let nh_tot = rows * self.n_heads;
            let mut dq = Buf::zeros(n);
            let mut dk = Buf::zeros(n);
            let mut dv = Buf::zeros(n);
            let mut dalpha = Buf::zeros(nh_tot);
            let mut dbeta = Buf::zeros(nh_tot);

            #[cfg(feature = "cuda")]
            unsafe {
                if let (Some(p_offs), Some(c_offs)) =
                    (&cache.seq_phrase_offs_dev, &cache.seq_chunk_offs_dev)
                {
                    g04_wb_wy32_varlen_bwd_bf16(
                        cache.q.as_ptr(),
                        cache.k.as_ptr(),
                        cache.v.as_ptr(),
                        cache.alpha.as_ptr(),
                        cache.beta.as_ptr(),
                        p_offs.as_ptr() as *const i32,
                        c_offs.as_ptr() as *const i32,
                        cache.s_ckpts.as_ptr(),
                        d_mem_total.as_ptr(),
                        dq.as_mut_ptr(),
                        dk.as_mut_ptr(),
                        dv.as_mut_ptr(),
                        dalpha.as_mut_ptr(),
                        dbeta.as_mut_ptr(),
                        cache.n_seqs as i32,
                        self.n_heads as i32,
                        self.head_dim as i32,
                    );
                } else {
                    g04_wb_wy32_bwd_bf16(
                        cache.q.as_ptr(),
                        cache.k.as_ptr(),
                        cache.v.as_ptr(),
                        cache.alpha.as_ptr(),
                        cache.beta.as_ptr(),
                        cache.s_ckpts.as_ptr(),
                        d_mem_total.as_ptr(),
                        dq.as_mut_ptr(),
                        dk.as_mut_ptr(),
                        dv.as_mut_ptr(),
                        dalpha.as_mut_ptr(),
                        dbeta.as_mut_ptr(),
                        rows as i32,
                        self.n_heads as i32,
                        self.head_dim as i32,
                    );
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                let nh = self.n_heads;
                let hd = self.head_dim;
                let hd2 = hd * hd;
                let state_sz = nh * hd2;
                let qv = cache.q.to_vec();
                let kv = cache.k.to_vec();
                let vv = cache.v.to_vec();
                let av = cache.alpha.to_vec();
                let bv = cache.beta.to_vec();
                let ck_all = cache.s_ckpts.to_vec();
                let dmv = d_mem_total.to_vec();

                let single_offs = [0i32, rows as i32];
                let p_offs: &[i32] = if cache.seq_phrase_offs_host.is_empty() {
                    &single_offs
                } else {
                    &cache.seq_phrase_offs_host
                };
                let c_offs: Vec<usize> = cache
                    .seq_chunk_offs_dev
                    .as_ref()
                    .map(|b| {
                        b.to_vec()
                            .into_iter()
                            .map(|f| (f.to_bits() as i32).max(0) as usize)
                            .collect()
                    })
                    .unwrap_or_else(|| vec![0usize, rows.div_ceil(WY_W)]);

                let mut dqv = vec![0.0f32; n];
                let mut dkv = vec![0.0f32; n];
                let mut dvv = vec![0.0f32; n];
                let mut dav = vec![0.0f32; nh_tot];
                let mut dbv = vec![0.0f32; nh_tot];

                for seq_id in 0..p_offs.len().saturating_sub(1) {
                    let p_st = (p_offs[seq_id] as usize).min(rows);
                    let p_en = (p_offs[seq_id + 1] as usize).min(rows);
                    if p_en <= p_st {
                        continue;
                    }
                    let seq_len = p_en - p_st;
                    let c_st = c_offs.get(seq_id).copied().unwrap_or(0);

                    for h in 0..nh {
                        // Reconstruct exact per-step `S_prev[local_t]` from initial chunk checkpoint `c_st`
                        let mut s_cur = vec![0.0f32; hd2];
                        let init_off = c_st * state_sz + h * hd2;
                        if init_off + hd2 <= ck_all.len() {
                            s_cur.copy_from_slice(&ck_all[init_off..init_off + hd2]);
                        }
                        let mut s_prev_hist = vec![0.0f32; seq_len * hd2];
                        let mut u_hist = vec![0.0f32; seq_len * hd];
                        let mut raw_sk_hist = vec![0.0f32; seq_len * hd];
                        let mut ki_hist = vec![0.0f32; seq_len];
                        let mut qi_hist = vec![0.0f32; seq_len];

                        for local_t in 0..seq_len {
                            let t = p_st + local_t;
                            s_prev_hist[local_t * hd2..(local_t + 1) * hd2].copy_from_slice(&s_cur);
                            let base = (t * nh + h) * hd;
                            let k_sq: f32 = (0..hd).map(|d| kv[base + d] * kv[base + d]).sum();
                            let q_sq: f32 = (0..hd).map(|d| qv[base + d] * qv[base + d]).sum();
                            let ki = 1.0 / (k_sq + 1e-6).sqrt();
                            let qi = 1.0 / (q_sq + 1e-6).sqrt();
                            ki_hist[local_t] = ki;
                            qi_hist[local_t] = qi;
                            let al = av[t * nh + h];
                            let be = bv[t * nh + h];
                            for vi in 0..hd {
                                let mut rsk = 0.0f32;
                                for kd in 0..hd {
                                    rsk += s_cur[vi * hd + kd] * (kv[base + kd] * ki);
                                }
                                raw_sk_hist[local_t * hd + vi] = rsk;
                                let u = be * (vv[base + vi] - al * rsk);
                                u_hist[local_t * hd + vi] = u;
                                for kd in 0..hd {
                                    s_cur[vi * hd + kd] =
                                        al * s_cur[vi * hd + kd] + u * (kv[base + kd] * ki);
                                }
                            }
                        }

                        // Exact reverse-time adjoint propagation `t = p_en - 1 ..= p_st`
                        let mut ds = vec![0.0f32; hd2];
                        for local_t in (0..seq_len).rev() {
                            let t = p_st + local_t;
                            let base = (t * nh + h) * hd;
                            let ki = ki_hist[local_t];
                            let qi = qi_hist[local_t];
                            let al = av[t * nh + h];
                            let be = bv[t * nh + h];
                            let s_prev = &s_prev_hist[local_t * hd2..(local_t + 1) * hd2];
                            let u_t = &u_hist[local_t * hd..(local_t + 1) * hd];
                            let rsk_t = &raw_sk_hist[local_t * hd..(local_t + 1) * hd];

                            let mut dq_hat = vec![0.0f32; hd];
                            for vi in 0..hd {
                                let dm_vi = dmv[base + vi];
                                for kd in 0..hd {
                                    let kh = kv[base + kd] * ki;
                                    let qh = qv[base + kd] * qi;
                                    let s_after_vk = al * s_prev[vi * hd + kd] + u_t[vi] * kh;
                                    dq_hat[kd] += s_after_vk * dm_vi;
                                    ds[vi * hd + kd] += dm_vi * qh;
                                }
                            }
                            let mut dq_dot = 0.0f32;
                            for d in 0..hd {
                                dq_dot += dq_hat[d] * (qv[base + d] * qi);
                            }
                            for d in 0..hd {
                                let qh = qv[base + d] * qi;
                                dqv[base + d] = qi * (dq_hat[d] - qh * dq_dot);
                            }

                            let mut du = vec![0.0f32; hd];
                            let mut dk_hat = vec![0.0f32; hd];
                            let mut d_alpha_acc = 0.0f32;
                            for vi in 0..hd {
                                let mut du_vi = 0.0f32;
                                for kd in 0..hd {
                                    let ds_vk = ds[vi * hd + kd];
                                    let kh = kv[base + kd] * ki;
                                    du_vi += ds_vk * kh;
                                    dk_hat[kd] += ds_vk * u_t[vi];
                                    d_alpha_acc += ds_vk * s_prev[vi * hd + kd];
                                }
                                du[vi] = du_vi;
                            }

                            let mut d_beta_acc = 0.0f32;
                            let mut d_rsk = vec![0.0f32; hd];
                            for vi in 0..hd {
                                let old_v = al * rsk_t[vi];
                                d_beta_acc += du[vi] * (vv[base + vi] - old_v);
                                dvv[base + vi] = be * du[vi];
                                let d_old_v = -be * du[vi];
                                d_alpha_acc += d_old_v * rsk_t[vi];
                                d_rsk[vi] = al * d_old_v;
                            }
                            dav[t * nh + h] = d_alpha_acc;
                            dbv[t * nh + h] = d_beta_acc;

                            for vi in 0..hd {
                                let dr = d_rsk[vi];
                                for kd in 0..hd {
                                    let kh = kv[base + kd] * ki;
                                    dk_hat[kd] += s_prev[vi * hd + kd] * dr;
                                    ds[vi * hd + kd] = al * ds[vi * hd + kd] + dr * kh;
                                }
                            }
                            let mut dk_dot = 0.0f32;
                            for d in 0..hd {
                                dk_dot += dk_hat[d] * (kv[base + d] * ki);
                            }
                            for d in 0..hd {
                                let kh = kv[base + d] * ki;
                                dkv[base + d] = ki * (dk_hat[d] - kh * dk_dot);
                            }
                        }
                    }
                }

                dq = Buf::from_slice(&dqv);
                dk = Buf::from_slice(&dkv);
                dv = Buf::from_slice(&dvv);
                dalpha = Buf::from_slice(&dav);
                dbeta = Buf::from_slice(&dbv);
            }

            swa32_varlen_bwd_into(
                &cache.q,
                &cache.k,
                &cache.v,
                &self.swa_log_tau,
                &self.swa_alibi,
                Some(&self.swa_scale),
                &d_mem_total,
                cache.loop0_seq_ids_dev.as_ref(),
                &mut dq,
                &mut dk,
                &mut dv,
                &mut self.g_swa_log_tau,
                &mut self.g_swa_alibi,
                Some(&mut self.g_swa_scale),
                rows,
                self.n_heads,
                self.head_dim,
                true,
            );

            let single_offs = [0i32, rows as i32];
            let offs_slice: &[i32] = if cache.seq_phrase_offs_host.is_empty() {
                &single_offs
            } else {
                &cache.seq_phrase_offs_host
            };
            let z_kv = seg_conv5_opt_fwd(
                &cache.z_rot,
                &self.kv_conv_w,
                &self.kv_conv_scale,
                cache.loop0_seq_ids_dev.as_ref(),
                offs_slice,
                rows,
                self.d3,
            );
            let dz_q = backend::linear_backward(
                &dq,
                &cache.z_rot,
                &self.w_q,
                &mut self.g_w_q,
                rows,
                self.d3,
                self.attn_dim,
            );
            let dz_kv_k = backend::linear_backward(
                &dk,
                &z_kv,
                &self.w_k,
                &mut self.g_w_k,
                rows,
                self.d3,
                self.attn_dim,
            );
            let dz_kv_v = backend::linear_backward(
                &dv,
                &z_kv,
                &self.w_v,
                &mut self.g_w_v,
                rows,
                self.d3,
                self.attn_dim,
            );
            let dz_kv = backend::axpy(&dz_kv_k, &dz_kv_v, 1.0);
            let fallback_offs_dev;
            let offs_dev_ref = if let Some(ref pod) = cache.seq_phrase_offs_dev {
                pod
            } else {
                fallback_offs_dev = i32_slice_to_buf(offs_slice);
                &fallback_offs_dev
            };
            let dz_rot_kv = seg_conv5_opt_bwd(
                &cache.z_rot,
                &self.kv_conv_w,
                &self.kv_conv_scale,
                &dz_kv,
                offs_dev_ref,
                offs_slice,
                &mut self.g_kv_conv_w,
                &mut self.g_kv_conv_scale,
                rows,
                self.d3,
            );
            let da_raw = backend::sigmoid_bias_bwd(
                &cache.alpha,
                &dalpha,
                &mut self.g_b_alpha,
                rows,
                self.n_heads,
            );
            let dz_a = backend::linear_backward(
                &da_raw,
                &cache.z_rot,
                &self.w_alpha,
                &mut self.g_w_alpha,
                rows,
                self.d3,
                self.n_heads,
            );
            let db_raw = backend::sigmoid_bias_bwd(
                &cache.beta,
                &dbeta,
                &mut self.g_b_beta,
                rows,
                self.n_heads,
            );
            let dz_b = backend::linear_backward(
                &db_raw,
                &cache.z_rot,
                &self.w_beta,
                &mut self.g_w_beta,
                rows,
                self.d3,
                self.n_heads,
            );

            dz_rot = backend::axpy(&dz_rot, &dz_q, 1.0);
            dz_rot = backend::axpy(&dz_rot, &dz_rot_kv, 1.0);
            dz_rot = backend::axpy(&dz_rot, &dz_a, 1.0);
            dz_rot = backend::axpy(&dz_rot, &dz_b, 1.0);
        } else if let (Some(ct), Some(qid_dev)) = (loop0_tape, &cache.query_phrase_ids_dev) {
            let dq = causal_step_readout_bwd(
                ct,
                &cache.q,
                &d_mem_total,
                qid_dev,
                &cache.query_phrase_ids,
                rows,
            );
            let dz_q = backend::linear_backward(
                &dq,
                &cache.z_rot,
                &self.w_q,
                &mut self.g_w_q,
                rows,
                self.d3,
                self.attn_dim,
            );
            dz_rot = backend::axpy(&dz_rot, &dz_q, 1.0);
        } else if let Some(snap) = &cache.wb_readonly_snap {
            let seq_arg = cache
                .active_seq_ids_dev
                .as_ref()
                .map(|d| (d, cache.active_seq_ids.as_slice()));
            let dq =
                whiteboard_batched_readonly_lookup_bwd(snap, &cache.q, &d_mem_total, seq_arg, rows);
            let dz_q = backend::linear_backward(
                &dq,
                &cache.z_rot,
                &self.w_q,
                &mut self.g_w_q,
                rows,
                self.d3,
                self.attn_dim,
            );
            dz_rot = backend::axpy(&dz_rot, &dz_q, 1.0);
        }

        // Backward through GOPA Spin(4)
        let mut dz_norm = Buf::zeros(rows * self.d3);
        let mut d_branch_probs = Buf::zeros(rows * self.k_hyp);
        #[cfg(feature = "cuda")]
        unsafe {
            g04_gopa_spin4_bwd_f32(
                cache.z_norm.as_ptr(),
                self.quat_params.as_ptr(),
                cache.branch_probs.as_ptr(),
                dz_rot.as_ptr(),
                dz_norm.as_mut_ptr(),
                self.g_quat_params.as_mut_ptr(),
                d_branch_probs.as_mut_ptr(),
                rows as i32,
                self.d3 as i32,
                self.k_hyp as i32,
            );
        }
        #[cfg(not(feature = "cuda"))]
        {
            let zv = cache.z_norm.to_vec();
            let qv = self.quat_params.to_vec();
            let mut g_qv = self.g_quat_params.to_vec();
            let bv = cache.branch_probs.to_vec();
            let dyv = dz_rot.to_vec();
            let n_blk4 = self.d3 / 4;
            let mut dzn_v = vec![0.0f32; rows * self.d3];
            let mut dbp_v = vec![0.0f32; rows * self.k_hyp];

            for r in 0..rows {
                for b in 0..n_blk4 {
                    let mut mw = 0.0f32;
                    let mut mx = 0.0f32;
                    let mut my = 0.0f32;
                    let mut mz = 0.0f32;
                    for k in 0..self.k_hyp {
                        let wk = bv[r * self.k_hyp + k];
                        let o = (k * n_blk4 + b) * 4;
                        let inv = 1.0
                            / (qv[o] * qv[o]
                                + qv[o + 1] * qv[o + 1]
                                + qv[o + 2] * qv[o + 2]
                                + qv[o + 3] * qv[o + 3]
                                + 1e-8)
                                .sqrt();
                        mw += wk * qv[o] * inv;
                        mx += wk * qv[o + 1] * inv;
                        my += wk * qv[o + 2] * inv;
                        mz += wk * qv[o + 3] * inv;
                    }
                    let inv_q = 1.0 / (mw * mw + mx * mx + my * my + mz * mz + 1e-8).sqrt();
                    let (qw, qx, qy, qz) = (mw * inv_q, mx * inv_q, my * inv_q, mz * inv_q);

                    let uo = r * self.d3 + b * 4;
                    let (u0, u1, u2, u3) = (zv[uo], zv[uo + 1], zv[uo + 2], zv[uo + 3]);
                    let (dy0, dy1, dy2, dy3) = (dyv[uo], dyv[uo + 1], dyv[uo + 2], dyv[uo + 3]);

                    // Exact transpose of left quaternion rotation `R(q)^T dy`
                    dzn_v[uo] = qw * dy0 + qx * dy1 + qy * dy2 + qz * dy3;
                    dzn_v[uo + 1] = -qx * dy0 + qw * dy1 - qz * dy2 + qy * dy3;
                    dzn_v[uo + 2] = -qy * dy0 + qz * dy1 + qw * dy2 - qx * dy3;
                    dzn_v[uo + 3] = -qz * dy0 - qy * dy1 + qx * dy2 + qw * dy3;

                    // Gradient wrt unit quaternion `(qw, qx, qy, qz)`
                    let dqw = u0 * dy0 + u1 * dy1 + u2 * dy2 + u3 * dy3;
                    let dqx = -u1 * dy0 + u0 * dy1 + u3 * dy2 - u2 * dy3;
                    let dqy = -u2 * dy0 - u3 * dy1 + u0 * dy2 + u1 * dy3;
                    let dqz = -u3 * dy0 + u2 * dy1 - u1 * dy2 + u0 * dy3;

                    let dot_m = dqw * qw + dqx * qx + dqy * qy + dqz * qz;
                    let dmw = inv_q * (dqw - qw * dot_m);
                    let dmx = inv_q * (dqx - qx * dot_m);
                    let dmy = inv_q * (dqy - qy * dot_m);
                    let dmz = inv_q * (dqz - qz * dot_m);

                    for k in 0..self.k_hyp {
                        let wk = bv[r * self.k_hyp + k];
                        let o = (k * n_blk4 + b) * 4;
                        let inv = 1.0
                            / (qv[o] * qv[o]
                                + qv[o + 1] * qv[o + 1]
                                + qv[o + 2] * qv[o + 2]
                                + qv[o + 3] * qv[o + 3]
                                + 1e-8)
                                .sqrt();
                        let (qhw, qhx, qhy, qhz) = (
                            qv[o] * inv,
                            qv[o + 1] * inv,
                            qv[o + 2] * inv,
                            qv[o + 3] * inv,
                        );
                        dbp_v[r * self.k_hyp + k] += dmw * qhw + dmx * qhx + dmy * qhy + dmz * qhz;
                        let (dqhw, dqhx, dqhy, dqhz) = (wk * dmw, wk * dmx, wk * dmy, wk * dmz);
                        let dot_q = dqhw * qhw + dqhx * qhx + dqhy * qhy + dqhz * qhz;
                        g_qv[o] += inv * (dqhw - qhw * dot_q);
                        g_qv[o + 1] += inv * (dqhx - qhx * dot_q);
                        g_qv[o + 2] += inv * (dqhy - qhy * dot_q);
                        g_qv[o + 3] += inv * (dqhz - qhz * dot_q);
                    }
                }
            }
            self.g_quat_params = Buf::from_slice(&g_qv);
            d_branch_probs = Buf::from_slice(&dbp_v);
            dz_norm = Buf::from_slice(&dzn_v);
        }

        let d_branch_logits =
            rowwise_softmax_bwd(&cache.branch_probs, &d_branch_probs, rows, self.k_hyp);
        let dz_norm_br = backend::linear_backward(
            &d_branch_logits,
            &cache.z_norm,
            &self.w_branch,
            &mut self.g_w_branch,
            rows,
            self.d3,
            self.k_hyp,
        );
        let dz_norm_tot = backend::axpy(&dz_norm, &dz_norm_br, 1.0);

        let dz_from_rms = backend::rmsnorm_backward(
            &cache.z_in,
            &self.rms_w,
            &dz_norm_tot,
            &mut self.g_rms_w,
            rows,
            self.d3,
            1e-5,
        );
        backend::axpy(d_z_out, &dz_from_rms, 1.0)
    }

    pub fn zero_grad(&mut self) {
        self.g_rms_w.zero_fill();
        self.g_quat_params.zero_fill();
        self.g_w_branch.zero_fill();
        self.g_kv_conv_w.zero_fill();
        self.g_kv_conv_scale.zero_fill();
        self.g_w_q.zero_fill();
        self.g_w_k.zero_fill();
        self.g_w_v.zero_fill();
        self.g_w_alpha.zero_fill();
        self.g_b_alpha.zero_fill();
        self.g_w_beta.zero_fill();
        self.g_b_beta.zero_fill();
        self.g_swa_log_tau.zero_fill();
        self.g_swa_alibi.zero_fill();
        self.g_swa_scale.zero_fill();
        self.g_w_o.zero_fill();
    }

    pub fn collect_params<'a>(&'a mut self, out: &mut Vec<ParamGradRef<'a>>) {
        let d3 = self.d3;
        let ad = self.attn_dim;
        let nh = self.n_heads;
        let kh = self.k_hyp;
        out.push(ParamGradRef {
            w: &mut self.w_q,
            g: &mut self.g_w_q,
            rows: ad,
            cols: d3,
            kind: ParamKind::DenseMatrix,
        });
        out.push(ParamGradRef {
            w: &mut self.w_k,
            g: &mut self.g_w_k,
            rows: ad,
            cols: d3,
            kind: ParamKind::DenseMatrix,
        });
        out.push(ParamGradRef {
            w: &mut self.w_v,
            g: &mut self.g_w_v,
            rows: ad,
            cols: d3,
            kind: ParamKind::DenseMatrix,
        });
        out.push(ParamGradRef {
            w: &mut self.w_o,
            g: &mut self.g_w_o,
            rows: d3,
            cols: ad,
            kind: ParamKind::DenseMatrix,
        });
        out.push(ParamGradRef {
            w: &mut self.w_alpha,
            g: &mut self.g_w_alpha,
            rows: nh,
            cols: d3,
            kind: ParamKind::DenseMatrix,
        });
        out.push(ParamGradRef {
            w: &mut self.b_alpha,
            g: &mut self.g_b_alpha,
            rows: 1,
            cols: nh,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.w_beta,
            g: &mut self.g_w_beta,
            rows: nh,
            cols: d3,
            kind: ParamKind::DenseMatrix,
        });
        out.push(ParamGradRef {
            w: &mut self.b_beta,
            g: &mut self.g_b_beta,
            rows: 1,
            cols: nh,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.w_branch,
            g: &mut self.g_w_branch,
            rows: kh,
            cols: d3,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.quat_params,
            g: &mut self.g_quat_params,
            rows: kh * (d3 / 4),
            cols: 4,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.rms_w,
            g: &mut self.g_rms_w,
            rows: 1,
            cols: d3,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.kv_conv_w,
            g: &mut self.g_kv_conv_w,
            rows: 5,
            cols: d3,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.kv_conv_scale,
            g: &mut self.g_kv_conv_scale,
            rows: 1,
            cols: d3,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.swa_log_tau,
            g: &mut self.g_swa_log_tau,
            rows: 1,
            cols: nh,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.swa_alibi,
            g: &mut self.g_swa_alibi,
            rows: 1,
            cols: nh,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.swa_scale,
            g: &mut self.g_swa_scale,
            rows: 1,
            cols: nh,
            kind: ParamKind::VectorAdamW,
        });
    }
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    (dot / (na.sqrt() * nb.sqrt() + 1e-12)) as f32
}

pub fn run_gate_g4_1(cfg: &Galois04Config) -> GateReport {
    let t0 = Instant::now();
    let mut rng = Rng::new(0x0401_2026);
    let nh = cfg.n_heads;
    let hd = cfg.head_dim;
    let seq_len = 96; // 3 full W=32 WY chunks!

    // 1. Exact W=32 WY Chunked Parallel vs Sequential 1-Step Recurrence Equivalence
    let q = rng.normal_buf(seq_len * nh * hd, 0.5);
    let k = rng.normal_buf(seq_len * nh * hd, 0.5);
    let v = rng.normal_buf(seq_len * nh * hd, 0.5);
    let alpha_vec: Vec<f32> = (0..(seq_len * nh))
        .map(|i| 0.86 + 0.13 * (((i * 17 + 3) % 100) as f32 / 100.0))
        .collect();
    let beta_vec: Vec<f32> = (0..(seq_len * nh))
        .map(|i| 0.25 + 0.65 * (((i * 31 + 7) % 100) as f32 / 100.0))
        .collect();
    let alpha = Buf::from_slice(&alpha_vec);
    let beta = Buf::from_slice(&beta_vec);

    let init_s = rng.normal_buf(nh * hd * hd, 0.1);
    let mut wb_seq = WhiteboardBank::new_zeros(nh, hd);
    let mut wb_wy = WhiteboardBank::new_zeros(nh, hd);
    wb_seq.s_f32.copy_range_from(0, &init_s, 0, init_s.len());
    wb_wy.s_f32.copy_range_from(0, &init_s, 0, init_s.len());

    let out_seq = TrunkStage1GopaWhiteboard::sequential_whiteboard_fwd_raw(
        &q,
        &k,
        &v,
        &alpha,
        &beta,
        &mut wb_seq,
        seq_len,
    )
    .to_vec();
    let (out_wy_buf, _, _) = TrunkStage1GopaWhiteboard::wy32_whiteboard_fwd_raw(
        &q, &k, &v, &alpha, &beta, &mut wb_wy, seq_len,
    );
    let out_wy = out_wy_buf.to_vec();
    let s_seq = wb_seq.s_f32.to_vec();
    let s_wy = wb_wy.s_f32.to_vec();

    let cos_out = cosine_sim(&out_seq, &out_wy);
    let cos_s = cosine_sim(&s_seq, &s_wy);
    let max_err = out_seq
        .iter()
        .zip(out_wy.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    // 2. Multi-Overwrite Associative Recall Test (`k_A <- v_1`, distractors, `k_A <- v_2`, `k_A <- v_3`)
    let mut wb_ov = WhiteboardBank::new_zeros(1, hd);
    let k_target = rng.normal_buf(hd, 1.0).to_vec();
    let v1 = rng.normal_buf(hd, 1.0).to_vec();
    let v2 = rng.normal_buf(hd, 1.0).to_vec();
    let v3 = rng.normal_buf(hd, 1.0).to_vec();
    let t_ov = 48usize;
    let mut q_ov = vec![0.0f32; t_ov * hd];
    let mut k_ov = vec![0.0f32; t_ov * hd];
    let mut v_ov = vec![0.0f32; t_ov * hd];
    let mut a_ov = vec![0.992f32; t_ov];
    let mut b_ov = vec![0.35f32; t_ov];
    for t in 0..t_ov {
        let kd = rng.normal_buf(hd, 1.0).to_vec();
        let vd = rng.normal_buf(hd, 0.25).to_vec();
        k_ov[t * hd..(t + 1) * hd].copy_from_slice(&kd);
        q_ov[t * hd..(t + 1) * hd].copy_from_slice(&kd);
        v_ov[t * hd..(t + 1) * hd].copy_from_slice(&vd);
    }
    for &(step_i, val_vec) in &[(4usize, &v1), (20usize, &v2), (38usize, &v3)] {
        k_ov[step_i * hd..(step_i + 1) * hd].copy_from_slice(&k_target);
        v_ov[step_i * hd..(step_i + 1) * hd].copy_from_slice(val_vec);
        a_ov[step_i] = 0.995;
        b_ov[step_i] = 0.96; // High delta erasure + overwrite!
    }
    q_ov[(t_ov - 1) * hd..t_ov * hd].copy_from_slice(&k_target);
    let (ov_out_buf, _, _) = TrunkStage1GopaWhiteboard::wy32_whiteboard_fwd_raw(
        &Buf::from_slice(&q_ov),
        &Buf::from_slice(&k_ov),
        &Buf::from_slice(&v_ov),
        &Buf::from_slice(&a_ov),
        &Buf::from_slice(&b_ov),
        &mut wb_ov,
        t_ov,
    );
    let ov_out = ov_out_buf.to_vec();
    let recalled = &ov_out[(t_ov - 1) * hd..t_ov * hd];
    let sim_v3 = cosine_sim(recalled, &v3);
    let sim_v1 = cosine_sim(recalled, &v1);

    // 3. < 20 us BF16 Shared-Bank Undo Rewind + GOPA Spin(4) Forward/Backward
    backend::sync();
    let t_rew = Instant::now();
    snapshot_bf16(&mut wb_wy);
    wb_wy.s_f32.zero_fill();
    rewind_from_bf16(&mut wb_wy);
    backend::sync();
    let rewind_us = t_rew.elapsed().as_secs_f64() * 1e6;
    let cos_rewind = cosine_sim(&s_wy, &wb_wy.s_f32.to_vec());

    let mut st1 = TrunkStage1GopaWhiteboard::new(cfg, &mut rng);
    let mut wb_st1 = WhiteboardBank::new_zeros(nh, hd);
    let z_in = rng.normal_buf(40 * cfg.d3_phrase, 0.5);
    let (_, cache) = st1.forward_seq(&z_in, 40, 0, &mut wb_st1, true);
    let dz = rng.normal_buf(40 * cfg.d3_phrase, 0.1);
    st1.zero_grad();
    let dz_in = st1.backward_seq(&cache, &dz, None);
    let grad_ok = dz_in.to_vec().iter().all(|x| x.is_finite())
        && st1.g_w_k.to_vec().iter().map(|x| x * x).sum::<f32>() > 0.0;

    let base_wb = WhiteboardBank::new_zeros(16, 64);
    let passed = cos_out > 0.9995
        && cos_s > 0.9995
        && max_err < 1.5e-2
        && sim_v3 > 0.80
        && sim_v3 > sim_v1 + 0.40
        && cos_rewind > 0.9998
        && base_wb.bf16_state_bytes() == 128 * 1024
        && grad_ok;

    GateReport {
        gate_id: "G4-1",
        title: "O(1) 128KB Gated-Delta WY Equivalence",
        passed,
        metrics_summary: format!(
            "WY32 vs Seq cos={:.6} (max_err={:.2e}), overwrite cos(v3)={:.3} vs cos(v1)={:.3}, O(1)={} KiB, rewind={:.1} us",
            cos_out,
            max_err,
            sim_v3,
            sim_v1,
            base_wb.bf16_state_bytes() / 1024,
            rewind_us
        ),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}
