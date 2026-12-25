//! Exit Stage: `De-ICE` Vector-Split Pyramid (`De-ICE 2 -> De-ICE 1`) + L2-Resident `T=2` Causal Micro-Refine.
//! Receives committed Trunk phrase vectors `y` (`d3`) AND read-only causal `WhiteboardBank` `S_{p-1}` (`128 KiB/stream`),
//! expanding 1 phrase -> `1..4` words -> `1..8` byte slots in 1 pass, injecting causal local previous-byte
//! conditioning `prev_byte_emb[b_{t-1}]`, and running `T = 2` L2-resident strictly causal `K = 17` depthwise
//! coordination steps (`< 32 MiB` L2 cache) with exact chain-rule byte NLL (`P(b_t | b_{<t})`).

use std::time::Instant;

use crate::backend::{self, Buf, Rng};

use super::ice::{embed_dev_i32_bwd, seg_conv5_opt_bwd, seg_conv5_opt_fwd, HierarchicalIceEncoder};
use super::spec::{Galois04Config, RTX_5060_TI_L2_BYTES};
use super::trunk_stage1::{
    causal_step_readout_bwd, causal_step_readout_fwd, make_alibi_raw_init,
    swa32_indexed_readout_fwd_into, swa32_varlen_bwd_into, CausalWhiteboardTape, SWA_WIN,
};
use super::types::{
    clone_buf_d2d, i32_slice_to_buf, load_open_utf8_sample, GateReport, IceHierarchyTape,
    ParamGradRef, ParamKind, WhiteboardBank, WordSpan,
};

#[derive(Clone, Copy)]
pub enum DeIceWbSource<'a> {
    /// Strictly causal step-indexed Whiteboard `S_{p-1}` (`p_pred = -1` -> `S_{-1} = 0`).
    CausalTape(CausalWhiteboardTape<'a>),
    /// Standalone fixed Whiteboard `S` (1-phrase autoregressive generation or standalone G4-5 unit gate).
    StaticBank(&'a WhiteboardBank),
}

const MICRO_REFINE_RADIUS: usize = 8;
const MICRO_REFINE_K: usize = 2 * MICRO_REFINE_RADIUS + 1;
const PREV_BYTE_VOCAB: usize = 272;
const PREV_BYTE_BOS: usize = 256;
pub(crate) const AUX_LEN_HEAD_SCALE: f32 = 0.05;
/// Exact `O(1)` finite-impulse-response word ring buffer (`32 SWA + 4 conv5 + 8 ICE2 + 12 ICE1 <= 56` words, `<= 448 B`)
/// for bit-exact autonomous intra-phrase `De-ICE 2` Word-SWA32 & word-chain decoding.
const O1_WORD_RING_CAP: usize = 56;

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn g04_deice_slot_unpack_dev_fwd_f32(
        parent_slots: *const f32,
        starts_dev: *const i32,
        lens_dev: *const i32,
        children_out: *mut f32,
        n_parents: i32,
        max_slots: i32,
        child_dim: i32,
    );
    fn g04_deice_slot_unpack_dev_bwd_f32(
        d_children: *const f32,
        starts_dev: *const i32,
        lens_dev: *const i32,
        d_parent_slots: *mut f32,
        n_parents: i32,
        max_slots: i32,
        child_dim: i32,
    );
    fn g04_deice_slot_unpack_fwd_f32(
        parent_slots: *const f32,
        starts_host: *const i32,
        lens_host: *const i32,
        children_out: *mut f32,
        n_parents: i32,
        max_slots: i32,
        child_dim: i32,
    );
    fn g04_deice_wb_batched_readout_fwd_f32(
        s_bank: *const f32,
        q: *const f32,
        row_seq_ids_dev: *const i32,
        mem_out: *mut f32,
        rows: i32,
        n_heads: i32,
        head_dim: i32,
    );
    fn g04_deice_wb_batched_readout_bwd_f32(
        s_bank: *const f32,
        q: *const f32,
        d_mem: *const f32,
        row_seq_ids_dev: *const i32,
        d_q: *mut f32,
        rows: i32,
        n_heads: i32,
        head_dim: i32,
    );
    fn g04_deice_causal_conv_seg_bf16_fwd(
        x: *const f32,
        dw_kernel: *const f32,
        byte_seq_ids_dev: *const i32,
        y: *mut f32,
        n_bytes: i32,
        dim: i32,
        k_taps: i32,
    );
    fn g04_deice_causal_conv_seg_bf16_bwd(
        x: *const f32,
        dw_kernel: *const f32,
        dy: *const f32,
        byte_seq_ids_dev: *const i32,
        dx: *mut f32,
        d_dw_kernel: *mut f32,
        n_bytes: i32,
        dim: i32,
        k_taps: i32,
    );
    fn g04_loss_acc_reset();
    fn g04_loss_acc_read() -> f32;
    fn g04_len_head_ce_grad_dev_f32(
        logits: *const f32,
        lens_dev: *const i32,
        d_logits: *mut f32,
        rows: i32,
        cols: i32,
        grad_scale: f32,
    );
    fn g04_byte_ce_dev_f32(
        logits: *const f32,
        targets_dev: *const i32,
        d_logits_out: *mut f32,
        rows: i32,
        loss_weight: f32,
    );
    fn g04_byte_ce_with_nll_dev_f32(
        logits: *const f32,
        targets_dev: *const i32,
        d_logits_out: *mut f32,
        nll_per_byte_out: *mut f32,
        rows: i32,
        loss_weight: f32,
    );
    fn g04_ice_toll_surprise_grad_f32(
        nll_per_byte: *const f32,
        b2_logits_dev: *const f32,
        w_starts_dev: *const i32,
        w_lens_dev: *const i32,
        seq_word_offs_dev: *const i32,
        d_b2_toll_out: *mut f32,
        n_seqs: i32,
        total_words: i32,
        toll_weight: f32,
    );
    fn g04_deice_shift_pred_y_fwd_f32(
        committed_y: *const f32,
        bos_y: *const f32,
        seq_phrase_offs_dev: *const i32,
        pred_y_out: *mut f32,
        n_seqs: i32,
        d3: i32,
    );
    fn g04_deice_unshift_pred_y_bwd_f32(
        d_pred_y: *const f32,
        seq_phrase_offs_dev: *const i32,
        d_committed_out: *mut f32,
        g_bos_y_accum: *mut f32,
        n_seqs: i32,
        d3: i32,
    );
}

pub fn async_loss_acc_reset() {
    #[cfg(feature = "cuda")]
    unsafe {
        g04_loss_acc_reset();
    }
}

pub fn async_loss_acc_read() -> f32 {
    #[cfg(feature = "cuda")]
    unsafe {
        g04_loss_acc_read()
    }
    #[cfg(not(feature = "cuda"))]
    {
        0.0
    }
}

pub(crate) fn len_head_ce_grad_dev(
    logits: &Buf,
    lens_dev: &Buf,
    rows: usize,
    cols: usize,
    grad_scale: f32,
) -> Buf {
    let mut d_logits = Buf::uninit(rows * cols);
    if rows == 0 || cols == 0 {
        return d_logits;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        g04_len_head_ce_grad_dev_f32(
            logits.as_ptr(),
            lens_dev.as_ptr() as *const i32,
            d_logits.as_mut_ptr(),
            rows as i32,
            cols as i32,
            grad_scale,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let targets: Vec<usize> = lens_dev
            .to_vec()
            .into_iter()
            .map(|f| ((f.to_bits() as i32 - 1).max(0) as usize).min(cols - 1))
            .collect();
        let (_, dl) = backend::cross_entropy(logits, &targets, rows, cols);
        d_logits = backend::axpy(&Buf::zeros(dl.len()), &dl, grad_scale);
    }
    d_logits
}

pub(crate) fn byte_ce_with_nll_dev(
    logits: &Buf,
    raw_byte_ids_dev: &Buf,
    raw_bytes_host: &[u8],
    rows: usize,
    sync_loss: bool,
    loss_weight: f32,
) -> (f32, Buf, Buf) {
    #[cfg(feature = "cuda")]
    unsafe {
        let _ = raw_bytes_host;
        let _ =
            g04_byte_ce_dev_f32 as unsafe extern "C" fn(*const f32, *const i32, *mut f32, i32, f32);
        let mut d_logits = Buf::uninit(rows * 256);
        let mut nll_per_byte = Buf::uninit(rows);
        if sync_loss {
            g04_loss_acc_reset();
        }
        g04_byte_ce_with_nll_dev_f32(
            logits.as_ptr(),
            raw_byte_ids_dev.as_ptr() as *const i32,
            d_logits.as_mut_ptr(),
            nll_per_byte.as_mut_ptr(),
            rows as i32,
            if sync_loss { 1.0 } else { loss_weight },
        );
        let loss = if sync_loss { g04_loss_acc_read() } else { 0.0 };
        (loss, d_logits, nll_per_byte)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (raw_byte_ids_dev, sync_loss, loss_weight);
        let targets: Vec<usize> = raw_bytes_host.iter().map(|&b| b as usize).collect();
        let (loss, d_logits) = backend::cross_entropy(logits, &targets, rows, 256);
        let lv = logits.to_vec();
        let mut nll = vec![0.0f32; rows];
        for r in 0..rows {
            let row = &lv[r * 256..(r + 1) * 256];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sm: f32 = row.iter().map(|&v| (v - mx).exp()).sum();
            nll[r] = mx + sm.max(1e-30).ln() - row[targets[r]];
        }
        (loss, d_logits, Buf::from_slice(&nll))
    }
}

#[allow(clippy::too_many_arguments)]
fn ice_toll_surprise_grad_dev(
    nll_per_byte_dev: &Buf,
    b2_logits_dev: &Buf,
    w_starts_dev: &Buf,
    w_lens_dev: &Buf,
    seq_word_offs_dev: &Buf,
    seq_word_offs_host: &[i32],
    total_words: usize,
    toll_weight: f32,
) -> Buf {
    let n_seqs = seq_word_offs_host.len().saturating_sub(1);
    let mut d_b2 = Buf::zeros(total_words);
    if n_seqs == 0 || total_words == 0 || toll_weight <= 0.0 {
        return d_b2;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        g04_ice_toll_surprise_grad_f32(
            nll_per_byte_dev.as_ptr(),
            b2_logits_dev.as_ptr(),
            w_starts_dev.as_ptr() as *const i32,
            w_lens_dev.as_ptr() as *const i32,
            seq_word_offs_dev.as_ptr() as *const i32,
            d_b2.as_mut_ptr(),
            n_seqs as i32,
            total_words as i32,
            toll_weight,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = seq_word_offs_dev;
        let nll = nll_per_byte_dev.to_vec();
        let b2v = b2_logits_dev.to_vec();
        let wst: Vec<usize> = w_starts_dev
            .to_vec()
            .into_iter()
            .map(|f| (f.to_bits() as i32).max(0) as usize)
            .collect();
        let wln: Vec<usize> = w_lens_dev
            .to_vec()
            .into_iter()
            .map(|f| (f.to_bits() as i32).max(0) as usize)
            .collect();
        let grad_scale = toll_weight / (total_words as f32);
        let mut out = vec![0.0f32; total_words];
        for b in 0..n_seqs {
            let w_st = seq_word_offs_host[b] as usize;
            let w_en = seq_word_offs_host[b + 1] as usize;
            if w_en <= w_st {
                continue;
            }
            let infos: Vec<f32> = (w_st..w_en)
                .map(|w| nll[wst[w]..(wst[w] + wln[w]).min(nll.len())].iter().sum())
                .collect();
            let inv_n = 1.0 / (infos.len() as f32);
            let mu: f32 = infos.iter().sum::<f32>() * inv_n;
            let var: f32 = (infos.iter().map(|x| x * x).sum::<f32>() * inv_n - mu * mu).max(0.0);
            let inv_std = 1.0 / (var.sqrt() + 0.35);
            for w in w_st..w_en {
                if w + 1 < w_en {
                    let next_info = infos[w + 1 - w_st];
                    let z = ((next_info - mu) * inv_std).clamp(-6.0, 6.0);
                    let target_cut = 1.0 / (1.0 + (-1.25 * z).exp());
                    let prob_raw = 1.0 / (1.0 + (-b2v[w].clamp(-15.0, 15.0)).exp());
                    out[w] = grad_scale * (prob_raw - target_cut);
                }
            }
        }
        d_b2 = Buf::from_slice(&out);
    }
    d_b2
}

pub(crate) fn slot_unpack_dev_fwd(
    parent_slots: &Buf,
    starts_dev: &Buf,
    lens_dev: &Buf,
    n_parents: usize,
    total_children: usize,
    max_slots: usize,
    child_dim: usize,
) -> Buf {
    let mut out = Buf::zeros(total_children * child_dim);
    if n_parents == 0 || total_children == 0 {
        return out;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        g04_deice_slot_unpack_dev_fwd_f32(
            parent_slots.as_ptr(),
            starts_dev.as_ptr() as *const i32,
            lens_dev.as_ptr() as *const i32,
            out.as_mut_ptr(),
            n_parents as i32,
            max_slots as i32,
            child_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let starts: Vec<i32> = starts_dev
            .to_vec()
            .into_iter()
            .map(|f| f.to_bits() as i32)
            .collect();
        let lens: Vec<i32> = lens_dev
            .to_vec()
            .into_iter()
            .map(|f| f.to_bits() as i32)
            .collect();
        out = slot_unpack_fwd(
            parent_slots,
            &starts,
            &lens,
            total_children,
            max_slots,
            child_dim,
        );
    }
    out
}

fn slot_unpack_dev_bwd(
    d_children: &Buf,
    starts_dev: &Buf,
    lens_dev: &Buf,
    n_parents: usize,
    max_slots: usize,
    child_dim: usize,
) -> Buf {
    let mut d_parent = Buf::zeros(n_parents * max_slots * child_dim);
    if n_parents == 0 {
        return d_parent;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        g04_deice_slot_unpack_dev_bwd_f32(
            d_children.as_ptr(),
            starts_dev.as_ptr() as *const i32,
            lens_dev.as_ptr() as *const i32,
            d_parent.as_mut_ptr(),
            n_parents as i32,
            max_slots as i32,
            child_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let starts: Vec<i32> = starts_dev
            .to_vec()
            .into_iter()
            .map(|f| f.to_bits() as i32)
            .collect();
        let lens: Vec<i32> = lens_dev
            .to_vec()
            .into_iter()
            .map(|f| f.to_bits() as i32)
            .collect();
        let dc = d_children.to_vec();
        let mut dp = vec![0.0f32; n_parents * max_slots * child_dim];
        for p in 0..n_parents {
            let st = starts[p] as usize;
            let ln = (lens[p] as usize).min(max_slots);
            for s in 0..ln {
                let src_o = (st + s) * child_dim;
                let dst_o = (p * max_slots + s) * child_dim;
                dp[dst_o..dst_o + child_dim].copy_from_slice(&dc[src_o..src_o + child_dim]);
            }
        }
        d_parent = Buf::from_slice(&dp);
    }
    d_parent
}

fn slot_unpack_fwd(
    parent_slots: &Buf,
    starts: &[i32],
    lens: &[i32],
    total_children: usize,
    max_slots: usize,
    child_dim: usize,
) -> Buf {
    let n_parents = starts.len();
    let mut out = Buf::zeros(total_children * child_dim);
    if n_parents == 0 || total_children == 0 {
        return out;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        g04_deice_slot_unpack_fwd_f32(
            parent_slots.as_ptr(),
            starts.as_ptr(),
            lens.as_ptr(),
            out.as_mut_ptr(),
            n_parents as i32,
            max_slots as i32,
            child_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let p_vec = parent_slots.to_vec();
        let mut c_vec = vec![0.0f32; total_children * child_dim];
        for p in 0..n_parents {
            let st = starts[p] as usize;
            let ln = (lens[p] as usize).min(max_slots);
            for s in 0..ln {
                let src_o = (p * max_slots + s) * child_dim;
                let dst_o = (st + s) * child_dim;
                c_vec[dst_o..dst_o + child_dim].copy_from_slice(&p_vec[src_o..src_o + child_dim]);
            }
        }
        out = Buf::from_slice(&c_vec);
    }
    out
}

pub fn whiteboard_readonly_lookup_fwd(wb: &WhiteboardBank, q: &Buf, rows: usize) -> Buf {
    whiteboard_batched_readonly_lookup_fwd(wb, q, None, rows)
}

pub fn whiteboard_batched_readonly_lookup_fwd(
    wb: &WhiteboardBank,
    q: &Buf,
    row_seq_ids: Option<(&Buf, &[i32])>,
    rows: usize,
) -> Buf {
    let attn_dim = wb.n_heads * wb.head_dim;
    let mut mem = Buf::zeros(rows * attn_dim);
    if rows == 0 {
        return mem;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        let seq_ptr = row_seq_ids
            .map(|(dev, _)| dev.as_ptr() as *const i32)
            .unwrap_or(std::ptr::null());
        g04_deice_wb_batched_readout_fwd_f32(
            wb.s_f32.as_ptr(),
            q.as_ptr(),
            seq_ptr,
            mem.as_mut_ptr(),
            rows as i32,
            wb.n_heads as i32,
            wb.head_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let s = wb.s_f32.to_vec();
        let qv = q.to_vec();
        let mut out = vec![0.0f32; rows * attn_dim];
        for r in 0..rows {
            let seq_id = row_seq_ids.map(|(_, h)| h[r] as usize).unwrap_or(0);
            for h in 0..wb.n_heads {
                let q_off = (r * wb.n_heads + h) * wb.head_dim;
                let mut sq = 0.0f32;
                for d in 0..wb.head_dim {
                    sq += qv[q_off + d] * qv[q_off + d];
                }
                let inv = 1.0 / (sq + 1e-6).sqrt();
                let s_off = (seq_id * wb.n_heads + h) * wb.head_dim * wb.head_dim;
                for v_i in 0..wb.head_dim {
                    let mut acc = 0.0f32;
                    for k_i in 0..wb.head_dim {
                        acc += s[s_off + v_i * wb.head_dim + k_i] * (qv[q_off + k_i] * inv);
                    }
                    out[q_off + v_i] = acc;
                }
            }
        }
        mem = Buf::from_slice(&out);
    }
    mem
}

pub fn whiteboard_readonly_lookup_bwd(
    wb: &WhiteboardBank,
    q: &Buf,
    d_mem: &Buf,
    rows: usize,
) -> Buf {
    whiteboard_batched_readonly_lookup_bwd(wb, q, d_mem, None, rows)
}

pub fn whiteboard_batched_readonly_lookup_bwd(
    wb: &WhiteboardBank,
    q: &Buf,
    d_mem: &Buf,
    row_seq_ids: Option<(&Buf, &[i32])>,
    rows: usize,
) -> Buf {
    let attn_dim = wb.n_heads * wb.head_dim;
    let mut dq = Buf::zeros(rows * attn_dim);
    if rows == 0 {
        return dq;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        let seq_ptr = row_seq_ids
            .map(|(dev, _)| dev.as_ptr() as *const i32)
            .unwrap_or(std::ptr::null());
        g04_deice_wb_batched_readout_bwd_f32(
            wb.s_f32.as_ptr(),
            q.as_ptr(),
            d_mem.as_ptr(),
            seq_ptr,
            dq.as_mut_ptr(),
            rows as i32,
            wb.n_heads as i32,
            wb.head_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let s = wb.s_f32.to_vec();
        let qv = q.to_vec();
        let dm = d_mem.to_vec();
        let mut out = vec![0.0f32; rows * attn_dim];
        for r in 0..rows {
            let seq_id = row_seq_ids.map(|(_, h)| h[r] as usize).unwrap_or(0);
            for h in 0..wb.n_heads {
                let off = (r * wb.n_heads + h) * wb.head_dim;
                let mut sq = 0.0f32;
                for d in 0..wb.head_dim {
                    sq += qv[off + d] * qv[off + d];
                }
                let inv = 1.0 / (sq + 1e-6).sqrt();
                let s_off = (seq_id * wb.n_heads + h) * wb.head_dim * wb.head_dim;
                let mut dq_hat = vec![0.0f32; wb.head_dim];
                let mut dot = 0.0f32;
                for k_i in 0..wb.head_dim {
                    let mut acc = 0.0f32;
                    for v_i in 0..wb.head_dim {
                        acc += s[s_off + v_i * wb.head_dim + k_i] * dm[off + v_i];
                    }
                    dq_hat[k_i] = acc;
                    dot += acc * (qv[off + k_i] * inv);
                }
                for d in 0..wb.head_dim {
                    out[off + d] = inv * (dq_hat[d] - (qv[off + d] * inv) * dot);
                }
            }
        }
        dq = Buf::from_slice(&out);
    }
    dq
}

pub(crate) fn causal_conv_seg_bf16_fwd(
    x: &Buf,
    dw_kernel: &Buf,
    byte_seq_ids: Option<(&Buf, &[i32])>,
    n_bytes: usize,
    dim: usize,
) -> Buf {
    let mut y = Buf::uninit(n_bytes * dim);
    if n_bytes == 0 {
        return y;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        let seq_ptr = byte_seq_ids
            .map(|(dev, _)| dev.as_ptr() as *const i32)
            .unwrap_or(std::ptr::null());
        g04_deice_causal_conv_seg_bf16_fwd(
            x.as_ptr(),
            dw_kernel.as_ptr(),
            seq_ptr,
            y.as_mut_ptr(),
            n_bytes as i32,
            dim as i32,
            MICRO_REFINE_K as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let xv = x.to_vec();
        let kw = dw_kernel.to_vec();
        let mut out = vec![0.0f32; n_bytes * dim];
        for t in 0..n_bytes {
            let my_seq = byte_seq_ids.map(|(_, h)| h[t]).unwrap_or(0);
            for d in 0..dim {
                let mut acc = 0.0f32;
                for lag in 0..MICRO_REFINE_K {
                    if t >= lag {
                        let tn = t - lag;
                        let tn_seq = byte_seq_ids.map(|(_, h)| h[tn]).unwrap_or(0);
                        if tn_seq == my_seq {
                            let tap = MICRO_REFINE_K - 1 - lag;
                            acc += xv[tn * dim + d] * kw[tap * dim + d];
                        }
                    }
                }
                out[t * dim + d] = acc;
            }
        }
        y = Buf::from_slice(&out);
    }
    y
}

fn causal_conv_seg_bf16_bwd(
    x: &Buf,
    dw_kernel: &Buf,
    dy: &Buf,
    byte_seq_ids: Option<(&Buf, &[i32])>,
    d_dw_kernel: &mut Buf,
    n_bytes: usize,
    dim: usize,
) -> Buf {
    let mut dx = Buf::uninit(n_bytes * dim);
    if n_bytes == 0 {
        return dx;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        let seq_ptr = byte_seq_ids
            .map(|(dev, _)| dev.as_ptr() as *const i32)
            .unwrap_or(std::ptr::null());
        g04_deice_causal_conv_seg_bf16_bwd(
            x.as_ptr(),
            dw_kernel.as_ptr(),
            dy.as_ptr(),
            seq_ptr,
            dx.as_mut_ptr(),
            d_dw_kernel.as_mut_ptr(),
            n_bytes as i32,
            dim as i32,
            MICRO_REFINE_K as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let xv = x.to_vec();
        let kw = dw_kernel.to_vec();
        let dyv = dy.to_vec();
        let mut dxv = vec![0.0f32; n_bytes * dim];
        let mut dkw = d_dw_kernel.to_vec();
        for t in 0..n_bytes {
            let my_seq = byte_seq_ids.map(|(_, h)| h[t]).unwrap_or(0);
            for d in 0..dim {
                let mut acc = 0.0f32;
                for lag in 0..MICRO_REFINE_K {
                    let tap = MICRO_REFINE_K - 1 - lag;
                    let tp = t + lag;
                    if tp < n_bytes {
                        let tp_seq = byte_seq_ids.map(|(_, h)| h[tp]).unwrap_or(0);
                        if tp_seq == my_seq {
                            acc += dyv[tp * dim + d] * kw[tap * dim + d];
                        }
                    }
                    if t >= lag {
                        let tn = t - lag;
                        let tn_seq = byte_seq_ids.map(|(_, h)| h[tn]).unwrap_or(0);
                        if tn_seq == my_seq {
                            dkw[tap * dim + d] += dyv[t * dim + d] * xv[tn * dim + d];
                        }
                    }
                }
                dxv[t * dim + d] = acc;
            }
        }
        *d_dw_kernel = Buf::from_slice(&dkw);
        dx = Buf::from_slice(&dxv);
    }
    dx
}

pub struct MicroRefineLayer {
    pub rms_w: Buf,
    pub g_rms_w: Buf,
    pub dw_conv: Buf,
    pub g_dw_conv: Buf,
    pub w_up: Buf,
    pub g_w_up: Buf,
    pub w_down: Buf,
    pub g_w_down: Buf,
    pub d1: usize,
}

impl MicroRefineLayer {
    pub fn new(d1: usize, rng: &mut Rng) -> Self {
        let mut kw = vec![0.0f32; MICRO_REFINE_K * d1];
        for d in 0..d1 {
            kw[(MICRO_REFINE_K - 1) * d1 + d] = 0.5;
        }
        let noise = rng.normal_buf(MICRO_REFINE_K * d1, 0.05).to_vec();
        for i in 0..kw.len() {
            kw[i] += noise[i];
        }
        Self {
            rms_w: Buf::from_slice(&vec![1.0; d1]),
            g_rms_w: Buf::zeros(d1),
            dw_conv: Buf::from_slice(&kw),
            g_dw_conv: Buf::zeros(MICRO_REFINE_K * d1),
            w_up: rng.normal_buf(4 * d1 * d1, (1.0 / (d1 as f32)).sqrt() * 0.5),
            g_w_up: Buf::zeros(4 * d1 * d1),
            w_down: rng.normal_buf(2 * d1 * d1, (1.0 / ((2 * d1) as f32)).sqrt() * 0.5),
            g_w_down: Buf::zeros(2 * d1 * d1),
            d1,
        }
    }

    pub fn param_count(&self) -> usize {
        self.d1 + MICRO_REFINE_K * self.d1 + 4 * self.d1 * self.d1 + 2 * self.d1 * self.d1
    }
}

pub struct DeIceTrainCache {
    pub n_phrases: usize,
    pub n_words: usize,
    pub n_bytes: usize,
    pub loss_weight: f32,
    pub seq_phrase_offs: Vec<i32>,
    pub seq_phrase_offs_dev: Buf,
    pub seq_word_offs: Vec<i32>,
    pub seq_word_offs_dev: Buf,
    pub word_seq_ids_all_dev: Buf,
    pub p_starts_dev: Buf,
    pub p_lens_dev: Buf,
    pub w_starts_dev: Buf,
    pub w_lens_dev: Buf,
    pub prev_byte_ids_dev: Buf,
    pub byte_seq_ids: Vec<i32>,
    pub byte_seq_ids_dev: Buf,
    pub word_seq_ids: Vec<i32>,
    pub word_seq_ids_dev: Buf,
    pub word_pred_phrase_ids: Vec<i32>,
    pub word_pred_phrase_ids_dev: Buf,
    pub predictor_y: Buf,
    pub y_norm: Buf,
    pub wb_s_snapshot: Option<WhiteboardBank>,
    pub prev_w_raw: Buf,
    pub word_ctx: Buf,
    pub q_wb: Buf,
    pub wb_mem: Buf,
    pub w_swa_mem: Buf,
    pub word_fused_norm: Buf,
    pub refine_step_inputs: Vec<Buf>,
    pub final_byte_h: Buf,
    pub final_byte_norm: Buf,
    pub d_byte_logits: Buf,
    pub nll_per_byte_dev: Buf,
    pub b2_logits_dev: Buf,
    pub d_wlen_scaled: Buf,
    pub d_blen_scaled: Buf,
    pub byte_logits_saved: Option<Buf>,
}

pub struct DeIcePyramidDecoder {
    pub d1: usize,
    pub d2: usize,
    pub d3: usize,
    pub attn_dim: usize,
    pub n_word_heads: usize,
    pub word_head_dim: usize,
    pub max_words: usize,
    pub max_bytes: usize,
    pub refine_steps: usize,
    pub bos_y: Buf,
    pub g_bos_y: Buf,
    pub rms_y: Buf,
    pub g_rms_y: Buf,
    pub w_split_p2w: Buf,
    pub g_w_split_p2w: Buf,
    pub w_p_len_head: Buf,
    pub g_w_p_len_head: Buf,
    // Intra-Phrase Causal Word-Chain Bridge (`P(w_k | z_p, w_{<k})`) + Word SwiGLU Refiner
    pub bos_w: Buf,
    pub g_bos_w: Buf,
    pub prev_w_conv_w: Buf,
    pub g_prev_w_conv_w: Buf,
    pub prev_w_conv_scale: Buf,
    pub g_prev_w_conv_scale: Buf,
    pub rms_prev_w: Buf,
    pub g_rms_prev_w: Buf,
    pub w_prev_w: Buf,
    pub g_w_prev_w: Buf,
    pub w_wb_q: Buf,
    pub g_w_wb_q: Buf,
    pub w_wb_o: Buf,
    pub g_w_wb_o: Buf,
    // O(1) W_word = 32 Local Softmax Word-SWA32 Cross-Attention (`Q` from `word_mid`, `K, V` from `prev_w_norm`)
    pub word_swa_rms: Buf,
    pub g_word_swa_rms: Buf,
    pub w_word_q: Buf,
    pub g_w_word_q: Buf,
    pub w_word_k: Buf,
    pub g_w_word_k: Buf,
    pub w_word_v: Buf,
    pub g_w_word_v: Buf,
    pub w_word_o: Buf,
    pub g_w_word_o: Buf,
    pub word_swa_log_tau: Buf,
    pub g_word_swa_log_tau: Buf,
    pub word_swa_alibi: Buf,
    pub g_word_swa_alibi: Buf,
    pub word_refine_rms: Buf,
    pub g_word_refine_rms: Buf,
    pub word_refine_up: Buf,
    pub g_word_refine_up: Buf,
    pub word_refine_down: Buf,
    pub g_word_refine_down: Buf,
    pub rms_w: Buf,
    pub g_rms_w: Buf,
    pub w_split_w2b: Buf,
    pub g_w_split_w2b: Buf,
    pub w_w_len_head: Buf,
    pub g_w_w_len_head: Buf,
    pub prev_byte_emb: Buf,
    pub g_prev_byte_emb: Buf,
    pub refine_layers: Vec<MicroRefineLayer>,
    pub rms_out: Buf,
    pub g_rms_out: Buf,
    pub w_byte_head: Buf,
    pub g_w_byte_head: Buf,
}

impl DeIcePyramidDecoder {
    pub fn new(cfg: &Galois04Config, rng: &mut Rng) -> Self {
        let d1 = cfg.d1_byte;
        let d2 = cfg.d2_word;
        let d3 = cfg.d3_phrase;
        let attn_dim = cfg.n_heads * cfg.head_dim;
        let word_head_dim = if d2 % 64 == 0 { 64 } else { 32 };
        let n_word_heads = d2 / word_head_dim;
        let mw = cfg.de_ice2_max_words;
        let mb = cfg.de_ice1_max_bytes;
        let refine_layers = (0..cfg.micro_refine_layers)
            .map(|_| MicroRefineLayer::new(d1, rng))
            .collect();
        let std_d2 = (1.0 / (d2 as f32)).sqrt();

        Self {
            d1,
            d2,
            d3,
            attn_dim,
            n_word_heads,
            word_head_dim,
            max_words: mw,
            max_bytes: mb,
            refine_steps: cfg.micro_refine_steps,
            bos_y: rng.normal_buf(d3, (1.0 / (d3 as f32)).sqrt() * 0.5),
            g_bos_y: Buf::zeros(d3),
            rms_y: Buf::from_slice(&vec![1.0; d3]),
            g_rms_y: Buf::zeros(d3),
            w_split_p2w: rng.normal_buf(mw * d2 * d3, (1.0 / (d3 as f32)).sqrt()),
            g_w_split_p2w: Buf::zeros(mw * d2 * d3),
            w_p_len_head: rng.normal_buf(mw * d3, (1.0 / (d3 as f32)).sqrt()),
            g_w_p_len_head: Buf::zeros(mw * d3),
            bos_w: rng.normal_buf(d2, (1.0 / (d2 as f32)).sqrt() * 0.5),
            g_bos_w: Buf::zeros(d2),
            prev_w_conv_w: rng.normal_buf(5 * d2, 0.15),
            g_prev_w_conv_w: Buf::zeros(5 * d2),
            prev_w_conv_scale: Buf::from_slice(&vec![0.25; d2]),
            g_prev_w_conv_scale: Buf::zeros(d2),
            rms_prev_w: Buf::from_slice(&vec![1.0; d2]),
            g_rms_prev_w: Buf::zeros(d2),
            w_prev_w: rng.normal_buf(d2 * d2, (1.0 / (d2 as f32)).sqrt() * 0.5),
            g_w_prev_w: Buf::zeros(d2 * d2),
            w_wb_q: rng.normal_buf(attn_dim * d2, std_d2),
            g_w_wb_q: Buf::zeros(attn_dim * d2),
            w_wb_o: rng.normal_buf(d2 * attn_dim, (1.0 / (attn_dim as f32)).sqrt() * 0.5),
            g_w_wb_o: Buf::zeros(d2 * attn_dim),
            word_swa_rms: Buf::from_slice(&vec![1.0; d2]),
            g_word_swa_rms: Buf::zeros(d2),
            w_word_q: rng.normal_buf(d2 * d2, std_d2),
            g_w_word_q: Buf::zeros(d2 * d2),
            w_word_k: rng.normal_buf(d2 * d2, std_d2),
            g_w_word_k: Buf::zeros(d2 * d2),
            w_word_v: rng.normal_buf(d2 * d2, std_d2),
            g_w_word_v: Buf::zeros(d2 * d2),
            w_word_o: rng.normal_buf(d2 * d2, std_d2 * 0.5),
            g_w_word_o: Buf::zeros(d2 * d2),
            word_swa_log_tau: Buf::from_slice(&vec![2.0; n_word_heads]),
            g_word_swa_log_tau: Buf::zeros(n_word_heads),
            word_swa_alibi: make_alibi_raw_init(n_word_heads),
            g_word_swa_alibi: Buf::zeros(n_word_heads),
            word_refine_rms: Buf::from_slice(&vec![1.0; d2]),
            g_word_refine_rms: Buf::zeros(d2),
            word_refine_up: rng.normal_buf(4 * d2 * d2, (1.0 / (d2 as f32)).sqrt() * 0.5),
            g_word_refine_up: Buf::zeros(4 * d2 * d2),
            word_refine_down: rng.normal_buf(2 * d2 * d2, (1.0 / ((2 * d2) as f32)).sqrt() * 0.5),
            g_word_refine_down: Buf::zeros(2 * d2 * d2),
            rms_w: Buf::from_slice(&vec![1.0; d2]),
            g_rms_w: Buf::zeros(d2),
            w_split_w2b: rng.normal_buf(mb * d1 * d2, (1.0 / (d2 as f32)).sqrt()),
            g_w_split_w2b: Buf::zeros(mb * d1 * d2),
            w_w_len_head: rng.normal_buf(mb * d2, (1.0 / (d2 as f32)).sqrt()),
            g_w_w_len_head: Buf::zeros(mb * d2),
            prev_byte_emb: rng.normal_buf(PREV_BYTE_VOCAB * d1, 0.04),
            g_prev_byte_emb: Buf::zeros(PREV_BYTE_VOCAB * d1),
            refine_layers,
            rms_out: Buf::from_slice(&vec![1.0; d1]),
            g_rms_out: Buf::zeros(d1),
            w_byte_head: rng.normal_buf(256 * d1, (1.0 / (d1 as f32)).sqrt()),
            g_w_byte_head: Buf::zeros(256 * d1),
        }
    }

    /// Total BF16 (`2 B/param`) footprint of `prev_byte_emb` + `T = 2` Causal Micro-Refine layers (`< 32 MiB` RTX 5060 Ti L2 cache).
    pub fn micro_refine_weight_bytes(&self) -> usize {
        let refine_params: usize = self.refine_layers.iter().map(|l| l.param_count()).sum();
        (PREV_BYTE_VOCAB * self.d1 + refine_params) * 2
    }

    /// Shifts `committed_y` right by 1 phrase within every sequence `b`:
    /// - Target phrase `p_st` (first phrase of seq `b`) is predicted from learned `self.bos_y` (`S_{-1} = 0`).
    /// - Target phrase `p in (p_st + 1)..p_en` is predicted from `committed_y[p - 1]` (`S_{p - 1}`).
    pub fn build_causal_predictor_y(
        &self,
        committed_y: &Buf,
        seq_phrase_offs: &[i32],
        np: usize,
    ) -> Buf {
        let mut pred_y = Buf::zeros(np * self.d3);
        let n_seqs = seq_phrase_offs.len().saturating_sub(1);
        for b in 0..n_seqs {
            let p_st = seq_phrase_offs[b] as usize;
            let p_en = seq_phrase_offs[b + 1] as usize;
            if p_en > p_st {
                pred_y.copy_range_from(p_st * self.d3, &self.bos_y, 0, self.d3);
                if p_en > p_st + 1 {
                    let rem = p_en - p_st - 1;
                    pred_y.copy_range_from(
                        (p_st + 1) * self.d3,
                        committed_y,
                        p_st * self.d3,
                        rem * self.d3,
                    );
                }
            }
        }
        pred_y
    }

    pub(crate) fn build_causal_predictor_y_dev(
        &self,
        committed_y: &Buf,
        seq_phrase_offs_dev: &Buf,
        seq_phrase_offs: &[i32],
        np: usize,
    ) -> Buf {
        let n_seqs = seq_phrase_offs.len().saturating_sub(1);
        if np == 0 || n_seqs == 0 {
            return Buf::zeros(np * self.d3);
        }
        #[cfg(feature = "cuda")]
        unsafe {
            let mut pred_y = Buf::uninit(np * self.d3);
            g04_deice_shift_pred_y_fwd_f32(
                committed_y.as_ptr(),
                self.bos_y.as_ptr(),
                seq_phrase_offs_dev.as_ptr() as *const i32,
                pred_y.as_mut_ptr(),
                n_seqs as i32,
                self.d3 as i32,
            );
            pred_y
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = seq_phrase_offs_dev;
            self.build_causal_predictor_y(committed_y, seq_phrase_offs, np)
        }
    }

    /// Routes `d_predictor_y` back into `self.g_bos_y` (from `p_st`) and `d_committed_y[p_st..(p_en - 1)]` (from `(p_st + 1)..p_en`).
    fn unshift_d_predictor_y(
        &mut self,
        d_pred_y: &Buf,
        seq_phrase_offs_dev: &Buf,
        seq_phrase_offs: &[i32],
        np: usize,
    ) -> Buf {
        let n_seqs = seq_phrase_offs.len().saturating_sub(1);
        if np == 0 || n_seqs == 0 {
            return Buf::zeros(np * self.d3);
        }
        #[cfg(feature = "cuda")]
        unsafe {
            let mut d_committed = Buf::uninit(np * self.d3);
            g04_deice_unshift_pred_y_bwd_f32(
                d_pred_y.as_ptr(),
                seq_phrase_offs_dev.as_ptr() as *const i32,
                d_committed.as_mut_ptr(),
                self.g_bos_y.as_mut_ptr(),
                n_seqs as i32,
                self.d3 as i32,
            );
            d_committed
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = seq_phrase_offs_dev;
            let mut d_committed = Buf::zeros(np * self.d3);
            let mut bos_tmp = Buf::zeros(self.d3);
            for b in 0..n_seqs {
                let p_st = seq_phrase_offs[b] as usize;
                let p_en = seq_phrase_offs[b + 1] as usize;
                if p_en > p_st {
                    bos_tmp.copy_range_from(0, d_pred_y, p_st * self.d3, self.d3);
                    self.g_bos_y = backend::axpy(&self.g_bos_y, &bos_tmp, 1.0);
                    if p_en > p_st + 1 {
                        let rem = p_en - p_st - 1;
                        d_committed.copy_range_from(
                            p_st * self.d3,
                            d_pred_y,
                            (p_st + 1) * self.d3,
                            rem * self.d3,
                        );
                    }
                }
            }
            d_committed
        }
    }

    pub(crate) fn build_causal_prev_word_h_dev(
        &self,
        word_h: &Buf,
        seq_word_offs_dev: &Buf,
        seq_word_offs: &[i32],
        nw: usize,
    ) -> Buf {
        let n_seqs = seq_word_offs.len().saturating_sub(1);
        if nw == 0 || n_seqs == 0 {
            return Buf::zeros(nw * self.d2);
        }
        #[cfg(feature = "cuda")]
        unsafe {
            let mut prev_w = Buf::uninit(nw * self.d2);
            g04_deice_shift_pred_y_fwd_f32(
                word_h.as_ptr(),
                self.bos_w.as_ptr(),
                seq_word_offs_dev.as_ptr() as *const i32,
                prev_w.as_mut_ptr(),
                n_seqs as i32,
                self.d2 as i32,
            );
            prev_w
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = seq_word_offs_dev;
            let mut prev_w = Buf::zeros(nw * self.d2);
            for b in 0..n_seqs {
                let w_st = seq_word_offs[b] as usize;
                let w_en = seq_word_offs[b + 1] as usize;
                if w_en > w_st {
                    prev_w.copy_range_from(w_st * self.d2, &self.bos_w, 0, self.d2);
                    if w_en > w_st + 1 {
                        let rem = w_en - w_st - 1;
                        prev_w.copy_range_from(
                            (w_st + 1) * self.d2,
                            word_h,
                            w_st * self.d2,
                            rem * self.d2,
                        );
                    }
                }
            }
            prev_w
        }
    }

    fn unshift_d_prev_word_h(
        &mut self,
        d_prev_w: &Buf,
        seq_word_offs_dev: &Buf,
        seq_word_offs: &[i32],
        nw: usize,
    ) -> Buf {
        let n_seqs = seq_word_offs.len().saturating_sub(1);
        if nw == 0 || n_seqs == 0 {
            return Buf::zeros(nw * self.d2);
        }
        #[cfg(feature = "cuda")]
        unsafe {
            let mut d_word_h = Buf::uninit(nw * self.d2);
            g04_deice_unshift_pred_y_bwd_f32(
                d_prev_w.as_ptr(),
                seq_word_offs_dev.as_ptr() as *const i32,
                d_word_h.as_mut_ptr(),
                self.g_bos_w.as_mut_ptr(),
                n_seqs as i32,
                self.d2 as i32,
            );
            d_word_h
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = seq_word_offs_dev;
            let mut d_word_h = Buf::zeros(nw * self.d2);
            let mut bos_tmp = Buf::zeros(self.d2);
            for b in 0..n_seqs {
                let w_st = seq_word_offs[b] as usize;
                let w_en = seq_word_offs[b + 1] as usize;
                if w_en > w_st {
                    bos_tmp.copy_range_from(0, d_prev_w, w_st * self.d2, self.d2);
                    self.g_bos_w = backend::axpy(&self.g_bos_w, &bos_tmp, 1.0);
                    if w_en > w_st + 1 {
                        let rem = w_en - w_st - 1;
                        d_word_h.copy_range_from(
                            w_st * self.d2,
                            d_prev_w,
                            (w_st + 1) * self.d2,
                            rem * self.d2,
                        );
                    }
                }
            }
            d_word_h
        }
    }

    pub fn forward_train(
        &self,
        committed_y: &Buf,
        wb_src: DeIceWbSource<'_>,
        tape: &IceHierarchyTape,
    ) -> (f32, DeIceTrainCache) {
        self.forward_train_with_sync(committed_y, wb_src, tape, false, true, 1.0)
    }

    pub fn forward_train_inner(
        &self,
        committed_y: &Buf,
        wb_src: DeIceWbSource<'_>,
        tape: &IceHierarchyTape,
        save_logits: bool,
    ) -> (f32, DeIceTrainCache) {
        self.forward_train_with_sync(committed_y, wb_src, tape, save_logits, true, 1.0)
    }

    pub fn forward_train_with_sync(
        &self,
        committed_y: &Buf,
        wb_src: DeIceWbSource<'_>,
        tape: &IceHierarchyTape,
        save_logits: bool,
        sync_loss: bool,
        loss_weight: f32,
    ) -> (f32, DeIceTrainCache) {
        super::blueprint::de_ice_pyramid_forward(
            self,
            committed_y,
            wb_src,
            tape,
            save_logits,
            sync_loss,
            loss_weight,
        )
    }

    /// Returns `(d_committed_y [np, d3], d_tape_word_h [nw, d2], d_b2_toll [nw])`.
    pub fn backward_train(
        &mut self,
        wb_src: DeIceWbSource<'_>,
        cache: &DeIceTrainCache,
    ) -> (Buf, Buf, Buf) {
        let np = cache.n_phrases;
        let nw = cache.n_words;
        let nb = cache.n_bytes;

        let d_final_norm = backend::linear_backward(
            &cache.d_byte_logits,
            &cache.final_byte_norm,
            &self.w_byte_head,
            &mut self.g_w_byte_head,
            nb,
            self.d1,
            256,
        );

        let mut d_byte_h = backend::rmsnorm_backward(
            &cache.final_byte_h,
            &self.rms_out,
            &d_final_norm,
            &mut self.g_rms_out,
            nb,
            self.d1,
            1e-5,
        );

        let byte_seq_arg = if !cache.byte_seq_ids.is_empty() {
            Some((&cache.byte_seq_ids_dev, cache.byte_seq_ids.as_slice()))
        } else {
            None
        };

        let n_lyrs = self.refine_layers.len();
        for sub_idx in (0..cache.refine_step_inputs.len()).rev() {
            let l_idx = sub_idx % n_lyrs;
            let lyr = &mut self.refine_layers[l_idx];
            let x_in = &cache.refine_step_inputs[sub_idx];
            let x_n = backend::rmsnorm(x_in, &lyr.rms_w, nb, self.d1, 1e-5);
            let conv_y = causal_conv_seg_bf16_fwd(&x_n, &lyr.dw_conv, byte_seq_arg, nb, self.d1);
            let ab = backend::linear(&conv_y, &lyr.w_up, nb, self.d1, 4 * self.d1);

            let act = backend::swiglu(&ab, nb, 2 * self.d1);
            let d_act = backend::linear_backward(
                &d_byte_h,
                &act,
                &lyr.w_down,
                &mut lyr.g_w_down,
                nb,
                2 * self.d1,
                self.d1,
            );
            let d_ab = backend::swiglu_backward(&ab, &d_act, nb, 2 * self.d1);
            let d_conv_y = backend::linear_backward(
                &d_ab,
                &conv_y,
                &lyr.w_up,
                &mut lyr.g_w_up,
                nb,
                self.d1,
                4 * self.d1,
            );
            let d_xn = causal_conv_seg_bf16_bwd(
                &x_n,
                &lyr.dw_conv,
                &d_conv_y,
                byte_seq_arg,
                &mut lyr.g_dw_conv,
                nb,
                self.d1,
            );
            let dx_res = backend::rmsnorm_backward(
                x_in,
                &lyr.rms_w,
                &d_xn,
                &mut lyr.g_rms_w,
                nb,
                self.d1,
                1e-5,
            );
            d_byte_h = backend::axpy(&d_byte_h, &dx_res, 1.0);
        }

        // Backward through Causal Local Byte Conditioning (`byte_h_0 = slot_byte_h + prev_byte_emb[prev_toks]`)
        embed_dev_i32_bwd(
            &d_byte_h,
            &cache.prev_byte_ids_dev,
            &[],
            &mut self.g_prev_byte_emb,
            nb,
            self.d1,
        );

        // Backward through De-ICE 1
        let d_w2b_slots = slot_unpack_dev_bwd(
            &d_byte_h,
            &cache.w_starts_dev,
            &cache.w_lens_dev,
            nw,
            self.max_bytes,
            self.d1,
        );
        let d_wf_norm_split = backend::linear_backward(
            &d_w2b_slots,
            &cache.word_fused_norm,
            &self.w_split_w2b,
            &mut self.g_w_split_w2b,
            nw,
            self.d2,
            self.max_bytes * self.d1,
        );
        let d_wf_norm_len = backend::linear_backward(
            &cache.d_blen_scaled,
            &cache.word_fused_norm,
            &self.w_w_len_head,
            &mut self.g_w_w_len_head,
            nw,
            self.d2,
            self.max_bytes,
        );
        let d_wf_norm = backend::axpy(&d_wf_norm_split, &d_wf_norm_len, 1.0);

        let word_conv_ids = if cache.word_seq_ids_all_dev.len() > 0 {
            Some(&cache.word_seq_ids_all_dev)
        } else {
            None
        };
        let prev_w_ctx = seg_conv5_opt_fwd(
            &cache.prev_w_raw,
            &self.prev_w_conv_w,
            &self.prev_w_conv_scale,
            word_conv_ids,
            &cache.seq_word_offs,
            nw,
            self.d2,
        );
        let prev_w_norm = backend::rmsnorm(&prev_w_ctx, &self.rms_prev_w, nw, self.d2, 1e-5);

        let wb_inj = backend::linear(&cache.wb_mem, &self.w_wb_o, nw, self.attn_dim, self.d2);
        let word_mid = backend::axpy(&cache.word_ctx, &wb_inj, 1.0);
        let w_swa_q_in = backend::rmsnorm(&word_mid, &self.word_swa_rms, nw, self.d2, 1e-5);
        let w_swa_inj = backend::linear(&cache.w_swa_mem, &self.w_word_o, nw, self.d2, self.d2);
        let word_post_swa = backend::axpy(&word_mid, &w_swa_inj, 1.0);

        let w_ref_n = backend::rmsnorm(&word_post_swa, &self.word_refine_rms, nw, self.d2, 1e-5);
        let word_ref_ab = backend::linear(&w_ref_n, &self.word_refine_up, nw, self.d2, 4 * self.d2);
        let w_ref_act = backend::swiglu(&word_ref_ab, nw, 2 * self.d2);
        let w_ref_delta =
            backend::linear(&w_ref_act, &self.word_refine_down, nw, 2 * self.d2, self.d2);
        let word_fused = backend::axpy(&word_post_swa, &w_ref_delta, 1.0);
        let d_word_fused = backend::rmsnorm_backward(
            &word_fused,
            &self.rms_w,
            &d_wf_norm,
            &mut self.g_rms_w,
            nw,
            self.d2,
            1e-5,
        );

        let d_w_ref_act = backend::linear_backward(
            &d_word_fused,
            &w_ref_act,
            &self.word_refine_down,
            &mut self.g_word_refine_down,
            nw,
            2 * self.d2,
            self.d2,
        );
        let d_w_ref_ab = backend::swiglu_backward(&word_ref_ab, &d_w_ref_act, nw, 2 * self.d2);
        let d_w_ref_n = backend::linear_backward(
            &d_w_ref_ab,
            &w_ref_n,
            &self.word_refine_up,
            &mut self.g_word_refine_up,
            nw,
            self.d2,
            4 * self.d2,
        );
        let d_w_post_ref = backend::rmsnorm_backward(
            &word_post_swa,
            &self.word_refine_rms,
            &d_w_ref_n,
            &mut self.g_word_refine_rms,
            nw,
            self.d2,
            1e-5,
        );
        let d_word_post_swa = backend::axpy(&d_word_fused, &d_w_post_ref, 1.0);

        // Backward through O(1) Word-SWA32 Cross-Attention
        let d_w_swa_mem = backend::linear_backward(
            &d_word_post_swa,
            &cache.w_swa_mem,
            &self.w_word_o,
            &mut self.g_w_word_o,
            nw,
            self.d2,
            self.d2,
        );
        let wq = backend::linear(&w_swa_q_in, &self.w_word_q, nw, self.d2, self.d2);
        let wk = backend::linear(&prev_w_norm, &self.w_word_k, nw, self.d2, self.d2);
        let wv = backend::linear(&prev_w_norm, &self.w_word_v, nw, self.d2, self.d2);
        let mut d_wq = Buf::zeros(nw * self.d2);
        let mut d_wk = Buf::zeros(nw * self.d2);
        let mut d_wv = Buf::zeros(nw * self.d2);
        swa32_varlen_bwd_into(
            &wq,
            &wk,
            &wv,
            &self.word_swa_log_tau,
            &self.word_swa_alibi,
            None,
            &d_w_swa_mem,
            word_conv_ids,
            &mut d_wq,
            &mut d_wk,
            &mut d_wv,
            &mut self.g_word_swa_log_tau,
            &mut self.g_word_swa_alibi,
            None,
            nw,
            self.n_word_heads,
            self.word_head_dim,
            false,
        );
        let d_w_swa_q_in = backend::linear_backward(
            &d_wq,
            &w_swa_q_in,
            &self.w_word_q,
            &mut self.g_w_word_q,
            nw,
            self.d2,
            self.d2,
        );
        let d_word_mid_swa = backend::rmsnorm_backward(
            &word_mid,
            &self.word_swa_rms,
            &d_w_swa_q_in,
            &mut self.g_word_swa_rms,
            nw,
            self.d2,
            1e-5,
        );
        let d_word_mid = backend::axpy(&d_word_post_swa, &d_word_mid_swa, 1.0);
        let d_prev_n_k = backend::linear_backward(
            &d_wk,
            &prev_w_norm,
            &self.w_word_k,
            &mut self.g_w_word_k,
            nw,
            self.d2,
            self.d2,
        );
        let d_prev_n_v = backend::linear_backward(
            &d_wv,
            &prev_w_norm,
            &self.w_word_v,
            &mut self.g_w_word_v,
            nw,
            self.d2,
            self.d2,
        );
        let d_prev_n_swa = backend::axpy(&d_prev_n_k, &d_prev_n_v, 1.0);

        // Backward through Causal Step-Indexed Whiteboard + Phrase-SWA32 injection
        let d_wb_mem = backend::linear_backward(
            &d_word_mid,
            &cache.wb_mem,
            &self.w_wb_o,
            &mut self.g_w_wb_o,
            nw,
            self.attn_dim,
            self.d2,
        );
        let d_q_wb = match wb_src {
            DeIceWbSource::CausalTape(ct) => causal_step_readout_bwd(
                &ct,
                &cache.q_wb,
                &d_wb_mem,
                &cache.word_pred_phrase_ids_dev,
                &cache.word_pred_phrase_ids,
                nw,
            ),
            DeIceWbSource::StaticBank(_) => {
                let snap = cache
                    .wb_s_snapshot
                    .as_ref()
                    .expect("StaticBank snapshot missing");
                let wb_seq_arg = if cache.word_seq_ids_dev.len() > 0 {
                    Some((&cache.word_seq_ids_dev, cache.word_seq_ids.as_slice()))
                } else {
                    None
                };
                whiteboard_batched_readonly_lookup_bwd(snap, &cache.q_wb, &d_wb_mem, wb_seq_arg, nw)
            }
        };
        let d_word_from_q = backend::linear_backward(
            &d_q_wb,
            &cache.word_ctx,
            &self.w_wb_q,
            &mut self.g_w_wb_q,
            nw,
            self.d2,
            self.attn_dim,
        );
        let d_word_ctx = backend::axpy(&d_word_mid, &d_word_from_q, 1.0);

        // Branch 1: Backward through Causal Word-Chain Bridge + Word-SWA32 -> direct supervision `d_tape_word_h` into `ICE 2`!
        let d_prev_n_inj = backend::linear_backward(
            &d_word_ctx,
            &prev_w_norm,
            &self.w_prev_w,
            &mut self.g_w_prev_w,
            nw,
            self.d2,
            self.d2,
        );
        let d_prev_w_norm = backend::axpy(&d_prev_n_inj, &d_prev_n_swa, 1.0);
        let d_prev_w_ctx = backend::rmsnorm_backward(
            &prev_w_ctx,
            &self.rms_prev_w,
            &d_prev_w_norm,
            &mut self.g_rms_prev_w,
            nw,
            self.d2,
            1e-5,
        );
        let d_prev_w_raw = seg_conv5_opt_bwd(
            &cache.prev_w_raw,
            &self.prev_w_conv_w,
            &self.prev_w_conv_scale,
            &d_prev_w_ctx,
            &cache.seq_word_offs_dev,
            &cache.seq_word_offs,
            &mut self.g_prev_w_conv_w,
            &mut self.g_prev_w_conv_scale,
            nw,
            self.d2,
        );
        let d_tape_word_h = self.unshift_d_prev_word_h(
            &d_prev_w_raw,
            &cache.seq_word_offs_dev,
            &cache.seq_word_offs,
            nw,
        );

        // Branch 2: Backward through De-ICE 2 -> predictor_y -> unshift into (g_bos_y, d_committed_y)
        let d_p2w_slots = slot_unpack_dev_bwd(
            &d_word_ctx,
            &cache.p_starts_dev,
            &cache.p_lens_dev,
            np,
            self.max_words,
            self.d2,
        );
        let d_ynorm_split = backend::linear_backward(
            &d_p2w_slots,
            &cache.y_norm,
            &self.w_split_p2w,
            &mut self.g_w_split_p2w,
            np,
            self.d3,
            self.max_words * self.d2,
        );
        let d_ynorm_len = backend::linear_backward(
            &cache.d_wlen_scaled,
            &cache.y_norm,
            &self.w_p_len_head,
            &mut self.g_w_p_len_head,
            np,
            self.d3,
            self.max_words,
        );
        let d_ynorm = backend::axpy(&d_ynorm_split, &d_ynorm_len, 1.0);

        let d_pred_y = backend::rmsnorm_backward(
            &cache.predictor_y,
            &self.rms_y,
            &d_ynorm,
            &mut self.g_rms_y,
            np,
            self.d3,
            1e-5,
        );
        let d_committed_y = self.unshift_d_predictor_y(
            &d_pred_y,
            &cache.seq_phrase_offs_dev,
            &cache.seq_phrase_offs,
            np,
        );
        let d_b2_toll = ice_toll_surprise_grad_dev(
            &cache.nll_per_byte_dev,
            &cache.b2_logits_dev,
            &cache.w_starts_dev,
            &cache.w_lens_dev,
            &cache.seq_word_offs_dev,
            &cache.seq_word_offs,
            nw,
            0.04 * cache.loss_weight,
        );
        (d_committed_y, d_tape_word_h, d_b2_toll)
    }

    /// True 1-Phrase Autoregressive Chain-Rule Decode (`O(1)` `<= 22`-word FIR ring buffer):
    /// Fires Trunk 0 times (using single predictor `y_single` + causal Whiteboard `S_p`), while
    /// stepping word-by-word (`De-ICE 2` Causal Word-Chain Bridge) and byte-by-byte (`De-ICE 1` L2 Micro-Refine).
    pub fn decode_next_phrase_with_logits(
        &self,
        ice: &HierarchicalIceEncoder,
        y_single: &Buf,
        wb_src: DeIceWbSource<'_>,
        pred_phrase_idx: i32,
        prefix_ctx: Option<(&[u8], &[WordSpan])>,
    ) -> (Vec<f32>, Vec<u8>) {
        let (logits, out_bytes, _) =
            self.decode_next_phrase_inner(ice, y_single, wb_src, pred_phrase_idx, prefix_ctx);
        (logits, out_bytes)
    }

    fn decode_next_phrase_inner(
        &self,
        ice: &HierarchicalIceEncoder,
        y_single: &Buf,
        wb_src: DeIceWbSource<'_>,
        pred_phrase_idx: i32,
        prefix_ctx: Option<(&[u8], &[WordSpan])>,
    ) -> (Vec<f32>, Vec<u8>, Vec<WordSpan>) {
        let mut ring_bytes: Vec<u8> = Vec::new();
        let mut ring_spans: Vec<WordSpan> = Vec::new();
        let mut at_seq_bos = true;
        if let Some((p_bytes, p_spans)) = prefix_ctx {
            if !p_spans.is_empty() {
                let keep_from = p_spans.len().saturating_sub(O1_WORD_RING_CAP);
                at_seq_bos = keep_from == 0;
                let base_b = p_spans[keep_from].byte_start;
                let end_b = p_spans
                    .last()
                    .map(|s| s.byte_start + s.byte_len)
                    .unwrap_or(base_b);
                if end_b >= base_b && end_b <= p_bytes.len() {
                    ring_bytes.extend_from_slice(&p_bytes[base_b..end_b]);
                    for s in &p_spans[keep_from..] {
                        ring_spans.push(WordSpan {
                            byte_start: s.byte_start - base_b,
                            byte_len: s.byte_len,
                        });
                    }
                }
            }
        }
        let init_prev_byte = ring_bytes
            .last()
            .map(|&b| b as usize)
            .unwrap_or(PREV_BYTE_BOS);

        let y_norm = backend::rmsnorm(y_single, &self.rms_y, 1, self.d3, 1e-5);
        let wlen_logits =
            backend::linear(&y_norm, &self.w_p_len_head, 1, self.d3, self.max_words).to_vec();
        let mut best_wc = 0usize;
        let mut best_wv = f32::NEG_INFINITY;
        for (c, &v) in wlen_logits.iter().enumerate() {
            if v > best_wv {
                best_wv = v;
                best_wc = c;
            }
        }
        let nw_u = best_wc + 1;
        let p2w_slots = backend::linear(
            &y_norm,
            &self.w_split_p2w,
            1,
            self.d3,
            self.max_words * self.d2,
        );
        let word_raw = slot_unpack_fwd(
            &p2w_slots,
            &[0],
            &[nw_u as i32],
            nw_u,
            self.max_words,
            self.d2,
        );

        let mut phrase_slot_bytes: Vec<f32> = Vec::with_capacity(nw_u * 6 * self.d1);
        let mut prev_toks: Vec<usize> = Vec::with_capacity(nw_u * 6);
        let mut out_bytes: Vec<u8> = Vec::with_capacity(nw_u * 6);
        let mut out_spans_local: Vec<WordSpan> = Vec::with_capacity(nw_u);
        let mut logits: Vec<f32> = Vec::new();

        for w_local in 0..nw_u {
            let n_hist = ring_spans.len();
            let (prev_seq_buf, n_tot) = if at_seq_bos {
                let mut buf = Buf::uninit((n_hist + 1) * self.d2);
                buf.copy_range_from(0, &self.bos_w, 0, self.d2);
                if n_hist > 0 {
                    let hist_wh = ice.encode_words_with_spans(&ring_bytes, &ring_spans);
                    buf.copy_range_from(self.d2, &hist_wh, 0, n_hist * self.d2);
                }
                (buf, n_hist + 1)
            } else {
                let hist_wh = ice.encode_words_with_spans(&ring_bytes, &ring_spans);
                (hist_wh, n_hist)
            };
            let prev_offs = [0i32, n_tot as i32];
            let prev_ctx_all = seg_conv5_opt_fwd(
                &prev_seq_buf,
                &self.prev_w_conv_w,
                &self.prev_w_conv_scale,
                None,
                &prev_offs,
                n_tot,
                self.d2,
            );
            let prev_n_all =
                backend::rmsnorm(&prev_ctx_all, &self.rms_prev_w, n_tot, self.d2, 1e-5);
            let mut prev_n_one = Buf::uninit(self.d2);
            prev_n_one.copy_range_from(0, &prev_n_all, (n_tot - 1) * self.d2, self.d2);
            let prev_w_inj = backend::linear(&prev_n_one, &self.w_prev_w, 1, self.d2, self.d2);

            let mut word_raw_one = Buf::uninit(self.d2);
            word_raw_one.copy_range_from(0, &word_raw, w_local * self.d2, self.d2);
            let word_ctx_one = backend::axpy(&word_raw_one, &prev_w_inj, 1.0);

            let q_wb_one = backend::linear(&word_ctx_one, &self.w_wb_q, 1, self.d2, self.attn_dim);
            let wb_mem_one = match wb_src {
                DeIceWbSource::CausalTape(ct) => {
                    let qids = [pred_phrase_idx];
                    let qids_dev = i32_slice_to_buf(&qids);
                    causal_step_readout_fwd(&ct, &q_wb_one, &qids_dev, &qids, 1)
                }
                DeIceWbSource::StaticBank(wb) => whiteboard_readonly_lookup_fwd(wb, &q_wb_one, 1),
            };
            let wb_inj_one = backend::linear(&wb_mem_one, &self.w_wb_o, 1, self.attn_dim, self.d2);
            let word_mid_one = backend::axpy(&word_ctx_one, &wb_inj_one, 1.0);

            let win_st = n_tot.saturating_sub(SWA_WIN);
            let win_len = n_tot - win_st;
            let mut prev_n_win = Buf::uninit(win_len * self.d2);
            prev_n_win.copy_range_from(0, &prev_n_all, win_st * self.d2, win_len * self.d2);
            let wk_win = backend::linear(&prev_n_win, &self.w_word_k, win_len, self.d2, self.d2);
            let wv_win = backend::linear(&prev_n_win, &self.w_word_v, win_len, self.d2, self.d2);
            let w_swa_q_in = backend::rmsnorm(&word_mid_one, &self.word_swa_rms, 1, self.d2, 1e-5);
            let wq_one = backend::linear(&w_swa_q_in, &self.w_word_q, 1, self.d2, self.d2);
            let swa_qid = [(win_len - 1) as i32];
            let swa_qid_dev = i32_slice_to_buf(&swa_qid);
            let mut w_swa_mem_one = Buf::zeros(self.d2);
            swa32_indexed_readout_fwd_into(
                &wk_win,
                &wv_win,
                &self.word_swa_log_tau,
                &self.word_swa_alibi,
                None,
                None,
                &wq_one,
                &swa_qid_dev,
                &swa_qid,
                &mut w_swa_mem_one,
                win_len,
                1,
                self.n_word_heads,
                self.word_head_dim,
                false,
            );
            let w_swa_inj_one =
                backend::linear(&w_swa_mem_one, &self.w_word_o, 1, self.d2, self.d2);
            let word_post_swa_one = backend::axpy(&word_mid_one, &w_swa_inj_one, 1.0);

            let w_ref_n =
                backend::rmsnorm(&word_post_swa_one, &self.word_refine_rms, 1, self.d2, 1e-5);
            let w_ref_ab = backend::linear(&w_ref_n, &self.word_refine_up, 1, self.d2, 4 * self.d2);
            let w_ref_act = backend::swiglu(&w_ref_ab, 1, 2 * self.d2);
            let w_ref_delta =
                backend::linear(&w_ref_act, &self.word_refine_down, 1, 2 * self.d2, self.d2);
            let word_fused_one = backend::axpy(&word_post_swa_one, &w_ref_delta, 1.0);
            let word_fn_one = backend::rmsnorm(&word_fused_one, &self.rms_w, 1, self.d2, 1e-5);

            let blen_logits =
                backend::linear(&word_fn_one, &self.w_w_len_head, 1, self.d2, self.max_bytes)
                    .to_vec();
            let mut best_bc = 0usize;
            let mut best_bv = f32::NEG_INFINITY;
            for (c, &v) in blen_logits.iter().enumerate() {
                if v > best_bv {
                    best_bv = v;
                    best_bc = c;
                }
            }
            let w_len = best_bc + 1;
            let w2b_slots = backend::linear(
                &word_fn_one,
                &self.w_split_w2b,
                1,
                self.d2,
                self.max_bytes * self.d1,
            );
            let word_slot_bytes = slot_unpack_fwd(
                &w2b_slots,
                &[0],
                &[w_len as i32],
                w_len,
                self.max_bytes,
                self.d1,
            )
            .to_vec();

            let word_b_start = out_bytes.len();
            phrase_slot_bytes.extend_from_slice(&word_slot_bytes);

            for local_b in 0..w_len {
                let t = word_b_start + local_b;
                let prev_tok = if t == 0 {
                    init_prev_byte
                } else {
                    out_bytes[t - 1] as usize
                };
                prev_toks.push(prev_tok);
                let n_pref = t + 1;
                let slot_pref = Buf::from_slice(&phrase_slot_bytes[..n_pref * self.d1]);
                let prev_emb =
                    backend::embed_lookup(&self.prev_byte_emb, &prev_toks[..n_pref], self.d1);
                let mut byte_h = backend::axpy(&slot_pref, &prev_emb, 1.0);
                for _t_step in 0..self.refine_steps {
                    for lyr in &self.refine_layers {
                        let x_n = backend::rmsnorm(&byte_h, &lyr.rms_w, n_pref, self.d1, 1e-5);
                        let conv_y =
                            causal_conv_seg_bf16_fwd(&x_n, &lyr.dw_conv, None, n_pref, self.d1);
                        let ab = backend::linear(&conv_y, &lyr.w_up, n_pref, self.d1, 4 * self.d1);
                        let act = backend::swiglu(&ab, n_pref, 2 * self.d1);
                        let delta =
                            backend::linear(&act, &lyr.w_down, n_pref, 2 * self.d1, self.d1);
                        byte_h = backend::axpy(&byte_h, &delta, 1.0);
                    }
                }
                let final_norm = backend::rmsnorm(&byte_h, &self.rms_out, n_pref, self.d1, 1e-5);
                let step_logits =
                    backend::linear(&final_norm, &self.w_byte_head, n_pref, self.d1, 256).to_vec();
                let row = &step_logits[t * 256..(t + 1) * 256];
                let mut best_b = 0u8;
                let mut best_v = f32::NEG_INFINITY;
                for (b, &v) in row.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_b = b as u8;
                    }
                }
                out_bytes.push(best_b);
                if w_local + 1 == nw_u && local_b + 1 == w_len {
                    logits = step_logits;
                }
            }

            out_spans_local.push(WordSpan {
                byte_start: word_b_start,
                byte_len: w_len,
            });
            if w_local + 1 < nw_u {
                let ring_b_st = ring_bytes.len();
                ring_bytes.extend_from_slice(&out_bytes[word_b_start..word_b_start + w_len]);
                ring_spans.push(WordSpan {
                    byte_start: ring_b_st,
                    byte_len: w_len,
                });
                if ring_spans.len() > O1_WORD_RING_CAP {
                    at_seq_bos = false;
                    let drop_b = ring_spans[0].byte_len;
                    ring_bytes.drain(0..drop_b);
                    ring_spans.remove(0);
                    for s in &mut ring_spans {
                        s.byte_start -= drop_b;
                    }
                }
            }
        }
        (logits, out_bytes, out_spans_local)
    }

    /// Multi-Phrase Chain-Rule Decode (`O(1)` `<= 22`-word FIR ring buffer across phrases)!
    pub fn decode_parallel(
        &self,
        ice: &HierarchicalIceEncoder,
        committed_y: &Buf,
        wb_src: DeIceWbSource<'_>,
        n_phrases: usize,
    ) -> Vec<u8> {
        if n_phrases == 0 {
            return Vec::new();
        }
        let seq_offs = [0i32, n_phrases as i32];
        let pred_y = self.build_causal_predictor_y(committed_y, &seq_offs, n_phrases);
        let mut all_bytes: Vec<u8> = Vec::with_capacity(n_phrases * 14);
        let mut all_spans: Vec<WordSpan> = Vec::with_capacity(n_phrases * 4);
        let mut y_one = Buf::uninit(self.d3);

        for p in 0..n_phrases {
            y_one.copy_range_from(0, &pred_y, p * self.d3, self.d3);
            let pred_idx = if p == 0 { -1 } else { (p - 1) as i32 };
            let ctx = if all_spans.is_empty() {
                None
            } else {
                Some((all_bytes.as_slice(), all_spans.as_slice()))
            };
            let (_, p_bytes, p_spans) =
                self.decode_next_phrase_inner(ice, &y_one, wb_src, pred_idx, ctx);
            let base_b = all_bytes.len();
            all_bytes.extend_from_slice(&p_bytes);
            for s in p_spans {
                all_spans.push(WordSpan {
                    byte_start: base_b + s.byte_start,
                    byte_len: s.byte_len,
                });
            }
        }
        all_bytes
    }

    pub fn zero_grad(&mut self) {
        self.g_bos_y.zero_fill();
        self.g_rms_y.zero_fill();
        self.g_w_split_p2w.zero_fill();
        self.g_w_p_len_head.zero_fill();
        self.g_bos_w.zero_fill();
        self.g_prev_w_conv_w.zero_fill();
        self.g_prev_w_conv_scale.zero_fill();
        self.g_rms_prev_w.zero_fill();
        self.g_w_prev_w.zero_fill();
        self.g_w_wb_q.zero_fill();
        self.g_w_wb_o.zero_fill();
        self.g_word_swa_rms.zero_fill();
        self.g_w_word_q.zero_fill();
        self.g_w_word_k.zero_fill();
        self.g_w_word_v.zero_fill();
        self.g_w_word_o.zero_fill();
        self.g_word_swa_log_tau.zero_fill();
        self.g_word_swa_alibi.zero_fill();
        self.g_word_refine_rms.zero_fill();
        self.g_word_refine_up.zero_fill();
        self.g_word_refine_down.zero_fill();
        self.g_rms_w.zero_fill();
        self.g_w_split_w2b.zero_fill();
        self.g_w_w_len_head.zero_fill();
        self.g_prev_byte_emb.zero_fill();
        self.g_rms_out.zero_fill();
        self.g_w_byte_head.zero_fill();
        for l in &mut self.refine_layers {
            l.g_rms_w.zero_fill();
            l.g_dw_conv.zero_fill();
            l.g_w_up.zero_fill();
            l.g_w_down.zero_fill();
        }
    }

    pub fn collect_params<'a>(&'a mut self, out: &mut Vec<ParamGradRef<'a>>) {
        let d1 = self.d1;
        let d2 = self.d2;
        let d3 = self.d3;
        let mw = self.max_words;
        let mb = self.max_bytes;
        let ad = self.attn_dim;
        out.push(ParamGradRef {
            w: &mut self.w_split_p2w,
            g: &mut self.g_w_split_p2w,
            rows: mw * d2,
            cols: d3,
            kind: ParamKind::DenseMatrix,
        });
        out.push(ParamGradRef {
            w: &mut self.w_p_len_head,
            g: &mut self.g_w_p_len_head,
            rows: mw,
            cols: d3,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.w_prev_w,
            g: &mut self.g_w_prev_w,
            rows: d2,
            cols: d2,
            kind: ParamKind::DenseMatrix,
        });
        out.push(ParamGradRef {
            w: &mut self.w_wb_q,
            g: &mut self.g_w_wb_q,
            rows: ad,
            cols: d2,
            kind: ParamKind::DenseMatrix,
        });
        out.push(ParamGradRef {
            w: &mut self.w_wb_o,
            g: &mut self.g_w_wb_o,
            rows: d2,
            cols: ad,
            kind: ParamKind::DenseMatrix,
        });
        out.push(ParamGradRef {
            w: &mut self.w_word_q,
            g: &mut self.g_w_word_q,
            rows: d2,
            cols: d2,
            kind: ParamKind::DenseMatrix,
        });
        out.push(ParamGradRef {
            w: &mut self.w_word_k,
            g: &mut self.g_w_word_k,
            rows: d2,
            cols: d2,
            kind: ParamKind::DenseMatrix,
        });
        out.push(ParamGradRef {
            w: &mut self.w_word_v,
            g: &mut self.g_w_word_v,
            rows: d2,
            cols: d2,
            kind: ParamKind::DenseMatrix,
        });
        out.push(ParamGradRef {
            w: &mut self.w_word_o,
            g: &mut self.g_w_word_o,
            rows: d2,
            cols: d2,
            kind: ParamKind::DenseMatrix,
        });
        out.push(ParamGradRef {
            w: &mut self.word_refine_up,
            g: &mut self.g_word_refine_up,
            rows: 4 * d2,
            cols: d2,
            kind: ParamKind::DenseMatrix,
        });
        out.push(ParamGradRef {
            w: &mut self.word_refine_down,
            g: &mut self.g_word_refine_down,
            rows: d2,
            cols: 2 * d2,
            kind: ParamKind::DenseMatrix,
        });
        out.push(ParamGradRef {
            w: &mut self.w_split_w2b,
            g: &mut self.g_w_split_w2b,
            rows: mb * d1,
            cols: d2,
            kind: ParamKind::DenseMatrix,
        });
        out.push(ParamGradRef {
            w: &mut self.w_w_len_head,
            g: &mut self.g_w_w_len_head,
            rows: mb,
            cols: d2,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.w_byte_head,
            g: &mut self.g_w_byte_head,
            rows: 256,
            cols: d1,
            kind: ParamKind::DenseMatrix,
        });
        out.push(ParamGradRef {
            w: &mut self.bos_y,
            g: &mut self.g_bos_y,
            rows: 1,
            cols: d3,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.rms_y,
            g: &mut self.g_rms_y,
            rows: 1,
            cols: d3,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.bos_w,
            g: &mut self.g_bos_w,
            rows: 1,
            cols: d2,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.prev_w_conv_w,
            g: &mut self.g_prev_w_conv_w,
            rows: 5,
            cols: d2,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.prev_w_conv_scale,
            g: &mut self.g_prev_w_conv_scale,
            rows: 1,
            cols: d2,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.rms_prev_w,
            g: &mut self.g_rms_prev_w,
            rows: 1,
            cols: d2,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.word_swa_rms,
            g: &mut self.g_word_swa_rms,
            rows: 1,
            cols: d2,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.word_swa_log_tau,
            g: &mut self.g_word_swa_log_tau,
            rows: 1,
            cols: self.n_word_heads,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.word_swa_alibi,
            g: &mut self.g_word_swa_alibi,
            rows: 1,
            cols: self.n_word_heads,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.word_refine_rms,
            g: &mut self.g_word_refine_rms,
            rows: 1,
            cols: d2,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.rms_w,
            g: &mut self.g_rms_w,
            rows: 1,
            cols: d2,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.prev_byte_emb,
            g: &mut self.g_prev_byte_emb,
            rows: PREV_BYTE_VOCAB,
            cols: d1,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.rms_out,
            g: &mut self.g_rms_out,
            rows: 1,
            cols: d1,
            kind: ParamKind::VectorAdamW,
        });
        for l in &mut self.refine_layers {
            out.push(ParamGradRef {
                w: &mut l.w_up,
                g: &mut l.g_w_up,
                rows: 4 * d1,
                cols: d1,
                kind: ParamKind::DenseMatrix,
            });
            out.push(ParamGradRef {
                w: &mut l.w_down,
                g: &mut l.g_w_down,
                rows: d1,
                cols: 2 * d1,
                kind: ParamKind::DenseMatrix,
            });
            out.push(ParamGradRef {
                w: &mut l.dw_conv,
                g: &mut l.g_dw_conv,
                rows: MICRO_REFINE_K,
                cols: d1,
                kind: ParamKind::VectorAdamW,
            });
            out.push(ParamGradRef {
                w: &mut l.rms_w,
                g: &mut l.g_rms_w,
                rows: 1,
                cols: d1,
                kind: ParamKind::VectorAdamW,
            });
        }
    }
}

pub fn run_gate_g4_5(cfg: &Galois04Config) -> GateReport {
    let t0 = Instant::now();
    let mut rng = Rng::new(0x0405_2026);
    let enc = HierarchicalIceEncoder::new(cfg, &mut rng);
    let mut dec = DeIcePyramidDecoder::new(cfg, &mut rng);
    let l2_bytes = dec.micro_refine_weight_bytes();

    let base_cfg = Galois04Config::from_preset("base-1b").unwrap();
    let mut rng_b = Rng::new(7);
    let base_l2_bytes = DeIcePyramidDecoder::new(&base_cfg, &mut rng_b).micro_refine_weight_bytes();

    let sample = load_open_utf8_sample(256, 128);
    let tape = enc.forward(&sample);
    let np = tape.phrase_spans.len();

    let mut wb = WhiteboardBank::new_zeros(cfg.n_heads, cfg.head_dim);
    wb.s_f32 = rng.normal_buf(cfg.n_heads * cfg.head_dim * cfg.head_dim, 0.15);

    let mut committed_y = clone_buf_d2d(&tape.phrase_z0);
    let mut m_y = Buf::zeros(committed_y.len());
    let mut v_y = Buf::zeros(committed_y.len());

    let mut m_bufs: Vec<Buf> = Vec::new();
    let mut v_bufs: Vec<Buf> = Vec::new();
    {
        let mut refs = Vec::new();
        dec.collect_params(&mut refs);
        for p in &refs {
            m_bufs.push(Buf::zeros(p.w.len()));
            v_bufs.push(Buf::zeros(p.w.len()));
        }
    }

    let mut loss_first = 0.0f32;
    let mut loss_last = 0.0f32;
    let mut dy_norm = 0.0f32;
    for step in 1..=18 {
        dec.zero_grad();
        let (loss, cache) = dec.forward_train(&committed_y, DeIceWbSource::StaticBank(&wb), &tape);
        if step == 1 {
            loss_first = loss;
        }
        loss_last = loss;
        let (dy, _d_word_h, _d_b2_toll) =
            dec.backward_train(DeIceWbSource::StaticBank(&wb), &cache);
        if step == 1 {
            dy_norm = dy.to_vec().iter().map(|x| x * x).sum::<f32>().sqrt();
        }
        backend::adamw_step(
            &mut committed_y,
            &dy,
            &mut m_y,
            &mut v_y,
            2e-2,
            0.9,
            0.99,
            1e-8,
            0.0,
            step,
            1.0,
        );
        let mut refs = Vec::new();
        dec.collect_params(&mut refs);
        for (idx, p) in refs.iter_mut().enumerate() {
            backend::adamw_step(
                p.w,
                p.g,
                &mut m_bufs[idx],
                &mut v_bufs[idx],
                4e-3,
                0.9,
                0.99,
                1e-8,
                0.0,
                step,
                1.0,
            );
        }
    }

    let t_dec = Instant::now();
    let decoded = dec.decode_parallel(&enc, &committed_y, DeIceWbSource::StaticBank(&wb), np);
    backend::sync();
    let dec_kb_s = (decoded.len() as f64 / 1024.0) / t_dec.elapsed().as_secs_f64().max(1e-6);

    let passed = l2_bytes < RTX_5060_TI_L2_BYTES
        && base_l2_bytes < RTX_5060_TI_L2_BYTES
        && dy_norm.is_finite()
        && dy_norm > 0.0
        && loss_last.is_finite()
        && loss_last < loss_first * 0.55
        && !decoded.is_empty();

    GateReport {
        gate_id: "G4-5",
        title: "De-ICE Vector-Split + L2 T=2 Micro-Refine",
        passed,
        metrics_summary: format!(
            "L2 refine={:.2} MiB (base-1b={:.2} MiB < 32 MiB), loss {:.3}->{:.3}, |d_y|={:.2e}, out={}B @ {:.1} KB/s",
            l2_bytes as f64 / (1024.0 * 1024.0),
            base_l2_bytes as f64 / (1024.0 * 1024.0),
            loss_first,
            loss_last,
            dy_norm,
            decoded.len(),
            dec_kb_s
        ),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}
