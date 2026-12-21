//! Safe Rust FFI wrappers for `kernels/02/galois_02.cu`.

use std::ffi::c_void;

use crate::backend::Buf;

use super::cutter::TreeBatch;

#[cfg(feature = "cuda")]
extern "C" {
    fn galois02_cuda_upload_raw(host_src: *const c_void, n_bytes: usize) -> *mut c_void;
    fn galois02_cuda_free_raw(dev_ptr: *mut c_void);

    fn galois02_cuda_slot_pack_fwd_f32(
        x_child: *const f32,
        d_child_to_parent: *const i32,
        d_child_slot: *const i32,
        y_parent: *mut f32,
        n_child: i32,
        n_parent: i32,
        k_max: i32,
        d_in: i32,
    );

    fn galois02_cuda_slot_pack_bwd_f32(
        dy_parent: *const f32,
        d_child_to_parent: *const i32,
        d_child_slot: *const i32,
        dx_child: *mut f32,
        n_child: i32,
        k_max: i32,
        d_in: i32,
    );

    fn galois02_cuda_parent_bcast_add_fwd_f32(
        u_parent: *const f32,
        slot_emb: *const f32,
        x_prev: *const f32,
        d_child_to_parent: *const i32,
        d_child_slot: *const i32,
        out: *mut f32,
        n_child: i32,
        k_max: i32,
        dim: i32,
    );

    fn galois02_cuda_parent_bcast_add_bwd_f32(
        dout: *const f32,
        d_child_to_parent: *const i32,
        d_child_slot: *const i32,
        du_parent: *mut f32,
        dslot_emb: *mut f32,
        dx_prev: *mut f32,
        n_child: i32,
        n_parent: i32,
        k_max: i32,
        dim: i32,
    );

    fn galois02_cuda_nibble_dfa_ce_fwd_bwd_f32(
        s_byte: *const f32,
        d_targets: *const u8,
        d_dfa_states: *const u8,
        w_hi: *const f32,
        w_lo: *const f32,
        dfa_penalty: f32,
        grad_scale: f32,
        compute_grad: i32,
        defer_nll_read: i32,
        ds_byte: *mut f32,
        dw_hi: *mut f32,
        dw_lo: *mut f32,
        n_bytes: i32,
        d1: i32,
    ) -> f64;

    fn galois02_cuda_read_last_nll() -> f64;

    fn galois02_cuda_nibble_dfa_logprobs256_f32(
        s_byte: *const f32,
        d_dfa_states: *const u8,
        w_hi: *const f32,
        w_lo: *const f32,
        dfa_penalty: f32,
        out_logp256: *mut f32,
        n_bytes: i32,
        d1: i32,
    );

    fn galois02_cuda_pad_ragged_f32(
        flat: *const f32,
        d_seq_offs: *const i32,
        padded: *mut f32,
        bsz: i32,
        max_len: i32,
        dim: i32,
    );

    fn galois02_cuda_unpad_ragged_f32(
        padded: *const f32,
        d_seq_offs: *const i32,
        flat: *mut f32,
        bsz: i32,
        max_len: i32,
        dim: i32,
    );

    fn galois02_cuda_shift_right_per_seq_f32(
        flat: *const f32,
        bos_vec: *const f32,
        d_seq_offs: *const i32,
        out: *mut f32,
        bsz: i32,
        max_len: i32,
        dim: i32,
    );

    fn galois02_cuda_shift_right_per_seq_bwd_f32(
        dout: *const f32,
        dbos_vec: *mut f32,
        d_seq_offs: *const i32,
        dx: *mut f32,
        bsz: i32,
        max_len: i32,
        dim: i32,
    );

    fn galois02_cuda_embed_u8_fwd_f32(
        table: *const f32,
        d_tok_u8: *const u8,
        out: *mut f32,
        n: i32,
        dim: i32,
    );

    fn galois02_cuda_embed_u8_bwd_f32(
        dout: *const f32,
        d_tok_u8: *const u8,
        dtable: *mut f32,
        n: i32,
        dim: i32,
    );

    fn galois02_cuda_prefix3_embed_fwd_f32(
        t0: *const f32,
        t1: *const f32,
        t2: *const f32,
        d_p012_u16: *const u16,
        out_sum: *mut f32,
        n: i32,
        dim: i32,
    );

    fn galois02_cuda_prefix3_embed_bwd_f32(
        dout: *const f32,
        d_p012_u16: *const u16,
        dt0: *mut f32,
        dt1: *mut f32,
        dt2: *mut f32,
        n: i32,
        dim: i32,
    );

    fn galois02_cuda_engram4_fwd_f32(
        t0: *const f32,
        t1: *const f32,
        t2: *const f32,
        t3: *const f32,
        d_targets_u8: *const u8,
        d_seq_byte_offs: *const i32,
        out_cat: *mut f32,
        bsz: i32,
        n_bytes: i32,
        slots: i32,
        hd_eng: i32,
    );

    fn galois02_cuda_engram4_bwd_f32(
        dout_cat: *const f32,
        d_targets_u8: *const u8,
        d_seq_byte_offs: *const i32,
        dt0: *mut f32,
        dt1: *mut f32,
        dt2: *mut f32,
        dt3: *mut f32,
        bsz: i32,
        n_bytes: i32,
        slots: i32,
        hd_eng: i32,
    );

    fn galois02_cuda_word_dropout_scale_f32(
        x: *const f32,
        d_byte_to_word: *const i32,
        y: *mut f32,
        drop_seed: u64,
        p_drop: f32,
        n_bytes: i32,
        dim: i32,
    );

    fn galois02_cuda_add_row_slice_f32(
        x: *const f32,
        vec_base: *const f32,
        slice_idx: i32,
        out: *mut f32,
        rows: i32,
        dim: i32,
    );

    fn galois02_cuda_reduce_rows_to_slice_f32(
        dy: *const f32,
        dvec_base: *mut f32,
        slice_idx: i32,
        rows: i32,
        dim: i32,
    );

    fn galois02_cuda_gated_lerp_fwd_f32(
        h_before: *const f32,
        h_core: *const f32,
        d_alpha_all: *const f32,
        loop_idx: i32,
        h_out: *mut f32,
        total: i32,
    );

    fn galois02_cuda_gated_lerp_bwd_f32(
        dh_out: *const f32,
        h_before: *const f32,
        h_core: *const f32,
        d_alpha_all: *const f32,
        d_dalpha_all: *mut f32,
        loop_idx: i32,
        dh_bypass: *mut f32,
        dh_core_in: *mut f32,
        total: i32,
    );

    fn galois02_cuda_zero_expert_util();
    fn galois02_cuda_accum_expert_probs4_f32(
        probs4: *const f32,
        d_seq_macro_offs: *const i32,
        block_idx: i32,
        bsz: i32,
        m_max: i32,
    );
    fn galois02_cuda_read_expert_util_blocks(
        host_mean4: *mut f32,
        host_per_blk4: *mut f32,
        n_blocks: i32,
    );
    fn galois02_cuda_tanh_cap_fwd_f32(x: *const f32, out: *mut f32, cap: f32, total: i32);
    fn galois02_cuda_tanh_cap_bwd_f32(
        x: *const f32,
        dout: *const f32,
        dx: *mut f32,
        cap: f32,
        total: i32,
    );

    fn galois02_cuda_delayed_umes_fwd_f32(
        q_read: *const f32,
        k_write: *const f32,
        v_write: *const f32,
        beta_raw: *const f32,
        slot_proto: *const f32,
        init_k: *const f32,
        init_v: *const f32,
        init_per_seq: i32,
        d_seq_word_offs: *const i32,
        d_word_macro_id: *const i32,
        d_seq_macro_offs: *const i32,
        d_macro_word_offs: *const i32,
        y_copy: *mut f32,
        hist_k: *mut f32,
        hist_v: *mut f32,
        final_k: *mut f32,
        final_v: *mut f32,
        n_seq: i32,
        n_words: i32,
    );

    fn galois02_cuda_delayed_umes_bwd_f32(
        q_read: *const f32,
        k_write: *const f32,
        v_write: *const f32,
        beta_raw: *const f32,
        slot_proto: *const f32,
        hist_k: *const f32,
        hist_v: *const f32,
        dy_copy: *const f32,
        d_seq_macro_offs: *const i32,
        d_macro_word_offs: *const i32,
        dq_read: *mut f32,
        dk_write: *mut f32,
        dv_write: *mut f32,
        dbeta_raw: *mut f32,
        dslot_proto: *mut f32,
        dinit_k: *mut f32,
        dinit_v: *mut f32,
        n_seq: i32,
        n_words: i32,
    );

    fn galois02_cuda_looped_moe4_rw_fwd_f32(
        q_in: *const f32,
        k_in: *const f32,
        v_in: *const f32,
        theta_qaks: *const f32,
        router_logits: *const f32,
        write_raw: *const f32,
        beta_write_loop: *const f32,
        prev_step_bank: *const f32,
        init_stream_bank: *const f32,
        d_lambda_raw: *const f32,
        d_seq_offs: *const i32,
        y_out: *mut f32,
        probs4_out: *mut f32,
        bank_out: *mut f32,
        final_stream_bank: *mut f32,
        batch: i32,
        seq_len: i32,
        n_heads: i32,
    );

    fn galois02_cuda_looped_moe4_rw_bwd_f32(
        q_in: *const f32,
        k_in: *const f32,
        v_in: *const f32,
        theta_qaks: *const f32,
        probs4: *const f32,
        write_raw: *const f32,
        beta_write_loop: *const f32,
        prev_step_bank: *const f32,
        init_stream_bank: *const f32,
        bank_out: *const f32,
        dy_out: *const f32,
        dbank_ext: *const f32,
        d_lambda_raw: *const f32,
        d_seq_offs: *const i32,
        dq_in: *mut f32,
        dk_in: *mut f32,
        dv_in: *mut f32,
        dtheta_qaks: *mut f32,
        drouter_logits: *mut f32,
        dwrite_raw: *mut f32,
        dbeta_write_loop: *mut f32,
        dprev_step_bank: *mut f32,
        dlambda_raw: *mut f32,
        batch: i32,
        seq_len: i32,
        n_heads: i32,
    );

    fn galois02_cuda_sparse_table_alloc(
        slots_per_head: i32,
        d_eng: i32,
        init_std: f32,
        seed: u64,
    ) -> *mut c_void;
    fn galois02_cuda_sparse_table_free(handle: *mut c_void);
    fn galois02_cuda_sparse_table_zero_grad(handle: *mut c_void);
    fn galois02_cuda_sparse_table_get_w(handle: *const c_void, row: i32, d: i32) -> f32;
    fn galois02_cuda_sparse_table_set_w(handle: *mut c_void, row: i32, d: i32, val: f32);
    fn galois02_cuda_sparse_table_get_g(handle: *const c_void, row: i32, d: i32) -> f32;
    fn galois02_cuda_sparse_table_dump_state(
        handle: *const c_void,
        w_out: *mut f32,
        m_out: *mut f32,
        v_out: *mut f32,
        upd_out: *mut u32,
    );
    fn galois02_cuda_sparse_table_load_state(
        handle: *mut c_void,
        w_in: *const f32,
        m_in: *const f32,
        v_in: *const f32,
        upd_in: *const u32,
    );

    fn galois02_cuda_word_engram4_fwd_f32(
        handle: *const c_void,
        d_w_hash: *const u64,
        d_seq_woff: *const i32,
        out_cat: *mut f32,
        d_active_rows: *mut i32,
        bsz: i32,
        nw: i32,
        mode_shifted: i32,
    );

    fn galois02_cuda_byte_engram4_long_fwd_f32(
        handle: *const c_void,
        d_targets: *const u8,
        d_seq_boff: *const i32,
        out_cat: *mut f32,
        d_active_rows: *mut i32,
        bsz: i32,
        nb: i32,
    );

    fn galois02_cuda_engram4_saved_bwd_f32(
        handle: *mut c_void,
        dout_cat: *const f32,
        d_active_rows: *const i32,
        n_items: i32,
    );

    fn galois02_cuda_sparse_adamw_step_f32(
        handle: *mut c_void,
        d_active_rows: *const i32,
        n_refs: i32,
        cur_step: u32,
        lr: f32,
        wd: f32,
        beta1: f32,
        beta2: f32,
        max_row_rms: f32,
    );

    fn galois02_cuda_ctx_dot_gate_fwd_f32(
        h_norm: *const f32,
        k_proj: *const f32,
        v_proj: *const f32,
        d_b_gate: *const f32,
        d_parent: *const i32,
        y_out: *mut f32,
        alpha_out: *mut f32,
        n_items: i32,
        dim: i32,
    );

    fn galois02_cuda_ctx_dot_gate_bwd_f32(
        dy_out: *const f32,
        h_norm: *const f32,
        k_proj: *const f32,
        v_proj: *const f32,
        alpha_saved: *const f32,
        d_parent: *const i32,
        dh_norm: *mut f32,
        dk_proj: *mut f32,
        dv_proj: *mut f32,
        d_db_gate: *mut f32,
        n_ctx: i32,
        n_items: i32,
        dim: i32,
    );

    fn galois02_cuda_nibble_per_byte_nll_u8(
        s_byte: *const f32,
        d_targets: *const u8,
        d_dfa_states: *const u8,
        w_hi: *const f32,
        w_lo: *const f32,
        dfa_penalty: f32,
        host_out_u8: *mut u8,
        n_bytes: i32,
        d1: i32,
    );

    fn galois02_cuda_nibble_dfa_rho1_ce_fwd_bwd_f32(
        s_byte: *const f32,
        d_targets: *const u8,
        d_dfa_states: *const u8,
        w_hi: *const f32,
        w_lo: *const f32,
        d_ref_nll_u8: *const u8,
        d_seq_boff: *const i32,
        d_seq_woff: *const i32,
        d_byte_to_w: *const i32,
        dfa_penalty: f32,
        keep_frac: f32,
        w_floor: f32,
        bsz: i32,
        compute_grad: i32,
        defer_nll_read: i32,
        ds_byte: *mut f32,
        dw_hi: *mut f32,
        dw_lo: *mut f32,
        out_weights_opt: *mut f32,
        n_bytes: i32,
        d1: i32,
    ) -> f64;

    fn galois02_cuda_nibble_dfa_weighted_ce_fwd_bwd_f32(
        s_byte: *const f32,
        d_targets: *const u8,
        d_dfa_states: *const u8,
        w_hi: *const f32,
        w_lo: *const f32,
        d_byte_weights: *const f32,
        dfa_penalty: f32,
        compute_grad: i32,
        defer_nll_read: i32,
        ds_byte: *mut f32,
        dw_hi: *mut f32,
        dw_lo: *mut f32,
        n_bytes: i32,
        d1: i32,
    ) -> f64;

    fn galois02_cuda_moe_zero_load();
    fn galois02_cuda_moe_invalidate_wcache();
    fn galois02_cuda_moe_clear_cache();
    fn galois02_cuda_moe_read_load(host_fracs_out: *mut f32, n_blocks: i32, n_exp: i32);

    fn galois02_cuda_moe_top2_route_f32(
        h2: *const f32,
        w_router: *const f32,
        d_bias: *const f32,
        d_seq_offs: *const i32,
        top_idx_slot: *mut i32,
        top_gate_sig: *mut f32,
        rows: i32,
        seq_len: i32,
        dim: i32,
        n_exp: i32,
        block_idx: i32,
        record_load: i32,
    ) -> i32;

    fn galois02_cuda_moe_routed_exec_fwd(
        h2: *const f32,
        w_up_exp: *const f32,
        w_down_exp: *const f32,
        top_idx_slot: *const i32,
        top_gate_sig: *const f32,
        y_inout: *mut f32,
        u_bkt_tape: *mut c_void,
        y_bkt_tape: *mut f32,
        rows: i32,
        n_exp: i32,
        m_cap: i32,
        dim: i32,
        f_exp: i32,
        use_bf16: i32,
        keep_tape: i32,
    );

    fn galois02_cuda_moe_routed_exec_bwd(
        dy_out: *const f32,
        h2: *const f32,
        w_router: *const f32,
        w_up_exp: *const f32,
        w_down_exp: *const f32,
        u_bkt_tape: *const c_void,
        y_bkt_tape: *const f32,
        top_idx_slot: *const i32,
        top_gate_sig: *const f32,
        dh2_inout: *mut f32,
        dw_router: *mut f32,
        dw_up_exp: *mut f32,
        dw_down_exp: *mut f32,
        rows: i32,
        n_exp: i32,
        m_cap: i32,
        dim: i32,
        f_exp: i32,
        use_bf16: i32,
    );
}

pub struct G02RawDev {
    #[cfg(feature = "cuda")]
    ptr: *mut c_void,
}

impl G02RawDev {
    pub fn from_u8(src: &[u8]) -> Self {
        #[cfg(feature = "cuda")]
        {
            let ptr = unsafe { galois02_cuda_upload_raw(src.as_ptr() as *const c_void, src.len()) };
            Self { ptr }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = src;
            Self {}
        }
    }

    pub fn from_u16(src: &[u16]) -> Self {
        #[cfg(feature = "cuda")]
        {
            let ptr =
                unsafe { galois02_cuda_upload_raw(src.as_ptr() as *const c_void, src.len() * 2) };
            Self { ptr }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = src;
            Self {}
        }
    }

    pub fn from_i32(src: &[i32]) -> Self {
        #[cfg(feature = "cuda")]
        {
            let ptr =
                unsafe { galois02_cuda_upload_raw(src.as_ptr() as *const c_void, src.len() * 4) };
            Self { ptr }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = src;
            Self {}
        }
    }

    pub fn from_u64(src: &[u64]) -> Self {
        #[cfg(feature = "cuda")]
        {
            let ptr =
                unsafe { galois02_cuda_upload_raw(src.as_ptr() as *const c_void, src.len() * 8) };
            Self { ptr }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = src;
            Self {}
        }
    }

    #[cfg(feature = "cuda")]
    #[inline]
    pub fn as_u64(&self) -> *const u64 {
        self.ptr as *const u64
    }

    #[cfg(feature = "cuda")]
    #[inline]
    pub fn as_u8(&self) -> *const u8 {
        self.ptr as *const u8
    }

    #[cfg(feature = "cuda")]
    #[inline]
    pub fn as_u16(&self) -> *const u16 {
        self.ptr as *const u16
    }

    #[cfg(feature = "cuda")]
    #[inline]
    pub fn as_i32(&self) -> *const i32 {
        self.ptr as *const i32
    }
}

#[cfg(feature = "cuda")]
impl Drop for G02RawDev {
    fn drop(&mut self) {
        unsafe { galois02_cuda_free_raw(self.ptr) };
    }
}

/// Pre-uploaded pool-backed GPU index buffers for a `TreeBatch` (zero raw `cudaMalloc` / `cudaFree`).
pub struct TreeBatchDev {
    pub targets_u8: G02RawDev,
    pub dfa_states_u8: G02RawDev,
    pub byte_prev012_u16: G02RawDev,
    pub byte_to_char: G02RawDev,
    pub byte_slot: G02RawDev,
    pub byte_to_word: G02RawDev,
    pub byte_word_slot: G02RawDev,
    pub char_to_word: G02RawDev,
    pub char_slot: G02RawDev,
    pub word_to_macro: G02RawDev,
    pub word_macro_local: G02RawDev,
    pub word_slot: G02RawDev,
    pub seq_byte_offs: G02RawDev,
    pub seq_word_offs: G02RawDev,
    pub seq_macro_offs: G02RawDev,
    pub macro_word_offs: G02RawDev,
}

impl TreeBatchDev {
    pub fn upload(tb: &TreeBatch) -> Self {
        Self {
            targets_u8: G02RawDev::from_u8(&tb.flat_bytes),
            dfa_states_u8: G02RawDev::from_u8(&tb.flat_dfa_states),
            byte_prev012_u16: G02RawDev::from_u16(&tb.byte_prev012_u16),
            byte_to_char: G02RawDev::from_i32(&tb.byte_to_char),
            byte_slot: G02RawDev::from_i32(&tb.byte_slot),
            byte_to_word: G02RawDev::from_i32(&tb.byte_to_word),
            byte_word_slot: G02RawDev::from_i32(&tb.byte_word_slot),
            char_to_word: G02RawDev::from_i32(&tb.char_to_word),
            char_slot: G02RawDev::from_i32(&tb.char_slot),
            word_to_macro: G02RawDev::from_i32(&tb.word_to_macro),
            word_macro_local: G02RawDev::from_i32(&tb.word_macro_local),
            word_slot: G02RawDev::from_i32(&tb.word_slot),
            seq_byte_offs: G02RawDev::from_i32(&tb.seq_byte_offs),
            seq_word_offs: G02RawDev::from_i32(&tb.seq_word_offs),
            seq_macro_offs: G02RawDev::from_i32(&tb.seq_macro_offs),
            macro_word_offs: G02RawDev::from_i32(&tb.macro_word_offs),
        }
    }
}

pub fn slot_pack_fwd(
    x_child: &Buf,
    child_to_parent: &G02RawDev,
    child_slot: &G02RawDev,
    n_child: usize,
    n_parent: usize,
    k_max: usize,
    d_in: usize,
) -> Buf {
    let cap_parent = if n_parent >= 256 {
        (n_parent + 4095) & !4095
    } else {
        n_parent
    };
    let mut y_parent = Buf::uninit(cap_parent * k_max * d_in);
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_slot_pack_fwd_f32(
            x_child.as_ptr(),
            child_to_parent.as_i32(),
            child_slot.as_i32(),
            y_parent.as_mut_ptr(),
            n_child as i32,
            n_parent as i32,
            k_max as i32,
            d_in as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x_child, child_to_parent, child_slot, n_child, &mut y_parent);
        panic!("Galois-02 requires --features cuda");
    }
    y_parent
}

pub fn slot_pack_bwd(
    dy_parent: &Buf,
    child_to_parent: &G02RawDev,
    child_slot: &G02RawDev,
    n_child: usize,
    k_max: usize,
    d_in: usize,
) -> Buf {
    let mut dx_child = Buf::uninit(n_child * d_in);
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_slot_pack_bwd_f32(
            dy_parent.as_ptr(),
            child_to_parent.as_i32(),
            child_slot.as_i32(),
            dx_child.as_mut_ptr(),
            n_child as i32,
            k_max as i32,
            d_in as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dy_parent, child_to_parent, child_slot, k_max, &mut dx_child);
        panic!("Galois-02 requires --features cuda");
    }
    dx_child
}

pub fn parent_bcast_add_fwd(
    u_parent: &Buf,
    slot_emb: &Buf,
    x_prev: &Buf,
    child_to_parent: &G02RawDev,
    child_slot: &G02RawDev,
    n_child: usize,
    k_max: usize,
    dim: usize,
) -> Buf {
    let mut out = Buf::uninit(n_child * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_parent_bcast_add_fwd_f32(
            u_parent.as_ptr(),
            slot_emb.as_ptr(),
            x_prev.as_ptr(),
            child_to_parent.as_i32(),
            child_slot.as_i32(),
            out.as_mut_ptr(),
            n_child as i32,
            k_max as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            u_parent,
            slot_emb,
            x_prev,
            child_to_parent,
            child_slot,
            k_max,
            &mut out,
        );
        panic!("Galois-02 requires --features cuda");
    }
    out
}

pub fn parent_bcast_add_bwd(
    dout: &Buf,
    child_to_parent: &G02RawDev,
    child_slot: &G02RawDev,
    dslot_emb: &mut Buf,
    n_child: usize,
    n_parent: usize,
    k_max: usize,
    dim: usize,
) -> (Buf, Buf) {
    let mut du_parent = Buf::uninit(n_parent * dim);
    let mut dx_prev = Buf::uninit(n_child * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_parent_bcast_add_bwd_f32(
            dout.as_ptr(),
            child_to_parent.as_i32(),
            child_slot.as_i32(),
            du_parent.as_mut_ptr(),
            dslot_emb.as_mut_ptr(),
            dx_prev.as_mut_ptr(),
            n_child as i32,
            n_parent as i32,
            k_max as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            dout,
            child_to_parent,
            child_slot,
            dslot_emb,
            k_max,
            &mut du_parent,
            &mut dx_prev,
        );
        panic!("Galois-02 requires --features cuda");
    }
    (du_parent, dx_prev)
}

#[allow(clippy::too_many_arguments)]
pub fn nibble_dfa_ce_fwd_bwd(
    s_byte: &Buf,
    targets_u8: &G02RawDev,
    dfa_states_u8: &G02RawDev,
    w_hi: &Buf,
    w_lo: &Buf,
    dfa_penalty: f32,
    grad_scale: f32,
    mut grads: Option<(&mut Buf, &mut Buf)>,
    n_bytes: usize,
    d1: usize,
) -> (f64, Option<Buf>) {
    let compute_grad = grads.is_some();
    let mut ds_opt = if compute_grad {
        Some(Buf::uninit(n_bytes * d1))
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    let total_nll = unsafe {
        let ds_ptr = ds_opt
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        let (dwh_ptr, dwl_ptr) = if let Some((dwh, dwl)) = grads.as_mut() {
            (dwh.as_mut_ptr(), dwl.as_mut_ptr())
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut())
        };
        galois02_cuda_nibble_dfa_ce_fwd_bwd_f32(
            s_byte.as_ptr(),
            targets_u8.as_u8(),
            dfa_states_u8.as_u8(),
            w_hi.as_ptr(),
            w_lo.as_ptr(),
            dfa_penalty,
            grad_scale,
            i32::from(compute_grad),
            i32::from(compute_grad), // defer NLL sync until backward completes!
            ds_ptr,
            dwh_ptr,
            dwl_ptr,
            n_bytes as i32,
            d1 as i32,
        )
    };
    #[cfg(not(feature = "cuda"))]
    let total_nll = {
        let _ = (
            s_byte,
            targets_u8,
            dfa_states_u8,
            w_hi,
            w_lo,
            dfa_penalty,
            grad_scale,
            &mut grads,
            &mut ds_opt,
        );
        panic!("Galois-02 requires --features cuda");
    };
    (total_nll, ds_opt)
}

pub fn read_last_nll() -> f64 {
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_read_last_nll()
    }
    #[cfg(not(feature = "cuda"))]
    {
        0.0
    }
}

pub fn pad_ragged(flat: &Buf, seq_offs: &[i32], bsz: usize, max_len: usize, dim: usize) -> Buf {
    let mut padded = Buf::uninit(bsz * max_len * dim);
    let d_offs = G02RawDev::from_i32(seq_offs);
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_pad_ragged_f32(
            flat.as_ptr(),
            d_offs.as_i32(),
            padded.as_mut_ptr(),
            bsz as i32,
            max_len as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (flat, &d_offs, &mut padded);
        panic!("Galois-02 requires --features cuda");
    }
    padded
}

pub fn unpad_ragged(
    padded: &Buf,
    seq_offs: &[i32],
    bsz: usize,
    max_len: usize,
    total: usize,
    dim: usize,
) -> Buf {
    let mut flat = Buf::uninit(total * dim);
    let d_offs = G02RawDev::from_i32(seq_offs);
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_unpad_ragged_f32(
            padded.as_ptr(),
            d_offs.as_i32(),
            flat.as_mut_ptr(),
            bsz as i32,
            max_len as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (padded, &d_offs, bsz, max_len, &mut flat);
        panic!("Galois-02 requires --features cuda");
    }
    flat
}

pub fn shift_right_per_seq_fwd(
    flat: &Buf,
    bos_vec: &Buf,
    seq_offs: &[i32],
    bsz: usize,
    max_len: usize,
    total: usize,
    dim: usize,
) -> Buf {
    let mut out = Buf::uninit(total * dim);
    let d_offs = G02RawDev::from_i32(seq_offs);
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_shift_right_per_seq_f32(
            flat.as_ptr(),
            bos_vec.as_ptr(),
            d_offs.as_i32(),
            out.as_mut_ptr(),
            bsz as i32,
            max_len as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (flat, bos_vec, &d_offs, bsz, max_len, &mut out);
        panic!("Galois-02 requires --features cuda");
    }
    out
}

pub fn shift_right_per_seq_bwd(
    dout: &Buf,
    dbos_vec: &mut Buf,
    seq_offs: &[i32],
    bsz: usize,
    max_len: usize,
    total: usize,
    dim: usize,
) -> Buf {
    let mut dx = Buf::uninit(total * dim);
    let d_offs = G02RawDev::from_i32(seq_offs);
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_shift_right_per_seq_bwd_f32(
            dout.as_ptr(),
            dbos_vec.as_mut_ptr(),
            d_offs.as_i32(),
            dx.as_mut_ptr(),
            bsz as i32,
            max_len as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dout, dbos_vec, &d_offs, bsz, max_len, &mut dx);
        panic!("Galois-02 requires --features cuda");
    }
    dx
}

pub fn embed_u8_fwd(table: &Buf, tok_u8: &G02RawDev, n: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(n * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_embed_u8_fwd_f32(
            table.as_ptr(),
            tok_u8.as_u8(),
            out.as_mut_ptr(),
            n as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (table, tok_u8, &mut out);
        panic!("Galois-02 requires --features cuda");
    }
    out
}

pub fn embed_u8_bwd(dout: &Buf, tok_u8: &G02RawDev, dtable: &mut Buf, n: usize, dim: usize) {
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_embed_u8_bwd_f32(
            dout.as_ptr(),
            tok_u8.as_u8(),
            dtable.as_mut_ptr(),
            n as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dout, tok_u8, dtable, n, dim);
        panic!("Galois-02 requires --features cuda");
    }
}

pub fn prefix3_embed_fwd(
    t0: &Buf,
    t1: &Buf,
    t2: &Buf,
    p012_u16: &G02RawDev,
    n: usize,
    dim: usize,
) -> Buf {
    let mut out = Buf::uninit(n * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_prefix3_embed_fwd_f32(
            t0.as_ptr(),
            t1.as_ptr(),
            t2.as_ptr(),
            p012_u16.as_u16(),
            out.as_mut_ptr(),
            n as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (t0, t1, t2, p012_u16, &mut out);
        panic!("Galois-02 requires --features cuda");
    }
    out
}

pub fn prefix3_embed_bwd(
    dout: &Buf,
    p012_u16: &G02RawDev,
    dt0: &mut Buf,
    dt1: &mut Buf,
    dt2: &mut Buf,
    n: usize,
    dim: usize,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_prefix3_embed_bwd_f32(
            dout.as_ptr(),
            p012_u16.as_u16(),
            dt0.as_mut_ptr(),
            dt1.as_mut_ptr(),
            dt2.as_mut_ptr(),
            n as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dout, p012_u16, dt0, dt1, dt2, n, dim);
        panic!("Galois-02 requires --features cuda");
    }
}

#[allow(clippy::too_many_arguments)]
pub fn engram4_embed_fwd(
    t0: &Buf,
    t1: &Buf,
    t2: &Buf,
    t3: &Buf,
    targets_u8: &G02RawDev,
    seq_byte_offs: &G02RawDev,
    bsz: usize,
    n_bytes: usize,
    slots: usize,
    hd_eng: usize,
) -> Buf {
    let mut out = Buf::uninit(n_bytes * 4 * hd_eng);
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_engram4_fwd_f32(
            t0.as_ptr(),
            t1.as_ptr(),
            t2.as_ptr(),
            t3.as_ptr(),
            targets_u8.as_u8(),
            seq_byte_offs.as_i32(),
            out.as_mut_ptr(),
            bsz as i32,
            n_bytes as i32,
            slots as i32,
            hd_eng as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            t0,
            t1,
            t2,
            t3,
            targets_u8,
            seq_byte_offs,
            bsz,
            slots,
            &mut out,
        );
        panic!("Galois-02 requires --features cuda");
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn engram4_embed_bwd(
    dout_cat: &Buf,
    targets_u8: &G02RawDev,
    seq_byte_offs: &G02RawDev,
    dt0: &mut Buf,
    dt1: &mut Buf,
    dt2: &mut Buf,
    dt3: &mut Buf,
    bsz: usize,
    n_bytes: usize,
    slots: usize,
    hd_eng: usize,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_engram4_bwd_f32(
            dout_cat.as_ptr(),
            targets_u8.as_u8(),
            seq_byte_offs.as_i32(),
            dt0.as_mut_ptr(),
            dt1.as_mut_ptr(),
            dt2.as_mut_ptr(),
            dt3.as_mut_ptr(),
            bsz as i32,
            n_bytes as i32,
            slots as i32,
            hd_eng as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            dout_cat,
            targets_u8,
            seq_byte_offs,
            dt0,
            dt1,
            dt2,
            dt3,
            bsz,
            n_bytes,
            slots,
            hd_eng,
        );
        panic!("Galois-02 requires --features cuda");
    }
}

pub fn word_dropout_scale(
    x: &Buf,
    byte_to_word: &G02RawDev,
    drop_seed: u64,
    p_drop: f32,
    n_bytes: usize,
    dim: usize,
) -> Buf {
    let mut out = Buf::uninit(n_bytes * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_word_dropout_scale_f32(
            x.as_ptr(),
            byte_to_word.as_i32(),
            out.as_mut_ptr(),
            drop_seed,
            p_drop,
            n_bytes as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, byte_to_word, drop_seed, p_drop, &mut out);
        panic!("Galois-02 requires --features cuda");
    }
    out
}

pub fn add_row_slice(x: &Buf, vec_base: &Buf, slice_idx: usize, rows: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_add_row_slice_f32(
            x.as_ptr(),
            vec_base.as_ptr(),
            slice_idx as i32,
            out.as_mut_ptr(),
            rows as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, vec_base, slice_idx, &mut out);
        panic!("Galois-02 requires --features cuda");
    }
    out
}

pub fn reduce_rows_to_slice(
    dy: &Buf,
    dvec_base: &mut Buf,
    slice_idx: usize,
    rows: usize,
    dim: usize,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_reduce_rows_to_slice_f32(
            dy.as_ptr(),
            dvec_base.as_mut_ptr(),
            slice_idx as i32,
            rows as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dy, dvec_base, slice_idx, rows, dim);
        panic!("Galois-02 requires --features cuda");
    }
}

pub fn gated_lerp_fwd(h_before: &Buf, h_core: &Buf, alpha_all: &Buf, loop_idx: usize) -> Buf {
    let total = h_before.len();
    let mut h_out = Buf::uninit(total);
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_gated_lerp_fwd_f32(
            h_before.as_ptr(),
            h_core.as_ptr(),
            alpha_all.as_ptr(),
            loop_idx as i32,
            h_out.as_mut_ptr(),
            total as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (h_core, alpha_all, loop_idx, &mut h_out);
        panic!("Galois-02 requires --features cuda");
    }
    h_out
}

pub fn gated_lerp_bwd(
    dh_out: &Buf,
    h_before: &Buf,
    h_core: &Buf,
    alpha_all: &Buf,
    dalpha_all: &mut Buf,
    loop_idx: usize,
) -> (Buf, Buf) {
    let total = dh_out.len();
    let mut dh_bypass = Buf::uninit(total);
    let mut dh_core_in = Buf::uninit(total);
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_gated_lerp_bwd_f32(
            dh_out.as_ptr(),
            h_before.as_ptr(),
            h_core.as_ptr(),
            alpha_all.as_ptr(),
            dalpha_all.as_mut_ptr(),
            loop_idx as i32,
            dh_bypass.as_mut_ptr(),
            dh_core_in.as_mut_ptr(),
            total as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            h_before,
            h_core,
            alpha_all,
            dalpha_all,
            loop_idx,
            &mut dh_bypass,
            &mut dh_core_in,
        );
        panic!("Galois-02 requires --features cuda");
    }
    (dh_bypass, dh_core_in)
}

pub fn zero_expert_util() {
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_zero_expert_util();
    }
}

pub fn accum_expert_probs4(
    probs4: &Buf,
    seq_macro_offs: &G02RawDev,
    block_idx: usize,
    bsz: usize,
    m_max: usize,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_accum_expert_probs4_f32(
            probs4.as_ptr(),
            seq_macro_offs.as_i32(),
            block_idx as i32,
            bsz as i32,
            m_max as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (probs4, seq_macro_offs, block_idx, bsz, m_max);
    }
}

pub fn read_expert_util_blocks(n_blocks: usize) -> ([f32; 4], Vec<[f32; 4]>) {
    let nb = n_blocks.max(1);
    let mut mean4 = [0.25f32; 4];
    let mut flat = vec![0.25f32; nb * 4];
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_read_expert_util_blocks(mean4.as_mut_ptr(), flat.as_mut_ptr(), nb as i32);
    }
    let mut per_blk = Vec::with_capacity(nb);
    for b in 0..nb {
        per_blk.push([
            flat[b * 4],
            flat[b * 4 + 1],
            flat[b * 4 + 2],
            flat[b * 4 + 3],
        ]);
    }
    (mean4, per_blk)
}

pub fn tanh_cap_fwd(x: &Buf, cap: f32) -> Buf {
    let total = x.len();
    let mut out = Buf::uninit(total);
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_tanh_cap_fwd_f32(x.as_ptr(), out.as_mut_ptr(), cap, total as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (cap, &mut out);
        panic!("Galois-02 requires --features cuda");
    }
    out
}

pub fn tanh_cap_bwd(x: &Buf, dout: &Buf, cap: f32) -> Buf {
    let total = x.len();
    let mut dx = Buf::uninit(total);
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_tanh_cap_bwd_f32(
            x.as_ptr(),
            dout.as_ptr(),
            dx.as_mut_ptr(),
            cap,
            total as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dout, cap, &mut dx);
        panic!("Galois-02 requires --features cuda");
    }
    dx
}

pub fn nibble_dfa_logprobs256(
    s_byte: &Buf,
    dfa_states_u8: &G02RawDev,
    w_hi: &Buf,
    w_lo: &Buf,
    dfa_penalty: f32,
    n_bytes: usize,
    d1: usize,
) -> Buf {
    let mut out = Buf::uninit(n_bytes * 256);
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_nibble_dfa_logprobs256_f32(
            s_byte.as_ptr(),
            dfa_states_u8.as_u8(),
            w_hi.as_ptr(),
            w_lo.as_ptr(),
            dfa_penalty,
            out.as_mut_ptr(),
            n_bytes as i32,
            d1 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (s_byte, dfa_states_u8, w_hi, w_lo, dfa_penalty, d1, &mut out);
        panic!("Galois-02 requires --features cuda");
    }
    out
}

pub struct DelayedUmesTape {
    pub hist_k: Buf,
    pub hist_v: Buf,
}

#[allow(clippy::too_many_arguments)]
pub fn delayed_umes_fwd(
    q_read: &Buf,
    k_write: &Buf,
    v_write: &Buf,
    beta_raw: &Buf,
    slot_proto: &Buf,
    init_k: &Buf,
    init_v: &Buf,
    init_per_seq: bool,
    tdev: &TreeBatchDev,
    n_seq: usize,
    n_words: usize,
    n_macros_tot: usize,
    keep_tape: bool,
) -> (Buf, Option<DelayedUmesTape>, Buf, Buf) {
    let mut y_copy = Buf::uninit(n_words * 64);
    let mut final_k = Buf::uninit(n_seq * 4 * 32 * 16);
    let mut final_v = Buf::uninit(n_seq * 4 * 32 * 16);
    let cap_macros = if n_macros_tot >= 256 {
        (n_macros_tot + 2047) & !2047
    } else {
        n_macros_tot
    };
    let mut tape_opt = if keep_tape {
        Some(DelayedUmesTape {
            hist_k: Buf::uninit(cap_macros * 4 * 32 * 16),
            hist_v: Buf::uninit(cap_macros * 4 * 32 * 16),
        })
    } else {
        None
    };

    #[cfg(feature = "cuda")]
    unsafe {
        let (hk_ptr, hv_ptr) = if let Some(tp) = tape_opt.as_mut() {
            (tp.hist_k.as_mut_ptr(), tp.hist_v.as_mut_ptr())
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut())
        };
        galois02_cuda_delayed_umes_fwd_f32(
            q_read.as_ptr(),
            k_write.as_ptr(),
            v_write.as_ptr(),
            beta_raw.as_ptr(),
            slot_proto.as_ptr(),
            init_k.as_ptr(),
            init_v.as_ptr(),
            i32::from(init_per_seq),
            tdev.seq_word_offs.as_i32(),
            tdev.word_macro_local.as_i32(),
            tdev.seq_macro_offs.as_i32(),
            tdev.macro_word_offs.as_i32(),
            y_copy.as_mut_ptr(),
            hk_ptr,
            hv_ptr,
            final_k.as_mut_ptr(),
            final_v.as_mut_ptr(),
            n_seq as i32,
            n_words as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q_read,
            k_write,
            v_write,
            beta_raw,
            slot_proto,
            init_k,
            init_v,
            init_per_seq,
            tdev,
            &mut y_copy,
            &mut tape_opt,
            &mut final_k,
            &mut final_v,
        );
        panic!("Galois-02 requires --features cuda");
    }

    (y_copy, tape_opt, final_k, final_v)
}

#[allow(clippy::too_many_arguments)]
pub fn delayed_umes_bwd(
    q_read: &Buf,
    k_write: &Buf,
    v_write: &Buf,
    beta_raw: &Buf,
    slot_proto: &Buf,
    tape: &DelayedUmesTape,
    dy_copy: &Buf,
    tdev: &TreeBatchDev,
    dslot_proto: &mut Buf,
    dinit_k: &mut Buf,
    dinit_v: &mut Buf,
    n_seq: usize,
    n_words: usize,
) -> (Buf, Buf, Buf, Buf) {
    let mut dq_read = Buf::uninit(n_words * 64);
    let mut dk_write = Buf::uninit(n_words * 64);
    let mut dv_write = Buf::uninit(n_words * 64);
    let mut dbeta_raw = Buf::uninit(n_words * 4);

    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_delayed_umes_bwd_f32(
            q_read.as_ptr(),
            k_write.as_ptr(),
            v_write.as_ptr(),
            beta_raw.as_ptr(),
            slot_proto.as_ptr(),
            tape.hist_k.as_ptr(),
            tape.hist_v.as_ptr(),
            dy_copy.as_ptr(),
            tdev.seq_macro_offs.as_i32(),
            tdev.macro_word_offs.as_i32(),
            dq_read.as_mut_ptr(),
            dk_write.as_mut_ptr(),
            dv_write.as_mut_ptr(),
            dbeta_raw.as_mut_ptr(),
            dslot_proto.as_mut_ptr(),
            dinit_k.as_mut_ptr(),
            dinit_v.as_mut_ptr(),
            n_seq as i32,
            n_words as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q_read,
            k_write,
            v_write,
            beta_raw,
            slot_proto,
            tape,
            dy_copy,
            tdev,
            dslot_proto,
            dinit_k,
            dinit_v,
            n_seq,
            &mut dq_read,
            &mut dk_write,
            &mut dv_write,
            &mut dbeta_raw,
        );
        panic!("Galois-02 requires --features cuda");
    }

    (dq_read, dk_write, dv_write, dbeta_raw)
}

#[inline]
fn ragged_bank_cap_tokens(
    batch: usize,
    seq_len: usize,
    ragged_opt: Option<(&G02RawDev, usize)>,
) -> usize {
    if let Some((_, total_toks)) = ragged_opt {
        if total_toks >= 256 {
            (total_toks + 2047) & !2047
        } else {
            total_toks.max(1)
        }
    } else {
        (batch * seq_len).max(1)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn looped_moe4_rw_fwd(
    q_in: &Buf,
    k_in: &Buf,
    v_in: &Buf,
    theta_qaks: &Buf,
    router_logits: &Buf,
    write_raw: &Buf,
    beta_write_all: &Buf,
    prev_step_bank: Option<&Buf>,
    init_stream_bank: Option<&Buf>,
    lambda_loop_all: &Buf,
    loop_idx: usize,
    final_stream_bank: Option<&mut Buf>,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    keep_bank_tape: bool,
) -> (Buf, Buf, Option<Buf>) {
    looped_moe4_rw_fwd_ragged(
        q_in,
        k_in,
        v_in,
        theta_qaks,
        router_logits,
        write_raw,
        beta_write_all,
        prev_step_bank,
        init_stream_bank,
        lambda_loop_all,
        loop_idx,
        None,
        final_stream_bank,
        batch,
        seq_len,
        n_heads,
        keep_bank_tape,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn looped_moe4_rw_fwd_ragged(
    q_in: &Buf,
    k_in: &Buf,
    v_in: &Buf,
    theta_qaks: &Buf,
    router_logits: &Buf,
    write_raw: &Buf,
    beta_write_all: &Buf,
    prev_step_bank: Option<&Buf>,
    init_stream_bank: Option<&Buf>,
    lambda_loop_all: &Buf,
    loop_idx: usize,
    ragged_offs: Option<(&G02RawDev, usize)>,
    mut final_stream_bank: Option<&mut Buf>,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    keep_bank_tape: bool,
) -> (Buf, Buf, Option<Buf>) {
    let mut y_out = Buf::uninit(batch * seq_len * n_heads * 16);
    let mut probs4 = Buf::uninit(batch * seq_len * 4);
    let bank_words = if crate::backend::is_fast_gemm() {
        2 * 256
    } else {
        4 * 256
    };
    let cap_toks = ragged_bank_cap_tokens(batch, seq_len, ragged_offs);
    let mut bank_opt = if keep_bank_tape {
        Some(Buf::uninit(cap_toks * n_heads * bank_words))
    } else {
        None
    };

    #[cfg(feature = "cuda")]
    unsafe {
        let prev_ptr = prev_step_bank
            .map(|b| b.as_ptr())
            .unwrap_or(std::ptr::null());
        let init_ptr = init_stream_bank
            .map(|b| b.as_ptr())
            .unwrap_or(std::ptr::null());
        let offs_ptr = ragged_offs
            .map(|(d, _)| d.as_i32())
            .unwrap_or(std::ptr::null());
        let bank_ptr = bank_opt
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        let final_ptr = final_stream_bank
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        galois02_cuda_looped_moe4_rw_fwd_f32(
            q_in.as_ptr(),
            k_in.as_ptr(),
            v_in.as_ptr(),
            theta_qaks.as_ptr(),
            router_logits.as_ptr(),
            write_raw.as_ptr(),
            beta_write_all.as_ptr().add(loop_idx * 4),
            prev_ptr,
            init_ptr,
            lambda_loop_all.as_ptr().add(loop_idx),
            offs_ptr,
            y_out.as_mut_ptr(),
            probs4.as_mut_ptr(),
            bank_ptr,
            final_ptr,
            batch as i32,
            seq_len as i32,
            n_heads as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q_in,
            k_in,
            v_in,
            theta_qaks,
            router_logits,
            write_raw,
            beta_write_all,
            prev_step_bank,
            init_stream_bank,
            lambda_loop_all,
            loop_idx,
            ragged_offs,
            &mut final_stream_bank,
            &mut y_out,
            &mut probs4,
            &mut bank_opt,
        );
        panic!("Galois-02 requires --features cuda");
    }

    (y_out, probs4, bank_opt)
}

#[allow(clippy::too_many_arguments)]
pub fn looped_moe4_rw_bwd(
    q_in: &Buf,
    k_in: &Buf,
    v_in: &Buf,
    theta_qaks: &Buf,
    probs4: &Buf,
    write_raw: &Buf,
    beta_write_all: &Buf,
    prev_step_bank: Option<&Buf>,
    init_stream_bank: Option<&Buf>,
    bank_out: &Buf,
    dy_out: &Buf,
    dbank_ext: Option<&Buf>,
    lambda_loop_all: &Buf,
    loop_idx: usize,
    dtheta_qaks: &mut Buf,
    dbeta_write_all: &mut Buf,
    dlambda_loop_all: &mut Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
) -> (Buf, Buf, Buf, Buf, Buf, Option<Buf>) {
    looped_moe4_rw_bwd_ragged(
        q_in,
        k_in,
        v_in,
        theta_qaks,
        probs4,
        write_raw,
        beta_write_all,
        prev_step_bank,
        init_stream_bank,
        bank_out,
        dy_out,
        dbank_ext,
        lambda_loop_all,
        loop_idx,
        None,
        dtheta_qaks,
        dbeta_write_all,
        dlambda_loop_all,
        batch,
        seq_len,
        n_heads,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn looped_moe4_rw_bwd_ragged(
    q_in: &Buf,
    k_in: &Buf,
    v_in: &Buf,
    theta_qaks: &Buf,
    probs4: &Buf,
    write_raw: &Buf,
    beta_write_all: &Buf,
    prev_step_bank: Option<&Buf>,
    init_stream_bank: Option<&Buf>,
    bank_out: &Buf,
    dy_out: &Buf,
    dbank_ext: Option<&Buf>,
    lambda_loop_all: &Buf,
    loop_idx: usize,
    ragged_offs: Option<(&G02RawDev, usize)>,
    dtheta_qaks: &mut Buf,
    dbeta_write_all: &mut Buf,
    dlambda_loop_all: &mut Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
) -> (Buf, Buf, Buf, Buf, Buf, Option<Buf>) {
    let total_vec = batch * seq_len * n_heads * 16;
    let mut dq_in = Buf::uninit(total_vec);
    let mut dk_in = Buf::uninit(total_vec);
    let mut dv_in = Buf::uninit(total_vec);
    let mut drouter_logits = Buf::uninit(batch * seq_len * 4);
    let mut dwrite_raw = Buf::uninit(batch * seq_len * n_heads);
    let bank_words = if crate::backend::is_fast_gemm() {
        2 * 256
    } else {
        4 * 256
    };
    let cap_toks = ragged_bank_cap_tokens(batch, seq_len, ragged_offs);
    let mut dprev_step_bank = if prev_step_bank.is_some() {
        Some(Buf::uninit(cap_toks * n_heads * bank_words))
    } else {
        None
    };

    #[cfg(feature = "cuda")]
    unsafe {
        let prev_ptr = prev_step_bank
            .map(|b| b.as_ptr())
            .unwrap_or(std::ptr::null());
        let init_ptr = init_stream_bank
            .map(|b| b.as_ptr())
            .unwrap_or(std::ptr::null());
        let ext_ptr = dbank_ext.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        let offs_ptr = ragged_offs
            .map(|(d, _)| d.as_i32())
            .unwrap_or(std::ptr::null());
        let dprev_ptr = dprev_step_bank
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        galois02_cuda_looped_moe4_rw_bwd_f32(
            q_in.as_ptr(),
            k_in.as_ptr(),
            v_in.as_ptr(),
            theta_qaks.as_ptr(),
            probs4.as_ptr(),
            write_raw.as_ptr(),
            beta_write_all.as_ptr().add(loop_idx * 4),
            prev_ptr,
            init_ptr,
            bank_out.as_ptr(),
            dy_out.as_ptr(),
            ext_ptr,
            lambda_loop_all.as_ptr().add(loop_idx),
            offs_ptr,
            dq_in.as_mut_ptr(),
            dk_in.as_mut_ptr(),
            dv_in.as_mut_ptr(),
            dtheta_qaks.as_mut_ptr(),
            drouter_logits.as_mut_ptr(),
            dwrite_raw.as_mut_ptr(),
            dbeta_write_all.as_mut_ptr().add(loop_idx * 4),
            dprev_ptr,
            dlambda_loop_all.as_mut_ptr().add(loop_idx),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q_in,
            k_in,
            v_in,
            theta_qaks,
            probs4,
            write_raw,
            beta_write_all,
            prev_step_bank,
            init_stream_bank,
            bank_out,
            dy_out,
            dbank_ext,
            lambda_loop_all,
            loop_idx,
            ragged_offs,
            dtheta_qaks,
            dbeta_write_all,
            dlambda_loop_all,
            &mut dq_in,
            &mut dk_in,
            &mut dv_in,
            &mut drouter_logits,
            &mut dwrite_raw,
            &mut dprev_step_bank,
        );
        panic!("Galois-02 requires --features cuda");
    }

    (
        dq_in,
        dk_in,
        dv_in,
        drouter_logits,
        dwrite_raw,
        dprev_step_bank,
    )
}

// =============================================================================
// Chinchilla-Breaker Safe FFI Wrappers (`SparseEngramTable` + `CtxDotGate` + `Rho-1`)
// =============================================================================

pub struct SparseEngramTable {
    #[cfg(feature = "cuda")]
    handle: *mut c_void,
    pub slots_per_head: usize,
    pub d_eng: usize,
}

unsafe impl Send for SparseEngramTable {}
unsafe impl Sync for SparseEngramTable {}

impl SparseEngramTable {
    pub fn new(slots_per_head: usize, d_eng: usize, init_std: f32, seed: u64) -> Self {
        assert!(slots_per_head.is_power_of_two() && slots_per_head >= 16);
        assert!(d_eng >= 8);
        #[cfg(feature = "cuda")]
        {
            let handle = unsafe {
                galois02_cuda_sparse_table_alloc(
                    slots_per_head as i32,
                    d_eng as i32,
                    init_std,
                    seed,
                )
            };
            Self {
                handle,
                slots_per_head,
                d_eng,
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (init_std, seed);
            panic!("Galois-02 requires --features cuda");
        }
    }

    #[inline]
    pub fn total_params(&self) -> usize {
        4 * self.slots_per_head * self.d_eng
    }

    #[inline]
    pub fn cat_dim(&self) -> usize {
        4 * self.d_eng
    }

    pub fn zero_grad_all(&mut self) {
        #[cfg(feature = "cuda")]
        unsafe {
            galois02_cuda_sparse_table_zero_grad(self.handle);
        }
    }

    pub fn get_w(&self, row: usize, d: usize) -> f32 {
        #[cfg(feature = "cuda")]
        unsafe {
            galois02_cuda_sparse_table_get_w(self.handle, row as i32, d as i32)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (row, d);
            0.0
        }
    }

    pub fn set_w(&mut self, row: usize, d: usize, val: f32) {
        #[cfg(feature = "cuda")]
        unsafe {
            galois02_cuda_sparse_table_set_w(self.handle, row as i32, d as i32, val);
        }
    }

    pub fn get_g(&self, row: usize, d: usize) -> f32 {
        #[cfg(feature = "cuda")]
        unsafe {
            galois02_cuda_sparse_table_get_g(self.handle, row as i32, d as i32)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (row, d);
            0.0
        }
    }

    pub fn dump_state(&self) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<u32>) {
        let n_elems = self.total_params();
        let n_rows = 4 * self.slots_per_head;
        let mut w = vec![0.0f32; n_elems];
        let mut m = vec![0.0f32; n_elems];
        let mut v = vec![0.0f32; n_elems];
        let mut upd = vec![0u32; n_rows];
        #[cfg(feature = "cuda")]
        unsafe {
            galois02_cuda_sparse_table_dump_state(
                self.handle,
                w.as_mut_ptr(),
                m.as_mut_ptr(),
                v.as_mut_ptr(),
                upd.as_mut_ptr(),
            );
        }
        (w, m, v, upd)
    }

    pub fn load_state(&mut self, w: &[f32], m: &[f32], v: &[f32], upd: &[u32]) {
        let n_elems = self.total_params();
        let n_rows = 4 * self.slots_per_head;
        assert_eq!(w.len(), n_elems);
        assert_eq!(m.len(), n_elems);
        assert_eq!(v.len(), n_elems);
        assert_eq!(upd.len(), n_rows);
        #[cfg(feature = "cuda")]
        unsafe {
            galois02_cuda_sparse_table_load_state(
                self.handle,
                w.as_ptr(),
                m.as_ptr(),
                v.as_ptr(),
                upd.as_ptr(),
            );
        }
    }

    pub fn forward_word4(
        &self,
        d_word_hashes: &G02RawDev,
        d_seq_word_offs: &G02RawDev,
        bsz: usize,
        nw: usize,
        mode_shifted: bool,
        keep_active_rows: bool,
    ) -> (Buf, Option<Buf>) {
        let mut out = Buf::uninit((nw * self.cat_dim()).max(1));
        let mut act = if keep_active_rows {
            Some(Buf::uninit((4 * nw).max(1)))
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        unsafe {
            let act_ptr = act
                .as_mut()
                .map(|b| b.as_mut_ptr() as *mut i32)
                .unwrap_or(std::ptr::null_mut());
            galois02_cuda_word_engram4_fwd_f32(
                self.handle,
                d_word_hashes.as_u64(),
                d_seq_word_offs.as_i32(),
                out.as_mut_ptr(),
                act_ptr,
                bsz as i32,
                nw as i32,
                if mode_shifted { 1 } else { 0 },
            );
        }
        (out, act)
    }

    pub fn forward_byte4_long(
        &self,
        d_targets_u8: &G02RawDev,
        d_seq_byte_offs: &G02RawDev,
        bsz: usize,
        nb: usize,
        keep_active_rows: bool,
    ) -> (Buf, Option<Buf>) {
        let mut out = Buf::uninit((nb * self.cat_dim()).max(1));
        let mut act = if keep_active_rows {
            Some(Buf::uninit((4 * nb).max(1)))
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        unsafe {
            let act_ptr = act
                .as_mut()
                .map(|b| b.as_mut_ptr() as *mut i32)
                .unwrap_or(std::ptr::null_mut());
            galois02_cuda_byte_engram4_long_fwd_f32(
                self.handle,
                d_targets_u8.as_u8(),
                d_seq_byte_offs.as_i32(),
                out.as_mut_ptr(),
                act_ptr,
                bsz as i32,
                nb as i32,
            );
        }
        (out, act)
    }

    pub fn backward_saved(&mut self, dout_cat: &Buf, active_rows_buf: &Buf, n_items: usize) {
        #[cfg(feature = "cuda")]
        unsafe {
            galois02_cuda_engram4_saved_bwd_f32(
                self.handle,
                dout_cat.as_ptr(),
                active_rows_buf.as_ptr() as *const i32,
                n_items as i32,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_sparse_adamw(
        &mut self,
        active_rows_buf: &Buf,
        n_refs: usize,
        cur_step: u32,
        lr: f32,
        wd: f32,
        beta1: f32,
        beta2: f32,
        max_row_rms: f32,
    ) {
        #[cfg(feature = "cuda")]
        unsafe {
            galois02_cuda_sparse_adamw_step_f32(
                self.handle,
                active_rows_buf.as_ptr() as *const i32,
                n_refs as i32,
                cur_step,
                lr,
                wd,
                beta1,
                beta2,
                max_row_rms,
            );
        }
    }
}

impl Drop for SparseEngramTable {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        unsafe {
            if !self.handle.is_null() {
                galois02_cuda_sparse_table_free(self.handle);
                self.handle = std::ptr::null_mut();
            }
        }
    }
}

pub fn ctx_dot_gate_fwd(
    h_norm: &Buf,
    k_proj: &Buf,
    v_proj: &Buf,
    b_gate: &Buf,
    parent_map: Option<&G02RawDev>,
    n_items: usize,
    dim: usize,
    keep_alpha: bool,
) -> (Buf, Option<Buf>) {
    let mut y_out = Buf::uninit((n_items * dim).max(1));
    let mut alpha_opt = if keep_alpha {
        Some(Buf::uninit(n_items.max(1)))
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    unsafe {
        let p_ptr = parent_map.map(|p| p.as_i32()).unwrap_or(std::ptr::null());
        let a_ptr = alpha_opt
            .as_mut()
            .map(|a| a.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        galois02_cuda_ctx_dot_gate_fwd_f32(
            h_norm.as_ptr(),
            k_proj.as_ptr(),
            v_proj.as_ptr(),
            b_gate.as_ptr(),
            p_ptr,
            y_out.as_mut_ptr(),
            a_ptr,
            n_items as i32,
            dim as i32,
        );
    }
    (y_out, alpha_opt)
}

#[allow(clippy::too_many_arguments)]
pub fn ctx_dot_gate_bwd(
    dy_out: &Buf,
    h_norm: &Buf,
    k_proj: &Buf,
    v_proj: &Buf,
    alpha_saved: &Buf,
    parent_map: Option<&G02RawDev>,
    db_gate: &mut Buf,
    n_ctx: usize,
    n_items: usize,
    dim: usize,
) -> (Buf, Buf, Buf) {
    let mut dh_norm = Buf::uninit((n_ctx * dim).max(1));
    let mut dk_proj = Buf::uninit((n_items * dim).max(1));
    let mut dv_proj = Buf::uninit((n_items * dim).max(1));
    #[cfg(feature = "cuda")]
    unsafe {
        let p_ptr = parent_map.map(|p| p.as_i32()).unwrap_or(std::ptr::null());
        galois02_cuda_ctx_dot_gate_bwd_f32(
            dy_out.as_ptr(),
            h_norm.as_ptr(),
            k_proj.as_ptr(),
            v_proj.as_ptr(),
            alpha_saved.as_ptr(),
            p_ptr,
            dh_norm.as_mut_ptr(),
            dk_proj.as_mut_ptr(),
            dv_proj.as_mut_ptr(),
            db_gate.as_mut_ptr(),
            n_ctx as i32,
            n_items as i32,
            dim as i32,
        );
    }
    (dh_norm, dk_proj, dv_proj)
}

pub fn nibble_per_byte_nll_u8(
    s_byte: &Buf,
    d_targets: &G02RawDev,
    d_dfa_states: &G02RawDev,
    w_hi: &Buf,
    w_lo: &Buf,
    dfa_penalty: f32,
    n_bytes: usize,
    d1: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; n_bytes];
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_nibble_per_byte_nll_u8(
            s_byte.as_ptr(),
            d_targets.as_u8(),
            d_dfa_states.as_u8(),
            w_hi.as_ptr(),
            w_lo.as_ptr(),
            dfa_penalty,
            out.as_mut_ptr(),
            n_bytes as i32,
            d1 as i32,
        );
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn nibble_dfa_rho1_ce_fwd_bwd(
    s_byte: &Buf,
    d_targets: &G02RawDev,
    d_dfa_states: &G02RawDev,
    w_hi: &Buf,
    w_lo: &Buf,
    d_ref_nll_u8: &G02RawDev,
    d_seq_boff: &G02RawDev,
    d_seq_woff: &G02RawDev,
    d_byte_to_w: &G02RawDev,
    dfa_penalty: f32,
    keep_frac: f32,
    w_floor: f32,
    bsz: usize,
    grads_opt: Option<(&mut Buf, &mut Buf)>,
    defer_nll_read: bool,
    want_weights: bool,
    n_bytes: usize,
    d1: usize,
) -> (f64, Option<Buf>, Option<Buf>) {
    let compute_grad = grads_opt.is_some();
    let mut ds_opt = if compute_grad {
        Some(Buf::uninit((n_bytes * d1).max(1)))
    } else {
        None
    };
    let mut w_opt = if want_weights {
        Some(Buf::uninit(n_bytes.max(1)))
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    let total_nll = unsafe {
        let ds_ptr = ds_opt
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        let (dwh_ptr, dwl_ptr) = match grads_opt {
            Some((dwh, dwl)) => (dwh.as_mut_ptr(), dwl.as_mut_ptr()),
            None => (std::ptr::null_mut(), std::ptr::null_mut()),
        };
        let w_ptr = w_opt
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        galois02_cuda_nibble_dfa_rho1_ce_fwd_bwd_f32(
            s_byte.as_ptr(),
            d_targets.as_u8(),
            d_dfa_states.as_u8(),
            w_hi.as_ptr(),
            w_lo.as_ptr(),
            d_ref_nll_u8.as_u8(),
            d_seq_boff.as_i32(),
            d_seq_woff.as_i32(),
            d_byte_to_w.as_i32(),
            dfa_penalty,
            keep_frac,
            w_floor,
            bsz as i32,
            if compute_grad { 1 } else { 0 },
            if defer_nll_read { 1 } else { 0 },
            ds_ptr,
            dwh_ptr,
            dwl_ptr,
            w_ptr,
            n_bytes as i32,
            d1 as i32,
        )
    };
    #[cfg(not(feature = "cuda"))]
    let total_nll = 0.0;
    (total_nll, ds_opt, w_opt)
}

#[allow(clippy::too_many_arguments)]
pub fn nibble_dfa_weighted_ce_fwd_bwd(
    s_byte: &Buf,
    d_targets: &G02RawDev,
    d_dfa_states: &G02RawDev,
    w_hi: &Buf,
    w_lo: &Buf,
    byte_weights: &Buf,
    dfa_penalty: f32,
    grads_opt: Option<(&mut Buf, &mut Buf)>,
    defer_nll_read: bool,
    n_bytes: usize,
    d1: usize,
) -> (f64, Option<Buf>) {
    let compute_grad = grads_opt.is_some();
    let mut ds_opt = if compute_grad {
        Some(Buf::uninit((n_bytes * d1).max(1)))
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    let total_nll = unsafe {
        let ds_ptr = ds_opt
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        let (dwh_ptr, dwl_ptr) = match grads_opt {
            Some((dwh, dwl)) => (dwh.as_mut_ptr(), dwl.as_mut_ptr()),
            None => (std::ptr::null_mut(), std::ptr::null_mut()),
        };
        galois02_cuda_nibble_dfa_weighted_ce_fwd_bwd_f32(
            s_byte.as_ptr(),
            d_targets.as_u8(),
            d_dfa_states.as_u8(),
            w_hi.as_ptr(),
            w_lo.as_ptr(),
            byte_weights.as_ptr(),
            dfa_penalty,
            if compute_grad { 1 } else { 0 },
            if defer_nll_read { 1 } else { 0 },
            ds_ptr,
            dwh_ptr,
            dwl_ptr,
            n_bytes as i32,
            d1 as i32,
        )
    };
    #[cfg(not(feature = "cuda"))]
    let total_nll = 0.0;
    (total_nll, ds_opt)
}

pub fn moe_zero_load() {
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_moe_zero_load();
    }
}

pub fn moe_invalidate_wcache() {
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_moe_invalidate_wcache();
    }
}

pub fn moe_clear_cache() {
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_moe_clear_cache();
    }
}

pub fn moe_read_load(n_blocks: usize, n_exp: usize) -> Vec<Vec<f32>> {
    let mut flat = vec![0.0f32; n_blocks * n_exp];
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_moe_read_load(flat.as_mut_ptr(), n_blocks as i32, n_exp as i32);
    }
    let mut out = Vec::with_capacity(n_blocks);
    for b in 0..n_blocks {
        out.push(flat[b * n_exp..(b + 1) * n_exp].to_vec());
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn moe_routed_top2_fwd(
    h2: &Buf,
    w_router: &Buf,
    router_bias: &Buf,
    w_up_exp: &Buf,
    w_down_exp: &Buf,
    y_inout: &mut Buf,
    ragged_offs: Option<&G02RawDev>,
    rows: usize,
    seq_len: usize,
    dim: usize,
    n_exp: usize,
    f_exp: usize,
    block_idx: usize,
    use_bf16: bool,
    keep_tape: bool,
    record_load: bool,
) -> Option<(usize, Buf, Buf, Buf, Buf)> {
    let mut top_idx_slot = Buf::uninit((rows * 4).max(1));
    let mut top_gate_sig = Buf::uninit((rows * 4).max(1));
    #[cfg(feature = "cuda")]
    let m_cap = unsafe {
        let offs_ptr = ragged_offs.map(|d| d.as_i32()).unwrap_or(std::ptr::null());
        galois02_cuda_moe_top2_route_f32(
            h2.as_ptr(),
            w_router.as_ptr(),
            router_bias.as_ptr(),
            offs_ptr,
            top_idx_slot.as_mut_ptr() as *mut i32,
            top_gate_sig.as_mut_ptr(),
            rows as i32,
            seq_len as i32,
            dim as i32,
            n_exp as i32,
            block_idx as i32,
            if record_load { 1 } else { 0 },
        ) as usize
    };
    #[cfg(not(feature = "cuda"))]
    let m_cap = 32usize;

    let u_elems = n_exp * m_cap * f_exp;
    let u_f32_len = if use_bf16 { (u_elems + 1) / 2 } else { u_elems };
    let mut u_tape = if keep_tape {
        Some(Buf::uninit(u_f32_len.max(1)))
    } else {
        None
    };
    let mut y_tape = if keep_tape {
        Some(Buf::uninit((n_exp * m_cap * dim).max(1)))
    } else {
        None
    };

    #[cfg(feature = "cuda")]
    unsafe {
        let u_ptr = u_tape
            .as_mut()
            .map(|b| b.as_mut_ptr() as *mut c_void)
            .unwrap_or(std::ptr::null_mut());
        let y_ptr = y_tape
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        galois02_cuda_moe_routed_exec_fwd(
            h2.as_ptr(),
            w_up_exp.as_ptr(),
            w_down_exp.as_ptr(),
            top_idx_slot.as_ptr() as *const i32,
            top_gate_sig.as_ptr(),
            y_inout.as_mut_ptr(),
            u_ptr,
            y_ptr,
            rows as i32,
            n_exp as i32,
            m_cap as i32,
            dim as i32,
            f_exp as i32,
            if use_bf16 { 1 } else { 0 },
            if keep_tape { 1 } else { 0 },
        );
    }

    if keep_tape {
        Some((
            m_cap,
            u_tape.unwrap(),
            y_tape.unwrap(),
            top_idx_slot,
            top_gate_sig,
        ))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
pub fn moe_routed_top2_bwd(
    dy_out: &Buf,
    h2: &Buf,
    w_router: &Buf,
    w_up_exp: &Buf,
    w_down_exp: &Buf,
    u_tape: &Buf,
    y_tape: &Buf,
    top_idx_slot: &Buf,
    top_gate_sig: &Buf,
    dh2_inout: &mut Buf,
    dw_router: &mut Buf,
    dw_up_exp: &mut Buf,
    dw_down_exp: &mut Buf,
    rows: usize,
    n_exp: usize,
    m_cap: usize,
    dim: usize,
    f_exp: usize,
    use_bf16: bool,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        galois02_cuda_moe_routed_exec_bwd(
            dy_out.as_ptr(),
            h2.as_ptr(),
            w_router.as_ptr(),
            w_up_exp.as_ptr(),
            w_down_exp.as_ptr(),
            u_tape.as_ptr() as *const c_void,
            y_tape.as_ptr(),
            top_idx_slot.as_ptr() as *const i32,
            top_gate_sig.as_ptr(),
            dh2_inout.as_mut_ptr(),
            dw_router.as_mut_ptr(),
            dw_up_exp.as_mut_ptr(),
            dw_down_exp.as_mut_ptr(),
            rows as i32,
            n_exp as i32,
            m_cap as i32,
            dim as i32,
            f_exp as i32,
            if use_bf16 { 1 } else { 0 },
        );
    }
}
