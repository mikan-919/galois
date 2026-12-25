//! Safe Rust FFI wrappers for `kernels/next/bi_uice.cu`.

use std::ffi::c_void;

use crate::backend::Buf;

use super::super::galois_02::ffi::{G02RawDev, TreeBatchDev};

#[cfg(feature = "cuda")]
extern "C" {
    fn biuice_cuda_warp_biscan_fwd_f32(
        uf_in: *const f32,
        ub_in: *const f32,
        alpha_f_raw: *const f32,
        alpha_b_raw: *const f32,
        f_init: *const f32,
        b_init: *const f32,
        blk_valid_len: *const i32,
        f_out: *mut f32,
        b_out: *mut f32,
        n_blks: i32,
        w_blk: i32,
        dim: i32,
    );

    fn biuice_cuda_warp_biscan_bwd_f32(
        uf_in: *const f32,
        ub_in: *const f32,
        alpha_f_raw: *const f32,
        alpha_b_raw: *const f32,
        f_init: *const f32,
        b_init: *const f32,
        f_out: *const f32,
        b_out: *const f32,
        df_out: *const f32,
        db_out: *const f32,
        blk_valid_len: *const i32,
        duf_out: *mut f32,
        dub_out: *mut f32,
        dalpha_f_raw: *mut f32,
        dalpha_b_raw: *mut f32,
        df_init_out: *mut f32,
        db_init_out: *mut f32,
        n_blks: i32,
        w_blk: i32,
        dim: i32,
    );

    fn biuice_cuda_unmasked_sdpa_fwd_f32(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        blk_valid_len: *const i32,
        out: *mut f32,
        lse: *mut f32,
        n_blks: i32,
        w_blk: i32,
        n_heads: i32,
        head_dim: i32,
        allow_bf16_flash64: i32,
    );

    fn biuice_cuda_unmasked_sdpa_bwd_f32(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *const f32,
        dout: *const f32,
        lse: *const f32,
        blk_valid_len: *const i32,
        dq: *mut f32,
        dk: *mut f32,
        dv: *mut f32,
        n_blks: i32,
        w_blk: i32,
        n_heads: i32,
        head_dim: i32,
    );

    fn biuice_cuda_damped_spin4_fwd_f32(
        z_prev: *const f32,
        c_prev: *const f32,
        op_raw: *const f32,
        eta_vec: *const f32,
        z_next_out: *mut f32,
        n_rows: i32,
        n_blocks: i32,
    );

    fn biuice_cuda_damped_spin4_bwd_f32(
        z_prev: *const f32,
        c_prev: *const f32,
        op_raw: *const f32,
        eta_vec: *const f32,
        dz_next: *const f32,
        dz_prev_out: *mut f32,
        dc_prev_out: *mut f32,
        dop_raw_out: *mut f32,
        deta_vec_out: *mut f32,
        n_rows: i32,
        n_blocks: i32,
    );

    fn biuice_cuda_conf_bce_fwd_bwd_ex_f32(
        z_pred_sg: *const f32,
        e_target_sg: *const f32,
        conf_logits: *const f32,
        valid_mask: *const f32,
        delta_ok: f32,
        loss_scale: f32,
        compute_grad: i32,
        read_stats: i32,
        conf_prob_out: *mut f32,
        dconf_logits_out: *mut f32,
        n_rows: i32,
        d3: i32,
    ) -> f64;

    fn biuice_cuda_past_bank_commit_blocks_f32(
        k_in: *const f32,
        v_in: *const f32,
        q_qaks_in: *const f32,
        theta_qaks: *const f32,
        router_logits: *const f32,
        write_raw: *const f32,
        beta_write: *const f32,
        init_bank: *const f32,
        blk_valid_len: *const i32,
        past_snaps_out: *mut f32,
        final_bank_out: *mut f32,
        bsz: i32,
        blks_per_seq: i32,
        w_blk: i32,
        n_heads: i32,
    );

    fn biuice_cuda_past_bank_ro_query_fwd_f32(
        q_in: *const f32,
        router_logits: *const f32,
        past_snaps: *const f32,
        blk_valid_len: *const i32,
        y_out: *mut f32,
        probs4_out: *mut f32,
        n_blks_tot: i32,
        w_blk: i32,
        n_heads: i32,
    );

    fn biuice_cuda_past_bank_ro_query_bwd_f32(
        q_in: *const f32,
        probs4: *const f32,
        past_snaps: *const f32,
        dy_out: *const f32,
        blk_valid_len: *const i32,
        dq_out: *mut f32,
        drouter_logits_out: *mut f32,
        dpast_snaps_out: *mut f32,
        n_blks_tot: i32,
        w_blk: i32,
        n_heads: i32,
    );

    fn biuice_cuda_block_umes_fwd_f32(
        q_read: *const f32,
        k_write: *const f32,
        v_write: *const f32,
        beta_raw: *const f32,
        slot_proto: *const f32,
        init_k: *const f32,
        init_v: *const f32,
        seq_macro_offs: *const i32,
        macro_word_offs: *const i32,
        y_copy: *mut f32,
        blk_hist_k: *mut f32,
        blk_hist_v: *mut f32,
        n_seq: i32,
        blks_per_seq: i32,
        w_blk: i32,
    );

    fn biuice_cuda_block_umes_bwd_f32(
        q_read: *const f32,
        k_write: *const f32,
        v_write: *const f32,
        beta_raw: *const f32,
        slot_proto: *const f32,
        blk_hist_k: *const f32,
        blk_hist_v: *const f32,
        dy_copy: *const f32,
        seq_macro_offs: *const i32,
        macro_word_offs: *const i32,
        dq_read: *mut f32,
        dk_write: *mut f32,
        dv_write: *mut f32,
        dbeta_raw: *mut f32,
        dslot_proto: *mut f32,
        dinit_k: *mut f32,
        dinit_v: *mut f32,
        n_seq: i32,
        blks_per_seq: i32,
        w_blk: i32,
        n_words: i32,
    );

    fn biuice_cuda_alloc_raw(n_bytes: usize) -> *mut c_void;
    fn biuice_cuda_upload_to_raw(dst_dev: *mut c_void, src_host: *const c_void, n_bytes: usize);
    fn biuice_cuda_download_from_raw(dst_host: *mut c_void, src_dev: *const c_void, n_bytes: usize);
    fn biuice_cuda_free_raw(dev_ptr: *mut c_void);

    fn biuice_cuda_slerp2_fwd_f32(
        a_in: *const f32,
        b_in: *const f32,
        alpha_in: *const f32,
        out: *mut f32,
        n_rows: i32,
        n_blocks: i32,
    );

    fn biuice_cuda_slerp2_bwd_f32(
        a_in: *const f32,
        b_in: *const f32,
        alpha_in: *const f32,
        dout: *const f32,
        da_out: *mut f32,
        db_out: *mut f32,
        n_rows: i32,
        n_blocks: i32,
    );

    fn biuice_cuda_shortcut_loss_fwd_bwd_ex_f32(
        z_pred: *const f32,
        z_target_sg: *const f32,
        weight_mask: *const f32,
        loss_scale: f32,
        compute_grad: i32,
        read_stats: i32,
        dz_pred_out: *mut f32,
        n_rows: i32,
        d3: i32,
    ) -> f64;

    fn biuice_cuda_clause32_embed_fwd_f32(
        tok_ids_u16: *const u16,
        clause_lens: *const i32,
        seam_prev3_u16: *const u16,
        tok_emb: *const f32,
        pos_emb: *const f32,
        len_emb: *const f32,
        z_subslots: *const f32,
        z_global: *const f32,
        seam_emb0: *const f32,
        seam_emb1: *const f32,
        seam_emb2: *const f32,
        x_out: *mut f32,
        n_clauses: i32,
        d1: i32,
    );

    fn biuice_cuda_clause32_embed_bwd_f32(
        tok_ids_u16: *const u16,
        clause_lens: *const i32,
        seam_prev3_u16: *const u16,
        dx_out: *const f32,
        dtok_emb: *mut f32,
        dpos_emb: *mut f32,
        dlen_emb: *mut f32,
        dz_subslots: *mut f32,
        dz_global: *mut f32,
        dseam_emb0: *mut f32,
        dseam_emb1: *mut f32,
        dseam_emb2: *mut f32,
        n_clauses: i32,
        d1: i32,
    );

    fn biuice_cuda_warp32x32_bi_attn_fwd_f32(
        qkv: *const f32,
        clause_lens: *const i32,
        out: *mut f32,
        lse_out: *mut f32,
        n_clauses: i32,
        n_heads: i32,
        rope_base: f32,
    );

    fn biuice_cuda_warp32x32_bi_attn_bwd_f32(
        qkv: *const f32,
        out: *const f32,
        dout: *const f32,
        lse: *const f32,
        clause_lens: *const i32,
        dqkv_out: *mut f32,
        n_clauses: i32,
        n_heads: i32,
        rope_base: f32,
    );

    fn biuice_cuda_masked_byte_ce_fwd_bwd_f32(
        logits256: *const f32,
        targets_u8: *const u8,
        slot_weights: *const f32,
        loss_scale: f32,
        norm_by_total_bytes: i32,
        compute_grad: i32,
        dlogits_out: *mut f32,
        stats4_host_out: *mut f64,
        total_slots: i32,
    );

    fn biuice_cuda_len32_ce_fwd_bwd_ex_f32(
        len_logits32: *const f32,
        target_lens: *const i32,
        valid_mask: *const f32,
        loss_scale: f32,
        compute_grad: i32,
        read_stats: i32,
        dlen_out: *mut f32,
        sum_nll_out: *mut f64,
        n_clauses: i32,
    ) -> f64;

    fn biuice_cuda_umes_state_read_f32(
        q_read: *const f32,
        state_k: *const f32,
        state_v: *const f32,
        y_out: *mut f32,
        bsz: i32,
        w_blk: i32,
    );

    fn biuice_cuda_umes_state_commit_f32(
        k_write: *const f32,
        v_write: *const f32,
        beta_raw: *const f32,
        slot_proto: *const f32,
        blk_valid_len: *const i32,
        state_k: *mut f32,
        state_v: *mut f32,
        bsz: i32,
        w_blk: i32,
    );

    fn biuice_cuda_predict_clause_lens_f32(
        len_logits32: *const f32,
        pinned_lens: *const i32,
        out_lens: *mut i32,
        init_tok_ids_u16: *mut u16,
        min_len: i32,
        max_len: i32,
        n_clauses: i32,
    );

    fn biuice_cuda_low_conf_remask_f32(
        logits256: *const f32,
        clause_lens: *const i32,
        remask_ratio: f32,
        temperature: f32,
        seed: u64,
        clauses_per_seq: i32,
        tok_ids_u16: *mut u16,
        seam_prev3_u16: *mut u16,
        n_clauses: i32,
    );

    fn biuice_cuda_utf8_clause_decode_f32(
        logits256: *const f32,
        clause_lens: *const i32,
        tok_ids_u16: *const u16,
        pinned_bytes32: *const u8,
        is_pinned_clause: *const u8,
        temperature: f32,
        seed: u64,
        out_bytes32: *mut u8,
        out_eff_lens: *mut i32,
        n_clauses: i32,
    );

    fn biuice_cuda_copy_d2d_f32(dst: *mut f32, src: *const f32, n_floats: usize);

    fn biuice_cuda_turbo_fourier_td_f32(
        t_in: *const f32,
        d_in: *const f32,
        feats_out: *mut f32,
        n_rows: i32,
    );

    fn biuice_cuda_turbo_mode_softmax_f32(
        logits: *const f32,
        probs_out: *mut f32,
        n_rows: i32,
        k_hyp: i32,
    );

    fn biuice_cuda_turbo_mode_one_hot_f32(
        logits: *const f32,
        one_hot_out: *mut f32,
        temperature: f32,
        seed: u64,
        n_rows: i32,
        k_hyp: i32,
    );

    fn biuice_cuda_turbo_sweep_update_f32(
        e0_pred: *const f32,
        conf_logits: *const f32,
        z_in_inout: *mut f32,
        z_sc_inout: *mut f32,
        t_cur_inout: *mut f32,
        d_cur_out: *mut f32,
        c_cur_inout: *mut f32,
        d_step: f32,
        lock_conf_thresh: f32,
        has_prev_sc: i32,
        is_last_sweep: i32,
        n_rows: i32,
        n_blocks: i32,
    );

    fn biuice_cuda_extract_block_tails_f32(
        z_blk: *const f32,
        f_init_out: *mut f32,
        bsz: i32,
        w_blk: i32,
        d3: i32,
    );

    fn biuice_cuda_shift_block_prev_f32(
        z_blk: *const f32,
        f_init: *const f32,
        z_prev_out: *mut f32,
        bsz: i32,
        w_blk: i32,
        d3: i32,
    );

    fn biuice_cuda_clause_compact_embed_fwd_f32(
        compact_meta_i32: *const i32,
        compact_tok_u16: *const u16,
        seam_prev3_u16: *const u16,
        tok_emb: *const f32,
        pos_emb: *const f32,
        len_emb: *const f32,
        z_subslots: *const f32,
        z_global: *const f32,
        seam_emb0: *const f32,
        seam_emb1: *const f32,
        seam_emb2: *const f32,
        x_out: *mut f32,
        n_act_pad: i32,
        d1: i32,
    );

    fn biuice_cuda_clause_compact_embed_bwd_f32(
        compact_tok_u16: *const u16,
        clause_b_offs: *const i32,
        seam_prev3_u16: *const u16,
        dx_out: *const f32,
        dtok_emb: *mut f32,
        dpos_emb: *mut f32,
        dlen_emb: *mut f32,
        dz_subslots: *mut f32,
        dz_global: *mut f32,
        dseam_emb0: *mut f32,
        dseam_emb1: *mut f32,
        dseam_emb2: *mut f32,
        n_clauses: i32,
        d1: i32,
    );

    fn biuice_cuda_warp32x32_compact_bi_attn_fwd_f32(
        qkv: *const f32,
        clause_b_offs: *const i32,
        out: *mut f32,
        lse_out: *mut f32,
        n_clauses: i32,
        n_heads: i32,
        rope_base: f32,
    );

    fn biuice_cuda_warp32x32_compact_bi_attn_bwd_f32(
        qkv: *const f32,
        out: *const f32,
        dout: *const f32,
        lse: *const f32,
        clause_b_offs: *const i32,
        dqkv_out: *mut f32,
        n_clauses: i32,
        n_heads: i32,
        rope_base: f32,
    );

    fn biuice_cuda_pack_canvas_and_finit_f32(
        e_src: *const f32,
        z_bos: *const f32,
        flat_to_slot: *const i32,
        blk_valid_len: *const i32,
        e_canvas_out: *mut f32,
        f_init_out: *mut f32,
        nm: i32,
        bsz: i32,
        blks_per_seq: i32,
        w_blk: i32,
        d3: i32,
    );

    fn biuice_cuda_tile_mu_canvas_f32(
        mu_sph: *const f32,
        mu_canvas_out: *mut f32,
        n_blks_tot: i32,
        w_blk: i32,
        d3: i32,
    );

    fn biuice_cuda_gather_z_surf_fwd_f32(
        z_sel_canvas: *const f32,
        e_true: *const f32,
        loss_w: *const f32,
        flat_to_slot: *const i32,
        z_surf_out: *mut f32,
        nm: i32,
        d3: i32,
    );

    fn biuice_cuda_scatter_dz_surf_bwd_f32(
        dz_surf_tot: *const f32,
        loss_w: *const f32,
        flat_to_slot: *const i32,
        dz_sel_canvas_out: *mut f32,
        de_true_out: *mut f32,
        nm: i32,
        n_rows_canvas: i32,
        d3: i32,
    );

    fn biuice_cuda_unpack_canvas_add_f32(
        da_canvas: *const f32,
        flat_to_slot: *const i32,
        de_true_inout: *mut f32,
        nm: i32,
        d3: i32,
    );

    fn biuice_cuda_reduce_dmu_blocks_f32(
        dmu_canvas: *const f32,
        dmu_sph_out: *mut f32,
        n_blks_tot: i32,
        w_blk: i32,
        max_w_blk: i32,
        d3: i32,
    );

    fn biuice_cuda_bpe_embed_fwd_f32(
        tok_ids_u16: *const u16,
        blk_valid_len: *const i32,
        tok_emb: *const f32,
        mask_emb: *const f32,
        pos_emb: *const f32,
        x_out: *mut f32,
        n_blks: i32,
        w_blk: i32,
        vocab_size: i32,
        dim: i32,
    );

    fn biuice_cuda_bpe_embed_bwd_f32(
        tok_ids_u16: *const u16,
        blk_valid_len: *const i32,
        dx_out: *const f32,
        dtok_emb: *mut f32,
        dmask_emb: *mut f32,
        dpos_emb: *mut f32,
        n_blks: i32,
        w_blk: i32,
        vocab_size: i32,
        dim: i32,
    );

    fn biuice_cuda_vocab_masked_ce_fwd_bwd_f32(
        logits: *const f32,
        targets_u16: *const u16,
        slot_weights: *const f32,
        loss_scale: f32,
        norm_by_total_bytes: i32,
        compute_grad: i32,
        dlogits_out: *mut f32,
        stats4_host_out: *mut f64,
        total_slots: i32,
        vocab_size: i32,
    );

    fn biuice_cuda_bpe_unmask_step_f32(
        logits: *const f32,
        tok_ids_u16_inout: *mut u16,
        cand_tok_scratch: *mut u16,
        cand_conf_scratch: *mut f32,
        blk_valid_len: *const i32,
        temperature: f32,
        seed: u64,
        steps_remaining: i32,
        n_blks: i32,
        w_blk: i32,
        vocab_size: i32,
    );

    fn biuice_cuda_masked_evidence_pool_fwd_f32(
        compact_tok_u16: *const u16,
        clause_b_offs: *const i32,
        obs_tok_emb: *const f32,
        obs_pos_emb: *const f32,
        h_obs_out: *mut f32,
        vis_frac_out: *mut f32,
        n_clauses: i32,
        d1: i32,
    );

    fn biuice_cuda_masked_evidence_pool_bwd_f32(
        compact_tok_u16: *const u16,
        clause_b_offs: *const i32,
        dh_obs: *const f32,
        dobs_tok_emb: *mut f32,
        dobs_pos_emb: *mut f32,
        n_clauses: i32,
        d1: i32,
    );

    fn biuice_cuda_pack_evidence_canvas_f32(
        mu_canvas: *const f32,
        e_obs: *const f32,
        vis_frac: *const f32,
        flat_to_slot: *const i32,
        max_alpha: f32,
        inv_sweeps: f32,
        e_obs_canvas_out: *mut f32,
        alpha_out: *mut f32,
        t_out: *mut f32,
        d_out: *mut f32,
        c_out: *mut f32,
        loss_w_out: *mut f32,
        valid_out: *mut f32,
        nm: i32,
        n_rows_canvas: i32,
        d3: i32,
    );

    fn biuice_cuda_gather_evidence_canvas_bwd_f32(
        de_obs_canvas: *const f32,
        flat_to_slot: *const i32,
        de_obs_out: *mut f32,
        nm: i32,
        d3: i32,
    );

    fn biuice_cuda_phase4_film_fwd_f32(
        h_base: *const f32,
        targets_u8: *const u8,
        compact_meta: *const i32,
        clause_lens: *const i32,
        gate_emb: *const f32,
        shift_emb: *const f32,
        h_coupled_out: *mut f32,
        tanh_g_out: *mut f32,
        total_rows: i32,
        d1: i32,
    );

    fn biuice_cuda_phase4_film_bwd_f32(
        dh_coupled: *const f32,
        h_base: *const f32,
        tanh_g: *const f32,
        targets_u8: *const u8,
        compact_meta: *const i32,
        clause_lens: *const i32,
        dh_base_out: *mut f32,
        dgate_emb: *mut f32,
        dshift_emb: *mut f32,
        total_rows: i32,
        d1: i32,
    );

    fn biuice_cuda_phase4_low_conf_remask_f32(
        h_base: *const f32,
        gate_emb: *const f32,
        shift_emb: *const f32,
        w_byte_head: *const f32,
        clause_lens: *const i32,
        remask_ratio: f32,
        temperature: f32,
        seed: u64,
        clauses_per_seq: i32,
        tok_ids_u16: *mut u16,
        seam_prev3_u16: *mut u16,
        n_clauses: i32,
        d1: i32,
    );

    fn biuice_cuda_phase4_utf8_decode_f32(
        h_base: *const f32,
        gate_emb: *const f32,
        shift_emb: *const f32,
        w_byte_head: *const f32,
        clause_lens: *const i32,
        tok_ids_u16: *const u16,
        pinned_bytes32: *const u8,
        is_pinned_clause: *const u8,
        temperature: f32,
        seed: u64,
        out_bytes32: *mut u8,
        out_eff_lens: *mut i32,
        n_clauses: i32,
        d1: i32,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn warp_biscan_fwd(
    uf_in: &Buf,
    ub_in: &Buf,
    alpha_f_raw: &Buf,
    alpha_b_raw: &Buf,
    f_init: Option<&Buf>,
    b_init: Option<&Buf>,
    blk_valid_len: Option<&G02RawDev>,
    n_blks: usize,
    w_blk: usize,
    dim: usize,
) -> (Buf, Buf) {
    let total = n_blks * w_blk * dim;
    assert_eq!(uf_in.len(), total);
    assert_eq!(ub_in.len(), total);
    assert_eq!(alpha_f_raw.len(), total);
    assert_eq!(alpha_b_raw.len(), total);

    let mut f_out = Buf::uninit(total);
    let mut b_out = Buf::uninit(total);
    #[cfg(feature = "cuda")]
    unsafe {
        let fi_ptr = f_init.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        let bi_ptr = b_init.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        let vl_ptr = blk_valid_len
            .map(|d| d.as_i32())
            .unwrap_or(std::ptr::null());
        biuice_cuda_warp_biscan_fwd_f32(
            uf_in.as_ptr(),
            ub_in.as_ptr(),
            alpha_f_raw.as_ptr(),
            alpha_b_raw.as_ptr(),
            fi_ptr,
            bi_ptr,
            vl_ptr,
            f_out.as_mut_ptr(),
            b_out.as_mut_ptr(),
            n_blks as i32,
            w_blk as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (f_init, b_init, blk_valid_len, &mut f_out, &mut b_out);
        panic!("Bi-UICE requires --features cuda");
    }
    (f_out, b_out)
}

#[allow(clippy::too_many_arguments)]
pub fn warp_biscan_bwd(
    uf_in: &Buf,
    ub_in: &Buf,
    alpha_f_raw: &Buf,
    alpha_b_raw: &Buf,
    f_init: Option<&Buf>,
    b_init: Option<&Buf>,
    f_out: &Buf,
    b_out: &Buf,
    df_out: &Buf,
    db_out: &Buf,
    blk_valid_len: Option<&G02RawDev>,
    want_init_grads: bool,
    n_blks: usize,
    w_blk: usize,
    dim: usize,
) -> (Buf, Buf, Buf, Buf, Option<Buf>, Option<Buf>) {
    let total = n_blks * w_blk * dim;
    let mut duf = Buf::uninit(total);
    let mut dub = Buf::uninit(total);
    let mut daf = Buf::uninit(total);
    let mut dab = Buf::uninit(total);
    let mut df_init = if want_init_grads && f_init.is_some() {
        Some(Buf::uninit(n_blks * dim))
    } else {
        None
    };
    let mut db_init = if want_init_grads && b_init.is_some() {
        Some(Buf::uninit(n_blks * dim))
    } else {
        None
    };

    #[cfg(feature = "cuda")]
    unsafe {
        let fi_ptr = f_init.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        let bi_ptr = b_init.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        let vl_ptr = blk_valid_len
            .map(|d| d.as_i32())
            .unwrap_or(std::ptr::null());
        let dfi_ptr = df_init
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        let dbi_ptr = db_init
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        biuice_cuda_warp_biscan_bwd_f32(
            uf_in.as_ptr(),
            ub_in.as_ptr(),
            alpha_f_raw.as_ptr(),
            alpha_b_raw.as_ptr(),
            fi_ptr,
            bi_ptr,
            f_out.as_ptr(),
            b_out.as_ptr(),
            df_out.as_ptr(),
            db_out.as_ptr(),
            vl_ptr,
            duf.as_mut_ptr(),
            dub.as_mut_ptr(),
            daf.as_mut_ptr(),
            dab.as_mut_ptr(),
            dfi_ptr,
            dbi_ptr,
            n_blks as i32,
            w_blk as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            uf_in,
            ub_in,
            alpha_f_raw,
            alpha_b_raw,
            f_out,
            b_out,
            df_out,
            db_out,
            blk_valid_len,
            &mut duf,
            &mut dub,
            &mut daf,
            &mut dab,
            &mut df_init,
            &mut db_init,
        );
        panic!("Bi-UICE requires --features cuda");
    }
    (duf, dub, daf, dab, df_init, db_init)
}

pub fn unmasked_sdpa_fwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    blk_valid_len: Option<&G02RawDev>,
    n_blks: usize,
    w_blk: usize,
    n_heads: usize,
    head_dim: usize,
    allow_bf16_flash64: bool,
) -> (Buf, Buf) {
    let total = n_blks * w_blk * n_heads * head_dim;
    assert_eq!(q.len(), total);
    assert_eq!(k.len(), total);
    assert_eq!(v.len(), total);
    let mut out = Buf::uninit(total);
    let mut lse = Buf::uninit(n_blks * w_blk * n_heads);
    #[cfg(feature = "cuda")]
    unsafe {
        let vl_ptr = blk_valid_len
            .map(|d| d.as_i32())
            .unwrap_or(std::ptr::null());
        biuice_cuda_unmasked_sdpa_fwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            vl_ptr,
            out.as_mut_ptr(),
            lse.as_mut_ptr(),
            n_blks as i32,
            w_blk as i32,
            n_heads as i32,
            head_dim as i32,
            i32::from(allow_bf16_flash64),
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (blk_valid_len, allow_bf16_flash64, &mut out, &mut lse);
        panic!("Bi-UICE requires --features cuda");
    }
    (out, lse)
}

#[allow(clippy::too_many_arguments)]
pub fn unmasked_sdpa_bwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    out: &Buf,
    dout: &Buf,
    lse: &Buf,
    blk_valid_len: Option<&G02RawDev>,
    n_blks: usize,
    w_blk: usize,
    n_heads: usize,
    head_dim: usize,
) -> (Buf, Buf, Buf) {
    let total = n_blks * w_blk * n_heads * head_dim;
    let mut dq = Buf::uninit(total);
    let mut dk = Buf::uninit(total);
    let mut dv = Buf::uninit(total);
    #[cfg(feature = "cuda")]
    unsafe {
        let vl_ptr = blk_valid_len
            .map(|d| d.as_i32())
            .unwrap_or(std::ptr::null());
        biuice_cuda_unmasked_sdpa_bwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            out.as_ptr(),
            dout.as_ptr(),
            lse.as_ptr(),
            vl_ptr,
            dq.as_mut_ptr(),
            dk.as_mut_ptr(),
            dv.as_mut_ptr(),
            n_blks as i32,
            w_blk as i32,
            n_heads as i32,
            head_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q,
            k,
            v,
            out,
            dout,
            lse,
            blk_valid_len,
            &mut dq,
            &mut dk,
            &mut dv,
        );
        panic!("Bi-UICE requires --features cuda");
    }
    (dq, dk, dv)
}

pub fn damped_spin4_fwd(
    z_prev: &Buf,
    c_prev: &Buf,
    op_raw: &Buf,
    eta_vec: &Buf,
    n_rows: usize,
    n_blocks: usize,
) -> Buf {
    assert_eq!(z_prev.len(), n_rows * n_blocks * 4);
    assert_eq!(c_prev.len(), n_rows);
    assert_eq!(op_raw.len(), n_rows * n_blocks * 10);
    assert_eq!(eta_vec.len(), n_blocks);
    let mut z_next = Buf::uninit(n_rows * n_blocks * 4);
    #[cfg(feature = "cuda")]
    unsafe {
        biuice_cuda_damped_spin4_fwd_f32(
            z_prev.as_ptr(),
            c_prev.as_ptr(),
            op_raw.as_ptr(),
            eta_vec.as_ptr(),
            z_next.as_mut_ptr(),
            n_rows as i32,
            n_blocks as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (z_prev, c_prev, op_raw, eta_vec, &mut z_next);
        panic!("Bi-UICE requires --features cuda");
    }
    z_next
}

pub fn damped_spin4_bwd(
    z_prev: &Buf,
    c_prev: &Buf,
    op_raw: &Buf,
    eta_vec: &Buf,
    dz_next: &Buf,
    deta_vec: &mut Buf,
    want_dc_prev: bool,
    n_rows: usize,
    n_blocks: usize,
) -> (Buf, Buf, Option<Buf>) {
    let mut dz_prev = Buf::uninit(n_rows * n_blocks * 4);
    let mut dop_raw = Buf::uninit(n_rows * n_blocks * 10);
    let mut dc_opt = if want_dc_prev {
        Some(Buf::zeros(n_rows))
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    unsafe {
        let dc_ptr = dc_opt
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        biuice_cuda_damped_spin4_bwd_f32(
            z_prev.as_ptr(),
            c_prev.as_ptr(),
            op_raw.as_ptr(),
            eta_vec.as_ptr(),
            dz_next.as_ptr(),
            dz_prev.as_mut_ptr(),
            dc_ptr,
            dop_raw.as_mut_ptr(),
            deta_vec.as_mut_ptr(),
            n_rows as i32,
            n_blocks as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            z_prev,
            c_prev,
            op_raw,
            eta_vec,
            dz_next,
            deta_vec,
            &mut dz_prev,
            &mut dop_raw,
            &mut dc_opt,
        );
        panic!("Bi-UICE requires --features cuda");
    }
    (dz_prev, dop_raw, dc_opt)
}

#[allow(clippy::too_many_arguments)]
pub fn conf_bce_fwd_bwd(
    z_pred_sg: &Buf,
    e_target_sg: &Buf,
    conf_logits: &Buf,
    valid_mask: Option<&Buf>,
    delta_ok: f32,
    loss_scale: f32,
    compute_grad: bool,
    n_rows: usize,
    d3: usize,
) -> (f64, Buf, Option<Buf>) {
    conf_bce_fwd_bwd_ex(
        z_pred_sg,
        e_target_sg,
        conf_logits,
        valid_mask,
        delta_ok,
        loss_scale,
        compute_grad,
        true,
        n_rows,
        d3,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn conf_bce_fwd_bwd_ex(
    z_pred_sg: &Buf,
    e_target_sg: &Buf,
    conf_logits: &Buf,
    valid_mask: Option<&Buf>,
    delta_ok: f32,
    loss_scale: f32,
    compute_grad: bool,
    read_stats: bool,
    n_rows: usize,
    d3: usize,
) -> (f64, Buf, Option<Buf>) {
    assert_eq!(z_pred_sg.len(), n_rows * d3);
    assert_eq!(e_target_sg.len(), n_rows * d3);
    assert_eq!(conf_logits.len(), n_rows);
    let mut conf_prob = Buf::uninit(n_rows);
    let mut dconf_opt = if compute_grad {
        Some(Buf::uninit(n_rows))
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    let loss = unsafe {
        let vm_ptr = valid_mask.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        let dc_ptr = dconf_opt
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        biuice_cuda_conf_bce_fwd_bwd_ex_f32(
            z_pred_sg.as_ptr(),
            e_target_sg.as_ptr(),
            conf_logits.as_ptr(),
            vm_ptr,
            delta_ok,
            loss_scale,
            i32::from(compute_grad),
            i32::from(read_stats),
            conf_prob.as_mut_ptr(),
            dc_ptr,
            n_rows as i32,
            d3 as i32,
        )
    };
    #[cfg(not(feature = "cuda"))]
    let loss = {
        let _ = (
            z_pred_sg,
            e_target_sg,
            conf_logits,
            valid_mask,
            delta_ok,
            loss_scale,
            read_stats,
            &mut conf_prob,
            &mut dconf_opt,
        );
        panic!("Bi-UICE requires --features cuda");
    };
    (loss, conf_prob, dconf_opt)
}

#[allow(clippy::too_many_arguments)]
pub fn past_bank_commit_blocks(
    k_in: &Buf,
    v_in: &Buf,
    q_qaks_in: &Buf,
    theta_qaks: &Buf,
    router_logits: &Buf,
    write_raw: &Buf,
    beta_write: &Buf,
    init_bank: Option<&Buf>,
    blk_valid_len: Option<&G02RawDev>,
    want_final_bank: bool,
    bsz: usize,
    blks_per_seq: usize,
    w_blk: usize,
    n_heads: usize,
) -> (Buf, Option<Buf>) {
    let n_blks_tot = bsz * blks_per_seq;
    let mut past_snaps = Buf::uninit(n_blks_tot * n_heads * 4 * 256);
    let mut final_bank = if want_final_bank {
        Some(Buf::uninit(bsz * n_heads * 4 * 256))
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    unsafe {
        let ib_ptr = init_bank.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        let vl_ptr = blk_valid_len
            .map(|d| d.as_i32())
            .unwrap_or(std::ptr::null());
        let fb_ptr = final_bank
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        biuice_cuda_past_bank_commit_blocks_f32(
            k_in.as_ptr(),
            v_in.as_ptr(),
            q_qaks_in.as_ptr(),
            theta_qaks.as_ptr(),
            router_logits.as_ptr(),
            write_raw.as_ptr(),
            beta_write.as_ptr(),
            ib_ptr,
            vl_ptr,
            past_snaps.as_mut_ptr(),
            fb_ptr,
            bsz as i32,
            blks_per_seq as i32,
            w_blk as i32,
            n_heads as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            k_in,
            v_in,
            q_qaks_in,
            theta_qaks,
            router_logits,
            write_raw,
            beta_write,
            init_bank,
            blk_valid_len,
            &mut past_snaps,
            &mut final_bank,
        );
        panic!("Bi-UICE requires --features cuda");
    }
    (past_snaps, final_bank)
}

pub fn past_bank_ro_query_fwd(
    q_in: &Buf,
    router_logits: &Buf,
    past_snaps: &Buf,
    blk_valid_len: Option<&G02RawDev>,
    n_blks_tot: usize,
    w_blk: usize,
    n_heads: usize,
) -> (Buf, Buf) {
    let mut y_out = Buf::uninit(n_blks_tot * w_blk * n_heads * 16);
    let mut probs4 = Buf::uninit(n_blks_tot * w_blk * 4);
    #[cfg(feature = "cuda")]
    unsafe {
        let vl_ptr = blk_valid_len
            .map(|d| d.as_i32())
            .unwrap_or(std::ptr::null());
        biuice_cuda_past_bank_ro_query_fwd_f32(
            q_in.as_ptr(),
            router_logits.as_ptr(),
            past_snaps.as_ptr(),
            vl_ptr,
            y_out.as_mut_ptr(),
            probs4.as_mut_ptr(),
            n_blks_tot as i32,
            w_blk as i32,
            n_heads as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q_in,
            router_logits,
            past_snaps,
            blk_valid_len,
            &mut y_out,
            &mut probs4,
        );
        panic!("Bi-UICE requires --features cuda");
    }
    (y_out, probs4)
}

#[allow(clippy::too_many_arguments)]
pub fn past_bank_ro_query_bwd(
    q_in: &Buf,
    probs4: &Buf,
    past_snaps: &Buf,
    dy_out: &Buf,
    blk_valid_len: Option<&G02RawDev>,
    n_blks_tot: usize,
    w_blk: usize,
    n_heads: usize,
) -> (Buf, Buf) {
    let mut dq = Buf::uninit(n_blks_tot * w_blk * n_heads * 16);
    let mut drouter = Buf::zeros(n_blks_tot * w_blk * 4);
    #[cfg(feature = "cuda")]
    unsafe {
        let vl_ptr = blk_valid_len
            .map(|d| d.as_i32())
            .unwrap_or(std::ptr::null());
        biuice_cuda_past_bank_ro_query_bwd_f32(
            q_in.as_ptr(),
            probs4.as_ptr(),
            past_snaps.as_ptr(),
            dy_out.as_ptr(),
            vl_ptr,
            dq.as_mut_ptr(),
            drouter.as_mut_ptr(),
            std::ptr::null_mut(),
            n_blks_tot as i32,
            w_blk as i32,
            n_heads as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q_in,
            probs4,
            past_snaps,
            dy_out,
            blk_valid_len,
            &mut dq,
            &mut drouter,
        );
        panic!("Bi-UICE requires --features cuda");
    }
    (dq, drouter)
}

pub struct BlockUmesTape {
    pub blk_hist_k: Buf,
    pub blk_hist_v: Buf,
    pub blks_per_seq: usize,
    pub w_blk: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn block_umes_fwd(
    q_read: &Buf,
    k_write: &Buf,
    v_write: &Buf,
    beta_raw: &Buf,
    slot_proto: &Buf,
    init_k: &Buf,
    init_v: &Buf,
    tdev: &TreeBatchDev,
    n_seq: usize,
    n_words: usize,
    blks_per_seq: usize,
    w_blk: usize,
    keep_tape: bool,
) -> (Buf, Option<BlockUmesTape>) {
    let mut y_copy = Buf::uninit(n_words * 64);
    let n_blks_tot = (n_seq * blks_per_seq).max(1);
    let mut hist_k = if keep_tape {
        Some(Buf::uninit(n_blks_tot * 4 * 32 * 16))
    } else {
        None
    };
    let mut hist_v = if keep_tape {
        Some(Buf::uninit(n_blks_tot * 4 * 32 * 16))
    } else {
        None
    };

    #[cfg(feature = "cuda")]
    unsafe {
        let hk_ptr = hist_k
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        let hv_ptr = hist_v
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        biuice_cuda_block_umes_fwd_f32(
            q_read.as_ptr(),
            k_write.as_ptr(),
            v_write.as_ptr(),
            beta_raw.as_ptr(),
            slot_proto.as_ptr(),
            init_k.as_ptr(),
            init_v.as_ptr(),
            tdev.seq_macro_offs.as_i32(),
            tdev.macro_word_offs.as_i32(),
            y_copy.as_mut_ptr(),
            hk_ptr,
            hv_ptr,
            n_seq as i32,
            blks_per_seq as i32,
            w_blk as i32,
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
            tdev,
            &mut y_copy,
            &mut hist_k,
            &mut hist_v,
        );
        panic!("Bi-UICE requires --features cuda");
    }

    let tape = match (hist_k, hist_v) {
        (Some(blk_hist_k), Some(blk_hist_v)) => Some(BlockUmesTape {
            blk_hist_k,
            blk_hist_v,
            blks_per_seq,
            w_blk,
        }),
        _ => None,
    };
    (y_copy, tape)
}

#[allow(clippy::too_many_arguments)]
pub fn block_umes_bwd(
    q_read: &Buf,
    k_write: &Buf,
    v_write: &Buf,
    beta_raw: &Buf,
    slot_proto: &Buf,
    tp: &BlockUmesTape,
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
        biuice_cuda_block_umes_bwd_f32(
            q_read.as_ptr(),
            k_write.as_ptr(),
            v_write.as_ptr(),
            beta_raw.as_ptr(),
            slot_proto.as_ptr(),
            tp.blk_hist_k.as_ptr(),
            tp.blk_hist_v.as_ptr(),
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
            tp.blks_per_seq as i32,
            tp.w_blk as i32,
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
            tp,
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
        panic!("Bi-UICE requires --features cuda");
    }
    (dq_read, dk_write, dv_write, dbeta_raw)
}

// =============================================================================
// Bi-UICE Turbo (v0.2) Safe Rust Wrappers
// =============================================================================

/// Mutable GPU raw device buffer (`u8`, `u16`, `i32`) for zero-copy integer/byte diffusion states.
pub struct BiRawDev {
    #[cfg(feature = "cuda")]
    ptr: *mut c_void,
    pub n_bytes: usize,
}

impl BiRawDev {
    pub fn zeros_bytes(n_bytes: usize) -> Self {
        #[cfg(feature = "cuda")]
        {
            let ptr = unsafe { biuice_cuda_alloc_raw(n_bytes) };
            Self { ptr, n_bytes }
        }
        #[cfg(not(feature = "cuda"))]
        {
            Self { n_bytes }
        }
    }

    pub fn from_u8(src: &[u8]) -> Self {
        let s = Self::zeros_bytes(src.len().max(1));
        #[cfg(feature = "cuda")]
        unsafe {
            if !src.is_empty() {
                biuice_cuda_upload_to_raw(s.ptr, src.as_ptr() as *const c_void, src.len());
            }
        }
        s
    }

    pub fn from_u16(src: &[u16]) -> Self {
        let nb = (src.len() * 2).max(2);
        let s = Self::zeros_bytes(nb);
        #[cfg(feature = "cuda")]
        unsafe {
            if !src.is_empty() {
                biuice_cuda_upload_to_raw(s.ptr, src.as_ptr() as *const c_void, src.len() * 2);
            }
        }
        s
    }

    pub fn from_i32(src: &[i32]) -> Self {
        let nb = (src.len() * 4).max(4);
        let s = Self::zeros_bytes(nb);
        #[cfg(feature = "cuda")]
        unsafe {
            if !src.is_empty() {
                biuice_cuda_upload_to_raw(s.ptr, src.as_ptr() as *const c_void, src.len() * 4);
            }
        }
        s
    }

    pub fn to_u8_vec(&self, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        #[cfg(feature = "cuda")]
        unsafe {
            if len > 0 {
                biuice_cuda_download_from_raw(
                    out.as_mut_ptr() as *mut c_void,
                    self.ptr,
                    len.min(self.n_bytes),
                );
            }
        }
        out
    }

    pub fn to_u16_vec(&self, len: usize) -> Vec<u16> {
        let mut out = vec![0u16; len];
        #[cfg(feature = "cuda")]
        unsafe {
            if len > 0 {
                biuice_cuda_download_from_raw(
                    out.as_mut_ptr() as *mut c_void,
                    self.ptr,
                    (len * 2).min(self.n_bytes),
                );
            }
        }
        out
    }

    pub fn to_i32_vec(&self, len: usize) -> Vec<i32> {
        let mut out = vec![0i32; len];
        #[cfg(feature = "cuda")]
        unsafe {
            if len > 0 {
                biuice_cuda_download_from_raw(
                    out.as_mut_ptr() as *mut c_void,
                    self.ptr,
                    (len * 4).min(self.n_bytes),
                );
            }
        }
        out
    }

    #[cfg(feature = "cuda")]
    #[inline]
    pub fn as_u8(&self) -> *const u8 {
        self.ptr as *const u8
    }
    #[cfg(feature = "cuda")]
    #[inline]
    pub fn as_mut_u8(&mut self) -> *mut u8 {
        self.ptr as *mut u8
    }
    #[cfg(feature = "cuda")]
    #[inline]
    pub fn as_u16(&self) -> *const u16 {
        self.ptr as *const u16
    }
    #[cfg(feature = "cuda")]
    #[inline]
    pub fn as_mut_u16(&mut self) -> *mut u16 {
        self.ptr as *mut u16
    }
    #[cfg(feature = "cuda")]
    #[inline]
    pub fn as_i32(&self) -> *const i32 {
        self.ptr as *const i32
    }
    #[cfg(feature = "cuda")]
    #[inline]
    pub fn as_mut_i32(&mut self) -> *mut i32 {
        self.ptr as *mut i32
    }
}

#[cfg(feature = "cuda")]
impl Drop for BiRawDev {
    fn drop(&mut self) {
        unsafe {
            biuice_cuda_free_raw(self.ptr);
        }
    }
}

pub fn slerp2_fwd(a_in: &Buf, b_in: &Buf, alpha_in: &Buf, n_rows: usize, n_blocks: usize) -> Buf {
    assert_eq!(a_in.len(), n_rows * n_blocks * 4);
    assert_eq!(b_in.len(), n_rows * n_blocks * 4);
    assert_eq!(alpha_in.len(), n_rows);
    let mut out = Buf::uninit(n_rows * n_blocks * 4);
    #[cfg(feature = "cuda")]
    unsafe {
        biuice_cuda_slerp2_fwd_f32(
            a_in.as_ptr(),
            b_in.as_ptr(),
            alpha_in.as_ptr(),
            out.as_mut_ptr(),
            n_rows as i32,
            n_blocks as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (a_in, b_in, alpha_in, &mut out);
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    out
}

pub fn slerp2_bwd(
    a_in: &Buf,
    b_in: &Buf,
    alpha_in: &Buf,
    dout: &Buf,
    want_da: bool,
    want_db: bool,
    n_rows: usize,
    n_blocks: usize,
) -> (Option<Buf>, Option<Buf>) {
    let mut da = if want_da {
        Some(Buf::uninit(n_rows * n_blocks * 4))
    } else {
        None
    };
    let mut db = if want_db {
        Some(Buf::uninit(n_rows * n_blocks * 4))
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    unsafe {
        let da_ptr = da
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        let db_ptr = db
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        biuice_cuda_slerp2_bwd_f32(
            a_in.as_ptr(),
            b_in.as_ptr(),
            alpha_in.as_ptr(),
            dout.as_ptr(),
            da_ptr,
            db_ptr,
            n_rows as i32,
            n_blocks as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (a_in, b_in, alpha_in, dout, &mut da, &mut db);
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    (da, db)
}

pub fn shortcut_loss_fwd_bwd(
    z_pred: &Buf,
    z_target_sg: &Buf,
    weight_mask: Option<&Buf>,
    loss_scale: f32,
    compute_grad: bool,
    n_rows: usize,
    d3: usize,
) -> (f64, Option<Buf>) {
    shortcut_loss_fwd_bwd_ex(
        z_pred,
        z_target_sg,
        weight_mask,
        loss_scale,
        compute_grad,
        true,
        n_rows,
        d3,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn shortcut_loss_fwd_bwd_ex(
    z_pred: &Buf,
    z_target_sg: &Buf,
    weight_mask: Option<&Buf>,
    loss_scale: f32,
    compute_grad: bool,
    read_stats: bool,
    n_rows: usize,
    d3: usize,
) -> (f64, Option<Buf>) {
    assert_eq!(z_pred.len(), n_rows * d3);
    assert_eq!(z_target_sg.len(), n_rows * d3);
    let mut dz = if compute_grad {
        Some(Buf::uninit(n_rows * d3))
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    let loss = unsafe {
        let wm_ptr = weight_mask.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        let dz_ptr = dz
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        biuice_cuda_shortcut_loss_fwd_bwd_ex_f32(
            z_pred.as_ptr(),
            z_target_sg.as_ptr(),
            wm_ptr,
            loss_scale,
            i32::from(compute_grad),
            i32::from(read_stats),
            dz_ptr,
            n_rows as i32,
            d3 as i32,
        )
    };
    #[cfg(not(feature = "cuda"))]
    let loss = {
        let _ = (
            z_pred,
            z_target_sg,
            weight_mask,
            loss_scale,
            read_stats,
            &mut dz,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    };
    (loss, dz)
}

#[allow(clippy::too_many_arguments)]
pub fn clause32_embed_fwd(
    tok_ids_u16: &BiRawDev,
    clause_lens: &BiRawDev,
    seam_prev3_u16: Option<&BiRawDev>,
    tok_emb: &Buf,
    pos_emb: &Buf,
    len_emb: &Buf,
    z_subslots: &Buf,
    z_global: &Buf,
    seam_emb0: &Buf,
    seam_emb1: &Buf,
    seam_emb2: &Buf,
    n_clauses: usize,
    d1: usize,
) -> Buf {
    assert_eq!(tok_emb.len(), 257 * d1);
    assert_eq!(pos_emb.len(), 32 * d1);
    assert_eq!(len_emb.len(), 32 * d1);
    assert_eq!(z_subslots.len(), n_clauses * 8 * d1);
    assert_eq!(z_global.len(), n_clauses * d1);
    let mut x_out = Buf::uninit(n_clauses * 32 * d1);
    #[cfg(feature = "cuda")]
    unsafe {
        let sm_ptr = seam_prev3_u16
            .map(|s| s.as_u16())
            .unwrap_or(std::ptr::null());
        biuice_cuda_clause32_embed_fwd_f32(
            tok_ids_u16.as_u16(),
            clause_lens.as_i32(),
            sm_ptr,
            tok_emb.as_ptr(),
            pos_emb.as_ptr(),
            len_emb.as_ptr(),
            z_subslots.as_ptr(),
            z_global.as_ptr(),
            seam_emb0.as_ptr(),
            seam_emb1.as_ptr(),
            seam_emb2.as_ptr(),
            x_out.as_mut_ptr(),
            n_clauses as i32,
            d1 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            tok_ids_u16,
            clause_lens,
            seam_prev3_u16,
            seam_emb0,
            seam_emb1,
            seam_emb2,
            &mut x_out,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    x_out
}

#[allow(clippy::too_many_arguments)]
pub fn clause32_embed_bwd(
    tok_ids_u16: &BiRawDev,
    clause_lens: &BiRawDev,
    seam_prev3_u16: Option<&BiRawDev>,
    dx_out: &Buf,
    dtok_emb: &mut Buf,
    dpos_emb: &mut Buf,
    dlen_emb: &mut Buf,
    dseam_emb0: &mut Buf,
    dseam_emb1: &mut Buf,
    dseam_emb2: &mut Buf,
    n_clauses: usize,
    d1: usize,
) -> (Buf, Buf) {
    let mut dz_subslots = Buf::uninit(n_clauses * 8 * d1);
    let mut dz_global = Buf::uninit(n_clauses * d1);
    #[cfg(feature = "cuda")]
    unsafe {
        let sm_ptr = seam_prev3_u16
            .map(|s| s.as_u16())
            .unwrap_or(std::ptr::null());
        biuice_cuda_clause32_embed_bwd_f32(
            tok_ids_u16.as_u16(),
            clause_lens.as_i32(),
            sm_ptr,
            dx_out.as_ptr(),
            dtok_emb.as_mut_ptr(),
            dpos_emb.as_mut_ptr(),
            dlen_emb.as_mut_ptr(),
            dz_subslots.as_mut_ptr(),
            dz_global.as_mut_ptr(),
            dseam_emb0.as_mut_ptr(),
            dseam_emb1.as_mut_ptr(),
            dseam_emb2.as_mut_ptr(),
            n_clauses as i32,
            d1 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            tok_ids_u16,
            clause_lens,
            seam_prev3_u16,
            dx_out,
            dtok_emb,
            dpos_emb,
            dlen_emb,
            dseam_emb0,
            dseam_emb1,
            dseam_emb2,
            &mut dz_subslots,
            &mut dz_global,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    (dz_subslots, dz_global)
}

pub fn warp32x32_bi_attn_fwd(
    qkv: &Buf,
    clause_lens: &BiRawDev,
    n_clauses: usize,
    n_heads: usize,
    rope_base: f32,
    keep_lse: bool,
) -> (Buf, Option<Buf>) {
    let d1 = n_heads * 32;
    assert_eq!(qkv.len(), n_clauses * 32 * 3 * d1);
    let mut out = Buf::uninit(n_clauses * 32 * d1);
    let mut lse = if keep_lse {
        Some(Buf::uninit(n_clauses * 32 * n_heads))
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    unsafe {
        let lse_ptr = lse
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        biuice_cuda_warp32x32_bi_attn_fwd_f32(
            qkv.as_ptr(),
            clause_lens.as_i32(),
            out.as_mut_ptr(),
            lse_ptr,
            n_clauses as i32,
            n_heads as i32,
            rope_base,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (clause_lens, rope_base, &mut out, &mut lse);
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    (out, lse)
}

pub fn warp32x32_bi_attn_bwd(
    qkv: &Buf,
    out: &Buf,
    dout: &Buf,
    lse: &Buf,
    clause_lens: &BiRawDev,
    n_clauses: usize,
    n_heads: usize,
    rope_base: f32,
) -> Buf {
    let d1 = n_heads * 32;
    let mut dqkv = Buf::uninit(n_clauses * 32 * 3 * d1);
    #[cfg(feature = "cuda")]
    unsafe {
        biuice_cuda_warp32x32_bi_attn_bwd_f32(
            qkv.as_ptr(),
            out.as_ptr(),
            dout.as_ptr(),
            lse.as_ptr(),
            clause_lens.as_i32(),
            dqkv.as_mut_ptr(),
            n_clauses as i32,
            n_heads as i32,
            rope_base,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (qkv, out, dout, lse, clause_lens, rope_base, &mut dqkv);
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    dqkv
}

/// Returns `([sum_weighted_nll, sum_weight, sum_raw_nll, cnt_masked], Option<dlogits>)`.
pub fn masked_byte_ce_fwd_bwd(
    logits256: &Buf,
    targets_u8: &BiRawDev,
    slot_weights: &Buf,
    loss_scale: f32,
    norm_by_total_bytes: Option<usize>,
    compute_grad: bool,
    total_slots: usize,
) -> ([f64; 4], Option<Buf>) {
    masked_byte_ce_fwd_bwd_ex(
        logits256,
        targets_u8,
        slot_weights,
        loss_scale,
        norm_by_total_bytes,
        compute_grad,
        true,
        total_slots,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn masked_byte_ce_fwd_bwd_ex(
    logits256: &Buf,
    targets_u8: &BiRawDev,
    slot_weights: &Buf,
    loss_scale: f32,
    norm_by_total_bytes: Option<usize>,
    compute_grad: bool,
    read_stats: bool,
    total_slots: usize,
) -> ([f64; 4], Option<Buf>) {
    assert_eq!(logits256.len(), total_slots * 256);
    assert_eq!(slot_weights.len(), total_slots);
    let mut stats = [0.0f64; 4];
    let mut dlogits = if compute_grad {
        Some(Buf::uninit(total_slots * 256))
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    unsafe {
        let dl_ptr = dlogits
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        let st_ptr = if read_stats {
            stats.as_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        let nb = norm_by_total_bytes.unwrap_or(0) as i32;
        biuice_cuda_masked_byte_ce_fwd_bwd_f32(
            logits256.as_ptr(),
            targets_u8.as_u8(),
            slot_weights.as_ptr(),
            loss_scale,
            nb,
            i32::from(compute_grad),
            dl_ptr,
            st_ptr,
            total_slots as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            targets_u8,
            loss_scale,
            norm_by_total_bytes,
            read_stats,
            &mut stats,
            &mut dlogits,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    (stats, dlogits)
}

/// Returns `(mean_len_nll, sum_len_nll, Option<dlen_logits32>)`.
pub fn len32_ce_fwd_bwd(
    len_logits32: &Buf,
    target_lens: &BiRawDev,
    valid_mask: Option<&Buf>,
    loss_scale: f32,
    compute_grad: bool,
    n_clauses: usize,
) -> (f64, f64, Option<Buf>) {
    len32_ce_fwd_bwd_ex(
        len_logits32,
        target_lens,
        valid_mask,
        loss_scale,
        compute_grad,
        true,
        n_clauses,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn len32_ce_fwd_bwd_ex(
    len_logits32: &Buf,
    target_lens: &BiRawDev,
    valid_mask: Option<&Buf>,
    loss_scale: f32,
    compute_grad: bool,
    read_stats: bool,
    n_clauses: usize,
) -> (f64, f64, Option<Buf>) {
    assert_eq!(len_logits32.len(), n_clauses * 32);
    let mut sum_nll = 0.0f64;
    let mut dlen = if compute_grad {
        Some(Buf::uninit(n_clauses * 32))
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    let mean_nll = unsafe {
        let vm_ptr = valid_mask.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        let dl_ptr = dlen
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        biuice_cuda_len32_ce_fwd_bwd_ex_f32(
            len_logits32.as_ptr(),
            target_lens.as_i32(),
            vm_ptr,
            loss_scale,
            i32::from(compute_grad),
            i32::from(read_stats),
            dl_ptr,
            &mut sum_nll as *mut f64,
            n_clauses as i32,
        )
    };
    #[cfg(not(feature = "cuda"))]
    let mean_nll = {
        let _ = (
            target_lens,
            valid_mask,
            loss_scale,
            read_stats,
            &mut sum_nll,
            &mut dlen,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    };
    (mean_nll, sum_nll, dlen)
}

/// Clause-level Block-Boundary 128-slot `U-MES-KV` forward (`1` item per macro-clause!).
#[allow(clippy::too_many_arguments)]
pub fn clause_block_umes_fwd(
    q_read: &Buf,
    k_write: &Buf,
    v_write: &Buf,
    beta_raw: &Buf,
    slot_proto: &Buf,
    init_k: &Buf,
    init_v: &Buf,
    seq_macro_offs_dev: &BiRawDev,
    identity_macro_offs_dev: &BiRawDev,
    n_seq: usize,
    n_clauses: usize,
    blks_per_seq: usize,
    w_blk: usize,
    keep_tape: bool,
) -> (Buf, Option<BlockUmesTape>) {
    let mut y_copy = Buf::uninit(n_clauses * 64);
    let n_blks_tot = (n_seq * blks_per_seq).max(1);
    let mut hist_k = if keep_tape {
        Some(Buf::uninit(n_blks_tot * 4 * 32 * 16))
    } else {
        None
    };
    let mut hist_v = if keep_tape {
        Some(Buf::uninit(n_blks_tot * 4 * 32 * 16))
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    unsafe {
        let hk_ptr = hist_k
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        let hv_ptr = hist_v
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        biuice_cuda_block_umes_fwd_f32(
            q_read.as_ptr(),
            k_write.as_ptr(),
            v_write.as_ptr(),
            beta_raw.as_ptr(),
            slot_proto.as_ptr(),
            init_k.as_ptr(),
            init_v.as_ptr(),
            seq_macro_offs_dev.as_i32(),
            identity_macro_offs_dev.as_i32(),
            y_copy.as_mut_ptr(),
            hk_ptr,
            hv_ptr,
            n_seq as i32,
            blks_per_seq as i32,
            w_blk as i32,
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
            seq_macro_offs_dev,
            identity_macro_offs_dev,
            &mut y_copy,
            &mut hist_k,
            &mut hist_v,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    let tape = match (hist_k, hist_v) {
        (Some(blk_hist_k), Some(blk_hist_v)) => Some(BlockUmesTape {
            blk_hist_k,
            blk_hist_v,
            blks_per_seq,
            w_blk,
        }),
        _ => None,
    };
    (y_copy, tape)
}

#[allow(clippy::too_many_arguments)]
pub fn clause_block_umes_bwd(
    q_read: &Buf,
    k_write: &Buf,
    v_write: &Buf,
    beta_raw: &Buf,
    slot_proto: &Buf,
    tp: &BlockUmesTape,
    dy_copy: &Buf,
    seq_macro_offs_dev: &BiRawDev,
    identity_macro_offs_dev: &BiRawDev,
    dslot_proto: &mut Buf,
    dinit_k: &mut Buf,
    dinit_v: &mut Buf,
    n_seq: usize,
    n_clauses: usize,
) -> (Buf, Buf, Buf, Buf) {
    let mut dq_read = Buf::uninit(n_clauses * 64);
    let mut dk_write = Buf::uninit(n_clauses * 64);
    let mut dv_write = Buf::uninit(n_clauses * 64);
    let mut dbeta_raw = Buf::uninit(n_clauses * 4);
    #[cfg(feature = "cuda")]
    unsafe {
        biuice_cuda_block_umes_bwd_f32(
            q_read.as_ptr(),
            k_write.as_ptr(),
            v_write.as_ptr(),
            beta_raw.as_ptr(),
            slot_proto.as_ptr(),
            tp.blk_hist_k.as_ptr(),
            tp.blk_hist_v.as_ptr(),
            dy_copy.as_ptr(),
            seq_macro_offs_dev.as_i32(),
            identity_macro_offs_dev.as_i32(),
            dq_read.as_mut_ptr(),
            dk_write.as_mut_ptr(),
            dv_write.as_mut_ptr(),
            dbeta_raw.as_mut_ptr(),
            dslot_proto.as_mut_ptr(),
            dinit_k.as_mut_ptr(),
            dinit_v.as_mut_ptr(),
            n_seq as i32,
            tp.blks_per_seq as i32,
            tp.w_blk as i32,
            n_clauses as i32,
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
            tp,
            dy_copy,
            seq_macro_offs_dev,
            identity_macro_offs_dev,
            dslot_proto,
            dinit_k,
            dinit_v,
            n_seq,
            &mut dq_read,
            &mut dk_write,
            &mut dv_write,
            &mut dbeta_raw,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    (dq_read, dk_write, dv_write, dbeta_raw)
}

pub fn umes_state_read(
    q_read: &Buf,
    state_k: &Buf,
    state_v: &Buf,
    bsz: usize,
    w_blk: usize,
) -> Buf {
    assert_eq!(q_read.len(), bsz * w_blk * 64);
    assert_eq!(state_k.len(), bsz * 4 * 32 * 16);
    assert_eq!(state_v.len(), bsz * 4 * 32 * 16);
    let mut y_out = Buf::uninit(bsz * w_blk * 64);
    #[cfg(feature = "cuda")]
    unsafe {
        biuice_cuda_umes_state_read_f32(
            q_read.as_ptr(),
            state_k.as_ptr(),
            state_v.as_ptr(),
            y_out.as_mut_ptr(),
            bsz as i32,
            w_blk as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = &mut y_out;
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    y_out
}

pub fn umes_state_commit(
    k_write: &Buf,
    v_write: &Buf,
    beta_raw: &Buf,
    slot_proto: &Buf,
    blk_valid_len: Option<&G02RawDev>,
    state_k: &mut Buf,
    state_v: &mut Buf,
    bsz: usize,
    w_blk: usize,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        let vl_ptr = blk_valid_len
            .map(|d| d.as_i32())
            .unwrap_or(std::ptr::null());
        biuice_cuda_umes_state_commit_f32(
            k_write.as_ptr(),
            v_write.as_ptr(),
            beta_raw.as_ptr(),
            slot_proto.as_ptr(),
            vl_ptr,
            state_k.as_mut_ptr(),
            state_v.as_mut_ptr(),
            bsz as i32,
            w_blk as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            k_write,
            v_write,
            beta_raw,
            slot_proto,
            blk_valid_len,
            state_k,
            state_v,
            bsz,
            w_blk,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
}

pub fn predict_clause_lens_gpu(
    len_logits32: &Buf,
    pinned_lens: Option<&BiRawDev>,
    min_len: usize,
    max_len: usize,
    n_clauses: usize,
) -> (BiRawDev, BiRawDev) {
    assert_eq!(len_logits32.len(), n_clauses * 32);
    let mut out_lens = BiRawDev::zeros_bytes((n_clauses * 4).max(4));
    let mut init_toks = BiRawDev::zeros_bytes((n_clauses * 32 * 2).max(4));
    #[cfg(feature = "cuda")]
    unsafe {
        let pl_ptr = pinned_lens.map(|p| p.as_i32()).unwrap_or(std::ptr::null());
        biuice_cuda_predict_clause_lens_f32(
            len_logits32.as_ptr(),
            pl_ptr,
            out_lens.as_mut_i32(),
            init_toks.as_mut_u16(),
            min_len as i32,
            max_len as i32,
            n_clauses as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (pinned_lens, min_len, max_len, &mut out_lens, &mut init_toks);
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    (out_lens, init_toks)
}

#[allow(clippy::too_many_arguments)]
pub fn low_conf_remask_gpu(
    logits256: &Buf,
    clause_lens: &BiRawDev,
    remask_ratio: f32,
    temperature: f32,
    seed: u64,
    clauses_per_seq: usize,
    tok_ids_u16: &mut BiRawDev,
    seam_prev3_u16: Option<&mut BiRawDev>,
    n_clauses: usize,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        let sm_ptr = seam_prev3_u16
            .map(|s| s.as_mut_u16())
            .unwrap_or(std::ptr::null_mut());
        biuice_cuda_low_conf_remask_f32(
            logits256.as_ptr(),
            clause_lens.as_i32(),
            remask_ratio,
            temperature,
            seed,
            clauses_per_seq as i32,
            tok_ids_u16.as_mut_u16(),
            sm_ptr,
            n_clauses as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            logits256,
            clause_lens,
            remask_ratio,
            temperature,
            seed,
            clauses_per_seq,
            tok_ids_u16,
            seam_prev3_u16,
            n_clauses,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
}

#[allow(clippy::too_many_arguments)]
pub fn utf8_clause_decode_gpu(
    logits256: &Buf,
    clause_lens: &BiRawDev,
    tok_ids_u16: Option<&BiRawDev>,
    pinned_bytes32: Option<&BiRawDev>,
    is_pinned_clause: Option<&BiRawDev>,
    temperature: f32,
    seed: u64,
    n_clauses: usize,
) -> (BiRawDev, BiRawDev) {
    assert_eq!(logits256.len(), n_clauses * 32 * 256);
    let mut out_bytes32 = BiRawDev::zeros_bytes((n_clauses * 32).max(4));
    let mut out_eff_lens = BiRawDev::zeros_bytes((n_clauses * 4).max(4));
    #[cfg(feature = "cuda")]
    unsafe {
        let tk_ptr = tok_ids_u16.map(|t| t.as_u16()).unwrap_or(std::ptr::null());
        let pb_ptr = pinned_bytes32
            .map(|p| p.as_u8())
            .unwrap_or(std::ptr::null());
        let ip_ptr = is_pinned_clause
            .map(|p| p.as_u8())
            .unwrap_or(std::ptr::null());
        biuice_cuda_utf8_clause_decode_f32(
            logits256.as_ptr(),
            clause_lens.as_i32(),
            tk_ptr,
            pb_ptr,
            ip_ptr,
            temperature,
            seed,
            out_bytes32.as_mut_u8(),
            out_eff_lens.as_mut_i32(),
            n_clauses as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            clause_lens,
            tok_ids_u16,
            pinned_bytes32,
            is_pinned_clause,
            temperature,
            seed,
            &mut out_bytes32,
            &mut out_eff_lens,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    (out_bytes32, out_eff_lens)
}

pub fn copy_d2d_slice(dst: &mut Buf, dst_off: usize, src: &Buf, src_off: usize, n_floats: usize) {
    assert!(dst_off + n_floats <= dst.len());
    assert!(src_off + n_floats <= src.len());
    #[cfg(feature = "cuda")]
    unsafe {
        biuice_cuda_copy_d2d_f32(
            dst.as_mut_ptr().add(dst_off),
            src.as_ptr().add(src_off),
            n_floats,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dst, dst_off, src, src_off, n_floats);
        panic!("Bi-UICE Turbo requires --features cuda");
    }
}

pub fn turbo_fourier_td_gpu(t_in: &Buf, d_in: &Buf, n_rows: usize) -> Buf {
    assert_eq!(t_in.len(), n_rows);
    assert_eq!(d_in.len(), n_rows);
    let mut out = Buf::uninit(n_rows * 16);
    #[cfg(feature = "cuda")]
    unsafe {
        biuice_cuda_turbo_fourier_td_f32(
            t_in.as_ptr(),
            d_in.as_ptr(),
            out.as_mut_ptr(),
            n_rows as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = &mut out;
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    out
}

pub fn turbo_mode_softmax_gpu(logits: &Buf, n_rows: usize, k_hyp: usize) -> Buf {
    assert_eq!(logits.len(), n_rows * k_hyp);
    let mut probs = Buf::uninit(n_rows * k_hyp);
    #[cfg(feature = "cuda")]
    unsafe {
        biuice_cuda_turbo_mode_softmax_f32(
            logits.as_ptr(),
            probs.as_mut_ptr(),
            n_rows as i32,
            k_hyp as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = &mut probs;
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    probs
}

pub fn turbo_mode_one_hot_gpu(
    logits: &Buf,
    temperature: f32,
    seed: u64,
    n_rows: usize,
    k_hyp: usize,
) -> Buf {
    assert_eq!(logits.len(), n_rows * k_hyp);
    let mut one_hot = Buf::uninit(n_rows * k_hyp);
    #[cfg(feature = "cuda")]
    unsafe {
        biuice_cuda_turbo_mode_one_hot_f32(
            logits.as_ptr(),
            one_hot.as_mut_ptr(),
            temperature,
            seed,
            n_rows as i32,
            k_hyp as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (temperature, seed, &mut one_hot);
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    one_hot
}

#[allow(clippy::too_many_arguments)]
pub fn turbo_sweep_update_gpu(
    e0_pred: &Buf,
    conf_logits: &Buf,
    z_in_inout: &mut Buf,
    z_sc_inout: &mut Buf,
    t_cur_inout: &mut Buf,
    d_cur_out: &mut Buf,
    c_cur_inout: &mut Buf,
    d_step: f32,
    lock_conf_thresh: f32,
    has_prev_sc: bool,
    is_last_sweep: bool,
    n_rows: usize,
    n_blocks: usize,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        biuice_cuda_turbo_sweep_update_f32(
            e0_pred.as_ptr(),
            conf_logits.as_ptr(),
            z_in_inout.as_mut_ptr(),
            z_sc_inout.as_mut_ptr(),
            t_cur_inout.as_mut_ptr(),
            d_cur_out.as_mut_ptr(),
            c_cur_inout.as_mut_ptr(),
            d_step,
            lock_conf_thresh,
            i32::from(has_prev_sc),
            i32::from(is_last_sweep),
            n_rows as i32,
            n_blocks as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            e0_pred,
            conf_logits,
            z_in_inout,
            z_sc_inout,
            t_cur_inout,
            d_cur_out,
            c_cur_inout,
            d_step,
            lock_conf_thresh,
            has_prev_sc,
            is_last_sweep,
            n_rows,
            n_blocks,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
}

pub fn extract_block_tails_gpu(z_blk: &Buf, bsz: usize, w_blk: usize, d3: usize) -> Buf {
    assert_eq!(z_blk.len(), bsz * w_blk * d3);
    let mut out = Buf::uninit(bsz * d3);
    #[cfg(feature = "cuda")]
    unsafe {
        biuice_cuda_extract_block_tails_f32(
            z_blk.as_ptr(),
            out.as_mut_ptr(),
            bsz as i32,
            w_blk as i32,
            d3 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = &mut out;
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    out
}

pub fn shift_block_prev_gpu(z_blk: &Buf, f_init: &Buf, bsz: usize, w_blk: usize, d3: usize) -> Buf {
    assert_eq!(z_blk.len(), bsz * w_blk * d3);
    assert_eq!(f_init.len(), bsz * d3);
    let mut out = Buf::uninit(bsz * w_blk * d3);
    #[cfg(feature = "cuda")]
    unsafe {
        biuice_cuda_shift_block_prev_f32(
            z_blk.as_ptr(),
            f_init.as_ptr(),
            out.as_mut_ptr(),
            bsz as i32,
            w_blk as i32,
            d3 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = &mut out;
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn clause_compact_embed_fwd(
    compact_meta_i32: &BiRawDev,
    compact_tok_u16: &BiRawDev,
    seam_prev3_u16: Option<&BiRawDev>,
    tok_emb: &Buf,
    pos_emb: &Buf,
    len_emb: &Buf,
    z_subslots: &Buf,
    z_global: &Buf,
    seam_emb0: &Buf,
    seam_emb1: &Buf,
    seam_emb2: &Buf,
    n_act_pad: usize,
    d1: usize,
) -> Buf {
    let mut x_out = Buf::uninit(n_act_pad * d1);
    #[cfg(feature = "cuda")]
    unsafe {
        let sm_ptr = seam_prev3_u16
            .map(|s| s.as_u16())
            .unwrap_or(std::ptr::null());
        biuice_cuda_clause_compact_embed_fwd_f32(
            compact_meta_i32.as_i32(),
            compact_tok_u16.as_u16(),
            sm_ptr,
            tok_emb.as_ptr(),
            pos_emb.as_ptr(),
            len_emb.as_ptr(),
            z_subslots.as_ptr(),
            z_global.as_ptr(),
            seam_emb0.as_ptr(),
            seam_emb1.as_ptr(),
            seam_emb2.as_ptr(),
            x_out.as_mut_ptr(),
            n_act_pad as i32,
            d1 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            compact_meta_i32,
            compact_tok_u16,
            seam_prev3_u16,
            tok_emb,
            pos_emb,
            len_emb,
            z_subslots,
            z_global,
            seam_emb0,
            seam_emb1,
            seam_emb2,
            &mut x_out,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    x_out
}

#[allow(clippy::too_many_arguments)]
pub fn clause_compact_embed_bwd(
    compact_tok_u16: &BiRawDev,
    clause_b_offs: &BiRawDev,
    seam_prev3_u16: Option<&BiRawDev>,
    dx_out: &Buf,
    dtok_emb: &mut Buf,
    dpos_emb: &mut Buf,
    dlen_emb: &mut Buf,
    dseam_emb0: &mut Buf,
    dseam_emb1: &mut Buf,
    dseam_emb2: &mut Buf,
    n_clauses: usize,
    d1: usize,
) -> (Buf, Buf) {
    let mut dz_subslots = Buf::uninit(n_clauses * 8 * d1);
    let mut dz_global = Buf::uninit(n_clauses * d1);
    #[cfg(feature = "cuda")]
    unsafe {
        let sm_ptr = seam_prev3_u16
            .map(|s| s.as_u16())
            .unwrap_or(std::ptr::null());
        biuice_cuda_clause_compact_embed_bwd_f32(
            compact_tok_u16.as_u16(),
            clause_b_offs.as_i32(),
            sm_ptr,
            dx_out.as_ptr(),
            dtok_emb.as_mut_ptr(),
            dpos_emb.as_mut_ptr(),
            dlen_emb.as_mut_ptr(),
            dz_subslots.as_mut_ptr(),
            dz_global.as_mut_ptr(),
            dseam_emb0.as_mut_ptr(),
            dseam_emb1.as_mut_ptr(),
            dseam_emb2.as_mut_ptr(),
            n_clauses as i32,
            d1 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            compact_tok_u16,
            clause_b_offs,
            seam_prev3_u16,
            dx_out,
            dtok_emb,
            dpos_emb,
            dlen_emb,
            dseam_emb0,
            dseam_emb1,
            dseam_emb2,
            &mut dz_subslots,
            &mut dz_global,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    (dz_subslots, dz_global)
}

pub fn warp32x32_compact_bi_attn_fwd(
    qkv: &Buf,
    clause_b_offs: &BiRawDev,
    n_act_pad: usize,
    n_clauses: usize,
    n_heads: usize,
    rope_base: f32,
    keep_lse: bool,
) -> (Buf, Option<Buf>) {
    let d1 = n_heads * 32;
    assert_eq!(qkv.len(), n_act_pad * 3 * d1);
    let mut out = Buf::zeros(n_act_pad * d1);
    let mut lse_opt = if keep_lse {
        Some(Buf::zeros(n_act_pad * n_heads))
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    unsafe {
        let lse_ptr = lse_opt
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        biuice_cuda_warp32x32_compact_bi_attn_fwd_f32(
            qkv.as_ptr(),
            clause_b_offs.as_i32(),
            out.as_mut_ptr(),
            lse_ptr,
            n_clauses as i32,
            n_heads as i32,
            rope_base,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (clause_b_offs, rope_base, &mut out, &mut lse_opt);
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    (out, lse_opt)
}

#[allow(clippy::too_many_arguments)]
pub fn warp32x32_compact_bi_attn_bwd(
    qkv: &Buf,
    out: &Buf,
    dout: &Buf,
    lse: &Buf,
    clause_b_offs: &BiRawDev,
    n_act_pad: usize,
    n_clauses: usize,
    n_heads: usize,
    rope_base: f32,
) -> Buf {
    let d1 = n_heads * 32;
    assert_eq!(qkv.len(), n_act_pad * 3 * d1);
    let mut dqkv = Buf::zeros(n_act_pad * 3 * d1);
    #[cfg(feature = "cuda")]
    unsafe {
        biuice_cuda_warp32x32_compact_bi_attn_bwd_f32(
            qkv.as_ptr(),
            out.as_ptr(),
            dout.as_ptr(),
            lse.as_ptr(),
            clause_b_offs.as_i32(),
            dqkv.as_mut_ptr(),
            n_clauses as i32,
            n_heads as i32,
            rope_base,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (out, dout, lse, clause_b_offs, rope_base, &mut dqkv);
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    dqkv
}

#[allow(clippy::too_many_arguments)]
pub fn pack_canvas_and_finit_gpu(
    e_src: &Buf,
    z_bos: &Buf,
    flat_to_slot: &BiRawDev,
    blk_valid_len: &G02RawDev,
    nm: usize,
    bsz: usize,
    blks_per_seq: usize,
    w_blk: usize,
    d3: usize,
) -> (Buf, Buf) {
    let n_blks_tot = bsz * blks_per_seq;
    let mut e_canvas = Buf::uninit(n_blks_tot * w_blk * d3);
    let mut f_init = Buf::uninit(n_blks_tot * d3);
    #[cfg(feature = "cuda")]
    unsafe {
        biuice_cuda_pack_canvas_and_finit_f32(
            e_src.as_ptr(),
            z_bos.as_ptr(),
            flat_to_slot.as_i32(),
            blk_valid_len.as_i32(),
            e_canvas.as_mut_ptr(),
            f_init.as_mut_ptr(),
            nm as i32,
            bsz as i32,
            blks_per_seq as i32,
            w_blk as i32,
            d3 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            e_src,
            z_bos,
            flat_to_slot,
            blk_valid_len,
            nm,
            &mut e_canvas,
            &mut f_init,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    (e_canvas, f_init)
}

pub fn tile_mu_canvas_gpu(mu_sph: &Buf, n_blks_tot: usize, w_blk: usize, d3: usize) -> Buf {
    let mut out = Buf::uninit(n_blks_tot * w_blk * d3);
    #[cfg(feature = "cuda")]
    unsafe {
        biuice_cuda_tile_mu_canvas_f32(
            mu_sph.as_ptr(),
            out.as_mut_ptr(),
            n_blks_tot as i32,
            w_blk as i32,
            d3 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (mu_sph, &mut out);
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    out
}

pub fn gather_z_surf_fwd_gpu(
    z_sel_canvas: &Buf,
    e_true: &Buf,
    loss_w: &Buf,
    flat_to_slot: &BiRawDev,
    nm: usize,
    d3: usize,
) -> Buf {
    let mut out = Buf::uninit(nm * d3);
    #[cfg(feature = "cuda")]
    unsafe {
        biuice_cuda_gather_z_surf_fwd_f32(
            z_sel_canvas.as_ptr(),
            e_true.as_ptr(),
            loss_w.as_ptr(),
            flat_to_slot.as_i32(),
            out.as_mut_ptr(),
            nm as i32,
            d3 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (z_sel_canvas, e_true, loss_w, flat_to_slot, &mut out);
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    out
}

pub fn scatter_dz_surf_bwd_gpu(
    dz_surf_tot: &Buf,
    loss_w: &Buf,
    flat_to_slot: &BiRawDev,
    nm: usize,
    n_rows_canvas: usize,
    d3: usize,
) -> (Buf, Buf) {
    let mut dz_sel_canvas = Buf::uninit(n_rows_canvas * d3);
    let mut de_true = Buf::uninit(nm * d3);
    #[cfg(feature = "cuda")]
    unsafe {
        biuice_cuda_scatter_dz_surf_bwd_f32(
            dz_surf_tot.as_ptr(),
            loss_w.as_ptr(),
            flat_to_slot.as_i32(),
            dz_sel_canvas.as_mut_ptr(),
            de_true.as_mut_ptr(),
            nm as i32,
            n_rows_canvas as i32,
            d3 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            dz_surf_tot,
            loss_w,
            flat_to_slot,
            &mut dz_sel_canvas,
            &mut de_true,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    (dz_sel_canvas, de_true)
}

pub fn unpack_canvas_add_gpu(
    da_canvas: &Buf,
    flat_to_slot: &BiRawDev,
    de_true_inout: &mut Buf,
    nm: usize,
    d3: usize,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        biuice_cuda_unpack_canvas_add_f32(
            da_canvas.as_ptr(),
            flat_to_slot.as_i32(),
            de_true_inout.as_mut_ptr(),
            nm as i32,
            d3 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (da_canvas, flat_to_slot, de_true_inout, nm, d3);
        panic!("Bi-UICE Turbo requires --features cuda");
    }
}

pub fn reduce_dmu_blocks_gpu(
    dmu_canvas: &Buf,
    n_blks_tot: usize,
    w_blk: usize,
    max_w_blk: usize,
    d3: usize,
) -> Buf {
    let mut dmu_sph = Buf::uninit(max_w_blk * d3);
    #[cfg(feature = "cuda")]
    unsafe {
        biuice_cuda_reduce_dmu_blocks_f32(
            dmu_canvas.as_ptr(),
            dmu_sph.as_mut_ptr(),
            n_blks_tot as i32,
            w_blk as i32,
            max_w_blk as i32,
            d3 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dmu_canvas, n_blks_tot, w_blk, &mut dmu_sph);
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    dmu_sph
}

#[allow(clippy::too_many_arguments)]
pub fn bpe_embed_fwd_gpu(
    tok_ids_u16: &BiRawDev,
    blk_valid_len: Option<&G02RawDev>,
    tok_emb: &Buf,
    mask_emb: &Buf,
    pos_emb: &Buf,
    n_blks: usize,
    w_blk: usize,
    vocab_size: usize,
    dim: usize,
) -> Buf {
    let mut x_out = Buf::uninit(n_blks * w_blk * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        let vl_ptr = blk_valid_len
            .map(|b| b.as_i32())
            .unwrap_or(std::ptr::null());
        biuice_cuda_bpe_embed_fwd_f32(
            tok_ids_u16.as_u16(),
            vl_ptr,
            tok_emb.as_ptr(),
            mask_emb.as_ptr(),
            pos_emb.as_ptr(),
            x_out.as_mut_ptr(),
            n_blks as i32,
            w_blk as i32,
            vocab_size as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            tok_ids_u16,
            blk_valid_len,
            tok_emb,
            mask_emb,
            pos_emb,
            vocab_size,
            &mut x_out,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    x_out
}

#[allow(clippy::too_many_arguments)]
pub fn bpe_embed_bwd_gpu(
    tok_ids_u16: &BiRawDev,
    blk_valid_len: Option<&G02RawDev>,
    dx_out: &Buf,
    dtok_emb: &mut Buf,
    dmask_emb: &mut Buf,
    dpos_emb: &mut Buf,
    n_blks: usize,
    w_blk: usize,
    vocab_size: usize,
    dim: usize,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        let vl_ptr = blk_valid_len
            .map(|b| b.as_i32())
            .unwrap_or(std::ptr::null());
        biuice_cuda_bpe_embed_bwd_f32(
            tok_ids_u16.as_u16(),
            vl_ptr,
            dx_out.as_ptr(),
            dtok_emb.as_mut_ptr(),
            dmask_emb.as_mut_ptr(),
            dpos_emb.as_mut_ptr(),
            n_blks as i32,
            w_blk as i32,
            vocab_size as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            tok_ids_u16,
            blk_valid_len,
            dx_out,
            dtok_emb,
            dmask_emb,
            dpos_emb,
            n_blks,
            w_blk,
            vocab_size,
            dim,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
}

#[allow(clippy::too_many_arguments)]
pub fn vocab_masked_ce_fwd_bwd_gpu(
    logits: &Buf,
    targets_u16: &BiRawDev,
    slot_weights: &Buf,
    loss_scale: f32,
    norm_by_total_bytes: Option<usize>,
    compute_grad: bool,
    total_slots: usize,
    vocab_size: usize,
) -> ([f64; 4], Option<Buf>) {
    assert_eq!(logits.len(), total_slots * vocab_size);
    assert_eq!(slot_weights.len(), total_slots);
    let mut stats = [0.0f64; 4];
    let mut dlogits = if compute_grad {
        Some(Buf::uninit(total_slots * vocab_size))
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    unsafe {
        let dl_ptr = dlogits
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        let nb = norm_by_total_bytes.unwrap_or(0) as i32;
        biuice_cuda_vocab_masked_ce_fwd_bwd_f32(
            logits.as_ptr(),
            targets_u16.as_u16(),
            slot_weights.as_ptr(),
            loss_scale,
            nb,
            i32::from(compute_grad),
            dl_ptr,
            stats.as_mut_ptr(),
            total_slots as i32,
            vocab_size as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            targets_u16,
            loss_scale,
            norm_by_total_bytes,
            &mut stats,
            &mut dlogits,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    (stats, dlogits)
}

#[allow(clippy::too_many_arguments)]
pub fn bpe_unmask_step_gpu(
    logits: &Buf,
    tok_ids_u16_inout: &mut BiRawDev,
    cand_tok_scratch: &mut BiRawDev,
    cand_conf_scratch: &mut Buf,
    blk_valid_len: Option<&G02RawDev>,
    temperature: f32,
    seed: u64,
    steps_remaining: usize,
    n_blks: usize,
    w_blk: usize,
    vocab_size: usize,
) {
    #[cfg(feature = "cuda")]
    unsafe {
        let vl_ptr = blk_valid_len
            .map(|b| b.as_i32())
            .unwrap_or(std::ptr::null());
        biuice_cuda_bpe_unmask_step_f32(
            logits.as_ptr(),
            tok_ids_u16_inout.as_mut_u16(),
            cand_tok_scratch.as_mut_u16(),
            cand_conf_scratch.as_mut_ptr(),
            vl_ptr,
            temperature,
            seed,
            steps_remaining as i32,
            n_blks as i32,
            w_blk as i32,
            vocab_size as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            logits,
            tok_ids_u16_inout,
            cand_tok_scratch,
            cand_conf_scratch,
            blk_valid_len,
            temperature,
            seed,
            steps_remaining,
            n_blks,
            w_blk,
            vocab_size,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
}

pub fn masked_evidence_pool_fwd_gpu(
    compact_tok_u16: &BiRawDev,
    clause_b_offs: &BiRawDev,
    obs_tok_emb: &Buf,
    obs_pos_emb: &Buf,
    n_clauses: usize,
    d1: usize,
) -> (Buf, Buf) {
    assert_eq!(obs_tok_emb.len(), 256 * d1);
    assert_eq!(obs_pos_emb.len(), 32 * d1);
    let mut h_obs = Buf::uninit(n_clauses * d1);
    let mut vis_frac = Buf::uninit(n_clauses);
    #[cfg(feature = "cuda")]
    unsafe {
        biuice_cuda_masked_evidence_pool_fwd_f32(
            compact_tok_u16.as_u16(),
            clause_b_offs.as_i32(),
            obs_tok_emb.as_ptr(),
            obs_pos_emb.as_ptr(),
            h_obs.as_mut_ptr(),
            vis_frac.as_mut_ptr(),
            n_clauses as i32,
            d1 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            compact_tok_u16,
            clause_b_offs,
            obs_tok_emb,
            obs_pos_emb,
            &mut h_obs,
            &mut vis_frac,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    (h_obs, vis_frac)
}

pub fn masked_evidence_pool_bwd_gpu(
    compact_tok_u16: &BiRawDev,
    clause_b_offs: &BiRawDev,
    dh_obs: &Buf,
    dobs_tok_emb: &mut Buf,
    dobs_pos_emb: &mut Buf,
    n_clauses: usize,
    d1: usize,
) {
    assert_eq!(dh_obs.len(), n_clauses * d1);
    assert_eq!(dobs_tok_emb.len(), 256 * d1);
    assert_eq!(dobs_pos_emb.len(), 32 * d1);
    #[cfg(feature = "cuda")]
    unsafe {
        biuice_cuda_masked_evidence_pool_bwd_f32(
            compact_tok_u16.as_u16(),
            clause_b_offs.as_i32(),
            dh_obs.as_ptr(),
            dobs_tok_emb.as_mut_ptr(),
            dobs_pos_emb.as_mut_ptr(),
            n_clauses as i32,
            d1 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            compact_tok_u16,
            clause_b_offs,
            dh_obs,
            dobs_tok_emb,
            dobs_pos_emb,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
}

#[allow(clippy::too_many_arguments)]
pub fn pack_evidence_canvas_gpu(
    mu_canvas: &Buf,
    e_obs: &Buf,
    vis_frac: &Buf,
    flat_to_slot: &BiRawDev,
    max_alpha: f32,
    inv_sweeps: f32,
    nm: usize,
    n_rows_canvas: usize,
    d3: usize,
) -> (Buf, Buf, Buf, Buf, Buf, Buf, Buf) {
    assert_eq!(mu_canvas.len(), n_rows_canvas * d3);
    assert_eq!(e_obs.len(), nm * d3);
    assert_eq!(vis_frac.len(), nm);
    let mut e_obs_canvas = Buf::uninit(n_rows_canvas * d3);
    let mut alpha_out = Buf::uninit(n_rows_canvas);
    let mut t_out = Buf::uninit(n_rows_canvas);
    let mut d_out = Buf::uninit(n_rows_canvas);
    let mut c_out = Buf::uninit(n_rows_canvas);
    let mut loss_w_out = Buf::uninit(n_rows_canvas);
    let mut valid_out = Buf::uninit(n_rows_canvas);
    #[cfg(feature = "cuda")]
    unsafe {
        biuice_cuda_pack_evidence_canvas_f32(
            mu_canvas.as_ptr(),
            e_obs.as_ptr(),
            vis_frac.as_ptr(),
            flat_to_slot.as_i32(),
            max_alpha,
            inv_sweeps,
            e_obs_canvas.as_mut_ptr(),
            alpha_out.as_mut_ptr(),
            t_out.as_mut_ptr(),
            d_out.as_mut_ptr(),
            c_out.as_mut_ptr(),
            loss_w_out.as_mut_ptr(),
            valid_out.as_mut_ptr(),
            nm as i32,
            n_rows_canvas as i32,
            d3 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            mu_canvas,
            e_obs,
            vis_frac,
            flat_to_slot,
            max_alpha,
            inv_sweeps,
            &mut e_obs_canvas,
            &mut alpha_out,
            &mut t_out,
            &mut d_out,
            &mut c_out,
            &mut loss_w_out,
            &mut valid_out,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    (
        e_obs_canvas,
        alpha_out,
        t_out,
        d_out,
        c_out,
        loss_w_out,
        valid_out,
    )
}

pub fn gather_evidence_canvas_bwd_gpu(
    de_obs_canvas: &Buf,
    flat_to_slot: &BiRawDev,
    nm: usize,
    n_rows_canvas: usize,
    d3: usize,
) -> Buf {
    assert_eq!(de_obs_canvas.len(), n_rows_canvas * d3);
    let mut de_obs = Buf::uninit(nm * d3);
    #[cfg(feature = "cuda")]
    unsafe {
        biuice_cuda_gather_evidence_canvas_bwd_f32(
            de_obs_canvas.as_ptr(),
            flat_to_slot.as_i32(),
            de_obs.as_mut_ptr(),
            nm as i32,
            d3 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (de_obs_canvas, flat_to_slot, &mut de_obs);
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    de_obs
}

#[allow(clippy::too_many_arguments)]
pub fn phase4_film_fwd_gpu(
    h_base: &Buf,
    targets_u8: &BiRawDev,
    compact_meta: Option<&BiRawDev>,
    clause_lens: Option<&BiRawDev>,
    gate_emb: &Buf,
    shift_emb: &Buf,
    total_rows: usize,
    d1: usize,
    keep_tape: bool,
) -> (Buf, Option<Buf>) {
    assert_eq!(h_base.len(), total_rows * d1);
    assert_eq!(gate_emb.len(), 772 * d1);
    assert_eq!(shift_emb.len(), 772 * d1);
    let mut h_coupled = Buf::uninit(total_rows * d1);
    let mut tanh_opt = if keep_tape {
        Some(Buf::uninit(total_rows * d1))
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    unsafe {
        let cm_ptr = compact_meta.map(|m| m.as_i32()).unwrap_or(std::ptr::null());
        let cl_ptr = clause_lens.map(|l| l.as_i32()).unwrap_or(std::ptr::null());
        let th_ptr = tanh_opt
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        biuice_cuda_phase4_film_fwd_f32(
            h_base.as_ptr(),
            targets_u8.as_u8(),
            cm_ptr,
            cl_ptr,
            gate_emb.as_ptr(),
            shift_emb.as_ptr(),
            h_coupled.as_mut_ptr(),
            th_ptr,
            total_rows as i32,
            d1 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            targets_u8,
            compact_meta,
            clause_lens,
            &mut h_coupled,
            &mut tanh_opt,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    (h_coupled, tanh_opt)
}

#[allow(clippy::too_many_arguments)]
pub fn phase4_film_bwd_gpu(
    dh_coupled: &Buf,
    h_base: &Buf,
    tanh_g: &Buf,
    targets_u8: &BiRawDev,
    compact_meta: Option<&BiRawDev>,
    clause_lens: Option<&BiRawDev>,
    dgate_emb: &mut Buf,
    dshift_emb: &mut Buf,
    total_rows: usize,
    d1: usize,
) -> Buf {
    assert_eq!(dh_coupled.len(), total_rows * d1);
    assert_eq!(h_base.len(), total_rows * d1);
    assert_eq!(tanh_g.len(), total_rows * d1);
    assert_eq!(dgate_emb.len(), 772 * d1);
    assert_eq!(dshift_emb.len(), 772 * d1);
    let mut dh_base = Buf::uninit(total_rows * d1);
    #[cfg(feature = "cuda")]
    unsafe {
        let cm_ptr = compact_meta.map(|m| m.as_i32()).unwrap_or(std::ptr::null());
        let cl_ptr = clause_lens.map(|l| l.as_i32()).unwrap_or(std::ptr::null());
        biuice_cuda_phase4_film_bwd_f32(
            dh_coupled.as_ptr(),
            h_base.as_ptr(),
            tanh_g.as_ptr(),
            targets_u8.as_u8(),
            cm_ptr,
            cl_ptr,
            dh_base.as_mut_ptr(),
            dgate_emb.as_mut_ptr(),
            dshift_emb.as_mut_ptr(),
            total_rows as i32,
            d1 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            targets_u8,
            compact_meta,
            clause_lens,
            dgate_emb,
            dshift_emb,
            &mut dh_base,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    dh_base
}

#[allow(clippy::too_many_arguments)]
pub fn phase4_low_conf_remask_gpu(
    h_base: &Buf,
    gate_emb: &Buf,
    shift_emb: &Buf,
    w_byte_head: &Buf,
    clause_lens: &BiRawDev,
    remask_ratio: f32,
    temperature: f32,
    seed: u64,
    clauses_per_seq: usize,
    tok_ids_u16: &mut BiRawDev,
    seam_prev3_u16: Option<&mut BiRawDev>,
    n_clauses: usize,
    d1: usize,
) {
    assert_eq!(h_base.len(), n_clauses * 32 * d1);
    assert_eq!(gate_emb.len(), 772 * d1);
    assert_eq!(shift_emb.len(), 772 * d1);
    assert_eq!(w_byte_head.len(), 256 * d1);
    #[cfg(feature = "cuda")]
    unsafe {
        let seam_ptr = seam_prev3_u16
            .map(|s| s.as_mut_u16())
            .unwrap_or(std::ptr::null_mut());
        biuice_cuda_phase4_low_conf_remask_f32(
            h_base.as_ptr(),
            gate_emb.as_ptr(),
            shift_emb.as_ptr(),
            w_byte_head.as_ptr(),
            clause_lens.as_i32(),
            remask_ratio,
            temperature,
            seed,
            clauses_per_seq as i32,
            tok_ids_u16.as_mut_u16(),
            seam_ptr,
            n_clauses as i32,
            d1 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            clause_lens,
            remask_ratio,
            temperature,
            seed,
            clauses_per_seq,
            tok_ids_u16,
            seam_prev3_u16,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
}

#[allow(clippy::too_many_arguments)]
pub fn phase4_utf8_clause_decode_gpu(
    h_base: &Buf,
    gate_emb: &Buf,
    shift_emb: &Buf,
    w_byte_head: &Buf,
    clause_lens: &BiRawDev,
    tok_ids_u16: Option<&BiRawDev>,
    pinned_bytes32: Option<&BiRawDev>,
    is_pinned_clause: Option<&BiRawDev>,
    temperature: f32,
    seed: u64,
    n_clauses: usize,
    d1: usize,
) -> (BiRawDev, BiRawDev) {
    assert_eq!(h_base.len(), n_clauses * 32 * d1);
    assert_eq!(gate_emb.len(), 772 * d1);
    assert_eq!(shift_emb.len(), 772 * d1);
    assert_eq!(w_byte_head.len(), 256 * d1);
    let mut out_bytes32 = BiRawDev::zeros_bytes((n_clauses * 32).max(4));
    let mut out_eff_lens = BiRawDev::zeros_bytes((n_clauses * 4).max(4));
    #[cfg(feature = "cuda")]
    unsafe {
        let tk_ptr = tok_ids_u16.map(|t| t.as_u16()).unwrap_or(std::ptr::null());
        let pb_ptr = pinned_bytes32
            .map(|p| p.as_u8())
            .unwrap_or(std::ptr::null());
        let ip_ptr = is_pinned_clause
            .map(|p| p.as_u8())
            .unwrap_or(std::ptr::null());
        biuice_cuda_phase4_utf8_decode_f32(
            h_base.as_ptr(),
            gate_emb.as_ptr(),
            shift_emb.as_ptr(),
            w_byte_head.as_ptr(),
            clause_lens.as_i32(),
            tk_ptr,
            pb_ptr,
            ip_ptr,
            temperature,
            seed,
            out_bytes32.as_mut_u8(),
            out_eff_lens.as_mut_i32(),
            n_clauses as i32,
            d1 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            clause_lens,
            tok_ids_u16,
            pinned_bytes32,
            is_pinned_clause,
            temperature,
            seed,
            &mut out_bytes32,
            &mut out_eff_lens,
        );
        panic!("Bi-UICE Turbo requires --features cuda");
    }
    (out_bytes32, out_eff_lens)
}
