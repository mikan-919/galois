    use std::ffi::c_void;
    extern "C" {
        pub fn galois_cuda_malloc(bytes: usize) -> *mut c_void;
        pub fn galois_cuda_free(ptr: *mut c_void);
        pub fn galois_cuda_pool_clear();
        pub fn galois_cuda_memset_zero(ptr: *mut c_void, bytes: usize);
        pub fn galois_cuda_h2d(dst: *mut c_void, src: *const c_void, bytes: usize);
        pub fn galois_cuda_d2h(dst: *mut c_void, src: *const c_void, bytes: usize);
        pub fn galois_cuda_d2d(dst: *mut c_void, src: *const c_void, bytes: usize);
        pub fn galois_cuda_sync();
        pub fn galois_cuda_set_tf32(enabled: i32);

        pub fn galois_cuda_embed_fwd_f32(table: *const f32, tokens_host: *const i32, out: *mut f32, n_tokens: i32, dim: i32);
        pub fn galois_cuda_embed_bwd_f32(dout: *const f32, tokens_host: *const i32, dtable: *mut f32, n_tokens: i32, dim: i32);

        pub fn galois_cuda_linear_f32(a: *const f32, b: *const f32, c: *mut f32, m: i32, k: i32, n: i32);
        pub fn galois_cuda_linear_bwd_f32(dy: *const f32, x: *const f32, w: *const f32, dx: *mut f32, dw: *mut f32, m: i32, k: i32, n: i32);
        pub fn galois_cuda_linear_bwd_x_bf16(dy: *const f32, x_bf16: *const f32, w: *const f32, dx: *mut f32, dw: *mut f32, m: i32, k: i32, n: i32);
        pub fn galois_cuda_is_fast_gemm() -> i32;
        pub fn galois_cuda_ffn_relu2_fwd_bf16(h2: *const f32, w1: *const f32, w2: *const f32, x2_inout: *mut f32, u_bf16_out: *mut f32, rows: i32, d: i32, w: i32);
        pub fn galois_cuda_ffn_relu2_bwd_bf16(dx2: *const f32, h2: *const f32, u_bf16: *const f32, w1: *const f32, w2: *const f32, dh2_out: *mut f32, gw1: *mut f32, gw2: *mut f32, rows: i32, d: i32, w: i32);
        pub fn galois_cuda_lm_head_ce_bwd_f32(h_f: *const f32, w_emb: *const f32, targets_host: *const i32, dh_f: *mut f32, g_emb: *mut f32, total_rows: i32, dim: i32, vocab: i32, loss_scale: f32, grad_mult: f32);

        pub fn galois_cuda_rmsnorm_f32(x: *const f32, w: *const f32, out: *mut f32, rows: i32, dim: i32, eps: f32);
        pub fn galois_cuda_rmsnorm_bwd_f32(x: *const f32, w: *const f32, dy: *const f32, dx: *mut f32, dw: *mut f32, rows: i32, dim: i32, eps: f32);

        pub fn galois_cuda_rope_batched_f32(x: *mut f32, batch: i32, seq_len: i32, n_heads: i32, head_dim: i32, offset: i32, rope_base: f32);
        pub fn galois_cuda_rope_bwd_batched_f32(dx: *mut f32, batch: i32, seq_len: i32, n_heads: i32, head_dim: i32, offset: i32, rope_base: f32);
        pub fn galois_cuda_rope_qk_batched_f32(q: *mut f32, k: *mut f32, batch: i32, seq_len: i32, n_heads: i32, head_dim: i32, offset: i32, rope_base: f32);
        pub fn galois_cuda_rope_qk_bwd_batched_f32(dq: *mut f32, dk: *mut f32, batch: i32, seq_len: i32, n_heads: i32, head_dim: i32, offset: i32, rope_base: f32);

        pub fn galois_cuda_swiglu_f32(ab: *const f32, out: *mut f32, rows: i32, hidden: i32);
        pub fn galois_cuda_swiglu_bwd_f32(ab: *const f32, dout: *const f32, dab: *mut f32, rows: i32, hidden: i32);
        pub fn galois_cuda_silu_inplace_f32(x: *mut f32, n: usize);
        pub fn galois_cuda_silu_bwd_f32(x: *const f32, dout: *const f32, dx: *mut f32, n: usize);

        pub fn galois_cuda_online_sdpa_f32(
            q: *const f32, k: *const f32, v: *const f32, out: *mut f32,
            lq: i32, lk: i32, n_heads: i32, head_dim: i32,
            q_offset: i32, k_start_logical: i32, window_size: i32,
        );
        pub fn galois_cuda_online_sdpa_fwd_lse_batched_f32(
            q: *const f32, k: *const f32, v: *const f32, out: *mut f32, lse: *mut f32,
            batch: i32, seq_len: i32, n_heads: i32, head_dim: i32, window_size: i32,
        );
        pub fn galois_cuda_online_sdpa_bwd_batched_f32(
            q: *const f32, k: *const f32, v: *const f32, o: *const f32, dout: *const f32, lse: *const f32,
            dq: *mut f32, dk: *mut f32, dv: *mut f32,
            batch: i32, seq_len: i32, n_heads: i32, head_dim: i32, window_size: i32,
        );

        pub fn galois_cuda_conv5_prefill_batched_f32(
            x: *const f32, w: *const f32, scale: *const f32, out: *mut f32, conv_buf: *mut f32,
            batch: i32, seq_len: i32, dim: i32,
        );
        pub fn galois_cuda_conv5_step_f32(x_t: *const f32, w: *const f32, scale: *const f32, conv_buf: *mut f32, out: *mut f32, dim: i32);
        pub fn galois_cuda_conv5_bwd_batched_f32(
            x: *const f32, w: *const f32, scale: *const f32, dy: *const f32,
            dx: *mut f32, dw: *mut f32, dscale: *mut f32,
            batch: i32, seq_len: i32, dim: i32,
        );

        pub fn galois_cuda_split_even_odd_batched_f32(x: *const f32, xe: *mut f32, xo: *mut f32, batch: i32, seq_len: i32, n_pairs: i32, dim: i32);
        pub fn galois_cuda_merge_even_odd_batched_f32(xe: *const f32, xo: *const f32, out: *mut f32, batch: i32, seq_len: i32, n_pairs: i32, dim: i32);
        pub fn galois_cuda_interleave_lifting_batched_f32(
            xe: *const f32, xo_out: *const f32, dc: *const f32,
            eg: *const f32, eb: *const f32, ob: *const f32, out: *mut f32,
            batch: i32, seq_len: i32, n_pairs: i32, dim: i32,
        );
        pub fn galois_cuda_interleave_bwd_batched_f32(
            dout: *const f32, dc: *const f32, eg: *const f32,
            dxe: *mut f32, dxo: *mut f32, ddc: *mut f32,
            deg: *mut f32, deb: *mut f32, dob: *mut f32,
            batch: i32, seq_len: i32, n_pairs: i32, dim: i32,
        );

        pub fn galois_cuda_axpy_f32(a: *const f32, b: *const f32, out: *mut f32, alpha: f32, n: usize);
        pub fn galois_cuda_scaled_diff_f32(a: *const f32, b: *const f32, scale: *const f32, out: *mut f32, rows: i32, dim: i32);
        pub fn galois_cuda_scaled_diff_bwd_f32(a: *const f32, b: *const f32, scale: *const f32, dout: *const f32, da: *mut f32, dscale: *mut f32, rows: i32, dim: i32);
        pub fn galois_cuda_even_inject_f32(x: *const f32, dc: *const f32, gate: *const f32, bias: *const f32, out: *mut f32, dim: i32);
        pub fn galois_cuda_add_bias_f32(x: *const f32, bias: *const f32, out: *mut f32, dim: i32);
        pub fn galois_cuda_qkv_split_f32(qkv: *const f32, q: *mut f32, k: *mut f32, v: *mut f32, rows: i32, dim: i32);
        pub fn galois_cuda_qkv_merge_f32(dq: *const f32, dk: *const f32, dv: *const f32, dqkv: *mut f32, rows: i32, dim: i32);

        pub fn galois_cuda_loss_reset();
        pub fn galois_cuda_cross_entropy_inplace_f32(logits_inout: *mut f32, targets_host: *const i32, rows: i32, vocab: i32, inv_total_rows: f32);
        pub fn galois_cuda_loss_read() -> f32;

        pub fn galois_cuda_head_gate_fwd_f32(x: *const f32, gate_logits: *const f32, out: *mut f32, rows: i32, n_heads: i32, head_dim: i32);
        pub fn galois_cuda_head_gate_bwd_f32(x: *const f32, gate_logits: *const f32, dout: *const f32, dx: *mut f32, dgate: *mut f32, rows: i32, n_heads: i32, head_dim: i32);
        pub fn galois_cuda_prepend_token_batched_f32(x: *const f32, init_tok: *const f32, out: *mut f32, batch: i32, seq_len: i32, dim: i32);
        pub fn galois_cuda_slice_drop_first_batched_f32(x: *const f32, out: *mut f32, d_init_opt: *mut f32, batch: i32, seq_len: i32, dim: i32);
        pub fn galois_cuda_prepend_zero_batched_f32(x: *const f32, out: *mut f32, batch: i32, seq_len: i32, dim: i32);
        pub fn galois_cuda_norm_sq_reset();
        pub fn galois_cuda_norm_sq_accum(g: *const f32, n: i32);
        pub fn galois_cuda_norm_sq_read() -> f32;
        pub fn galois_cuda_adamw_f32(p: *mut f32, g: *const f32, m: *mut f32, v: *mut f32, n: i32, lr: f32, beta1: f32, beta2: f32, eps: f32, wd: f32, bc1: f32, bc2: f32, gscale: f32);
        pub fn galois_cuda_vram_used_mb() -> f32;
        pub fn galois_cuda_relu2_f32(x: *const f32, out: *mut f32, n: usize);
        pub fn galois_cuda_relu2_bwd_f32(x: *const f32, dout: *const f32, dx: *mut f32, n: usize);
        pub fn galois_cuda_canon4_fwd_batched_f32(x: *const f32, w: *const f32, out: *mut f32, batch: i32, seq_len: i32, dim: i32);
        pub fn galois_cuda_canon4_bwd_batched_f32(x: *const f32, w: *const f32, dy: *const f32, dx: *mut f32, dw: *mut f32, batch: i32, seq_len: i32, dim: i32);
        pub fn galois_cuda_gather_rows_f32(src: *const f32, indices_host: *const i32, dst: *mut f32, n_idx: i32, dim: i32);
        pub fn galois_cuda_scatter_rows_f32(src: *const f32, indices_host: *const i32, dst: *mut f32, n_idx: i32, dim: i32);
        pub fn galois_cuda_scatter_add_rows_f32(src: *const f32, indices_host: *const i32, dst: *mut f32, n_idx: i32, dim: i32);
        pub fn galois_cuda_matmul_nn_f32(a: *const f32, b: *const f32, c: *mut f32, m: i32, k: i32, n: i32);
        pub fn galois_cuda_normuon_f32(p: *mut f32, g: *const f32, m: *mut f32, v_row: *mut f32, rows: i32, cols: i32, lr: f32, beta1: f32, beta2: f32, wd: f32, bc2: f32, gscale: f32);
        pub fn galois_cuda_normuon_batched_f32(
            p_ptrs: *const *mut f32, g_ptrs: *const *const f32,
            m_ptrs: *const *mut f32, v_ptrs: *const *mut f32,
            count: i32, rows: i32, cols: i32,
            lr: f32, beta1: f32, beta2: f32, wd: f32, bc2: f32, gscale: f32,
        );
        #[allow(dead_code)]
        pub fn galois_cuda_delta_fwp_fwd_f32(q: *const f32, k: *const f32, v: *const f32, alpha: *const f32, beta: *const f32, out: *mut f32, s_ckpt: *mut f32, batch: i32, seq_len: i32, n_heads: i32);
        #[allow(dead_code)]
        pub fn galois_cuda_delta_fwp_bwd_f32(q: *const f32, k: *const f32, v: *const f32, alpha: *const f32, beta: *const f32, dout: *const f32, s_ckpt: *const f32, dq: *mut f32, dk: *mut f32, dv: *mut f32, dalpha: *mut f32, dbeta: *mut f32, batch: i32, seq_len: i32, n_heads: i32);
        pub fn galois_cuda_wy_bf16_fwd_f32(q: *const f32, k: *const f32, v: *const f32, alpha: *const f32, beta: *const f32, out: *mut f32, s_ckpt: *mut f32, batch: i32, seq_len: i32, n_heads: i32);
        pub fn galois_cuda_wy_bf16_bwd_f32(q: *const f32, k: *const f32, v: *const f32, alpha: *const f32, beta: *const f32, dout: *const f32, s_ckpt: *const f32, dq: *mut f32, dk: *mut f32, dv: *mut f32, dalpha: *mut f32, dbeta: *mut f32, batch: i32, seq_len: i32, n_heads: i32);
        pub fn galois_cuda_qkvg_split_f32(qkvg: *const f32, q: *mut f32, k: *mut f32, v: *mut f32, g: *mut f32, rows: i32, dim: i32);
        pub fn galois_cuda_qkvg_merge_f32(dq: *const f32, dk: *const f32, dv: *const f32, dg: *const f32, dqkvg: *mut f32, rows: i32, dim: i32);
        pub fn galois_cuda_sigmoid_bias_f32(x: *const f32, bias: *const f32, out: *mut f32, rows: i32, cols: i32);
        pub fn galois_cuda_sigmoid_bias_bwd_f32(y: *const f32, dy: *const f32, dx: *mut f32, dbias: *mut f32, rows: i32, cols: i32);
        pub fn galois_cuda_lifting_landmark_attn_fwd_f32(
            q: *const f32, k: *const f32, v: *const f32,
            lift_w: *const f32, lift_pos: *const f32, lift_gamma: *const f32,
            kb: *mut f32, vb: *mut f32, pi_out: *mut f32, out: *mut f32, lse: *mut f32,
            batch: i32, seq_len: i32, n_heads: i32, head_dim: i32, blk_sz: i32,
        );
        pub fn galois_cuda_lifting_landmark_attn_bwd_f32(
            q: *const f32, k: *const f32, v: *const f32, kb: *const f32, vb: *const f32, pi_in: *const f32,
            lift_w: *const f32, lift_gamma: *const f32,
            out: *const f32, dout: *const f32, lse: *const f32,
            dq: *mut f32, dk: *mut f32, dv: *mut f32,
            d_lift_w: *mut f32, d_lift_pos: *mut f32, d_lift_gamma: *mut f32,
            batch: i32, seq_len: i32, n_heads: i32, head_dim: i32, blk_sz: i32,
        );
        pub fn galois_cuda_landmark_attn_fwd_f32(q: *const f32, k: *const f32, v: *const f32, kb: *mut f32, vb: *mut f32, out: *mut f32, lse: *mut f32, batch: i32, seq_len: i32, n_heads: i32, head_dim: i32, blk_sz: i32);
        pub fn galois_cuda_landmark_attn_bwd_f32(q: *const f32, kb: *const f32, vb: *const f32, out: *const f32, dout: *const f32, lse: *const f32, dq: *mut f32, dk: *mut f32, dv: *mut f32, batch: i32, seq_len: i32, n_heads: i32, head_dim: i32, blk_sz: i32);
        pub fn galois_cuda_sigmoid_f32(x: *const f32, out: *mut f32, n: usize);
        pub fn galois_cuda_sigmoid_bwd_f32(y: *const f32, dy: *const f32, dx: *mut f32, n: usize);
        pub fn galois_cuda_mul_silu_fwd_f32(a: *const f32, g: *const f32, out: *mut f32, n: usize);
        pub fn galois_cuda_mul_silu_bwd_f32(a: *const f32, g: *const f32, dout: *const f32, da: *mut f32, dg: *mut f32, n: usize);
        pub fn galois_cuda_split_half_f32(x: *const f32, u: *mut f32, v: *mut f32, rows: i32, half_d: i32);
        pub fn galois_cuda_merge_half_f32(u: *const f32, v: *const f32, x: *mut f32, rows: i32, half_d: i32);
        pub fn galois_cuda_film_fwd_f32(x: *const f32, gamma: *const f32, beta: *const f32, out: *mut f32, rows: i32, dim: i32);
        pub fn galois_cuda_film_bwd_f32(x: *const f32, gamma: *const f32, dout: *const f32, dx: *mut f32, dgamma: *mut f32, dbeta: *mut f32, rows: i32, dim: i32);
        pub fn galois_cuda_vec_scale_add_fwd_f32(a: *const f32, b: *const f32, scale: *const f32, out: *mut f32, rows: i32, dim: i32);
        pub fn galois_cuda_vec_scale_bwd_f32(b: *const f32, scale: *const f32, dout: *const f32, db: *mut f32, dscale: *mut f32, rows: i32, dim: i32);
        #[allow(dead_code)]
        pub fn galois_cuda_scale_rows_fwd_f32(x: *const f32, w: *const f32, out: *mut f32, rows: i32, dim: i32);
        #[allow(dead_code)]
        pub fn galois_cuda_scale_rows_bwd_f32(x: *const f32, w: *const f32, dout: *const f32, dx: *mut f32, dw: *mut f32, rows: i32, dim: i32);
        pub fn galois_cuda_split_halves_f32(x: *const f32, x1: *mut f32, x2: *mut f32, rows: i32, half_d: i32);
        pub fn galois_cuda_concat_halves_f32(x1: *const f32, x2: *const f32, out: *mut f32, rows: i32, half_d: i32);
        pub fn galois_cuda_pkm_fwd_f32(
            s1: *const f32, s2: *const f32, val_bank: *const f32, u: *const f32,
            out_idx: *mut i32, out_w: *mut f32, out: *mut f32, rows: i32, dim: i32, m: i32, r_rank: i32,
        );
        pub fn galois_cuda_pkm_bwd_f32(
            val_bank: *const f32, idx: *const i32, w: *const f32, u: *const f32, dout: *const f32,
            d_val_bank: *mut f32, du: *mut f32, ds1: *mut f32, ds2: *mut f32, rows: i32, dim: i32, m: i32, r_rank: i32,
        );
        pub fn galois_cuda_moe_experts_fwd_f32(
            h2: *const f32, tok_ids_host: *const i32, tok_wts_host: *const f32, offs_host: *const i32,
            w1_ptrs: *const *const f32, w2_ptrs: *const *const f32, ffn_out: *mut f32,
            rows: i32, dim: i32, d_e: i32, n_experts: i32,
        );
        pub fn galois_cuda_moe_experts_bwd_f32(
            h2: *const f32, dffn: *const f32, tok_ids_host: *const i32, tok_wts_host: *const f32, offs_host: *const i32,
            w1_ptrs: *const *const f32, w2_ptrs: *const *const f32,
            gw1_ptrs: *const *mut f32, gw2_ptrs: *const *mut f32,
            dh2: *mut f32, dw_host: *mut f32,
            rows: i32, dim: i32, d_e: i32, n_experts: i32,
        );
        pub fn galois_cuda_clifford3_fwd_f32(u: *const f32, v: *const f32, out: *mut f32, n_mv: i32);
        pub fn galois_cuda_clifford3_bwd_f32(u: *const f32, v: *const f32, dout: *const f32, du: *mut f32, dv: *mut f32, n_mv: i32);
        pub fn galois_cuda_quant2_per_row_f32(w: *const f32, wq: *mut f32, rows: i32, cols: i32);
        pub fn galois_cuda_ctx_gate_add_fwd_f32(x: *const f32, h: *const f32, e: *const f32, scale: *const f32, out: *mut f32, rows: i32, dim: i32);
        pub fn galois_cuda_ctx_gate_bwd_f32(h: *const f32, e: *const f32, scale: *const f32, dout: *const f32, dh: *mut f32, de: *mut f32, dscale: *mut f32, rows: i32, dim: i32);
        pub fn galois_cuda_causal_diff_fwd_f32(x: *const f32, out: *mut f32, batch: i32, seq_len: i32, dim: i32);
        pub fn galois_cuda_causal_diff_bwd_f32(dout: *const f32, dx: *mut f32, batch: i32, seq_len: i32, dim: i32);
        pub fn galois_cuda_cos_boundary_fwd_f32(q: *const f32, k: *const f32, p_out: *mut f32, batch: i32, seq_len: i32, dim: i32);
        pub fn galois_cuda_cos_boundary_bwd_f32(q: *const f32, k: *const f32, dp: *const f32, dq: *mut f32, dk: *mut f32, batch: i32, seq_len: i32, dim: i32);
        pub fn galois_cuda_hnet_ema_fwd_f32(c_in: *const f32, p_sel: *const f32, seq_offs_host: *const i32, c_bar: *mut f32, batch: i32, dim: i32);
        pub fn galois_cuda_hnet_ema_bwd_f32(c_in: *const f32, c_bar: *const f32, p_sel: *const f32, seq_offs_host: *const i32, d_cbar: *const f32, dc_in: *mut f32, dp_sel: *mut f32, batch: i32, n_sel: i32, dim: i32);
        pub fn galois_cuda_adaptive_landmark_attn_fwd_f32(
            q: *const f32, k: *const f32, v: *const f32, p_bnd: *const f32,
            chunk_id_host: *const i32, chunk_start_host: *const i32,
            kb: *mut f32, vb: *mut f32, wsum: *mut f32, out: *mut f32, lse: *mut f32,
            batch: i32, seq_len: i32, n_blk: i32, n_heads: i32, head_dim: i32,
        );
        pub fn galois_cuda_adaptive_landmark_attn_bwd_f32(
            q: *const f32, k: *const f32, v: *const f32, p_bnd: *const f32,
            chunk_id_host: *const i32, chunk_start_host: *const i32,
            kb: *const f32, vb: *const f32, wsum: *const f32,
            out: *const f32, dout: *const f32, lse: *const f32,
            dq: *mut f32, dk: *mut f32, dv: *mut f32, dp_bnd: *mut f32,
            batch: i32, seq_len: i32, n_blk: i32, n_heads: i32, head_dim: i32,
        );
        pub fn galois_cuda_mhc_pre_fwd_f32(x: *const f32, h_pre_host: *const f32, x_in: *mut f32, rows: i32, dim: i32);
        pub fn galois_cuda_mhc_pre_bwd_f32(x: *const f32, dx_in: *const f32, h_pre_host: *const f32, dx: *mut f32, dh_pre_host: *mut f32, rows: i32, dim: i32);
        pub fn galois_cuda_mhc_post_fwd_f32(x: *const f32, y: *const f32, h_and_hp_host: *const f32, x_new: *mut f32, rows: i32, dim: i32);
        pub fn galois_cuda_mhc_post_bwd_f32(x: *const f32, y: *const f32, dx_new: *const f32, h_and_hp_host: *const f32, dx: *mut f32, dy: *mut f32, dh_and_dhp_host: *mut f32, rows: i32, dim: i32);
        pub fn galois_cuda_mhc_pre_bwd_dev_f32(x: *const f32, dx_in: *const f32, h_pre_host: *const f32, dx: *mut f32, dh_pre_dev: *mut f32, rows: i32, dim: i32);
        pub fn galois_cuda_mhc_post_bwd_dev_f32(x: *const f32, y: *const f32, dx_new: *const f32, h_and_hp_host: *const f32, dx: *mut f32, dy: *mut f32, dh_and_dhp_dev: *mut f32, rows: i32, dim: i32);
        pub fn galois_cuda_engram4_gather_f32(t0: *const f32, t1: *const f32, t2: *const f32, t3: *const f32, idx4_host: *const i32, out: *mut f32, rows: i32, hd: i32);
        pub fn galois_cuda_engram4_scatter_add_f32(g0: *mut f32, g1: *mut f32, g2: *mut f32, g3: *mut f32, idx4_host: *const i32, d_out: *const f32, rows: i32, hd: i32);
        pub fn galois_cuda_pack_bf16_f32(src: *const f32, dst_bf16: *mut f32, n: usize);
        pub fn galois_cuda_unpack_bf16_f32(src_bf16: *const f32, dst: *mut f32, n: usize);
        pub fn galois_cuda_mhc_pre_fwd_bf16(x: *const f32, h_pre_host: *const f32, x_in: *mut f32, rows: i32, dim: i32);
        pub fn galois_cuda_mhc_post_fwd_bf16(x: *const f32, y: *const f32, h_and_hp_host: *const f32, x_new: *mut f32, rows: i32, dim: i32);
        pub fn galois_cuda_mhc_pre_bwd_bf16(x: *const f32, dx_in: *const f32, h_pre_host: *const f32, dx: *mut f32, dh_pre_dev: *mut f32, rows: i32, dim: i32);
        pub fn galois_cuda_mhc_post_bwd_bf16(x: *const f32, y: *const f32, dx_new: *const f32, h_and_hp_host: *const f32, dx: *mut f32, dy: *mut f32, dh_and_dhp_dev: *mut f32, rows: i32, dim: i32);
        pub fn galois_cuda_kvmerge_attn_fwd_f32(
            q: *const f32, k: *const f32, v: *const f32,
            bank_k_bf16_out: *mut f32, bank_v_bf16_out: *mut f32,
            bank_s_out: *mut f32, bank_pos_out: *mut f32, assign_out: *mut f32,
            out: *mut f32, lse: *mut f32,
            batch: i32, seq_len: i32, n_heads: i32, head_dim: i32, chunk_sz: i32, tau: f32,
        );
        pub fn galois_cuda_kvmerge_attn_bwd_f32(
            q: *const f32, bank_k_bf16: *const f32, bank_v_bf16: *const f32,
            bank_s: *const f32, bank_pos: *const f32, assign: *const f32,
            out: *const f32, dout: *const f32, lse: *const f32,
            dq: *mut f32, dk_acc: *mut f32, dv_acc: *mut f32,
            batch: i32, seq_len: i32, n_heads: i32, head_dim: i32, chunk_sz: i32,
        );
        pub fn galois_cuda_kvmerge_unb_fwd_f32(
            q: *const f32, k: *const f32, v: *const f32,
            assign_out: *mut f32, hist_active_out: *mut f32, hist_bp_out: *mut f32,
            out: *mut f32, lse: *mut f32,
            batch: i32, seq_len: i32, n_heads: i32, head_dim: i32, chunk_sz: i32, tau: f32,
        );
        pub fn galois_cuda_kvmerge_unb_bwd_f32(
            q: *const f32, k: *const f32, v: *const f32,
            assign: *const f32, hist_active: *const f32, hist_bp: *const f32,
            out: *const f32, dout: *const f32, lse: *const f32,
            dq: *mut f32, dk_acc: *mut f32, dv_acc: *mut f32,
            batch: i32, seq_len: i32, n_heads: i32, head_dim: i32, chunk_sz: i32,
        );
        pub fn galois_cuda_probe_1m_step_f32(
            k_in: *const f32,
            bank_sum: *mut f32, bank_unit_bf16: *mut f32, bank_s: *mut f32,
            cur_active_dev: *mut f32, overflow_dev: *mut f32,
            seq_len: i32, n_heads: i32, head_dim: i32, max_cap: i32, tau: f32,
            cur_active_host_out: *mut i32,
        );
        pub fn galois_cuda_ffn_reuse_route_f32(
            h2: *const f32, parent_host_out: *mut i32,
            batch: i32, seq_len: i32, dim: i32, tau: f32,
        );
        pub fn galois_cuda_kvmerge_stateful_fwd_f32(
            q: *const f32, k: *const f32, v: *const f32,
            bk: *mut f32, bv: *mut f32, bs: *mut f32, bp: *mut f32, cur_active_dev: *mut f32,
            out: *mut f32,
            seq_len: i32, n_heads: i32, head_dim: i32, chunk_sz: i32, t_base: i32, max_cap: i32, tau: f32,
        );
        pub fn galois_cuda_kvmerge_unb_stateful_fwd_f32(
            q: *const f32, k: *const f32, v: *const f32,
            st_bk: *mut f32, st_bv: *mut f32, st_bs: *mut f32, st_bp: *mut i32, st_cur_active: *mut i32,
            reset_lanes: *const i32,
            assign_out: *mut i32, hist_active_out: *mut i32, hist_bp_out: *mut i32,
            out: *mut f32, lse: *mut f32,
            batch: i32, seq_len: i32, n_heads: i32, head_dim: i32, chunk_sz: i32, bank_cap: i32, tau: f32,
        );
        pub fn galois_cuda_kvmerge_unb_stateful_bwd_f32(
            q: *const f32, k: *const f32, v: *const f32,
            final_bk: *const f32, final_bv: *const f32, final_bs: *const f32,
            assign: *const i32, hist_active: *const i32, hist_bp: *const i32,
            out: *const f32, dout: *const f32, lse: *const f32,
            dq: *mut f32, dk_acc: *mut f32, dv_acc: *mut f32,
            batch: i32, seq_len: i32, n_heads: i32, head_dim: i32, chunk_sz: i32, bank_cap: i32,
        );
        pub fn galois_cuda_mes_kv_fwd_f32(
            q: *const f32, k: *const f32, v: *const f32, beta_logit: *const f32,
            assign_out: *mut i32, k_old_out: *mut u16, v_old_out: *mut u16, mass_old_out: *mut f32,
            hist_mass_out: *mut f32, hist_bp_out: *mut u16, hist_act_out: *mut i32,
            final_bk_out: *mut f32, final_bv_out: *mut f32,
            out: *mut f32, lse: *mut f32,
            batch: i32, seq_len: i32, n_heads: i32, head_dim: i32, chunk_sz: i32, bank_cap: i32, tau: f32,
        );
        pub fn galois_cuda_mes_kv_bwd_f32(
            q: *const f32, k: *const f32, v: *const f32, beta_logit: *const f32,
            assign: *const i32, k_old_in: *const u16, v_old_in: *const u16, mass_old_in: *const f32,
            hist_mass: *const f32, hist_bp: *const u16, hist_act: *const i32,
            final_bk: *const f32, final_bv: *const f32,
            out: *const f32, dout: *const f32, lse: *const f32,
            dq: *mut f32, dk_acc: *mut f32, dv_acc: *mut f32, dbeta_logit_out: *mut f32,
            batch: i32, seq_len: i32, n_heads: i32, head_dim: i32, chunk_sz: i32, bank_cap: i32, tau: f32,
        );
        pub fn galois_cuda_mes_kv_fwd_shared_f32(
            q: *const f32, k: *const f32, v: *const f32, beta_logit: *const f32,
            assign_out: *mut i32, k_old_out: *mut u16, v_old_out: *mut u16, mass_old_out: *mut f32,
            hist_mass_out: *mut f32, hist_bp_out: *mut u16, hist_act_out: *mut i32,
            hist_bk16_out: *mut u16, hist_bv16_out: *mut u16,
            final_bk_out: *mut f32, final_bv_out: *mut f32,
            out: *mut f32, lse: *mut f32,
            batch: i32, seq_len: i32, n_heads: i32, head_dim: i32, chunk_sz: i32, bank_cap: i32, tau: f32,
        );
        pub fn galois_cuda_mes_kv_bwd_shared_f32(
            q: *const f32, k: *const f32, v: *const f32, beta_logit: *const f32,
            assign: *const i32, k_old_in: *const u16, v_old_in: *const u16, mass_old_in: *const f32,
            hist_mass: *const f32, hist_bp: *const u16, hist_act: *const i32,
            final_bk: *const f32, final_bv: *const f32,
            ext_gk: *const f32, ext_gv: *const f32,
            out: *const f32, dout: *const f32, lse: *const f32,
            dq: *mut f32, dk_acc: *mut f32, dv_acc: *mut f32, dbeta_logit_out: *mut f32,
            batch: i32, seq_len: i32, n_heads: i32, head_dim: i32, chunk_sz: i32, bank_cap: i32, tau: f32,
        );
        pub fn galois_cuda_mes_kv_readonly_fwd_f32(
            q: *const f32,
            hist_bk16: *const u16, hist_bv16: *const u16,
            hist_mass: *const f32, hist_bp: *const u16,
            out: *mut f32, lse: *mut f32,
            batch: i32, seq_len: i32, n_heads: i32, head_dim: i32, chunk_sz: i32, bank_cap: i32,
        );
        pub fn galois_cuda_mes_kv_readonly_bwd_f32(
            q: *const f32,
            hist_bk16: *const u16, hist_bv16: *const u16,
            hist_mass: *const f32, hist_bp: *const u16,
            out: *const f32, dout: *const f32, lse: *const f32,
            dq: *mut f32, ext_gk_acc: *mut f32, ext_gv_acc: *mut f32,
            batch: i32, seq_len: i32, n_heads: i32, head_dim: i32, chunk_sz: i32, bank_cap: i32,
        );
        pub fn galois_cuda_mes_beta_l1_f32(
            beta_logit: *const f32, dbeta_logit: *mut f32, n: i32, lambda: f32,
        );
        pub fn galois_cuda_mes_key_shift_fwd_f32(
            k_in: *const f32, q_in: *const f32, shift_logit: *const f32, k_out: *mut f32,
            batch: i32, seq_len: i32, n_heads: i32, head_dim: i32,
        );
        pub fn galois_cuda_mes_key_shift_bwd_f32(
            k_in: *const f32, q_in: *const f32, shift_logit: *const f32, dk_out: *const f32,
            dk_in_acc: *mut f32, dq_in_acc: *mut f32, dshift_logit_out: *mut f32,
            batch: i32, seq_len: i32, n_heads: i32, head_dim: i32,
        );
        pub fn galois_cuda_mes_lse_merge_fwd_f32(
            o_swa: *const f32, lse_swa: *const f32, o_lm: *const f32, lse_lm: *const f32,
            gloc: *const f32, gglb: *const f32, out: *mut f32,
            batch: i32, seq_len: i32, n_heads: i32, head_dim: i32,
        );
        pub fn galois_cuda_mes_lse_merge_bwd_f32(
            o_swa: *const f32, lse_swa: *const f32, o_lm: *const f32, lse_lm: *const f32,
            gloc: *const f32, gglb: *const f32, dout: *const f32,
            o_union_out: *mut f32, do_swa_out: *mut f32, do_lm_out: *mut f32,
            dgloc_out: *mut f32, dgglb_out: *mut f32,
            batch: i32, seq_len: i32, n_heads: i32, head_dim: i32,
        );
        pub fn galois_cuda_byte_surprisal_f32(
            aux_logits: *const f32, tokens_host: *const i32, out_surp: *mut f32,
            batch: i32, seq_len: i32,
        );
        pub fn galois_cuda_gga_fwd_f32(
            q: *const f32, k: *const f32, v: *const f32, u_raw: *const f32,
            q_tilde: *mut f32, k_tilde: *mut f32, v_tilde: *mut f32, u_all: *mut f32,
            b: i32, t: i32, g: i32,
        );
        pub fn galois_cuda_gga_push_fwd_f32(
            u_raw: *const f32, u_chunk: *const f32, o_tilde: *const f32, o: *mut f32,
            b: i32, t: i32, g: i32,
        );
        pub fn galois_cuda_gga_push_bwd_f32(
            u_raw: *const f32, u_chunk: *const f32, d_o: *const f32, d_o_tilde: *mut f32,
            b: i32, t: i32, g: i32,
        );
        pub fn galois_cuda_gga_bwd_f32(
            q: *const f32, k: *const f32, v: *const f32, o_tilde: *const f32,
            u_raw: *const f32, u_all: *const f32,
            d_o: *const f32, d_q_tilde: *const f32, d_k_tilde: *const f32, d_v_tilde: *const f32,
            d_q: *mut f32, d_k: *mut f32, d_v: *mut f32, d_u_raw: *mut f32,
            b: i32, t: i32, g: i32,
        );
        pub fn galois_cuda_l2_norm_hd_fwd_f32(
            x: *const f32, y: *mut f32, inv_norm: *mut f32, n: i32, hd: i32, eps: f32,
        );
        pub fn galois_cuda_l2_norm_hd_bwd_f32(
            y: *const f32, inv_norm: *const f32, dy: *const f32, dx: *mut f32, n: i32, hd: i32,
        );
        pub fn galois_cuda_dpb_fa_fwd_f32(
            q: *const f32, k: *const f32, v: *const f32, gamma: *const f32,
            o: *mut f32, o_pos: *mut f32, o_neg: *mut f32, z_pos: *mut f32, z_neg: *mut f32,
            b: i32, t: i32, h: i32, hd: i32, scale: f32, eps: f32,
        );
        pub fn galois_cuda_dpb_fa_bwd_f32(
            q: *const f32, k: *const f32, v: *const f32, gamma: *const f32,
            o_pos: *const f32, o_neg: *const f32, z_pos: *const f32, z_neg: *const f32,
            do_: *const f32, dq: *mut f32, dk: *mut f32, dv: *mut f32, dgamma: *mut f32,
            b: i32, t: i32, h: i32, hd: i32, scale: f32,
        );
        pub fn galois_cuda_crea_fwd_f32(
            q: *const f32, k: *const f32, v: *const f32, b_inj: *const f32, g_raw: *const f32,
            z: *mut f32, h_tanh: *mut f32, a_mat: *mut f32,
            b: i32, t: i32, h: i32, hd: i32, scale: f32,
        );
        pub fn galois_cuda_crea_bwd_f32(
            q: *const f32, k: *const f32, v: *const f32, a_mat: *const f32,
            z: *const f32, h_tanh: *const f32, g_raw: *const f32, dz: *const f32,
            dq: *mut f32, dk: *mut f32, dv: *mut f32, db_inj: *mut f32, d_g_raw: *mut f32,
            b: i32, t: i32, h: i32, hd: i32, scale: f32,
        );
        pub fn galois_cuda_masked_sdpa_fwd_f32(
            q: *const f32, k: *const f32, v: *const f32, active_mask: *const f32,
            o: *mut f32, lse: *mut f32, b: i32, t: i32, h: i32, hd: i32, scale: f32,
        );
        pub fn galois_cuda_masked_sdpa_bwd_f32(
            q: *const f32, k: *const f32, v: *const f32, o: *const f32, lse: *const f32,
            do_: *const f32, active_mask: *const f32,
            dq: *mut f32, dk: *mut f32, dv: *mut f32, b: i32, t: i32, h: i32, hd: i32, scale: f32,
        );
        pub fn galois_cuda_asqe_update_fwd_f32(
            s_in: *const f32, cand: *const f32, alpha_raw: *const f32, active_in: *const f32,
            s_out: *mut f32, active_out: *mut f32, bt: i32, h: i32, hd: i32, tau: f32,
        );
        pub fn galois_cuda_asqe_update_bwd_f32(
            s_in: *const f32, cand: *const f32, alpha_raw: *const f32, active_in: *const f32,
            ds_out: *const f32, ds_in: *mut f32, dcand: *mut f32, dalpha_raw: *mut f32,
            bt: i32, h: i32, hd: i32,
        );
        pub fn galois_cuda_tpr_prep_fwd_f32(
            proj: *const f32, gates_raw: *const f32,
            r1: *mut f32, r1_inv: *mut f32, r2: *mut f32, r2_inv: *mut f32,
            q1: *mut f32, q1_inv: *mut f32, q2: *mut f32, q2_inv: *mut f32,
            f: *mut f32, gamma: *mut f32, beta: *mut f32, rows: i32, h: i32, r2_act: i32, topk: i32,
        );
        pub fn galois_cuda_tpr_prep_bwd_f32(
            r1: *const f32, r1_inv: *const f32, r2: *const f32, r2_inv: *const f32,
            q1: *const f32, q1_inv: *const f32, q2: *const f32, q2_inv: *const f32,
            gamma: *const f32, beta: *const f32,
            dr1_n: *const f32, dr2_n: *const f32, dq1_n: *const f32, dq2_n: *const f32,
            df: *const f32, dgam: *const f32, dbet: *const f32,
            dproj: *mut f32, dgates_raw: *mut f32, rows: i32, h: i32, r2_act: i32, topk: i32,
        );
        pub fn galois_cuda_bi_sparse_freeze_tpr_fwd_f32(
            r1: *const f32, r2: *const f32, q1: *const f32, q2: *const f32, f: *const f32,
            gamma: *const f32, beta: *const f32, y: *mut f32, s_ckpt: *mut f32,
            b: i32, t: i32, h: i32,
        );
        pub fn galois_cuda_bi_sparse_freeze_tpr_bwd_f32(
            r1: *const f32, r2: *const f32, q1: *const f32, q2: *const f32, f: *const f32,
            gamma: *const f32, beta: *const f32, s_ckpt: *const f32, dy: *const f32,
            dr1: *mut f32, dr2: *mut f32, dq1: *mut f32, dq2: *mut f32, df: *mut f32,
            dgamma: *mut f32, dbeta: *mut f32, b: i32, t: i32, h: i32,
        );
        pub fn galois_cuda_tri_delta_tpr_fwd_f32(
            r1: *const f32, r2: *const f32, q1: *const f32, q2: *const f32, f: *const f32,
            gamma: *const f32, beta: *const f32, y: *mut f32, s_ckpt: *mut f32,
            b: i32, t: i32, h: i32,
        );
        pub fn galois_cuda_tri_delta_tpr_fwd_surp_f32(
            r1: *const f32, r2: *const f32, q1: *const f32, q2: *const f32, f: *const f32,
            gamma: *const f32, beta: *const f32, y: *mut f32, s_ckpt: *mut f32,
            surp_out: *mut f32, b: i32, t: i32, h: i32,
        );
        pub fn galois_cuda_kron_overflow_fwd_f32(
            r1: *const f32, r2: *const f32, q1: *const f32, q2: *const f32, f: *const f32,
            y_base: *const f32, alpha_raw: *const f32, surp: *const f32,
            y_out: *mut f32, o_bank: *mut f32, lse: *mut f32,
            bank_pos: *mut i32, prefix_cnt: *mut i32, bank_len: *mut i32,
            tau: f32, alpha_bias: f32, cap: i32, b: i32, t: i32, h: i32,
        );
        pub fn galois_cuda_kron_overflow_bwd_f32(
            r1: *const f32, r2: *const f32, q1: *const f32, q2: *const f32, f: *const f32,
            alpha_raw: *const f32, o_bank: *const f32, lse: *const f32,
            bank_pos: *const i32, prefix_cnt: *const i32, dy: *const f32,
            dr1: *mut f32, dr2: *mut f32, dq1: *mut f32, dq2: *mut f32, df: *mut f32,
            dalpha_raw: *mut f32,
            alpha_bias: f32, cap: i32, b: i32, t: i32, h: i32,
        );
        pub fn galois_cuda_kron_overflow_v2_fwd_f32(
            r1: *const f32, r2: *const f32, q1: *const f32, q2: *const f32, f: *const f32,
            y_base: *const f32, alpha_raw: *const f32, surp: *const f32,
            tau_surp_raw: *const f32, tau_merge_raw: *const f32,
            y_out: *mut f32, o_bank: *mut f32, lse: *mut f32,
            mer_r1: *mut f32, mer_r2: *mut f32, mer_f: *mut f32, mer_inv: *mut f32,
            meta_i32: *mut i32, bank_len: *mut i32,
            tau: f32, merge_tau: f32, alpha_bias: f32, cap: i32, attn_mode: i32,
            b: i32, t: i32, h: i32,
        );
        pub fn galois_cuda_kron_overflow_v2_bwd_f32(
            r1: *const f32, r2: *const f32, f: *const f32, surp: *const f32,
            tau_surp_raw: *const f32, tau_merge_raw: *const f32,
            mer_r1: *const f32, mer_r2: *const f32, mer_f: *const f32, mer_inv: *const f32,
            q1: *const f32, q2: *const f32, alpha_raw: *const f32,
            o_bank: *const f32, lse: *const f32, meta_i32: *const i32, dy: *const f32,
            dr1: *mut f32, dr2: *mut f32, dq1: *mut f32, dq2: *mut f32, df: *mut f32,
            dalpha_raw: *mut f32, dtau_surp_raw: *mut f32, dtau_merge_raw: *mut f32,
            tau: f32, merge_tau: f32, alpha_bias: f32, attn_mode: i32, b: i32, t: i32, h: i32,
        );
        pub fn galois_cuda_tri_delta_tpr_bwd_f32(
            r1: *const f32, r2: *const f32, q1: *const f32, q2: *const f32, f: *const f32,
            gamma: *const f32, beta: *const f32, s_ckpt: *const f32, dy: *const f32,
            dr1: *mut f32, dr2: *mut f32, dq1: *mut f32, dq2: *mut f32, df: *mut f32,
            dgamma: *mut f32, dbeta: *mut f32, b: i32, t: i32, h: i32,
        );
        pub fn galois_cuda_ws_dps_fwd_f32(
            v: *const f32, gates_raw: *const f32, y: *mut f32, s_ckpt: *mut f32,
            b: i32, t: i32, h: i32, hd: i32,
        );
        pub fn galois_cuda_ws_dps_bwd_f32(
            v: *const f32, gates_raw: *const f32, s_ckpt: *const f32, dy: *const f32,
            dv: *mut f32, d_gates_raw: *mut f32, b: i32, t: i32, h: i32, hd: i32,
        );
        pub fn galois_cuda_qaks_shift_fwd_f32(
            k: *const f32, q: *const f32, theta_raw: *const f32,
            k_out: *mut f32, inv_norm: *mut f32, b: i32, t: i32, h: i32,
        );
        pub fn galois_cuda_qaks_shift_bwd_f32(
            k: *const f32, q: *const f32, k_out: *const f32, inv_norm: *const f32,
            theta_raw: *const f32, dk_out: *const f32,
            dk: *mut f32, dq_accum: *mut f32, dtheta_raw: *mut f32, b: i32, t: i32, h: i32,
        );
        pub fn galois_cuda_qaks_swiglu_fwd_f32(
            k: *const f32, q: *const f32, gv: *const f32, base_theta: *const f32,
            k_out: *mut f32, inv_norm: *mut f32, b: i32, t: i32, h: i32,
        );
        pub fn galois_cuda_qaks_swiglu_bwd_f32(
            k: *const f32, q: *const f32, k_out: *const f32, inv_norm: *const f32,
            gv: *const f32, base_theta: *const f32, dk_out: *const f32,
            dk: *mut f32, dq_accum: *mut f32, dgv: *mut f32, dbase_accum: *mut f32,
            b: i32, t: i32, h: i32,
        );
        pub fn galois_cuda_qaks_shift_hd64_fwd_f32(
            k: *const f32, q: *const f32, theta_raw: *const f32,
            k_out: *mut f32, inv_norm: *mut f32, b: i32, t: i32, h: i32,
        );
        pub fn galois_cuda_qaks_shift_hd64_bwd_f32(
            k: *const f32, q: *const f32, k_out: *const f32, inv_norm: *const f32,
            theta_raw: *const f32, dk_out: *const f32,
            dk: *mut f32, dq_accum: *mut f32, dtheta_raw: *mut f32, b: i32, t: i32, h: i32,
        );
        pub fn galois_cuda_qaks_swiglu_hd64_fwd_f32(
            k: *const f32, q: *const f32, gv: *const f32,
            k_out: *mut f32, inv_norm: *mut f32, b: i32, t: i32, h: i32,
        );
        pub fn galois_cuda_qaks_swiglu_hd64_bwd_f32(
            k: *const f32, q: *const f32, k_out: *const f32, inv_norm: *const f32,
            gv: *const f32, dk_out: *const f32,
            dk: *mut f32, dq_accum: *mut f32, dgv: *mut f32, b: i32, t: i32, h: i32,
        );
        pub fn galois_cuda_monarch_ffn_fwd_bf16(
            h2: *const f32, w1: *const f32, w2: *const f32,
            x2_inout: *mut f32, z_bf16_out: *mut f32, u_bf16_out: *mut f32,
            rows: i32, d: i32, g: i32, h_g: i32,
        );
        pub fn galois_cuda_monarch_ffn_bwd_bf16(
            dx2: *const f32, z_bf16: *const f32, u_bf16: *const f32,
            w1: *const f32, w2: *const f32,
            dh2_out: *mut f32, gw1: *mut f32, gw2: *mut f32,
            rows: i32, d: i32, g: i32, h_g: i32,
        );
        pub fn galois_cuda_monarch_linear_fwd_bf16(
            x_in: *const f32, w: *const f32, x_inout: *mut f32, z_bf16_out: *mut f32,
            rows: i32, d: i32, g: i32,
        );
        pub fn galois_cuda_monarch_linear_bwd_bf16(
            dout: *const f32, z_bf16: *const f32, w: *const f32,
            dx_out: *mut f32, gw: *mut f32,
            rows: i32, d: i32, g: i32,
        );
        pub fn galois_cuda_phasor_pack_fwd_f32(
            x: *const f32, omega: *const f32,
            span_start_host: *const i32, span_end_host: *const i32,
            out: *mut f32, total_slots: i32, dim: i32,
        );
        pub fn galois_cuda_phasor_pack_bwd_f32(
            x: *const f32, omega: *const f32,
            span_start_host: *const i32, span_end_host: *const i32,
            dout: *const f32, dx_inout: *mut f32, domega_inout: *mut f32,
            total_slots: i32, dim: i32,
        );
        pub fn galois_cuda_phasor_unbind_fwd_f32(
            c_in: *const f32, omega: *const f32,
            chunk_of_tok_host: *const i32, chunk_pos_host: *const i32,
            out: *mut f32, rows: i32, dim: i32,
        );
        pub fn galois_cuda_phasor_unbind_bwd_f32(
            c_in: *const f32, omega: *const f32,
            dec_start_host: *const i32, dec_end_host: *const i32,
            dout: *const f32, dc_in_out: *mut f32, domega_inout: *mut f32,
            total_slots: i32, dim: i32,
        );
        pub fn galois_cuda_hmon_moe_ffn_fwd_bf16(
            h2: *const f32, w1: *const f32, w2: *const f32, w_r: *const f32,
            b_r_inout: *mut f32, x2_inout: *mut f32,
            z_pack_bf16_out: *mut f32, u_pack_bf16_out: *mut f32, y_pack_bf16_out: *mut f32,
            tok_route_out: *mut i32, tok_gate_out: *mut f32, slot_tok_out: *mut i32,
            rows: i32, d: i32, g_cnt: i32, e_sub: i32, h_e: i32, cap: i32, update_bias: i32,
        );
        pub fn galois_cuda_hmon_moe_ffn_bwd_bf16(
            dx2: *const f32,
            z_pack_bf16: *const f32, u_pack_bf16: *const f32, y_pack_bf16: *const f32,
            tok_route: *const i32, tok_gate: *const f32, slot_tok: *const i32,
            w1: *const f32, w2: *const f32, w_r: *const f32,
            dh2_out: *mut f32, gw1: *mut f32, gw2: *mut f32, gw_r: *mut f32,
            rows: i32, d: i32, g_cnt: i32, e_sub: i32, h_e: i32, cap: i32,
        );
        pub fn galois_cuda_pixel_pack_fwd_f32(
            tokens_host: *const i32, byte_emb: *const f32, eraw: *const f32, pack_out: *mut f32,
            b: i32, t: i32, m: i32, m_act: i32, k: i32, d_b: i32, d_e: i32,
        );
        pub fn galois_cuda_pixel_pack_bwd_f32(
            d_pack: *const f32, tokens_host: *const i32, g_byte_emb: *mut f32, d_eraw_inout: *mut f32,
            b: i32, t: i32, m: i32, m_act: i32, k: i32, d_b: i32, d_e: i32,
        );
        pub fn galois_cuda_pixel_cond_fwd_f32(
            z_slot: *const f32, e_cond: *const f32, cond_emb: *const f32, targets_host: *const i32,
            u_out: *mut f32, b: i32, t: i32, m: i32, k: i32, d_h: i32,
        );
        pub fn galois_cuda_pixel_cond_bwd_f32(
            du: *const f32, z_slot: *const f32, e_cond: *const f32, cond_emb: *const f32,
            targets_host: *const i32, dz_slot: *mut f32, de_cond: *mut f32, g_cond_emb: *mut f32,
            b: i32, t: i32, m: i32, k: i32, d_h: i32,
        );
        pub fn galois_cuda_comm_pool_fwd_f32(x: *const f32, w: *const f32, out: *mut f32, b: i32, t: i32, m: i32, k: i32, d: i32);
        pub fn galois_cuda_comm_pool_bwd_f32(dout: *const f32, x: *const f32, w: *const f32, dx: *mut f32, gw: *mut f32, b: i32, t: i32, m: i32, k: i32, d: i32);
        pub fn galois_cuda_comm_bcast_fwd_f32(a: *const f32, w: *const f32, out: *mut f32, b: i32, t: i32, m: i32, k: i32, d: i32);
        pub fn galois_cuda_comm_bcast_bwd_f32(dout: *const f32, a: *const f32, w: *const f32, da: *mut f32, gw: *mut f32, b: i32, t: i32, m: i32, k: i32, d: i32);
        pub fn galois_cuda_add_row_vec_fwd_f32(x: *const f32, vec: *const f32, out: *mut f32, rows: i32, d: i32);
        pub fn galois_cuda_add_row_vec_bwd_f32(dout: *const f32, gvec: *mut f32, rows: i32, d: i32);
        pub fn galois_cuda_reqboard_fwd_f32(
            rk: *const f32, rv: *const f32, ak: *const f32,
            post_logit: *const f32, res_logit: *const f32,
            out: *mut f32, ckpt_k: *mut f32, ckpt_v: *mut f32, ckpt_o: *mut f32,
            b: i32, t: i32, h: i32, n_ckpt: i32,
        );
        pub fn galois_cuda_reqboard_bwd_f32(
            dout: *const f32, rk: *const f32, rv: *const f32, ak: *const f32,
            post_logit: *const f32, res_logit: *const f32,
            ckpt_k: *const f32, ckpt_v: *const f32, ckpt_o: *const f32,
            drk: *mut f32, drv: *mut f32, dak: *mut f32,
            dpost_logit: *mut f32, dres_logit: *mut f32,
            b: i32, t: i32, h: i32, n_ckpt: i32,
        );
        pub fn galois_cuda_block_rr_route_gather_fwd_f32(
            h: *const f32, h_k: *const f32, r_src: *const f32, r_q: *const f32,
            idx_out: *mut i32, w_out: *mut f32, pair_in: *mut f32,
            b: i32, m: i32, ds: i32,
        );
        pub fn galois_cuda_block_rr_route_gather_bwd_f32(
            d_pair_in: *const f32, d_w_route: *const f32, idx: *const i32, w_route: *const f32,
            h_k: *const f32, r_q: *const f32,
            dh: *mut f32, dh_k: *mut f32, dr_src: *mut f32, dr_q: *mut f32,
            b: i32, m: i32, ds: i32,
        );
        pub fn galois_cuda_block_rr_read_fwd_f32(
            tq: *const f32, ans: *const f32, w_route: *const f32, idx: *const i32,
            out: *mut f32, alpha_out: *mut f32,
            b: i32, t: i32, m: i32, p: i32, ds: i32,
        );
        pub fn galois_cuda_block_rr_read_bwd_f32(
            dout: *const f32, tq: *const f32, ans: *const f32, w_route: *const f32,
            alpha: *const f32, idx: *const i32,
            dtq: *mut f32, dans: *mut f32, dw_route: *mut f32,
            b: i32, t: i32, m: i32, p: i32, ds: i32,
        );

        // DeltaStream v1.1 (Zenodo 25110505) custom CUDA kernels
        pub fn galois_cuda_ds11_qaks_shift_fwd_f32(
            k: *const f32, q: *const f32, theta_raw: *const f32,
            k_out: *mut f32, inv_norm: *mut f32, b: i32, t: i32, h: i32, hd: i32,
        );
        pub fn galois_cuda_ds11_qaks_shift_bwd_f32(
            k: *const f32, q: *const f32, k_out: *const f32, inv_norm: *const f32,
            theta_raw: *const f32, dk_out: *const f32,
            dk: *mut f32, dq_accum: *mut f32, dtheta_raw: *mut f32, b: i32, t: i32, h: i32, hd: i32,
        );
        pub fn galois_cuda_ds11_qaks_swiglu_fwd_f32(
            k: *const f32, q: *const f32, gv: *const f32,
            k_out: *mut f32, inv_norm: *mut f32, b: i32, t: i32, h: i32, hd: i32,
        );
        pub fn galois_cuda_ds11_qaks_swiglu_bwd_f32(
            k: *const f32, q: *const f32, k_out: *const f32, inv_norm: *const f32,
            gv: *const f32, dk_out: *const f32,
            dk: *mut f32, dq_accum: *mut f32, dgv: *mut f32, b: i32, t: i32, h: i32, hd: i32,
        );
        pub fn galois_cuda_ds11_deltaflow_fwd_f32(
            q: *const f32, k: *const f32, v: *const f32,
            alpha_sig: *const f32, beta_sig: *const f32,
            prev_s_ckpt: *const f32, gamma_flow: *const f32,
            out: *mut f32, s_ckpt: *mut f32, s_final: *mut f32, res_norm: *mut f32,
            b: i32, t: i32, h: i32, hd: i32,
        );
        pub fn galois_cuda_ds11_deltaflow_bwd_f32(
            q: *const f32, k: *const f32, v: *const f32,
            alpha_sig: *const f32, beta_sig: *const f32,
            prev_s_ckpt: *const f32, gamma_flow: *const f32,
            s_ckpt: *const f32, res_norm: *const f32,
            dout: *const f32, dres_norm: *const f32,
            ds_final: *const f32, ds_ckpt_in: *const f32,
            dq: *mut f32, dk: *mut f32, dv: *mut f32,
            dalpha_sig: *mut f32, dbeta_sig: *mut f32,
            dprev_s_ckpt: *mut f32, dgamma_flow: *mut f32,
            b: i32, t: i32, h: i32, hd: i32,
        );
        pub fn galois_cuda_ds11_synapse_ttt_fwd_f32(
            q: *const f32, k: *const f32, v: *const f32,
            alpha_sig: *const f32, eta_sig: *const f32, w0: *const f32,
            out: *mut f32, w_ckpt: *mut f32, b: i32, t: i32, h: i32, hd: i32,
        );
        pub fn galois_cuda_ds11_synapse_ttt_bwd_f32(
            q: *const f32, k: *const f32, v: *const f32,
            alpha_sig: *const f32, eta_sig: *const f32, w0: *const f32,
            w_ckpt: *const f32, dout: *const f32,
            dq: *mut f32, dk: *mut f32, dv: *mut f32,
            dalpha_sig: *mut f32, deta_sig: *mut f32, dw0: *mut f32,
            b: i32, t: i32, h: i32, hd: i32,
        );
        pub fn galois_cuda_ds11_mpersist_fwd_f32(
            q: *const f32, k: *const f32, v: *const f32,
            k0: *const f32, v0: *const f32,
            w_surp: *const f32, b_surp: *const f32, p_anchor: *const f32,
            out: *mut f32, final_k: *mut f32, final_v: *mut f32,
            lse_read: *mut f32, surp_tape: *mut f32,
            undo_slot: *mut i32, undo_tok: *mut i32,
            undo_lse_route: *mut f32, undo_occ_pen: *mut f32,
            undo_k: *mut f32, undo_v: *mut f32, p_star_out: *mut f32,
            ste_scale: f32, b: i32, t: i32, h: i32, hd: i32,
        );
        pub fn galois_cuda_ds11_mpersist_bwd_f32(
            q: *const f32, k: *const f32, v: *const f32,
            w_surp: *const f32, b_surp: *const f32, p_anchor: *const f32,
            final_k: *const f32, final_v: *const f32,
            lse_read: *const f32, surp_tape: *const f32,
            undo_slot: *const i32, undo_tok: *const i32,
            undo_lse_route: *const f32, undo_occ_pen: *const f32,
            undo_k: *const f32, undo_v: *const f32,
            dout: *const f32, dfinal_k: *const f32, dfinal_v: *const f32,
            dq: *mut f32, dk: *mut f32, dv: *mut f32,
            dk0: *mut f32, dv0: *mut f32, dw_surp: *mut f32, db_surp: *mut f32,
            ste_scale: f32, b: i32, t: i32, h: i32, hd: i32,
        );
        pub fn galois_cuda_moe4_prep_fwd_f32(
            z_fam_raw: *const f32, b_fam: *const f32,
            k_kv: *const f32, q_kv: *const f32, beta_kv_raw: *const f32,
            q1_tpr: *const f32, w_kv_sh: *const f32, w_tpr_sh: *const f32,
            probs4_out: *mut f32, beta_kv_routed: *mut f32, gates_sum4_accum: *mut f32,
            b_fam_bal: f32, b_kv_bal: f32, b_tpr_bal: f32,
            rows: i32, d_kv: i32, h_kv: i32, d_tpr: i32,
        );
        pub fn galois_cuda_moe4_combine_fwd_f32(
            y_kv: *const f32, y_tpr: *const f32, probs4: *const f32,
            y_comb: *mut f32, rows: i32, d_kv: i32, h_kv: i32, d_tpr: i32,
        );
        pub fn galois_cuda_moe4_split_dy_f32(
            dy_comb: *const f32, probs4: *const f32,
            dy_kv: *mut f32, dy_tpr: *mut f32, rows: i32, d_kv: i32, h_kv: i32, d_tpr: i32,
        );
        pub fn galois_cuda_moe4_router_bwd_f32(
            dy_comb: *const f32, y_kv: *const f32, y_tpr: *const f32, probs4: *const f32,
            k_kv: *const f32, q_kv: *const f32, q1_tpr: *const f32,
            dbeta_kv_routed: *const f32, w_kv_sh: *const f32, w_tpr_sh: *const f32,
            dz_fam_out: *mut f32, db_fam_accum: *mut f32, dw_kv_sh_accum: *mut f32, dw_tpr_sh_accum: *mut f32,
            dq_kv_inout: *mut f32, dk_kv_inout: *mut f32, dq1_tpr_inout: *mut f32,
            rows: i32, d_kv: i32, h_kv: i32, d_tpr: i32,
        );
        pub fn galois_cuda_flagship_axpby_f32(
            dst: *mut f32, src: *const f32, alpha: f32, beta: f32, n: i32,
        );
        pub fn galois_cuda_flagship_dechunk_pos_prep_f32(
            x_enc: *const f32, dechunk_slots: *const f32, coarse_scale: *const f32, chunk_pos_emb: *const f32,
            x_dec_out: *mut f32, pos_host: *const i32, rows: i32, dl: i32, ks: i32,
        );
        pub fn galois_cuda_flagship_local_prep_ring_f32(
            h1: *const f32, canon_w: *const f32, q_n: *const f32, k_n: *const f32, v_in: *const f32, ks_logit: *const f32,
            canon_ring: *mut f32, prev_qn_ring: *mut f32, k_ring: *mut f32, v_ring: *mut f32,
            c4_out: *mut f32, q_rope_out: *mut f32,
            start_pos: i32, rows: i32, dim: i32, n_heads: i32, head_dim: i32, ring_cap: i32,
        );
        pub fn galois_cuda_flagship_trunk_ring_write_f32(
            q_in: *const f32, k_in: *const f32, v_in: *const f32,
            q_out: *mut f32, k_ring: *mut f32, v_ring: *mut f32,
            m_pos: i32, dim: i32, head_dim: i32, ring_cap: i32, use_rope: i32,
        );
        pub fn galois_cuda_flagship_ring_sdpa_f32(
            q: *const f32, k_ring: *const f32, v_ring: *const f32,
            out: *mut f32, lse_out: *mut f32,
            start_pos: i32, rows: i32, n_heads: i32, head_dim: i32, swa_win: i32, ring_cap: i32,
        );
        pub fn galois_cuda_flagship_mes_bank_step_f32(
            q_norm: *const f32, k_norm: *const f32, v_pre: *const f32, beta_routed: *const f32,
            bk: *mut f32, bv: *mut f32, bk16: *mut f32, bv16: *mut f32,
            bmass: *mut f32, butil: *mut f32, udelta: *mut f32,
            bpos: *mut i32, act_arr: *mut i32,
            pend_k: *mut f32, pend_v: *mut f32, pend_beta: *mut f32,
            o_lm_out: *mut f32, lse_lm_out: *mut f32,
            m_pos: i32, h_kv: i32, hd_kv: i32, chunk_kv: i32, cap_kv: i32, tau_kv: f32,
        );
        pub fn galois_cuda_flagship_qaks_tpr_step_f32(
            r1_in: *const f32, r2_in: *const f32, q1_in: *const f32, q2_in: *const f32,
            f_in: *const f32, gam_in: *const f32, bet_in: *const f32, gv_qaks: *const f32,
            prev_q1: *mut f32, tpr_s: *mut f32, y_tpr_out: *mut f32,
            m_pos: i32, h_tpr: i32,
        );
    }
