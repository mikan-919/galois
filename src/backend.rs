//! Unified compute backend: pure-Rust CPU reference & custom CUDA C++ FFI kernels (v3 Batched).

#[cfg(feature = "cuda")]
mod ffi {
    use std::ffi::c_void;
    extern "C" {
        pub fn galois_cuda_malloc(bytes: usize) -> *mut c_void;
        pub fn galois_cuda_free(ptr: *mut c_void);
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
    }
}

/// Device-resident contiguous f32 buffer (Vec<f32> on CPU, pooled RAII CUDA buffer on GPU).
pub struct Buf {
    #[cfg(not(feature = "cuda"))]
    pub data: Vec<f32>,
    #[cfg(feature = "cuda")]
    ptr: *mut f32,
    len: usize,
}

#[cfg(feature = "cuda")]
impl Drop for Buf {
    fn drop(&mut self) {
        unsafe { ffi::galois_cuda_free(self.ptr as *mut std::ffi::c_void) };
    }
}

impl Buf {
    /// Allocate uninitialized device memory (zero cudaMemset overhead for overwritten outputs).
    pub fn uninit(len: usize) -> Self {
        #[cfg(not(feature = "cuda"))]
        {
            Self { data: vec![0.0; len], len }
        }
        #[cfg(feature = "cuda")]
        {
            let bytes = len.max(1) * std::mem::size_of::<f32>();
            let ptr = unsafe { ffi::galois_cuda_malloc(bytes) as *mut f32 };
            Self { ptr, len }
        }
    }

    pub fn zeros(len: usize) -> Self {
        #[cfg(not(feature = "cuda"))]
        {
            Self { data: vec![0.0; len], len }
        }
        #[cfg(feature = "cuda")]
        {
            let bytes = len.max(1) * std::mem::size_of::<f32>();
            let ptr = unsafe {
                let p = ffi::galois_cuda_malloc(bytes);
                ffi::galois_cuda_memset_zero(p, bytes);
                p as *mut f32
            };
            Self { ptr, len }
        }
    }

    pub fn from_slice(src: &[f32]) -> Self {
        #[cfg(not(feature = "cuda"))]
        {
            Self { data: src.to_vec(), len: src.len() }
        }
        #[cfg(feature = "cuda")]
        {
            let b = Self::uninit(src.len());
            if !src.is_empty() {
                unsafe {
                    ffi::galois_cuda_h2d(
                        b.ptr as *mut std::ffi::c_void,
                        src.as_ptr() as *const std::ffi::c_void,
                        src.len() * std::mem::size_of::<f32>(),
                    );
                }
            }
            b
        }
    }

    pub fn to_vec(&self) -> Vec<f32> {
        #[cfg(not(feature = "cuda"))]
        {
            self.data.clone()
        }
        #[cfg(feature = "cuda")]
        {
            let mut out = vec![0.0f32; self.len];
            if self.len > 0 {
                unsafe {
                    ffi::galois_cuda_d2h(
                        out.as_mut_ptr() as *mut std::ffi::c_void,
                        self.ptr as *const std::ffi::c_void,
                        self.len * std::mem::size_of::<f32>(),
                    );
                }
            }
            out
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn zero_fill(&mut self) {
        #[cfg(not(feature = "cuda"))]
        {
            self.data.fill(0.0);
        }
        #[cfg(feature = "cuda")]
        {
            if self.len > 0 {
                unsafe { ffi::galois_cuda_memset_zero(self.ptr as *mut std::ffi::c_void, self.len * 4) };
            }
        }
    }

    pub fn copy_range_from(&mut self, dst_off: usize, src: &Buf, src_off: usize, count: usize) {
        if count == 0 {
            return;
        }
        #[cfg(not(feature = "cuda"))]
        {
            self.data[dst_off..dst_off + count].copy_from_slice(&src.data[src_off..src_off + count]);
        }
        #[cfg(feature = "cuda")]
        unsafe {
            ffi::galois_cuda_d2d(
                self.ptr.add(dst_off) as *mut std::ffi::c_void,
                src.ptr.add(src_off) as *const std::ffi::c_void,
                count * std::mem::size_of::<f32>(),
            );
        }
    }

    pub fn copy_range_within(&mut self, dst_off: usize, src_off: usize, count: usize) {
        if count == 0 || dst_off == src_off {
            return;
        }
        #[cfg(not(feature = "cuda"))]
        {
            self.data.copy_within(src_off..src_off + count, dst_off);
        }
        #[cfg(feature = "cuda")]
        {
            let mut tmp = Buf::uninit(count);
            tmp.copy_range_from(0, self, src_off, count);
            self.copy_range_from(dst_off, &tmp, 0, count);
        }
    }

    #[cfg(feature = "cuda")]
    pub fn as_ptr(&self) -> *const f32 {
        self.ptr
    }

    #[cfg(feature = "cuda")]
    pub fn as_mut_ptr(&mut self) -> *mut f32 {
        self.ptr
    }
}

pub fn backend_name() -> &'static str {
    #[cfg(feature = "cuda")]
    {
        "CUDA v6 (SMEM-Softmax C=512 BF16 SDPA + Zero-Div Bwd + Fast SFU)"
    }
    #[cfg(not(feature = "cuda"))]
    {
        "CPU (pure Rust reference)"
    }
}

pub fn sync() {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_sync();
    }
}

pub fn loss_reset() {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_loss_reset();
    }
}

#[allow(dead_code)]
pub fn loss_read() -> f32 {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_loss_read()
    }
    #[cfg(not(feature = "cuda"))]
    {
        0.0
    }
}

pub fn set_tf32(enabled: bool) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_set_tf32(if enabled { 1 } else { 0 });
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = enabled;
    }
}

// =============================================================================
// Core Tensor Operations (CPU Reference & CUDA Kernel Dispatch)
// =============================================================================

pub fn linear(x: &Buf, w: &Buf, m: usize, k: usize, n: usize) -> Buf {
    let mut out = Buf::uninit(m * n);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_linear_f32(x.as_ptr(), w.as_ptr(), out.as_mut_ptr(), m as i32, k as i32, n as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for i in 0..m {
            let xr = &x.data[i * k..(i + 1) * k];
            let orow = &mut out.data[i * n..(i + 1) * n];
            for j in 0..n {
                let wr = &w.data[j * k..(j + 1) * k];
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += xr[p] * wr[p];
                }
                orow[j] = acc;
            }
        }
    }
    out
}

pub fn rmsnorm(x: &Buf, w: &Buf, rows: usize, dim: usize, eps: f32) -> Buf {
    let mut out = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_rmsnorm_f32(x.as_ptr(), w.as_ptr(), out.as_mut_ptr(), rows as i32, dim as i32, eps);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            let xr = &x.data[r * dim..(r + 1) * dim];
            let orow = &mut out.data[r * dim..(r + 1) * dim];
            let mut sq = 0.0f32;
            for &v in xr {
                sq += v * v;
            }
            let inv = 1.0 / (sq / (dim as f32) + eps).sqrt();
            for c in 0..dim {
                orow[c] = xr[c] * inv * w.data[c];
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn rope_qk_inplace_batched(q: &mut Buf, k: &mut Buf, batch: usize, seq_len: usize, n_heads: usize, head_dim: usize, offset: usize, rope_base: f32) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_rope_qk_batched_f32(
            q.as_mut_ptr(), k.as_mut_ptr(), batch as i32, seq_len as i32, n_heads as i32, head_dim as i32, offset as i32, rope_base,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        rope_inplace_batched(q, batch, seq_len, n_heads, head_dim, offset, rope_base);
        rope_inplace_batched(k, batch, seq_len, n_heads, head_dim, offset, rope_base);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn rope_qk_backward_inplace_batched(dq: &mut Buf, dk: &mut Buf, batch: usize, seq_len: usize, n_heads: usize, head_dim: usize, offset: usize, rope_base: f32) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_rope_qk_bwd_batched_f32(
            dq.as_mut_ptr(), dk.as_mut_ptr(), batch as i32, seq_len as i32, n_heads as i32, head_dim as i32, offset as i32, rope_base,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        rope_backward_inplace_batched(dq, batch, seq_len, n_heads, head_dim, offset, rope_base);
        rope_backward_inplace_batched(dk, batch, seq_len, n_heads, head_dim, offset, rope_base);
    }
}

pub fn rope_inplace_batched(x: &mut Buf, batch: usize, seq_len: usize, n_heads: usize, head_dim: usize, offset: usize, rope_base: f32) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_rope_batched_f32(
            x.as_mut_ptr(), batch as i32, seq_len as i32, n_heads as i32, head_dim as i32, offset as i32, rope_base,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let half = head_dim / 2;
        for b in 0..batch {
            for t in 0..seq_len {
                for h in 0..n_heads {
                    let base = ((b * seq_len + t) * n_heads + h) * head_dim;
                    for p in 0..half {
                        let inv_freq = rope_base.powf(-2.0 * (p as f32) / (head_dim as f32));
                        let ang = ((offset + t) as f32) * inv_freq;
                        let (sn, cs) = ang.sin_cos();
                        let x0 = x.data[base + 2 * p];
                        let x1 = x.data[base + 2 * p + 1];
                        x.data[base + 2 * p] = x0 * cs - x1 * sn;
                        x.data[base + 2 * p + 1] = x0 * sn + x1 * cs;
                    }
                }
            }
        }
    }
}

pub fn rope_inplace(x: &mut Buf, seq_len: usize, n_heads: usize, head_dim: usize, offset: usize, rope_base: f32) {
    rope_inplace_batched(x, 1, seq_len, n_heads, head_dim, offset, rope_base);
}

pub fn swiglu(ab: &Buf, rows: usize, hidden: usize) -> Buf {
    let mut out = Buf::uninit(rows * hidden);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_swiglu_f32(ab.as_ptr(), out.as_mut_ptr(), rows as i32, hidden as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            let base = r * 2 * hidden;
            for c in 0..hidden {
                let a = ab.data[base + c];
                let b = ab.data[base + hidden + c];
                let silu = a / (1.0 + (-a).exp());
                out.data[r * hidden + c] = silu * b;
            }
        }
    }
    out
}

pub fn qkv_split(qkv: &Buf, rows: usize, dim: usize) -> (Buf, Buf, Buf) {
    let mut q = Buf::uninit(rows * dim);
    let mut k = Buf::uninit(rows * dim);
    let mut v = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_qkv_split_f32(qkv.as_ptr(), q.as_mut_ptr(), k.as_mut_ptr(), v.as_mut_ptr(), rows as i32, dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for t in 0..rows {
            let base = t * 3 * dim;
            q.data[t * dim..(t + 1) * dim].copy_from_slice(&qkv.data[base..base + dim]);
            k.data[t * dim..(t + 1) * dim].copy_from_slice(&qkv.data[base + dim..base + 2 * dim]);
            v.data[t * dim..(t + 1) * dim].copy_from_slice(&qkv.data[base + 2 * dim..base + 3 * dim]);
        }
    }
    (q, k, v)
}

pub fn online_sdpa(
    q: &Buf, k: &Buf, v: &Buf,
    lq: usize, lk: usize, n_heads: usize, head_dim: usize,
    q_offset: usize, k_start_logical: usize, window_size: Option<usize>,
) -> Buf {
    let mut out = Buf::uninit(lq * n_heads * head_dim);
    let win = window_size.map(|w| w as i32).unwrap_or(0);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_online_sdpa_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), out.as_mut_ptr(),
            lq as i32, lk as i32, n_heads as i32, head_dim as i32,
            q_offset as i32, k_start_logical as i32, win,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let scale = 1.0 / (head_dim as f32).sqrt();
        for qi in 0..lq {
            let q_log = (q_offset + qi) as isize;
            let j_lo_log = if win > 0 { (q_log - win as isize + 1).max(0) } else { 0 };
            let j_start = (j_lo_log - k_start_logical as isize).max(0) as usize;
            let j_end_signed = (q_log - k_start_logical as isize).min(lk as isize - 1);
            if j_end_signed < j_start as isize {
                continue;
            }
            let j_end = j_end_signed as usize;
            for h in 0..n_heads {
                let qbase = (qi * n_heads + h) * head_dim;
                let mut m = -1e30f32;
                let mut l = 0.0f32;
                let mut acc = vec![0.0f32; head_dim];
                for j in j_start..=j_end {
                    let kbase = (j * n_heads + h) * head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q.data[qbase + d] * k.data[kbase + d];
                    }
                    let score = dot * scale;
                    let m_new = m.max(score);
                    let alpha = (m - m_new).exp();
                    let p = (score - m_new).exp();
                    l = l * alpha + p;
                    for d in 0..head_dim {
                        acc[d] = acc[d] * alpha + p * v.data[kbase + d];
                    }
                    m = m_new;
                }
                if l > 0.0 {
                    for d in 0..head_dim {
                        out.data[qbase + d] = acc[d] / l;
                    }
                }
            }
        }
    }
    out
}

pub fn causal_conv5_prefill_batched(x: &Buf, w: &Buf, scale: &Buf, mut conv_buf: Option<&mut Buf>, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(batch * seq_len * dim);
    if let Some(cb) = conv_buf.as_mut() {
        cb.zero_fill();
    }
    #[cfg(feature = "cuda")]
    unsafe {
        let cb_ptr = conv_buf.map(|b| b.as_mut_ptr()).unwrap_or(std::ptr::null_mut());
        ffi::galois_cuda_conv5_prefill_batched_f32(
            x.as_ptr(), w.as_ptr(), scale.as_ptr(), out.as_mut_ptr(), cb_ptr,
            batch as i32, seq_len as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for b in 0..batch {
            let b_off = b * seq_len * dim;
            for t in 0..seq_len {
                for d in 0..dim {
                    let mut sum = 0.0f32;
                    for k in 0..5usize {
                        let src_t = t as isize - (4 - k as isize);
                        if src_t >= 0 {
                            sum += x.data[b_off + (src_t as usize) * dim + d] * w.data[d * 5 + k];
                        }
                    }
                    out.data[b_off + t * dim + d] = x.data[b_off + t * dim + d] + scale.data[d] * sum;
                }
            }
        }
        if let Some(cb) = conv_buf {
            let start = seq_len.saturating_sub(4);
            let count = seq_len - start;
            let dst_off = (4 - count) * dim;
            cb.data[dst_off..dst_off + count * dim].copy_from_slice(&x.data[start * dim..seq_len * dim]);
        }
    }
    out
}

pub fn causal_conv5_prefill(x: &Buf, w: &Buf, scale: &Buf, conv_buf: Option<&mut Buf>, seq_len: usize, dim: usize) -> Buf {
    causal_conv5_prefill_batched(x, w, scale, conv_buf, 1, seq_len, dim)
}

pub fn causal_conv5_step(x_t: &Buf, w: &Buf, scale: &Buf, conv_buf: &mut Buf, dim: usize) -> Buf {
    let mut out = Buf::uninit(dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_conv5_step_f32(x_t.as_ptr(), w.as_ptr(), scale.as_ptr(), conv_buf.as_mut_ptr(), out.as_mut_ptr(), dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for d in 0..dim {
            let b0 = conv_buf.data[0 * dim + d];
            let b1 = conv_buf.data[1 * dim + d];
            let b2 = conv_buf.data[2 * dim + d];
            let b3 = conv_buf.data[3 * dim + d];
            let xt = x_t.data[d];
            let sum = b0 * w.data[d * 5] + b1 * w.data[d * 5 + 1] + b2 * w.data[d * 5 + 2] + b3 * w.data[d * 5 + 3] + xt * w.data[d * 5 + 4];
            out.data[d] = xt + scale.data[d] * sum;
            conv_buf.data[0 * dim + d] = b1;
            conv_buf.data[1 * dim + d] = b2;
            conv_buf.data[2 * dim + d] = b3;
            conv_buf.data[3 * dim + d] = xt;
        }
    }
    out
}

pub fn split_even_odd_batched(x: &Buf, batch: usize, seq_len: usize, n_pairs: usize, dim: usize) -> (Buf, Buf) {
    let mut xe = Buf::uninit(batch * n_pairs * dim);
    let mut xo = Buf::uninit(batch * n_pairs * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_split_even_odd_batched_f32(x.as_ptr(), xe.as_mut_ptr(), xo.as_mut_ptr(), batch as i32, seq_len as i32, n_pairs as i32, dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for b in 0..batch {
            let bx = b * seq_len * dim;
            let bp = b * n_pairs * dim;
            for k in 0..n_pairs {
                xe.data[bp + k * dim..bp + (k + 1) * dim].copy_from_slice(&x.data[bx + (2 * k) * dim..bx + (2 * k + 1) * dim]);
                xo.data[bp + k * dim..bp + (k + 1) * dim].copy_from_slice(&x.data[bx + (2 * k + 1) * dim..bx + (2 * k + 2) * dim]);
            }
        }
    }
    (xe, xo)
}

pub fn split_even_odd(x: &Buf, n_pairs: usize, dim: usize) -> (Buf, Buf) {
    split_even_odd_batched(x, 1, 2 * n_pairs, n_pairs, dim)
}

pub fn interleave_lifting_batched(
    x_even: &Buf, x_odd_out: &Buf, delta_c: &Buf,
    even_gate: &Buf, even_bias: &Buf, odd_bias: &Buf,
    batch: usize, seq_len: usize, n_pairs: usize, dim: usize,
) -> Buf {
    let mut out = Buf::uninit(batch * seq_len * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_interleave_lifting_batched_f32(
            x_even.as_ptr(), x_odd_out.as_ptr(), delta_c.as_ptr(),
            even_gate.as_ptr(), even_bias.as_ptr(), odd_bias.as_ptr(),
            out.as_mut_ptr(), batch as i32, seq_len as i32, n_pairs as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for b in 0..batch {
            let bo = b * seq_len * dim;
            let bp = b * n_pairs * dim;
            for k in 0..n_pairs {
                for d in 0..dim {
                    let dc_prev = if k > 0 { delta_c.data[bp + (k - 1) * dim + d] } else { 0.0 };
                    out.data[bo + (2 * k) * dim + d] = x_even.data[bp + k * dim + d] + even_gate.data[d] * dc_prev + even_bias.data[d];
                    out.data[bo + (2 * k + 1) * dim + d] = x_odd_out.data[bp + k * dim + d] + odd_bias.data[d];
                }
            }
        }
    }
    out
}

pub fn interleave_lifting(
    x_even: &Buf, x_odd_out: &Buf, delta_c: &Buf,
    even_gate: &Buf, even_bias: &Buf, odd_bias: &Buf,
    n_pairs: usize, dim: usize,
) -> Buf {
    interleave_lifting_batched(x_even, x_odd_out, delta_c, even_gate, even_bias, odd_bias, 1, 2 * n_pairs, n_pairs, dim)
}

pub fn axpy(a: &Buf, b: &Buf, alpha: f32) -> Buf {
    let n = a.len();
    let mut out = Buf::uninit(n);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_axpy_f32(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), alpha, n);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for i in 0..n {
            out.data[i] = a.data[i] + alpha * b.data[i];
        }
    }
    out
}

pub fn scaled_diff(a: &Buf, b: &Buf, scale: &Buf, rows: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_scaled_diff_f32(a.as_ptr(), b.as_ptr(), scale.as_ptr(), out.as_mut_ptr(), rows as i32, dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            for d in 0..dim {
                let idx = r * dim + d;
                out.data[idx] = (a.data[idx] - b.data[idx]) * scale.data[d];
            }
        }
    }
    out
}

pub fn even_inject(x: &Buf, dc: &Buf, gate: &Buf, bias: &Buf, dim: usize) -> Buf {
    let mut out = Buf::uninit(dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_even_inject_f32(x.as_ptr(), dc.as_ptr(), gate.as_ptr(), bias.as_ptr(), out.as_mut_ptr(), dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for d in 0..dim {
            out.data[d] = x.data[d] + gate.data[d] * dc.data[d] + bias.data[d];
        }
    }
    out
}

pub fn add_bias(x: &Buf, bias: &Buf, dim: usize) -> Buf {
    let mut out = Buf::uninit(dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_add_bias_f32(x.as_ptr(), bias.as_ptr(), out.as_mut_ptr(), dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for d in 0..dim {
            out.data[d] = x.data[d] + bias.data[d];
        }
    }
    out
}

pub fn silu_inplace(x: &mut Buf) {
    #[cfg(not(feature = "cuda"))]
    {
        for v in &mut x.data {
            *v = *v / (1.0 + (-*v).exp());
        }
    }
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_silu_inplace_f32(x.as_mut_ptr(), x.len());
    }
}

/// Fused GPU gather kernel (1 kernel launch instead of L separate cudaMemcpy calls!).
pub fn embed_lookup(table: &Buf, tokens: &[usize], dim: usize) -> Buf {
    let mut out = Buf::uninit(tokens.len() * dim);
    #[cfg(feature = "cuda")]
    {
        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        unsafe {
            ffi::galois_cuda_embed_fwd_f32(table.as_ptr(), tok_i32.as_ptr(), out.as_mut_ptr(), tokens.len() as i32, dim as i32);
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        for (i, &tok) in tokens.iter().enumerate() {
            out.data[i * dim..(i + 1) * dim].copy_from_slice(&table.data[tok * dim..(tok + 1) * dim]);
        }
    }
    out
}

// =============================================================================
// Backward, Chunked In-Place LM-Head+CE, and AdamW Operations
// =============================================================================

pub fn linear_backward(dy: &Buf, x: &Buf, w: &Buf, dw: &mut Buf, m: usize, k: usize, n: usize) -> Buf {
    let mut dx = Buf::uninit(m * k);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_linear_bwd_f32(dy.as_ptr(), x.as_ptr(), w.as_ptr(), dx.as_mut_ptr(), dw.as_mut_ptr(), m as i32, k as i32, n as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for i in 0..m {
            let dyr = &dy.data[i * n..(i + 1) * n];
            let xr = &x.data[i * k..(i + 1) * k];
            let dxr = &mut dx.data[i * k..(i + 1) * k];
            for j in 0..n {
                let g = dyr[j];
                let wr = &w.data[j * k..(j + 1) * k];
                let dwr = &mut dw.data[j * k..(j + 1) * k];
                for p in 0..k {
                    dxr[p] += g * wr[p];
                    dwr[p] += g * xr[p];
                }
            }
        }
    }
    dx
}

/// Chunked in-place LM-Head + Cross-Entropy + Backward with single-cast cached w_emb.
/// Accumulates `loss * loss_scale` asynchronously on GPU without stalling the pipeline!
pub fn lm_head_cross_entropy_backward_weighted(
    h_f: &Buf,
    w_emb: &Buf,
    targets: &[usize],
    g_emb: &mut Buf,
    total_rows: usize,
    dim: usize,
    vocab: usize,
    loss_scale: f32,
    grad_mult: f32,
) -> (f32, Buf) {
    let mut dh_f = Buf::uninit(total_rows * dim);

    #[cfg(feature = "cuda")]
    {
        let tgt_i32: Vec<i32> = targets.iter().map(|&t| t as i32).collect();
        unsafe {
            ffi::galois_cuda_lm_head_ce_bwd_f32(
                h_f.as_ptr(),
                w_emb.as_ptr(),
                tgt_i32.as_ptr(),
                dh_f.as_mut_ptr(),
                g_emb.as_mut_ptr(),
                total_rows as i32,
                dim as i32,
                vocab as i32,
                loss_scale,
                grad_mult,
            );
        }
        (0.0, dh_f)
    }

    #[cfg(not(feature = "cuda"))]
    {
        let chunk_rows = 1024usize.min(total_rows).max(1);
        let inv_total = 1.0f32 / (total_rows as f32);
        let grad_scale = grad_mult * inv_total;
        let mut loss_sum = 0.0f32;
        let mut logits_chunk = vec![0.0f32; chunk_rows * vocab];
        let mut start = 0usize;
        while start < total_rows {
            let cur = chunk_rows.min(total_rows - start);
            for i in 0..cur {
                let xr = &h_f.data[(start + i) * dim..(start + i + 1) * dim];
                let orow = &mut logits_chunk[i * vocab..(i + 1) * vocab];
                for j in 0..vocab {
                    let wr = &w_emb.data[j * dim..(j + 1) * dim];
                    let mut acc = 0.0f32;
                    for p in 0..dim {
                        acc += xr[p] * wr[p];
                    }
                    orow[j] = acc;
                }
                let tgt = targets[start + i];
                let mut mx = f32::NEG_INFINITY;
                for &v in orow.iter() {
                    mx = mx.max(v);
                }
                let tgt_val = orow[tgt];
                let mut sm = 0.0f32;
                for v in 0..vocab {
                    let e = (orow[v] - mx).exp();
                    orow[v] = e;
                    sm += e;
                }
                loss_sum += (mx + sm.ln() - tgt_val) * inv_total * loss_scale;
                let inv_sm = 1.0 / sm;
                for v in 0..vocab {
                    orow[v] = (orow[v] * inv_sm - if v == tgt { 1.0 } else { 0.0 }) * grad_scale;
                }
                let dxr = &mut dh_f.data[(start + i) * dim..(start + i + 1) * dim];
                for j in 0..vocab {
                    let g = orow[j];
                    let wr = &w_emb.data[j * dim..(j + 1) * dim];
                    let dwr = &mut g_emb.data[j * dim..(j + 1) * dim];
                    for p in 0..dim {
                        dxr[p] += g * wr[p];
                        dwr[p] += g * xr[p];
                    }
                }
            }
            start += cur;
        }
        (loss_sum, dh_f)
    }
}

pub fn lm_head_cross_entropy_backward_accum(
    h_f: &Buf,
    w_emb: &Buf,
    targets: &[usize],
    g_emb: &mut Buf,
    total_rows: usize,
    dim: usize,
    vocab: usize,
    loss_scale: f32,
) -> (f32, Buf) {
    lm_head_cross_entropy_backward_weighted(h_f, w_emb, targets, g_emb, total_rows, dim, vocab, loss_scale, 1.0)
}

pub fn rmsnorm_backward(x: &Buf, w: &Buf, dy: &Buf, dw: &mut Buf, rows: usize, dim: usize, eps: f32) -> Buf {
    let mut dx = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_rmsnorm_bwd_f32(x.as_ptr(), w.as_ptr(), dy.as_ptr(), dx.as_mut_ptr(), dw.as_mut_ptr(), rows as i32, dim as i32, eps);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            let xr = &x.data[r * dim..(r + 1) * dim];
            let dyr = &dy.data[r * dim..(r + 1) * dim];
            let dxr = &mut dx.data[r * dim..(r + 1) * dim];
            let mut sq = 0.0f32;
            let mut dot = 0.0f32;
            for c in 0..dim {
                sq += xr[c] * xr[c];
                dot += dyr[c] * w.data[c] * xr[c];
            }
            let inv = 1.0 / (sq / (dim as f32) + eps).sqrt();
            let coeff = (dot * inv * inv) / (dim as f32);
            for c in 0..dim {
                dxr[c] = inv * (dyr[c] * w.data[c] - xr[c] * coeff);
                dw.data[c] += dyr[c] * xr[c] * inv;
            }
        }
    }
    dx
}

pub fn rope_backward_inplace_batched(dx: &mut Buf, batch: usize, seq_len: usize, n_heads: usize, head_dim: usize, offset: usize, rope_base: f32) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_rope_bwd_batched_f32(dx.as_mut_ptr(), batch as i32, seq_len as i32, n_heads as i32, head_dim as i32, offset as i32, rope_base);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let half = head_dim / 2;
        for b in 0..batch {
            for t in 0..seq_len {
                for h in 0..n_heads {
                    let base = ((b * seq_len + t) * n_heads + h) * head_dim;
                    for p in 0..half {
                        let inv_freq = rope_base.powf(-2.0 * (p as f32) / (head_dim as f32));
                        let ang = ((offset + t) as f32) * inv_freq;
                        let (sn, cs) = ang.sin_cos();
                        let g0 = dx.data[base + 2 * p];
                        let g1 = dx.data[base + 2 * p + 1];
                        dx.data[base + 2 * p] = g0 * cs + g1 * sn;
                        dx.data[base + 2 * p + 1] = -g0 * sn + g1 * cs;
                    }
                }
            }
        }
    }
}

pub fn swiglu_backward(ab: &Buf, dout: &Buf, rows: usize, hidden: usize) -> Buf {
    let mut dab = Buf::uninit(rows * 2 * hidden);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_swiglu_bwd_f32(ab.as_ptr(), dout.as_ptr(), dab.as_mut_ptr(), rows as i32, hidden as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            let base = r * 2 * hidden;
            for c in 0..hidden {
                let a = ab.data[base + c];
                let b = ab.data[base + hidden + c];
                let g = dout.data[r * hidden + c];
                let sig = 1.0 / (1.0 + (-a).exp());
                let silu = a * sig;
                let dsilu = sig * (1.0 + a * (1.0 - sig));
                dab.data[base + c] = g * b * dsilu;
                dab.data[base + hidden + c] = g * silu;
            }
        }
    }
    dab
}

pub fn silu_backward(x: &Buf, dout: &Buf) -> Buf {
    let n = x.len();
    let mut dx = Buf::uninit(n);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_silu_bwd_f32(x.as_ptr(), dout.as_ptr(), dx.as_mut_ptr(), n);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for i in 0..n {
            let a = x.data[i];
            let sig = 1.0 / (1.0 + (-a).exp());
            dx.data[i] = dout.data[i] * sig * (1.0 + a * (1.0 - sig));
        }
    }
    dx
}

pub fn online_sdpa_fwd_lse_batched(q: &Buf, k: &Buf, v: &Buf, batch: usize, seq_len: usize, n_heads: usize, head_dim: usize, window_size: Option<usize>) -> (Buf, Buf) {
    let mut out = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut lse = Buf::uninit(batch * seq_len * n_heads);
    let win = window_size.map(|w| w as i32).unwrap_or(0);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_online_sdpa_fwd_lse_batched_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), out.as_mut_ptr(), lse.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32, win,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let scale = 1.0 / (head_dim as f32).sqrt();
        for b in 0..batch {
            let b_off = b * seq_len * n_heads * head_dim;
            let bl_off = b * seq_len * n_heads;
            for i in 0..seq_len {
                let j_start = if win > 0 { i.saturating_sub(win as usize - 1) } else { 0 };
                for h in 0..n_heads {
                    let ibase = b_off + (i * n_heads + h) * head_dim;
                    let mut m = -1e30f32;
                    let mut l = 0.0f32;
                    let mut acc = vec![0.0f32; head_dim];
                    for j in j_start..=i {
                        let jbase = b_off + (j * n_heads + h) * head_dim;
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += q.data[ibase + d] * k.data[jbase + d];
                        }
                        let score = dot * scale;
                        let m_new = m.max(score);
                        let alpha = (m - m_new).exp();
                        let p = (score - m_new).exp();
                        l = l * alpha + p;
                        for d in 0..head_dim {
                            acc[d] = acc[d] * alpha + p * v.data[jbase + d];
                        }
                        m = m_new;
                    }
                    for d in 0..head_dim {
                        out.data[ibase + d] = if l > 0.0 { acc[d] / l } else { 0.0 };
                    }
                    lse.data[bl_off + i * n_heads + h] = m + l.max(1e-30).ln();
                }
            }
        }
    }
    (out, lse)
}

pub fn online_sdpa_backward_batched(
    q: &Buf, k: &Buf, v: &Buf, o: &Buf, dout: &Buf, lse: &Buf,
    batch: usize, seq_len: usize, n_heads: usize, head_dim: usize, window_size: Option<usize>,
) -> (Buf, Buf, Buf) {
    let total = batch * seq_len * n_heads * head_dim;
    let mut dq = Buf::uninit(total);
    let mut dk = Buf::uninit(total);
    let mut dv = Buf::uninit(total);
    let win = window_size.map(|w| w as i32).unwrap_or(0);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_online_sdpa_bwd_batched_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), o.as_ptr(), dout.as_ptr(), lse.as_ptr(),
            dq.as_mut_ptr(), dk.as_mut_ptr(), dv.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32, win,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let scale = 1.0 / (head_dim as f32).sqrt();
        for b in 0..batch {
            let b_off = b * seq_len * n_heads * head_dim;
            let bl_off = b * seq_len * n_heads;
            for i in 0..seq_len {
                let j_start = if win > 0 { i.saturating_sub(win as usize - 1) } else { 0 };
                for h in 0..n_heads {
                    let ibase = b_off + (i * n_heads + h) * head_dim;
                    let mut di = 0.0f32;
                    for d in 0..head_dim {
                        di += dout.data[ibase + d] * o.data[ibase + d];
                    }
                    let lsei = lse.data[bl_off + i * n_heads + h];
                    for j in j_start..=i {
                        let jbase = b_off + (j * n_heads + h) * head_dim;
                        let mut dot = 0.0f32;
                        let mut dp = 0.0f32;
                        for d in 0..head_dim {
                            dot += q.data[ibase + d] * k.data[jbase + d];
                            dp += dout.data[ibase + d] * v.data[jbase + d];
                        }
                        let p = (dot * scale - lsei).exp();
                        let ds = p * (dp - di) * scale;
                        for d in 0..head_dim {
                            dv.data[jbase + d] += p * dout.data[ibase + d];
                            dq.data[ibase + d] += ds * k.data[jbase + d];
                            dk.data[jbase + d] += ds * q.data[ibase + d];
                        }
                    }
                }
            }
        }
    }
    (dq, dk, dv)
}

pub fn causal_conv5_backward_batched(x: &Buf, w: &Buf, scale: &Buf, dy: &Buf, dw: &mut Buf, dscale: &mut Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let mut dx = Buf::uninit(batch * seq_len * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_conv5_bwd_batched_f32(
            x.as_ptr(), w.as_ptr(), scale.as_ptr(), dy.as_ptr(),
            dx.as_mut_ptr(), dw.as_mut_ptr(), dscale.as_mut_ptr(),
            batch as i32, seq_len as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for b in 0..batch {
            let b_off = b * seq_len * dim;
            for d in 0..dim {
                let s = scale.data[d];
                for t in 0..seq_len {
                    let dyv = dy.data[b_off + t * dim + d];
                    let mut conv_raw = 0.0f32;
                    for k in 0..5usize {
                        let src_t = t as isize - (4 - k as isize);
                        if src_t >= 0 {
                            let xv = x.data[b_off + (src_t as usize) * dim + d];
                            conv_raw += xv * w.data[d * 5 + k];
                            dw.data[d * 5 + k] += s * dyv * xv;
                        }
                    }
                    dscale.data[d] += dyv * conv_raw;
                    let mut dxv = dyv;
                    for k in 0..5usize {
                        let dst_t = t + (4 - k);
                        if dst_t < seq_len {
                            dxv += s * w.data[d * 5 + k] * dy.data[b_off + dst_t * dim + d];
                        }
                    }
                    dx.data[b_off + t * dim + d] = dxv;
                }
            }
        }
    }
    dx
}

pub fn cross_entropy(logits: &Buf, targets: &[usize], rows: usize, vocab: usize) -> (f32, Buf) {
    let mut dlogits = Buf::uninit(rows * vocab);
    dlogits.copy_range_from(0, logits, 0, rows * vocab);
    let inv_rows = 1.0f32 / (rows as f32);
    #[cfg(feature = "cuda")]
    {
        let tgt_i32: Vec<i32> = targets.iter().map(|&t| t as i32).collect();
        unsafe {
            ffi::galois_cuda_loss_reset();
            ffi::galois_cuda_cross_entropy_inplace_f32(dlogits.as_mut_ptr(), tgt_i32.as_ptr(), rows as i32, vocab as i32, inv_rows);
            (ffi::galois_cuda_loss_read(), dlogits)
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let mut loss_sum = 0.0f32;
        for r in 0..rows {
            let lr = &mut dlogits.data[r * vocab..(r + 1) * vocab];
            let tgt = targets[r];
            let mut mx = f32::NEG_INFINITY;
            for &v in lr.iter() {
                mx = mx.max(v);
            }
            let tgt_val = lr[tgt];
            let mut sm = 0.0f32;
            for v in 0..vocab {
                let e = (lr[v] - mx).exp();
                lr[v] = e;
                sm += e;
            }
            loss_sum += (mx + sm.ln() - tgt_val) * inv_rows;
            let inv_sm = 1.0 / sm;
            for v in 0..vocab {
                lr[v] = (lr[v] * inv_sm - if v == tgt { 1.0 } else { 0.0 }) * inv_rows;
            }
        }
        (loss_sum, dlogits)
    }
}

pub fn adamw_step(p: &mut Buf, g: &Buf, m: &mut Buf, v: &mut Buf, lr: f32, beta1: f32, beta2: f32, eps: f32, wd: f32, step: usize, gscale: f32) {
    let bc1 = 1.0 - beta1.powi(step as i32);
    let bc2 = 1.0 - beta2.powi(step as i32);
    let n = p.len();
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_adamw_f32(p.as_mut_ptr(), g.as_ptr(), m.as_mut_ptr(), v.as_mut_ptr(), n as i32, lr, beta1, beta2, eps, wd, bc1, bc2, gscale);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for i in 0..n {
            let gi = g.data[i] * gscale;
            let mi = beta1 * m.data[i] + (1.0 - beta1) * gi;
            let vi = beta2 * v.data[i] + (1.0 - beta2) * gi * gi;
            m.data[i] = mi;
            v.data[i] = vi;
            let pi = p.data[i];
            p.data[i] = pi - lr * ((mi / bc1) / ((vi / bc2).sqrt() + eps) + wd * pi);
        }
    }
}

pub fn qkv_merge(dq: &Buf, dk: &Buf, dv: &Buf, rows: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(rows * 3 * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_qkv_merge_f32(dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), out.as_mut_ptr(), rows as i32, dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for t in 0..rows {
            let base = t * 3 * dim;
            out.data[base..base + dim].copy_from_slice(&dq.data[t * dim..(t + 1) * dim]);
            out.data[base + dim..base + 2 * dim].copy_from_slice(&dk.data[t * dim..(t + 1) * dim]);
            out.data[base + 2 * dim..base + 3 * dim].copy_from_slice(&dv.data[t * dim..(t + 1) * dim]);
        }
    }
    out
}

pub fn embed_backward(dout: &Buf, tokens: &[usize], dtable: &mut Buf, dim: usize) {
    #[cfg(feature = "cuda")]
    {
        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        unsafe {
            ffi::galois_cuda_embed_bwd_f32(dout.as_ptr(), tok_i32.as_ptr(), dtable.as_mut_ptr(), tokens.len() as i32, dim as i32);
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        for (t, &tok) in tokens.iter().enumerate() {
            for d in 0..dim {
                dtable.data[tok * dim + d] += dout.data[t * dim + d];
            }
        }
    }
}

pub fn interleave_lifting_backward_batched(
    dout: &Buf, delta_c: &Buf, even_gate: &Buf,
    d_delta_c: &mut Buf, d_even_gate: &mut Buf, d_even_bias: &mut Buf, d_odd_bias: &mut Buf,
    batch: usize, seq_len: usize, n_pairs: usize, dim: usize,
) -> (Buf, Buf) {
    let mut dx_even = Buf::uninit(batch * n_pairs * dim);
    let mut dx_odd_out = Buf::uninit(batch * n_pairs * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_interleave_bwd_batched_f32(
            dout.as_ptr(), delta_c.as_ptr(), even_gate.as_ptr(),
            dx_even.as_mut_ptr(), dx_odd_out.as_mut_ptr(), d_delta_c.as_mut_ptr(),
            d_even_gate.as_mut_ptr(), d_even_bias.as_mut_ptr(), d_odd_bias.as_mut_ptr(),
            batch as i32, seq_len as i32, n_pairs as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for b in 0..batch {
            let bo = b * seq_len * dim;
            let bp = b * n_pairs * dim;
            for d in 0..dim {
                let eg = even_gate.data[d];
                for k in 0..n_pairs {
                    let dye = dout.data[bo + (2 * k) * dim + d];
                    let dyo = dout.data[bo + (2 * k + 1) * dim + d];
                    dx_even.data[bp + k * dim + d] = dye;
                    dx_odd_out.data[bp + k * dim + d] = dyo;
                    d_even_bias.data[d] += dye;
                    d_odd_bias.data[d] += dyo;
                    if k > 0 {
                        d_delta_c.data[bp + (k - 1) * dim + d] += dye * eg;
                        d_even_gate.data[d] += dye * delta_c.data[bp + (k - 1) * dim + d];
                    }
                }
            }
        }
    }
    (dx_even, dx_odd_out)
}

pub fn merge_even_odd_batched(xe: &Buf, xo: &Buf, out: &mut Buf, batch: usize, seq_len: usize, n_pairs: usize, dim: usize) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_merge_even_odd_batched_f32(xe.as_ptr(), xo.as_ptr(), out.as_mut_ptr(), batch as i32, seq_len as i32, n_pairs as i32, dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for b in 0..batch {
            let bo = b * seq_len * dim;
            let bp = b * n_pairs * dim;
            for k in 0..n_pairs {
                out.data[bo + (2 * k) * dim..bo + (2 * k + 1) * dim].copy_from_slice(&xe.data[bp + k * dim..bp + (k + 1) * dim]);
                out.data[bo + (2 * k + 1) * dim..bo + (2 * k + 2) * dim].copy_from_slice(&xo.data[bp + k * dim..bp + (k + 1) * dim]);
            }
        }
    }
}

pub fn scaled_diff_backward(a: &Buf, b: &Buf, scale: &Buf, dout: &Buf, dscale: &mut Buf, rows: usize, dim: usize) -> Buf {
    let mut da = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_scaled_diff_bwd_f32(a.as_ptr(), b.as_ptr(), scale.as_ptr(), dout.as_ptr(), da.as_mut_ptr(), dscale.as_mut_ptr(), rows as i32, dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for d in 0..dim {
            let s = scale.data[d];
            for r in 0..rows {
                let idx = r * dim + d;
                let dv = dout.data[idx];
                da.data[idx] = dv * s;
                dscale.data[d] += dv * (a.data[idx] - b.data[idx]);
            }
        }
    }
    da
}

pub fn tail_even_inject_backward(
    dy_tail: &Buf, last_dc: &Buf, even_gate: &Buf,
    d_last_dc: &mut Buf, d_even_gate: &mut Buf, d_even_bias: &mut Buf,
    dim: usize,
) -> Buf {
    let dy = dy_tail.to_vec();
    let ldc = last_dc.to_vec();
    let eg = even_gate.to_vec();
    let mut g_ldc = d_last_dc.to_vec();
    let mut g_eg = d_even_gate.to_vec();
    let mut g_eb = d_even_bias.to_vec();
    for d in 0..dim {
        g_ldc[d] += dy[d] * eg[d];
        g_eg[d] += dy[d] * ldc[d];
        g_eb[d] += dy[d];
    }
    *d_last_dc = Buf::from_slice(&g_ldc);
    *d_even_gate = Buf::from_slice(&g_eg);
    *d_even_bias = Buf::from_slice(&g_eb);
    Buf::from_slice(&dy)
}

pub fn global_grad_norm(grads: &[&Buf], grad_scale: f32) -> f32 {
    #[cfg(feature = "cuda")]
    {
        unsafe {
            ffi::galois_cuda_norm_sq_reset();
            for g in grads {
                ffi::galois_cuda_norm_sq_accum(g.as_ptr(), g.len() as i32);
            }
            ffi::galois_cuda_norm_sq_read().sqrt() * grad_scale
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let mut sum_sq = 0.0f64;
        for g in grads {
            for &v in &g.data {
                sum_sq += (v as f64) * (v as f64);
            }
        }
        (sum_sq.sqrt() as f32) * grad_scale
    }
}

pub fn head_gate_fwd(x: &Buf, gate_logits: &Buf, rows: usize, n_heads: usize, head_dim: usize) -> Buf {
    let mut out = Buf::uninit(rows * n_heads * head_dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_head_gate_fwd_f32(x.as_ptr(), gate_logits.as_ptr(), out.as_mut_ptr(), rows as i32, n_heads as i32, head_dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            for h in 0..n_heads {
                let g = 1.0 / (1.0 + (-gate_logits.data[r * n_heads + h]).exp());
                let base = (r * n_heads + h) * head_dim;
                for d in 0..head_dim {
                    out.data[base + d] = x.data[base + d] * g;
                }
            }
        }
    }
    out
}

pub fn head_gate_bwd(x: &Buf, gate_logits: &Buf, dout: &Buf, rows: usize, n_heads: usize, head_dim: usize) -> (Buf, Buf) {
    let mut dx = Buf::uninit(rows * n_heads * head_dim);
    let mut dgate = Buf::uninit(rows * n_heads);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_head_gate_bwd_f32(
            x.as_ptr(), gate_logits.as_ptr(), dout.as_ptr(),
            dx.as_mut_ptr(), dgate.as_mut_ptr(),
            rows as i32, n_heads as i32, head_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            for h in 0..n_heads {
                let rh = r * n_heads + h;
                let sig = 1.0 / (1.0 + (-gate_logits.data[rh]).exp());
                let base = rh * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    let dy = dout.data[base + d];
                    dx.data[base + d] = dy * sig;
                    dot += dy * x.data[base + d];
                }
                dgate.data[rh] = dot * sig * (1.0 - sig);
            }
        }
    }
    (dx, dgate)
}

pub fn prepend_token_batched(x: &Buf, init_tok: &Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(batch * (seq_len + 1) * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_prepend_token_batched_f32(x.as_ptr(), init_tok.as_ptr(), out.as_mut_ptr(), batch as i32, seq_len as i32, dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let l1 = seq_len + 1;
        for b in 0..batch {
            out.data[(b * l1) * dim..(b * l1 + 1) * dim].copy_from_slice(&init_tok.data[0..dim]);
            out.data[(b * l1 + 1) * dim..(b * l1 + l1) * dim].copy_from_slice(&x.data[b * seq_len * dim..(b + 1) * seq_len * dim]);
        }
    }
    out
}

pub fn slice_drop_first_batched(x: &Buf, mut d_init_opt: Option<&mut Buf>, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(batch * seq_len * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        let di_ptr = d_init_opt.as_mut().map(|b| b.as_mut_ptr()).unwrap_or(std::ptr::null_mut());
        ffi::galois_cuda_slice_drop_first_batched_f32(x.as_ptr(), out.as_mut_ptr(), di_ptr, batch as i32, seq_len as i32, dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let l1 = seq_len + 1;
        for b in 0..batch {
            out.data[b * seq_len * dim..(b + 1) * seq_len * dim].copy_from_slice(&x.data[(b * l1 + 1) * dim..(b * l1 + l1) * dim]);
            if let Some(di) = d_init_opt.as_deref_mut() {
                for d in 0..dim {
                    di.data[d] += x.data[(b * l1) * dim + d];
                }
            }
        }
    }
    out
}

pub fn prepend_zero_batched(x: &Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(batch * (seq_len + 1) * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_prepend_zero_batched_f32(x.as_ptr(), out.as_mut_ptr(), batch as i32, seq_len as i32, dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let l1 = seq_len + 1;
        for b in 0..batch {
            for d in 0..dim {
                out.data[(b * l1) * dim + d] = 0.0;
            }
            out.data[(b * l1 + 1) * dim..(b * l1 + l1) * dim].copy_from_slice(&x.data[b * seq_len * dim..(b + 1) * seq_len * dim]);
        }
    }
    out
}

/// Drop the last token of each sequence in [B, L, D] -> [B, L-1, D] (for MTP t+2 prediction).
pub fn slice_drop_last_batched(x: &Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let l1 = seq_len - 1;
    let mut out = Buf::uninit(batch * l1 * dim);
    for b in 0..batch {
        out.copy_range_from(b * l1 * dim, x, b * seq_len * dim, l1 * dim);
    }
    out
}

/// Pad a zero token at the end of each sequence in [B, L-1, D] -> [B, L, D] (for MTP backward).
pub fn pad_zero_last_batched(dx: &Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let l1 = seq_len - 1;
    let mut out = Buf::zeros(batch * seq_len * dim);
    for b in 0..batch {
        out.copy_range_from(b * seq_len * dim, dx, b * l1 * dim, l1 * dim);
    }
    out
}

pub fn vram_used_mb() -> f32 {
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_vram_used_mb() }
    #[cfg(not(feature = "cuda"))]
    { 0.0 }
}

pub fn relu2(x: &Buf) -> Buf {
    let n = x.len();
    let mut out = Buf::uninit(n);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_relu2_f32(x.as_ptr(), out.as_mut_ptr(), n); }
    #[cfg(not(feature = "cuda"))]
    {
        for i in 0..n {
            let v = x.data[i];
            out.data[i] = if v > 0.0 { v * v } else { 0.0 };
        }
    }
    out
}

pub fn relu2_backward(x: &Buf, dout: &Buf) -> Buf {
    let n = x.len();
    let mut dx = Buf::uninit(n);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_relu2_bwd_f32(x.as_ptr(), dout.as_ptr(), dx.as_mut_ptr(), n); }
    #[cfg(not(feature = "cuda"))]
    {
        for i in 0..n {
            let v = x.data[i];
            dx.data[i] = if v > 0.0 { 2.0 * v * dout.data[i] } else { 0.0 };
        }
    }
    dx
}

pub fn canon4_fwd_batched(x: &Buf, w: &Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(batch * seq_len * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_canon4_fwd_batched_f32(x.as_ptr(), w.as_ptr(), out.as_mut_ptr(), batch as i32, seq_len as i32, dim as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for b in 0..batch {
            for t in 0..seq_len {
                for d in 0..dim {
                    let mut acc = w.data[d] * x.data[(b * seq_len + t) * dim + d];
                    for k in 1..4 {
                        if t >= k {
                            acc += w.data[k * dim + d] * x.data[(b * seq_len + t - k) * dim + d];
                        }
                    }
                    out.data[(b * seq_len + t) * dim + d] = acc;
                }
            }
        }
    }
    out
}

pub fn canon4_bwd_batched(x: &Buf, w: &Buf, dy: &Buf, dw: &mut Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let mut dx = Buf::uninit(batch * seq_len * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_canon4_bwd_batched_f32(
            x.as_ptr(), w.as_ptr(), dy.as_ptr(), dx.as_mut_ptr(), dw.as_mut_ptr(),
            batch as i32, seq_len as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for b in 0..batch {
            for t in 0..seq_len {
                for d in 0..dim {
                    let mut acc = w.data[d] * dy.data[(b * seq_len + t) * dim + d];
                    for k in 1..4 {
                        if t + k < seq_len {
                            acc += w.data[k * dim + d] * dy.data[(b * seq_len + t + k) * dim + d];
                        }
                    }
                    dx.data[(b * seq_len + t) * dim + d] = acc;
                    for k in 0..4 {
                        if t >= k {
                            dw.data[k * dim + d] += dy.data[(b * seq_len + t) * dim + d] * x.data[(b * seq_len + t - k) * dim + d];
                        }
                    }
                }
            }
        }
    }
    dx
}

pub fn gather_rows(src: &Buf, indices: &[i32], dim: usize) -> Buf {
    let n_idx = indices.len();
    let mut dst = Buf::uninit(n_idx * dim);
    if n_idx == 0 { return dst; }
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_gather_rows_f32(src.as_ptr(), indices.as_ptr(), dst.as_mut_ptr(), n_idx as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    {
        for (r, &src_r) in indices.iter().enumerate() {
            let sr = src_r as usize;
            dst.data[r * dim..(r + 1) * dim].copy_from_slice(&src.data[sr * dim..(sr + 1) * dim]);
        }
    }
    dst
}

pub fn scatter_rows(src: &Buf, indices: &[i32], dst: &mut Buf, dim: usize) {
    let n_idx = indices.len();
    if n_idx == 0 { return; }
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_scatter_rows_f32(src.as_ptr(), indices.as_ptr(), dst.as_mut_ptr(), n_idx as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    {
        for (r, &dst_r) in indices.iter().enumerate() {
            let dr = dst_r as usize;
            dst.data[dr * dim..(dr + 1) * dim].copy_from_slice(&src.data[r * dim..(r + 1) * dim]);
        }
    }
}

pub fn scatter_add_rows(src: &Buf, indices: &[i32], dst: &mut Buf, dim: usize) {
    let n_idx = indices.len();
    if n_idx == 0 { return; }
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_scatter_add_rows_f32(src.as_ptr(), indices.as_ptr(), dst.as_mut_ptr(), n_idx as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    {
        for (r, &dst_r) in indices.iter().enumerate() {
            let dr = dst_r as usize;
            for d in 0..dim {
                dst.data[dr * dim + d] += src.data[r * dim + d];
            }
        }
    }
}

/// Computes C [M, N] = A [M, K] @ B [K, N]
pub fn matmul_nn(a: &Buf, b: &Buf, m: usize, k: usize, n: usize) -> Buf {
    let mut c = Buf::uninit(m * n);
    if m == 0 { return c; }
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_matmul_nn_f32(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), m as i32, k as i32, n as i32); }
    #[cfg(not(feature = "cuda"))]
    {
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += a.data[i * k + p] * b.data[p * n + j];
                }
                c.data[i * n + j] = acc;
            }
        }
    }
    c
}

#[allow(clippy::too_many_arguments)]
pub fn normuon_step(p: &mut Buf, g: &Buf, m: &mut Buf, v_row: &mut Buf, rows: usize, cols: usize, lr: f32, wd: f32, step: usize, gscale: f32) {
    let beta1 = 0.95f32;
    let beta2 = 0.95f32;
    let bc2 = 1.0 - beta2.powi(step as i32);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_normuon_f32(
            p.as_mut_ptr(), g.as_ptr(), m.as_mut_ptr(), v_row.as_mut_ptr(),
            rows as i32, cols as i32, lr, beta1, beta2, wd, bc2, gscale,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (v_row, rows, cols, bc2);
        // Simple momentum fallback on CPU
        for i in 0..p.len() {
            let gi = g.data[i] * gscale;
            m.data[i] = beta1 * m.data[i] + (1.0 - beta1) * gi;
            p.data[i] = p.data[i] * (1.0 - lr * wd) - lr * m.data[i];
        }
    }
}

pub fn is_fast_gemm() -> bool {
    #[cfg(feature = "cuda")]
    {
        unsafe { ffi::galois_cuda_is_fast_gemm() != 0 }
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

pub fn ffn_relu2_fwd_bf16(h2: &Buf, w1: &Buf, w2: &Buf, x2: &mut Buf, rows: usize, d: usize, w: usize) -> Buf {
    let mut u_bf16 = Buf::uninit((rows * w).div_ceil(2));
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_ffn_relu2_fwd_bf16(
            h2.as_ptr(), w1.as_ptr(), w2.as_ptr(), x2.as_mut_ptr(), u_bf16.as_mut_ptr(),
            rows as i32, d as i32, w as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (h2, w1, w2, x2, rows, d, w);
        panic!("ffn_relu2_fwd_bf16 requires cuda feature");
    }
    u_bf16
}

#[allow(clippy::too_many_arguments)]
pub fn ffn_relu2_bwd_bf16(
    dx2: &Buf, h2: &Buf, u_bf16: &Buf, w1: &Buf, w2: &Buf,
    gw1: &mut Buf, gw2: &mut Buf, rows: usize, d: usize, w: usize,
) -> Buf {
    let mut dh2 = Buf::uninit(rows * d);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_ffn_relu2_bwd_bf16(
            dx2.as_ptr(), h2.as_ptr(), u_bf16.as_ptr(), w1.as_ptr(), w2.as_ptr(),
            dh2.as_mut_ptr(), gw1.as_mut_ptr(), gw2.as_mut_ptr(),
            rows as i32, d as i32, w as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dx2, h2, u_bf16, w1, w2, gw1, gw2, rows, d, w);
        panic!("ffn_relu2_bwd_bf16 requires cuda feature");
    }
    dh2
}

#[allow(clippy::too_many_arguments)]
pub fn normuon_step_batched(
    p_ptrs: &[*mut f32], g_ptrs: &[*const f32], m_ptrs: &[*mut f32], v_ptrs: &[*mut f32],
    rows: usize, cols: usize, lr: f32, wd: f32, step: usize, gscale: f32,
) {
    let count = p_ptrs.len();
    if count == 0 { return; }
    let beta1 = 0.95f32;
    let beta2 = 0.95f32;
    let bc2 = 1.0 - beta2.powi(step as i32);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_normuon_batched_f32(
            p_ptrs.as_ptr(), g_ptrs.as_ptr(), m_ptrs.as_ptr(), v_ptrs.as_ptr(),
            count as i32, rows as i32, cols as i32, lr, beta1, beta2, wd, bc2, gscale,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (p_ptrs, g_ptrs, m_ptrs, v_ptrs, rows, cols, lr, wd, bc2, gscale);
        panic!("normuon_step_batched requires cuda feature");
    }
}

pub fn delta_fwp_fwd(q: &Buf, k: &Buf, v: &Buf, alpha: &Buf, beta: &Buf, batch: usize, seq_len: usize, n_heads: usize) -> (Buf, Buf) {
    let mut out = Buf::uninit(batch * seq_len * n_heads * 64);
    // BF16 h_hist every 64 steps -> 2x smaller VRAM, 100% BF16-IO Tensor Core WY!
    let n_ckpt = (seq_len + 63) / 64;
    let mut s_ckpt = Buf::uninit(batch * n_heads * n_ckpt * 64 * 32);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_wy_bf16_fwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), alpha.as_ptr(), beta.as_ptr(),
            out.as_mut_ptr(), s_ckpt.as_mut_ptr(), batch as i32, seq_len as i32, n_heads as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, alpha, beta, &mut out, &mut s_ckpt); }
    (out, s_ckpt)
}

#[allow(clippy::too_many_arguments)]
pub fn delta_fwp_bwd(
    q: &Buf, k: &Buf, v: &Buf, alpha: &Buf, beta: &Buf, dout: &Buf, s_ckpt: &Buf,
    batch: usize, seq_len: usize, n_heads: usize,
) -> (Buf, Buf, Buf, Buf, Buf) {
    let n = batch * seq_len * n_heads * 64;
    let nab = batch * seq_len * n_heads;
    let mut dq = Buf::uninit(n);
    let mut dk = Buf::uninit(n);
    let mut dv = Buf::uninit(n);
    let mut da = Buf::uninit(nab);
    let mut db = Buf::uninit(nab);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_wy_bf16_bwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), alpha.as_ptr(), beta.as_ptr(), dout.as_ptr(), s_ckpt.as_ptr(),
            dq.as_mut_ptr(), dk.as_mut_ptr(), dv.as_mut_ptr(), da.as_mut_ptr(), db.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, alpha, beta, dout, s_ckpt); }
    (dq, dk, dv, da, db)
}

#[allow(clippy::too_many_arguments)]
pub fn landmark_attn_fwd(q: &Buf, k: &Buf, v: &Buf, batch: usize, seq_len: usize, n_heads: usize, head_dim: usize, blk_sz: usize) -> (Buf, Buf, Buf, Buf) {
    let n_blk = seq_len / blk_sz;
    let mut kb = Buf::uninit(batch * n_blk * n_heads * head_dim);
    let mut vb = Buf::uninit(batch * n_blk * n_heads * head_dim);
    let mut out = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut lse = Buf::uninit(batch * seq_len * n_heads);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_landmark_attn_fwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), kb.as_mut_ptr(), vb.as_mut_ptr(),
            out.as_mut_ptr(), lse.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32, blk_sz as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, &mut kb, &mut vb, &mut out, &mut lse); }
    (kb, vb, out, lse)
}

#[allow(clippy::too_many_arguments)]
pub fn landmark_attn_bwd(
    q: &Buf, kb: &Buf, vb: &Buf, out: &Buf, dout: &Buf, lse: &Buf,
    dk: &mut Buf, dv: &mut Buf,
    batch: usize, seq_len: usize, n_heads: usize, head_dim: usize, blk_sz: usize,
) -> Buf {
    let mut dq = Buf::uninit(batch * seq_len * n_heads * head_dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_landmark_attn_bwd_f32(
            q.as_ptr(), kb.as_ptr(), vb.as_ptr(), out.as_ptr(), dout.as_ptr(), lse.as_ptr(),
            dq.as_mut_ptr(), dk.as_mut_ptr(), dv.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32, blk_sz as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, kb, vb, out, dout, lse, dk, dv); }
    dq
}

pub fn sigmoid(x: &Buf) -> Buf {
    let mut out = Buf::uninit(x.len());
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_sigmoid_f32(x.as_ptr(), out.as_mut_ptr(), x.len()); }
    #[cfg(not(feature = "cuda"))]
    { for i in 0..x.len() { out.data[i] = 1.0 / (1.0 + (-x.data[i]).exp()); } }
    out
}

pub fn sigmoid_bwd(y: &Buf, dy: &Buf) -> Buf {
    let mut dx = Buf::uninit(y.len());
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_sigmoid_bwd_f32(y.as_ptr(), dy.as_ptr(), dx.as_mut_ptr(), y.len()); }
    #[cfg(not(feature = "cuda"))]
    { for i in 0..y.len() { dx.data[i] = dy.data[i] * y.data[i] * (1.0 - y.data[i]); } }
    dx
}

pub fn mul_silu_fwd(a: &Buf, g: &Buf) -> Buf {
    let mut out = Buf::uninit(a.len());
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_mul_silu_fwd_f32(a.as_ptr(), g.as_ptr(), out.as_mut_ptr(), a.len()); }
    #[cfg(not(feature = "cuda"))]
    { for i in 0..a.len() { let gi = g.data[i]; out.data[i] = a.data[i] * gi / (1.0 + (-gi).exp()); } }
    out
}

pub fn mul_silu_bwd(a: &Buf, g: &Buf, dout: &Buf) -> (Buf, Buf) {
    let mut da = Buf::uninit(a.len());
    let mut dg = Buf::uninit(a.len());
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_mul_silu_bwd_f32(a.as_ptr(), g.as_ptr(), dout.as_ptr(), da.as_mut_ptr(), dg.as_mut_ptr(), a.len()); }
    #[cfg(not(feature = "cuda"))]
    {
        for i in 0..a.len() {
            let gi = g.data[i];
            let sig = 1.0 / (1.0 + (-gi).exp());
            da.data[i] = dout.data[i] * gi * sig;
            dg.data[i] = dout.data[i] * a.data[i] * sig * (1.0 + gi * (1.0 - sig));
        }
    }
    (da, dg)
}

pub fn split_half(x: &Buf, rows: usize, half_d: usize) -> (Buf, Buf) {
    let mut u = Buf::uninit(rows * half_d);
    let mut v = Buf::uninit(rows * half_d);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_split_half_f32(x.as_ptr(), u.as_mut_ptr(), v.as_mut_ptr(), rows as i32, half_d as i32); }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            u.data[r * half_d..(r + 1) * half_d].copy_from_slice(&x.data[r * 2 * half_d..r * 2 * half_d + half_d]);
            v.data[r * half_d..(r + 1) * half_d].copy_from_slice(&x.data[r * 2 * half_d + half_d..(r + 1) * 2 * half_d]);
        }
    }
    (u, v)
}

pub fn merge_half(u: &Buf, v: &Buf, rows: usize, half_d: usize) -> Buf {
    let mut x = Buf::uninit(rows * 2 * half_d);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_merge_half_f32(u.as_ptr(), v.as_ptr(), x.as_mut_ptr(), rows as i32, half_d as i32); }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            x.data[r * 2 * half_d..r * 2 * half_d + half_d].copy_from_slice(&u.data[r * half_d..(r + 1) * half_d]);
            x.data[r * 2 * half_d + half_d..(r + 1) * 2 * half_d].copy_from_slice(&v.data[r * half_d..(r + 1) * half_d]);
        }
    }
    x
}

pub fn qkvg_split(qkvg: &Buf, rows: usize, dim: usize) -> (Buf, Buf, Buf, Buf) {
    let mut q = Buf::uninit(rows * dim);
    let mut k = Buf::uninit(rows * dim);
    let mut v = Buf::uninit(rows * dim);
    let mut g = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_qkvg_split_f32(qkvg.as_ptr(), q.as_mut_ptr(), k.as_mut_ptr(), v.as_mut_ptr(), g.as_mut_ptr(), rows as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            let b = r * 4 * dim;
            q.data[r * dim..(r + 1) * dim].copy_from_slice(&qkvg.data[b..b + dim]);
            k.data[r * dim..(r + 1) * dim].copy_from_slice(&qkvg.data[b + dim..b + 2 * dim]);
            v.data[r * dim..(r + 1) * dim].copy_from_slice(&qkvg.data[b + 2 * dim..b + 3 * dim]);
            g.data[r * dim..(r + 1) * dim].copy_from_slice(&qkvg.data[b + 3 * dim..b + 4 * dim]);
        }
    }
    (q, k, v, g)
}

pub fn qkvg_merge(dq: &Buf, dk: &Buf, dv: &Buf, dg: &Buf, rows: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(rows * 4 * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_qkvg_merge_f32(dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), dg.as_ptr(), out.as_mut_ptr(), rows as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            let b = r * 4 * dim;
            out.data[b..b + dim].copy_from_slice(&dq.data[r * dim..(r + 1) * dim]);
            out.data[b + dim..b + 2 * dim].copy_from_slice(&dk.data[r * dim..(r + 1) * dim]);
            out.data[b + 2 * dim..b + 3 * dim].copy_from_slice(&dv.data[r * dim..(r + 1) * dim]);
            out.data[b + 3 * dim..b + 4 * dim].copy_from_slice(&dg.data[r * dim..(r + 1) * dim]);
        }
    }
    out
}

pub fn sigmoid_bias(x: &Buf, bias: &Buf, rows: usize, cols: usize) -> Buf {
    let mut out = Buf::uninit(rows * cols);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_sigmoid_bias_f32(x.as_ptr(), bias.as_ptr(), out.as_mut_ptr(), rows as i32, cols as i32); }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            for c in 0..cols {
                let v = x.data[r * cols + c] + bias.data[c];
                out.data[r * cols + c] = 1.0 / (1.0 + (-v).exp());
            }
        }
    }
    out
}

pub fn sigmoid_bias_bwd(y: &Buf, dy: &Buf, dbias: &mut Buf, rows: usize, cols: usize) -> Buf {
    let mut dx = Buf::uninit(rows * cols);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_sigmoid_bias_bwd_f32(y.as_ptr(), dy.as_ptr(), dx.as_mut_ptr(), dbias.as_mut_ptr(), rows as i32, cols as i32); }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            for c in 0..cols {
                let yi = y.data[r * cols + c];
                let dxi = dy.data[r * cols + c] * yi * (1.0 - yi);
                dx.data[r * cols + c] = dxi;
                dbias.data[c] += dxi;
            }
        }
    }
    dx
}

#[allow(clippy::too_many_arguments)]
pub fn lifting_landmark_attn_fwd(
    q: &Buf, k: &Buf, v: &Buf, lift_w: &Buf, lift_pos: &Buf, lift_gamma: &Buf,
    batch: usize, seq_len: usize, n_heads: usize, head_dim: usize, blk_sz: usize,
) -> (Buf, Buf, Buf, Buf, Buf) {
    let n_blk = seq_len / blk_sz;
    let mut kb = Buf::uninit(batch * n_blk * n_heads * head_dim);
    let mut vb = Buf::uninit(batch * n_blk * n_heads * head_dim);
    let mut pi = Buf::uninit(batch * n_blk * n_heads * blk_sz);
    let mut out = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut lse = Buf::uninit(batch * seq_len * n_heads);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_lifting_landmark_attn_fwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), lift_w.as_ptr(), lift_pos.as_ptr(), lift_gamma.as_ptr(),
            kb.as_mut_ptr(), vb.as_mut_ptr(), pi.as_mut_ptr(), out.as_mut_ptr(), lse.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32, blk_sz as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, lift_w, lift_pos, lift_gamma, &mut kb, &mut vb, &mut pi, &mut out, &mut lse); }
    (kb, vb, pi, out, lse)
}

#[allow(clippy::too_many_arguments)]
pub fn lifting_landmark_attn_bwd(
    q: &Buf, k: &Buf, v: &Buf, kb: &Buf, vb: &Buf, pi: &Buf, lift_w: &Buf, lift_gamma: &Buf,
    out: &Buf, dout: &Buf, lse: &Buf,
    dk: &mut Buf, dv: &mut Buf, d_lift_w: &mut Buf, d_lift_pos: &mut Buf, d_lift_gamma: &mut Buf,
    batch: usize, seq_len: usize, n_heads: usize, head_dim: usize, blk_sz: usize,
) -> Buf {
    let mut dq = Buf::uninit(batch * seq_len * n_heads * head_dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_lifting_landmark_attn_bwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), kb.as_ptr(), vb.as_ptr(), pi.as_ptr(),
            lift_w.as_ptr(), lift_gamma.as_ptr(), out.as_ptr(), dout.as_ptr(), lse.as_ptr(),
            dq.as_mut_ptr(), dk.as_mut_ptr(), dv.as_mut_ptr(),
            d_lift_w.as_mut_ptr(), d_lift_pos.as_mut_ptr(), d_lift_gamma.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32, blk_sz as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, kb, vb, pi, lift_w, lift_gamma, out, dout, lse, dk, dv, d_lift_w, d_lift_pos, d_lift_gamma); }
    dq
}

pub fn film_fwd(x: &Buf, gamma: &Buf, beta: &Buf, rows: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_film_fwd_f32(x.as_ptr(), gamma.as_ptr(), beta.as_ptr(), out.as_mut_ptr(), rows as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, gamma, beta, &mut out); }
    out
}

pub fn film_bwd(x: &Buf, gamma: &Buf, dout: &Buf, dgamma: &mut Buf, dbeta: &mut Buf, rows: usize, dim: usize) -> Buf {
    let mut dx = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_film_bwd_f32(x.as_ptr(), gamma.as_ptr(), dout.as_ptr(), dx.as_mut_ptr(), dgamma.as_mut_ptr(), dbeta.as_mut_ptr(), rows as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, gamma, dout, dgamma, dbeta, &mut dx); }
    dx
}

pub fn vec_scale_add_fwd(a: &Buf, b: &Buf, scale: &Buf, rows: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_vec_scale_add_fwd_f32(a.as_ptr(), b.as_ptr(), scale.as_ptr(), out.as_mut_ptr(), rows as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (a, b, scale, &mut out); }
    out
}

pub fn vec_scale_bwd(b: &Buf, scale: &Buf, dout: &Buf, dscale: &mut Buf, rows: usize, dim: usize) -> Buf {
    let mut db = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_vec_scale_bwd_f32(b.as_ptr(), scale.as_ptr(), dout.as_ptr(), db.as_mut_ptr(), dscale.as_mut_ptr(), rows as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (b, scale, dout, dscale, &mut db); }
    db
}

#[allow(dead_code)]
pub fn scale_rows_fwd(x: &Buf, w: &Buf, rows: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(rows * dim);
    if rows == 0 { return out; }
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_scale_rows_fwd_f32(x.as_ptr(), w.as_ptr(), out.as_mut_ptr(), rows as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, w, &mut out); }
    out
}

#[allow(dead_code)]
pub fn scale_rows_bwd(x: &Buf, w: &Buf, dout: &Buf, rows: usize, dim: usize) -> (Buf, Buf) {
    let mut dx = Buf::uninit(rows * dim);
    let mut dw = Buf::uninit(rows);
    if rows == 0 { return (dx, dw); }
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_scale_rows_bwd_f32(x.as_ptr(), w.as_ptr(), dout.as_ptr(), dx.as_mut_ptr(), dw.as_mut_ptr(), rows as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, w, dout, &mut dx, &mut dw); }
    (dx, dw)
}

pub fn split_halves(x: &Buf, rows: usize, half_d: usize) -> (Buf, Buf) {
    let mut x1 = Buf::uninit(rows * half_d);
    let mut x2 = Buf::uninit(rows * half_d);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_split_halves_f32(x.as_ptr(), x1.as_mut_ptr(), x2.as_mut_ptr(), rows as i32, half_d as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, &mut x1, &mut x2); }
    (x1, x2)
}

pub fn concat_halves(x1: &Buf, x2: &Buf, rows: usize, half_d: usize) -> Buf {
    let mut out = Buf::uninit(rows * 2 * half_d);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_concat_halves_f32(x1.as_ptr(), x2.as_ptr(), out.as_mut_ptr(), rows as i32, half_d as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x1, x2, &mut out); }
    out
}

pub fn pkm_fwd(s1: &Buf, s2: &Buf, val_bank: &Buf, u: &Buf, rows: usize, dim: usize, m: usize, r_rank: usize) -> (Buf, Buf, Buf) {
    let mut idx = Buf::uninit(rows * 8);
    let mut w = Buf::uninit(rows * 8);
    let mut out = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_pkm_fwd_f32(
            s1.as_ptr(), s2.as_ptr(), val_bank.as_ptr(), u.as_ptr(),
            idx.as_mut_ptr() as *mut i32, w.as_mut_ptr(), out.as_mut_ptr(),
            rows as i32, dim as i32, m as i32, r_rank as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (s1, s2, val_bank, u, &mut idx, &mut w, &mut out); }
    (idx, w, out)
}

#[allow(clippy::too_many_arguments)]
pub fn pkm_bwd(
    val_bank: &Buf, idx: &Buf, w: &Buf, u: &Buf, dout: &Buf, d_val_bank: &mut Buf,
    rows: usize, dim: usize, m: usize, r_rank: usize,
) -> (Buf, Buf, Buf) {
    let mut du = Buf::uninit(rows * r_rank);
    let mut ds1 = Buf::uninit(rows * m);
    let mut ds2 = Buf::uninit(rows * m);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_pkm_bwd_f32(
            val_bank.as_ptr(), idx.as_ptr() as *const i32, w.as_ptr(), u.as_ptr(), dout.as_ptr(),
            d_val_bank.as_mut_ptr(), du.as_mut_ptr(), ds1.as_mut_ptr(), ds2.as_mut_ptr(),
            rows as i32, dim as i32, m as i32, r_rank as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (val_bank, idx, w, u, dout, d_val_bank, &mut du, &mut ds1, &mut ds2); }
    (du, ds1, ds2)
}

#[allow(clippy::too_many_arguments)]
pub fn moe_experts_fwd(
    h2: &Buf, tok_ids: &[i32], tok_wts: &[f32], offs: &[i32],
    w1: &[Buf], w2: &[Buf], rows: usize, dim: usize, d_e: usize,
) -> Buf {
    let mut ffn_out = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        let w1_ptrs: Vec<*const f32> = w1.iter().map(|b| b.as_ptr()).collect();
        let w2_ptrs: Vec<*const f32> = w2.iter().map(|b| b.as_ptr()).collect();
        ffi::galois_cuda_moe_experts_fwd_f32(
            h2.as_ptr(), tok_ids.as_ptr(), tok_wts.as_ptr(), offs.as_ptr(),
            w1_ptrs.as_ptr(), w2_ptrs.as_ptr(), ffn_out.as_mut_ptr(),
            rows as i32, dim as i32, d_e as i32, w1.len() as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (h2, tok_ids, tok_wts, offs, w1, w2, &mut ffn_out); }
    ffn_out
}

#[allow(clippy::too_many_arguments)]
pub fn moe_experts_bwd(
    h2: &Buf, dffn: &Buf, tok_ids: &[i32], tok_wts: &[f32], offs: &[i32],
    w1: &[Buf], w2: &[Buf], gw1: &mut [Buf], gw2: &mut [Buf],
    rows: usize, dim: usize, d_e: usize,
) -> (Buf, Vec<f32>) {
    let total = *offs.last().unwrap_or(&0) as usize;
    let mut dh2 = Buf::uninit(rows * dim);
    let mut dw_host = vec![0.0f32; total];
    #[cfg(feature = "cuda")]
    unsafe {
        let w1_ptrs: Vec<*const f32> = w1.iter().map(|b| b.as_ptr()).collect();
        let w2_ptrs: Vec<*const f32> = w2.iter().map(|b| b.as_ptr()).collect();
        let gw1_ptrs: Vec<*mut f32> = gw1.iter_mut().map(|b| b.as_mut_ptr()).collect();
        let gw2_ptrs: Vec<*mut f32> = gw2.iter_mut().map(|b| b.as_mut_ptr()).collect();
        ffi::galois_cuda_moe_experts_bwd_f32(
            h2.as_ptr(), dffn.as_ptr(), tok_ids.as_ptr(), tok_wts.as_ptr(), offs.as_ptr(),
            w1_ptrs.as_ptr(), w2_ptrs.as_ptr(), gw1_ptrs.as_ptr(), gw2_ptrs.as_ptr(),
            dh2.as_mut_ptr(), dw_host.as_mut_ptr(),
            rows as i32, dim as i32, d_e as i32, w1.len() as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (h2, dffn, tok_ids, tok_wts, offs, w1, w2, gw1, gw2, &mut dh2, &mut dw_host); }
    (dh2, dw_host)
}

pub fn clifford3_fwd(u: &Buf, v: &Buf) -> Buf {
    let n_mv = u.len() / 8;
    let mut out = Buf::uninit(u.len());
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_clifford3_fwd_f32(u.as_ptr(), v.as_ptr(), out.as_mut_ptr(), n_mv as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (u, v, &mut out); }
    out
}

pub fn clifford3_bwd(u: &Buf, v: &Buf, dout: &Buf) -> (Buf, Buf) {
    let n_mv = u.len() / 8;
    let mut du = Buf::uninit(u.len());
    let mut dv = Buf::uninit(v.len());
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_clifford3_bwd_f32(u.as_ptr(), v.as_ptr(), dout.as_ptr(), du.as_mut_ptr(), dv.as_mut_ptr(), n_mv as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (u, v, dout, &mut du, &mut dv); }
    (du, dv)
}

pub fn quant2_per_row(w: &Buf, rows: usize, cols: usize) -> Buf {
    let mut wq = Buf::uninit(w.len());
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_quant2_per_row_f32(w.as_ptr(), wq.as_mut_ptr(), rows as i32, cols as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (w, &mut wq); }
    wq
}

pub fn ctx_gate_add_fwd(x: &Buf, h: &Buf, e: &Buf, scale: &Buf, rows: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_ctx_gate_add_fwd_f32(x.as_ptr(), h.as_ptr(), e.as_ptr(), scale.as_ptr(), out.as_mut_ptr(), rows as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, h, e, scale, &mut out); }
    out
}

pub fn ctx_gate_bwd(h: &Buf, e: &Buf, scale: &Buf, dout: &Buf, dscale: &mut Buf, rows: usize, dim: usize) -> (Buf, Buf) {
    let mut dh = Buf::uninit(rows * dim);
    let mut de = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_ctx_gate_bwd_f32(h.as_ptr(), e.as_ptr(), scale.as_ptr(), dout.as_ptr(), dh.as_mut_ptr(), de.as_mut_ptr(), dscale.as_mut_ptr(), rows as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (h, e, scale, dout, dscale, &mut dh, &mut de); }
    (dh, de)
}

pub fn causal_diff_fwd(x: &Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(batch * seq_len * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_causal_diff_fwd_f32(x.as_ptr(), out.as_mut_ptr(), batch as i32, seq_len as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, &mut out); }
    out
}

pub fn causal_diff_bwd(dout: &Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let mut dx = Buf::uninit(batch * seq_len * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_causal_diff_bwd_f32(dout.as_ptr(), dx.as_mut_ptr(), batch as i32, seq_len as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (dout, &mut dx); }
    dx
}

pub fn cos_boundary_fwd(q: &Buf, k: &Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let mut p = Buf::uninit(batch * seq_len);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_cos_boundary_fwd_f32(q.as_ptr(), k.as_ptr(), p.as_mut_ptr(), batch as i32, seq_len as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, &mut p); }
    p
}

pub fn cos_boundary_bwd(q: &Buf, k: &Buf, dp: &Buf, batch: usize, seq_len: usize, dim: usize) -> (Buf, Buf) {
    let mut dq = Buf::uninit(batch * seq_len * dim);
    let mut dk = Buf::uninit(batch * seq_len * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_cos_boundary_bwd_f32(q.as_ptr(), k.as_ptr(), dp.as_ptr(), dq.as_mut_ptr(), dk.as_mut_ptr(), batch as i32, seq_len as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, dp, &mut dq, &mut dk); }
    (dq, dk)
}

pub fn hnet_ema_fwd(c_in: &Buf, p_sel: &Buf, seq_offs: &[i32], batch: usize, dim: usize) -> Buf {
    let mut c_bar = Buf::uninit(c_in.len());
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_hnet_ema_fwd_f32(c_in.as_ptr(), p_sel.as_ptr(), seq_offs.as_ptr(), c_bar.as_mut_ptr(), batch as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (c_in, p_sel, seq_offs, &mut c_bar); }
    c_bar
}

#[allow(clippy::too_many_arguments)]
pub fn hnet_ema_bwd(c_in: &Buf, c_bar: &Buf, p_sel: &Buf, seq_offs: &[i32], d_cbar: &Buf, batch: usize, n_sel: usize, dim: usize) -> (Buf, Buf) {
    let mut dc_in = Buf::uninit(c_in.len());
    let mut dp_sel = Buf::uninit(n_sel);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_hnet_ema_bwd_f32(
            c_in.as_ptr(), c_bar.as_ptr(), p_sel.as_ptr(), seq_offs.as_ptr(),
            d_cbar.as_ptr(), dc_in.as_mut_ptr(), dp_sel.as_mut_ptr(),
            batch as i32, n_sel as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (c_in, c_bar, p_sel, seq_offs, d_cbar, &mut dc_in, &mut dp_sel); }
    (dc_in, dp_sel)
}

#[allow(clippy::too_many_arguments)]
pub fn adaptive_landmark_attn_fwd(
    q: &Buf, k: &Buf, v: &Buf, p_bnd: &Buf, chunk_id: &[i32], chunk_start: &[i32],
    batch: usize, seq_len: usize, n_blk: usize, n_heads: usize, head_dim: usize,
) -> (Buf, Buf, Buf, Buf, Buf) {
    let mut kb = Buf::uninit(batch * n_blk * n_heads * head_dim);
    let mut vb = Buf::uninit(batch * n_blk * n_heads * head_dim);
    let mut wsum = Buf::uninit(batch * n_blk);
    let mut out = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut lse = Buf::uninit(batch * seq_len * n_heads);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_adaptive_landmark_attn_fwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), p_bnd.as_ptr(),
            chunk_id.as_ptr(), chunk_start.as_ptr(),
            kb.as_mut_ptr(), vb.as_mut_ptr(), wsum.as_mut_ptr(), out.as_mut_ptr(), lse.as_mut_ptr(),
            batch as i32, seq_len as i32, n_blk as i32, n_heads as i32, head_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, p_bnd, chunk_id, chunk_start, &mut kb, &mut vb, &mut wsum, &mut out, &mut lse); }
    (kb, vb, wsum, out, lse)
}

#[allow(clippy::too_many_arguments)]
pub fn adaptive_landmark_attn_bwd(
    q: &Buf, k: &Buf, v: &Buf, p_bnd: &Buf, chunk_id: &[i32], chunk_start: &[i32],
    kb: &Buf, vb: &Buf, wsum: &Buf, out: &Buf, dout: &Buf, lse: &Buf,
    dk: &mut Buf, dv: &mut Buf, dp_bnd: &mut Buf,
    batch: usize, seq_len: usize, n_blk: usize, n_heads: usize, head_dim: usize,
) -> Buf {
    let mut dq = Buf::uninit(q.len());
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_adaptive_landmark_attn_bwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), p_bnd.as_ptr(),
            chunk_id.as_ptr(), chunk_start.as_ptr(), kb.as_ptr(), vb.as_ptr(), wsum.as_ptr(),
            out.as_ptr(), dout.as_ptr(), lse.as_ptr(),
            dq.as_mut_ptr(), dk.as_mut_ptr(), dv.as_mut_ptr(), dp_bnd.as_mut_ptr(),
            batch as i32, seq_len as i32, n_blk as i32, n_heads as i32, head_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, p_bnd, chunk_id, chunk_start, kb, vb, wsum, out, dout, lse, dk, dv, dp_bnd, &mut dq); }
    dq
}

pub fn mhc_pre_fwd(x: &Buf, h_pre: &[f32; 4], rows: usize, dim: usize) -> Buf {
    let mut x_in = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_mhc_pre_fwd_f32(x.as_ptr(), h_pre.as_ptr(), x_in.as_mut_ptr(), rows as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, h_pre, &mut x_in); }
    x_in
}

pub fn mhc_pre_bwd(x: &Buf, dx_in: &Buf, h_pre: &[f32; 4], dx: &mut Buf, rows: usize, dim: usize) -> [f32; 4] {
    let mut dh = [0.0f32; 4];
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_mhc_pre_bwd_f32(x.as_ptr(), dx_in.as_ptr(), h_pre.as_ptr(), dx.as_mut_ptr(), dh.as_mut_ptr(), rows as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, dx_in, h_pre, dx, &mut dh); }
    dh
}

pub fn mhc_post_fwd(x: &Buf, y: &Buf, h_and_hp: &[f32; 20], rows: usize, dim: usize) -> Buf {
    let mut x_new = Buf::uninit(rows * 4 * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_mhc_post_fwd_f32(x.as_ptr(), y.as_ptr(), h_and_hp.as_ptr(), x_new.as_mut_ptr(), rows as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, y, h_and_hp, &mut x_new); }
    x_new
}

pub fn mhc_post_bwd(x: &Buf, y: &Buf, dx_new: &Buf, h_and_hp: &[f32; 20], rows: usize, dim: usize) -> (Buf, Buf, [f32; 20]) {
    let mut dx = Buf::uninit(rows * 4 * dim);
    let mut dy = Buf::uninit(rows * dim);
    let mut dg = [0.0f32; 20];
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mhc_post_bwd_f32(
            x.as_ptr(), y.as_ptr(), dx_new.as_ptr(), h_and_hp.as_ptr(),
            dx.as_mut_ptr(), dy.as_mut_ptr(), dg.as_mut_ptr(), rows as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, y, dx_new, h_and_hp, &mut dx, &mut dy, &mut dg); }
    (dx, dy, dg)
}

pub fn mhc_pre_bwd_dev(x: &Buf, dx_in: &Buf, h_pre: &[f32; 4], dx: &mut Buf, grad_buf: &mut Buf, offset: usize, rows: usize, dim: usize) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mhc_pre_bwd_dev_f32(
            x.as_ptr(), dx_in.as_ptr(), h_pre.as_ptr(), dx.as_mut_ptr(),
            grad_buf.as_mut_ptr().add(offset), rows as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, dx_in, h_pre, dx, grad_buf, offset, rows, dim); }
}

pub fn mhc_post_bwd_dev(x: &Buf, y: &Buf, dx_new: &Buf, h_and_hp: &[f32; 20], grad_buf: &mut Buf, offset: usize, rows: usize, dim: usize) -> (Buf, Buf) {
    let mut dx = Buf::uninit(rows * 4 * dim);
    let mut dy = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mhc_post_bwd_dev_f32(
            x.as_ptr(), y.as_ptr(), dx_new.as_ptr(), h_and_hp.as_ptr(),
            dx.as_mut_ptr(), dy.as_mut_ptr(), grad_buf.as_mut_ptr().add(offset), rows as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, y, dx_new, h_and_hp, &mut dx, &mut dy, grad_buf, offset); }
    (dx, dy)
}

pub fn engram4_gather(tables: &[Buf], idx4: &[i32], rows: usize, hd: usize) -> Buf {
    let mut out = Buf::uninit(rows * 4 * hd);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_engram4_gather_f32(
            tables[0].as_ptr(), tables[1].as_ptr(), tables[2].as_ptr(), tables[3].as_ptr(),
            idx4.as_ptr(), out.as_mut_ptr(), rows as i32, hd as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (tables, idx4, &mut out); }
    out
}

pub fn engram4_scatter_add(gtables: &mut [Buf], idx4: &[i32], d_out: &Buf, rows: usize, hd: usize) {
    #[cfg(feature = "cuda")]
    unsafe {
        let (left, right) = gtables.split_at_mut(2);
        let (g0, g1) = left.split_at_mut(1);
        let (g2, g3) = right.split_at_mut(1);
        ffi::galois_cuda_engram4_scatter_add_f32(
            g0[0].as_mut_ptr(), g1[0].as_mut_ptr(), g2[0].as_mut_ptr(), g3[0].as_mut_ptr(),
            idx4.as_ptr(), d_out.as_ptr(), rows as i32, hd as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (gtables, idx4, d_out, rows, hd); }
}

pub fn pack_bf16(src: &Buf) -> (Buf, usize) {
    let n = src.len();
    let mut dst = Buf::uninit((n + 1) / 2);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_pack_bf16_f32(src.as_ptr(), dst.as_mut_ptr(), n); }
    #[cfg(not(feature = "cuda"))]
    { dst.copy_range_from(0, src, 0, dst.len()); }
    (dst, n)
}

pub fn unpack_bf16(packed: &(Buf, usize)) -> Buf {
    let n = packed.1;
    let mut dst = Buf::uninit(n);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_unpack_bf16_f32(packed.0.as_ptr(), dst.as_mut_ptr(), n); }
    #[cfg(not(feature = "cuda"))]
    { let _ = packed; }
    dst
}

pub fn linear_backward_bf16_x(dy: &Buf, x_bf16: &(Buf, usize), w: &Buf, dw: &mut Buf, m: usize, k: usize, n: usize) -> Buf {
    let mut dx = Buf::uninit(m * k);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_linear_bwd_x_bf16(dy.as_ptr(), x_bf16.0.as_ptr(), w.as_ptr(), dx.as_mut_ptr(), dw.as_mut_ptr(), m as i32, k as i32, n as i32);
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (dy, x_bf16, w, dw, &mut dx); }
    dx
}

pub fn mhc_pre_fwd_bf16(x_bf16: &Buf, h_pre: &[f32; 4], rows: usize, dim: usize) -> Buf {
    let mut x_in = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_mhc_pre_fwd_bf16(x_bf16.as_ptr(), h_pre.as_ptr(), x_in.as_mut_ptr(), rows as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x_bf16, h_pre, &mut x_in); }
    x_in
}

pub fn mhc_post_fwd_bf16(x_bf16: &Buf, y: &Buf, h_and_hp: &[f32; 20], rows: usize, dim: usize) -> Buf {
    let mut x_new_bf16 = Buf::uninit((rows * 4 * dim + 1) / 2);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_mhc_post_fwd_bf16(x_bf16.as_ptr(), y.as_ptr(), h_and_hp.as_ptr(), x_new_bf16.as_mut_ptr(), rows as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x_bf16, y, h_and_hp, &mut x_new_bf16); }
    x_new_bf16
}

pub fn mhc_pre_bwd_bf16(x_bf16: &Buf, dx_in: &Buf, h_pre: &[f32; 4], dx_bf16: &mut Buf, grad_buf: &mut Buf, offset: usize, rows: usize, dim: usize) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mhc_pre_bwd_bf16(
            x_bf16.as_ptr(), dx_in.as_ptr(), h_pre.as_ptr(), dx_bf16.as_mut_ptr(),
            grad_buf.as_mut_ptr().add(offset), rows as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x_bf16, dx_in, h_pre, dx_bf16, grad_buf, offset, rows, dim); }
}

pub fn mhc_post_bwd_bf16(x_bf16: &Buf, y: &Buf, dx_new_bf16: &Buf, h_and_hp: &[f32; 20], grad_buf: &mut Buf, offset: usize, rows: usize, dim: usize) -> (Buf, Buf) {
    let mut dx_bf16 = Buf::uninit((rows * 4 * dim + 1) / 2);
    let mut dy = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mhc_post_bwd_bf16(
            x_bf16.as_ptr(), y.as_ptr(), dx_new_bf16.as_ptr(), h_and_hp.as_ptr(),
            dx_bf16.as_mut_ptr(), dy.as_mut_ptr(), grad_buf.as_mut_ptr().add(offset), rows as i32, dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x_bf16, y, dx_new_bf16, h_and_hp, &mut dx_bf16, &mut dy, grad_buf, offset); }
    (dx_bf16, dy)
}

pub fn kvmerge_attn_fwd(
    q: &Buf, k: &Buf, v: &Buf,
    batch: usize, seq_len: usize, n_heads: usize, head_dim: usize, chunk_sz: usize, tau: f32,
) -> (Buf, Buf, Buf, Buf, Buf, Buf, Buf) {
    let n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    let total_chunks = batch * n_heads * n_chunks;
    let m_slots = 64usize;
    let bank_bf16_f32s = (total_chunks * m_slots * head_dim + 1) / 2;
    let mut bank_k = Buf::uninit(bank_bf16_f32s);
    let mut bank_v = Buf::uninit(bank_bf16_f32s);
    let mut bank_s = Buf::uninit(total_chunks * m_slots);
    let mut bank_pos = Buf::uninit(total_chunks * m_slots);
    let mut assign = Buf::uninit(batch * n_heads * seq_len);
    let mut out = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut lse = Buf::uninit(batch * n_heads * seq_len);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_kvmerge_attn_fwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(),
            bank_k.as_mut_ptr(), bank_v.as_mut_ptr(),
            bank_s.as_mut_ptr(), bank_pos.as_mut_ptr(), assign.as_mut_ptr(),
            out.as_mut_ptr(), lse.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32, chunk_sz as i32, tau,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, tau); }
    (bank_k, bank_v, bank_s, bank_pos, assign, out, lse)
}

pub fn kvmerge_attn_bwd(
    q: &Buf, bank_k: &Buf, bank_v: &Buf, bank_s: &Buf, bank_pos: &Buf, assign: &Buf,
    out: &Buf, dout: &Buf, lse: &Buf,
    dk_acc: &mut Buf, dv_acc: &mut Buf,
    batch: usize, seq_len: usize, n_heads: usize, head_dim: usize, chunk_sz: usize,
) -> Buf {
    let mut dq = Buf::uninit(batch * seq_len * n_heads * head_dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_kvmerge_attn_bwd_f32(
            q.as_ptr(), bank_k.as_ptr(), bank_v.as_ptr(), bank_s.as_ptr(), bank_pos.as_ptr(), assign.as_ptr(),
            out.as_ptr(), dout.as_ptr(), lse.as_ptr(),
            dq.as_mut_ptr(), dk_acc.as_mut_ptr(), dv_acc.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32, chunk_sz as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, bank_k, bank_v, bank_s, bank_pos, assign, out, dout, lse, dk_acc, dv_acc, chunk_sz); }
    dq
}

pub fn kvmerge_unb_fwd(
    q: &Buf, k: &Buf, v: &Buf,
    batch: usize, seq_len: usize, n_heads: usize, head_dim: usize, chunk_sz: usize, tau: f32,
) -> (Buf, Buf, Buf, Buf, Buf) {
    let n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    let bh = batch * n_heads;
    let mut assign = Buf::uninit(bh * seq_len);
    let mut hist_active = Buf::uninit(bh * n_chunks);
    let mut hist_bp = Buf::uninit((bh * n_chunks * seq_len + 1) / 2);
    let mut out = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut lse = Buf::uninit(bh * seq_len);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_kvmerge_unb_fwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(),
            assign.as_mut_ptr(), hist_active.as_mut_ptr(), hist_bp.as_mut_ptr(),
            out.as_mut_ptr(), lse.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32, chunk_sz as i32, tau,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, tau); }
    (assign, hist_active, hist_bp, out, lse)
}

pub fn kvmerge_unb_bwd(
    q: &Buf, k: &Buf, v: &Buf,
    assign: &Buf, hist_active: &Buf, hist_bp: &Buf,
    out: &Buf, dout: &Buf, lse: &Buf,
    dk_acc: &mut Buf, dv_acc: &mut Buf,
    batch: usize, seq_len: usize, n_heads: usize, head_dim: usize, chunk_sz: usize,
) -> Buf {
    let mut dq = Buf::uninit(batch * seq_len * n_heads * head_dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_kvmerge_unb_bwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(),
            assign.as_ptr(), hist_active.as_ptr(), hist_bp.as_ptr(),
            out.as_ptr(), dout.as_ptr(), lse.as_ptr(),
            dq.as_mut_ptr(), dk_acc.as_mut_ptr(), dv_acc.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32, chunk_sz as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, assign, hist_active, hist_bp, out, dout, lse, dk_acc, dv_acc, chunk_sz); }
    dq
}

pub fn probe_1m_step(
    k_in: &Buf, bank_sum: &mut Buf, bank_unit_bf16: &mut Buf, bank_s: &mut Buf,
    cur_active_dev: &mut Buf, overflow_dev: &mut Buf,
    seq_len: usize, n_heads: usize, head_dim: usize, max_cap: usize, tau: f32,
) -> Vec<i32> {
    let mut h_act = vec![0i32; n_heads];
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_probe_1m_step_f32(
            k_in.as_ptr(),
            bank_sum.as_mut_ptr(), bank_unit_bf16.as_mut_ptr(), bank_s.as_mut_ptr(),
            cur_active_dev.as_mut_ptr(), overflow_dev.as_mut_ptr(),
            seq_len as i32, n_heads as i32, head_dim as i32, max_cap as i32, tau,
            h_act.as_mut_ptr(),
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (k_in, bank_sum, bank_unit_bf16, bank_s, cur_active_dev, overflow_dev, seq_len, head_dim, max_cap, tau); }
    h_act
}

/// Strictly causal non-adjacent FFN reuse router.
/// Returns (active_idx, row_to_act) where active_idx lists unique computed rows
/// and row_to_act[row] maps each row (0..B*L) to its compact index in 0..active_idx.len().
pub fn ffn_reuse_route(h2: &Buf, batch: usize, seq_len: usize, dim: usize, tau: f32) -> (Vec<i32>, Vec<i32>) {
    let rows = batch * seq_len;
    let mut parent = vec![0i32; rows];
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_ffn_reuse_route_f32(
            h2.as_ptr(), parent.as_mut_ptr(),
            batch as i32, seq_len as i32, dim as i32, tau,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (h2, dim, tau);
        for b in 0..batch {
            for t in 0..seq_len { parent[b * seq_len + t] = t as i32; }
        }
    }
    let mut active_idx = Vec::with_capacity(rows);
    let mut row_to_act = vec![0i32; rows];
    let mut rep_to_compact = vec![-1i32; rows];
    for b in 0..batch {
        let base = b * seq_len;
        for t in 0..seq_len {
            let mut p = parent[base + t] as usize;
            while p != parent[base + p] as usize {
                p = parent[base + p] as usize;
            }
            parent[base + t] = p as i32;
            let rep_row = base + p;
            let cid = if rep_to_compact[rep_row] >= 0 {
                rep_to_compact[rep_row]
            } else {
                let id = active_idx.len() as i32;
                active_idx.push(rep_row as i32);
                rep_to_compact[rep_row] = id;
                id
            };
            row_to_act[base + t] = cid;
        }
    }
    (active_idx, row_to_act)
}

pub fn kvmerge_stateful_fwd(
    q: &Buf, k: &Buf, v: &Buf,
    bk: &mut Buf, bv: &mut Buf, bs: &mut Buf, bp: &mut Buf, cur_active_dev: &mut Buf,
    seq_len: usize, n_heads: usize, head_dim: usize, chunk_sz: usize, t_base: usize, max_cap: usize, tau: f32,
) -> Buf {
    let mut out = Buf::uninit(seq_len * n_heads * head_dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_kvmerge_stateful_fwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(),
            bk.as_mut_ptr(), bv.as_mut_ptr(), bs.as_mut_ptr(), bp.as_mut_ptr(), cur_active_dev.as_mut_ptr(),
            out.as_mut_ptr(),
            seq_len as i32, n_heads as i32, head_dim as i32, chunk_sz as i32, t_base as i32, max_cap as i32, tau,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, bk, bv, bs, bp, cur_active_dev, chunk_sz, t_base, max_cap, tau); }
    out
}

pub fn kvmerge_unb_stateful_fwd(
    q: &Buf, k: &Buf, v: &Buf,
    st_bk: &mut Buf, st_bv: &mut Buf, st_bs: &mut Buf, st_bp: &mut Buf, st_cur_active: &mut Buf,
    reset_lanes: &[i32],
    batch: usize, seq_len: usize, n_heads: usize, head_dim: usize, chunk_sz: usize, bank_cap: usize, tau: f32,
) -> (Buf, Buf, Buf, Buf, Buf) {
    let n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    let bh = batch * n_heads;
    let mut assign = Buf::uninit(bh * seq_len);
    let mut hist_active = Buf::uninit(bh * n_chunks);
    let mut hist_bp = Buf::uninit(bh * n_chunks * bank_cap);
    let mut out = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut lse = Buf::uninit(bh * seq_len);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_kvmerge_unb_stateful_fwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(),
            st_bk.as_mut_ptr(), st_bv.as_mut_ptr(), st_bs.as_mut_ptr(),
            st_bp.as_mut_ptr() as *mut i32, st_cur_active.as_mut_ptr() as *mut i32,
            reset_lanes.as_ptr(),
            assign.as_mut_ptr() as *mut i32,
            hist_active.as_mut_ptr() as *mut i32,
            hist_bp.as_mut_ptr() as *mut i32,
            out.as_mut_ptr(), lse.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32,
            chunk_sz as i32, bank_cap as i32, tau,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, st_bk, st_bv, st_bs, st_bp, st_cur_active, reset_lanes, chunk_sz, bank_cap, tau); }
    (assign, hist_active, hist_bp, out, lse)
}

pub fn kvmerge_unb_stateful_bwd(
    q: &Buf, k: &Buf, v: &Buf,
    final_bk: &Buf, final_bv: &Buf, final_bs: &Buf,
    assign: &Buf, hist_active: &Buf, hist_bp: &Buf,
    out: &Buf, dout: &Buf, lse: &Buf,
    dk_acc: &mut Buf, dv_acc: &mut Buf,
    batch: usize, seq_len: usize, n_heads: usize, head_dim: usize, chunk_sz: usize, bank_cap: usize,
) -> Buf {
    let mut dq = Buf::uninit(batch * seq_len * n_heads * head_dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_kvmerge_unb_stateful_bwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(),
            final_bk.as_ptr(), final_bv.as_ptr(), final_bs.as_ptr(),
            assign.as_ptr() as *const i32,
            hist_active.as_ptr() as *const i32,
            hist_bp.as_ptr() as *const i32,
            out.as_ptr(), dout.as_ptr(), lse.as_ptr(),
            dq.as_mut_ptr(), dk_acc.as_mut_ptr(), dv_acc.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32,
            chunk_sz as i32, bank_cap as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, final_bk, final_bv, final_bs, assign, hist_active, hist_bp, out, dout, lse, dk_acc, dv_acc, chunk_sz, bank_cap); }
    dq
}

/// Tape buffers returned by `mes_kv_fwd` and consumed by `mes_kv_bwd`.
pub struct MesKvTape {
    pub assign: Buf,
    pub k_old: Buf,
    pub v_old: Buf,
    pub mass_old: Buf,
    pub hist_mass: Buf,
    pub hist_bp: Buf,
    pub hist_act: Buf,
    pub final_bk: Buf,
    pub final_bv: Buf,
    pub chunk_sz: usize,
    pub bank_cap: usize,
    pub tau: f32,
}

pub fn mes_kv_fwd(
    q: &Buf, k: &Buf, v: &Buf, beta_logit: &Buf,
    batch: usize, seq_len: usize, n_heads: usize, head_dim: usize,
    chunk_sz: usize, bank_cap: usize, tau: f32,
) -> (MesKvTape, Buf, Buf) {
    let bh = batch * n_heads;
    let n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    let assign = Buf::uninit(bh * seq_len);
    let k_old = Buf::uninit((bh * seq_len * head_dim + 1) / 2);
    let v_old = Buf::uninit((bh * seq_len * head_dim + 1) / 2);
    let mass_old = Buf::uninit(bh * seq_len);
    let hist_mass = Buf::uninit(bh * n_chunks * bank_cap);
    let hist_bp = Buf::uninit((bh * n_chunks * bank_cap + 1) / 2);
    let hist_act = Buf::uninit(bh * n_chunks);
    let final_bk = Buf::uninit(bh * bank_cap * head_dim);
    let final_bv = Buf::uninit(bh * bank_cap * head_dim);
    let mut out = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut lse = Buf::uninit(bh * seq_len);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mes_kv_fwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), beta_logit.as_ptr(),
            assign.as_ptr() as *mut i32,
            k_old.as_ptr() as *mut u16,
            v_old.as_ptr() as *mut u16,
            mass_old.as_ptr() as *mut f32,
            hist_mass.as_ptr() as *mut f32,
            hist_bp.as_ptr() as *mut u16,
            hist_act.as_ptr() as *mut i32,
            final_bk.as_ptr() as *mut f32,
            final_bv.as_ptr() as *mut f32,
            out.as_mut_ptr(), lse.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32,
            chunk_sz as i32, bank_cap as i32, tau,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, beta_logit, tau); }
    let tape = MesKvTape {
        assign, k_old, v_old, mass_old, hist_mass, hist_bp, hist_act, final_bk, final_bv,
        chunk_sz, bank_cap, tau,
    };
    (tape, out, lse)
}

pub fn mes_kv_bwd(
    q: &Buf, k: &Buf, v: &Buf, beta_logit: &Buf,
    tape: &MesKvTape,
    out: &Buf, dout: &Buf, lse: &Buf,
    dk_acc: &mut Buf, dv_acc: &mut Buf,
    batch: usize, seq_len: usize, n_heads: usize, head_dim: usize,
) -> (Buf, Buf) {
    let mut dq = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut dbeta_logit = Buf::uninit(batch * seq_len * n_heads);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mes_kv_bwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), beta_logit.as_ptr(),
            tape.assign.as_ptr() as *const i32,
            tape.k_old.as_ptr() as *const u16,
            tape.v_old.as_ptr() as *const u16,
            tape.mass_old.as_ptr(),
            tape.hist_mass.as_ptr(),
            tape.hist_bp.as_ptr() as *const u16,
            tape.hist_act.as_ptr() as *const i32,
            tape.final_bk.as_ptr(),
            tape.final_bv.as_ptr(),
            out.as_ptr(), dout.as_ptr(), lse.as_ptr(),
            dq.as_mut_ptr(), dk_acc.as_mut_ptr(), dv_acc.as_mut_ptr(),
            dbeta_logit.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32,
            tape.chunk_sz as i32, tape.bank_cap as i32, tape.tau,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, beta_logit, tape, out, dout, lse, dk_acc, dv_acc); }
    (dq, dbeta_logit)
}

/// Tape buffers for Shared-Bank Looped MES-KV: holds Loop 0's write tape plus
/// per-chunk BF16 bank snapshots (`hist_bk16`, `hist_bv16`) for Read-Only Loops `1..K-1`.
pub struct MesKvSharedTape {
    pub tape: MesKvTape,
    pub hist_bk16: Buf,
    pub hist_bv16: Buf,
    pub n_chunks: usize,
}

pub fn mes_kv_fwd_shared(
    q: &Buf, k: &Buf, v: &Buf, beta_logit: &Buf,
    batch: usize, seq_len: usize, n_heads: usize, head_dim: usize,
    chunk_sz: usize, bank_cap: usize, tau: f32,
) -> (MesKvSharedTape, Buf, Buf) {
    let bh = batch * n_heads;
    let n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    let assign = Buf::uninit(bh * seq_len);
    let k_old = Buf::uninit((bh * seq_len * head_dim + 1) / 2);
    let v_old = Buf::uninit((bh * seq_len * head_dim + 1) / 2);
    let mass_old = Buf::uninit(bh * seq_len);
    let hist_mass = Buf::uninit(bh * n_chunks * bank_cap);
    let hist_bp = Buf::uninit((bh * n_chunks * bank_cap + 1) / 2);
    let hist_act = Buf::uninit(bh * n_chunks);
    let hist_bk16 = Buf::uninit((n_chunks * bh * bank_cap * head_dim + 1) / 2);
    let hist_bv16 = Buf::uninit((n_chunks * bh * bank_cap * head_dim + 1) / 2);
    let final_bk = Buf::uninit(bh * bank_cap * head_dim);
    let final_bv = Buf::uninit(bh * bank_cap * head_dim);
    let mut out = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut lse = Buf::uninit(bh * seq_len);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mes_kv_fwd_shared_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), beta_logit.as_ptr(),
            assign.as_ptr() as *mut i32,
            k_old.as_ptr() as *mut u16,
            v_old.as_ptr() as *mut u16,
            mass_old.as_ptr() as *mut f32,
            hist_mass.as_ptr() as *mut f32,
            hist_bp.as_ptr() as *mut u16,
            hist_act.as_ptr() as *mut i32,
            hist_bk16.as_ptr() as *mut u16,
            hist_bv16.as_ptr() as *mut u16,
            final_bk.as_ptr() as *mut f32,
            final_bv.as_ptr() as *mut f32,
            out.as_mut_ptr(), lse.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32,
            chunk_sz as i32, bank_cap as i32, tau,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, beta_logit, tau); }
    let tape = MesKvTape {
        assign, k_old, v_old, mass_old, hist_mass, hist_bp, hist_act, final_bk, final_bv,
        chunk_sz, bank_cap, tau,
    };
    (MesKvSharedTape { tape, hist_bk16, hist_bv16, n_chunks }, out, lse)
}

pub fn mes_kv_bwd_shared(
    q: &Buf, k: &Buf, v: &Buf, beta_logit: &Buf,
    shared: &MesKvSharedTape,
    ext_gk: Option<&Buf>, ext_gv: Option<&Buf>,
    out: &Buf, dout: &Buf, lse: &Buf,
    dk_acc: &mut Buf, dv_acc: &mut Buf,
    batch: usize, seq_len: usize, n_heads: usize, head_dim: usize,
) -> (Buf, Buf) {
    let mut dq = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut dbeta_logit = Buf::uninit(batch * seq_len * n_heads);
    #[cfg(feature = "cuda")]
    unsafe {
        let tape = &shared.tape;
        ffi::galois_cuda_mes_kv_bwd_shared_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), beta_logit.as_ptr(),
            tape.assign.as_ptr() as *const i32,
            tape.k_old.as_ptr() as *const u16,
            tape.v_old.as_ptr() as *const u16,
            tape.mass_old.as_ptr(),
            tape.hist_mass.as_ptr(),
            tape.hist_bp.as_ptr() as *const u16,
            tape.hist_act.as_ptr() as *const i32,
            tape.final_bk.as_ptr(),
            tape.final_bv.as_ptr(),
            ext_gk.map_or(std::ptr::null(), |b| b.as_ptr()),
            ext_gv.map_or(std::ptr::null(), |b| b.as_ptr()),
            out.as_ptr(), dout.as_ptr(), lse.as_ptr(),
            dq.as_mut_ptr(), dk_acc.as_mut_ptr(), dv_acc.as_mut_ptr(),
            dbeta_logit.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32,
            tape.chunk_sz as i32, tape.bank_cap as i32, tape.tau,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, beta_logit, shared, ext_gk, ext_gv, out, dout, lse, dk_acc, dv_acc); }
    (dq, dbeta_logit)
}

pub fn mes_kv_readonly_fwd(
    q: &Buf,
    shared: &MesKvSharedTape,
    batch: usize, seq_len: usize, n_heads: usize, head_dim: usize,
) -> (Buf, Buf) {
    let bh = batch * n_heads;
    let mut out = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut lse = Buf::uninit(bh * seq_len);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mes_kv_readonly_fwd_f32(
            q.as_ptr(),
            shared.hist_bk16.as_ptr() as *const u16,
            shared.hist_bv16.as_ptr() as *const u16,
            shared.tape.hist_mass.as_ptr(),
            shared.tape.hist_bp.as_ptr() as *const u16,
            out.as_mut_ptr(), lse.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32,
            shared.tape.chunk_sz as i32, shared.tape.bank_cap as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, shared); }
    (out, lse)
}

pub fn mes_kv_readonly_bwd(
    q: &Buf,
    shared: &MesKvSharedTape,
    out: &Buf, dout: &Buf, lse: &Buf,
    ext_gk_acc: Option<&mut Buf>, ext_gv_acc: Option<&mut Buf>,
    batch: usize, seq_len: usize, n_heads: usize, head_dim: usize,
) -> Buf {
    let mut dq = Buf::uninit(batch * seq_len * n_heads * head_dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mes_kv_readonly_bwd_f32(
            q.as_ptr(),
            shared.hist_bk16.as_ptr() as *const u16,
            shared.hist_bv16.as_ptr() as *const u16,
            shared.tape.hist_mass.as_ptr(),
            shared.tape.hist_bp.as_ptr() as *const u16,
            out.as_ptr(), dout.as_ptr(), lse.as_ptr(),
            dq.as_mut_ptr(),
            ext_gk_acc.map_or(std::ptr::null_mut(), |b| b.as_mut_ptr()),
            ext_gv_acc.map_or(std::ptr::null_mut(), |b| b.as_mut_ptr()),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32,
            shared.tape.chunk_sz as i32, shared.tape.bank_cap as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, shared, out, dout, lse, ext_gk_acc, ext_gv_acc); }
    dq
}

pub fn mes_beta_l1(beta_logit: &Buf, dbeta_logit: &mut Buf, lambda: f32) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mes_beta_l1_f32(beta_logit.as_ptr(), dbeta_logit.as_mut_ptr(), beta_logit.len() as i32, lambda);
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (beta_logit, dbeta_logit, lambda); }
}

pub fn mes_key_shift_fwd(
    k_in: &Buf,
    q_in: &Buf,
    shift_logit: &Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
) -> Buf {
    let mut k_out = Buf::uninit(k_in.len());
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mes_key_shift_fwd_f32(
            k_in.as_ptr(), q_in.as_ptr(), shift_logit.as_ptr(), k_out.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q_in, shift_logit, batch, seq_len, n_heads, head_dim);
        k_out.copy_range_from(0, k_in, 0, k_in.len());
    }
    k_out
}

pub fn mes_key_shift_bwd(
    k_in: &Buf,
    q_in: &Buf,
    shift_logit: &Buf,
    dk_out: &Buf,
    dk_in_acc: &mut Buf,
    dq_in_acc: &mut Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
) -> Buf {
    let mut dshift_logit = Buf::uninit(batch * seq_len * n_heads);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mes_key_shift_bwd_f32(
            k_in.as_ptr(), q_in.as_ptr(), shift_logit.as_ptr(), dk_out.as_ptr(),
            dk_in_acc.as_mut_ptr(), dq_in_acc.as_mut_ptr(), dshift_logit.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (k_in, q_in, shift_logit, dk_out, dk_in_acc, dq_in_acc, batch, seq_len, n_heads, head_dim); }
    dshift_logit
}

pub fn mes_lse_merge_fwd(
    o_swa: &Buf,
    lse_swa: &Buf,
    o_lm: &Buf,
    lse_lm: &Buf,
    gloc: &Buf,
    gglb: &Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
) -> Buf {
    let mut out = Buf::uninit(batch * seq_len * n_heads * head_dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mes_lse_merge_fwd_f32(
            o_swa.as_ptr(), lse_swa.as_ptr(), o_lm.as_ptr(), lse_lm.as_ptr(),
            gloc.as_ptr(), gglb.as_ptr(), out.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (lse_swa, o_lm, lse_lm, gloc, gglb, batch, seq_len, n_heads, head_dim);
        out.copy_range_from(0, o_swa, 0, o_swa.len());
    }
    out
}

pub fn mes_lse_merge_bwd(
    o_swa: &Buf,
    lse_swa: &Buf,
    o_lm: &Buf,
    lse_lm: &Buf,
    gloc: &Buf,
    gglb: &Buf,
    dout: &Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
) -> (Buf, Buf, Buf, Buf, Buf) {
    let n_elem = batch * seq_len * n_heads * head_dim;
    let n_gate = batch * seq_len * n_heads;
    let mut o_union = Buf::uninit(n_elem);
    let mut do_swa = Buf::uninit(n_elem);
    let mut do_lm = Buf::uninit(n_elem);
    let mut dgloc = Buf::uninit(n_gate);
    let mut dgglb = Buf::uninit(n_gate);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mes_lse_merge_bwd_f32(
            o_swa.as_ptr(), lse_swa.as_ptr(), o_lm.as_ptr(), lse_lm.as_ptr(),
            gloc.as_ptr(), gglb.as_ptr(), dout.as_ptr(),
            o_union.as_mut_ptr(), do_swa.as_mut_ptr(), do_lm.as_mut_ptr(),
            dgloc.as_mut_ptr(), dgglb.as_mut_ptr(),
            batch as i32, seq_len as i32, n_heads as i32, head_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (o_swa, lse_swa, o_lm, lse_lm, gloc, gglb, dout, batch, seq_len, n_heads, head_dim);
    }
    (o_union, do_swa, do_lm, dgloc, dgglb)
}

#[cfg(all(test, feature = "cuda"))]
mod mes_kv_tests {
    use super::*;

    #[test]
    fn test_mes_kv_grad_check() {
        // Small exact finite-difference check on (q, k, v, beta_logit) with repeated keys to trigger Delta-Update
        // Use multiples of 16 for Tensor Core BF16 GEMM alignment (chunk_sz=16, bank_cap=16).
        let (batch, seq_len, n_heads, head_dim) = (1, 64, 2, 32);
        let (chunk_sz, bank_cap, tau) = (16, 16, 0.50);
        let n_qkv = batch * seq_len * n_heads * head_dim;
        let n_beta = batch * seq_len * n_heads;

        let mut q_h = vec![0.0f32; n_qkv];
        let mut k_h = vec![0.0f32; n_qkv];
        let mut v_h = vec![0.0f32; n_qkv];
        let mut beta_h = vec![0.0f32; n_beta];
        let mut dout_h = vec![0.0f32; n_qkv];

        let mut seed: u64 = 1234567;
        let mut randf = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 32) as f32) / (u32::MAX as f32 / 2.0)) - 1.0
        };
        for x in &mut q_h { *x = randf() * 1.5; }
        for x in &mut v_h { *x = randf() * 1.5; }
        for x in &mut beta_h { *x = randf() * 0.8; }
        for x in &mut dout_h { *x = randf() * 1.5; }

        // Create 3 base keys and repeat them across chunks so Delta-Update triggers heavily
        let mut base_k = vec![vec![0.0f32; head_dim]; 3];
        for b in 0..3 {
            for d in 0..head_dim { base_k[b][d] = randf(); }
        }
        for t in 0..seq_len {
            for h in 0..n_heads {
                let bk = &base_k[(t + h) % 3];
                for d in 0..head_dim {
                    let idx = (t * n_heads + h) * head_dim + d;
                    k_h[idx] = bk[d] + randf() * 0.05;
                }
            }
        }

        let q = Buf::from_slice(&q_h);
        let k = Buf::from_slice(&k_h);
        let v = Buf::from_slice(&v_h);
        let beta = Buf::from_slice(&beta_h);
        let dout = Buf::from_slice(&dout_h);

        let (tape, out, lse) = mes_kv_fwd(&q, &k, &v, &beta, batch, seq_len, n_heads, head_dim, chunk_sz, bank_cap, tau);
        let mut dk = Buf::zeros(n_qkv);
        let mut dv = Buf::zeros(n_qkv);
        let (dq, dbeta) = mes_kv_bwd(&q, &k, &v, &beta, &tape, &out, &dout, &lse, &mut dk, &mut dv, batch, seq_len, n_heads, head_dim);

        let dk_h = dk.to_vec();
        let dv_h = dv.to_vec();
        let dbeta_h = dbeta.to_vec();
        let dq_h = dq.to_vec();

        // Finite difference check on (dbeta_logit, dv, dq) via cosine similarity & relative error.
        // Inner Tensor Core GEMMs run in BF16 (ULP ~ 4e-3), so eps=0.08 keeps finite-diff SNR high.
        let eps = 0.08f32;
        let eval_loss = |q_v: &[f32], k_v: &[f32], v_v: &[f32], b_v: &[f32]| -> f32 {
            let (_, o, _) = mes_kv_fwd(
                &Buf::from_slice(q_v), &Buf::from_slice(k_v), &Buf::from_slice(v_v), &Buf::from_slice(b_v),
                batch, seq_len, n_heads, head_dim, chunk_sz, bank_cap, tau,
            );
            let o_h = o.to_vec();
            o_h.iter().zip(dout_h.iter()).map(|(a, b)| a * b).sum::<f32>()
        };

        let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
            let dot: f64 = a.iter().zip(b.iter()).map(|(&x, &y)| x as f64 * y as f64).sum();
            let na: f64 = a.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            (dot / (na * nb + 1e-12)) as f32
        };

        // 1. Check dbeta_logit on both new and merged tokens (t=0..48)
        let mut num_b = Vec::new();
        let mut ana_b = Vec::new();
        for idx in (0..(48 * n_heads)).step_by(3) {
            let mut bp = beta_h.clone(); bp[idx] += eps;
            let mut bm = beta_h.clone(); bm[idx] -= eps;
            let num = (eval_loss(&q_h, &k_h, &v_h, &bp) - eval_loss(&q_h, &k_h, &v_h, &bm)) / (2.0 * eps);
            num_b.push(num);
            ana_b.push(dbeta_h[idx]);
        }
        let cos_b = cos_sim(&num_b, &ana_b);

        // 2. Check dv on early tokens (t=0..32)
        let mut num_v = Vec::new();
        let mut ana_v = Vec::new();
        for idx in (0..(32 * n_heads * head_dim)).step_by(79) {
            let mut vp = v_h.clone(); vp[idx] += eps;
            let mut vm = v_h.clone(); vm[idx] -= eps;
            let num = (eval_loss(&q_h, &k_h, &vp, &beta_h) - eval_loss(&q_h, &k_h, &vm, &beta_h)) / (2.0 * eps);
            num_v.push(num);
            ana_v.push(dv_h[idx]);
        }
        let cos_v = cos_sim(&num_v, &ana_v);

        // 3. Check dk on chunk 2 tokens (t=32..48, directly read by chunk 3)
        // Use eps_k=0.25 so signal exceeds BF16 bk16 quantization step (1/128) on small dk entries
        let eps_k = 0.25f32;
        let mut num_k = Vec::new();
        let mut ana_k = Vec::new();
        for idx in ((32 * n_heads * head_dim)..(48 * n_heads * head_dim)).step_by(43) {
            let mut kp = k_h.clone(); kp[idx] += eps_k;
            let mut km = k_h.clone(); km[idx] -= eps_k;
            let num = (eval_loss(&q_h, &kp, &v_h, &beta_h) - eval_loss(&q_h, &km, &v_h, &beta_h)) / (2.0 * eps_k);
            num_k.push(num);
            ana_k.push(dk_h[idx]);
        }
        let cos_k = cos_sim(&num_k, &ana_k);

        // 4. Check dq on late tokens (t=32..64)
        let eps_q = 0.08f32;
        let mut num_q = Vec::new();
        let mut ana_q = Vec::new();
        for idx in ((32 * n_heads * head_dim)..(64 * n_heads * head_dim)).step_by(79) {
            let mut qp = q_h.clone(); qp[idx] += eps_q;
            let mut qm = q_h.clone(); qm[idx] -= eps_q;
            let num = (eval_loss(&qp, &k_h, &v_h, &beta_h) - eval_loss(&qm, &k_h, &v_h, &beta_h)) / (2.0 * eps_q);
            num_q.push(num);
            ana_q.push(dq_h[idx]);
        }
        let cos_q = cos_sim(&num_q, &ana_q);

        println!("MES-KV grad check cosine sim: dbeta={:.4}, dv={:.4}, dk={:.4}, dq={:.4}", cos_b, cos_v, cos_k, cos_q);
        println!("  hist_act={:?}", tape.hist_act.to_vec().iter().map(|x| x.to_bits() as i32).collect::<Vec<_>>());
        println!("  dk num[..6]={:?} ana[..6]={:?}", &num_k[..6.min(num_k.len())], &ana_k[..6.min(ana_k.len())]);
        println!("  dq num[..4]={:?} ana[..4]={:?}", &num_q[..4], &ana_q[..4]);
        assert!(cos_b > 0.95, "dbeta_logit cosine sim too low: {:.4}", cos_b);
        assert!(cos_v > 0.98, "dv cosine sim too low: {:.4}", cos_v);
        assert!(cos_k > 0.90, "dk cosine sim too low: {:.4}", cos_k);
        assert!(cos_q > 0.95, "dq cosine sim too low: {:.4}", cos_q);
    }

    #[test]
    fn test_mes_kv_grad_check_hd64() {
        let (batch, seq_len, n_heads, head_dim) = (1, 256, 2, 64);
        let (chunk_sz, bank_cap, tau) = (64, 128, 0.50);
        let n_qkv = batch * seq_len * n_heads * head_dim;
        let n_beta = batch * seq_len * n_heads;

        let mut q_h = vec![0.0f32; n_qkv];
        let mut k_h = vec![0.0f32; n_qkv];
        let mut v_h = vec![0.0f32; n_qkv];
        let mut beta_h = vec![0.0f32; n_beta];
        let mut dout_h = vec![0.0f32; n_qkv];

        let mut seed: u64 = 9876543;
        let mut randf = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 32) as f32) / (u32::MAX as f32 / 2.0)) - 1.0
        };
        for x in &mut q_h { *x = randf() * 1.5; }
        for x in &mut v_h { *x = randf() * 1.5; }
        for x in &mut beta_h { *x = randf() * 0.8; }
        for x in &mut dout_h { *x = randf() * 1.5; }

        let mut base_k = vec![vec![0.0f32; head_dim]; 5];
        for b in 0..5 {
            for d in 0..head_dim { base_k[b][d] = randf(); }
        }
        for t in 0..seq_len {
            for h in 0..n_heads {
                let bk = &base_k[(t + h) % 5];
                for d in 0..head_dim {
                    let idx = (t * n_heads + h) * head_dim + d;
                    k_h[idx] = bk[d] + randf() * 0.05;
                }
            }
        }

        let q = Buf::from_slice(&q_h);
        let k = Buf::from_slice(&k_h);
        let v = Buf::from_slice(&v_h);
        let beta = Buf::from_slice(&beta_h);
        let dout = Buf::from_slice(&dout_h);

        let (tape, out, lse) = mes_kv_fwd(&q, &k, &v, &beta, batch, seq_len, n_heads, head_dim, chunk_sz, bank_cap, tau);
        let mut dk = Buf::zeros(n_qkv);
        let mut dv = Buf::zeros(n_qkv);
        let (dq, dbeta) = mes_kv_bwd(&q, &k, &v, &beta, &tape, &out, &dout, &lse, &mut dk, &mut dv, batch, seq_len, n_heads, head_dim);

        let dk_h = dk.to_vec();
        let dv_h = dv.to_vec();
        let dbeta_h = dbeta.to_vec();
        let dq_h = dq.to_vec();

        let eps = 0.08f32;
        let eval_loss = |q_v: &[f32], k_v: &[f32], v_v: &[f32], b_v: &[f32]| -> f32 {
            let (_, o, _) = mes_kv_fwd(
                &Buf::from_slice(q_v), &Buf::from_slice(k_v), &Buf::from_slice(v_v), &Buf::from_slice(b_v),
                batch, seq_len, n_heads, head_dim, chunk_sz, bank_cap, tau,
            );
            let o_h = o.to_vec();
            o_h.iter().zip(dout_h.iter()).map(|(a, b)| a * b).sum::<f32>()
        };
        let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
            let dot: f64 = a.iter().zip(b.iter()).map(|(&x, &y)| x as f64 * y as f64).sum();
            let na: f64 = a.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            (dot / (na * nb + 1e-12)) as f32
        };

        let mut num_b = Vec::new(); let mut ana_b = Vec::new();
        for idx in (0..(192 * n_heads)).step_by(17) {
            let mut bp = beta_h.clone(); bp[idx] += eps;
            let mut bm = beta_h.clone(); bm[idx] -= eps;
            num_b.push((eval_loss(&q_h, &k_h, &v_h, &bp) - eval_loss(&q_h, &k_h, &v_h, &bm)) / (2.0 * eps));
            ana_b.push(dbeta_h[idx]);
        }
        let cos_b = cos_sim(&num_b, &ana_b);

        let mut num_v = Vec::new(); let mut ana_v = Vec::new();
        for idx in (0..(128 * n_heads * head_dim)).step_by(509) {
            let mut vp = v_h.clone(); vp[idx] += eps;
            let mut vm = v_h.clone(); vm[idx] -= eps;
            num_v.push((eval_loss(&q_h, &k_h, &vp, &beta_h) - eval_loss(&q_h, &k_h, &vm, &beta_h)) / (2.0 * eps));
            ana_v.push(dv_h[idx]);
        }
        let cos_v = cos_sim(&num_v, &ana_v);

        let eps_k = 0.25f32;
        let mut num_k = Vec::new(); let mut ana_k = Vec::new();
        for idx in ((128 * n_heads * head_dim)..(192 * n_heads * head_dim)).step_by(257) {
            let mut kp = k_h.clone(); kp[idx] += eps_k;
            let mut km = k_h.clone(); km[idx] -= eps_k;
            num_k.push((eval_loss(&q_h, &kp, &v_h, &beta_h) - eval_loss(&q_h, &km, &v_h, &beta_h)) / (2.0 * eps_k));
            ana_k.push(dk_h[idx]);
        }
        let cos_k = cos_sim(&num_k, &ana_k);

        let mut num_q = Vec::new(); let mut ana_q = Vec::new();
        for idx in ((128 * n_heads * head_dim)..(256 * n_heads * head_dim)).step_by(509) {
            let mut qp = q_h.clone(); qp[idx] += eps;
            let mut qm = q_h.clone(); qm[idx] -= eps;
            num_q.push((eval_loss(&qp, &k_h, &v_h, &beta_h) - eval_loss(&qm, &k_h, &v_h, &beta_h)) / (2.0 * eps));
            ana_q.push(dq_h[idx]);
        }
        let cos_q = cos_sim(&num_q, &ana_q);

        println!("MES-KV hd=64 grad check cosine sim: dbeta={:.4}, dv={:.4}, dk={:.4}, dq={:.4}", cos_b, cos_v, cos_k, cos_q);
        assert!(cos_b > 0.95, "hd64 dbeta cosine sim too low: {:.4}", cos_b);
        assert!(cos_v > 0.98, "hd64 dv cosine sim too low: {:.4}", cos_v);
        assert!(cos_k > 0.90, "hd64 dk cosine sim too low: {:.4}", cos_k);
        assert!(cos_q > 0.95, "hd64 dq cosine sim too low: {:.4}", cos_q);
    }

    #[test]
    fn test_mes_kv_shared_bank_grad_check() {
        // Exact finite-difference check for Shared-Bank Looped MES-KV:
        // Loop 0: mes_kv_fwd_shared(q0, k, v, beta) -> (shared_tape, out0, lse0)
        // Loop 1: mes_kv_readonly_fwd(q1, &shared_tape) -> (out1, lse1)
        // Loss = <out0, dout0> + <out1, dout1>
        // Verifies that gradients from Loop 1 flow exactly through ext_gk/ext_gv into k, v, beta!
        let (batch, seq_len, n_heads, head_dim) = (1, 64, 2, 32);
        let (chunk_sz, bank_cap, tau) = (16, 16, 0.50);
        let n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
        let bh = batch * n_heads;
        let n_qkv = batch * seq_len * n_heads * head_dim;
        let n_beta = batch * seq_len * n_heads;

        let mut seed: u64 = 987654321;
        let mut randf = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 32) as f32) / (u32::MAX as f32 / 2.0)) - 1.0
        };

        let q0_h: Vec<f32> = (0..n_qkv).map(|_| randf() * 1.4).collect();
        let q1_h: Vec<f32> = (0..n_qkv).map(|_| randf() * 1.4).collect();
        let v_h: Vec<f32> = (0..n_qkv).map(|_| randf() * 1.4).collect();
        let beta_h: Vec<f32> = (0..n_beta).map(|_| randf() * 0.8).collect();
        let dout0_h: Vec<f32> = (0..n_qkv).map(|_| randf() * 1.0).collect();
        let dout1_h: Vec<f32> = (0..n_qkv).map(|_| randf() * 1.5).collect();

        let mut base_k = vec![vec![0.0f32; head_dim]; 3];
        for b in 0..3 {
            for d in 0..head_dim { base_k[b][d] = randf(); }
        }
        let mut k_h = vec![0.0f32; n_qkv];
        for t in 0..seq_len {
            for h in 0..n_heads {
                let bk = &base_k[(t + h) % 3];
                for d in 0..head_dim {
                    k_h[(t * n_heads + h) * head_dim + d] = bk[d] + randf() * 0.05;
                }
            }
        }

        let q0 = Buf::from_slice(&q0_h);
        let q1 = Buf::from_slice(&q1_h);
        let k = Buf::from_slice(&k_h);
        let v = Buf::from_slice(&v_h);
        let beta = Buf::from_slice(&beta_h);
        let dout0 = Buf::from_slice(&dout0_h);
        let dout1 = Buf::from_slice(&dout1_h);

        let (shared, out0, lse0) = mes_kv_fwd_shared(&q0, &k, &v, &beta, batch, seq_len, n_heads, head_dim, chunk_sz, bank_cap, tau);
        let (out1, lse1) = mes_kv_readonly_fwd(&q1, &shared, batch, seq_len, n_heads, head_dim);

        let ext_len = n_chunks * bh * bank_cap * head_dim;
        let mut ext_gk = Buf::zeros(ext_len);
        let mut ext_gv = Buf::zeros(ext_len);
        let dq1 = mes_kv_readonly_bwd(
            &q1, &shared, &out1, &dout1, &lse1,
            Some(&mut ext_gk), Some(&mut ext_gv),
            batch, seq_len, n_heads, head_dim,
        );
        let mut dk = Buf::zeros(n_qkv);
        let mut dv = Buf::zeros(n_qkv);
        let (dq0, dbeta) = mes_kv_bwd_shared(
            &q0, &k, &v, &beta, &shared,
            Some(&ext_gk), Some(&ext_gv),
            &out0, &dout0, &lse0,
            &mut dk, &mut dv,
            batch, seq_len, n_heads, head_dim,
        );

        let dk_h = dk.to_vec();
        let dv_h = dv.to_vec();
        let dbeta_h = dbeta.to_vec();
        let dq0_h = dq0.to_vec();
        let dq1_h = dq1.to_vec();

        let eval_loss = |q0v: &[f32], q1v: &[f32], kv: &[f32], vv: &[f32], bv: &[f32]| -> f32 {
            let (sh, o0, _) = mes_kv_fwd_shared(
                &Buf::from_slice(q0v), &Buf::from_slice(kv), &Buf::from_slice(vv), &Buf::from_slice(bv),
                batch, seq_len, n_heads, head_dim, chunk_sz, bank_cap, tau,
            );
            let (o1, _) = mes_kv_readonly_fwd(&Buf::from_slice(q1v), &sh, batch, seq_len, n_heads, head_dim);
            let l0: f32 = o0.to_vec().iter().zip(dout0_h.iter()).map(|(a, b)| a * b).sum();
            let l1: f32 = o1.to_vec().iter().zip(dout1_h.iter()).map(|(a, b)| a * b).sum();
            l0 + l1
        };
        let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
            let dot: f64 = a.iter().zip(b.iter()).map(|(&x, &y)| x as f64 * y as f64).sum();
            let na: f64 = a.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            (dot / (na * nb + 1e-12)) as f32
        };

        let eps = 0.08f32;
        let (mut num_b, mut ana_b) = (Vec::new(), Vec::new());
        for idx in (0..(48 * n_heads)).step_by(3) {
            let mut bp = beta_h.clone(); bp[idx] += eps;
            let mut bm = beta_h.clone(); bm[idx] -= eps;
            num_b.push((eval_loss(&q0_h, &q1_h, &k_h, &v_h, &bp) - eval_loss(&q0_h, &q1_h, &k_h, &v_h, &bm)) / (2.0 * eps));
            ana_b.push(dbeta_h[idx]);
        }
        let cos_b = cos_sim(&num_b, &ana_b);

        let (mut num_v, mut ana_v) = (Vec::new(), Vec::new());
        for idx in (0..(32 * n_heads * head_dim)).step_by(79) {
            let mut vp = v_h.clone(); vp[idx] += eps;
            let mut vm = v_h.clone(); vm[idx] -= eps;
            num_v.push((eval_loss(&q0_h, &q1_h, &k_h, &vp, &beta_h) - eval_loss(&q0_h, &q1_h, &k_h, &vm, &beta_h)) / (2.0 * eps));
            ana_v.push(dv_h[idx]);
        }
        let cos_v = cos_sim(&num_v, &ana_v);

        let eps_k = 0.25f32;
        let (mut num_k, mut ana_k) = (Vec::new(), Vec::new());
        for idx in ((32 * n_heads * head_dim)..(48 * n_heads * head_dim)).step_by(43) {
            let mut kp = k_h.clone(); kp[idx] += eps_k;
            let mut km = k_h.clone(); km[idx] -= eps_k;
            num_k.push((eval_loss(&q0_h, &q1_h, &kp, &v_h, &beta_h) - eval_loss(&q0_h, &q1_h, &km, &v_h, &beta_h)) / (2.0 * eps_k));
            ana_k.push(dk_h[idx]);
        }
        let cos_k = cos_sim(&num_k, &ana_k);

        let (mut num_q0, mut ana_q0) = (Vec::new(), Vec::new());
        let (mut num_q1, mut ana_q1) = (Vec::new(), Vec::new());
        for idx in ((32 * n_heads * head_dim)..(64 * n_heads * head_dim)).step_by(79) {
            let mut qp = q0_h.clone(); qp[idx] += eps;
            let mut qm = q0_h.clone(); qm[idx] -= eps;
            num_q0.push((eval_loss(&qp, &q1_h, &k_h, &v_h, &beta_h) - eval_loss(&qm, &q1_h, &k_h, &v_h, &beta_h)) / (2.0 * eps));
            ana_q0.push(dq0_h[idx]);

            let mut qp1 = q1_h.clone(); qp1[idx] += eps;
            let mut qm1 = q1_h.clone(); qm1[idx] -= eps;
            num_q1.push((eval_loss(&q0_h, &qp1, &k_h, &v_h, &beta_h) - eval_loss(&q0_h, &qm1, &k_h, &v_h, &beta_h)) / (2.0 * eps));
            ana_q1.push(dq1_h[idx]);
        }
        let cos_q0 = cos_sim(&num_q0, &ana_q0);
        let cos_q1 = cos_sim(&num_q1, &ana_q1);

        println!(
            "Shared-Bank Looped MES-KV grad check: dbeta={:.4}, dv={:.4}, dk={:.4}, dq0={:.4}, dq1={:.4}",
            cos_b, cos_v, cos_k, cos_q0, cos_q1
        );
        assert!(cos_b > 0.95, "shared dbeta cosine sim too low: {:.4}", cos_b);
        assert!(cos_v > 0.98, "shared dv cosine sim too low: {:.4}", cos_v);
        assert!(cos_k > 0.90, "shared dk cosine sim too low: {:.4}", cos_k);
        assert!(cos_q0 > 0.95, "shared dq0 cosine sim too low: {:.4}", cos_q0);
        assert!(cos_q1 > 0.95, "shared dq1 cosine sim too low: {:.4}", cos_q1);
    }

    #[test]
    fn test_mes_key_shift_grad_check() {
        let (batch, seq_len, n_heads, head_dim) = (2usize, 16usize, 4usize, 32usize);
        let kv_n = batch * seq_len * n_heads * head_dim;
        let bl_n = batch * seq_len * n_heads;
        let mut seed = 13579u64;
        let mut randf = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
        };
        let k_h: Vec<f32> = (0..kv_n).map(|_| randf()).collect();
        let q_h: Vec<f32> = (0..kv_n).map(|_| randf()).collect();
        let s_h: Vec<f32> = (0..bl_n).map(|_| randf() * 2.0).collect();
        let dout_h: Vec<f32> = (0..kv_n).map(|_| randf()).collect();

        let k_d = Buf::from_slice(&k_h);
        let q_d = Buf::from_slice(&q_h);
        let s_d = Buf::from_slice(&s_h);
        let dout_d = Buf::from_slice(&dout_h);
        let mut dk_d = Buf::zeros(kv_n);
        let mut dq_d = Buf::zeros(kv_n);
        let ds_d = mes_key_shift_bwd(&k_d, &q_d, &s_d, &dout_d, &mut dk_d, &mut dq_d, batch, seq_len, n_heads, head_dim);
        let dk_h = dk_d.to_vec();
        let dq_h = dq_d.to_vec();
        let ds_h = ds_d.to_vec();

        let eval_loss = |kh: &[f32], qh: &[f32], sh: &[f32]| -> f64 {
            let ko = mes_key_shift_fwd(&Buf::from_slice(kh), &Buf::from_slice(qh), &Buf::from_slice(sh), batch, seq_len, n_heads, head_dim).to_vec();
            ko.iter().zip(dout_h.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum()
        };
        let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
            let dot: f64 = a.iter().zip(b.iter()).map(|(&x, &y)| x as f64 * y as f64).sum();
            let na: f64 = a.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            (dot / (na * nb + 1e-12)) as f32
        };

        let eps = 1e-3f32;
        let (mut num_k, mut ana_k) = (Vec::new(), Vec::new());
        let (mut num_q, mut ana_q) = (Vec::new(), Vec::new());
        for idx in (0..kv_n).step_by(37) {
            let mut kp = k_h.clone(); kp[idx] += eps;
            let mut km = k_h.clone(); km[idx] -= eps;
            num_k.push(((eval_loss(&kp, &q_h, &s_h) - eval_loss(&km, &q_h, &s_h)) / (2.0 * eps as f64)) as f32);
            ana_k.push(dk_h[idx]);
            let mut qp = q_h.clone(); qp[idx] += eps;
            let mut qm = q_h.clone(); qm[idx] -= eps;
            num_q.push(((eval_loss(&k_h, &qp, &s_h) - eval_loss(&k_h, &qm, &s_h)) / (2.0 * eps as f64)) as f32);
            ana_q.push(dq_h[idx]);
        }
        let (mut num_s, mut ana_s) = (Vec::new(), Vec::new());
        for idx in (0..bl_n).step_by(3) {
            let mut sp = s_h.clone(); sp[idx] += eps;
            let mut sm = s_h.clone(); sm[idx] -= eps;
            num_s.push(((eval_loss(&k_h, &q_h, &sp) - eval_loss(&k_h, &q_h, &sm)) / (2.0 * eps as f64)) as f32);
            ana_s.push(ds_h[idx]);
        }
        let cos_k = cos_sim(&num_k, &ana_k);
        let cos_q = cos_sim(&num_q, &ana_q);
        let cos_s = cos_sim(&num_s, &ana_s);
        println!("MES-KV key_shift grad check cosine sim: dk={:.6}, dq={:.6}, dshift={:.6}", cos_k, cos_q, cos_s);
        assert!(cos_k > 0.999, "key_shift dk cosine sim too low: {:.6}", cos_k);
        assert!(cos_q > 0.999, "key_shift dq cosine sim too low: {:.6}", cos_q);
        assert!(cos_s > 0.999, "key_shift dshift cosine sim too low: {:.6}", cos_s);
    }

    #[test]
    fn test_sdpa_flash64_grad_check() {
        let (batch, seq_len, n_heads, head_dim) = (2, 192, 2, 64);
        let n = batch * seq_len * n_heads * head_dim;
        let mut seed: u64 = 123456789;
        let mut randf = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 32) as f32) / (u32::MAX as f32 / 2.0)) - 1.0
        };
        let q_h: Vec<f32> = (0..n).map(|_| randf() * 0.8).collect();
        let k_h: Vec<f32> = (0..n).map(|_| randf() * 0.8).collect();
        let v_h: Vec<f32> = (0..n).map(|_| randf() * 0.8).collect();
        let dout_h: Vec<f32> = (0..n).map(|_| randf() * 0.8).collect();

        let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
            let dot: f64 = a.iter().zip(b.iter()).map(|(&x, &y)| x as f64 * y as f64).sum();
            let na: f64 = a.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            (dot / (na * nb + 1e-12)) as f32
        };

        for win in [None, Some(128)] {
            let q = Buf::from_slice(&q_h);
            let k = Buf::from_slice(&k_h);
            let v = Buf::from_slice(&v_h);
            let dout = Buf::from_slice(&dout_h);
            let (o, lse) = online_sdpa_fwd_lse_batched(&q, &k, &v, batch, seq_len, n_heads, head_dim, win);
            let (dq, dk, dv) = online_sdpa_backward_batched(&q, &k, &v, &o, &dout, &lse, batch, seq_len, n_heads, head_dim, win);
            let (o_h, lse_h, dq_h, dk_h, dv_h) = (o.to_vec(), lse.to_vec(), dq.to_vec(), dk.to_vec(), dv.to_vec());

            // Exact FP64 CPU reference for O, LSE, dQ, dK, dV
            let scale = 1.0f64 / (head_dim as f64).sqrt();
            let mut o_ref = vec![0.0f32; n];
            let mut lse_ref = vec![0.0f32; batch * seq_len * n_heads];
            let mut dq_ref = vec![0.0f32; n];
            let mut dk_ref = vec![0.0f32; n];
            let mut dv_ref = vec![0.0f32; n];
            for b in 0..batch {
                for h in 0..n_heads {
                    for i in 0..seq_len {
                        let k_lo = win.map(|w| (i + 1).saturating_sub(w)).unwrap_or(0);
                        let qi = ((b * seq_len + i) * n_heads + h) * head_dim;
                        let mut scores = vec![0.0f64; i + 1 - k_lo];
                        let mut mx = f64::NEG_INFINITY;
                        for j in k_lo..=i {
                            let kj = ((b * seq_len + j) * n_heads + h) * head_dim;
                            let mut dot = 0.0f64;
                            for d in 0..head_dim { dot += q_h[qi + d] as f64 * k_h[kj + d] as f64; }
                            let sc = dot * scale;
                            scores[j - k_lo] = sc;
                            if sc > mx { mx = sc; }
                        }
                        let mut sum_e = 0.0f64;
                        for s in &mut scores { *s = (*s - mx).exp(); sum_e += *s; }
                        lse_ref[(b * seq_len + i) * n_heads + h] = (mx + sum_e.ln()) as f32;
                        let mut d_i = 0.0f64;
                        for d in 0..head_dim {
                            let mut acc = 0.0f64;
                            for j in k_lo..=i {
                                let vj = ((b * seq_len + j) * n_heads + h) * head_dim;
                                acc += (scores[j - k_lo] / sum_e) * v_h[vj + d] as f64;
                            }
                            o_ref[qi + d] = acc as f32;
                            d_i += acc * dout_h[qi + d] as f64;
                        }
                        for j in k_lo..=i {
                            let kj = ((b * seq_len + j) * n_heads + h) * head_dim;
                            let p = scores[j - k_lo] / sum_e;
                            let mut dp = 0.0f64;
                            for d in 0..head_dim {
                                dp += dout_h[qi + d] as f64 * v_h[kj + d] as f64;
                                dv_ref[kj + d] += (p * dout_h[qi + d] as f64) as f32;
                            }
                            let ds = scale * p * (dp - d_i);
                            for d in 0..head_dim {
                                dq_ref[qi + d] += (ds * k_h[kj + d] as f64) as f32;
                                dk_ref[kj + d] += (ds * q_h[qi + d] as f64) as f32;
                            }
                        }
                    }
                }
            }
            let co = cos_sim(&o_ref, &o_h);
            let cl = cos_sim(&lse_ref, &lse_h);
            let cq = cos_sim(&dq_ref, &dq_h);
            let ck = cos_sim(&dk_ref, &dk_h);
            let cv = cos_sim(&dv_ref, &dv_h);
            println!("SDPA Flash64 ({:?}) vs FP64 ref: o={:.6}, lse={:.6}, dq={:.6}, dk={:.6}, dv={:.6}", win, co, cl, cq, ck, cv);
            assert!(co > 0.9999, "SDPA Flash64 ({:?}) o cos too low: {:.6}", win, co);
            assert!(cl > 0.9999, "SDPA Flash64 ({:?}) lse cos too low: {:.6}", win, cl);
            assert!(cq > 0.999, "SDPA Flash64 ({:?}) dq cos too low: {:.6}", win, cq);
            assert!(ck > 0.999, "SDPA Flash64 ({:?}) dk cos too low: {:.6}", win, ck);
            assert!(cv > 0.999, "SDPA Flash64 ({:?}) dv cos too low: {:.6}", win, cv);
        }
    }
}
