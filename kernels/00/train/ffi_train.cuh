#pragma once
#include "00/common.cuh"

extern "C" {

void galois_cuda_invalidate_multi_w_cache(void) {
    ++g_wcache_epoch;
    s_has_cached_aux = false;
    s_has_cached_lm  = false;
}

void galois_cuda_fast_train_clear_cache(void) {
    ++g_wcache_epoch;
    s_has_cached_aux = false;
    s_has_cached_lm  = false;
    for (int i = 0; i < MULTI_W_CACHE_CAP; ++i) {
        if (s_multi_w_cache[i].bf16_cat) {
            cudaFree(s_multi_w_cache[i].bf16_cat);
            s_multi_w_cache[i].bf16_cat = nullptr;
        }
        s_multi_w_cache[i] = {};
    }
    auto free_ws = [](auto** p, size_t* c) {
        if (*p) { cudaFree(*p); *p = nullptr; }
        *c = 0;
    };
    free_ws(&s_bf16_ws_a, &s_bf16_cap_a);
    free_ws(&s_bf16_ws_b, &s_bf16_cap_b);
    free_ws(&s_bf16_ws_c, &s_bf16_cap_c);
    free_ws(&s_f32_ws_a, &s_f32_cap_a);
    free_ws(&s_cached_aux_logits, &s_cached_aux_cap);
    free_ws(&s_cached_lm_logits, &s_cached_lm_cap);
    free_ws(&s_d_tiles_tok, &s_d_tiles_tok_cap);
    free_ws(&s_d_tiles_tgt, &s_d_tiles_tgt_cap);
    free_ws(&s_d_surp1_all, &s_surp1_all_cap);
    free_ws(&s_d_r1_proj4_all, &s_r1_proj4_all_cap);
    free_ws(&s_d_surp_fin_all, &s_surp_fin_all_cap);
    free_ws(&s_d_fired1_all, &s_fired1_all_cap);
    free_ws(&s_d_n_act1, &s_n_act1_cap);
    free_ws(&s_d_ev1_t, &s_ev1_cap);
    free_ws(&s_d_ev1_start, &s_ev1_start_cap);
    free_ws(&s_d_ev1_p, &s_ev1_p_cap);
    free_ws(&s_d_ev1_sbits, &s_ev1_sbits_cap);
    free_ws(&s_d_ev1_sh0, &s_ev1_sh0_cap);
    free_ws(&s_d_ev1_sh1, &s_ev1_sh1_cap);
    free_ws(&s_d_sel1_idx, &s_sel1_cap);
    free_ws(&s_d_p1_sel, &s_p1_cap);
    free_ws(&s_d_ev1_sbits_pad, &s_ev1_sbp_cap);
    free_ws(&s_d_span1_h0, &s_sp1_h0_cap);
    free_ws(&s_d_span1_h1, &s_sp1_h1_cap);
    free_ws(&s_d_pool1_dst, &s_pool1_cap);
    free_ws(&s_d_chunk1_pos, &s_cpos1_cap);
    free_ws(&s_d_subslot1_idx, &s_sub1_cap);
    free_ws(&s_d_seq1_offs, &s_seq1_offs_cap);
    free_ws(&s_d_fired2_all, &s_fired2_cap);
    free_ws(&s_d_s2_bits_trace, &s_s2_trace_cap);
    free_ws(&s_d_dcos_trace, &s_dcos_trace_cap);
    free_ws(&s_d_n_act2, &s_n_act2_cap);
    free_ws(&s_d_ev2_m, &s_ev2_m_cap);
    free_ws(&s_d_ev2_start, &s_ev2_st_cap);
    free_ws(&s_d_ev2_p, &s_ev2_p_cap);
    free_ws(&s_d_ev2_sh0, &s_ev2_sh0_cap);
    free_ws(&s_d_ev2_sh1, &s_ev2_sh1_cap);
    free_ws(&s_d_sel2_idx, &s_sel2_cap);
    free_ws(&s_d_p2_sel, &s_p2_cap);
    free_ws(&s_d_span2_h0, &s_sp2_h0_cap);
    free_ws(&s_d_span2_h1, &s_sp2_h1_cap);
    free_ws(&s_d_pool2_dst, &s_pool2_cap);
    free_ws(&s_d_chunk2_pos, &s_cpos2_cap);
    free_ws(&s_d_subslot2_idx, &s_sub2_cap);
    free_ws(&s_d_seq2_offs, &s_seq2_offs_cap);
    free_ws(&s_d_dp4_tile, &s_dp4_tile_cap);
    free_ws(&s_d_dp8_all, &s_dp8_all_cap);
    s_cur_tok_ptr = nullptr;
    s_cur_tgt_ptr = nullptr;
    s_bound_tile_idx = -1;
}

void galois_cuda_ffn_relu2_nores_fwd_bf16(
    const float* h2, const float* w1, const float* w2,
    float* f2_out, void* u_bf16_out, int rows, int d, int w
) {
    if (rows <= 0 || d <= 0 || w <= 0) return;
    size_t hd = (size_t)rows * d, hw = (size_t)rows * w, wd = (size_t)w * d;
    bf16 *bh = wsa(hd), *ba = wsb(hw), *bu = (bf16*)u_bf16_out;
    launch_f32_to_bf16(h2, bh, hd);
    gemm_rm_nt_bf16(bh, get_or_cast_w_bf16(w1, wd), bu, CUDA_R_16BF, rows, w, d, 1.0f, 0.0f);
    unsigned blks = (unsigned)((((hw + 1) >> 1) + 255) / 256);
    k_relu2_fwd_bf16<<<blks ? blks : 1u, 256>>>(bu, ba, hw);
    gemm_rm_nt_bf16(ba, get_or_cast_w_bf16(w2, wd), f2_out, CUDA_R_32F, rows, d, w, 1.0f, 0.0f);
}

void galois_cuda_linear_bwd_bf16g(
    const float* dy, const float* x, const float* w,
    float* dx, void* dw_bf16, int M, int K, int N
) {
    if (M <= 0 || K <= 0 || N <= 0) return;
    bf16 *bx = wsa((size_t)M * K), *bdy = wsb((size_t)M * N);
    launch_f32_to_bf16(x, bx, (size_t)M * K);
    launch_f32_to_bf16(dy, bdy, (size_t)M * N);
    gemm_rm_nn_bf16(bdy, get_or_cast_w_bf16(w, (size_t)N * K), dx, CUDA_R_32F, M, N, K, 1.0f, 0.0f);
    gemm_rm_tn_bf16_anyout(bdy, bx, dw_bf16, CUDA_R_16BF, M, N, K, 1.0f, 1.0f);
}

void galois_cuda_ffn_relu2_nores_bwd_bf16_ex(
    const float* df2, const float* h2, const void* u_bf16,
    const float* w1, const float* w2,
    float* dh2_out, void* gw1, void* gw2, int rows, int d, int w, int gw_is_bf16
) {
    if (rows <= 0 || d <= 0 || w <= 0) return;
    size_t hd = (size_t)rows * d, hw = (size_t)rows * w, wd = (size_t)w * d;
    cudaDataType_t gwt = gw_is_bf16 ? CUDA_R_16BF : CUDA_R_32F;
    bf16 *bdf = wsa(hd), *bdu = wsb(hw), *ba = wsc(hw);
    launch_f32_to_bf16(df2, bdf, hd);
    bf16 *bw2 = get_or_cast_w_bf16(w2, wd);
    gemm_rm_nn_bf16(bdf, bw2, bdu, CUDA_R_16BF, rows, d, w, 1.0f, 0.0f);
    unsigned blks = (unsigned)((((hw + 1) >> 1) + 255) / 256);
    k_relu2_bwd_act_du_bf16<<<blks ? blks : 1u, 256>>>((const bf16*)u_bf16, bdu, ba, hw);
    gemm_rm_tn_bf16_anyout(bdf, ba, gw2, gwt, rows, d, w, 1.0f, 1.0f);
    bf16 *bw1 = get_or_cast_w_bf16(w1, wd);
    gemm_rm_nn_bf16(bdu, bw1, dh2_out, CUDA_R_32F, rows, w, d, 1.0f, 0.0f);
    launch_f32_to_bf16(h2, bdf, hd);
    gemm_rm_tn_bf16_anyout(bdu, bdf, gw1, gwt, rows, w, d, 1.0f, 1.0f);
}

void galois_cuda_ffn_relu2_nores_bwd_bf16(
    const float* df2, const float* h2, const void* u_bf16,
    const float* w1, const float* w2,
    float* dh2_out, float* gw1, float* gw2, int rows, int d, int w
) {
    galois_cuda_ffn_relu2_nores_bwd_bf16_ex(df2, h2, u_bf16, w1, w2, dh2_out, gw1, gw2, rows, d, w, 0);
}

void galois_cuda_rmsnorm_add_fwd_f32(
    const float* x, const float* w, const float* residual, float* out, int rows, int dim, float eps
) {
    if (rows > 0 && dim > 0) {
        k_rmsnorm_add_fwd_f32<<<(rows < 65535 ? (unsigned)rows : 65535u), 256>>>(x, w, residual, out, rows, dim, eps);
    }
}

void galois_cuda_multi_linear_fwd_bf16(
    const float* x, int nw, const float* const* wp, const int* wd,
    int no, float* const* op, const int* od, int rows, int in_d
) {
    if (rows <= 0 || in_d <= 0 || nw <= 0 || no <= 0) return;
    int nt = 0, np = 0;
    bf16 *wc = get_or_pack_multi_w_bf16(nw, wp, wd, in_d, &nt, &np), *bx = wsa((size_t)rows * in_d);
    float* yc = wsf((size_t)rows * np);
    launch_f32_to_bf16(x, bx, (size_t)rows * in_d);
    gemm_rm_nt_bf16(bx, wc, yc, CUDA_R_32F, rows, np, in_d, 1.0f, 0.0f);

    MultiMutPtrMeta om = {};
    om.n_slices = no;
    for (int j = 0; j < no; ++j) { om.ptrs[j] = op[j]; om.offsets[j + 1] = om.offsets[j] + od[j]; }
    k_unpack_split_f32<<<grid2d(nt, 256, rows), 256>>>(yc, om, rows, nt, np);
}

void galois_cuda_multi_linear_bwd_bf16_ex(
    const float* x, int nw, const float* const* wp, float* const* dwp, const int* wd,
    int no, const float* const* dop, const int* od, float* dx, float dx_beta, int rows, int in_d, uint32_t dw_bf16_mask
) {
    if (rows <= 0 || in_d <= 0 || nw <= 0 || no <= 0) return;
    int nt = 0, np = 0;
    bf16 *wc = get_or_pack_multi_w_bf16(nw, wp, wd, in_d, &nt, &np);
    bf16 *bx = wsa((size_t)rows * in_d), *bdy = wsb((size_t)rows * np);
    float* dwc = wsf((size_t)np * in_d);

    MultiConstPtrMeta dm = {};
    dm.n_slices = no;
    for (int j = 0; j < no; ++j) { dm.ptrs[j] = dop[j]; dm.offsets[j + 1] = dm.offsets[j] + od[j]; }
    k_pack_merge_bf16<<<grid2d(np, 256, rows), 256>>>(dm, bdy, rows, nt, np);

    gemm_rm_nn_bf16(bdy, wc, dx, CUDA_R_32F, rows, np, in_d, 1.0f, dx_beta);
    launch_f32_to_bf16(x, bx, (size_t)rows * in_d);
    gemm_rm_tn_bf16_f32out(bdy, bx, dwc, rows, np, in_d, 1.0f, 0.0f);

    MultiMutPtrMeta wm = {};
    wm.n_slices = nw;
    for (int i = 0; i < nw; ++i) { wm.ptrs[i] = dwp[i]; wm.offsets[i + 1] = wm.offsets[i] + wd[i]; }
    k_scatter_accum_multi_dw_ex<<<grid2d(((in_d & 3) == 0) ? (in_d >> 2) : in_d, 128, nt), 128>>>(dwc, wm, nt, in_d, dw_bf16_mask);
}

void galois_cuda_multi_linear_bwd_bf16(
    const float* x, int nw, const float* const* wp, float* const* dwp, const int* wd,
    int no, const float* const* dop, const int* od, float* dx, float dx_beta, int rows, int in_d
) {
    galois_cuda_multi_linear_bwd_bf16_ex(x, nw, wp, dwp, wd, no, dop, od, dx, dx_beta, rows, in_d, 0u);
}

void galois_cuda_stage_tokens_targets(const int32_t* tok_h, const int32_t* tgt_h, int rows) {
    if (rows <= 0) return;
    size_t n2 = (size_t)rows * 2;
    ensure_pinned_buf(&s_h_tok_tgt_pin, &s_h_tok_tgt_cap, n2);
    ensure_dev_buf(&s_d_tok_tgt, &s_d_tok_tgt_cap, n2);
    memcpy(s_h_tok_tgt_pin, tok_h, (size_t)rows * sizeof(int32_t));
    memcpy(s_h_tok_tgt_pin + rows, tgt_h, (size_t)rows * sizeof(int32_t));
    cudaMemcpyAsync(s_d_tok_tgt, s_h_tok_tgt_pin, n2 * sizeof(int32_t), cudaMemcpyHostToDevice);
    s_cur_tok_ptr    = s_d_tok_tgt;
    s_cur_tgt_ptr    = s_d_tok_tgt + rows;
    s_staged_rows    = rows;
    s_bound_tile_idx = -1;
    s_has_cached_aux = false;
    s_has_cached_lm  = false;
}

void galois_cuda_stage_tiles_begin(int n_tiles, int tile_rows, int b_tile) {
    if (n_tiles <= 0 || tile_rows <= 0 || b_tile <= 0) return;
    ensure_route_scalar_slots();
    size_t total_rows = (size_t)n_tiles * tile_rows;
    size_t b_super    = (size_t)n_tiles * b_tile;
    ensure_pinned_buf(&s_h_tiles_pin, &s_h_tiles_cap, total_rows * 2);
    ensure_dev_buf(&s_d_tiles_tok, &s_d_tiles_tok_cap, total_rows);
    ensure_dev_buf(&s_d_tiles_tgt, &s_d_tiles_tgt_cap, total_rows);

    ensure_dev_buf(&s_d_surp1_all, &s_surp1_all_cap, total_rows);
    ensure_dev_buf(&s_d_r1_proj4_all, &s_r1_proj4_all_cap, total_rows * 4);
    ensure_dev_buf(&s_d_fired1_all, &s_fired1_all_cap, total_rows);
    ensure_dev_buf(&s_d_n_act1, &s_n_act1_cap, b_super);
    ensure_dev_buf(&s_d_ev1_t, &s_ev1_cap, total_rows);
    ensure_dev_buf(&s_d_ev1_start, &s_ev1_start_cap, total_rows);
    ensure_dev_buf(&s_d_ev1_p, &s_ev1_p_cap, total_rows);
    ensure_dev_buf(&s_d_ev1_sbits, &s_ev1_sbits_cap, total_rows);
    ensure_dev_buf(&s_d_ev1_sh0, &s_ev1_sh0_cap, total_rows);
    ensure_dev_buf(&s_d_ev1_sh1, &s_ev1_sh1_cap, total_rows);

    k_init_route_stats<<<1, 1>>>(s_d_route_stats, 1);
    s_bound_tile_idx = -1;
    s_has_cached_aux = false;
    s_has_cached_lm  = false;
}

void galois_cuda_bind_staged_tile(int tile_idx, int tile_rows) {
    if (tile_idx < 0 || tile_rows <= 0 || !s_d_tiles_tok || !s_d_tiles_tgt) return;
    size_t off    = (size_t)tile_idx * tile_rows;
    s_cur_tok_ptr = s_d_tiles_tok + off;
    s_cur_tgt_ptr = s_d_tiles_tgt + off;
    s_staged_rows = tile_rows;
    if (s_cached_aux_tile != tile_idx) s_has_cached_aux = false;
    if (s_cached_lm_tile  != tile_idx) s_has_cached_lm  = false;
    s_bound_tile_idx = tile_idx;
}

void galois_cuda_stage_tile_tokens(int tile_idx, const int32_t* tok_h, const int32_t* tgt_h, int tile_rows) {
    if (tile_idx < 0 || tile_rows <= 0 || !s_h_tiles_pin || !s_d_tiles_tok || !s_d_tiles_tgt) return;
    int32_t* h_tok = s_h_tiles_pin + (size_t)tile_idx * 2 * tile_rows;
    int32_t* h_tgt = h_tok + tile_rows;
    memcpy(h_tok, tok_h, (size_t)tile_rows * sizeof(int32_t));
    memcpy(h_tgt, tgt_h, (size_t)tile_rows * sizeof(int32_t));
    size_t off = (size_t)tile_idx * tile_rows;
    cudaMemcpyAsync(s_d_tiles_tok + off, h_tok, (size_t)tile_rows * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(s_d_tiles_tgt + off, h_tgt, (size_t)tile_rows * sizeof(int32_t), cudaMemcpyHostToDevice);
    s_has_cached_aux  = false;
    s_has_cached_lm   = false;
    s_cached_aux_tile = -2;
    s_cached_lm_tile  = -2;
    galois_cuda_bind_staged_tile(tile_idx, tile_rows);
}

void galois_cuda_embed_lookup_staged_f32(const float* tbl, float* out, int rows, int dim, int vocab) {
    if (rows > 0 && dim > 0 && s_cur_tok_ptr) {
        k_embed_lookup_staged_f32<<<grid2d(dim, 128, rows), 128>>>(tbl, s_cur_tok_ptr, out, rows, dim, vocab);
    }
}

void galois_cuda_embed_bwd_staged_f32(const float* dout, float* dtbl, int rows, int dim, int vocab) {
    if (rows > 0 && dim > 0 && s_cur_tok_ptr) {
        k_embed_bwd_staged_f32<<<grid2d(dim, 128, rows), 128>>>(dout, s_cur_tok_ptr, dtbl, rows, dim, vocab);
    }
}

void galois_cuda_engram4_build_and_gather_4tbl_f32(
    const float* t0, const float* t1, const float* t2, const float* t3,
    float* out, int batch, int seq_len, int hd, int slots
) {
    int rows = batch * seq_len;
    if (rows <= 0 || hd <= 0 || !s_cur_tok_ptr) return;
    ensure_dev_buf(&s_d_idx4, &s_d_idx4_cap, (size_t)rows * 4);
    k_engram4_build_idx<<<((unsigned)rows + 255u) / 256u, 256>>>(s_cur_tok_ptr, s_d_idx4, batch, seq_len, slots);
    k_engram4_gather_4tbl<<<grid2d(hd * 4, 128, rows), 128>>>(t0, t1, t2, t3, s_d_idx4, out, rows, hd);
}

void galois_cuda_engram4_scatter_add_staged_4tbl_f32(
    const float* dout, float* g0, float* g1, float* g2, float* g3, int rows, int hd
) {
    if (rows > 0 && hd > 0 && s_d_idx4) {
        k_engram4_scatter_4tbl<<<grid2d(hd * 4, 128, rows), 128>>>(dout, s_d_idx4, g0, g1, g2, g3, rows, hd);
    }
}

// Device-pointer Gather / Scatter-Add / Embed / H-Net EMA entry points
void galois_cuda_gather_rows_dev_f32(const float* src, const int32_t* d_idx, float* dst, int n_idx, int dim) {
    if (n_idx <= 0 || dim <= 0 || !d_idx) return;
    if ((dim & 3) == 0 && (((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u) {
        size_t tot4 = (size_t)n_idx * (dim >> 2);
        k_gather_rows_dev_f32<<<(unsigned)((tot4 + 255u) / 256u), 256>>>(src, d_idx, dst, n_idx, dim);
    } else {
        size_t tot = (size_t)n_idx * dim;
        k_gather_rows_dev_f32<<<(unsigned)((tot + 255u) / 256u), 256>>>(src, d_idx, dst, n_idx, dim);
    }
}

void galois_cuda_scatter_add_rows_dev_f32(const float* src, const int32_t* d_idx, float* dst, int n_idx, int dim) {
    if (n_idx <= 0 || dim <= 0 || !d_idx) return;
    size_t tot = (size_t)n_idx * dim;
    k_scatter_add_rows_dev_f32<<<(unsigned)((tot + 255u) / 256u), 256>>>(src, d_idx, dst, n_idx, dim);
}

void galois_cuda_embed_fwd_dev_f32(const float* tbl, const int32_t* d_idx, float* out, int rows, int dim, int vocab) {
    if (rows > 0 && dim > 0 && d_idx) {
        k_embed_lookup_staged_f32<<<grid2d(dim, 128, rows), 128>>>(tbl, d_idx, out, rows, dim, vocab);
    }
}

void galois_cuda_embed_bwd_dev_f32(const float* dout, const int32_t* d_idx, float* dtbl, int rows, int dim, int vocab) {
    if (rows > 0 && dim > 0 && d_idx) {
        k_embed_bwd_staged_f32<<<grid2d(dim, 128, rows), 128>>>(dout, d_idx, dtbl, rows, dim, vocab);
    }
}

void galois_cuda_hnet_ema_fwd_dev_f32(
    const float* c_in, const float* d_p_sel, const int32_t* d_seq_offs, float* c_bar, int batch, int dim
) {
    if (batch <= 0 || dim <= 0 || !d_p_sel || !d_seq_offs) return;
    dim3 grid((unsigned)batch, ((unsigned)dim + 255u) / 256u);
    k_hnet_ema_fwd_dev_f32<<<grid, 256>>>(c_in, d_p_sel, d_seq_offs, c_bar, batch, dim);
}

void galois_cuda_hnet_ema_bwd_dev_nodp_f32(
    const float* d_p_sel, const int32_t* d_seq_offs, const float* d_cbar, float* dc_in, int batch, int dim
) {
    if (batch <= 0 || dim <= 0 || !d_p_sel || !d_seq_offs) return;
    dim3 grid((unsigned)batch, ((unsigned)dim + 255u) / 256u);
    k_hnet_ema_bwd_dev_nodp_f32<<<grid, 256>>>(d_p_sel, d_seq_offs, d_cbar, dc_in, batch, dim);
}

// 100% GPU-Resident Router-1 (zero D2H sync per tile!)
void galois_cuda_gpu_router1_tile_prep_and_scan(
    int tile_idx, const float* h_aux, const float* w_aux, const float* w_r1,
    const float* d_mlp1_state, int b_tile, int seq_len, int dl,
    int span_slots, float h1_bits, int use_toll
) {
    int rows = b_tile * seq_len;
    if (rows <= 0 || dl <= 0 || !s_cur_tok_ptr) return;
    bool dt = (use_toll != 0) && (w_r1 != nullptr);
    ensure_dev_buf(&s_cached_aux_logits, &s_cached_aux_cap, (size_t)rows * 256);

    float* d_surp_tile  = s_d_surp1_all + (size_t)tile_idx * rows;
    float* d_proj4_tile = s_d_r1_proj4_all + (size_t)tile_idx * rows * 4;

    if (g_use_fast_gemm && dt) {
        const float* wp[2] = {w_aux, w_r1};
        const int wd[2] = {256, 4}, od[2] = {256, 4};
        float* op[2] = {s_cached_aux_logits, d_proj4_tile};
        galois_cuda_multi_linear_fwd_bf16(h_aux, 2, wp, wd, 2, op, od, rows, dl);
    } else {
        lin_fwd_dispatch(h_aux, w_aux, s_cached_aux_logits, rows, 256, dl);
        if (dt) sgemm_rm_nt_f32(h_aux, w_r1, d_proj4_tile, rows, 4, dl, 1.0f, 0.0f);
    }
    s_has_cached_aux  = true;
    s_cached_aux_rows = rows;
    s_cached_aux_tile = tile_idx;

    k_byte_surprisal_causal_256_f32<<<((unsigned)rows + 3u) / 4u, 128>>>(
        s_cached_aux_logits, s_cur_tok_ptr, d_surp_tile, rows, seq_len, 256
    );
    k_gpu_router1_scan_tile<<<(unsigned)b_tile, 32>>>(
        s_cur_tok_ptr, d_surp_tile, dt ? d_proj4_tile : nullptr, d_mlp1_state,
        s_d_fired1_all, s_d_n_act1, s_d_ev1_t, s_d_ev1_start, s_d_ev1_p, s_d_ev1_sbits,
        s_d_ev1_sh0, s_d_ev1_sh1, s_d_route_stats,
        tile_idx, b_tile, seq_len, span_slots, h1_bits, dt ? 1 : 0
    );
}

void galois_cuda_gpu_router1_finalize(
    int b_super, int seq_len, int align1, int dechunk_slots, CudaRoute1Layout* out_layout
) {
    if (b_super <= 0 || seq_len <= 0 || !out_layout) return;
    ensure_route_scalar_slots();
    cudaMemcpyAsync(s_h_route_stats_pin, s_d_route_stats, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaStreamSynchronize(nullptr);

    int max_f1 = s_h_route_stats_pin[0];
    if (max_f1 < 1) max_f1 = 1;
    int uncapped1 = s_h_route_stats_pin[1];

    int al = (align1 > 16) ? align1 : 16;
    int max_seq_aligned = ((seq_len + al - 1) / al) * al;
    if (max_seq_aligned < al) max_seq_aligned = al;
    int m1_step = ((max_f1 + al - 1) / al) * al;
    if (m1_step < al) m1_step = al;
    if (m1_step > max_seq_aligned) m1_step = max_seq_aligned;

    size_t total_m1   = (size_t)b_super * m1_step;
    size_t total_rows = (size_t)b_super * seq_len;
    ensure_dev_buf(&s_d_sel1_idx, &s_sel1_cap, total_m1);
    ensure_dev_buf(&s_d_p1_sel, &s_p1_cap, total_m1);
    ensure_dev_buf(&s_d_ev1_sbits_pad, &s_ev1_sbp_cap, total_m1);
    ensure_dev_buf(&s_d_span1_h0, &s_sp1_h0_cap, total_m1);
    ensure_dev_buf(&s_d_span1_h1, &s_sp1_h1_cap, total_m1);
    ensure_dev_buf(&s_d_pool1_dst, &s_pool1_cap, total_rows);
    ensure_dev_buf(&s_d_chunk1_pos, &s_cpos1_cap, total_rows);
    ensure_dev_buf(&s_d_subslot1_idx, &s_sub1_cap, total_rows);
    ensure_dev_buf(&s_d_seq1_offs, &s_seq1_offs_cap, (size_t)b_super + 1);

    int ks = (dechunk_slots > 1) ? dechunk_slots : 1;
    k_gpu_router1_scatter_layout<<<(unsigned)b_super, 128>>>(
        s_d_n_act1, s_d_ev1_t, s_d_ev1_start, s_d_ev1_p, s_d_ev1_sbits, s_d_ev1_sh0, s_d_ev1_sh1,
        s_d_sel1_idx, s_d_p1_sel, s_d_ev1_sbits_pad, s_d_span1_h0, s_d_span1_h1,
        s_d_pool1_dst, s_d_chunk1_pos, s_d_subslot1_idx, s_d_seq1_offs,
        b_super, seq_len, m1_step, ks
    );

    out_layout->m1_step        = m1_step;
    out_layout->uncapped_fires = uncapped1;
    out_layout->d_sel_idx      = s_d_sel1_idx;
    out_layout->d_p_sel        = s_d_p1_sel;
    out_layout->d_pool_dst     = s_d_pool1_dst;
    out_layout->d_span_h0      = s_d_span1_h0;
    out_layout->d_span_h1      = s_d_span1_h1;
    out_layout->d_chunk_pos    = s_d_chunk1_pos;
    out_layout->d_subslot_idx  = s_d_subslot1_idx;
    out_layout->d_seq_offs     = s_d_seq1_offs;
}

// 100% GPU-Resident Router-2 (single 12-byte scalar read across all B_super sequences!)
void galois_cuda_gpu_router2_run(
    const float* d_r2_proj8, const float* d_mlp2_state,
    int b_super, int m1_step, int align2, int dechunk2_slots, int span_slots,
    float h1_bits, float h2_bits, int use_toll, CudaRoute2Layout* out_layout
) {
    if (b_super <= 0 || m1_step <= 0 || !out_layout) return;
    ensure_route_scalar_slots();
    size_t total_m1 = (size_t)b_super * m1_step;

    ensure_dev_buf(&s_d_fired2_all, &s_fired2_cap, total_m1);
    ensure_dev_buf(&s_d_s2_bits_trace, &s_s2_trace_cap, total_m1);
    ensure_dev_buf(&s_d_dcos_trace, &s_dcos_trace_cap, total_m1);
    ensure_dev_buf(&s_d_n_act2, &s_n_act2_cap, (size_t)b_super);
    ensure_dev_buf(&s_d_ev2_m, &s_ev2_m_cap, total_m1);
    ensure_dev_buf(&s_d_ev2_start, &s_ev2_st_cap, total_m1);
    ensure_dev_buf(&s_d_ev2_p, &s_ev2_p_cap, total_m1);
    ensure_dev_buf(&s_d_ev2_sh0, &s_ev2_sh0_cap, total_m1);
    ensure_dev_buf(&s_d_ev2_sh1, &s_ev2_sh1_cap, total_m1);

    bool dt = (use_toll != 0) && (d_r2_proj8 != nullptr);
    k_init_route_stats<<<1, 1>>>(s_d_route_stats, 2);
    k_gpu_router2_scan<<<(unsigned)b_super, 32>>>(
        s_d_n_act1, s_d_ev1_sbits_pad, s_d_span1_h0, s_d_span1_h1,
        dt ? d_r2_proj8 : nullptr, d_mlp2_state,
        s_d_fired2_all, s_d_s2_bits_trace, s_d_dcos_trace,
        s_d_n_act2, s_d_ev2_m, s_d_ev2_start, s_d_ev2_p, s_d_ev2_sh0, s_d_ev2_sh1,
        s_d_route_stats, b_super, m1_step, span_slots, h1_bits, h2_bits, dt ? 1 : 0
    );

    cudaMemcpyAsync(s_h_route_stats_pin + 2, s_d_route_stats + 2, 3 * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaStreamSynchronize(nullptr);

    int max_f2 = s_h_route_stats_pin[2];
    if (max_f2 < 1) max_f2 = 1;
    int uncapped2 = s_h_route_stats_pin[3];
    int tot_act1  = s_h_route_stats_pin[4];

    int al2 = (align2 > 16) ? align2 : 16;
    int max_m1_aligned = ((m1_step + al2 - 1) / al2) * al2;
    if (max_m1_aligned < al2) max_m1_aligned = al2;
    int m2_step = ((max_f2 + al2 - 1) / al2) * al2;
    if (m2_step < al2) m2_step = al2;
    if (m2_step > max_m1_aligned) m2_step = max_m1_aligned;

    size_t total_m2 = (size_t)b_super * m2_step;
    ensure_dev_buf(&s_d_sel2_idx, &s_sel2_cap, total_m2);
    ensure_dev_buf(&s_d_p2_sel, &s_p2_cap, total_m2);
    ensure_dev_buf(&s_d_span2_h0, &s_sp2_h0_cap, total_m2);
    ensure_dev_buf(&s_d_span2_h1, &s_sp2_h1_cap, total_m2);
    ensure_dev_buf(&s_d_pool2_dst, &s_pool2_cap, total_m1);
    ensure_dev_buf(&s_d_chunk2_pos, &s_cpos2_cap, total_m1);
    ensure_dev_buf(&s_d_subslot2_idx, &s_sub2_cap, total_m1);
    ensure_dev_buf(&s_d_seq2_offs, &s_seq2_offs_cap, (size_t)b_super + 1);

    int ks2 = (dechunk2_slots > 1) ? dechunk2_slots : 1;
    k_gpu_router2_scatter_layout<<<(unsigned)b_super, 128>>>(
        s_d_n_act1, s_d_n_act2, s_d_ev2_m, s_d_ev2_start, s_d_ev2_p, s_d_ev2_sh0, s_d_ev2_sh1,
        s_d_sel2_idx, s_d_p2_sel, s_d_span2_h0, s_d_span2_h1,
        s_d_pool2_dst, s_d_chunk2_pos, s_d_subslot2_idx, s_d_seq2_offs,
        b_super, m1_step, m2_step, ks2
    );

    out_layout->m2_step         = m2_step;
    out_layout->uncapped_fires2 = uncapped2;
    out_layout->tot_act1        = tot_act1;
    out_layout->d_sel2_idx      = s_d_sel2_idx;
    out_layout->d_p2_sel        = s_d_p2_sel;
    out_layout->d_pool2_dst     = s_d_pool2_dst;
    out_layout->d_span2_h0      = s_d_span2_h0;
    out_layout->d_span2_h1      = s_d_span2_h1;
    out_layout->d_chunk2_pos    = s_d_chunk2_pos;
    out_layout->d_subslot2_idx  = s_d_subslot2_idx;
    out_layout->d_seq2_offs     = s_d_seq2_offs;
}

// 100% GPU-Resident TollMlp Supervision (zero D2H / H2D syncs!)
void galois_cuda_gpu_route_sup_reset(int total_rows) {
    ensure_route_scalar_slots();
    if (total_rows > 0) ensure_dev_buf(&s_d_surp_fin_all, &s_surp_fin_all_cap, (size_t)total_rows);
    cudaMemsetAsync(s_d_mlp1_grad, 0, 145 * sizeof(float));
    cudaMemsetAsync(s_d_mlp2_grad, 0, 145 * sizeof(float));
    cudaMemsetAsync(s_d_route_stats + 5, 0, sizeof(int32_t));
}

void galois_cuda_gpu_route1_sup_tile(
    int tile_idx, const float* h_f, const float* lm_head,
    const float* h_aux, float* g_w_route1, const float* d_mlp1_state,
    int n_tiles, int b_tile, int seq_len, int dl, int vocab_pad, float eff_l1
) {
    int rows = b_tile * seq_len;
    if (rows <= 0 || dl <= 0 || vocab_pad < 256 || !s_cur_tok_ptr) return;
    ensure_route_scalar_slots();
    ensure_dev_buf(&s_cached_lm_logits, &s_cached_lm_cap, (size_t)rows * vocab_pad);
    ensure_dev_buf(&s_d_surp_fin_all, &s_surp_fin_all_cap, (size_t)n_tiles * rows);
    ensure_dev_buf(&s_d_dp4_tile, &s_dp4_tile_cap, (size_t)rows * 4);

    lin_fwd_dispatch(h_f, lm_head, s_cached_lm_logits, rows, vocab_pad, dl);
    s_has_cached_lm  = true;
    s_cached_lm_rows = rows;
    s_cached_lm_vpad = vocab_pad;
    s_cached_lm_tile = tile_idx;

    float* d_surp_fin_tile = s_d_surp_fin_all + (size_t)tile_idx * rows;
    k_byte_surprisal_causal_256_f32<<<((unsigned)rows + 3u) / 4u, 128>>>(
        s_cached_lm_logits, s_cur_tok_ptr, d_surp_fin_tile, rows, seq_len, vocab_pad
    );

    int b_super = n_tiles * b_tile;
    int cnt1    = b_super * ((seq_len > 2) ? (seq_len - 2) : 0);
    float inv_n1 = 1.0f / ((cnt1 > 1) ? (float)cnt1 : 1.0f);

    k_gpu_route1_sup_tile<<<(unsigned)b_tile, 32>>>(
        s_d_surp1_all, d_surp_fin_tile, s_d_r1_proj4_all, s_d_fired1_all,
        d_mlp1_state, s_d_dp4_tile, s_d_mlp1_grad,
        tile_idx, b_tile, seq_len, eff_l1, inv_n1
    );
    sgemm_rm_tn_f32(s_d_dp4_tile, h_aux, g_w_route1, rows, 4, dl, 1.0f, 1.0f);
}

void galois_cuda_gpu_route1_adam_step(float* d_mlp1_state, int b_super, int seq_len, int step) {
    if (!d_mlp1_state) return;
    ensure_route_scalar_slots();
    int cnt1 = b_super * ((seq_len > 2) ? (seq_len - 2) : 0);
    float inv_n1 = 1.0f / ((cnt1 > 1) ? (float)cnt1 : 1.0f);
    k_gpu_toll_adam_step<<<1, 160>>>(d_mlp1_state, s_d_mlp1_grad, inv_n1, nullptr, step);
}

void galois_cuda_gpu_route2_sup_and_adam(
    const float* d_r2_proj8, const float* d_hr2, const float* w_route2,
    float* d_dhr2_out, float* g_w_route2, float* d_mlp2_state,
    int b_super, int m1_step, int total_rows, int dm, float eff_l2, int step
) {
    int total_m1 = b_super * m1_step;
    if (total_m1 <= 0 || dm <= 0 || !d_r2_proj8 || !d_mlp2_state) return;
    ensure_route_scalar_slots();
    size_t dp8_n = (size_t)total_m1 * 8;
    ensure_dev_buf(&s_d_dp8_all, &s_dp8_all_cap, dp8_n);

    k_gpu_route2_sup<<<(unsigned)b_super, 32>>>(
        s_d_n_act1, s_d_sel1_idx, s_d_fired2_all, s_d_s2_bits_trace, s_d_dcos_trace,
        s_d_surp1_all, s_d_surp_fin_all, d_r2_proj8, d_mlp2_state,
        s_d_dp8_all, s_d_mlp2_grad, s_d_route_stats + 5,
        b_super, m1_step, total_rows, eff_l2
    );
    k_scale_vec_by_dev_cnt<<<(unsigned)((dp8_n + 255u) / 256u), 256>>>(s_d_dp8_all, dp8_n, s_d_route_stats + 5);
    sgemm_rm_nn_f32(s_d_dp8_all, w_route2, d_dhr2_out, total_m1, 8, dm, 1.0f, 0.0f);
    sgemm_rm_tn_f32(s_d_dp8_all, d_hr2, g_w_route2, total_m1, 8, dm, 1.0f, 1.0f);
    k_gpu_toll_adam_step<<<1, 160>>>(d_mlp2_state, s_d_mlp2_grad, 1.0f, s_d_route_stats + 5, step);
}

void galois_cuda_router1_prep_f32(
    const float* h_aux, const float* w_aux, const float* w_r1,
    float* out_host, int batch, int seq_len, int dl, int use_toll
) {
    int rows = batch * seq_len;
    if (rows <= 0 || dl <= 0 || !s_cur_tok_ptr) return;
    bool dt = (use_toll != 0) && (w_r1 != nullptr);
    size_t on = dt ? ((size_t)rows * 5) : (size_t)rows;
    ensure_dev_buf(&s_cached_aux_logits, &s_cached_aux_cap, (size_t)rows * 256);
    ensure_dev_buf(&s_d_router_out, &s_d_router_cap, on);

    if (g_use_fast_gemm && dt) {
        const float* wp[2] = {w_aux, w_r1};
        const int wd[2] = {256, 4}, od[2] = {256, 4};
        float* op[2] = {s_cached_aux_logits, s_d_router_out + rows};
        galois_cuda_multi_linear_fwd_bf16(h_aux, 2, wp, wd, 2, op, od, rows, dl);
    } else {
        lin_fwd_dispatch(h_aux, w_aux, s_cached_aux_logits, rows, 256, dl);
        if (dt) sgemm_rm_nt_f32(h_aux, w_r1, s_d_router_out + rows, rows, 4, dl, 1.0f, 0.0f);
    }
    s_has_cached_aux  = true;
    s_cached_aux_rows = rows;
    s_cached_aux_tile = s_bound_tile_idx;

    k_byte_surprisal_causal_256_f32<<<((unsigned)rows + 3u) / 4u, 128>>>(
        s_cached_aux_logits, s_cur_tok_ptr, s_d_router_out, rows, seq_len, 256
    );
    d2h_sync_f32(out_host, s_d_router_out, on);
}

void galois_cuda_aux_ce_from_cached_logits(
    const float* h_aux, const float* w_aux, float* dh_aux, float dh_beta,
    float* gw_aux, int rows, int dl, float grad_mult
) {
    const int32_t* d_tgt = s_cur_tgt_ptr;
    if (rows <= 0 || dl <= 0 || !d_tgt) return;
    ensure_dev_buf(&s_cached_aux_logits, &s_cached_aux_cap, (size_t)rows * 256);
    if (!s_has_cached_aux || s_cached_aux_rows != rows || s_cached_aux_tile != s_bound_tile_idx) {
        lin_fwd_dispatch(h_aux, w_aux, s_cached_aux_logits, rows, 256, dl);
    }
    s_has_cached_aux  = false;
    s_cached_aux_tile = -2;
    float grad_scale = grad_mult / (float)rows;
    k_softmax_ce_bwd_inplace_f32<true><<<((unsigned)rows + 3u) / 4u, 128>>>(
        s_cached_aux_logits, d_tgt, rows, 256, 256, 0.0f, grad_scale, nullptr
    );
    lin_bwd_dispatch(s_cached_aux_logits, h_aux, w_aux, dh_aux, dh_beta, gw_aux, rows, 256, dl);
}

void galois_cuda_lm_logits_surp_f32(
    const float* h_f, const float* lm_head, float* surp_host,
    int batch, int seq_len, int dl, int vocab_pad
) {
    int rows = batch * seq_len;
    if (rows <= 0 || dl <= 0 || vocab_pad < 256 || !s_cur_tok_ptr) return;
    ensure_dev_buf(&s_cached_lm_logits, &s_cached_lm_cap, (size_t)rows * vocab_pad);
    ensure_dev_buf(&s_d_router_out, &s_d_router_cap, (size_t)rows);

    lin_fwd_dispatch(h_f, lm_head, s_cached_lm_logits, rows, vocab_pad, dl);
    s_has_cached_lm  = true;
    s_cached_lm_rows = rows;
    s_cached_lm_vpad = vocab_pad;
    s_cached_lm_tile = s_bound_tile_idx;

    k_byte_surprisal_causal_256_f32<<<((unsigned)rows + 3u) / 4u, 128>>>(
        s_cached_lm_logits, s_cur_tok_ptr, s_d_router_out, rows, seq_len, vocab_pad
    );
    d2h_sync_f32(surp_host, s_d_router_out, (size_t)rows);
}

void galois_cuda_lm_ce_bwd_reuse_f32(
    const float* h_f, const float* lm_head, float* dh_f, float* g_lm,
    int rows, int dl, int vocab_valid, int vocab_pad, float loss_s, float grad_s
) {
    const int32_t* d_tgt = s_cur_tgt_ptr;
    if (rows <= 0 || dl <= 0 || vocab_valid <= 0 || vocab_pad < vocab_valid || !d_tgt) return;
    ensure_scalar_slots();
    ensure_dev_buf(&s_cached_lm_logits, &s_cached_lm_cap, (size_t)rows * vocab_pad);
    if (!s_has_cached_lm || s_cached_lm_rows != rows || s_cached_lm_vpad != vocab_pad || s_cached_lm_tile != s_bound_tile_idx) {
        lin_fwd_dispatch(h_f, lm_head, s_cached_lm_logits, rows, vocab_pad, dl);
    }
    s_has_cached_lm  = false;
    s_cached_lm_tile = -2;
    k_softmax_ce_bwd_inplace_f32<false><<<((unsigned)rows + 3u) / 4u, 128>>>(
        s_cached_lm_logits, d_tgt, rows, vocab_valid, vocab_pad, loss_s, grad_s, s_d_loss_accum
    );
    lin_bwd_dispatch(s_cached_lm_logits, h_f, lm_head, dh_f, 0.0f, g_lm, rows, vocab_pad, dl);
}

void galois_cuda_fast_loss_reset(void) {
    ensure_scalar_slots();
    cudaMemsetAsync(s_d_loss_accum, 0, sizeof(float));
}

float galois_cuda_fast_loss_read(void) {
    ensure_scalar_slots();
    cudaMemcpyAsync(s_h_loss_pin, s_d_loss_accum, sizeof(float), cudaMemcpyDeviceToHost);
    cudaStreamSynchronize(nullptr);
    return *s_h_loss_pin;
}

void galois_cuda_moe4_gates_reset(void) {
    ensure_scalar_slots();
    cudaMemsetAsync(s_d_moe_gates_sum, 0, MAX_MOE_GATE_LAYERS * 4 * sizeof(float));
    cudaMemsetAsync(s_d_moe_gates_cnt, 0, MAX_MOE_GATE_LAYERS * sizeof(int32_t));
}

void galois_cuda_moe4_gates_accum_async(const float* gates_r4, int rows, int layer_idx) {
    if (rows > 0 && layer_idx >= 0 && layer_idx < MAX_MOE_GATE_LAYERS) {
        ensure_scalar_slots();
        k_accum_moe4_gates_f32<<<1, 256>>>(gates_r4, rows, s_d_moe_gates_sum, s_d_moe_gates_cnt, layer_idx);
    }
}

void galois_cuda_moe4_gates_sync_read(float* means_out, int32_t* cnts_out, int n_layers) {
    if (n_layers <= 0) return;
    if (n_layers > MAX_MOE_GATE_LAYERS) n_layers = MAX_MOE_GATE_LAYERS;
    ensure_scalar_slots();
    float* ps   = s_h_moe_pin;
    int32_t* pc = reinterpret_cast<int32_t*>(s_h_moe_pin + MAX_MOE_GATE_LAYERS * 4);
    cudaMemcpyAsync(ps, s_d_moe_gates_sum, (size_t)n_layers * 4 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpyAsync(pc, s_d_moe_gates_cnt, (size_t)n_layers * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaStreamSynchronize(nullptr);
    for (int l = 0; l < n_layers; ++l) {
        int32_t c = pc[l];
        if (cnts_out) cnts_out[l] = c;
        float inv = (c > 0) ? (1.0f / (float)c) : 0.0f;
        for (int k = 0; k < 4; ++k) means_out[l * 4 + k] = ps[l * 4 + k] * inv;
    }
    cudaMemsetAsync(s_d_moe_gates_sum, 0, (size_t)n_layers * 4 * sizeof(float));
    cudaMemsetAsync(s_d_moe_gates_cnt, 0, (size_t)n_layers * sizeof(int32_t));
}

} // extern "C"
