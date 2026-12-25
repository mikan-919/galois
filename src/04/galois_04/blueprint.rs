//! Galois-04 PyTorch-Granularity Architectural Blueprint (`src/04/galois_04/blueprint.rs`).
//!
//! 1 ファイル（`unsafe` ゼロ・計測ノイズゼロ）で Galois-04 全体の以下の要素を、
//! PyTorch の `nn.Module.forward()` と同じ粒度でそのまま実行する設計図です。
//!
//! - 1 ステップ順伝播・逆伝播の制御フロー (`forward_backward_step`)
//! - `ICENet 1 -> ICENet 2` 圧縮ピラミッド (`icenet_pyramid_forward`)
//! - `Trunk Stage 1 -> Stage 2` 内部レイヤー展開 (`trunk_stage1_*_forward`, `trunk_stage2_moe_forward`)
//! - `De-ICE 2 -> De-ICE 1 -> T=2 L2 Micro-Refine` 展開ピラミッド (`de_ice_pyramid_forward`)
//! - 明示的 `ParamKind` オプティマイザ振り分け (`optimizer_routing`)

use crate::backend::{self, Buf};

use super::de_ice::{
    byte_ce_with_nll_dev, causal_conv_seg_bf16_fwd, len_head_ce_grad_dev, slot_unpack_dev_fwd,
    whiteboard_batched_readonly_lookup_fwd, DeIcePyramidDecoder, DeIceTrainCache, DeIceWbSource,
    AUX_LEN_HEAD_SCALE,
};
use super::engine::{
    BlockStepCache, Galois04Engine, LoopRuntime, LoopStepCache, ParamOptimSlot, StepMetrics,
    StepProf,
};
use super::ice::{
    embed_dev_i32_fwd, phrase_slot_pack_gated_dev_fwd, seg_conv5_opt_fwd, word_pool2_gated_dev_fwd,
    HierarchicalIceEncoder,
};
use super::trunk_stage1::{
    causal_step_readout_fwd, compute_sigreg_loss, rowwise_softmax_fwd, swa32_varlen_fwd_into,
    CausalWhiteboardTape, Stage1BatchSpec, Stage1Cache, TrunkStage1GopaWhiteboard,
};
use super::trunk_stage2::{elemwise_mul_fwd, Stage2Cache, TrunkStage2MesMoe, VFreeRcMuonSlot};
use super::types::{clone_buf_d2d, IceHierarchyTape, ParamGradRef, ParamKind, WhiteboardBank};

// =============================================================================
// 0. Top-Level 1-Step Trajectory & Explicit Optimizer Routing [G4-0..7]
// =============================================================================

/// `[G4-3]` 明示的な `ParamKind` に基づくオプティマイザ割り当て（形状からの暗黙推測を排除）。
/// - `DenseMatrix`   (`min(rows, cols) >= 16`): `8 B/param` V-Free `RC-Muon` (BF16 5-step Newton-Schulz)
/// - `RoutedExperts` (`n_groups = E`): Expert 単位で独立直交化する Grouped V-Free `RC-Muon`
/// - `VectorAdamW`   (Embedding / RMSNorm / Conv / 境界・バイアス): 軽量 FP32 `AdamW`
pub fn optimizer_routing(p: &ParamGradRef<'_>) -> ParamOptimSlot {
    let n_elems = p.rows * p.cols;
    match p.kind {
        ParamKind::DenseMatrix if p.rows >= 16 && p.cols >= 16 => {
            ParamOptimSlot::VFreeRcMuon(VFreeRcMuonSlot::new_grouped(n_elems, 1))
        }
        ParamKind::RoutedExperts { n_groups } if p.rows >= 16 && p.cols >= 16 => {
            ParamOptimSlot::VFreeRcMuon(VFreeRcMuonSlot::new_grouped(n_elems, n_groups))
        }
        ParamKind::DenseMatrix | ParamKind::RoutedExperts { .. } | ParamKind::VectorAdamW => {
            ParamOptimSlot::VectorAdamW {
                m: Buf::zeros(n_elems),
                v: Buf::zeros(n_elems),
            }
        }
    }
}

/// Galois-04 の 1 ステップ順伝播・逆伝播（勾配累積）の全体軌道。
pub fn forward_backward_step(
    eng: &mut Galois04Engine,
    seqs: &[&[u8]],
    tau_exit: f32,
    compute_diag: bool,
    sync_loss: bool,
    loss_weight: f32,
) -> StepMetrics {
    let mut prof = StepProf::begin();

    // 1. Entry Pyramid [G4-0]: UTF-8 Byte -> Word (ICENet 1) -> Phrase z^{(0)} (ICENet 2)
    let tape = icenet_pyramid_forward(&eng.ice, seqs);
    prof.mark_ice_fwd();

    // 2. Recurrent 3-Stage Trunk: R >= 2 回の反復推論と ARL 動的早期確定
    let mut rt = LoopRuntime::new(&eng.cfg, &tape, eng.blocks.len());
    let mut loop_caches: Vec<LoopStepCache> = Vec::with_capacity(rt.max_loops);

    for loop_idx in 0..rt.max_loops {
        if rt.active_rows() == 0 {
            break;
        }
        let mut z = rt.begin_loop(loop_idx);
        let mut blk_caches = Vec::with_capacity(eng.blocks.len());

        for (b_idx, blk) in eng.blocks.iter_mut().enumerate() {
            // Stage 1 [G4-1, G4-7]: Loop 0 は WY32 で S を更新、Loop 1+ は因果 S を読み出し
            let (z_s1, st1) = rt.run_stage1(
                blk,
                b_idx,
                loop_idx,
                &z,
                &tape,
                &loop_caches,
                compute_diag,
                &mut prof,
            );
            // Stage 2 [G4-2]: Cooldown 付き単一ルータ MES-MoE
            let (z_s2, st2) = rt.run_stage2(blk, b_idx, loop_idx, &z_s1, &st1.mem_out, &mut prof);
            z = z_s2;
            blk_caches.push(BlockStepCache { st1, st2 });
        }

        // Stage 3 [G4-4]: ZBT 直交補空間参照 + ARL 確定判定 & 残存句のみの物理行圧縮
        let (st3, should_stop) =
            rt.finish_loop_stage3(&mut eng.stage3, loop_idx, &z, tau_exit, &mut prof);
        loop_caches.push(LoopStepCache {
            blocks: blk_caches,
            st3,
        });
        if should_stop {
            break;
        }
    }
    rt.assert_min_arl_loops(&eng.cfg, loop_caches.len());

    // 3. Exit Pyramid [G4-5]: De-ICE 2 (句->語) -> De-ICE 1 (語->バイト) -> T=2 L2 因果 Micro-Refine
    let final_wb = rt.final_causal_whiteboard(&tape, &loop_caches);
    let (loss, deice_cache) = de_ice_pyramid_forward(
        &eng.de_ice,
        &rt.committed_y,
        DeIceWbSource::CausalTape(final_wb),
        &tape,
        false,
        sync_loss,
        loss_weight,
    );
    prof.mark_deice_fwd();

    // 4. Backward: De-ICE -> Recurrent Trunk (R-1 ..= 0) -> ICENet 2 -> ICENet 1
    let (d_committed_y, d_word_h, d_b2_toll) = eng
        .de_ice
        .backward_train(DeIceWbSource::CausalTape(final_wb), &deice_cache);
    drop(deice_cache); // Trunk 逆伝播の前にバイト粒度の De-ICE 活性化バッファを即座に解放
    prof.mark_deice_bwd();

    let d_z0 = rt.backward_trunk_loops(
        &mut eng.blocks,
        &mut eng.stage3,
        &tape,
        loop_caches,
        &d_committed_y,
        &mut prof,
    );
    eng.backward_ice_and_update_toll(
        &tape,
        d_z0,
        &d_word_h,
        &d_b2_toll,
        rt.mean_loop_depth(),
        loss_weight,
        &mut prof,
    );

    rt.into_metrics(loss, &tape)
}

// =============================================================================
// 1. Entry Pyramid [G4-0]: UTF-8 Byte [N_b, d1] -> Word [N_w, d2] -> Phrase [N_p, d3]
// =============================================================================

pub fn icenet_pyramid_forward(ice: &HierarchicalIceEncoder, seqs: &[&[u8]]) -> IceHierarchyTape {
    let batch = HierarchicalIceEncoder::pack_byte_batch(seqs);
    let nb = batch.raw_bytes.len();

    // --- Stage 1A: ICENet 1 (生 UTF-8 バイト列 -> 局所 Conv5 + SwiGLU -> 単語境界 DP) ---
    let byte_emb = embed_dev_i32_fwd(
        &ice.byte_emb_table,
        &batch.raw_byte_ids_dev,
        &batch.raw_bytes,
        nb,
        ice.d1,
    );
    let mut h_byte = clone_buf_d2d(&byte_emb);
    let mut ice1_conv_in = Vec::with_capacity(ice.ice1_layers.len());
    let mut ice1_ffn_in = Vec::with_capacity(ice.ice1_layers.len());
    let mut ice1_ab = Vec::with_capacity(ice.ice1_layers.len());

    for lyr in &ice.ice1_layers {
        let x_in = clone_buf_d2d(&h_byte);
        let h_mid = seg_conv5_opt_fwd(
            &x_in,
            &lyr.conv_w,
            &lyr.conv_scale,
            Some(&batch.byte_seq_ids_dev),
            &batch.seq_byte_offs,
            nb,
            ice.d1,
        );
        let h_norm = backend::rmsnorm(&h_mid, &lyr.rms_w, nb, ice.d1, 1e-5);
        let ab = backend::linear(&h_norm, &lyr.w_up, nb, ice.d1, 2 * lyr.inter);
        let act = backend::swiglu(&ab, nb, lyr.inter);
        let ffn_out = backend::linear(&act, &lyr.w_down, nb, lyr.inter, ice.d1);
        h_byte = backend::axpy(&h_mid, &ffn_out, 1.0); // h_mid + SwiGLU(RMSNorm(h_mid))
        ice1_conv_in.push(x_in);
        ice1_ffn_in.push(h_mid);
        ice1_ab.push(ab);
    }

    // 単語境界スコア [N_b, 1] -> UTF-8 コードポイント整合単語区間 [N_w] -> [mean, gated_end] 2*d1 -> d2
    let b1_logits = backend::linear(&h_byte, &ice.w_bound1, nb, ice.d1, 1);
    let words = ice.segment_words_from_logits(&batch, &b1_logits);
    let nw = words.word_spans.len();
    let word_pooled = word_pool2_gated_dev_fwd(
        &h_byte,
        &b1_logits,
        &words.w_starts_dev,
        &words.w_lens_dev,
        &words.w_starts,
        &words.w_lens,
        ice.d1,
    );
    let mut h_word = backend::linear(&word_pooled, &ice.w_proj_1to2, nw, 2 * ice.d1, ice.d2);

    // --- Stage 1B: ICENet 2 (単語列 -> 局所 Conv5 + SwiGLU -> 句境界 DP -> 句ファイバ z^{(0)}) ---
    let mut ice2_conv_in = Vec::with_capacity(ice.ice2_layers.len());
    let mut ice2_ffn_in = Vec::with_capacity(ice.ice2_layers.len());
    let mut ice2_ab = Vec::with_capacity(ice.ice2_layers.len());

    for lyr in &ice.ice2_layers {
        let x_in = clone_buf_d2d(&h_word);
        let h_mid = seg_conv5_opt_fwd(
            &x_in,
            &lyr.conv_w,
            &lyr.conv_scale,
            Some(&words.word_seq_ids_dev),
            &words.seq_word_offs,
            nw,
            ice.d2,
        );
        let h_norm = backend::rmsnorm(&h_mid, &lyr.rms_w, nw, ice.d2, 1e-5);
        let ab = backend::linear(&h_norm, &lyr.w_up, nw, ice.d2, 2 * lyr.inter);
        let act = backend::swiglu(&ab, nw, lyr.inter);
        let ffn_out = backend::linear(&act, &lyr.w_down, nw, lyr.inter, ice.d2);
        h_word = backend::axpy(&h_mid, &ffn_out, 1.0);
        ice2_conv_in.push(x_in);
        ice2_ffn_in.push(h_mid);
        ice2_ab.push(ab);
    }

    // 句境界スコア [N_w, 1] -> 1..=M_w(=5) 語スロット詰め [N_p, M_w * d2] -> 初期句ベクトル z^{(0)} [N_p, d3]
    let b2_logits = backend::linear(&h_word, &ice.w_bound2, nw, ice.d2, 1);
    let phrases = ice.segment_phrases_from_logits(&batch, &words, &b2_logits);
    let np = phrases.phrase_spans.len();
    let mw = ice.max_words_per_phrase;
    let phrase_slots = phrase_slot_pack_gated_dev_fwd(
        &h_word,
        &b2_logits,
        &phrases.p_starts_dev,
        &phrases.p_lens_dev,
        &phrases.p_starts,
        &phrases.p_lens,
        mw,
        ice.d2,
    );
    let phrase_z0 = backend::linear(&phrase_slots, &ice.w_proj_2to3, np, mw * ice.d2, ice.d3);

    HierarchicalIceEncoder::assemble_tape(
        batch,
        words,
        phrases,
        byte_emb,
        ice1_conv_in,
        ice1_ffn_in,
        ice1_ab,
        h_byte,
        b1_logits,
        word_pooled,
        ice2_conv_in,
        ice2_ffn_in,
        ice2_ab,
        h_word,
        b2_logits,
        phrase_slots,
        phrase_z0,
    )
}

// =============================================================================
// 2A. Trunk Stage 1 [G4-1, G4-7]: GOPA Spin(4) + 128KiB O(1) Gated-Delta Whiteboard S
// =============================================================================

pub fn trunk_stage1_loop0_forward(
    s1: &TrunkStage1GopaWhiteboard,
    z_in: &Buf,
    rows: usize,
    batch_spec: Option<&Stage1BatchSpec<'_>>,
    wb: &mut WhiteboardBank,
    compute_diag: bool,
) -> (Buf, Stage1Cache) {
    // 1. RMSNorm + K_hyp=4 仮説ソフトマックス分岐 + Spin(4) S^3 等長四元数回転
    let z_norm = backend::rmsnorm(z_in, &s1.rms_w, rows, s1.d3, 1e-5);
    let branch_logits = backend::linear(&z_norm, &s1.w_branch, rows, s1.d3, s1.k_hyp);
    let branch_probs = rowwise_softmax_fwd(&branch_logits, rows, s1.k_hyp);
    let z_rot = s1.gopa_spin4_fwd(&z_norm, &branch_probs, rows);
    let sigreg_loss = if compute_diag {
        compute_sigreg_loss(&z_rot, rows, s1.d3)
    } else {
        0.0
    };

    // 2. Q 射影 + KV 書込パスの局所 5 句因果畳み込み (1層 Induction Head 形成用) + (alpha, beta) ゲート
    let q = backend::linear(&z_rot, &s1.w_q, rows, s1.d3, s1.attn_dim);
    let single_offs = [0i32, rows as i32];
    let (kv_seq_ids, kv_offs, p_offs_host, l0_ids_saved) =
        if let Some(bs) = batch_spec.filter(|b| b.n_seqs > 1) {
            (
                Some(bs.active_seq_ids_dev),
                bs.seq_phrase_offs,
                bs.seq_phrase_offs.to_vec(),
                Some(clone_buf_d2d(bs.active_seq_ids_dev)),
            )
        } else {
            (None, &single_offs[..], single_offs.to_vec(), None)
        };
    let z_kv = seg_conv5_opt_fwd(
        &z_rot,
        &s1.kv_conv_w,
        &s1.kv_conv_scale,
        kv_seq_ids,
        kv_offs,
        rows,
        s1.d3,
    );
    let k = backend::linear(&z_kv, &s1.w_k, rows, s1.d3, s1.attn_dim);
    let v = backend::linear(&z_kv, &s1.w_v, rows, s1.d3, s1.attn_dim);
    let alpha = backend::sigmoid_bias(
        &backend::linear(&z_rot, &s1.w_alpha, rows, s1.d3, s1.n_heads),
        &s1.b_alpha,
        rows,
        s1.n_heads,
    );
    let beta = backend::sigmoid_bias(
        &backend::linear(&z_rot, &s1.w_beta, rows, s1.d3, s1.n_heads),
        &s1.b_beta,
        rows,
        s1.n_heads,
    );

    // 3. O(1) 128KiB Whiteboard S の WY32 チャンク並列 Gated-Delta 更新 + 直近 32 句 SWA32 加算
    let (mut mem_out, s_ckpts, u_tape, n_seqs, p_offs_d, c_offs_d) =
        s1.wy32_gated_delta_batched(&q, &k, &v, &alpha, &beta, batch_spec, wb, rows);
    let swa_seq_arg = batch_spec
        .filter(|b| b.n_seqs > 1)
        .map(|bs| (bs.active_seq_ids_dev, bs.active_seq_ids));
    swa32_varlen_fwd_into(
        &q,
        &k,
        &v,
        &s1.swa_log_tau,
        &s1.swa_alibi,
        Some(&s1.swa_scale),
        swa_seq_arg,
        &mut mem_out,
        rows,
        s1.n_heads,
        s1.head_dim,
        true,
    );

    // 4. 出力射影: z_out = z_in + 0.25 * z_rot + W_o @ mem_out
    let mem_proj = backend::linear(&mem_out, &s1.w_o, rows, s1.attn_dim, s1.d3);
    let z_out = backend::axpy(&backend::axpy(z_in, &z_rot, 0.25), &mem_proj, 1.0);

    (
        z_out,
        Stage1Cache {
            rows,
            n_seqs,
            loop_idx: 0,
            sigreg_loss,
            seq_phrase_offs_host: p_offs_host,
            seq_phrase_offs_dev: p_offs_d,
            seq_chunk_offs_dev: c_offs_d,
            loop0_seq_ids_dev: l0_ids_saved,
            active_seq_ids: Vec::new(),
            active_seq_ids_dev: None,
            z_in: clone_buf_d2d(z_in),
            z_norm,
            branch_probs,
            z_rot,
            q,
            k,
            v,
            alpha,
            beta,
            s_ckpts,
            u_tape,
            swa_log_tau_snap: clone_buf_d2d(&s1.swa_log_tau),
            swa_alibi_snap: clone_buf_d2d(&s1.swa_alibi),
            swa_scale_snap: clone_buf_d2d(&s1.swa_scale),
            query_phrase_ids: Vec::new(),
            query_phrase_ids_dev: None,
            wb_readonly_snap: None,
            mem_out,
        },
    )
}

/// Loop 1+ (`loop_idx >= 1`): 未来句の漏洩を防ぐため Loop 0 の因果テープから `S_p @ q` を読み出し専用で参照
pub fn trunk_stage1_loop_ge1_forward(
    s1: &TrunkStage1GopaWhiteboard,
    z_in: &Buf,
    rows: usize,
    loop_idx: usize,
    causal_tape: &CausalWhiteboardTape<'_>,
    active_indices: &[i32],
    active_indices_dev: &Buf,
) -> (Buf, Stage1Cache) {
    let z_norm = backend::rmsnorm(z_in, &s1.rms_w, rows, s1.d3, 1e-5);
    let branch_logits = backend::linear(&z_norm, &s1.w_branch, rows, s1.d3, s1.k_hyp);
    let branch_probs = rowwise_softmax_fwd(&branch_logits, rows, s1.k_hyp);
    let z_rot = s1.gopa_spin4_fwd(&z_norm, &branch_probs, rows);
    let q = backend::linear(&z_rot, &s1.w_q, rows, s1.d3, s1.attn_dim);

    let mem_out =
        causal_step_readout_fwd(causal_tape, &q, active_indices_dev, active_indices, rows);
    let mem_proj = backend::linear(&mem_out, &s1.w_o, rows, s1.attn_dim, s1.d3);
    let z_out = backend::axpy(&backend::axpy(z_in, &z_rot, 0.25), &mem_proj, 1.0);

    (
        z_out,
        Stage1Cache {
            rows,
            n_seqs: 1,
            loop_idx,
            sigreg_loss: 0.0,
            seq_phrase_offs_host: Vec::new(),
            seq_phrase_offs_dev: None,
            seq_chunk_offs_dev: None,
            loop0_seq_ids_dev: None,
            active_seq_ids: Vec::new(),
            active_seq_ids_dev: None,
            z_in: clone_buf_d2d(z_in),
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
            query_phrase_ids: active_indices.to_vec(),
            query_phrase_ids_dev: Some(clone_buf_d2d(active_indices_dev)),
            wb_readonly_snap: None,
            mem_out,
        },
    )
}

// =============================================================================
// 2B. Trunk Stage 2 [G4-2]: Single-Router Cooldown MES-MoE
// =============================================================================

pub fn trunk_stage2_moe_forward(
    s2: &mut TrunkStage2MesMoe,
    z_in: &Buf,
    mem_out: &Buf,
    used_history: &mut Buf,
    rows: usize,
    update_bias: bool,
) -> (Buf, Stage2Cache) {
    let h_norm = backend::rmsnorm(z_in, &s2.rms_w, rows, s2.d3, 1e-5);

    // 1. 常時稼働の共有推論エキスパート (Shared Reasoning Expert)
    let shared_ab = backend::linear(&h_norm, &s2.w_sh_up, rows, s2.d3, 2 * s2.inter);
    let shared_act = backend::swiglu(&shared_ab, rows, s2.inter);
    let shared_out = backend::linear(&shared_act, &s2.w_sh_down, rows, s2.inter, s2.d3);

    // 2. 単一ルータ (sigmoid + dynamic_bias - gamma * used_history) + Top-2 Grouped SwiGLU Experts
    let r_logits = backend::linear(&h_norm, &s2.w_router, rows, s2.d3, s2.n_routed);
    let (
        routed_out,
        top_ids_dev,
        sorted_pos_dev,
        host_offs,
        top_gates,
        raw_sigs,
        gu_packed,
        out_packed,
    ) = s2.route_cooldown_and_grouped_swiglu(
        &h_norm,
        &r_logits,
        used_history,
        &shared_out,
        rows,
        update_bias,
    );

    // 3. Whiteboard 文脈抑制ゲート: z_out = z_in + shared_out + sigmoid(W_supp @ mem_out + b_supp) * routed_out
    let supp_raw = backend::linear(mem_out, &s2.w_supp, rows, s2.attn_dim, s2.d3);
    let supp_gate = backend::sigmoid_bias(&supp_raw, &s2.b_supp, rows, s2.d3);
    let gated_routed = elemwise_mul_fwd(&supp_gate, &routed_out);
    let z_out = backend::axpy(&backend::axpy(z_in, &shared_out, 1.0), &gated_routed, 1.0);

    (
        z_out,
        Stage2Cache {
            rows,
            z_in: clone_buf_d2d(z_in),
            shared_ab,
            top_ids_dev,
            sorted_pos_dev,
            host_offs,
            top_gates,
            raw_sigs,
            gu_packed,
            out_packed,
            routed_out,
            supp_gate,
        },
    )
}

// =============================================================================
// 3. Exit Pyramid [G4-5]: De-ICE 2 (句->語) -> De-ICE 1 (語->バイト) -> T=2 L2 Micro-Refine
// =============================================================================

pub fn de_ice_pyramid_forward(
    de: &DeIcePyramidDecoder,
    committed_y: &Buf,
    wb_src: DeIceWbSource<'_>,
    tape: &IceHierarchyTape,
    save_logits: bool,
    sync_loss: bool,
    loss_weight: f32,
) -> (f32, DeIceTrainCache) {
    let (np, nw, nb) = (
        tape.phrase_spans.len(),
        tape.word_spans.len(),
        tape.raw_bytes.len(),
    );
    let w_wlen_scale = AUX_LEN_HEAD_SCALE * (np as f32) / (nb.max(1) as f32);
    let w_blen_scale = AUX_LEN_HEAD_SCALE * (nw as f32) / (nb.max(1) as f32);

    // --- Step 3A: Causal 1-Phrase Shift (<BOS> -> 句 0, committed_y[p-1] -> 句 p を予測) ---
    let predictor_y = de.build_causal_predictor_y_dev(
        committed_y,
        &tape.seq_phrase_offs_dev,
        &tape.seq_phrase_offs,
        np,
    );

    // --- Step 3B: De-ICE 2 Vector-Split (1句 [d3] -> 最大 M_w=5 語スロット [5, d2] へ展開) ---
    let y_norm = backend::rmsnorm(&predictor_y, &de.rms_y, np, de.d3, 1e-5);
    let p2w_slots = backend::linear(&y_norm, &de.w_split_p2w, np, de.d3, de.max_words * de.d2);
    let word_raw = slot_unpack_dev_fwd(
        &p2w_slots,
        &tape.p_starts_dev,
        &tape.p_lens_dev,
        np,
        nw,
        de.max_words,
        de.d2,
    );
    let wlen_logits = backend::linear(&y_norm, &de.w_p_len_head, np, de.d3, de.max_words);
    let d_wlen_scaled = len_head_ce_grad_dev(
        &wlen_logits,
        &tape.p_lens_dev,
        np,
        de.max_words,
        w_wlen_scale,
    );

    // 直前の確定単語ベクトル (ICENet 2 の word_h[w-1]) を Conv5 + RMSNorm + Linear で注入
    let prev_w_raw = de.build_causal_prev_word_h_dev(
        &tape.word_h,
        &tape.seq_word_offs_dev,
        &tape.seq_word_offs,
        nw,
    );
    let word_conv_ids = (tape.n_seqs > 1).then_some(&tape.word_seq_ids_dev);
    let prev_w_ctx = seg_conv5_opt_fwd(
        &prev_w_raw,
        &de.prev_w_conv_w,
        &de.prev_w_conv_scale,
        word_conv_ids,
        &tape.seq_word_offs,
        nw,
        de.d2,
    );
    let prev_w_norm = backend::rmsnorm(&prev_w_ctx, &de.rms_prev_w, nw, de.d2, 1e-5);
    let prev_w_inj = backend::linear(&prev_w_norm, &de.w_prev_w, nw, de.d2, de.d2);
    let word_ctx = backend::axpy(&word_raw, &prev_w_inj, 1.0);

    // 各単語から「直前の句 p-1 時点の 128KiB Whiteboard S_{p-1}」を直接クエリ読み出し
    let q_wb = backend::linear(&word_ctx, &de.w_wb_q, nw, de.d2, de.attn_dim);
    let (wb_mem, wb_snap, word_seq_ids, word_seq_ids_dev) = match wb_src {
        DeIceWbSource::CausalTape(ct) => (
            causal_step_readout_fwd(
                &ct,
                &q_wb,
                &tape.word_pred_phrase_ids_dev,
                &tape.word_pred_phrase_ids,
                nw,
            ),
            None,
            Vec::new(),
            Buf::zeros(0),
        ),
        DeIceWbSource::StaticBank(whiteboard) => {
            let seq_arg = (whiteboard.n_seqs > 1)
                .then_some((&tape.word_seq_ids_dev, tape.word_seq_ids.as_slice()));
            let mem = whiteboard_batched_readonly_lookup_fwd(whiteboard, &q_wb, seq_arg, nw);
            let mut wb_copy = WhiteboardBank::new_batched_zeros(
                whiteboard.n_seqs,
                whiteboard.n_heads,
                whiteboard.head_dim,
            );
            wb_copy
                .s_f32
                .copy_range_from(0, &whiteboard.s_f32, 0, whiteboard.s_f32.len());
            let ws_h = if whiteboard.n_seqs > 1 {
                tape.word_seq_ids.clone()
            } else {
                Vec::new()
            };
            let ws_d = if whiteboard.n_seqs > 1 {
                clone_buf_d2d(&tape.word_seq_ids_dev)
            } else {
                Buf::zeros(0)
            };
            (mem, Some(wb_copy), ws_h, ws_d)
        }
    };
    let word_mid = backend::axpy(
        &word_ctx,
        &backend::linear(&wb_mem, &de.w_wb_o, nw, de.attn_dim, de.d2),
        1.0,
    );

    // 単語レベルの近傍 32 語 Sliding-Window Cross-Attention (Q: word_mid, K/V: prev_w_norm) + SwiGLU Refiner
    let w_swa_q_in = backend::rmsnorm(&word_mid, &de.word_swa_rms, nw, de.d2, 1e-5);
    let wq = backend::linear(&w_swa_q_in, &de.w_word_q, nw, de.d2, de.d2);
    let wk = backend::linear(&prev_w_norm, &de.w_word_k, nw, de.d2, de.d2);
    let wv = backend::linear(&prev_w_norm, &de.w_word_v, nw, de.d2, de.d2);
    let word_swa_seq =
        (tape.n_seqs > 1).then_some((&tape.word_seq_ids_dev, tape.word_seq_ids.as_slice()));
    let mut w_swa_mem = Buf::zeros(nw * de.d2);
    swa32_varlen_fwd_into(
        &wq,
        &wk,
        &wv,
        &de.word_swa_log_tau,
        &de.word_swa_alibi,
        None,
        word_swa_seq,
        &mut w_swa_mem,
        nw,
        de.n_word_heads,
        de.word_head_dim,
        false,
    );
    let word_post_swa = backend::axpy(
        &word_mid,
        &backend::linear(&w_swa_mem, &de.w_word_o, nw, de.d2, de.d2),
        1.0,
    );

    let w_ref_n = backend::rmsnorm(&word_post_swa, &de.word_refine_rms, nw, de.d2, 1e-5);
    let w_ref_ab = backend::linear(&w_ref_n, &de.word_refine_up, nw, de.d2, 4 * de.d2);
    let w_ref_act = backend::swiglu(&w_ref_ab, nw, 2 * de.d2);
    let w_ref_delta = backend::linear(&w_ref_act, &de.word_refine_down, nw, 2 * de.d2, de.d2);
    let word_fused = backend::axpy(&word_post_swa, &w_ref_delta, 1.0);

    // --- Step 3C: De-ICE 1 Vector-Split (1単語 [d2] -> 最大 M_b=8 バイトスロット [8, d1] へ展開) ---
    let word_fused_norm = backend::rmsnorm(&word_fused, &de.rms_w, nw, de.d2, 1e-5);
    let w2b_slots = backend::linear(
        &word_fused_norm,
        &de.w_split_w2b,
        nw,
        de.d2,
        de.max_bytes * de.d1,
    );
    let slot_byte_h = slot_unpack_dev_fwd(
        &w2b_slots,
        &tape.w_starts_dev,
        &tape.w_lens_dev,
        nw,
        nb,
        de.max_bytes,
        de.d1,
    );
    let blen_logits = backend::linear(&word_fused_norm, &de.w_w_len_head, nw, de.d2, de.max_bytes);
    let d_blen_scaled = len_head_ce_grad_dev(
        &blen_logits,
        &tape.w_lens_dev,
        nw,
        de.max_bytes,
        w_blen_scale,
    );

    // --- Step 3D: 直前バイト埋め込み prev_byte_emb[b_{t-1}] + L2 常駐 T=2 因果 K=17 Micro-Refine ---
    let prev_emb = embed_dev_i32_fwd(&de.prev_byte_emb, &tape.prev_byte_ids_dev, &[], nb, de.d1);
    let mut byte_h = backend::axpy(&slot_byte_h, &prev_emb, 1.0);

    let mut refine_step_inputs = Vec::with_capacity(de.refine_steps * de.refine_layers.len());
    let byte_seq_arg =
        (tape.n_seqs > 1).then_some((&tape.byte_seq_ids_dev, tape.byte_seq_ids.as_slice()));

    for _t_step in 0..de.refine_steps {
        for lyr in &de.refine_layers {
            let x_in = clone_buf_d2d(&byte_h);
            let x_n = backend::rmsnorm(&x_in, &lyr.rms_w, nb, de.d1, 1e-5);
            let conv_y = causal_conv_seg_bf16_fwd(&x_n, &lyr.dw_conv, byte_seq_arg, nb, de.d1);
            let ab = backend::linear(&conv_y, &lyr.w_up, nb, de.d1, 4 * de.d1);
            let act = backend::swiglu(&ab, nb, 2 * de.d1);
            let delta = backend::linear(&act, &lyr.w_down, nb, 2 * de.d1, de.d1);
            byte_h = backend::axpy(&x_in, &delta, 1.0);
            refine_step_inputs.push(x_in);
        }
    }

    // --- Step 3E: 厳密な連鎖律バイト NLL: P(b_t | b_{<t}) ---
    let final_byte_norm = backend::rmsnorm(&byte_h, &de.rms_out, nb, de.d1, 1e-5);
    let byte_logits = backend::linear(&final_byte_norm, &de.w_byte_head, nb, de.d1, 256);
    let (loss_bytes, d_byte_logits, nll_per_byte_dev) = byte_ce_with_nll_dev(
        &byte_logits,
        &tape.raw_byte_ids_dev,
        &tape.raw_bytes,
        nb,
        sync_loss,
        loss_weight,
    );

    let (byte_seq_ids, byte_seq_ids_dev, word_seq_ids_all_dev) = if tape.n_seqs > 1 {
        (
            tape.byte_seq_ids.clone(),
            clone_buf_d2d(&tape.byte_seq_ids_dev),
            clone_buf_d2d(&tape.word_seq_ids_dev),
        )
    } else {
        (Vec::new(), Buf::zeros(0), Buf::zeros(0))
    };

    (
        loss_bytes,
        DeIceTrainCache {
            n_phrases: np,
            n_words: nw,
            n_bytes: nb,
            loss_weight,
            seq_phrase_offs: tape.seq_phrase_offs.clone(),
            seq_phrase_offs_dev: clone_buf_d2d(&tape.seq_phrase_offs_dev),
            seq_word_offs: tape.seq_word_offs.clone(),
            seq_word_offs_dev: clone_buf_d2d(&tape.seq_word_offs_dev),
            word_seq_ids_all_dev,
            p_starts_dev: clone_buf_d2d(&tape.p_starts_dev),
            p_lens_dev: clone_buf_d2d(&tape.p_lens_dev),
            w_starts_dev: clone_buf_d2d(&tape.w_starts_dev),
            w_lens_dev: clone_buf_d2d(&tape.w_lens_dev),
            prev_byte_ids_dev: clone_buf_d2d(&tape.prev_byte_ids_dev),
            byte_seq_ids,
            byte_seq_ids_dev,
            word_seq_ids,
            word_seq_ids_dev,
            word_pred_phrase_ids: tape.word_pred_phrase_ids.clone(),
            word_pred_phrase_ids_dev: clone_buf_d2d(&tape.word_pred_phrase_ids_dev),
            predictor_y,
            y_norm,
            wb_s_snapshot: wb_snap,
            prev_w_raw,
            word_ctx,
            q_wb,
            wb_mem,
            w_swa_mem,
            word_fused_norm,
            refine_step_inputs,
            final_byte_h: byte_h,
            final_byte_norm,
            d_byte_logits,
            nll_per_byte_dev,
            b2_logits_dev: clone_buf_d2d(&tape.b2_logits_dev),
            d_wlen_scaled,
            d_blen_scaled,
            byte_logits_saved: save_logits.then_some(byte_logits),
        },
    )
}
