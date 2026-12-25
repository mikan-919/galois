#[allow(unused_imports)]
use super::*;

// =============================================================================
// 8. True O(1)-Memory, Zero-PCIe GPU-Resident Streaming & Multi-Byte Speculative Engine
// =============================================================================

pub(crate) const AUX_ROUTE_PAD: usize = 264;
pub(crate) const B_PREFILL: usize = 2048;

pub(crate) struct LocalStreamState {
    pub(crate) w_attn_all: Buf, // [p_stride * dim] pre-concatenated `[qkv_w (3d); ks_w (nh); gate_w (nh); pad_to_8]`
    pub(crate) p_stride: usize,
    pub(crate) canon_ring: Buf, // [16 * dim] rollback-safe 16-slot ring indexed by `pos & 15`
    pub(crate) prev_qn_ring: Buf, // [16 * dim] rollback-safe 16-slot ring indexed by `pos & 15`
    pub(crate) k_ring: Buf,     // [ring_cap * dim] where `ring_cap = swa_window + 16`
    pub(crate) v_ring: Buf,     // [ring_cap * dim]
    pub(crate) ring_cap: usize,
}

impl LocalStreamState {
    pub(crate) fn new(b: &LocalBlock) -> Self {
        let d = b.dim;
        let nh = b.n_heads;
        let p_stride = ((3 * d + 2 * nh) + 7) & !7;
        let mut w_attn_all = Buf::zeros(p_stride * d);
        w_attn_all.copy_range_from(0, &b.qkv_w, 0, 3 * d * d);
        w_attn_all.copy_range_from(3 * d * d, &b.ks_w, 0, nh * d);
        w_attn_all.copy_range_from((3 * d + nh) * d, &b.gate_w, 0, nh * d);
        let ring_cap = b.swa_window.max(1) + 16;
        Self {
            w_attn_all,
            p_stride,
            canon_ring: Buf::zeros(16 * d),
            prev_qn_ring: Buf::zeros(16 * d),
            k_ring: Buf::zeros(ring_cap * d),
            v_ring: Buf::zeros(ring_cap * d),
            ring_cap,
        }
    }

    /// Runs `rows` causal steps starting at `start_pos` 100% on GPU:
    /// - `rows <= 16`: rollback-safe ring path (`ring_cap = win + 16`) for 1-byte & speculative decode (`spec_k <= 8`).
    /// - `rows > 16`: fully parallel multi-block prefill path across up to `B_PREFILL = 2048` rows in one sweep!
    pub(crate) fn step_rows(
        &mut self,
        b: &LocalBlock,
        eraw: &Buf,
        x_in: &Buf,
        start_pos: usize,
        rows: usize,
    ) -> Buf {
        let d = b.dim;
        let nh = b.n_heads;
        let hd = b.head_dim;
        let win = b.swa_window;

        let h1_buf = backend::rmsnorm(x_in, &b.norm1, rows, d, 1e-6);
        let proj_all = backend::linear(&h1_buf, &self.w_attn_all, rows, d, self.p_stride);

        let (c4, attn_comb) = if rows <= 16 {
            let (c4, q_rope, g_swa) = backend::flagship_local_fused_prep_ring(
                &h1_buf,
                &proj_all,
                &b.q_norm,
                &b.k_norm,
                &b.canon_w,
                &mut self.canon_ring,
                &mut self.prev_qn_ring,
                &mut self.k_ring,
                &mut self.v_ring,
                start_pos,
                rows,
                d,
                nh,
                hd,
                self.p_stride,
                self.ring_cap,
                1e-6,
            );
            let (ac, _) = backend::flagship_ring_sdpa_gated(
                &q_rope,
                &self.k_ring,
                &self.v_ring,
                Some(&g_swa),
                start_pos,
                rows,
                nh,
                hd,
                win,
                self.ring_cap,
                false,
            );
            (c4, ac)
        } else {
            let pcnt = start_pos.min(win.saturating_sub(1));
            let (c4, q_rope, ke, ve, g_swa) = backend::flagship_local_prefill_ring(
                &h1_buf,
                &proj_all,
                &b.q_norm,
                &b.k_norm,
                &b.canon_w,
                &mut self.canon_ring,
                &mut self.prev_qn_ring,
                &mut self.k_ring,
                &mut self.v_ring,
                start_pos,
                pcnt,
                rows,
                d,
                nh,
                hd,
                self.p_stride,
                self.ring_cap,
                1e-6,
            );
            let (ac, _) = backend::flagship_ring_sdpa_prefill(
                &q_rope,
                &ke,
                &ve,
                Some(&g_swa),
                pcnt,
                rows,
                nh,
                hd,
                win,
                false,
            );
            (c4, ac)
        };

        let attn_out = backend::linear(&attn_comb, &b.out_proj_w, rows, d, d);
        let (x1, h2) =
            backend::flagship_add3_rmsnorm(x_in, &attn_out, &c4, &b.norm2, rows, d, 1e-6);

        let u = backend::linear(&h2, &b.w1, rows, d, 2 * d);
        let a = backend::relu2(&u);
        let ffn_out = backend::linear(&a, &b.w2, rows, 2 * d, d);
        let e_proj = backend::linear(eraw, &b.engram_proj, rows, b.eg_in, d);
        backend::flagship_axpy_ctx_gate_add(&x1, &ffn_out, &h2, &e_proj, &b.engram_gate, rows, d)
    }
}

pub(crate) enum TrunkStreamLayer {
    Swa {
        k_ring: Buf,
        v_ring: Buf,
        ring_cap: usize,
        spin_stream: Option<(Buf, Buf)>,
    },
    PureSpinMesKv {
        swa_k_ring: Buf,
        swa_v_ring: Buf,
        swa_ring_cap: usize,
        bk: Buf,
        bv: Buf,
        bk16: Buf,
        bv16: Buf,
        bmass: Buf,
        butil: Buf,
        udelta: Buf,
        bpos_i32_bits: Buf,
        act_i32_bits: Buf,
        pend_k: Buf,
        pend_v: Buf,
        pend_beta: Buf,
        h_kv: usize,
        hd_kv: usize,
        cap_kv: usize,
        prev_q_ks: Buf,
        conv_buf: Buf,
        spin_state: Buf,
    },
    MesMoe {
        // Pre-concatenated 8-in-1 `[moe_stride, dt]` super-projection for cached BF16 Tensor Core GEMM
        w_moe_all: Buf,
        moe_stride: usize,
        // SWA(chunk_kv) sliding window over Pure-NoPE or Spin(4) KV on GPU
        swa_k_ring: Buf,
        swa_v_ring: Buf,
        swa_ring_cap: usize,
        // GPU-resident MES-KV bank & pending chunk buffers
        bk: Buf,
        bv: Buf,
        bk16: Buf,
        bv16: Buf,
        bmass: Buf,
        butil: Buf,
        udelta: Buf,
        bpos_i32_bits: Buf,
        act_i32_bits: Buf,
        pend_k: Buf,
        pend_v: Buf,
        pend_beta: Buf,
        h_kv: usize,
        hd_kv: usize,
        cap_kv: usize,
        // GPU-resident Pure DTPR-H state: prev_q1 [h_tpr * 16] and S [h_tpr * 4096]
        prev_q1: Buf,
        tpr_s: Buf,
        kv_spin_stream: Option<(Buf, Buf)>,
    },
}

impl TrunkStreamLayer {
    pub(crate) fn from_block(tb: &FlagshipTrunkBlock) -> Self {
        let d = tb.dim;
        let nh = tb.n_heads;
        let hd = d / nh;
        if !tb.is_moe {
            let ring_cap = tb.swa_win.max(1) + 4;
            let spin_stream = if tb.spin_conn.is_some() {
                Some((Buf::zeros(4 * d), Buf::zeros(nh * (hd / 4) * 16)))
            } else {
                None
            };
            TrunkStreamLayer::Swa {
                k_ring: Buf::zeros(ring_cap * d),
                v_ring: Buf::zeros(ring_cap * d),
                ring_cap,
                spin_stream,
            }
        } else if tb.mem_kind == 2 {
            let d_kv = d;
            let hd_kv = if d_kv >= 256 && d_kv % 64 == 0 {
                64
            } else {
                32
            };
            let h_kv = d_kv / hd_kv;
            let ckv = tb.chunk_kv.max(1);
            let swa_ring_cap = ckv + 4;
            let cap = tb.cap_kv.max(1);
            TrunkStreamLayer::PureSpinMesKv {
                swa_k_ring: Buf::zeros(swa_ring_cap * d_kv),
                swa_v_ring: Buf::zeros(swa_ring_cap * d_kv),
                swa_ring_cap,
                bk: Buf::zeros(h_kv * cap * hd_kv),
                bv: Buf::zeros(h_kv * cap * hd_kv),
                bk16: Buf::zeros(h_kv * cap * hd_kv),
                bv16: Buf::zeros(h_kv * cap * hd_kv),
                bmass: Buf::zeros(h_kv * cap),
                butil: Buf::zeros(h_kv * cap),
                udelta: Buf::zeros(h_kv * cap),
                bpos_i32_bits: Buf::zeros(h_kv * cap),
                act_i32_bits: Buf::zeros(h_kv),
                pend_k: Buf::zeros(h_kv * ckv * hd_kv),
                pend_v: Buf::zeros(h_kv * ckv * hd_kv),
                pend_beta: Buf::zeros(h_kv * ckv),
                h_kv,
                hd_kv,
                cap_kv: cap,
                prev_q_ks: Buf::zeros(d_kv),
                conv_buf: Buf::zeros(4 * d),
                spin_state: Buf::zeros(h_kv * (hd_kv / 4) * 16),
            }
        } else {
            let d_kv = d;
            let hd_kv = if d_kv >= 256 && d_kv % 64 == 0 {
                64
            } else {
                32
            };
            let h_kv = d_kv / hd_kv;
            let d_tpr = d / 2;
            let h_tpr = d_tpr / 16;
            let ckv = tb.chunk_kv.max(1);
            let swa_ring_cap = ckv + 4;
            let cap = tb.cap_kv.max(1);
            let raw_moe = 3 * d_kv + 3 * h_kv + 5 * d_tpr + 4 * h_tpr + 1;
            let moe_stride = (raw_moe + 7) & !7;
            let mut w_moe_all = Buf::zeros(moe_stride * d);
            let mut r_off = 0usize;
            for (w_opt, n_rows) in [
                (tb.kv_qkv.as_ref().unwrap(), 3 * d_kv),
                (tb.kv_beta.as_ref().unwrap(), h_kv),
                (tb.kv_gloc.as_ref().unwrap(), h_kv),
                (tb.kv_gglb.as_ref().unwrap(), h_kv),
                (tb.tpr_main.as_ref().unwrap(), 5 * d_tpr),
                (tb.tpr_gates.as_ref().unwrap(), 2 * h_tpr),
                (tb.tpr_qaks.as_ref().unwrap(), 2 * h_tpr),
                (tb.r_wfam.as_ref().unwrap(), 1),
            ] {
                w_moe_all.copy_range_from(r_off * d, w_opt, 0, n_rows * d);
                r_off += n_rows;
            }
            let kv_spin_stream = if tb.spin_conn.is_some() {
                Some((Buf::zeros(4 * d), Buf::zeros(h_kv * (hd_kv / 4) * 16)))
            } else {
                None
            };
            TrunkStreamLayer::MesMoe {
                w_moe_all,
                moe_stride,
                swa_k_ring: Buf::zeros(swa_ring_cap * d_kv),
                swa_v_ring: Buf::zeros(swa_ring_cap * d_kv),
                swa_ring_cap,
                bk: Buf::zeros(h_kv * cap * hd_kv),
                bv: Buf::zeros(h_kv * cap * hd_kv),
                bk16: Buf::zeros(h_kv * cap * hd_kv),
                bv16: Buf::zeros(h_kv * cap * hd_kv),
                bmass: Buf::zeros(h_kv * cap),
                butil: Buf::zeros(h_kv * cap),
                udelta: Buf::zeros(h_kv * cap),
                bpos_i32_bits: Buf::zeros(h_kv * cap),
                act_i32_bits: Buf::zeros(h_kv),
                pend_k: Buf::zeros(h_kv * ckv * hd_kv),
                pend_v: Buf::zeros(h_kv * ckv * hd_kv),
                pend_beta: Buf::zeros(h_kv * ckv),
                h_kv,
                hd_kv,
                cap_kv: cap,
                prev_q1: Buf::zeros(h_tpr * 16),
                tpr_s: Buf::zeros(h_tpr * 4096),
                kv_spin_stream,
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct OuterDraftSnap {
    pub(crate) dfa_state: u8,
    pub(crate) byte_hist: [Option<usize>; 5],
    pub(crate) prev_aux_logits: Option<[f32; 256]>,
    pub(crate) accum: f32,
    pub(crate) raw_chunk_bits: f32,
    pub(crate) run_len: usize,
    pub(crate) s_ema4: f32,
    pub(crate) cur_chunk_pos: usize,
    pub(crate) span_len: usize,
}

#[derive(Clone, Debug)]
pub struct MemoryDiagnosticSnapshot {
    pub chunk_boundaries: Vec<usize>,
    pub s2_boundaries: Vec<usize>,
    pub mid_utf8_splits: usize,
    /// Per MoE layer: active slot keys `[act_slots][hd_kv]` averaged/collected per head `(head, Vec<f32>)`
    pub mes_kv_active_keys: Vec<Vec<Vec<f32>>>,
    /// Per MoE layer: flattened `tpr_s` `[h_tpr * 4096]`
    pub tpr_states: Vec<Vec<f32>>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SpecDecodeStats {
    pub draft_proposed: usize,
    pub draft_accepted: usize,
    pub dec_batches: usize,
}

pub struct FlagshipStreamState {
    pub byte_steps: usize,
    pub s1_calls: usize,
    pub trunk_calls: usize,
    pub dfa_state: u8,
    pub(crate) byte_hist: [Option<usize>; 5], // t-1 .. t-5 for 4-head byte engram
    pub(crate) enc_state: LocalStreamState,
    pub(crate) dec_states: Vec<LocalStreamState>,
    pub(crate) mid_enc_states: Vec<TrunkStreamLayer>,
    pub(crate) trunk_states: Vec<TrunkStreamLayer>,
    pub(crate) mid_dec_states: Vec<TrunkStreamLayer>,

    // Fused `[w_aux (256 rows); w_route1 (4 rows)]` (`[260, d_local]`) for 1-GEMM + 1-KB D2H router evaluation
    pub(crate) w_aux_route: Buf,

    // Stage-1 Router & chunk pooling O(1) GPU-resident state
    pub(crate) prev_aux_logits: Option<[f32; 256]>,
    pub(crate) accum: f32,
    pub(crate) raw_chunk_bits: f32,
    pub(crate) run_len: usize,
    pub(crate) s_ema4: f32,
    pub(crate) cur_chunk_pos: usize,
    pub(crate) pending_pool_sum: Buf,
    pub(crate) pending_span_toks: Vec<usize>,
    pub(crate) c1_bar_state: Buf,
    pub(crate) cur_dechunk_slots: Buf, // [dechunk_slots * d_local] on GPU

    // Stage-2 Super-Chunk Router & pooling O(1) GPU-resident state (`cfg.d_mid > 0`)
    pub(crate) prev_z4_s2: [f32; 4],
    pub(crate) accum2: f32,
    pub(crate) run_len2: usize,
    pub(crate) s2_ema4: f32,
    pub(crate) cur_chunk2_pos: usize,
    pub(crate) pending_pool2_sum: Buf,
    pub(crate) pending_span2_pairs: Vec<(i32, i32)>,
    pub(crate) c2_bar_state: Buf,
    pub(crate) cur_dechunk2_slots: Buf, // [dechunk2_slots * d_mid] on GPU

    // Optional chunk boundary recorder (zero overhead when `record_boundaries == false`)
    pub record_boundaries: bool,
    pub recorded_boundaries: Vec<usize>,
    pub recorded_s2_boundaries: Vec<usize>,
    pub recorded_mid_utf8_splits: usize,
}

impl FlagshipStreamState {
    pub fn new(model: &FlagshipModel) -> Self {
        let dl = model.cfg.d_local;
        let ds1 = model.cfg.d_stage1();
        let dm = model.cfg.d_mid;
        let dt = model.cfg.d_trunk;
        let ks = model.cfg.dechunk_slots;
        let ks2 = model.cfg.dechunk2_slots.max(1);
        let enc_state = LocalStreamState::new(&model.enc_block);
        let dec_states = model.dec_blocks.iter().map(LocalStreamState::new).collect();
        let mid_enc_states = model
            .mid_enc_blocks
            .iter()
            .map(TrunkStreamLayer::from_block)
            .collect();
        let trunk_states = model
            .trunk_blocks
            .iter()
            .map(TrunkStreamLayer::from_block)
            .collect();
        let mid_dec_states = model
            .mid_dec_blocks
            .iter()
            .map(TrunkStreamLayer::from_block)
            .collect();

        let mut w_aux_route = Buf::zeros(AUX_ROUTE_PAD * dl);
        w_aux_route.copy_range_from(0, &model.w_aux, 0, 256 * dl);
        w_aux_route.copy_range_from(256 * dl, &model.w_route1, 0, 4 * dl);

        Self {
            byte_steps: 0,
            s1_calls: 0,
            trunk_calls: 0,
            dfa_state: 0,
            byte_hist: [None; 5],
            enc_state,
            dec_states,
            mid_enc_states,
            trunk_states,
            mid_dec_states,
            w_aux_route,
            prev_aux_logits: None,
            accum: 0.0,
            raw_chunk_bits: 0.0,
            run_len: 0,
            s_ema4: 3.0,
            cur_chunk_pos: 0,
            pending_pool_sum: Buf::zeros(dl),
            pending_span_toks: Vec::with_capacity(MAX_S1_CHUNK),
            c1_bar_state: Buf::zeros(ds1),
            cur_dechunk_slots: Buf::zeros(ks * dl),
            prev_z4_s2: [0.0; 4],
            accum2: 0.0,
            run_len2: 0,
            s2_ema4: 2.0,
            cur_chunk2_pos: 0,
            pending_pool2_sum: Buf::zeros(dm.max(1)),
            pending_span2_pairs: Vec::with_capacity(MAX_S2_CHUNK),
            c2_bar_state: Buf::zeros(if dm > 0 { dt } else { 1 }),
            cur_dechunk2_slots: Buf::zeros(if dm > 0 { ks2 * dm } else { 1 }),
            record_boundaries: false,
            recorded_boundaries: Vec::new(),
            recorded_s2_boundaries: Vec::new(),
            recorded_mid_utf8_splits: 0,
        }
    }

    pub(crate) fn snap_outer_scalars(&self) -> OuterDraftSnap {
        OuterDraftSnap {
            dfa_state: self.dfa_state,
            byte_hist: self.byte_hist,
            prev_aux_logits: self.prev_aux_logits,
            accum: self.accum,
            raw_chunk_bits: self.raw_chunk_bits,
            run_len: self.run_len,
            s_ema4: self.s_ema4,
            cur_chunk_pos: self.cur_chunk_pos,
            span_len: self.pending_span_toks.len(),
        }
    }

    pub(crate) fn restore_outer_scalars(
        &mut self,
        s: &OuterDraftSnap,
        pool_backup: &Buf,
        new_byte_steps: usize,
    ) {
        self.byte_steps = new_byte_steps;
        self.dfa_state = s.dfa_state;
        self.byte_hist = s.byte_hist;
        self.prev_aux_logits = s.prev_aux_logits;
        self.accum = s.accum;
        self.raw_chunk_bits = s.raw_chunk_bits;
        self.run_len = s.run_len;
        self.s_ema4 = s.s_ema4;
        self.cur_chunk_pos = s.cur_chunk_pos;
        self.pending_span_toks.truncate(s.span_len);
        let dl = self.pending_pool_sum.len();
        self.pending_pool_sum.copy_range_from(0, pool_backup, 0, dl);
    }

    /// Runs Stage-A of 1 byte (`tok_emb` + `engram4` + `enc_block` + `aux/router` check) at `byte_pos`.
    /// Does NOT mutate `pending_pool_sum` or `Trunk` yet so speculative drafting can halt cleanly if `want_fire == true`!
    pub(crate) fn step_enc_and_router(
        &mut self,
        model: &FlagshipModel,
        tok: usize,
        byte_pos: usize,
    ) -> (Buf, Buf, bool, f32) {
        let dl = model.cfg.d_local;
        let eg_hd = model.cfg.engram_hd;

        let x0 = backend::embed_lookup(&model.tok_emb, &[tok], dl);
        let mask_eg = (model.cfg.engram_slots - 1) as u64;
        let eg_idx4 = hash_byte_engram_step(
            tok,
            self.byte_hist[0],
            self.byte_hist[1],
            self.byte_hist[2],
            self.byte_hist[3],
            self.byte_hist[4],
            mask_eg,
        );
        self.byte_hist[4] = self.byte_hist[3];
        self.byte_hist[3] = self.byte_hist[2];
        self.byte_hist[2] = self.byte_hist[1];
        self.byte_hist[1] = self.byte_hist[0];
        self.byte_hist[0] = Some(tok);

        let eraw = backend::engram4_gather(&model.engram_tables, &eg_idx4, 1, eg_hd);
        let x_enc = self
            .enc_state
            .step_rows(&model.enc_block, &eraw, &x0, byte_pos, 1);

        let s_nats = if let Some(ref prev_lg) = self.prev_aux_logits {
            let mut mx = f32::NEG_INFINITY;
            for &v in prev_lg {
                if v > mx {
                    mx = v;
                }
            }
            let mut sum_e = 0.0f32;
            for &v in prev_lg {
                sum_e += (v - mx).exp();
            }
            let tgt = tok & 0xFF;
            (-(prev_lg[tgt] - mx - (sum_e + 1e-12).ln())).clamp(0.0, 8.0)
        } else {
            0.0
        };

        let h_aux = backend::rmsnorm(&x_enc, &model.aux_norm, 1, dl, 1e-6);
        let aux_and_p4 = backend::linear(&h_aux, &self.w_aux_route, 1, dl, AUX_ROUTE_PAD).to_vec();
        let mut next_aux = [0.0f32; 256];
        next_aux.copy_from_slice(&aux_and_p4[..256]);
        self.prev_aux_logits = Some(next_aux);

        self.run_len += 1;
        self.dfa_state = UTF8_DFA_257.step_stream(self.dfa_state, tok);
        let char_ready = self.dfa_state == 0;
        let s_bits_cur = if byte_pos == 0 { 0.0 } else { s_nats / LN2_F32 };
        self.raw_chunk_bits += s_bits_cur;
        if byte_pos > 0 {
            self.s_ema4 = 0.75 * self.s_ema4 + 0.25 * s_bits_cur;
        }

        let h1_bits = model.cfg.h1_bits;
        let (want_fire, p_raw) = if !model.cfg.use_toll {
            let s_b = if byte_pos == 0 { h1_bits } else { s_bits_cur };
            self.accum += s_b;
            let p = 1.0 / (1.0 + (-(self.accum - h1_bits) / 0.8).exp());
            let fire = (byte_pos == 0)
                || (char_ready && self.accum >= h1_bits)
                || (char_ready && self.run_len >= MAX_S1_CHUNK - 3)
                || (self.run_len >= MAX_S1_CHUNK);
            (fire, p)
        } else if byte_pos == 0 {
            (true, 1.0)
        } else {
            let p4 = &aux_and_p4[256..260];
            let (_, _, u_t) =
                model
                    .mlp1
                    .eval(p4, s_bits_cur, self.s_ema4, (self.run_len as f32) * 0.0625);
            self.accum += u_t * s_bits_cur;
            let p = 1.0 / (1.0 + (-(self.accum - h1_bits) / 0.6).exp());
            let fire = (char_ready && self.accum >= h1_bits)
                || (char_ready && self.run_len >= MAX_S1_CHUNK - 3)
                || (self.run_len >= MAX_S1_CHUNK);
            (fire, p)
        };

        (eraw, x_enc, want_fire, p_raw)
    }

    pub(crate) fn execute_trunk_fire(
        &mut self,
        model: &FlagshipModel,
        x_enc: &Buf,
        tok: usize,
        byte_pos: usize,
        p_raw: f32,
    ) {
        let dl = model.cfg.d_local;
        let ds1 = model.cfg.d_stage1();
        let dt = model.cfg.d_trunk;
        let ks = model.cfg.dechunk_slots;

        if self.record_boundaries {
            self.recorded_boundaries.push(byte_pos);
            if self.dfa_state != 0 && byte_pos > 0 {
                self.recorded_mid_utf8_splits += 1;
            }
        }

        let m1_idx = self.s1_calls;
        let p1_eff = if m1_idx == 0 {
            1.0
        } else {
            p_raw.clamp(0.05, 0.995)
        };
        let ev_bits = if m1_idx == 0 {
            0.0
        } else {
            self.raw_chunk_bits
        };

        let zero_pool;
        let pool_ref = if m1_idx == 0 {
            zero_pool = Buf::zeros(dl);
            &zero_pool
        } else {
            &self.pending_pool_sum
        };
        self.pending_span_toks.push(tok);
        let (sh0, sh1) = hash_span_2head(&self.pending_span_toks, model.cfg.span_slots);

        let c1_pool_norm = backend::rmsnorm(pool_ref, &model.pool_norm, 1, dl, 1e-6);
        let c1_byte = backend::vec_scale_add_fwd(x_enc, &c1_pool_norm, &model.pool_scale, 1, dl);
        let c1_up = backend::linear(&c1_byte, &model.w_up, 1, dl, ds1);

        let s0 = backend::gather_rows(&model.span_tables[0], &[sh0], model.cfg.span_hd);
        let s1 = backend::gather_rows(&model.span_tables[1], &[sh1], model.cfg.span_hd);
        let s_raw = backend::concat_halves(&s0, &s1, 1, model.cfg.span_hd);
        let s_proj = backend::linear(&s_raw, &model.w_span_proj, 1, 2 * model.cfg.span_hd, ds1);
        let c1_in = backend::ctx_gate_add_fwd(&c1_up, &c1_up, &s_proj, &model.span_gate, 1, ds1);

        let c1_out = if !model.cfg.is_multiscale() {
            let mut c_cur = c1_in;
            for (l_idx, tb) in model.trunk_blocks.iter().enumerate() {
                c_cur = Self::step_trunk_layer(&mut self.trunk_states[l_idx], tb, &c_cur, m1_idx);
            }
            self.trunk_calls += 1;
            c_cur
        } else {
            let dm = model.cfg.d_mid;
            let ks2 = model.cfg.dechunk2_slots.max(1);
            let mut c1_enc = c1_in;
            for (l_idx, mb) in model.mid_enc_blocks.iter().enumerate() {
                c1_enc =
                    Self::step_trunk_layer(&mut self.mid_enc_states[l_idx], mb, &c1_enc, m1_idx);
            }

            let p8_vec = if model.cfg.use_toll {
                let hr2 =
                    backend::rmsnorm(&c1_enc, model.route2_norm.as_ref().unwrap(), 1, dm, 1e-6);
                Some(backend::linear(&hr2, model.w_route2.as_ref().unwrap(), 1, dm, 8).to_vec())
            } else {
                None
            };
            let (want_fire2, p2_raw, _, _) = model.eval_router2_step(
                m1_idx,
                ev_bits,
                p8_vec.as_deref(),
                &mut self.prev_z4_s2,
                &mut self.accum2,
                &mut self.run_len2,
                &mut self.s2_ema4,
            );

            if want_fire2 {
                if self.record_boundaries {
                    self.recorded_s2_boundaries.push(byte_pos);
                }
                let m2_idx = self.trunk_calls;
                let p2_eff = if m2_idx == 0 {
                    1.0
                } else {
                    p2_raw.clamp(0.05, 0.995)
                };
                let zero_dm;
                let pool2_ref = if m2_idx == 0 {
                    zero_dm = Buf::zeros(dm);
                    &zero_dm
                } else {
                    &self.pending_pool2_sum
                };
                self.pending_span2_pairs.push((sh0, sh1));
                let (sh2_0, sh2_1) =
                    hash_super_span_2head(&self.pending_span2_pairs, model.cfg.span_slots);

                let c2_pool_norm =
                    backend::rmsnorm(pool2_ref, model.pool2_norm.as_ref().unwrap(), 1, dm, 1e-6);
                let c2_mid = backend::vec_scale_add_fwd(
                    &c1_enc,
                    &c2_pool_norm,
                    model.pool2_scale.as_ref().unwrap(),
                    1,
                    dm,
                );
                let c2_up = backend::linear(&c2_mid, model.w_up2.as_ref().unwrap(), 1, dm, dt);

                let sp2_0 =
                    backend::gather_rows(&model.span2_tables[0], &[sh2_0], model.cfg.span_hd);
                let sp2_1 =
                    backend::gather_rows(&model.span2_tables[1], &[sh2_1], model.cfg.span_hd);
                let sp2_raw = backend::concat_halves(&sp2_0, &sp2_1, 1, model.cfg.span_hd);
                let sp2_proj = backend::linear(
                    &sp2_raw,
                    model.w_span2_proj.as_ref().unwrap(),
                    1,
                    2 * model.cfg.span_hd,
                    dt,
                );
                let mut c2_cur = backend::ctx_gate_add_fwd(
                    &c2_up,
                    &c2_up,
                    &sp2_proj,
                    model.span2_gate.as_ref().unwrap(),
                    1,
                    dt,
                );

                for (l_idx, tb) in model.trunk_blocks.iter().enumerate() {
                    c2_cur =
                        Self::step_trunk_layer(&mut self.trunk_states[l_idx], tb, &c2_cur, m2_idx);
                }

                backend::flagship_axpby_inplace(
                    &mut self.c2_bar_state,
                    &c2_cur,
                    1.0 - p2_eff,
                    p2_eff,
                    dt,
                );
                self.cur_dechunk2_slots = backend::linear(
                    &self.c2_bar_state,
                    model.w_down2.as_ref().unwrap(),
                    1,
                    dt,
                    ks2 * dm,
                );

                self.trunk_calls += 1;
                self.accum2 = 0.0;
                self.run_len2 = 0;
                self.cur_chunk2_pos = 0;
                if m1_idx == 0 {
                    self.pending_pool2_sum.copy_range_from(0, &c1_enc, 0, dm);
                } else {
                    self.pending_pool2_sum.zero_fill();
                    self.pending_span2_pairs.clear();
                }
            } else {
                self.cur_chunk2_pos = (self.cur_chunk2_pos + 1).min(MAX_S2_CHUNK - 1);
                backend::flagship_axpby_inplace(&mut self.pending_pool2_sum, &c1_enc, 1.0, 1.0, dm);
                self.pending_span2_pairs.push((sh0, sh1));
            }

            let c2pos = [self.cur_chunk2_pos as i32];
            let mut c1_dec = backend::flagship_dechunk_pos_prep(
                &c1_enc,
                &self.cur_dechunk2_slots,
                model.coarse_scale2.as_ref().unwrap(),
                model.chunk2_pos_emb.as_ref().unwrap(),
                &c2pos,
                1,
                dm,
                ks2,
            );
            for (l_idx, mb) in model.mid_dec_blocks.iter().enumerate() {
                c1_dec =
                    Self::step_trunk_layer(&mut self.mid_dec_states[l_idx], mb, &c1_dec, m1_idx);
            }
            c1_dec
        };

        backend::flagship_axpby_inplace(&mut self.c1_bar_state, &c1_out, 1.0 - p1_eff, p1_eff, ds1);
        self.cur_dechunk_slots =
            backend::linear(&self.c1_bar_state, &model.w_down, 1, ds1, ks * dl);

        self.s1_calls += 1;
        self.accum = 0.0;
        self.raw_chunk_bits = 0.0;
        self.run_len = 0;
        self.cur_chunk_pos = 0;

        if byte_pos == 0 {
            self.pending_pool_sum.copy_range_from(0, x_enc, 0, dl);
        } else {
            self.pending_pool_sum.zero_fill();
            self.pending_span_toks.clear();
        }
    }

    pub(crate) fn execute_non_fire_pool(&mut self, x_enc: &Buf, tok: usize, dl: usize) {
        self.cur_chunk_pos = (self.cur_chunk_pos + 1).min(MAX_S1_CHUNK - 1);
        backend::flagship_axpby_inplace(&mut self.pending_pool_sum, x_enc, 1.0, 1.0, dl);
        self.pending_span_toks.push(tok);
    }

    /// Runs `dec_blocks` (`rows` causal steps starting at `start_pos`) and optionally projects logits (`all` rows or `last` row only).
    pub(crate) fn run_dec_batch(
        &mut self,
        model: &FlagshipModel,
        x_enc_batch: &Buf,
        eraw_batch: &Buf,
        chunk_positions: &[i32],
        start_pos: usize,
        rows: usize,
        logits_mode: u8, // 0 = none (prefill middle), 1 = last row only (prefill end), 2 = all rows (decode / speculative)
    ) -> Vec<f32> {
        let dl = model.cfg.d_local;
        let eg_in = 4 * model.cfg.engram_hd;
        let ks = model.cfg.dechunk_slots;

        let mut x_dec = backend::flagship_dechunk_pos_prep(
            x_enc_batch,
            &self.cur_dechunk_slots,
            &model.coarse_scale,
            &model.chunk_pos_emb,
            chunk_positions,
            rows,
            dl,
            ks,
        );
        for (d_idx, db) in model.dec_blocks.iter().enumerate() {
            x_dec = self.dec_states[d_idx].step_rows(db, eraw_batch, &x_dec, start_pos, rows);
        }

        match logits_mode {
            0 => Vec::new(),
            1 => {
                let last_x = if rows == 1 {
                    x_dec
                } else {
                    let mut b = Buf::uninit(dl);
                    b.copy_range_from(0, &x_dec, (rows - 1) * dl, dl);
                    b
                };
                let last_e = if rows == 1 {
                    let mut b = Buf::uninit(eg_in);
                    b.copy_range_from(0, eraw_batch, 0, eg_in);
                    b
                } else {
                    let mut b = Buf::uninit(eg_in);
                    b.copy_range_from(0, eraw_batch, (rows - 1) * eg_in, eg_in);
                    b
                };
                let out_e_proj = backend::linear(&last_e, &model.out_engram_proj, 1, eg_in, dl);
                let x_final = backend::ctx_gate_add_fwd(
                    &last_x,
                    &last_x,
                    &out_e_proj,
                    &model.out_engram_gate,
                    1,
                    dl,
                );
                let h_f = backend::rmsnorm(&x_final, &model.norm_f, 1, dl, 1e-6);
                backend::linear(&h_f, &model.lm_head, 1, dl, VOCAB_PAD).to_vec()
            }
            _ => {
                let out_e_proj =
                    backend::linear(eraw_batch, &model.out_engram_proj, rows, eg_in, dl);
                let x_final = backend::ctx_gate_add_fwd(
                    &x_dec,
                    &x_dec,
                    &out_e_proj,
                    &model.out_engram_gate,
                    rows,
                    dl,
                );
                let h_f = backend::rmsnorm(&x_final, &model.norm_f, rows, dl, 1e-6);
                backend::linear(&h_f, &model.lm_head, rows, dl, VOCAB_PAD).to_vec()
            }
        }
    }

    /// Processes strictly 1 input byte/token in O(1) memory and O(1) GPU-resident compute,
    /// returning `(logits_272, did_fire_trunk)`.
    pub fn step_byte(&mut self, model: &FlagshipModel, tok: usize) -> (Vec<f32>, bool) {
        let t = self.byte_steps;
        let dl = model.cfg.d_local;
        let (eraw, x_enc, want_fire, p_raw) = self.step_enc_and_router(model, tok, t);
        if want_fire {
            self.execute_trunk_fire(model, &x_enc, tok, t, p_raw);
        } else {
            self.execute_non_fire_pool(&x_enc, tok, dl);
        }
        let cpos = [self.cur_chunk_pos as i32];
        let logits = self.run_dec_batch(model, &x_enc, &eraw, &cpos, t, 1, 2);
        self.byte_steps += 1;
        (logits, want_fire)
    }
}
