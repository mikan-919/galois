#[allow(unused_imports)]
use super::*;

// =============================================================================
// Compressed BF16-Only kvmerge_unb Bank State (-60% VRAM vs FP32+BF16 double copy)
// =============================================================================
#[cfg(feature = "cuda")]
pub(crate) struct KvMergeBankState {
    pub(crate) stage_k: DevBuf<u16>,    // BF16 [n_heads, 256, head_dim]
    pub(crate) stage_v: DevBuf<u16>,    // BF16 [n_heads, 256, head_dim]
    pub(crate) bs: DevBuf<f32>,         // [n_heads, bank_cap]
    pub(crate) bp: DevBuf<i32>,         // [n_heads, bank_cap]
    pub(crate) cur_active: DevBuf<i32>, // [n_heads]
    pub(crate) bk16: DevBuf<u16>,       // BF16 [n_heads, bank_cap, head_dim]
    pub(crate) bv16: DevBuf<u16>,       // BF16 [n_heads, bank_cap, head_dim]
    pub(crate) log_bs: DevBuf<f32>,     // [n_heads, bank_cap]
    pub(crate) bn_inv: DevBuf<f32>,     // [n_heads, bank_cap]
}

#[cfg(feature = "cuda")]
impl KvMergeBankState {
    pub(crate) fn new(n_heads: usize, head_dim: usize, bank_cap: usize) -> Self {
        Self {
            stage_k: DevBuf::zeros(n_heads * 256 * head_dim),
            stage_v: DevBuf::zeros(n_heads * 256 * head_dim),
            bs: DevBuf::zeros(n_heads * bank_cap),
            bp: DevBuf::zeros(n_heads * bank_cap),
            cur_active: DevBuf::zeros(n_heads),
            bk16: DevBuf::zeros(n_heads * bank_cap * head_dim),
            bv16: DevBuf::zeros(n_heads * bank_cap * head_dim),
            log_bs: DevBuf::zeros(n_heads * bank_cap),
            bn_inv: DevBuf::zeros(n_heads * bank_cap),
        }
    }

    pub(crate) fn reset(&mut self) {
        self.bs.zero_fill();
        self.bp.zero_fill();
        self.cur_active.zero_fill();
        self.bk16.zero_fill();
        self.bv16.zero_fill();
        self.log_bs.zero_fill();
        self.bn_inv.zero_fill();
    }

    pub(crate) fn bytes(&self) -> usize {
        self.stage_k.bytes()
            + self.stage_v.bytes()
            + self.bs.bytes()
            + self.bp.bytes()
            + self.cur_active.bytes()
            + self.bk16.bytes()
            + self.bv16.bytes()
            + self.log_bs.bytes()
            + self.bn_inv.bytes()
    }
}

#[cfg(feature = "cuda")]
pub(crate) struct InferLayer {
    pub(crate) swa_only: bool,
    pub(crate) norm1: DevBuf<f32>,
    pub(crate) qkv_w: QuantWeight,
    pub(crate) q_norm: DevBuf<f32>,
    pub(crate) k_norm: DevBuf<f32>,
    pub(crate) v_res_alpha: DevBuf<f32>,
    pub(crate) gate_loc_w: QuantWeight,
    pub(crate) gate_glb_w: Option<QuantWeight>,
    pub(crate) out_proj_w: QuantWeight,
    pub(crate) norm2: DevBuf<f32>,
    pub(crate) w1: QuantWeight,
    pub(crate) w2: QuantWeight,

    pub(crate) swa_k: DevBuf<u16>,
    pub(crate) swa_v: DevBuf<u16>,
    pub(crate) bank: Option<KvMergeBankState>,
}

#[cfg(feature = "cuda")]
impl InferLayer {
    pub(crate) fn weight_bytes(&self) -> usize {
        self.norm1.bytes()
            + self.qkv_w.bytes()
            + self.q_norm.bytes()
            + self.k_norm.bytes()
            + self.v_res_alpha.bytes()
            + self.gate_loc_w.bytes()
            + self.gate_glb_w.as_ref().map_or(0, |w| w.bytes())
            + self.out_proj_w.bytes()
            + self.norm2.bytes()
            + self.w1.bytes()
            + self.w2.bytes()
    }

    pub(crate) fn cache_bytes(&self) -> usize {
        self.swa_k.bytes() + self.swa_v.bytes() + self.bank.as_ref().map_or(0, |b| b.bytes())
    }
}

#[cfg(feature = "cuda")]
pub struct KvMergeInferEngine {
    pub vocab_size: usize,
    pub dim: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub n_layers: usize,
    pub swa_prefix: usize,
    pub swa_win: usize,
    pub bank_cap: usize,
    pub d_ff: usize,
    pub rope_base: f32,
    pub tau: f32,
    pub step_ckpt: usize,
    pub pos: usize,
    pub use_cuda_graph: bool,

    pub(crate) tok_emb_bf16: DevBuf<u16>,
    pub(crate) lm_head: QuantWeight,
    pub(crate) norm_f: DevBuf<f32>,
    pub(crate) layers: Vec<InferLayer>,

    // Decode M=1 scratch (CUDA Graph bound)
    pub(crate) d_state: DevBuf<i32>,
    pub(crate) x: DevBuf<f32>,
    pub(crate) h1: DevBuf<f32>,
    pub(crate) qkv: DevBuf<f32>,
    pub(crate) v_first: DevBuf<f32>,
    pub(crate) q_rot: DevBuf<f32>,
    pub(crate) q_nope: DevBuf<f32>,
    pub(crate) gloc: DevBuf<f32>,
    pub(crate) gglb: DevBuf<f32>,
    pub(crate) attn_out: DevBuf<f32>,
    pub(crate) h2: DevBuf<f32>,
    pub(crate) u_ffn: DevBuf<f32>,
    pub(crate) logits: DevBuf<f32>,
    pub(crate) argmax_out: DevBuf<i32>,

    // Batched Prefill scratch (allocated lazily on first multi-token prompt)
    pub(crate) pf_tok_ids: DevBuf<i32>,
    pub(crate) pf_x: DevBuf<f32>,
    pub(crate) pf_h1: DevBuf<f32>,
    pub(crate) pf_qkv: DevBuf<f32>,
    pub(crate) pf_v_first: DevBuf<f32>,
    pub(crate) pf_q_rot: DevBuf<f32>,
    pub(crate) pf_q_nope: DevBuf<f32>,
    pub(crate) pf_gloc: DevBuf<f32>,
    pub(crate) pf_gglb: DevBuf<f32>,
    pub(crate) pf_attn_out: DevBuf<f32>,
    pub(crate) pf_h2: DevBuf<f32>,
    pub(crate) pf_u_ffn: DevBuf<f32>,

    pub(crate) graph_exec: *mut std::ffi::c_void,
}

#[cfg(feature = "cuda")]
impl Drop for KvMergeInferEngine {
    fn drop(&mut self) {
        if !self.graph_exec.is_null() {
            unsafe { ffi::galois_infer_graph_destroy(self.graph_exec) };
            self.graph_exec = std::ptr::null_mut();
        }
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn read_tensor_f32(f: &mut BufReader<File>) -> std::io::Result<Vec<f32>> {
    let mut len_b = [0u8; 8];
    f.read_exact(&mut len_b)?;
    let len = u64::from_le_bytes(len_b) as usize;
    let mut floats = vec![0.0f32; len];
    if len > 0 {
        let raw =
            unsafe { std::slice::from_raw_parts_mut(floats.as_mut_ptr() as *mut u8, len * 4) };
        f.read_exact(raw)?;
    }
    Ok(floats)
}

#[cfg(feature = "cuda")]
pub(crate) fn skip_tensors(f: &mut BufReader<File>, count: usize) -> std::io::Result<()> {
    let mut len_b = [0u8; 8];
    for _ in 0..count {
        f.read_exact(&mut len_b)?;
        let len = u64::from_le_bytes(len_b);
        if len > 0 {
            f.seek(SeekFrom::Current((len * 4) as i64))?;
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
impl KvMergeInferEngine {
    pub fn load_from_ckpt(
        path: &str,
        vocab_size: usize,
        dim: usize,
        n_heads: usize,
        n_layers: usize,
        swa_prefix: usize,
        swa_win: usize,
        bank_cap: usize,
        quant: QuantMode,
        use_cuda_graph: bool,
    ) -> std::io::Result<Self> {
        let t0 = Instant::now();
        let head_dim = dim / n_heads;
        assert_eq!(
            head_dim, 64,
            "Fast inference kernels require head_dim == 64 (got {})",
            head_dim
        );

        let file = File::open(path)?;
        let mut f = BufReader::with_capacity(16 * 1024 * 1024, file);

        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        assert_eq!(&magic, CKPT_MAGIC, "Invalid .ckpt magic header");

        let mut u64_b = [0u8; 8];
        f.read_exact(&mut u64_b)?;
        let step_ckpt = u64::from_le_bytes(u64_b) as usize;
        f.read_exact(&mut u64_b)?;

        let mut cnt_b = [0u8; 4];
        f.read_exact(&mut cnt_b)?;
        let tensor_cnt = u32::from_le_bytes(cnt_b) as usize;
        let expected_cnt = 12 + n_layers * 84;
        assert_eq!(
            tensor_cnt, expected_cnt,
            "Checkpoint tensor count {} != expected {} for {}L kvmerge_unb+relu2",
            tensor_cnt, expected_cnt, n_layers
        );

        let tok_emb_f32 = read_tensor_f32(&mut f)?;
        assert_eq!(
            tok_emb_f32.len(),
            vocab_size * dim,
            "tok_emb shape mismatch"
        );
        let tok_emb_bf16 = DevBuf::from_slice(&f32_slice_to_bf16(&tok_emb_f32));
        let head_quant = if quant == QuantMode::Int4 {
            QuantMode::Int8
        } else {
            quant
        };
        let lm_head = QuantWeight::from_f32(&tok_emb_f32, vocab_size, dim, head_quant);
        drop(tok_emb_f32);

        skip_tensors(&mut f, 2)?;
        let norm_f_f32 = read_tensor_f32(&mut f)?;
        assert_eq!(norm_f_f32.len(), dim);
        let norm_f = DevBuf::from_slice(&norm_f_f32);
        skip_tensors(&mut f, 8)?;

        let mut layers = Vec::with_capacity(n_layers);
        let mut d_ff_detected = 0usize;

        for l in 0..n_layers {
            let swa_only = l < swa_prefix;

            let norm1 = DevBuf::from_slice(&read_tensor_f32(&mut f)?);
            let qkv_f32 = read_tensor_f32(&mut f)?;
            let qkv_w = QuantWeight::from_f32(&qkv_f32, 3 * dim, dim, quant);
            drop(qkv_f32);

            let q_norm = DevBuf::from_slice(&read_tensor_f32(&mut f)?);
            let k_norm = DevBuf::from_slice(&read_tensor_f32(&mut f)?);
            let v_res_alpha = DevBuf::from_slice(&read_tensor_f32(&mut f)?);

            skip_tensors(&mut f, 3)?;

            let gloc_f32 = read_tensor_f32(&mut f)?;
            let gate_loc_w = QuantWeight::from_f32(&gloc_f32, n_heads, dim, head_quant);
            drop(gloc_f32);

            let gate_glb_w = if swa_only {
                skip_tensors(&mut f, 1)?;
                None
            } else {
                let gglb_f32 = read_tensor_f32(&mut f)?;
                Some(QuantWeight::from_f32(&gglb_f32, n_heads, dim, head_quant))
            };

            let out_f32 = read_tensor_f32(&mut f)?;
            let out_proj_w = QuantWeight::from_f32(&out_f32, dim, dim, quant);
            drop(out_f32);

            let norm2 = DevBuf::from_slice(&read_tensor_f32(&mut f)?);

            let w1_f32 = read_tensor_f32(&mut f)?;
            let d_ff = w1_f32.len() / dim;
            assert_eq!(w1_f32.len(), d_ff * dim);
            if l == 0 {
                d_ff_detected = d_ff;
            }
            let w1 = QuantWeight::from_f32(&w1_f32, d_ff, dim, quant);
            drop(w1_f32);

            let w2_f32 = read_tensor_f32(&mut f)?;
            assert_eq!(w2_f32.len(), dim * d_ff);
            let w2 = QuantWeight::from_f32(&w2_f32, dim, d_ff, quant);
            drop(w2_f32);

            skip_tensors(&mut f, 14 + 56)?;

            let swa_k = DevBuf::zeros(n_heads * swa_win * head_dim);
            let swa_v = DevBuf::zeros(n_heads * swa_win * head_dim);
            let bank = if swa_only {
                None
            } else {
                Some(KvMergeBankState::new(n_heads, head_dim, bank_cap))
            };

            layers.push(InferLayer {
                swa_only,
                norm1,
                qkv_w,
                q_norm,
                k_norm,
                v_res_alpha,
                gate_loc_w,
                gate_glb_w,
                out_proj_w,
                norm2,
                w1,
                w2,
                swa_k,
                swa_v,
                bank,
            });
        }

        let engine = Self {
            vocab_size,
            dim,
            n_heads,
            head_dim,
            n_layers,
            swa_prefix,
            swa_win,
            bank_cap,
            d_ff: d_ff_detected,
            rope_base: 10000.0,
            tau: 0.80,
            step_ckpt,
            pos: 0,
            use_cuda_graph,
            tok_emb_bf16,
            lm_head,
            norm_f,
            layers,
            d_state: DevBuf::zeros(2),
            x: DevBuf::zeros(dim),
            h1: DevBuf::zeros(dim),
            qkv: DevBuf::zeros(3 * dim),
            v_first: DevBuf::zeros(dim),
            q_rot: DevBuf::zeros(dim),
            q_nope: DevBuf::zeros(dim),
            gloc: DevBuf::zeros(n_heads),
            gglb: DevBuf::zeros(n_heads),
            attn_out: DevBuf::zeros(dim),
            h2: DevBuf::zeros(dim),
            u_ffn: DevBuf::zeros(d_ff_detected),
            logits: DevBuf::zeros(vocab_size),
            argmax_out: DevBuf::zeros(1),
            pf_tok_ids: DevBuf::zeros(0),
            pf_x: DevBuf::zeros(0),
            pf_h1: DevBuf::zeros(0),
            pf_qkv: DevBuf::zeros(0),
            pf_v_first: DevBuf::zeros(0),
            pf_q_rot: DevBuf::zeros(0),
            pf_q_nope: DevBuf::zeros(0),
            pf_gloc: DevBuf::zeros(0),
            pf_gglb: DevBuf::zeros(0),
            pf_attn_out: DevBuf::zeros(0),
            pf_h2: DevBuf::zeros(0),
            pf_u_ffn: DevBuf::zeros(0),
            graph_exec: std::ptr::null_mut(),
        };

        let w_mb = engine.total_weight_bytes() as f64 / (1024.0 * 1024.0);
        let c_mb = engine.total_cache_bytes() as f64 / (1024.0 * 1024.0);
        eprintln!(
            "[galois-infer] Loaded {} (step {}, {}L: {} SWA + {} kvmerge_unb, d={}, d_ff={}, quant={:?}, graph={}) in {:.2}s | Weights {:.1} MiB + Cache {:.1} MiB = {:.1} MiB VRAM",
            path, step_ckpt, n_layers, swa_prefix, n_layers.saturating_sub(swa_prefix),
            dim, d_ff_detected, quant, use_cuda_graph, t0.elapsed().as_secs_f64(), w_mb, c_mb, w_mb + c_mb
        );

        Ok(engine)
    }

    pub fn total_weight_bytes(&self) -> usize {
        self.tok_emb_bf16.bytes()
            + self.lm_head.bytes()
            + self.norm_f.bytes()
            + self.layers.iter().map(|l| l.weight_bytes()).sum::<usize>()
    }

    pub fn total_cache_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.cache_bytes()).sum::<usize>()
    }

    pub fn reset_cache(&mut self) {
        self.pos = 0;
        for l in &mut self.layers {
            l.swa_k.zero_fill();
            l.swa_v.zero_fill();
            if let Some(ref mut b) = l.bank {
                b.reset();
            }
        }
    }

    pub(crate) fn ensure_prefill_scratch(&mut self, max_m: usize) {
        if self.pf_tok_ids.len >= max_m {
            return;
        }
        let m = max_m.max(PREFILL_CHUNK);
        self.pf_tok_ids = DevBuf::zeros(m);
        self.pf_x = DevBuf::zeros(m * self.dim);
        self.pf_h1 = DevBuf::zeros(m * self.dim);
        self.pf_qkv = DevBuf::zeros(m * 3 * self.dim);
        self.pf_v_first = DevBuf::zeros(m * self.dim);
        self.pf_q_rot = DevBuf::zeros(m * self.dim);
        self.pf_q_nope = DevBuf::zeros(m * self.dim);
        self.pf_gloc = DevBuf::zeros(m * self.n_heads);
        self.pf_gglb = DevBuf::zeros(m * self.n_heads);
        self.pf_attn_out = DevBuf::zeros(m * self.dim);
        self.pf_h2 = DevBuf::zeros(m * self.dim);
        self.pf_u_ffn = DevBuf::zeros(m * self.d_ff);
    }

    pub(crate) fn flush_kvmerge_banks(&mut self, chunk_t_start: usize, c_len: usize) {
        let n_heads = self.n_heads as i32;
        let bank_cap = self.bank_cap as i32;
        unsafe {
            for layer in &mut self.layers {
                if let Some(ref mut bank) = layer.bank {
                    ffi::galois_infer_kvmerge_flush_chunk(
                        bank.stage_k.ptr,
                        bank.stage_v.ptr,
                        bank.bs.ptr,
                        bank.bp.ptr,
                        bank.cur_active.ptr,
                        bank.bk16.ptr,
                        bank.bv16.ptr,
                        bank.log_bs.ptr,
                        bank.bn_inv.ptr,
                        n_heads,
                        chunk_t_start as i32,
                        c_len as i32,
                        bank_cap,
                        self.tau,
                    );
                }
            }
        }
    }

    /// Batched Prefill for prompt tokens (processes chunks <= 64 without crossing 256-tok flush boundaries).
    /// Leaves logits for the final token in `self.logits` and argmax in `self.argmax_out`.
    pub fn forward_prefill(&mut self, tokens: &[usize]) {
        if tokens.is_empty() {
            return;
        }
        if tokens.len() == 1 {
            self.forward_token(tokens[0]);
            return;
        }

        self.ensure_prefill_scratch(PREFILL_CHUNK);
        let dim = self.dim as i32;
        let n_heads = self.n_heads as i32;
        let head_dim = self.head_dim as i32;
        let swa_win = self.swa_win as i32;
        let bank_cap = self.bank_cap as i32;

        let mut offset = 0usize;
        while offset < tokens.len() {
            let pos_start = self.pos;
            let until_boundary = 256 - (pos_start % 256);
            let m = (tokens.len() - offset)
                .min(PREFILL_CHUNK)
                .min(until_boundary);
            let is_last_chunk = offset + m == tokens.len();

            let host_ids: Vec<i32> = tokens[offset..offset + m]
                .iter()
                .map(|&t| t as i32)
                .collect();
            unsafe {
                ffi::galois_infer_h2d_async(
                    self.pf_tok_ids.ptr as *mut std::ffi::c_void,
                    host_ids.as_ptr() as *const std::ffi::c_void,
                    m * 4,
                );
                ffi::galois_infer_embed_bf16_batched(
                    self.tok_emb_bf16.ptr,
                    self.pf_tok_ids.ptr,
                    self.pf_x.ptr,
                    m as i32,
                    dim,
                );

                for (l_idx, layer) in self.layers.iter().enumerate() {
                    ffi::galois_infer_rmsnorm_batched(
                        self.pf_x.ptr,
                        layer.norm1.ptr,
                        self.pf_h1.ptr,
                        m as i32,
                        dim,
                        1e-6,
                    );

                    layer.qkv_w.gemm(self.pf_h1.ptr, self.pf_qkv.ptr, m, 0);
                    layer
                        .gate_loc_w
                        .gemm(self.pf_h1.ptr, self.pf_gloc.ptr, m, 0);
                    if let Some(ref gglb_w) = layer.gate_glb_w {
                        gglb_w.gemm(self.pf_h1.ptr, self.pf_gglb.ptr, m, 0);
                    }

                    let (q_nope_ptr, stage_k_ptr, stage_v_ptr) = if let Some(ref bank) = layer.bank
                    {
                        (self.pf_q_nope.ptr, bank.stage_k.ptr, bank.stage_v.ptr)
                    } else {
                        (
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                        )
                    };
                    ffi::galois_infer_qkv_prep_and_cache_batched(
                        self.pf_qkv.ptr,
                        layer.q_norm.ptr,
                        layer.k_norm.ptr,
                        layer.v_res_alpha.ptr,
                        self.pf_v_first.ptr,
                        self.pf_q_rot.ptr,
                        q_nope_ptr,
                        layer.swa_k.ptr,
                        layer.swa_v.ptr,
                        stage_k_ptr,
                        stage_v_ptr,
                        l_idx as i32,
                        if layer.swa_only { 1 } else { 0 },
                        pos_start as i32,
                        m as i32,
                        n_heads,
                        head_dim,
                        swa_win,
                        self.rope_base,
                    );

                    if let Some(ref bank) = layer.bank {
                        ffi::galois_infer_attn_prefill_batched(
                            self.pf_q_rot.ptr,
                            self.pf_q_nope.ptr,
                            layer.swa_k.ptr,
                            layer.swa_v.ptr,
                            bank.bk16.ptr,
                            bank.bv16.ptr,
                            bank.log_bs.ptr,
                            bank.bp.ptr,
                            bank.cur_active.ptr,
                            self.pf_gloc.ptr,
                            self.pf_gglb.ptr,
                            self.pf_attn_out.ptr,
                            0,
                            pos_start as i32,
                            m as i32,
                            n_heads,
                            swa_win,
                            bank_cap,
                        );
                    } else {
                        ffi::galois_infer_attn_prefill_batched(
                            self.pf_q_rot.ptr,
                            std::ptr::null(),
                            layer.swa_k.ptr,
                            layer.swa_v.ptr,
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            self.pf_gloc.ptr,
                            std::ptr::null(),
                            self.pf_attn_out.ptr,
                            1,
                            pos_start as i32,
                            m as i32,
                            n_heads,
                            swa_win,
                            bank_cap,
                        );
                    }

                    layer
                        .out_proj_w
                        .gemm(self.pf_attn_out.ptr, self.pf_x.ptr, m, 2);
                    ffi::galois_infer_rmsnorm_batched(
                        self.pf_x.ptr,
                        layer.norm2.ptr,
                        self.pf_h2.ptr,
                        m as i32,
                        dim,
                        1e-6,
                    );
                    layer.w1.gemm(self.pf_h2.ptr, self.pf_u_ffn.ptr, m, 1);
                    layer.w2.gemm(self.pf_u_ffn.ptr, self.pf_x.ptr, m, 2);
                }

                if is_last_chunk {
                    let last_x = self.pf_x.ptr.add((m - 1) * self.dim);
                    ffi::galois_infer_rmsnorm(last_x, self.norm_f.ptr, self.h1.ptr, dim, 1e-6);
                    self.lm_head.gemv(self.h1.ptr, self.logits.ptr, 0);
                    ffi::galois_infer_argmax(
                        self.logits.ptr,
                        self.argmax_out.ptr,
                        self.vocab_size as i32,
                    );
                }
            }

            self.pos += m;
            offset += m;
            if self.pos % 256 == 0 {
                self.flush_kvmerge_banks(self.pos - 256, 256);
            }
        }
    }

    pub(crate) fn emit_decode_kernels(&self) {
        let dim = self.dim as i32;
        let n_heads = self.n_heads as i32;
        let head_dim = self.head_dim as i32;
        let swa_win = self.swa_win as i32;
        let bank_cap = self.bank_cap as i32;

        unsafe {
            ffi::galois_infer_embed_bf16(self.tok_emb_bf16.ptr, self.d_state.ptr, self.x.ptr, dim);

            for (l_idx, layer) in self.layers.iter().enumerate() {
                ffi::galois_infer_rmsnorm(self.x.ptr, layer.norm1.ptr, self.h1.ptr, dim, 1e-6);

                layer.qkv_w.gemv(self.h1.ptr, self.qkv.ptr, 0);
                layer.gate_loc_w.gemv(self.h1.ptr, self.gloc.ptr, 0);
                if let Some(ref gglb_w) = layer.gate_glb_w {
                    gglb_w.gemv(self.h1.ptr, self.gglb.ptr, 0);
                }

                let (q_nope_ptr, stage_k_ptr, stage_v_ptr) = if let Some(ref bank) = layer.bank {
                    (self.q_nope.ptr, bank.stage_k.ptr, bank.stage_v.ptr)
                } else {
                    (
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                    )
                };
                ffi::galois_infer_qkv_prep_and_cache(
                    self.qkv.ptr,
                    layer.q_norm.ptr,
                    layer.k_norm.ptr,
                    layer.v_res_alpha.ptr,
                    self.d_state.ptr,
                    self.v_first.ptr,
                    self.q_rot.ptr,
                    q_nope_ptr,
                    layer.swa_k.ptr,
                    layer.swa_v.ptr,
                    stage_k_ptr,
                    stage_v_ptr,
                    l_idx as i32,
                    if layer.swa_only { 1 } else { 0 },
                    n_heads,
                    head_dim,
                    swa_win,
                    self.rope_base,
                );

                if let Some(ref bank) = layer.bank {
                    ffi::galois_infer_attn_decode(
                        self.q_rot.ptr,
                        self.q_nope.ptr,
                        layer.swa_k.ptr,
                        layer.swa_v.ptr,
                        bank.bk16.ptr,
                        bank.bv16.ptr,
                        bank.log_bs.ptr,
                        bank.bp.ptr,
                        bank.cur_active.ptr,
                        self.gloc.ptr,
                        self.gglb.ptr,
                        self.d_state.ptr,
                        self.attn_out.ptr,
                        0,
                        n_heads,
                        swa_win,
                        bank_cap,
                    );
                } else {
                    ffi::galois_infer_attn_decode(
                        self.q_rot.ptr,
                        std::ptr::null(),
                        layer.swa_k.ptr,
                        layer.swa_v.ptr,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        self.gloc.ptr,
                        std::ptr::null(),
                        self.d_state.ptr,
                        self.attn_out.ptr,
                        1,
                        n_heads,
                        swa_win,
                        bank_cap,
                    );
                }

                layer.out_proj_w.gemv(self.attn_out.ptr, self.x.ptr, 2);
                ffi::galois_infer_rmsnorm(self.x.ptr, layer.norm2.ptr, self.h2.ptr, dim, 1e-6);
                layer.w1.gemv(self.h2.ptr, self.u_ffn.ptr, 1);
                layer.w2.gemv(self.u_ffn.ptr, self.x.ptr, 2);
            }

            ffi::galois_infer_rmsnorm(self.x.ptr, self.norm_f.ptr, self.h1.ptr, dim, 1e-6);
            self.lm_head.gemv(self.h1.ptr, self.logits.ptr, 0);
            ffi::galois_infer_argmax(self.logits.ptr, self.argmax_out.ptr, self.vocab_size as i32);
        }
    }

    pub fn forward_token(&mut self, token_id: usize) {
        let host_state = [token_id as i32, self.pos as i32];
        unsafe {
            ffi::galois_infer_h2d_async(
                self.d_state.ptr as *mut std::ffi::c_void,
                host_state.as_ptr() as *const std::ffi::c_void,
                8,
            );
        }

        if self.use_cuda_graph {
            if self.graph_exec.is_null() {
                unsafe {
                    ffi::galois_infer_sync();
                    ffi::galois_infer_graph_begin_capture();
                }
                self.emit_decode_kernels();
                let exec = unsafe { ffi::galois_infer_graph_end_capture() };
                if !exec.is_null() {
                    self.graph_exec = exec;
                    unsafe { ffi::galois_infer_graph_launch(self.graph_exec) };
                } else {
                    self.use_cuda_graph = false;
                    self.emit_decode_kernels();
                }
            } else {
                unsafe { ffi::galois_infer_graph_launch(self.graph_exec) };
            }
        } else {
            self.emit_decode_kernels();
        }

        if (self.pos + 1) % 256 == 0 {
            self.flush_kvmerge_banks((self.pos + 1) - 256, 256);
        }

        self.pos += 1;
    }

    pub fn sample_from_logits(
        &mut self,
        temp: f32,
        top_k: usize,
        rep_penalty: f32,
        recent_toks: &[usize],
        rng: &mut Rng,
    ) -> usize {
        if temp <= 1e-4 && (rep_penalty - 1.0).abs() < 1e-4 {
            let idx = self.argmax_out.to_vec()[0];
            return idx.max(0) as usize;
        }
        let mut logits = self.logits.to_vec();
        if (rep_penalty - 1.0).abs() >= 1e-4 {
            let start = recent_toks.len().saturating_sub(64);
            for &t in &recent_toks[start..] {
                if t < logits.len() {
                    if logits[t] > 0.0 {
                        logits[t] /= rep_penalty;
                    } else {
                        logits[t] *= rep_penalty;
                    }
                }
            }
        }
        if temp <= 1e-4 {
            return logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap_or(0);
        }
        let mut pairs: Vec<(usize, f32)> = logits
            .into_iter()
            .enumerate()
            .map(|(i, z)| (i, z / temp))
            .collect();
        let k = top_k.min(pairs.len()).max(1);
        pairs.select_nth_unstable_by(k - 1, |a, b| b.1.partial_cmp(&a.1).unwrap());
        pairs.truncate(k);
        let mx = pairs
            .iter()
            .map(|&(_, s)| s)
            .fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = pairs.iter().map(|&(_, s)| (s - mx).exp()).collect();
        let sum: f32 = weights.iter().sum();
        let mut r = rng.uniform_f32() * sum;
        for (idx, &w) in weights.iter().enumerate() {
            r -= w;
            if r <= 0.0 {
                return pairs[idx].0;
            }
        }
        pairs[0].0
    }

    pub fn sync(&self) {
        unsafe { ffi::galois_infer_sync() };
    }
}
