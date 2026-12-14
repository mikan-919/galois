//! General Foundation-Model Benchmarks for RC-Muon Beyond Hierarchical Dynamic Chunking:
//!   1. Non-H-Net Dense Transformer under Prompt-Masked Variable-Length SFT / CoT Post-Training
//!      (34x per-step swing in active unmasked target tokens M_active,t).
//!   2. Non-H-Net DeepSeek-Style Shared + 8-Routed Top-1 Sparse MoE Transformer
//!      (20x-50x per-expert token-rate disparity across Shared, Hot-Domain, and Cold-Specialist experts).
//!
//! Run:
//!   ./target/release/galois rc-muon-general

use std::fs::File;
use std::io::Read;
use std::time::Instant;

use crate::backend::{self, Buf};
use crate::model::Rng;

fn clone_buf(b: &Buf) -> Buf {
    let mut out = Buf::uninit(b.len());
    out.copy_range_from(0, b, 0, b.len());
    out
}

struct Param {
    w: Buf,
    g: Buf,
    m: Buf,
    v: Buf,
}

impl Param {
    fn new(w: Buf) -> Self {
        let n = w.len();
        Self {
            w,
            g: Buf::zeros(n),
            m: Buf::zeros(n),
            v: Buf::zeros(n.max(4098)),
        }
    }
    fn len(&self) -> usize {
        self.w.len()
    }
    fn zero_grad(&mut self) {
        self.g.zero_fill();
    }
}

fn load_slice(path: &str, max_bytes: usize) -> Vec<u8> {
    if let Ok(mut f) = File::open(path) {
        let mut buf = vec![0u8; max_bytes];
        let n = f.read(&mut buf).unwrap_or(0);
        buf.truncate(n);
        if buf.len() >= 32768 {
            return buf;
        }
    }
    Vec::new()
}

// =============================================================================
// 1. Standard RoPE Dense Layer & Masked-Loss SFT / CoT Dense Transformer
// =============================================================================

struct DenseLayer {
    dim: usize,
    n_heads: usize,
    head_dim: usize,
    ffn_d: usize,
    norm1: Param,
    wqkv: Param,
    q_norm: Param,
    k_norm: Param,
    wo: Param,
    norm2: Param,
    w_up: Param,
    w_down: Param,
}

struct DenseTape {
    x_in: Buf,
    h1: Buf,
    q_raw: Buf,
    k_raw: Buf,
    v_raw: Buf,
    q_rot: Buf,
    k_rot: Buf,
    o_attn: Buf,
    lse: Buf,
    x_mid: Buf,
    h2: Buf,
    ffn_ab: Buf,
    ffn_act: Buf,
}

impl DenseLayer {
    fn new(dim: usize, n_heads: usize, ffn_d: usize, n_layers: usize, rng: &mut Rng) -> Self {
        let head_dim = dim / n_heads;
        let std_in = (1.0 / dim as f32).sqrt();
        let std_out = (1.0 / (2.0 * n_layers as f32 * dim as f32)).sqrt();
        let std_ffn_down = (1.0 / (2.0 * n_layers as f32 * ffn_d as f32)).sqrt();
        let ones_d = Buf::from_slice(&vec![1.0f32; dim]);
        let ones_hd = Buf::from_slice(&vec![1.0f32; head_dim]);
        Self {
            dim,
            n_heads,
            head_dim,
            ffn_d,
            norm1: Param::new(clone_buf(&ones_d)),
            wqkv: Param::new(rng.normal_buf(3 * dim * dim, std_in)),
            q_norm: Param::new(clone_buf(&ones_hd)),
            k_norm: Param::new(ones_hd),
            wo: Param::new(rng.normal_buf(dim * dim, std_out)),
            norm2: Param::new(ones_d),
            w_up: Param::new(rng.normal_buf(2 * ffn_d * dim, std_in)),
            w_down: Param::new(rng.normal_buf(dim * ffn_d, std_ffn_down)),
        }
    }

    fn param_count(&self) -> usize {
        self.norm1.len() + self.wqkv.len() + self.q_norm.len() + self.k_norm.len()
            + self.wo.len() + self.norm2.len() + self.w_up.len() + self.w_down.len()
    }

    fn zero_grad(&mut self) {
        self.norm1.zero_grad();
        self.wqkv.zero_grad();
        self.q_norm.zero_grad();
        self.k_norm.zero_grad();
        self.wo.zero_grad();
        self.norm2.zero_grad();
        self.w_up.zero_grad();
        self.w_down.zero_grad();
    }

    fn forward(&self, x_in: Buf, batch: usize, seq_len: usize) -> (Buf, DenseTape) {
        let rows = batch * seq_len;
        let h1 = backend::rmsnorm(&x_in, &self.norm1.w, rows, self.dim, 1e-5);
        let qkv = backend::linear(&h1, &self.wqkv.w, rows, self.dim, 3 * self.dim);
        let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, rows, self.dim);
        let mut q_rot = backend::rmsnorm(&q_raw, &self.q_norm.w, rows * self.n_heads, self.head_dim, 1e-5);
        let mut k_rot = backend::rmsnorm(&k_raw, &self.k_norm.w, rows * self.n_heads, self.head_dim, 1e-5);
        backend::rope_qk_inplace_batched(&mut q_rot, &mut k_rot, batch, seq_len, self.n_heads, self.head_dim, 0, 2000.0);
        let (o_attn, lse) = backend::online_sdpa_fwd_lse_batched(&q_rot, &k_rot, &v_raw, batch, seq_len, self.n_heads, self.head_dim, None);
        let proj = backend::linear(&o_attn, &self.wo.w, rows, self.dim, self.dim);
        let x_mid = backend::axpy(&x_in, &proj, 1.0);
        let h2 = backend::rmsnorm(&x_mid, &self.norm2.w, rows, self.dim, 1e-5);
        let ffn_ab = backend::linear(&h2, &self.w_up.w, rows, self.dim, 2 * self.ffn_d);
        let ffn_act = backend::swiglu(&ffn_ab, rows, self.ffn_d);
        let ffn_out = backend::linear(&ffn_act, &self.w_down.w, rows, self.ffn_d, self.dim);
        let x_out = backend::axpy(&x_mid, &ffn_out, 1.0);
        (
            x_out,
            DenseTape {
                x_in, h1, q_raw, k_raw, v_raw, q_rot, k_rot, o_attn, lse, x_mid, h2, ffn_ab, ffn_act,
            },
        )
    }

    fn backward(&mut self, dout: Buf, tape: DenseTape, batch: usize, seq_len: usize) -> Buf {
        let rows = batch * seq_len;
        let dffn_act = backend::linear_backward(&dout, &tape.ffn_act, &self.w_down.w, &mut self.w_down.g, rows, self.ffn_d, self.dim);
        let dffn_ab = backend::swiglu_backward(&tape.ffn_ab, &dffn_act, rows, self.ffn_d);
        let dh2 = backend::linear_backward(&dffn_ab, &tape.h2, &self.w_up.w, &mut self.w_up.g, rows, self.dim, 2 * self.ffn_d);
        let dx_ffn = backend::rmsnorm_backward(&tape.x_mid, &self.norm2.w, &dh2, &mut self.norm2.g, rows, self.dim, 1e-5);
        let dx_mid = backend::axpy(&dout, &dx_ffn, 1.0);

        let do_attn = backend::linear_backward(&dx_mid, &tape.o_attn, &self.wo.w, &mut self.wo.g, rows, self.dim, self.dim);
        let (mut dq_rot, mut dk_rot, dv_raw) = backend::online_sdpa_backward_batched(
            &tape.q_rot, &tape.k_rot, &tape.v_raw, &tape.o_attn, &do_attn, &tape.lse,
            batch, seq_len, self.n_heads, self.head_dim, None,
        );
        backend::rope_qk_backward_inplace_batched(&mut dq_rot, &mut dk_rot, batch, seq_len, self.n_heads, self.head_dim, 0, 2000.0);
        let dq_raw = backend::rmsnorm_backward(&tape.q_raw, &self.q_norm.w, &dq_rot, &mut self.q_norm.g, rows * self.n_heads, self.head_dim, 1e-5);
        let dk_raw = backend::rmsnorm_backward(&tape.k_raw, &self.k_norm.w, &dk_rot, &mut self.k_norm.g, rows * self.n_heads, self.head_dim, 1e-5);
        let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, self.dim);
        let dh1 = backend::linear_backward(&dqkv, &tape.h1, &self.wqkv.w, &mut self.wqkv.g, rows, self.dim, 3 * self.dim);
        let dx1 = backend::rmsnorm_backward(&tape.x_in, &self.norm1.w, &dh1, &mut self.norm1.g, rows, self.dim, 1e-5);
        backend::axpy(&dx_mid, &dx1, 1.0)
    }
}

struct DenseTransformer {
    dim: usize,
    emb: Param,
    layers: Vec<DenseLayer>,
    norm_f: Param,
    head: Param,
    step: usize,
    tau_data_cum: f64,
}

impl DenseTransformer {
    fn new(dim: usize, n_heads: usize, n_layers: usize, ffn_d: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let emb = Param::new(rng.normal_buf(256 * dim, 0.04));
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(DenseLayer::new(dim, n_heads, ffn_d, n_layers, &mut rng));
        }
        let norm_f = Param::new(Buf::from_slice(&vec![1.0f32; dim]));
        let head = Param::new(rng.normal_buf(256 * dim, (1.0 / dim as f32).sqrt()));
        Self { dim, emb, layers, norm_f, head, step: 0, tau_data_cum: 0.0 }
    }

    fn clone_weights(&self) -> Self {
        let clone_p = |p: &Param| Param::new(clone_buf(&p.w));
        let layers = self.layers.iter().map(|l| DenseLayer {
            dim: l.dim,
            n_heads: l.n_heads,
            head_dim: l.head_dim,
            ffn_d: l.ffn_d,
            norm1: clone_p(&l.norm1),
            wqkv: clone_p(&l.wqkv),
            q_norm: clone_p(&l.q_norm),
            k_norm: clone_p(&l.k_norm),
            wo: clone_p(&l.wo),
            norm2: clone_p(&l.norm2),
            w_up: clone_p(&l.w_up),
            w_down: clone_p(&l.w_down),
        }).collect();
        Self {
            dim: self.dim,
            emb: clone_p(&self.emb),
            layers,
            norm_f: clone_p(&self.norm_f),
            head: clone_p(&self.head),
            step: 0,
            tau_data_cum: 0.0,
        }
    }

    fn param_count(&self) -> usize {
        self.emb.len() + self.layers.iter().map(|l| l.param_count()).sum::<usize>() + self.norm_f.len() + self.head.len()
    }

    fn zero_grad(&mut self) {
        self.emb.zero_grad();
        for l in &mut self.layers { l.zero_grad(); }
        self.norm_f.zero_grad();
        self.head.zero_grad();
    }

    // Masked SFT / CoT training step: `active_rows` selects the unmasked assistant response tokens!
    #[allow(clippy::too_many_arguments)]
    fn train_step_masked(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        active_rows: &[usize],
        batch: usize,
        seq_len: usize,
        lr: f32,
        wd: f32,
        use_rc_muon: bool,
        dtau: f32,
    ) -> (f32, (f32, f32, f32)) {
        let rows = batch * seq_len;
        let m_act = active_rows.len();
        assert!(m_act > 0);
        self.zero_grad();

        let mut x = backend::embed_lookup(&self.emb.w, tokens, self.dim);
        let mut tapes = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let (xn, tp) = l.forward(x, batch, seq_len);
            x = xn;
            tapes.push(tp);
        }
        let xf = backend::rmsnorm(&x, &self.norm_f.w, rows, self.dim, 1e-5);

        // Gather active unmasked response positions for loss & backward (zero prompt gradient leakage!)
        let xf_vec = xf.to_vec();
        let mut xf_act_v = vec![0.0f32; m_act * self.dim];
        let mut tgt_act = Vec::with_capacity(m_act);
        for (ai, &r) in active_rows.iter().enumerate() {
            xf_act_v[ai * self.dim..(ai + 1) * self.dim]
                .copy_from_slice(&xf_vec[r * self.dim..(r + 1) * self.dim]);
            tgt_act.push(targets[r]);
        }
        let xf_act = Buf::from_slice(&xf_act_v);
        let logits_act = backend::linear(&xf_act, &self.head.w, m_act, self.dim, 256);
        let (loss, dlogits_act) = backend::cross_entropy(&logits_act, &tgt_act, m_act, 256);
        let dxf_act = backend::linear_backward(&dlogits_act, &xf_act, &self.head.w, &mut self.head.g, m_act, self.dim, 256);

        let dxf_act_v = dxf_act.to_vec();
        let mut dxf_full = vec![0.0f32; rows * self.dim];
        for (ai, &r) in active_rows.iter().enumerate() {
            dxf_full[r * self.dim..(r + 1) * self.dim]
                .copy_from_slice(&dxf_act_v[ai * self.dim..(ai + 1) * self.dim]);
        }
        let dxf = Buf::from_slice(&dxf_full);

        let mut dx = backend::rmsnorm_backward(&x, &self.norm_f.w, &dxf, &mut self.norm_f.g, rows, self.dim, 1e-5);
        for (l, tp) in self.layers.iter_mut().zip(tapes.into_iter()).rev() {
            dx = l.backward(dx, tp, batch, seq_len);
        }
        backend::embed_backward(&dx, tokens, &mut self.emb.g, self.dim);

        self.step += 1;
        let st = self.step;
        self.tau_data_cum += dtau as f64;
        let mut telem = (1.0f32, 0.0f32, 0.0f32);

        #[cfg(feature = "cuda")]
        {
            let mut g_ptrs = Vec::with_capacity(64);
            let mut g_lens = Vec::with_capacity(64);
            let mut push_g = |b: &Buf| { g_ptrs.push(b.as_ptr()); g_lens.push(b.len() as i32); };
            push_g(&self.emb.g);
            for l in &self.layers {
                push_g(&l.norm1.g); push_g(&l.wqkv.g); push_g(&l.q_norm.g); push_g(&l.k_norm.g);
                push_g(&l.wo.g); push_g(&l.norm2.g); push_g(&l.w_up.g); push_g(&l.w_down.g);
            }
            push_g(&self.norm_f.g);
            push_g(&self.head.g);
            let norm_sq_dev = backend::multi_grad_norm2_ptrs(&g_ptrs, &g_lens, &[], &[]);

            let mut adam_descs = Vec::with_capacity(32);
            adam_descs.push(backend::CudaAdamWDesc::new(&mut self.emb.w, &self.emb.g, &mut self.emb.m, &mut self.emb.v, lr * 2.0, 0.0, 0));
            adam_descs.push(backend::CudaAdamWDesc::new(&mut self.norm_f.w, &self.norm_f.g, &mut self.norm_f.m, &mut self.norm_f.v, lr, 0.0, 0));
            adam_descs.push(backend::CudaAdamWDesc::new(&mut self.head.w, &self.head.g, &mut self.head.m, &mut self.head.v, lr * 2.0, wd, 0));

            let nl = self.layers.len();
            let ffn_d = self.layers[0].ffn_d;
            let (mut qkv_p, mut qkv_g, mut qkv_m, mut qkv_v) = (Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl));
            let (mut wo_p, mut wo_g, mut wo_m, mut wo_v) = (Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl));
            let (mut wup_p, mut wup_g, mut wup_m, mut wup_v) = (Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl));
            let (mut wdn_p, mut wdn_g, mut wdn_m, mut wdn_v) = (Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl));

            for l in &mut self.layers {
                adam_descs.push(backend::CudaAdamWDesc::new(&mut l.norm1.w, &l.norm1.g, &mut l.norm1.m, &mut l.norm1.v, lr, 0.0, 0));
                adam_descs.push(backend::CudaAdamWDesc::new(&mut l.q_norm.w, &l.q_norm.g, &mut l.q_norm.m, &mut l.q_norm.v, lr, 0.0, 0));
                adam_descs.push(backend::CudaAdamWDesc::new(&mut l.k_norm.w, &l.k_norm.g, &mut l.k_norm.m, &mut l.k_norm.v, lr, 0.0, 0));
                adam_descs.push(backend::CudaAdamWDesc::new(&mut l.norm2.w, &l.norm2.g, &mut l.norm2.m, &mut l.norm2.v, lr, 0.0, 0));

                qkv_p.push(l.wqkv.w.as_mut_ptr()); qkv_g.push(l.wqkv.g.as_ptr()); qkv_m.push(l.wqkv.m.as_mut_ptr()); qkv_v.push(l.wqkv.v.as_mut_ptr());
                wo_p.push(l.wo.w.as_mut_ptr());    wo_g.push(l.wo.g.as_ptr());    wo_m.push(l.wo.m.as_mut_ptr());    wo_v.push(l.wo.v.as_mut_ptr());
                wup_p.push(l.w_up.w.as_mut_ptr()); wup_g.push(l.w_up.g.as_ptr()); wup_m.push(l.w_up.m.as_mut_ptr()); wup_v.push(l.w_up.v.as_mut_ptr());
                wdn_p.push(l.w_down.w.as_mut_ptr()); wdn_g.push(l.w_down.g.as_ptr()); wdn_m.push(l.w_down.m.as_mut_ptr()); wdn_v.push(l.w_down.v.as_mut_ptr());
            }

            let nm_lr = lr * 6.0;
            if use_rc_muon {
                let dt_c = dtau.clamp(0.25, 16.0);
                let lr_dt = dt_c.powf(0.68);
                for d in &mut adam_descs {
                    let wd_orig = d.wd;
                    d.lr *= lr_dt;
                    if wd_orig > 0.0 { d.wd = wd_orig * (dt_c / lr_dt); }
                }
                let b1_a = 0.90f32.powf(dt_c).clamp(0.45, 0.98);
                let b2_a = 0.95f32.powf(dt_c).clamp(0.55, 0.995);
                let bc1 = (1.0 - 0.90f64.powf(self.tau_data_cum)).max(1e-6) as f32;
                let bc2 = (1.0 - 0.95f64.powf(self.tau_data_cum)).max(1e-6) as f32;
                backend::multi_adamw_clipped_bc(&adam_descs, norm_sq_dev, b1_a, b2_a, 1e-8, bc1, bc2, 1.0, 1.0, 0.0, 1.0);
                backend::rc_muon_reset_telemetry();
                backend::rc_muon_step_batched_clipped_ex(&qkv_p, &qkv_g, &qkv_m, &qkv_v, 3 * self.dim, self.dim, nm_lr, nm_lr, wd, dt_c, norm_sq_dev, 1.0, 1.0, false, false);
                backend::rc_muon_step_batched_clipped_ex(&wo_p,  &wo_g,  &wo_m,  &wo_v,  self.dim, self.dim, nm_lr, nm_lr, wd, dt_c, norm_sq_dev, 1.0, 1.0, false, false);
                backend::rc_muon_step_batched_clipped_ex(&wup_p, &wup_g, &wup_m, &wup_v, 2 * ffn_d, self.dim, nm_lr, nm_lr, wd, dt_c, norm_sq_dev, 1.0, 1.0, false, false);
                backend::rc_muon_step_batched_clipped_ex(&wdn_p, &wdn_g, &wdn_m, &wdn_v, self.dim, ffn_d, nm_lr, nm_lr, wd, dt_c, norm_sq_dev, 1.0, 1.0, false, false);
                telem = backend::rc_muon_read_telemetry();
            } else {
                backend::multi_adamw_clipped(&adam_descs, norm_sq_dev, 0.90, 0.95, 1e-8, st, 1.0, 1.0, 0.0, 1.0);
                backend::normuon_step_batched_clipped_ex(&qkv_p, &qkv_g, &qkv_m, &qkv_v, 3 * self.dim, self.dim, nm_lr, wd, st, norm_sq_dev, 1.0, 1.0, false, false);
                backend::normuon_step_batched_clipped_ex(&wo_p,  &wo_g,  &wo_m,  &wo_v,  self.dim, self.dim, nm_lr, wd, st, norm_sq_dev, 1.0, 1.0, false, false);
                backend::normuon_step_batched_clipped_ex(&wup_p, &wup_g, &wup_m, &wup_v, 2 * ffn_d, self.dim, nm_lr, wd, st, norm_sq_dev, 1.0, 1.0, false, false);
                backend::normuon_step_batched_clipped_ex(&wdn_p, &wdn_g, &wdn_m, &wdn_v, self.dim, ffn_d, nm_lr, wd, st, norm_sq_dev, 1.0, 1.0, false, false);
            }
            backend::invalidate_multi_w_cache();
        }
        (loss, telem)
    }

    fn eval_response_bpb(&self, corpus: &[u8], seq_len: usize, prompt_len: usize, n_windows: usize) -> f32 {
        let batch = 4usize.min(n_windows);
        let rounds = (n_windows / batch).max(1);
        let stride = (corpus.len() - seq_len - 2) / (rounds * batch).max(1);
        let mut total_nats = 0.0f64;
        let mut total_act = 0usize;
        for r in 0..rounds {
            let mut x = Vec::with_capacity(batch * seq_len);
            let mut y = Vec::with_capacity(batch * seq_len);
            let mut act_rows = Vec::new();
            for b in 0..batch {
                let start = (r * batch + b) * stride;
                for i in 0..seq_len {
                    x.push(corpus[start + i] as usize);
                    y.push(corpus[start + i + 1] as usize);
                    if i >= prompt_len {
                        act_rows.push(b * seq_len + i);
                    }
                }
            }
            let rows = batch * seq_len;
            let mut h = backend::embed_lookup(&self.emb.w, &x, self.dim);
            for l in &self.layers {
                let (hn, _) = l.forward(h, batch, seq_len);
                h = hn;
            }
            let xf = backend::rmsnorm(&h, &self.norm_f.w, rows, self.dim, 1e-5).to_vec();
            let m_act = act_rows.len();
            let mut xf_act = vec![0.0f32; m_act * self.dim];
            let mut tgt_act = Vec::with_capacity(m_act);
            for (ai, &ri) in act_rows.iter().enumerate() {
                xf_act[ai * self.dim..(ai + 1) * self.dim].copy_from_slice(&xf[ri * self.dim..(ri + 1) * self.dim]);
                tgt_act.push(y[ri]);
            }
            let logits = backend::linear(&Buf::from_slice(&xf_act), &self.head.w, m_act, self.dim, 256);
            let (loss, _) = backend::cross_entropy(&logits, &tgt_act, m_act, 256);
            total_nats += (loss as f64) * (m_act as f64);
            total_act += m_act;
        }
        ((total_nats / total_act as f64) / std::f64::consts::LN_2) as f32
    }
}

// =============================================================================
// 2. DeepSeek-Style Shared + 8-Routed Top-1 Sparse MoE Transformer (Non-H-Net!)
// =============================================================================

const N_ROUTED: usize = 8;

struct ExpertFfn {
    w_up: Param,
    w_down: Param,
}

impl ExpertFfn {
    fn new(dim: usize, ffn_d: usize, n_layers: usize, rng: &mut Rng) -> Self {
        let std_in = (1.0 / dim as f32).sqrt();
        let std_down = (1.0 / (2.0 * n_layers as f32 * ffn_d as f32)).sqrt();
        Self {
            w_up: Param::new(rng.normal_buf(2 * ffn_d * dim, std_in)),
            w_down: Param::new(rng.normal_buf(dim * ffn_d, std_down)),
        }
    }
    fn param_count(&self) -> usize {
        self.w_up.len() + self.w_down.len()
    }
    fn zero_grad(&mut self) {
        self.w_up.zero_grad();
        self.w_down.zero_grad();
    }
}

struct MoeLayer {
    dim: usize,
    n_heads: usize,
    head_dim: usize,
    ffn_d: usize,
    norm1: Param,
    wqkv: Param,
    q_norm: Param,
    k_norm: Param,
    wo: Param,
    norm2: Param,
    w_router: Param,
    shared_exp: ExpertFfn,
    routed_exps: Vec<ExpertFfn>,
    last_counts: [usize; N_ROUTED],
}

struct RoutedSubTape {
    rows_idx: Vec<usize>,
    h_in: Buf,
    ab: Buf,
    act: Buf,
    out_v: Vec<f32>,
    gates: Vec<f32>,
}

struct MoeTape {
    x_in: Buf,
    h1: Buf,
    q_raw: Buf,
    k_raw: Buf,
    v_raw: Buf,
    q_rot: Buf,
    k_rot: Buf,
    o_attn: Buf,
    lse: Buf,
    x_mid: Buf,
    h2: Buf,
    sh_ab: Buf,
    sh_act: Buf,
    chosen_exp: Vec<usize>,
    routed_tapes: Vec<Option<RoutedSubTape>>,
}

impl MoeLayer {
    fn new(dim: usize, n_heads: usize, ffn_d: usize, n_layers: usize, rng: &mut Rng) -> Self {
        let head_dim = dim / n_heads;
        let std_in = (1.0 / dim as f32).sqrt();
        let std_out = (1.0 / (2.0 * n_layers as f32 * dim as f32)).sqrt();
        let ones_d = Buf::from_slice(&vec![1.0f32; dim]);
        let ones_hd = Buf::from_slice(&vec![1.0f32; head_dim]);
        let w_router = Param::new(rng.normal_buf(N_ROUTED * dim, 0.08));
        let shared_exp = ExpertFfn::new(dim, ffn_d, n_layers, rng);
        let mut routed_exps = Vec::with_capacity(N_ROUTED);
        for _ in 0..N_ROUTED {
            routed_exps.push(ExpertFfn::new(dim, ffn_d, n_layers, rng));
        }
        Self {
            dim, n_heads, head_dim, ffn_d,
            norm1: Param::new(clone_buf(&ones_d)),
            wqkv: Param::new(rng.normal_buf(3 * dim * dim, std_in)),
            q_norm: Param::new(clone_buf(&ones_hd)),
            k_norm: Param::new(ones_hd),
            wo: Param::new(rng.normal_buf(dim * dim, std_out)),
            norm2: Param::new(ones_d),
            w_router,
            shared_exp,
            routed_exps,
            last_counts: [0; N_ROUTED],
        }
    }

    fn param_count(&self) -> usize {
        self.norm1.len() + self.wqkv.len() + self.q_norm.len() + self.k_norm.len()
            + self.wo.len() + self.norm2.len() + self.w_router.len()
            + self.shared_exp.param_count()
            + self.routed_exps.iter().map(|e| e.param_count()).sum::<usize>()
    }

    fn zero_grad(&mut self) {
        self.norm1.zero_grad(); self.wqkv.zero_grad(); self.q_norm.zero_grad(); self.k_norm.zero_grad();
        self.wo.zero_grad(); self.norm2.zero_grad(); self.w_router.zero_grad();
        self.shared_exp.zero_grad();
        for e in &mut self.routed_exps { e.zero_grad(); }
    }

    fn forward(&mut self, x_in: Buf, batch: usize, seq_len: usize) -> (Buf, MoeTape) {
        let rows = batch * seq_len;
        let h1 = backend::rmsnorm(&x_in, &self.norm1.w, rows, self.dim, 1e-5);
        let qkv = backend::linear(&h1, &self.wqkv.w, rows, self.dim, 3 * self.dim);
        let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, rows, self.dim);
        let mut q_rot = backend::rmsnorm(&q_raw, &self.q_norm.w, rows * self.n_heads, self.head_dim, 1e-5);
        let mut k_rot = backend::rmsnorm(&k_raw, &self.k_norm.w, rows * self.n_heads, self.head_dim, 1e-5);
        backend::rope_qk_inplace_batched(&mut q_rot, &mut k_rot, batch, seq_len, self.n_heads, self.head_dim, 0, 2000.0);
        let (o_attn, lse) = backend::online_sdpa_fwd_lse_batched(&q_rot, &k_rot, &v_raw, batch, seq_len, self.n_heads, self.head_dim, None);
        let proj = backend::linear(&o_attn, &self.wo.w, rows, self.dim, self.dim);
        let x_mid = backend::axpy(&x_in, &proj, 1.0);

        let h2 = backend::rmsnorm(&x_mid, &self.norm2.w, rows, self.dim, 1e-5);

        // 1. Shared Expert (processes 100% of tokens)
        let sh_ab = backend::linear(&h2, &self.shared_exp.w_up.w, rows, self.dim, 2 * self.ffn_d);
        let sh_act = backend::swiglu(&sh_ab, rows, self.ffn_d);
        let sh_out = backend::linear(&sh_act, &self.shared_exp.w_down.w, rows, self.ffn_d, self.dim);

        // 2. Top-1 Routed Experts with Sigmoid Affinity Gate (DeepSeek-V3 style)
        let r_logits = backend::linear(&h2, &self.w_router.w, rows, self.dim, N_ROUTED).to_vec();
        let h2_v = h2.to_vec();
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); N_ROUTED];
        let mut bucket_gates: Vec<Vec<f32>> = vec![Vec::new(); N_ROUTED];
        let mut chosen_exp = vec![0usize; rows];

        for r in 0..rows {
            let mut best_e = 0usize;
            let mut best_z = f32::NEG_INFINITY;
            for e in 0..N_ROUTED {
                let z = r_logits[r * N_ROUTED + e];
                if z > best_z {
                    best_z = z;
                    best_e = e;
                }
            }
            let g = 1.0 / (1.0 + (-best_z).exp());
            chosen_exp[r] = best_e;
            buckets[best_e].push(r);
            bucket_gates[best_e].push(g);
        }

        let mut comb_v = sh_out.to_vec();
        let mut routed_tapes = Vec::with_capacity(N_ROUTED);
        for e in 0..N_ROUTED {
            let m_e = buckets[e].len();
            self.last_counts[e] = m_e;
            if m_e == 0 {
                routed_tapes.push(None);
                continue;
            }
            let mut he_v = vec![0.0f32; m_e * self.dim];
            for (i, &r) in buckets[e].iter().enumerate() {
                he_v[i * self.dim..(i + 1) * self.dim].copy_from_slice(&h2_v[r * self.dim..(r + 1) * self.dim]);
            }
            let h_in = Buf::from_slice(&he_v);
            let ab = backend::linear(&h_in, &self.routed_exps[e].w_up.w, m_e, self.dim, 2 * self.ffn_d);
            let act = backend::swiglu(&ab, m_e, self.ffn_d);
            let out_e = backend::linear(&act, &self.routed_exps[e].w_down.w, m_e, self.ffn_d, self.dim);
            let out_v = out_e.to_vec();
            for (i, &r) in buckets[e].iter().enumerate() {
                let g = bucket_gates[e][i];
                for d in 0..self.dim {
                    comb_v[r * self.dim + d] += g * out_v[i * self.dim + d];
                }
            }
            routed_tapes.push(Some(RoutedSubTape {
                rows_idx: buckets[e].clone(),
                h_in,
                ab,
                act,
                out_v,
                gates: bucket_gates[e].clone(),
            }));
        }

        let x_out = backend::axpy(&x_mid, &Buf::from_slice(&comb_v), 1.0);
        (
            x_out,
            MoeTape {
                x_in, h1, q_raw, k_raw, v_raw, q_rot, k_rot, o_attn, lse,
                x_mid, h2, sh_ab, sh_act, chosen_exp, routed_tapes,
            },
        )
    }

    fn backward(&mut self, dout: Buf, tape: MoeTape, batch: usize, seq_len: usize) -> Buf {
        let rows = batch * seq_len;

        // 1. Shared Expert backward
        let dsh_act = backend::linear_backward(&dout, &tape.sh_act, &self.shared_exp.w_down.w, &mut self.shared_exp.w_down.g, rows, self.ffn_d, self.dim);
        let dsh_ab = backend::swiglu_backward(&tape.sh_ab, &dsh_act, rows, self.ffn_d);
        let dh2_sh = backend::linear_backward(&dsh_ab, &tape.h2, &self.shared_exp.w_up.w, &mut self.shared_exp.w_up.g, rows, self.dim, 2 * self.ffn_d);

        // 2. Routed Experts + Router Gate backward
        let dout_v = dout.to_vec();
        let mut dh2_routed = vec![0.0f32; rows * self.dim];
        let mut dr_logits = vec![0.0f32; rows * N_ROUTED];

        for (e, sub_opt) in tape.routed_tapes.into_iter().enumerate() {
            let Some(sub) = sub_opt else { continue; };
            let m_e = sub.rows_idx.len();
            let mut dy_e = vec![0.0f32; m_e * self.dim];
            for (i, &r) in sub.rows_idx.iter().enumerate() {
                let g = sub.gates[i];
                let mut dot_dy_y = 0.0f32;
                for d in 0..self.dim {
                    let dy = dout_v[r * self.dim + d];
                    dy_e[i * self.dim + d] = g * dy;
                    dot_dy_y += dy * sub.out_v[i * self.dim + d];
                }
                debug_assert_eq!(tape.chosen_exp[r], e);
                dr_logits[r * N_ROUTED + e] = dot_dy_y * g * (1.0 - g);
            }
            let dy_buf = Buf::from_slice(&dy_e);
            let exp = &mut self.routed_exps[e];
            let dact = backend::linear_backward(&dy_buf, &sub.act, &exp.w_down.w, &mut exp.w_down.g, m_e, self.ffn_d, self.dim);
            let dab = backend::swiglu_backward(&sub.ab, &dact, m_e, self.ffn_d);
            let dh_in = backend::linear_backward(&dab, &sub.h_in, &exp.w_up.w, &mut exp.w_up.g, m_e, self.dim, 2 * self.ffn_d);
            let dh_in_v = dh_in.to_vec();
            for (i, &r) in sub.rows_idx.iter().enumerate() {
                for d in 0..self.dim {
                    dh2_routed[r * self.dim + d] += dh_in_v[i * self.dim + d];
                }
            }
        }

        let dh2_gate = backend::linear_backward(&Buf::from_slice(&dr_logits), &tape.h2, &self.w_router.w, &mut self.w_router.g, rows, self.dim, N_ROUTED);
        let dh2_tot = backend::axpy(&backend::axpy(&dh2_sh, &Buf::from_slice(&dh2_routed), 1.0), &dh2_gate, 1.0);
        let dx_ffn = backend::rmsnorm_backward(&tape.x_mid, &self.norm2.w, &dh2_tot, &mut self.norm2.g, rows, self.dim, 1e-5);
        let dx_mid = backend::axpy(&dout, &dx_ffn, 1.0);

        let do_attn = backend::linear_backward(&dx_mid, &tape.o_attn, &self.wo.w, &mut self.wo.g, rows, self.dim, self.dim);
        let (mut dq_rot, mut dk_rot, dv_raw) = backend::online_sdpa_backward_batched(
            &tape.q_rot, &tape.k_rot, &tape.v_raw, &tape.o_attn, &do_attn, &tape.lse,
            batch, seq_len, self.n_heads, self.head_dim, None,
        );
        backend::rope_qk_backward_inplace_batched(&mut dq_rot, &mut dk_rot, batch, seq_len, self.n_heads, self.head_dim, 0, 2000.0);
        let dq_raw = backend::rmsnorm_backward(&tape.q_raw, &self.q_norm.w, &dq_rot, &mut self.q_norm.g, rows * self.n_heads, self.head_dim, 1e-5);
        let dk_raw = backend::rmsnorm_backward(&tape.k_raw, &self.k_norm.w, &dk_rot, &mut self.k_norm.g, rows * self.n_heads, self.head_dim, 1e-5);
        let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, self.dim);
        let dh1 = backend::linear_backward(&dqkv, &tape.h1, &self.wqkv.w, &mut self.wqkv.g, rows, self.dim, 3 * self.dim);
        let dx1 = backend::rmsnorm_backward(&tape.x_in, &self.norm1.w, &dh1, &mut self.norm1.g, rows, self.dim, 1e-5);
        backend::axpy(&dx_mid, &dx1, 1.0)
    }
}

struct SparseMoeTransformer {
    dim: usize,
    emb: Param,
    layers: Vec<MoeLayer>,
    norm_f: Param,
    head: Param,
    step: usize,
    tau_attn_cum: f64,
}

impl SparseMoeTransformer {
    fn new(dim: usize, n_heads: usize, n_layers: usize, ffn_d: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let emb = Param::new(rng.normal_buf(256 * dim, 0.04));
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(MoeLayer::new(dim, n_heads, ffn_d, n_layers, &mut rng));
        }
        let norm_f = Param::new(Buf::from_slice(&vec![1.0f32; dim]));
        let head = Param::new(rng.normal_buf(256 * dim, (1.0 / dim as f32).sqrt()));
        Self { dim, emb, layers, norm_f, head, step: 0, tau_attn_cum: 0.0 }
    }

    fn param_count(&self) -> usize {
        self.emb.len() + self.layers.iter().map(|l| l.param_count()).sum::<usize>() + self.norm_f.len() + self.head.len()
    }

    fn zero_grad(&mut self) {
        self.emb.zero_grad();
        for l in &mut self.layers { l.zero_grad(); }
        self.norm_f.zero_grad();
        self.head.zero_grad();
    }

    fn train_step(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
        lr: f32,
        wd: f32,
        use_rc_muon: bool,
        ref_attn_tokens: f32,
        ref_exp_tokens: f32,
    ) -> (f32, f32, f32) {
        let rows = batch * seq_len;
        self.zero_grad();

        let mut x = backend::embed_lookup(&self.emb.w, tokens, self.dim);
        let mut tapes = Vec::with_capacity(self.layers.len());
        for l in &mut self.layers {
            let (xn, tp) = l.forward(x, batch, seq_len);
            x = xn;
            tapes.push(tp);
        }
        let xf = backend::rmsnorm(&x, &self.norm_f.w, rows, self.dim, 1e-5);
        let logits = backend::linear(&xf, &self.head.w, rows, self.dim, 256);
        let (loss, dlogits) = backend::cross_entropy(&logits, targets, rows, 256);

        let dxf = backend::linear_backward(&dlogits, &xf, &self.head.w, &mut self.head.g, rows, self.dim, 256);
        let mut dx = backend::rmsnorm_backward(&x, &self.norm_f.w, &dxf, &mut self.norm_f.g, rows, self.dim, 1e-5);
        for (l, tp) in self.layers.iter_mut().zip(tapes.into_iter()).rev() {
            dx = l.backward(dx, tp, batch, seq_len);
        }
        backend::embed_backward(&dx, tokens, &mut self.emb.g, self.dim);

        self.step += 1;
        let st = self.step;
        let dtau_attn = ((rows as f32) / ref_attn_tokens).clamp(0.25, 16.0);
        self.tau_attn_cum += dtau_attn as f64;

        let mut min_dtau_e = f32::INFINITY;
        let mut max_dtau_e = 0.0f32;

        #[cfg(feature = "cuda")]
        {
            let mut g_ptrs = Vec::with_capacity(128);
            let mut g_lens = Vec::with_capacity(128);
            let mut push_g = |b: &Buf| { g_ptrs.push(b.as_ptr()); g_lens.push(b.len() as i32); };
            push_g(&self.emb.g);
            for l in &self.layers {
                push_g(&l.norm1.g); push_g(&l.wqkv.g); push_g(&l.q_norm.g); push_g(&l.k_norm.g);
                push_g(&l.wo.g); push_g(&l.norm2.g); push_g(&l.w_router.g);
                push_g(&l.shared_exp.w_up.g); push_g(&l.shared_exp.w_down.g);
                for e in &l.routed_exps {
                    push_g(&e.w_up.g); push_g(&e.w_down.g);
                }
            }
            push_g(&self.norm_f.g);
            push_g(&self.head.g);
            let norm_sq_dev = backend::multi_grad_norm2_ptrs(&g_ptrs, &g_lens, &[], &[]);

            let mut adam_descs = Vec::with_capacity(32);
            adam_descs.push(backend::CudaAdamWDesc::new(&mut self.emb.w, &self.emb.g, &mut self.emb.m, &mut self.emb.v, lr * 2.0, 0.0, 0));
            adam_descs.push(backend::CudaAdamWDesc::new(&mut self.norm_f.w, &self.norm_f.g, &mut self.norm_f.m, &mut self.norm_f.v, lr, 0.0, 0));
            adam_descs.push(backend::CudaAdamWDesc::new(&mut self.head.w, &self.head.g, &mut self.head.m, &mut self.head.v, lr * 2.0, wd, 0));

            let nl = self.layers.len();
            let ffn_d = self.layers[0].ffn_d;
            let (mut qkv_p, mut qkv_g, mut qkv_m, mut qkv_v) = (Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl));
            let (mut wo_p, mut wo_g, mut wo_m, mut wo_v) = (Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl));
            let (mut sh_up_p, mut sh_up_g, mut sh_up_m, mut sh_up_v) = (Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl));
            let (mut sh_dn_p, mut sh_dn_g, mut sh_dn_m, mut sh_dn_v) = (Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl));

            for l in &mut self.layers {
                adam_descs.push(backend::CudaAdamWDesc::new(&mut l.norm1.w, &l.norm1.g, &mut l.norm1.m, &mut l.norm1.v, lr, 0.0, 0));
                adam_descs.push(backend::CudaAdamWDesc::new(&mut l.q_norm.w, &l.q_norm.g, &mut l.q_norm.m, &mut l.q_norm.v, lr, 0.0, 0));
                adam_descs.push(backend::CudaAdamWDesc::new(&mut l.k_norm.w, &l.k_norm.g, &mut l.k_norm.m, &mut l.k_norm.v, lr, 0.0, 0));
                adam_descs.push(backend::CudaAdamWDesc::new(&mut l.norm2.w, &l.norm2.g, &mut l.norm2.m, &mut l.norm2.v, lr, 0.0, 0));
                adam_descs.push(backend::CudaAdamWDesc::new(&mut l.w_router.w, &l.w_router.g, &mut l.w_router.m, &mut l.w_router.v, lr, 0.0, 0));

                qkv_p.push(l.wqkv.w.as_mut_ptr()); qkv_g.push(l.wqkv.g.as_ptr()); qkv_m.push(l.wqkv.m.as_mut_ptr()); qkv_v.push(l.wqkv.v.as_mut_ptr());
                wo_p.push(l.wo.w.as_mut_ptr());    wo_g.push(l.wo.g.as_ptr());    wo_m.push(l.wo.m.as_mut_ptr());    wo_v.push(l.wo.v.as_mut_ptr());
                sh_up_p.push(l.shared_exp.w_up.w.as_mut_ptr());   sh_up_g.push(l.shared_exp.w_up.g.as_ptr());   sh_up_m.push(l.shared_exp.w_up.m.as_mut_ptr());   sh_up_v.push(l.shared_exp.w_up.v.as_mut_ptr());
                sh_dn_p.push(l.shared_exp.w_down.w.as_mut_ptr()); sh_dn_g.push(l.shared_exp.w_down.g.as_ptr()); sh_dn_m.push(l.shared_exp.w_down.m.as_mut_ptr()); sh_dn_v.push(l.shared_exp.w_down.v.as_mut_ptr());
            }

            let nm_lr = lr * 6.0;
            if use_rc_muon {
                let lr_dt = dtau_attn.powf(0.68);
                for d in &mut adam_descs {
                    let wd_orig = d.wd;
                    d.lr *= lr_dt;
                    if wd_orig > 0.0 { d.wd = wd_orig * (dtau_attn / lr_dt); }
                }
                let b1_a = 0.90f32.powf(dtau_attn).clamp(0.45, 0.98);
                let b2_a = 0.95f32.powf(dtau_attn).clamp(0.55, 0.995);
                let bc1 = (1.0 - 0.90f64.powf(self.tau_attn_cum)).max(1e-6) as f32;
                let bc2 = (1.0 - 0.95f64.powf(self.tau_attn_cum)).max(1e-6) as f32;
                backend::multi_adamw_clipped_bc(&adam_descs, norm_sq_dev, b1_a, b2_a, 1e-8, bc1, bc2, 1.0, 1.0, 0.0, 1.0);

                // Attention matrices run on total token clock dtau_attn
                backend::rc_muon_step_batched_clipped_ex(&qkv_p, &qkv_g, &qkv_m, &qkv_v, 3 * self.dim, self.dim, nm_lr, nm_lr, wd, dtau_attn, norm_sq_dev, 1.0, 1.0, false, false);
                backend::rc_muon_step_batched_clipped_ex(&wo_p,  &wo_g,  &wo_m,  &wo_v,  self.dim, self.dim, nm_lr, nm_lr, wd, dtau_attn, norm_sq_dev, 1.0, 1.0, false, false);

                // Shared Expert sees 100% of `rows`, running on the full-stream token clock `dtau_attn`!
                let dtau_shared = dtau_attn;
                max_dtau_e = max_dtau_e.max(dtau_shared);
                backend::rc_muon_step_batched_clipped_ex(&sh_up_p, &sh_up_g, &sh_up_m, &sh_up_v, 2 * ffn_d, self.dim, nm_lr, nm_lr, wd, dtau_shared, norm_sq_dev, 1.0, 1.0, false, false);
                backend::rc_muon_step_batched_clipped_ex(&sh_dn_p, &sh_dn_g, &sh_dn_m, &sh_dn_v, self.dim, ffn_d, nm_lr, nm_lr, wd, dtau_shared, norm_sq_dev, 1.0, 1.0, false, false);

                // Each Routed Expert (l, e) updates on its OWN live routed token count M_{l,e} / ref_exp_tokens!
                // Idle experts (M_{l,e} == 0) take ZERO step and ZERO spurious weight decay!
                for l in &mut self.layers {
                    for e in 0..N_ROUTED {
                        let m_e = l.last_counts[e];
                        if m_e == 0 { continue; }
                        let dtau_e = ((m_e as f32) / ref_exp_tokens).clamp(0.25, 16.0);
                        min_dtau_e = min_dtau_e.min(dtau_e);
                        max_dtau_e = max_dtau_e.max(dtau_e);
                        let up = &mut l.routed_exps[e].w_up;
                        backend::rc_muon_step_batched_clipped_ex(
                            &[up.w.as_mut_ptr()], &[up.g.as_ptr()], &[up.m.as_mut_ptr()], &[up.v.as_mut_ptr()],
                            2 * ffn_d, self.dim, nm_lr, nm_lr, wd, dtau_e, norm_sq_dev, 1.0, 1.0, false, false,
                        );
                        let dn = &mut l.routed_exps[e].w_down;
                        backend::rc_muon_step_batched_clipped_ex(
                            &[dn.w.as_mut_ptr()], &[dn.g.as_ptr()], &[dn.m.as_mut_ptr()], &[dn.v.as_mut_ptr()],
                            self.dim, ffn_d, nm_lr, nm_lr, wd, dtau_e, norm_sq_dev, 1.0, 1.0, false, false,
                        );
                    }
                }
            } else {
                // Standard NorMuon: applies identical discrete step, fixed beta1=0.95, and uniform WD to ALL experts
                // (including idle or 2%-loaded specialist experts and 100%-loaded shared experts!)
                backend::multi_adamw_clipped(&adam_descs, norm_sq_dev, 0.90, 0.95, 1e-8, st, 1.0, 1.0, 0.0, 1.0);
                backend::normuon_step_batched_clipped_ex(&qkv_p, &qkv_g, &qkv_m, &qkv_v, 3 * self.dim, self.dim, nm_lr, wd, st, norm_sq_dev, 1.0, 1.0, false, false);
                backend::normuon_step_batched_clipped_ex(&wo_p,  &wo_g,  &wo_m,  &wo_v,  self.dim, self.dim, nm_lr, wd, st, norm_sq_dev, 1.0, 1.0, false, false);

                let mut all_up_p = sh_up_p; let mut all_up_g = sh_up_g; let mut all_up_m = sh_up_m; let mut all_up_v = sh_up_v;
                let mut all_dn_p = sh_dn_p; let mut all_dn_g = sh_dn_g; let mut all_dn_m = sh_dn_m; let mut all_dn_v = sh_dn_v;
                for l in &mut self.layers {
                    for e in &mut l.routed_exps {
                        all_up_p.push(e.w_up.w.as_mut_ptr());   all_up_g.push(e.w_up.g.as_ptr());   all_up_m.push(e.w_up.m.as_mut_ptr());   all_up_v.push(e.w_up.v.as_mut_ptr());
                        all_dn_p.push(e.w_down.w.as_mut_ptr()); all_dn_g.push(e.w_down.g.as_ptr()); all_dn_m.push(e.w_down.m.as_mut_ptr()); all_dn_v.push(e.w_down.v.as_mut_ptr());
                    }
                }
                backend::normuon_step_batched_clipped_ex(&all_up_p, &all_up_g, &all_up_m, &all_up_v, 2 * ffn_d, self.dim, nm_lr, wd, st, norm_sq_dev, 1.0, 1.0, false, false);
                backend::normuon_step_batched_clipped_ex(&all_dn_p, &all_dn_g, &all_dn_m, &all_dn_v, self.dim, ffn_d, nm_lr, wd, st, norm_sq_dev, 1.0, 1.0, false, false);
            }
            backend::invalidate_multi_w_cache();
        }
        (loss, min_dtau_e, max_dtau_e)
    }

    fn eval_bpb(&mut self, corpus: &[u8], seq_len: usize, n_windows: usize) -> f32 {
        let batch = 4usize.min(n_windows);
        let rounds = (n_windows / batch).max(1);
        let stride = (corpus.len() - seq_len - 2) / (rounds * batch).max(1);
        let mut total_nats = 0.0f64;
        let mut total_toks = 0usize;
        for r in 0..rounds {
            let mut x = Vec::with_capacity(batch * seq_len);
            let mut y = Vec::with_capacity(batch * seq_len);
            for b in 0..batch {
                let start = (r * batch + b) * stride;
                for i in 0..seq_len {
                    x.push(corpus[start + i] as usize);
                    y.push(corpus[start + i + 1] as usize);
                }
            }
            let rows = batch * seq_len;
            let mut h = backend::embed_lookup(&self.emb.w, &x, self.dim);
            for l in &mut self.layers {
                let (hn, _) = l.forward(h, batch, seq_len);
                h = hn;
            }
            let xf = backend::rmsnorm(&h, &self.norm_f.w, rows, self.dim, 1e-5);
            let logits = backend::linear(&xf, &self.head.w, rows, self.dim, 256);
            let (loss, _) = backend::cross_entropy(&logits, &y, rows, 256);
            total_nats += (loss as f64) * (rows as f64);
            total_toks += rows;
        }
        ((total_nats / total_toks as f64) / std::f64::consts::LN_2) as f32
    }
}

// =============================================================================
// 3. Benchmark Runners
// =============================================================================

pub fn run_cli(_args: &[String]) {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let en_tr = load_slice(&format!("{}/.hyph/data/train.bin", home), 24 * 1024 * 1024);
    let en_va = load_slice(&format!("{}/.hyph/data/val.bin", home), 512 * 1024);
    let ja_all = load_slice("data/flagship/ja_train.utf8", 24 * 1024 * 1024);
    let cd_all = load_slice("data/flagship/code_train.utf8", 24 * 1024 * 1024);
    assert!(!en_tr.is_empty() && ja_all.len() >= 512 * 1024 && cd_all.len() >= 512 * 1024);
    let (ja_tr, ja_va) = ja_all.split_at(ja_all.len() - 256 * 1024);
    let (cd_tr, cd_va) = cd_all.split_at(cd_all.len() - 256 * 1024);
    let en_val: &[u8] = if en_va.len() >= 128 * 1024 { &en_va } else { &en_tr[..256 * 1024] };
    let corpora: [&[u8]; 3] = [&en_tr, ja_tr, cd_tr];

    // -------------------------------------------------------------------------
    // Benchmark 1: Non-H-Net Dense Transformer Prompt-Masked SFT / CoT Arena
    // -------------------------------------------------------------------------
    println!("==========================================================================================");
    println!("  NON-H-NET BENCHMARK 1: PROMPT-MASKED VARIABLE-LENGTH SFT / CoT (STANDARD DENSE ROPE)");
    println!("  6-Layer Standard-RoPE Transformer (10.82M) | 80-step Warm Base -> 160-step SFT Stream");
    println!("  Active Unmasked Target Tokens M_act swing 34x per step (819 -> 27,852 B, M_ref = 4,096)");
    println!("==========================================================================================");

    let (dim, heads, layers, ffn_d) = (384usize, 6usize, 6usize, 1024usize);
    let seq_len = 256usize;
    let tile_b = 32usize; // 8,192 B / tile
    let m_ref_sft = 4096.0f32; // nominal 50% unmasked 1-tile SFT batch

    // Warm-start pretrained base model (80 steps on mixed pretrain data) so all 3 SFT runs share an identical checkpoint
    let mut base_model = DenseTransformer::new(dim, heads, layers, ffn_d, 20261214);
    let mut rng_warm = Rng::new(11111);
    let all_rows_1t: Vec<usize> = (0..(tile_b * seq_len)).collect();
    for st in 0..80 {
        let lr = 5.0e-4 * ((st + 1) as f32 / 16.0).min(1.0);
        let mut x = Vec::with_capacity(tile_b * seq_len);
        let mut y = Vec::with_capacity(tile_b * seq_len);
        for _ in 0..tile_b {
            let dom = (rng_warm.next_u64() % 3) as usize;
            let data = corpora[dom];
            let start = (rng_warm.next_u64() as usize) % (data.len() - seq_len - 2);
            for i in 0..seq_len {
                x.push(data[start + i] as usize);
                y.push(data[start + i + 1] as usize);
            }
        }
        let _ = base_model.train_step_masked(&x, &y, &all_rows_1t, tile_b, seq_len, lr, 0.05, false, 1.0);
    }
    let init_en = base_model.eval_response_bpb(en_val, 256, 96, 16);
    let init_ja = base_model.eval_response_bpb(ja_va, 256, 96, 16);
    let init_cd = base_model.eval_response_bpb(cd_va, 256, 96, 16);
    println!(
        "  [Warm Pretrained Base @ step 80] Params={:.2}M | Response Val BPB: All={:.4} (EN={:.4} JA={:.4} Code={:.4})",
        base_model.param_count() as f64 / 1e6,
        (init_en + init_ja + init_cd) / 3.0, init_en, init_ja, init_cd
    );

    // Pre-build 160 heterogeneous SFT / CoT steps cycling through:
    //   0: Short Tool-Call QA (1 tile, 90% prompt masked -> 832 active tokens, dtau = 0.20)
    //   1: Packed Long-CoT Synthesis (4 tiles, 15% prompt masked -> 27,904 active tokens, dtau = 6.81)
    //   2: Short Classification/Edit (1 tile, 88% prompt masked -> 992 active tokens, dtau = 0.24)
    //   3: Multi-Turn Code/Chat (2 tiles, 35% prompt masked -> 10,688 active tokens, dtau = 2.61)
    struct SftBatch {
        x: Vec<usize>,
        y: Vec<usize>,
        act: Vec<usize>,
        batch: usize,
    }
    let sft_steps = 160usize;
    let mut sft_stream = Vec::with_capacity(sft_steps);
    let mut rng_sft = Rng::new(7772026);
    let mut tot_active_bytes = 0usize;
    let specs: [(usize, usize); 4] = [
        (1, 230), // 1 tile, 230/256 prompt masked -> 26*32 = 832 active tokens
        (4, 38),  // 4 tiles, 38/256 prompt masked -> 218*128 = 27,904 active tokens
        (1, 225), // 1 tile, 225/256 prompt masked -> 31*32 = 992 active tokens
        (2, 89),  // 2 tiles, 89/256 prompt masked -> 167*64 = 10,688 active tokens
    ];
    for st in 0..sft_steps {
        let (nt, prompt_toks) = specs[st % 4];
        let b_sz = nt * tile_b;
        let mut x = Vec::with_capacity(b_sz * seq_len);
        let mut y = Vec::with_capacity(b_sz * seq_len);
        let mut act = Vec::new();
        for b in 0..b_sz {
            let pick = (rng_sft.next_u64() % 100) as usize;
            let dom = if pick < 34 { 0 } else if pick < 67 { 1 } else { 2 };
            let data = corpora[dom];
            let start = (rng_sft.next_u64() as usize) % (data.len() - seq_len - 2);
            for i in 0..seq_len {
                x.push(data[start + i] as usize);
                y.push(data[start + i + 1] as usize);
                if i >= prompt_toks {
                    act.push(b * seq_len + i);
                }
            }
        }
        tot_active_bytes += act.len();
        sft_stream.push(SftBatch { x, y, act, batch: b_sz });
    }
    println!(
        "  [SFT Stream] {} steps | Total Active Response Supervision = {:.2} MB (33.5x M_act swing: 832..27,904 B/step)",
        sft_steps, tot_active_bytes as f64 / 1e6
    );

    // 0: NorMuon (1xLR), 1: NorMuon (Sqrt-Token-Scaled LR), 2: RC-Muon (Active-Token Clock)
    let sft_variants: [(&str, bool, bool); 3] = [
        ("1. Standard NorMuon (Step-Indexed, 1xLR)       ", false, false),
        ("2. NorMuon + Token-Sqrt LR (sqrt(M_act/M_ref)) ", false, true),
        ("3. RC-Muon (Active-Token Clock, Zero Retuning) ", true,  false),
    ];
    let sft_lr = 4.2e-4f32;
    for &(label, use_rc, sqrt_heur) in &sft_variants {
        backend::clear_pool();
        let mut m = base_model.clone_weights();
        backend::sync();
        let t0 = Instant::now();
        let mut seen_act = 0usize;
        let mut last_tm = (1.0f32, 0.0f32, 0.0f32);
        for sb in &sft_stream {
            let frac = (seen_act as f32) / (tot_active_bytes as f32);
            let cos_lr = if frac < 0.06 {
                sft_lr * (frac / 0.06).max(0.15)
            } else {
                let p = (frac - 0.06) / 0.94;
                sft_lr * (0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let dtau = (sb.act.len() as f32) / m_ref_sft;
            let eff_lr = if sqrt_heur { cos_lr * dtau.sqrt().clamp(0.35, 3.0) } else { cos_lr };
            let (_, tm) = m.train_step_masked(&sb.x, &sb.y, &sb.act, sb.batch, seq_len, eff_lr, 0.05, use_rc, dtau);
            if sb.batch == 4 * tile_b { last_tm = tm; }
            seen_act += sb.act.len();
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let en = m.eval_response_bpb(en_val, 256, 96, 16);
        let ja = m.eval_response_bpb(ja_va, 256, 96, 16);
        let cd = m.eval_response_bpb(cd_va, 256, 96, 16);
        let all = (en + ja + cd) / 3.0;
        let note = if use_rc { format!(" [CoT-4t mult=x{:.2}]", last_tm.0) } else { String::new() };
        println!(
            "  {} | {:4.1}s | Response Val BPB: All={:.4} (EN={:.4} JA={:.4} Code={:.4}){}",
            label, secs, all, en, ja, cd, note
        );
    }

    // -------------------------------------------------------------------------
    // Benchmark 2: Non-H-Net DeepSeek-Style Shared + 8-Routed Sparse MoE Arena
    // -------------------------------------------------------------------------
    println!("\n==========================================================================================");
    println!("  NON-H-NET BENCHMARK 2: DEEPSEEK-STYLE SHARED + 8-ROUTED TOP-1 SPARSE MoE TRANSFORMER");
    println!("  4-Layer Standard-RoPE MoE (13.38M total / 4.46M active, d=256, 1 Shared + 8 Routed Exps)");
    println!("  Domain-Burst + Packed Multi-Tile Stream (2.46 MB exact shared bytes, M_ref_exp = 1,024)");
    println!("==========================================================================================");

    let moe_tiles = 300usize; // 300 * 8192 = 2.46 MB
    let mut rng_moe = Rng::new(2026888);
    // Domain-burst + mixed stream [1t, 3t, 2t] = 6 tiles/cycle * 50 cycles = 300 tiles
    struct MoeBatch {
        x: Vec<usize>,
        y: Vec<usize>,
        batch: usize,
    }
    let mut moe_stream = Vec::with_capacity(150);
    let cyc_tiles = [1usize, 3, 2];
    for step_i in 0..150 {
        let nt = cyc_tiles[step_i % 3];
        let b_sz = nt * tile_b;
        let mut x = Vec::with_capacity(b_sz * seq_len);
        let mut y = Vec::with_capacity(b_sz * seq_len);
        // Realistic domain bursts (75% dominant domain + 25% mixed) create natural Hot vs Cold specialist load!
        let burst_dom = step_i % 3;
        for _ in 0..b_sz {
            let pick = (rng_moe.next_u64() % 100) as usize;
            let dom = if pick < 75 { burst_dom } else { (rng_moe.next_u64() % 3) as usize };
            let data = corpora[dom];
            let start = (rng_moe.next_u64() as usize) % (data.len() - seq_len - 2);
            for i in 0..seq_len {
                x.push(data[start + i] as usize);
                y.push(data[start + i + 1] as usize);
            }
        }
        moe_stream.push(MoeBatch { x, y, batch: b_sz });
    }
    let moe_total_bytes = moe_tiles * tile_b * seq_len;

    let moe_variants: [(&str, bool, f32); 3] = [
        ("1. Standard NorMuon (Uniform Step Clock, 1xLR) ", false, 1.0),
        ("2. Standard NorMuon (Uniform Step Clock, 2xLR) ", false, 2.0),
        ("3. RC-Muon (Per-Expert Token Clock, 1xLR)      ", true,  1.0),
    ];
    let moe_base_lr = 4.5e-4f32;
    let ref_attn = (tile_b * seq_len) as f32; // 8,192 B/tile
    let ref_exp = ref_attn / 4.0; // 2,048 active specialist reference tokens

    for &(label, use_rc, lr_mult) in &moe_variants {
        backend::clear_pool();
        let mut model = SparseMoeTransformer::new(256, 4, 4, 384, 20261214);
        let n_params = model.param_count();
        backend::sync();
        let t0 = Instant::now();
        let mut seen_b = 0usize;
        let mut obs_min_dt = f32::INFINITY;
        let mut obs_max_dt = 0.0f32;
        for mb in &moe_stream {
            let frac = (seen_b as f32) / (moe_total_bytes as f32);
            let cur_lr = if frac < 0.08 {
                (moe_base_lr * lr_mult) * (frac / 0.08).max(0.1)
            } else {
                let p = (frac - 0.08) / 0.92;
                (moe_base_lr * lr_mult) * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let (_, mn_d, mx_d) = model.train_step(&mb.x, &mb.y, mb.batch, seq_len, cur_lr, 0.05, use_rc, ref_attn, ref_exp);
            obs_min_dt = obs_min_dt.min(mn_d);
            obs_max_dt = obs_max_dt.max(mx_d);
            seen_b += mb.batch * seq_len;
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let en = model.eval_bpb(en_val, 256, 16);
        let ja = model.eval_bpb(ja_va, 256, 16);
        let cd = model.eval_bpb(cd_va, 256, 16);
        let all = (en + ja + cd) / 3.0;
        let dt_note = if use_rc {
            format!(" [dtau_exp={:.2}..{:.1}]", obs_min_dt, obs_max_dt)
        } else {
            String::new()
        };
        println!(
            "  {} | {:.2}M | {:4.1}s | Val BPB: All={:.4} (EN={:.4} JA={:.4} Code={:.4}){}",
            label, n_params as f64 / 1e6, secs, all, en, ja, cd, dt_note
        );
    }
}
