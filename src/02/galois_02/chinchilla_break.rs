//! `Chinchilla-Breaker` Falsification & Scaling Arena (`src/02/galois_02/chinchilla_break.rs`):
//!
//! Empirically tests whether breaking Chinchilla's 3 core dense assumptions bends the
//! `FLOPs -> Unweighted Val BPB` and `Single-GPU Wall-Clock -> Unweighted Val BPB` Pareto frontier:
//!   1. **Memory-Compute Decoupling (`JointSparseEngram`, `+33.55M` $O(1)$ Sparse Params, `+1.5%` Active FLOPs)**:
//!      - `WordEngram` (`4 x 131,072 x 32 = 16.78M` sparse params): 1/2/3-word + particle-skipping `(W-3, W-1)`
//!        causal hashes, feeding both Pre-Trunk (`w_left`) and Post-Trunk (`z_word_d2`).
//!      - `ByteEngram` (`4 x 131,072 x 32 = 16.78M` sparse params): collision-free long-horizon (`N = 3, 5, 7, 10`
//!        prior UTF-8 bytes) surface memory.
//!      - DeepSeek-Engram-style Context-Compatibility Dot-Product Sigmoid Gate (`alpha = sigmoid(<h_ctx, K e>/sqrt(D) + b)`)
//!        suppressing hash collisions via multi-word `Spin-VO-RoPE` context, backed by Zero-Scan `O(batch)` GPU SparseAdam.
//!   2. **Data Scaling Exponent Break (`Rho-1` Word-Coherent Excess-Loss Selection)**:
//!      - Zero-CPU-sync GPU `Rho-1` soft-floor excess-loss selection (`Delta_w = L_student(w) - L_ref(w)`)
//!        over strictly unseen corpus chunks (`cursor >= 55,000`), preserving multi-byte UTF-8 codepoint integrity
//!        and unit per-sequence gradient normalization (`mean(w) == 1.000000`).
//!   3. **Uniform Compute Break (`Non-Collapsing Multi-Loop Dynamic Allocation`)**:
//!      - Stochastic multi-depth training (`R in {1, 2, 3}` with continuous `R=2/3` anchor supervision -> full `R=3`
//!        WSD cooldown) cutting mean core FLOPs/byte while avoiding `Coda` 1-loop lock-in.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::backend::{self, Buf};
use crate::model::Rng;

use super::blocks::clone_buf;
use super::cutter::TreeBatch;
use super::ffi::{self, G02RawDev, SparseEngramTable, TreeBatchDev};
use super::model::{Galois02Model, Galois02StepStats};
use super::spec::{resolve_preset, G02Param, Galois02Spec, SPEC_MICRO};
use super::train_wsd::{RealUtf8Corpus, StreamingUtf8Corpus};

/// Computes deterministic 64-bit SplitMix64/FNV-1a hashes for every Tier-2 word `0..tb.total_words`
/// strictly from that word's own UTF-8 bytes (`O(total_bytes)`, ~6 us for 16 KB).
pub fn compute_word_hashes_u64(tb: &TreeBatch) -> Vec<u64> {
    let nw = tb.total_words;
    let mut hashes = vec![0xcbf29ce484222325u64; nw];
    for i in 0..tb.total_bytes {
        let w = tb.byte_to_word[i] as usize;
        if w < nw {
            let mut h = hashes[w];
            h ^= tb.flat_bytes[i] as u64;
            h = h.wrapping_mul(0x100000001b3);
            hashes[w] = h;
        }
    }
    for h in &mut hashes {
        let mut z = (*h).wrapping_add(0x9E3779B97F4A7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        *h = z ^ (z >> 31);
    }
    hashes
}

pub struct ContextGatedProj {
    pub cat_dim: usize,
    pub out_dim: usize,
    pub norm_e: G02Param,
    pub norm_h: G02Param,
    pub w_k: G02Param,
    pub w_v: G02Param,
    pub b_gate: G02Param,
}

pub struct ContextGatedTape {
    pub e_norm: Buf,
    pub h_norm: Buf,
    pub k_proj: Buf,
    pub v_proj: Buf,
    pub alpha: Buf,
    pub n_ctx: usize,
    pub n_items: usize,
}

impl ContextGatedProj {
    pub fn new(
        cat_dim: usize,
        out_dim: usize,
        v_scale: f32,
        gate_init: f32,
        rng: &mut Rng,
    ) -> Self {
        let std_c = 1.0 / (cat_dim as f32).sqrt();
        Self {
            cat_dim,
            out_dim,
            norm_e: G02Param::vector_fill(cat_dim, 1.0),
            norm_h: G02Param::vector_fill(out_dim, 1.0),
            w_k: G02Param::matrix(out_dim, cat_dim, std_c, rng),
            w_v: G02Param::matrix(out_dim, cat_dim, v_scale * std_c, rng),
            b_gate: G02Param::vector_fill(1, gate_init),
        }
    }

    pub fn collect_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
        out.extend([
            &self.norm_e,
            &self.norm_h,
            &self.w_k,
            &self.w_v,
            &self.b_gate,
        ]);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
        out.extend([
            &mut self.norm_e,
            &mut self.norm_h,
            &mut self.w_k,
            &mut self.w_v,
            &mut self.b_gate,
        ]);
    }

    pub fn dense_param_count(&self) -> usize {
        self.cat_dim + self.out_dim + 2 * self.out_dim * self.cat_dim + 1
    }

    pub fn forward(
        &self,
        e_raw: &Buf,
        h_ctx: &Buf,
        parent_map: Option<&G02RawDev>,
        n_ctx: usize,
        n_items: usize,
        keep_tape: bool,
    ) -> (Buf, Option<ContextGatedTape>) {
        let e_norm = backend::rmsnorm(e_raw, &self.norm_e.w, n_items, self.cat_dim, 1e-6);
        let h_norm = backend::rmsnorm(h_ctx, &self.norm_h.w, n_ctx, self.out_dim, 1e-6);
        let k_proj = backend::linear(&e_norm, &self.w_k.w, n_items, self.cat_dim, self.out_dim);
        let v_proj = backend::linear(&e_norm, &self.w_v.w, n_items, self.cat_dim, self.out_dim);
        let (y_out, alpha_opt) = ffi::ctx_dot_gate_fwd(
            &h_norm,
            &k_proj,
            &v_proj,
            &self.b_gate.w,
            parent_map,
            n_items,
            self.out_dim,
            keep_tape,
        );
        let tape = alpha_opt.map(|alpha| ContextGatedTape {
            e_norm,
            h_norm,
            k_proj,
            v_proj,
            alpha,
            n_ctx,
            n_items,
        });
        (y_out, tape)
    }

    pub fn backward(
        &mut self,
        dy_out: &Buf,
        e_raw: &Buf,
        h_ctx: &Buf,
        parent_map: Option<&G02RawDev>,
        tp: &ContextGatedTape,
    ) -> (Buf, Buf) {
        let (dh_norm, dk_proj, dv_proj) = ffi::ctx_dot_gate_bwd(
            dy_out,
            &tp.h_norm,
            &tp.k_proj,
            &tp.v_proj,
            &tp.alpha,
            parent_map,
            &mut self.b_gate.g,
            tp.n_ctx,
            tp.n_items,
            self.out_dim,
        );
        let de_k = backend::linear_backward(
            &dk_proj,
            &tp.e_norm,
            &self.w_k.w,
            &mut self.w_k.g,
            tp.n_items,
            self.cat_dim,
            self.out_dim,
        );
        let de_v = backend::linear_backward(
            &dv_proj,
            &tp.e_norm,
            &self.w_v.w,
            &mut self.w_v.g,
            tp.n_items,
            self.cat_dim,
            self.out_dim,
        );
        let de_norm = backend::axpy(&de_k, &de_v, 1.0);
        let de_raw = backend::rmsnorm_backward(
            e_raw,
            &self.norm_e.w,
            &de_norm,
            &mut self.norm_e.g,
            tp.n_items,
            self.cat_dim,
            1e-6,
        );
        let dh_ctx = backend::rmsnorm_backward(
            h_ctx,
            &self.norm_h.w,
            &dh_norm,
            &mut self.norm_h.g,
            tp.n_ctx,
            self.out_dim,
            1e-6,
        );
        (de_raw, dh_ctx)
    }
}

pub struct JointSparseEngram {
    pub d_byte: usize,
    pub word_table: SparseEngramTable,
    pub byte_table: SparseEngramTable,
    pub pre_word_gate: ContextGatedProj,
    pub post_word_gate: ContextGatedProj,
    pub post_byte_gate: ContextGatedProj,
    last_act_w_pre: Option<Buf>,
    last_act_w_post: Option<Buf>,
    last_act_byte: Option<Buf>,
    last_nw: usize,
    last_nb: usize,
    pending_act_word: Vec<(Buf, usize)>,
    pending_act_byte: Vec<(Buf, usize)>,
}

pub struct JointEngramStepTape {
    pub w_left_orig: Buf,
    pub w_left_plus: Buf,
    pub e_w_pre: Buf,
    pub act_w_pre: Buf,
    pub pre_tp: ContextGatedTape,

    pub z_word_orig: Buf,
    pub z_word_plus: Buf,
    pub e_w_post: Buf,
    pub act_w_post: Buf,
    pub post_w_tp: ContextGatedTape,

    pub e_byte: Buf,
    pub act_byte: Buf,
    pub post_b_tp: ContextGatedTape,
    pub drop_seed: u64,
    pub p_local_drop: f32,
}

impl JointSparseEngram {
    pub fn new(d_byte: usize, slots_per_head: usize, d_eng: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed ^ 0x517C_C1B7_2722_0A95);
        let word_table = SparseEngramTable::new(slots_per_head, d_eng, 0.05, seed ^ 0x1111_2222);
        let byte_table = SparseEngramTable::new(slots_per_head, d_eng, 0.05, seed ^ 0x3333_4444);
        let cat = 4 * d_eng;
        let pre_word_gate = ContextGatedProj::new(cat, d_byte, 0.25, -1.0, &mut rng);
        let post_word_gate = ContextGatedProj::new(cat, d_byte, 0.25, -1.0, &mut rng);
        let post_byte_gate = ContextGatedProj::new(cat, d_byte, 0.25, -1.0, &mut rng);
        Self {
            d_byte,
            word_table,
            byte_table,
            pre_word_gate,
            post_word_gate,
            post_byte_gate,
            last_act_w_pre: None,
            last_act_w_post: None,
            last_act_byte: None,
            last_nw: 0,
            last_nb: 0,
            pending_act_word: Vec::new(),
            pending_act_byte: Vec::new(),
        }
    }

    pub fn sparse_param_count(&self) -> usize {
        self.word_table.total_params() + self.byte_table.total_params()
    }

    pub fn dense_param_count(&self) -> usize {
        self.pre_word_gate.dense_param_count()
            + self.post_word_gate.dense_param_count()
            + self.post_byte_gate.dense_param_count()
    }

    pub fn extra_gflops_per_byte(&self) -> f64 {
        let word_dense =
            self.pre_word_gate.dense_param_count() + self.post_word_gate.dense_param_count();
        let byte_dense = self.post_byte_gate.dense_param_count();
        6.0 * ((byte_dense as f64) / 1.0 + (word_dense as f64) / 4.20) / 1e9
    }

    pub fn collect_dense_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
        self.pre_word_gate.collect_params(out);
        self.post_word_gate.collect_params(out);
        self.post_byte_gate.collect_params(out);
    }

    pub fn collect_dense_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
        self.pre_word_gate.collect_params_mut(out);
        self.post_word_gate.collect_params_mut(out);
        self.post_byte_gate.collect_params_mut(out);
    }

    pub fn zero_dense_grad(&mut self) {
        let mut ps = Vec::new();
        self.collect_dense_params_mut(&mut ps);
        let mut gs: Vec<&mut Buf> = ps.iter_mut().map(|p| &mut p.g).collect();
        backend::multi_zero_grad(&mut gs);
        self.pending_act_word.clear();
        self.pending_act_byte.clear();
    }

    pub fn zero_all_grad_including_sparse(&mut self) {
        self.zero_dense_grad();
        self.word_table.zero_grad_all();
        self.byte_table.zero_grad_all();
    }

    /// Resets dense `RC-Muon/AdamW` moments and both sparse `O(1)` Engram `m, v, upd_count` states
    /// for clean Stage-2 SFT / Stage-3 DPO post-training while preserving all learned weights `w`.
    pub fn reset_optimizer_moments(&mut self) {
        let mut ps = Vec::new();
        self.collect_dense_params_mut(&mut ps);
        for p in ps {
            let nm = p.m.len();
            let nv = p.v.len();
            p.m = Buf::zeros(nm);
            p.v = Buf::zeros(nv);
        }
        for tbl in [&mut self.word_table, &mut self.byte_table] {
            let (tw, mut tm, mut tv, mut tupd) = tbl.dump_state();
            tm.fill(0.0);
            tv.fill(0.0);
            tupd.fill(0);
            tbl.load_state(&tw, &tm, &tv, &tupd);
        }
        self.pending_act_word.clear();
        self.pending_act_byte.clear();
        self.last_act_w_pre = None;
        self.last_act_w_post = None;
        self.last_act_byte = None;
    }

    pub fn step_sparse_tables(&mut self, cur_step: u32, base_lr: f32, wd: f32) {
        self.step_sparse_tables_dtau(cur_step, base_lr, wd, 1.0);
    }

    /// Companion `.engram.ckpt` file path paired with `<model>.galois02.ckpt`.
    pub fn companion_path(model_ckpt_path: &Path) -> PathBuf {
        let mut p = model_ckpt_path.as_os_str().to_os_string();
        p.push(".engram");
        PathBuf::from(p)
    }

    /// Atomically serializes `JointSparseEngram` (dense `ContextGatedProj` params + `RC-Muon/AdamW` moments
    /// AND both CUDA `SparseEngramTable` `w, m, v, upd_count` buffers) via `.tmp` rename.
    pub fn save_checkpoint(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("engram.tmp");
        {
            let mut w = BufWriter::new(File::create(&tmp)?);
            w.write_all(b"GAL02ENG")?;
            w.write_all(&1u32.to_le_bytes())?;
            w.write_all(&(self.d_byte as u64).to_le_bytes())?;
            w.write_all(&(self.word_table.slots_per_head as u64).to_le_bytes())?;
            w.write_all(&(self.word_table.d_eng as u64).to_le_bytes())?;

            let mut dense_ps = Vec::new();
            self.collect_dense_params(&mut dense_ps);
            w.write_all(&(dense_ps.len() as u64).to_le_bytes())?;
            let write_f32s = |w: &mut BufWriter<File>, s: &[f32]| -> std::io::Result<()> {
                w.write_all(&(s.len() as u64).to_le_bytes())?;
                let bytes =
                    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
                w.write_all(bytes)
            };
            let write_u32s = |w: &mut BufWriter<File>, s: &[u32]| -> std::io::Result<()> {
                w.write_all(&(s.len() as u64).to_le_bytes())?;
                let bytes =
                    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
                w.write_all(bytes)
            };
            for p in dense_ps {
                write_f32s(&mut w, &p.w.to_vec())?;
                write_f32s(&mut w, &p.m.to_vec())?;
                write_f32s(&mut w, &p.v.to_vec())?;
            }
            for tbl in [&self.word_table, &self.byte_table] {
                let (tw, tm, tv, tupd) = tbl.dump_state();
                write_f32s(&mut w, &tw)?;
                write_f32s(&mut w, &tm)?;
                write_f32s(&mut w, &tv)?;
                write_u32s(&mut w, &tupd)?;
            }
            w.flush()?;
        }
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load_checkpoint(path: &Path) -> std::io::Result<Self> {
        let mut r = BufReader::new(File::open(path)?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != b"GAL02ENG" {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Invalid JointSparseEngram checkpoint magic",
            ));
        }
        let mut b4 = [0u8; 4];
        r.read_exact(&mut b4)?;
        let ver = u32::from_le_bytes(b4);
        if ver != 1 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Unsupported JointSparseEngram checkpoint version {}", ver),
            ));
        }
        let read_u64_l = |r: &mut BufReader<File>| -> std::io::Result<u64> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b))
        };
        let read_f32s = |r: &mut BufReader<File>| -> std::io::Result<Vec<f32>> {
            let n = read_u64_l(r)? as usize;
            let mut v = vec![0.0f32; n];
            let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
            r.read_exact(bytes)?;
            Ok(v)
        };
        let read_u32s = |r: &mut BufReader<File>| -> std::io::Result<Vec<u32>> {
            let n = read_u64_l(r)? as usize;
            let mut v = vec![0u32; n];
            let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
            r.read_exact(bytes)?;
            Ok(v)
        };

        let d_byte = read_u64_l(&mut r)? as usize;
        let slots = read_u64_l(&mut r)? as usize;
        let d_eng = read_u64_l(&mut r)? as usize;
        let mut eng = Self::new(d_byte, slots, d_eng, 42);

        let n_dense = read_u64_l(&mut r)? as usize;
        let mut dense_ps = Vec::new();
        eng.collect_dense_params_mut(&mut dense_ps);
        if n_dense != dense_ps.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "JointSparseEngram dense gate parameter count mismatch",
            ));
        }
        for p in &mut dense_ps {
            let wv = read_f32s(&mut r)?;
            let mv = read_f32s(&mut r)?;
            let vv = read_f32s(&mut r)?;
            p.w = Buf::from_slice(&wv);
            p.m = Buf::from_slice(&mv);
            p.v = Buf::from_slice(&vv[..p.v.len()]);
        }
        drop(dense_ps);

        for tbl in [&mut eng.word_table, &mut eng.byte_table] {
            let tw = read_f32s(&mut r)?;
            let tm = read_f32s(&mut r)?;
            let tv = read_f32s(&mut r)?;
            let tupd = read_u32s(&mut r)?;
            tbl.load_state(&tw, &tm, &tv, &tupd);
        }
        backend::sync();
        Ok(eng)
    }

    pub fn step_sparse_tables_dtau(&mut self, cur_step: u32, base_lr: f32, wd: f32, dtau: f32) {
        self.step_sparse_tables_dtau_trust(cur_step, base_lr, wd, dtau, 1.0);
    }

    pub fn step_sparse_tables_dtau_trust(
        &mut self,
        cur_step: u32,
        base_lr: f32,
        wd: f32,
        dtau: f32,
        trust_scale: f32,
    ) {
        let dt = dtau.clamp(1e-3, 64.0);
        let lr_dt = if dt == 1.0 {
            1.0
        } else {
            dt.sqrt() * trust_scale
        };
        let sparse_lr = base_lr * 3.0 * lr_dt;
        let sparse_wd = wd * 0.10 * (dt / lr_dt.max(1e-6));
        if !self.pending_act_word.is_empty() || !self.pending_act_byte.is_empty() {
            for (act_w, n_refs) in self.pending_act_word.drain(..) {
                self.word_table.step_sparse_adamw(
                    &act_w, n_refs, cur_step, sparse_lr, sparse_wd, 0.90, 0.98, 1.0,
                );
            }
            for (act_b, n_refs) in self.pending_act_byte.drain(..) {
                self.byte_table.step_sparse_adamw(
                    &act_b, n_refs, cur_step, sparse_lr, sparse_wd, 0.90, 0.98, 1.0,
                );
            }
            return;
        }
        if let Some(ref act_pre) = self.last_act_w_pre {
            self.word_table.step_sparse_adamw(
                act_pre,
                4 * self.last_nw,
                cur_step,
                sparse_lr,
                sparse_wd,
                0.90,
                0.98,
                1.0,
            );
        }
        if let Some(ref act_post) = self.last_act_w_post {
            self.word_table.step_sparse_adamw(
                act_post,
                4 * self.last_nw,
                cur_step,
                sparse_lr,
                sparse_wd,
                0.90,
                0.98,
                1.0,
            );
        }
        if let Some(ref act_b) = self.last_act_byte {
            self.byte_table.step_sparse_adamw(
                act_b,
                4 * self.last_nb,
                cur_step,
                sparse_lr,
                sparse_wd,
                0.90,
                0.98,
                1.0,
            );
        }
    }
}

/// Unified Forward (and optional Backward) pass supporting any combination of:
///   - `engram_opt`: `JointSparseEngram` (`+33.55M` $O(1)$ Sparse Memory)
///   - `rho1_ref_opt`: `(d_ref_nll_u8, keep_frac, w_floor)` GPU Word-Coherent `Rho-1` Excess-Loss
#[allow(clippy::too_many_arguments)]
pub fn forward_backward_chinchilla_step(
    model: &mut Galois02Model,
    engram_opt: Option<&mut JointSparseEngram>,
    seqs: &[&[u8]],
    r_loops: usize,
    drop_seed: u64,
    p_local_drop: f32,
    rho1_ref_opt: Option<(&G02RawDev, f32, f32)>,
    compute_grad: bool,
    collect_telemetry: bool,
) -> Galois02StepStats {
    forward_backward_chinchilla_microstep(
        model,
        engram_opt,
        seqs,
        r_loops,
        drop_seed,
        p_local_drop,
        rho1_ref_opt,
        1.0,
        compute_grad,
        collect_telemetry,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_backward_chinchilla_microstep(
    model: &mut Galois02Model,
    mut engram_opt: Option<&mut JointSparseEngram>,
    seqs: &[&[u8]],
    r_loops: usize,
    drop_seed: u64,
    p_local_drop: f32,
    rho1_ref_opt: Option<(&G02RawDev, f32, f32)>,
    grad_mult: f32,
    compute_grad: bool,
    collect_telemetry: bool,
) -> Galois02StepStats {
    let tb = TreeBatch::from_sequences(seqs);
    let tdev = TreeBatchDev::upload(&tb);
    let nw = tb.total_words;
    let nb = tb.total_bytes;

    let d_w_hashes_opt = if engram_opt.is_some() {
        let wh = compute_word_hashes_u64(&tb);
        Some(G02RawDev::from_u64(&wh))
    } else {
        None
    };

    // 1. ByteWing Left
    let (x_byte_left, w_left, bw_l_opt) = model.byte_wing.forward_left(&tb, &tdev, compute_grad);

    // 2. Optional Pre-Trunk WordEngram (`mode_shifted = false` on completed words `u`)
    let (w_left_in, pre_parts_opt) =
        if let (Some(eng), Some(ref d_wh)) = (engram_opt.as_deref(), d_w_hashes_opt.as_ref()) {
            let (e_w_pre, act_w_pre) = eng.word_table.forward_word4(
                d_wh,
                &tdev.seq_word_offs,
                tb.batch_size,
                nw,
                false,
                compute_grad,
            );
            let (dy_pre, pre_tp) =
                eng.pre_word_gate
                    .forward(&e_w_pre, &w_left, None, nw, nw, compute_grad);
            let w_plus = backend::axpy(&w_left, &dy_pre, 1.0);
            let saved = if compute_grad {
                Some((
                    clone_buf(&w_left),
                    clone_buf(&w_plus),
                    e_w_pre,
                    act_w_pre.expect("act_w_pre"),
                    pre_tp.expect("pre_tp"),
                ))
            } else {
                None
            };
            (w_plus, saved)
        } else {
            (w_left, None)
        };

    // 3. WordTrunk (`r_loops`)
    let (z_word_d2, z_byte_slot_d2, t3_opt, mut trunk_telem) = model.tier3.forward(
        &w_left_in,
        &tb,
        &tdev,
        r_loops,
        compute_grad,
        collect_telemetry,
    );

    // 4. Optional Post-Trunk WordEngram (`mode_shifted = true`) + Long-Horizon ByteEngram (`N=3,5,7,10`)
    let (z_word_in, z_byte_slot_in, eng_tape_opt) =
        if let (Some(eng), Some(ref d_wh)) = (engram_opt.as_deref(), d_w_hashes_opt.as_ref()) {
            let (e_w_post, act_w_post) = eng.word_table.forward_word4(
                d_wh,
                &tdev.seq_word_offs,
                tb.batch_size,
                nw,
                true,
                compute_grad,
            );
            let (dy_post_w, post_w_tp) =
                eng.post_word_gate
                    .forward(&e_w_post, &z_word_d2, None, nw, nw, compute_grad);
            let zw_plus = backend::axpy(&z_word_d2, &dy_post_w, 1.0);

            let (e_byte, act_byte) = eng.byte_table.forward_byte4_long(
                &tdev.targets_u8,
                &tdev.seq_byte_offs,
                tb.batch_size,
                nb,
                compute_grad,
            );
            let (dy_post_b_raw, post_b_tp) = eng.post_byte_gate.forward(
                &e_byte,
                &zw_plus,
                Some(&tdev.byte_to_word),
                nw,
                nb,
                compute_grad,
            );
            let dy_post_b = if drop_seed != 0 && p_local_drop > 0.0 {
                ffi::word_dropout_scale(
                    &dy_post_b_raw,
                    &tdev.byte_to_word,
                    drop_seed,
                    p_local_drop,
                    nb,
                    eng.d_byte,
                )
            } else {
                dy_post_b_raw
            };
            let zb_plus = backend::axpy(&z_byte_slot_d2, &dy_post_b, 1.0);

            let full_tp = if let Some((w_orig, w_plus, e_pre, act_pre, pre_tp)) = pre_parts_opt {
                Some(JointEngramStepTape {
                    w_left_orig: w_orig,
                    w_left_plus: w_plus,
                    e_w_pre: e_pre,
                    act_w_pre: act_pre,
                    pre_tp,
                    z_word_orig: z_word_d2,
                    z_word_plus: clone_buf(&zw_plus),
                    e_w_post,
                    act_w_post: act_w_post.expect("act_w_post"),
                    post_w_tp: post_w_tp.expect("post_w_tp"),
                    e_byte,
                    act_byte: act_byte.expect("act_byte"),
                    post_b_tp: post_b_tp.expect("post_b_tp"),
                    drop_seed,
                    p_local_drop,
                })
            } else {
                None
            };
            (zw_plus, zb_plus, full_tp)
        } else {
            (z_word_d2, z_byte_slot_d2, None)
        };

    // 5. ByteWing Right + Loss (Standard Nibble-DFA CE or GPU Word-Coherent `Rho-1` Excess-Loss)
    let (eval_bpb, bw_r_opt) = if let Some((d_ref_u8, keep_frac, w_floor)) = rho1_ref_opt {
        model.byte_wing.forward_right_rho1_loss_gpu(
            &x_byte_left,
            &w_left_in,
            &z_word_in,
            &z_byte_slot_in,
            &tb,
            &tdev,
            d_ref_u8,
            keep_frac,
            w_floor,
            drop_seed,
            p_local_drop,
            compute_grad,
            compute_grad,
        )
    } else {
        model.byte_wing.forward_right_loss_scaled(
            &x_byte_left,
            &w_left_in,
            &z_word_in,
            &z_byte_slot_in,
            &tb,
            &tdev,
            drop_seed,
            p_local_drop,
            true,
            grad_mult,
            compute_grad,
        )
    };

    if !compute_grad {
        return Galois02StepStats {
            bpb: eval_bpb,
            avg_b_per_char: 1.0,
            avg_b_per_word: tb.avg_bytes_per_word(),
            avg_b_per_macro: tb.avg_bytes_per_word(),
            trunk: trunk_telem,
        };
    }

    // 6. Full Analytical Backward Pass
    let bw_l = bw_l_opt.expect("bw_l tape");
    let mut t3 = t3_opt.expect("t3 tape");
    let bw_r = bw_r_opt.expect("bw_r tape");

    let (dz_word_in, dz_byte_slot_in, dw_left_from_r, dx_byte_left_skip) = model
        .byte_wing
        .backward_right(&w_left_in, &bw_r, &tb, &tdev);
    drop(bw_r);

    let (dz_word_t3, dz_byte_slot_t3, pre_bwd_opt) =
        if let (Some(eng), Some(etp)) = (engram_opt.as_deref_mut(), eng_tape_opt) {
            // Post-Byte Gate backward
            let dy_post_b_raw = if etp.drop_seed != 0 && etp.p_local_drop > 0.0 {
                ffi::word_dropout_scale(
                    &dz_byte_slot_in,
                    &tdev.byte_to_word,
                    etp.drop_seed,
                    etp.p_local_drop,
                    nb,
                    eng.d_byte,
                )
            } else {
                clone_buf(&dz_byte_slot_in)
            };
            let (de_byte, dzw_from_bgate) = eng.post_byte_gate.backward(
                &dy_post_b_raw,
                &etp.e_byte,
                &etp.z_word_plus,
                Some(&tdev.byte_to_word),
                &etp.post_b_tp,
            );
            eng.byte_table.backward_saved(&de_byte, &etp.act_byte, nb);

            // Post-Word Gate backward
            let dzw_plus_tot = backend::axpy(&dz_word_in, &dzw_from_bgate, 1.0);
            let (de_w_post, dzw_from_wgate) = eng.post_word_gate.backward(
                &dzw_plus_tot,
                &etp.e_w_post,
                &etp.z_word_orig,
                None,
                &etp.post_w_tp,
            );
            eng.word_table
                .backward_saved(&de_w_post, &etp.act_w_post, nw);
            let dzw_orig = backend::axpy(&dzw_plus_tot, &dzw_from_wgate, 1.0);

            eng.pending_act_word
                .push((clone_buf(&etp.act_w_post), 4 * nw));
            eng.pending_act_byte
                .push((clone_buf(&etp.act_byte), 4 * nb));
            eng.last_act_w_post = Some(etp.act_w_post);
            eng.last_act_byte = Some(etp.act_byte);
            eng.last_nw = nw;
            eng.last_nb = nb;

            (
                dzw_orig,
                dz_byte_slot_in,
                Some((
                    etp.w_left_orig,
                    etp.w_left_plus,
                    etp.e_w_pre,
                    etp.act_w_pre,
                    etp.pre_tp,
                )),
            )
        } else {
            (dz_word_in, dz_byte_slot_in, None)
        };

    let dw_left_from_t3 = model.tier3.backward(
        &dz_word_t3,
        &dz_byte_slot_t3,
        &w_left_in,
        &mut t3,
        &tb,
        &tdev,
    );
    drop(t3);
    let dw_left_in_total = backend::axpy(&dw_left_from_r, &dw_left_from_t3, 1.0);

    let dw_left_final = if let (Some(eng), Some((w_orig, _w_plus, e_pre, act_pre, pre_tp))) =
        (engram_opt, pre_bwd_opt)
    {
        let (de_w_pre, dw_from_pre_gate) =
            eng.pre_word_gate
                .backward(&dw_left_in_total, &e_pre, &w_orig, None, &pre_tp);
        eng.word_table.backward_saved(&de_w_pre, &act_pre, nw);
        eng.pending_act_word.push((clone_buf(&act_pre), 4 * nw));
        eng.last_act_w_pre = Some(act_pre);
        backend::axpy(&dw_left_in_total, &dw_from_pre_gate, 1.0)
    } else {
        dw_left_in_total
    };

    model
        .byte_wing
        .backward_left(&dw_left_final, &dx_byte_left_skip, &bw_l, &tb, &tdev);

    let total_nll = if collect_telemetry {
        ffi::read_last_nll()
    } else {
        0.0
    };
    let bpb = if collect_telemetry {
        total_nll / ((nb.max(1) as f64) * std::f64::consts::LN_2)
    } else {
        0.0
    };
    let (mean_util, per_blk_util) = if collect_telemetry {
        ffi::read_expert_util_blocks(model.tier3.core_blocks.len())
    } else {
        ([0.25; 4], vec![[0.25; 4]; model.tier3.core_blocks.len()])
    };
    trunk_telem.expert_util = mean_util;
    trunk_telem.per_blk_expert_util = per_blk_util;

    Galois02StepStats {
        bpb,
        avg_b_per_char: 1.0,
        avg_b_per_word: tb.avg_bytes_per_word(),
        avg_b_per_macro: tb.avg_bytes_per_word(),
        trunk: trunk_telem,
    }
}

/// Evaluates normalized 256-way conditional byte log-probabilities across a single sequence WITH `JointSparseEngram`.
pub fn forward_logprobs256_with_engram(
    model: &Galois02Model,
    eng: &JointSparseEngram,
    seq: &[u8],
    r_loops: usize,
) -> Vec<[f32; 256]> {
    let tb = TreeBatch::from_sequences(&[seq]);
    let tdev = TreeBatchDev::upload(&tb);
    let nw = tb.total_words;
    let nb = tb.total_bytes;
    let wh = compute_word_hashes_u64(&tb);
    let d_wh = G02RawDev::from_u64(&wh);

    let (x_byte_left, w_left, _) = model.byte_wing.forward_left(&tb, &tdev, false);
    let (e_w_pre, _) =
        eng.word_table
            .forward_word4(&d_wh, &tdev.seq_word_offs, 1, nw, false, false);
    let (dy_pre, _) = eng
        .pre_word_gate
        .forward(&e_w_pre, &w_left, None, nw, nw, false);
    let w_left_in = backend::axpy(&w_left, &dy_pre, 1.0);

    let (z_word_d2, z_byte_slot_d2, _, _) = model
        .tier3
        .forward(&w_left_in, &tb, &tdev, r_loops, false, false);

    let (e_w_post, _) =
        eng.word_table
            .forward_word4(&d_wh, &tdev.seq_word_offs, 1, nw, true, false);
    let (dy_post_w, _) = eng
        .post_word_gate
        .forward(&e_w_post, &z_word_d2, None, nw, nw, false);
    let zw_plus = backend::axpy(&z_word_d2, &dy_post_w, 1.0);

    let (e_byte, _) =
        eng.byte_table
            .forward_byte4_long(&tdev.targets_u8, &tdev.seq_byte_offs, 1, nb, false);
    let (dy_post_b, _) =
        eng.post_byte_gate
            .forward(&e_byte, &zw_plus, Some(&tdev.byte_to_word), nw, nb, false);
    let zb_plus = backend::axpy(&z_byte_slot_d2, &dy_post_b, 1.0);

    let lp_flat = model
        .byte_wing
        .forward_right_logprobs256(&x_byte_left, &w_left_in, &zw_plus, &zb_plus, &tb, &tdev)
        .to_vec();
    let mut out = Vec::with_capacity(nb);
    for i in 0..nb {
        let mut row = [0.0f32; 256];
        row.copy_from_slice(&lp_flat[i * 256..(i + 1) * 256]);
        out.push(row);
    }
    out
}

/// Runs a Chinchilla-Breaker forward pass (`CoarseTopKMoEFFN` + optional `JointSparseEngram`)
/// with custom per-byte loss/gradient weights (`scale_fn`), executing full analytical GPU backward
/// through both `Galois02Model` and `JointSparseEngram` (accumulating active sparse row refs into
/// `pending_act_word` / `pending_act_byte` across micro-batches) when `compute_grad == true`.
#[allow(clippy::too_many_arguments)]
pub fn forward_custom_batch_chinchilla<F>(
    model: &mut Galois02Model,
    mut engram_opt: Option<&mut JointSparseEngram>,
    seqs: &[&[u8]],
    r_loops: usize,
    drop_seed: u64,
    p_local_drop: f32,
    compute_grad: bool,
    scale_fn: F,
) -> (TreeBatch, Vec<f64>)
where
    F: FnOnce(&TreeBatch, &[f64]) -> Vec<f32>,
{
    let tb = TreeBatch::from_sequences(seqs);
    let tdev = TreeBatchDev::upload(&tb);
    let nw = tb.total_words;
    let nb = tb.total_bytes;

    let d_w_hashes_opt = if engram_opt.is_some() {
        let wh = compute_word_hashes_u64(&tb);
        Some(G02RawDev::from_u64(&wh))
    } else {
        None
    };

    let (x_byte_left, w_left, bw_l_opt) = model.byte_wing.forward_left(&tb, &tdev, compute_grad);

    let (w_left_in, pre_parts_opt) =
        if let (Some(eng), Some(ref d_wh)) = (engram_opt.as_deref(), d_w_hashes_opt.as_ref()) {
            let (e_w_pre, act_w_pre) = eng.word_table.forward_word4(
                d_wh,
                &tdev.seq_word_offs,
                tb.batch_size,
                nw,
                false,
                compute_grad,
            );
            let (dy_pre, pre_tp) =
                eng.pre_word_gate
                    .forward(&e_w_pre, &w_left, None, nw, nw, compute_grad);
            let w_plus = backend::axpy(&w_left, &dy_pre, 1.0);
            let saved = if compute_grad {
                Some((
                    clone_buf(&w_left),
                    clone_buf(&w_plus),
                    e_w_pre,
                    act_w_pre.expect("act_w_pre"),
                    pre_tp.expect("pre_tp"),
                ))
            } else {
                None
            };
            (w_plus, saved)
        } else {
            (w_left, None)
        };

    let (z_word_d2, z_byte_slot_d2, t3_opt, _) =
        model
            .tier3
            .forward(&w_left_in, &tb, &tdev, r_loops, compute_grad, false);

    let (z_word_in, z_byte_slot_in, eng_tape_opt) =
        if let (Some(eng), Some(ref d_wh)) = (engram_opt.as_deref(), d_w_hashes_opt.as_ref()) {
            let (e_w_post, act_w_post) = eng.word_table.forward_word4(
                d_wh,
                &tdev.seq_word_offs,
                tb.batch_size,
                nw,
                true,
                compute_grad,
            );
            let (dy_post_w, post_w_tp) =
                eng.post_word_gate
                    .forward(&e_w_post, &z_word_d2, None, nw, nw, compute_grad);
            let zw_plus = backend::axpy(&z_word_d2, &dy_post_w, 1.0);

            let (e_byte, act_byte) = eng.byte_table.forward_byte4_long(
                &tdev.targets_u8,
                &tdev.seq_byte_offs,
                tb.batch_size,
                nb,
                compute_grad,
            );
            let (dy_post_b_raw, post_b_tp) = eng.post_byte_gate.forward(
                &e_byte,
                &zw_plus,
                Some(&tdev.byte_to_word),
                nw,
                nb,
                compute_grad,
            );
            let dy_post_b = if drop_seed != 0 && p_local_drop > 0.0 {
                ffi::word_dropout_scale(
                    &dy_post_b_raw,
                    &tdev.byte_to_word,
                    drop_seed,
                    p_local_drop,
                    nb,
                    eng.d_byte,
                )
            } else {
                dy_post_b_raw
            };
            let zb_plus = backend::axpy(&z_byte_slot_d2, &dy_post_b, 1.0);

            let full_tp = if let Some((w_orig, w_plus, e_pre, act_pre, pre_tp)) = pre_parts_opt {
                Some(JointEngramStepTape {
                    w_left_orig: w_orig,
                    w_left_plus: w_plus,
                    e_w_pre: e_pre,
                    act_w_pre: act_pre,
                    pre_tp,
                    z_word_orig: z_word_d2,
                    z_word_plus: clone_buf(&zw_plus),
                    e_w_post,
                    act_w_post: act_w_post.expect("act_w_post"),
                    post_w_tp: post_w_tp.expect("post_w_tp"),
                    e_byte,
                    act_byte: act_byte.expect("act_byte"),
                    post_b_tp: post_b_tp.expect("post_b_tp"),
                    drop_seed,
                    p_local_drop,
                })
            } else {
                None
            };
            (zw_plus, zb_plus, full_tp)
        } else {
            (z_word_d2, z_byte_slot_d2, None)
        };

    let tb_ref = &tb;
    let (nll_bytes, bw_r_opt) = model.byte_wing.forward_right_custom_loss(
        &x_byte_left,
        &w_left_in,
        &z_word_in,
        &z_byte_slot_in,
        &tb,
        &tdev,
        drop_seed,
        p_local_drop,
        compute_grad,
        |nlls| scale_fn(tb_ref, nlls),
    );

    if compute_grad {
        let bw_l = bw_l_opt.expect("bw_l tape");
        let mut t3 = t3_opt.expect("t3 tape");
        let bw_r = bw_r_opt.expect("bw_r tape");

        let (dz_word_in, dz_byte_slot_in, dw_left_from_r, dx_byte_left_skip) = model
            .byte_wing
            .backward_right(&w_left_in, &bw_r, &tb, &tdev);
        drop(bw_r);

        let (dz_word_t3, dz_byte_slot_t3, pre_bwd_opt) =
            if let (Some(eng), Some(etp)) = (engram_opt.as_deref_mut(), eng_tape_opt) {
                let dy_post_b_raw = if etp.drop_seed != 0 && etp.p_local_drop > 0.0 {
                    ffi::word_dropout_scale(
                        &dz_byte_slot_in,
                        &tdev.byte_to_word,
                        etp.drop_seed,
                        etp.p_local_drop,
                        nb,
                        eng.d_byte,
                    )
                } else {
                    clone_buf(&dz_byte_slot_in)
                };
                let (de_byte, dzw_from_bgate) = eng.post_byte_gate.backward(
                    &dy_post_b_raw,
                    &etp.e_byte,
                    &etp.z_word_plus,
                    Some(&tdev.byte_to_word),
                    &etp.post_b_tp,
                );
                eng.byte_table.backward_saved(&de_byte, &etp.act_byte, nb);

                let dzw_plus_tot = backend::axpy(&dz_word_in, &dzw_from_bgate, 1.0);
                let (de_w_post, dzw_from_wgate) = eng.post_word_gate.backward(
                    &dzw_plus_tot,
                    &etp.e_w_post,
                    &etp.z_word_orig,
                    None,
                    &etp.post_w_tp,
                );
                eng.word_table
                    .backward_saved(&de_w_post, &etp.act_w_post, nw);
                let dzw_orig = backend::axpy(&dzw_plus_tot, &dzw_from_wgate, 1.0);

                eng.pending_act_word
                    .push((clone_buf(&etp.act_w_post), 4 * nw));
                eng.pending_act_byte
                    .push((clone_buf(&etp.act_byte), 4 * nb));
                eng.last_act_w_post = Some(etp.act_w_post);
                eng.last_act_byte = Some(etp.act_byte);
                eng.last_nw = nw;
                eng.last_nb = nb;

                (
                    dzw_orig,
                    dz_byte_slot_in,
                    Some((
                        etp.w_left_orig,
                        etp.w_left_plus,
                        etp.e_w_pre,
                        etp.act_w_pre,
                        etp.pre_tp,
                    )),
                )
            } else {
                (dz_word_in, dz_byte_slot_in, None)
            };

        let dw_left_from_t3 = model.tier3.backward(
            &dz_word_t3,
            &dz_byte_slot_t3,
            &w_left_in,
            &mut t3,
            &tb,
            &tdev,
        );
        drop(t3);
        let dw_left_in_total = backend::axpy(&dw_left_from_r, &dw_left_from_t3, 1.0);

        let dw_left_final = if let (Some(eng), Some((w_orig, _w_plus, e_pre, act_pre, pre_tp))) =
            (engram_opt, pre_bwd_opt)
        {
            let (de_w_pre, dw_from_pre_gate) =
                eng.pre_word_gate
                    .backward(&dw_left_in_total, &e_pre, &w_orig, None, &pre_tp);
            eng.word_table.backward_saved(&de_w_pre, &act_pre, nw);
            eng.pending_act_word.push((clone_buf(&act_pre), 4 * nw));
            eng.last_act_w_pre = Some(act_pre);
            backend::axpy(&dw_left_in_total, &dw_from_pre_gate, 1.0)
        } else {
            dw_left_in_total
        };

        model
            .byte_wing
            .backward_left(&dw_left_final, &dx_byte_left_skip, &bw_l, &tb, &tdev);
    }

    (tb, nll_bytes)
}

/// Evaluates normalized 256-way conditional byte log-probabilities at the LAST byte position
/// of each sequence in `seqs`, supporting optional `JointSparseEngram` and VRAM-safe chunking.
pub fn forward_last_logprobs256_batch_chinchilla(
    model: &Galois02Model,
    engram_opt: Option<&JointSparseEngram>,
    seqs: &[&[u8]],
    r_loops: usize,
) -> Vec<[f32; 256]> {
    let chunk_sz = if model.spec.d3 >= 768 { 4 } else { 16 };
    let mut out = Vec::with_capacity(seqs.len());
    for sub in seqs.chunks(chunk_sz) {
        if let Some(eng) = engram_opt {
            let tb = TreeBatch::from_sequences(sub);
            let tdev = TreeBatchDev::upload(&tb);
            let nw = tb.total_words;
            let nb = tb.total_bytes;
            let wh = compute_word_hashes_u64(&tb);
            let d_wh = G02RawDev::from_u64(&wh);

            let (x_byte_left, w_left, _) = model.byte_wing.forward_left(&tb, &tdev, false);
            let (e_w_pre, _) = eng.word_table.forward_word4(
                &d_wh,
                &tdev.seq_word_offs,
                tb.batch_size,
                nw,
                false,
                false,
            );
            let (dy_pre, _) = eng
                .pre_word_gate
                .forward(&e_w_pre, &w_left, None, nw, nw, false);
            let w_left_in = backend::axpy(&w_left, &dy_pre, 1.0);

            let (z_word_d2, z_byte_slot_d2, _, _) = model
                .tier3
                .forward(&w_left_in, &tb, &tdev, r_loops, false, false);

            let (e_w_post, _) = eng.word_table.forward_word4(
                &d_wh,
                &tdev.seq_word_offs,
                tb.batch_size,
                nw,
                true,
                false,
            );
            let (dy_post_w, _) = eng
                .post_word_gate
                .forward(&e_w_post, &z_word_d2, None, nw, nw, false);
            let zw_plus = backend::axpy(&z_word_d2, &dy_post_w, 1.0);

            let (e_byte, _) = eng.byte_table.forward_byte4_long(
                &tdev.targets_u8,
                &tdev.seq_byte_offs,
                tb.batch_size,
                nb,
                false,
            );
            let (dy_post_b, _) = eng.post_byte_gate.forward(
                &e_byte,
                &zw_plus,
                Some(&tdev.byte_to_word),
                nw,
                nb,
                false,
            );
            let zb_plus = backend::axpy(&z_byte_slot_d2, &dy_post_b, 1.0);

            let lp_flat = model
                .byte_wing
                .forward_right_logprobs256(&x_byte_left, &w_left_in, &zw_plus, &zb_plus, &tb, &tdev)
                .to_vec();
            for i in 0..sub.len() {
                let last_idx = (tb.seq_byte_offs[i + 1] as usize).saturating_sub(1);
                let mut arr = [0.0f32; 256];
                arr.copy_from_slice(&lp_flat[last_idx * 256..(last_idx + 1) * 256]);
                out.push(arr);
            }
        } else {
            out.extend(model.forward_last_logprobs256_batch(sub, r_loops));
        }
    }
    out
}

/// Autoregressively generates `max_new_bytes` valid UTF-8 bytes from `prompt` WITH `JointSparseEngram`.
pub fn generate_utf8_with_engram(
    model: &Galois02Model,
    eng: &JointSparseEngram,
    prompt: &[u8],
    max_new_bytes: usize,
    r_loops: usize,
    temperature: f32,
    top_p: f32,
    seed: u64,
) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let mut buf: Vec<u8> = if prompt.is_empty() {
        vec![b' ']
    } else {
        prompt.to_vec()
    };
    let max_ctx_bytes = 512usize;
    let mut added = 0usize;
    while added < max_new_bytes {
        let mut start = buf.len().saturating_sub(max_ctx_bytes);
        while start < buf.len() && (buf[start] & 0xC0) == 0x80 {
            start += 1;
        }
        let mut query = Vec::with_capacity(buf.len() - start + 1);
        query.extend_from_slice(&buf[start..]);
        query.push(0u8);
        let lp_all = forward_logprobs256_with_engram(model, eng, &query, r_loops);
        let lp = &lp_all[query.len() - 1][..];
        let mut dfa_st = 0u8;
        for &b in &buf[start..] {
            dfa_st = super::cutter::UTF8_DFA.step(dfa_st, b);
        }
        let next_b = super::model::sample_next_utf8_byte(lp, dfa_st, temperature, top_p, &mut rng);
        buf.push(next_b);
        added += 1;
    }
    for _ in 0..3 {
        let mut dfa_st = 0u8;
        for &b in &buf {
            dfa_st = super::cutter::UTF8_DFA.step(dfa_st, b);
        }
        if dfa_st == 0 {
            break;
        }
        let mut start = buf.len().saturating_sub(max_ctx_bytes);
        while start < buf.len() && (buf[start] & 0xC0) == 0x80 {
            start += 1;
        }
        let mut query = buf[start..].to_vec();
        query.push(0u8);
        let lp_all = forward_logprobs256_with_engram(model, eng, &query, r_loops);
        let lp = &lp_all[query.len() - 1][..];
        let next_b = super::model::sample_next_utf8_byte(lp, dfa_st, temperature, top_p, &mut rng);
        buf.push(next_b);
    }
    buf
}

/// Preset-calibrated `1 Shared + 14 Routed Top-2` Coarse-MoE configuration (`MoE-Lite` or `MoE-Iso`).
pub fn default_moe_config(spec: &Galois02Spec, iso: bool) -> CoarseMoEConfig {
    let (f_lite, f_iso) = match spec.d3 {
        1024 => (640usize, 1024usize),
        512 => (512usize, 896usize),
        256 => (256usize, 448usize),
        _ => (
            ((spec.ffn3_core * 18 / 100 + 31) & !31).max(64),
            ((spec.ffn3_core / 3) & !31).max(64),
        ),
    };
    let f = if iso { f_iso } else { f_lite };
    CoarseMoEConfig {
        n_routed: 14,
        f_shared: f,
        f_exp: f,
        router_std_scale: 0.16,
        bias_gamma: 0.015,
    }
}

/// Step-based Non-Collapsing Dynamic Multi-Loop Curriculum (`[2, 2, 3, 2] -> [2, 3] -> [3]`, strictly `0% R = 1`):
/// Eliminates `R = 1` completely so the Trunk NEVER learns a greedy 1-pass shortcut representation,
/// while keeping `alpha_loop[2]` (`R = 3`) active from Step 1 and saving ~20-25% Trunk FLOPs & wall-clock!
pub fn dynamic_loops_at_step_progress(
    step: usize,
    total_steps: usize,
    decay_start_step: usize,
    target_loops: usize,
) -> usize {
    if target_loops <= 2 {
        return target_loops.max(1);
    }
    if decay_start_step > 0 && step >= decay_start_step {
        return target_loops;
    }
    let p = (step as f64) / (total_steps.max(1) as f64);
    if p < 0.55 {
        if (step & 3) == 2 {
            target_loops
        } else {
            (target_loops - 1).max(2)
        }
    } else if (step & 1) == 0 {
        (target_loops - 1).max(2)
    } else {
        target_loops
    }
}

/// Fused `RC-Muon + AdamW + O(batch) Deduplicated SparseAdam` optimizer step (`dtau = 1.0` wrapper).
pub fn step_rc_muon_adamw_chinchilla(
    model: &mut Galois02Model,
    engram_opt: Option<&mut JointSparseEngram>,
    step: usize,
    lr: f32,
    wd: f32,
    max_grad_norm: f32,
) -> f32 {
    step_rc_muon_adamw_chinchilla_dtau(model, engram_opt, step, lr, wd, max_grad_norm, 1.0)
}

/// Fused Data-Clock `RC-Muon(dtau_e) + Companion Data-Clock AdamW(dtau) + Deduplicated SparseAdam(dtau)` step:
///   - Shared/Dense 2D matrices advance on continuous token-clock `dtau` (`beta1=beta2=0.95^dtau`, `lr*sqrt(dtau)`, `dtau*WD`).
///   - Routed Coarse Top-2 MoE experts `(ell, e)` advance on their exact empirical submodule token-clock
///     `dtau_e = dtau * (f_{ell,e} / f_target)` (`rc_mode = 8`) with exact `0-FLOP` idle freeze when `f_{ell,e} == 0`.
pub fn step_rc_muon_adamw_chinchilla_dtau(
    model: &mut Galois02Model,
    engram_opt: Option<&mut JointSparseEngram>,
    step: usize,
    lr: f32,
    wd: f32,
    max_grad_norm: f32,
    dtau: f32,
) -> f32 {
    let live_loads = model.tier3.peek_topk_moe_load();
    step_rc_muon_adamw_chinchilla_dtau_loads(
        model,
        engram_opt,
        step,
        lr,
        wd,
        max_grad_norm,
        dtau,
        live_loads.as_deref(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn step_rc_muon_adamw_chinchilla_dtau_loads(
    model: &mut Galois02Model,
    mut engram_opt: Option<&mut JointSparseEngram>,
    step: usize,
    lr: f32,
    wd: f32,
    max_grad_norm: f32,
    dtau: f32,
    moe_loads: Option<&[Vec<f32>]>,
) -> f32 {
    let dtau_eff = dtau.clamp(1e-3, 64.0);
    let mut params = model.collect_params_mut();
    if let Some(ref mut eng) = engram_opt {
        eng.collect_dense_params_mut(&mut params);
    }

    let main_ptrs: Vec<*const f32> = params.iter().map(|p| p.g.as_ptr()).collect();
    let main_lens: Vec<i32> = params.iter().map(|p| p.g.len() as i32).collect();
    let norm_sq_dev = backend::multi_grad_norm2_ptrs(&main_ptrs, &main_lens, &[], &[]);
    let (grad_norm, _) = backend::read_grad_norm2(1.0);

    let mut muon_groups: BTreeMap<
        (usize, usize),
        (
            Vec<*mut f32>,
            Vec<*const f32>,
            Vec<*mut f32>,
            Vec<*mut f32>,
            Vec<f32>,
        ),
    > = BTreeMap::new();
    let mut adam_descs: Vec<backend::CudaAdamWDesc> = Vec::new();
    let mut routed_param_idx = 0usize;

    for p in params.iter_mut() {
        if p.use_rc_muon {
            let chunks = p.muon_chunks.max(1);
            let sub_rows = p.rows / chunks;
            let sub_elems = sub_rows * p.cols;
            let sub_v_stride = sub_rows + 2;
            let entry = muon_groups
                .entry((sub_rows, p.cols))
                .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()));
            if chunks > 1 {
                let ell = routed_param_idx / 2;
                routed_param_idx += 1;
                let target = 2.0f32 / (chunks as f32);
                for c in 0..chunks {
                    let f_e = moe_loads
                        .and_then(|ls| ls.get(ell))
                        .and_then(|bl| bl.get(c))
                        .copied()
                        .unwrap_or(target);
                    if f_e <= 0.0 {
                        continue; // Exact 0-FLOP idle expert freeze
                    }
                    let load_ratio = (f_e / target).clamp(0.25, 1.0);
                    let dtau_e = (dtau_eff * load_ratio).clamp(1e-3, 64.0);
                    unsafe {
                        entry.0.push(p.w.as_mut_ptr().add(c * sub_elems));
                        entry.1.push(p.g.as_ptr().add(c * sub_elems));
                        entry.2.push(p.m.as_mut_ptr().add(c * sub_elems));
                        entry.3.push(p.v.as_mut_ptr().add(c * sub_v_stride));
                        entry.4.push(dtau_e);
                    }
                }
            } else {
                entry.0.push(p.w.as_mut_ptr());
                entry.1.push(p.g.as_ptr());
                entry.2.push(p.m.as_mut_ptr());
                entry.3.push(p.v.as_mut_ptr());
                entry.4.push(dtau_eff);
            }
        } else {
            let is_moe_router = p.rows >= 6 && p.rows <= 32 && p.cols >= 64 && p.wd_mult >= 0.5;
            let p_lr = if is_moe_router {
                // O(1/cols) coordinate-AdamW scaling so `<Δw_e, h>` shifts logits by ~0.05..0.12/step instead of O(cols*lr) collapse
                lr * (64.0 / (p.cols.max(64) as f32))
            } else if p.rows >= 10 {
                if p.wd_mult >= 0.25 {
                    lr * 2.5 * (128.0 / (p.cols.max(1) as f32)).min(1.0)
                } else if p.rows == 16 || p.cols >= 256 {
                    // Output nibble logit heads (`w_hi [16, d2]`, `w_lo [256, d2]`): `<Δw, s_byte>` sums across `cols = d2`, requiring muP `128 / d2` width scaling
                    lr * 3.0 * (128.0 / (p.cols.max(128) as f32)).min(1.0)
                } else {
                    // 1-hot input embedding (`emb_byte [256, d1]`)
                    lr * 3.0
                }
            } else {
                lr
            };
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut p.w,
                &p.g,
                &mut p.m,
                &mut p.v,
                p_lr,
                wd * p.wd_mult,
                0,
            ));
        }
    }

    // Post-sqrt(dtau) Spectral Trust-Region Cap (`eta_eff = min(6 * lr * sqrt(dtau), 0.0110)`):
    // Keeps continuous Data-Clock momentum half-life (`0.95^dtau`) & per-token WD (`dtau * wd`) intact while
    // bounding the single-step orthogonal spectral update radius inside the d3=1024 R=3 Looped Pre-Norm + Top-2 MoE stability ball.
    const MUON_ETA_CRIT: f32 = 0.0110;
    let raw_muon_lr = (lr * 6.0).min(0.025);
    let trust_scale = if dtau_eff > 1.0 {
        (MUON_ETA_CRIT / (raw_muon_lr * dtau_eff.sqrt()).max(1e-12)).min(1.0)
    } else {
        1.0
    };
    let muon_lr = raw_muon_lr * trust_scale;
    for ((rows, cols), (p_ptrs, g_ptrs, m_ptrs, v_ptrs, dtau_vec)) in &muon_groups {
        if p_ptrs.is_empty() {
            continue;
        }
        backend::rc_muon_step_multi_dtau_clipped_ex(
            p_ptrs,
            g_ptrs,
            m_ptrs,
            v_ptrs,
            dtau_vec,
            *rows,
            *cols,
            muon_lr,
            muon_lr,
            wd,
            8,
            norm_sq_dev,
            1.0,
            max_grad_norm,
            false,
            false,
        );
    }
    if routed_param_idx > 0 {
        ffi::moe_invalidate_wcache();
    }

    if !adam_descs.is_empty() {
        if (dtau_eff - 1.0).abs() < 1e-6 {
            backend::multi_adamw_clipped(
                &adam_descs,
                norm_sq_dev,
                0.90,
                0.95,
                1e-8,
                step,
                1.0,
                max_grad_norm,
                0.0,
                1.0,
            );
        } else {
            let lr_dt = dtau_eff.sqrt() * trust_scale;
            for d in &mut adam_descs {
                let wd_orig = d.wd;
                d.lr *= lr_dt;
                if wd_orig > 0.0 {
                    d.wd = wd_orig * (dtau_eff / lr_dt);
                }
            }
            let b1_a = 0.90f32.powf(dtau_eff);
            let b2_a = 0.95f32.powf(dtau_eff);
            let tau_cum = (step.max(1) as f64) * (dtau_eff as f64);
            let bc1 = (1.0 - 0.90f64.powf(tau_cum)).max(1e-6) as f32;
            let bc2 = (1.0 - 0.95f64.powf(tau_cum)).max(1e-6) as f32;
            backend::multi_adamw_clipped_bc(
                &adam_descs,
                norm_sq_dev,
                b1_a,
                b2_a,
                1e-8,
                bc1,
                bc2,
                1.0,
                max_grad_norm,
                0.0,
                1.0,
            );
        }
    }

    if let Some(eng) = engram_opt {
        eng.step_sparse_tables_dtau_trust(step as u32, lr, wd, dtau_eff, trust_scale);
    }
    grad_norm
}

/// Flushes pending in-place accumulated Routed Top-2 MoE expert gradients (`p.use_rc_muon && p.muon_chunks > 1`)
/// over an `exp_accum_steps`-step window (`1 <= m_exp <= K_exp`) via Data-Clock `RC-Muon`, zeros expert `.g`
/// in-place, and invalidates the dedicated MoE BF16 weight cache epoch.
pub fn flush_routed_experts_rc_muon(
    model: &mut Galois02Model,
    exp_accum_steps: usize,
    exp_avg_loads: Option<&[Vec<f32>]>,
    lr: f32,
    wd: f32,
    max_grad_norm: f32,
) {
    let m_exp = exp_accum_steps.max(1);
    let m_exp_f = m_exp as f32;
    let exp_grad_scale = 1.0f32 / m_exp_f;
    let mut params = model.collect_params_mut();

    let mut exp_g_ptrs: Vec<*const f32> = Vec::new();
    let mut exp_g_mut_ptrs: Vec<*mut f32> = Vec::new();
    let mut exp_g_lens: Vec<i32> = Vec::new();
    let mut exp_groups: BTreeMap<
        (usize, usize),
        (
            Vec<*mut f32>,
            Vec<*const f32>,
            Vec<*mut f32>,
            Vec<*mut f32>,
            Vec<f32>,
        ),
    > = BTreeMap::new();
    let mut routed_param_idx = 0usize;

    for p in params.iter_mut() {
        if !(p.use_rc_muon && p.muon_chunks > 1) {
            continue;
        }
        exp_g_ptrs.push(p.g.as_ptr());
        exp_g_mut_ptrs.push(p.g.as_mut_ptr());
        exp_g_lens.push(p.g.len() as i32);

        let chunks = p.muon_chunks;
        let sub_rows = p.rows / chunks;
        let sub_elems = sub_rows * p.cols;
        let sub_v_stride = sub_rows + 2;
        let ell = routed_param_idx / 2;
        routed_param_idx += 1;
        let target = 2.0f32 / (chunks as f32);
        let entry = exp_groups
            .entry((sub_rows, p.cols))
            .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()));
        for c in 0..chunks {
            let f_e = exp_avg_loads
                .and_then(|ls| ls.get(ell))
                .and_then(|bl| bl.get(c))
                .copied()
                .unwrap_or(target);
            if f_e <= 0.0 {
                continue;
            }
            let load_ratio = (f_e / target).clamp(0.25, 1.15);
            let dtau_e = (m_exp_f * load_ratio).clamp(1e-3, 64.0);
            unsafe {
                entry.0.push(p.w.as_mut_ptr().add(c * sub_elems));
                entry.1.push(p.g.as_ptr().add(c * sub_elems));
                entry.2.push(p.m.as_mut_ptr().add(c * sub_elems));
                entry.3.push(p.v.as_mut_ptr().add(c * sub_v_stride));
                entry.4.push(dtau_e);
            }
        }
    }
    if exp_g_ptrs.is_empty() {
        return;
    }

    let exp_norm_sq_dev = backend::multi_grad_norm2_ptrs(&exp_g_ptrs, &exp_g_lens, &[], &[]);
    let _ = backend::read_grad_norm2(1.0);

    const EXP_ETA_CRIT: f32 = 0.0145;
    let raw_muon_lr = (lr * 6.0).min(0.025);
    let exp_trust_scale = if m_exp > 1 {
        (EXP_ETA_CRIT / (raw_muon_lr * m_exp_f.sqrt()).max(1e-12)).min(1.0)
    } else {
        1.0
    };
    let muon_lr_exp = raw_muon_lr * exp_trust_scale;
    let mut any_updated = false;
    for ((rows, cols), (p_ptrs, g_ptrs, m_ptrs, v_ptrs, dtau_vec)) in &exp_groups {
        if p_ptrs.is_empty() {
            continue;
        }
        any_updated = true;
        backend::rc_muon_step_multi_dtau_clipped_ex(
            p_ptrs,
            g_ptrs,
            m_ptrs,
            v_ptrs,
            dtau_vec,
            *rows,
            *cols,
            muon_lr_exp,
            raw_muon_lr,
            wd,
            8,
            exp_norm_sq_dev,
            exp_grad_scale,
            max_grad_norm,
            false,
            false,
        );
    }
    backend::multi_zero_ptrs(&exp_g_mut_ptrs, &exp_g_lens);
    if any_updated {
        ffi::moe_invalidate_wcache();
    }
}

/// Multi-Rate Data-Clock `RC-Muon + AdamW + Deduplicated SparseAdam`:
///   - **Backbone** (`p.muon_chunks <= 1`: ByteWing, Tier-2, Prelude/Coda, Shared Attn, SharedBank,
///     Shared Core FFN `w_up_sh/w_down_sh`, Sigmoid Router `w_router_ffn`, Dense Engram Gates, Sparse Engram)
///     updates **EVERY step** (`dtau = 1.0`, full uncapped orthogonal travel speed, zero step starvation).
///   - **Routed Top-2 MoE Experts** (`p.use_rc_muon && p.muon_chunks > 1`: `w_up_exp`, `w_down_exp`)
///     accumulate gradients in-place across `K_exp` Backbone steps (`0 B` extra VRAM, `0` intermediate `NS5`
///     launches, `0` intermediate MoE BF16 weight re-casts) and step once every `K_exp` steps (`step_experts == true`)
///     using exact empirical Data-Clock `dtau_e = m_exp * clamp(f_e / target, 0.25, 1.15)` and `grad_scale = 1 / m_exp`.
#[allow(clippy::too_many_arguments)]
pub fn step_rc_muon_adamw_chinchilla_multirate(
    model: &mut Galois02Model,
    engram_opt: Option<&mut JointSparseEngram>,
    step: usize,
    lr: f32,
    wd: f32,
    max_grad_norm: f32,
    step_experts: bool,
    exp_accum_steps: usize,
    exp_avg_loads: Option<&[Vec<f32>]>,
) -> f32 {
    step_rc_muon_adamw_chinchilla_multirate_ex(
        model,
        engram_opt,
        step,
        lr,
        wd,
        max_grad_norm,
        step_experts,
        exp_accum_steps,
        exp_avg_loads,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn step_rc_muon_adamw_chinchilla_multirate_ex(
    model: &mut Galois02Model,
    mut engram_opt: Option<&mut JointSparseEngram>,
    step: usize,
    lr: f32,
    wd: f32,
    max_grad_norm: f32,
    step_experts: bool,
    exp_accum_steps: usize,
    exp_avg_loads: Option<&[Vec<f32>]>,
    read_host_norm: bool,
) -> f32 {
    let mut params = model.collect_params_mut();
    if let Some(ref mut eng) = engram_opt {
        eng.collect_dense_params_mut(&mut params);
    }

    let mut bb_g_ptrs: Vec<*const f32> = Vec::with_capacity(params.len());
    let mut bb_g_lens: Vec<i32> = Vec::with_capacity(params.len());
    let mut exp_g_ptrs: Vec<*const f32> = Vec::new();
    let mut exp_g_mut_ptrs: Vec<*mut f32> = Vec::new();
    let mut exp_g_lens: Vec<i32> = Vec::new();

    for p in params.iter_mut() {
        if p.use_rc_muon && p.muon_chunks > 1 {
            if step_experts {
                exp_g_ptrs.push(p.g.as_ptr());
                exp_g_mut_ptrs.push(p.g.as_mut_ptr());
                exp_g_lens.push(p.g.len() as i32);
            }
        } else {
            bb_g_ptrs.push(p.g.as_ptr());
            bb_g_lens.push(p.g.len() as i32);
        }
    }

    let norm_sq_dev = if step_experts && !exp_g_ptrs.is_empty() {
        backend::multi_grad_norm2_ptrs(&bb_g_ptrs, &bb_g_lens, &exp_g_ptrs, &exp_g_lens)
    } else {
        backend::multi_grad_norm2_ptrs(&bb_g_ptrs, &bb_g_lens, &[], &[])
    };
    let (grad_norm, _) = if read_host_norm {
        backend::read_grad_norm2(1.0)
    } else {
        (0.0, 0.0)
    };

    let mut bb_muon_groups: BTreeMap<
        (usize, usize),
        (
            Vec<*mut f32>,
            Vec<*const f32>,
            Vec<*mut f32>,
            Vec<*mut f32>,
            Vec<f32>,
        ),
    > = BTreeMap::new();
    let mut exp_muon_groups: BTreeMap<
        (usize, usize),
        (
            Vec<*mut f32>,
            Vec<*const f32>,
            Vec<*mut f32>,
            Vec<*mut f32>,
            Vec<f32>,
        ),
    > = BTreeMap::new();
    let mut adam_descs: Vec<backend::CudaAdamWDesc> = Vec::new();
    let m_exp = exp_accum_steps.max(1);
    let m_exp_f = m_exp as f32;
    let mut routed_param_idx = 0usize;

    for p in params.iter_mut() {
        if p.use_rc_muon {
            if p.muon_chunks > 1 {
                if !step_experts {
                    continue;
                }
                let chunks = p.muon_chunks;
                let sub_rows = p.rows / chunks;
                let sub_elems = sub_rows * p.cols;
                let sub_v_stride = sub_rows + 2;
                let ell = routed_param_idx / 2;
                routed_param_idx += 1;
                let target = 2.0f32 / (chunks as f32);
                let entry = exp_muon_groups
                    .entry((sub_rows, p.cols))
                    .or_insert_with(|| {
                        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
                    });
                for c in 0..chunks {
                    let f_e = exp_avg_loads
                        .and_then(|ls| ls.get(ell))
                        .and_then(|bl| bl.get(c))
                        .copied()
                        .unwrap_or(target);
                    if f_e <= 0.0 {
                        continue;
                    }
                    let load_ratio = (f_e / target).clamp(0.25, 1.15);
                    let dtau_e = (m_exp_f * load_ratio).clamp(1e-3, 64.0);
                    unsafe {
                        entry.0.push(p.w.as_mut_ptr().add(c * sub_elems));
                        entry.1.push(p.g.as_ptr().add(c * sub_elems));
                        entry.2.push(p.m.as_mut_ptr().add(c * sub_elems));
                        entry.3.push(p.v.as_mut_ptr().add(c * sub_v_stride));
                        entry.4.push(dtau_e);
                    }
                }
            } else {
                let entry = bb_muon_groups.entry((p.rows, p.cols)).or_insert_with(|| {
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
                });
                entry.0.push(p.w.as_mut_ptr());
                entry.1.push(p.g.as_ptr());
                entry.2.push(p.m.as_mut_ptr());
                entry.3.push(p.v.as_mut_ptr());
                entry.4.push(1.0f32);
            }
        } else {
            let is_moe_router = p.rows >= 6 && p.rows <= 32 && p.cols >= 64 && p.wd_mult >= 0.5;
            let p_lr = if is_moe_router {
                lr * (64.0 / (p.cols.max(64) as f32))
            } else if p.rows >= 10 {
                if p.wd_mult >= 0.25 {
                    lr * 2.5 * (128.0 / (p.cols.max(1) as f32)).min(1.0)
                } else if p.rows == 16 || p.cols >= 256 {
                    lr * 3.0 * (128.0 / (p.cols.max(128) as f32)).min(1.0)
                } else {
                    lr * 3.0
                }
            } else {
                lr
            };
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut p.w,
                &p.g,
                &mut p.m,
                &mut p.v,
                p_lr,
                wd * p.wd_mult,
                0,
            ));
        }
    }

    // 1) Backbone 2D `RC-Muon` (`dtau = 1.0`, full uncapped step radius every step)
    let raw_muon_lr = (lr * 6.0).min(0.025);
    for ((rows, cols), (p_ptrs, g_ptrs, m_ptrs, v_ptrs, dtau_vec)) in &bb_muon_groups {
        if p_ptrs.is_empty() {
            continue;
        }
        backend::rc_muon_step_multi_dtau_clipped_ex(
            p_ptrs,
            g_ptrs,
            m_ptrs,
            v_ptrs,
            dtau_vec,
            *rows,
            *cols,
            raw_muon_lr,
            raw_muon_lr,
            wd,
            8,
            norm_sq_dev,
            1.0,
            max_grad_norm,
            false,
            false,
        );
    }

    // 2) Backbone 1D `AdamW` (`dtau = 1.0`)
    if !adam_descs.is_empty() {
        backend::multi_adamw_clipped(
            &adam_descs,
            norm_sq_dev,
            0.90,
            0.95,
            1e-8,
            step,
            1.0,
            max_grad_norm,
            0.0,
            1.0,
        );
    }

    // 3) Backbone O(batch) Deduplicated `SparseAdam` (`dtau = 1.0`)
    if let Some(eng) = engram_opt {
        eng.step_sparse_tables(step as u32, lr, wd);
    }

    // 4) Every `K_exp` steps: Routed Expert Data-Clock `RC-Muon` + in-place `.g` zero + MoE BF16 cache bump
    if step_experts && !exp_g_ptrs.is_empty() {
        const EXP_ETA_CRIT: f32 = 0.0145;
        let exp_grad_scale = 1.0f32 / m_exp_f;
        let exp_trust_scale = if m_exp > 1 {
            (EXP_ETA_CRIT / (raw_muon_lr * m_exp_f.sqrt()).max(1e-12)).min(1.0)
        } else {
            1.0
        };
        let muon_lr_exp = raw_muon_lr * exp_trust_scale;
        let exp_norm_sq_dev = unsafe { norm_sq_dev.add(1) };
        let mut any_updated = false;
        for ((rows, cols), (p_ptrs, g_ptrs, m_ptrs, v_ptrs, dtau_vec)) in &exp_muon_groups {
            if p_ptrs.is_empty() {
                continue;
            }
            any_updated = true;
            backend::rc_muon_step_multi_dtau_clipped_ex(
                p_ptrs,
                g_ptrs,
                m_ptrs,
                v_ptrs,
                dtau_vec,
                *rows,
                *cols,
                muon_lr_exp,
                raw_muon_lr,
                wd,
                8,
                exp_norm_sq_dev,
                exp_grad_scale,
                max_grad_norm,
                false,
                false,
            );
        }
        backend::multi_zero_ptrs(&exp_g_mut_ptrs, &exp_g_lens);
        if any_updated {
            ffi::moe_invalidate_wcache();
        }
    }

    grad_norm
}

// =============================================================================
// 4 Mathematical & GPU Rigor Gates (`CB-0 .. CB-3`)
// =============================================================================

pub fn run_chinchilla_breaker_gates() {
    println!("=========================================================================================================");
    println!("  [Chinchilla-Breaker 4-Gate Mathematical Rigor & CUDA Verification Suite]");
    println!("=========================================================================================================");
    backend::set_tf32(false);

    // Gate CB-0: 0.000000e0 Future Causal Leak & Sum(P)==1 across Dual-Timescale Sparse Engram + Context Gates
    {
        let model = Galois02Model::new(SPEC_MICRO, 20261220);
        let eng = JointSparseEngram::new(SPEC_MICRO.d2, 64, 16, 20261220);
        let seq_a: &[u8] = b"let x = 42; // \xe6\x97\xa5\xe6\x9c\xac\xe3\x81\xae\xe9\xa6\x96\xe9\x83\xbd\xe3\x81\xaf\xe6\x9d\xb1\xe4\xba\xac\xe3\x81\xa7\xe3\x81\x99\xe3\x80\x82fn calc(y: i32) -> i32 { x + y }\n";
        let cut = 44usize;
        let mut seq_b = seq_a.to_vec();
        for b in &mut seq_b[cut..] {
            *b = b'#';
        }
        let lp_a = forward_logprobs256_with_engram(&model, &eng, seq_a, 2);
        let lp_b = forward_logprobs256_with_engram(&model, &eng, &seq_b, 2);

        let mut max_leak = 0.0f32;
        let mut max_norm_err = 0.0f32;
        for t in 0..cut {
            let mut s = 0.0f64;
            for c in 0..256 {
                let d = (lp_a[t][c] - lp_b[t][c]).abs();
                if d > max_leak {
                    max_leak = d;
                }
                s += (lp_a[t][c] as f64).exp();
            }
            let nerr = ((s - 1.0).abs()) as f32;
            if nerr > max_norm_err {
                max_norm_err = nerr;
            }
        }
        assert!(
            max_leak == 0.0,
            "Gate CB-0 FAILED: causal leak {:.3e}",
            max_leak
        );
        assert!(
            max_norm_err < 1e-5,
            "Gate CB-0 FAILED: normalization error {:.3e}",
            max_norm_err
        );
        println!(
            "  [GATE CB-0 PASS] Dual-Timescale Sparse Engram Causality | Future Leak = {:.6e} | |Sum(P)-1| = {:.3e}",
            max_leak, max_norm_err
        );
    }

    // Gate CB-1: End-to-End Central Finite-Difference Gradcheck (Active Sparse Tables + Context Gates + Backbone)
    {
        let mut model = Galois02Model::new(SPEC_MICRO, 20261221);
        let mut eng = JointSparseEngram::new(SPEC_MICRO.d2, 32, 8, 20261221);
        let s0: &[u8] = b"fn main() { let a = 123; }\n";
        let s1: &[u8] = b"\xe6\x9d\xb1\xe4\xba\xac\xe3\x81\xae\xe5\xa4\xa9\xe6\xb0\x97\xe3\x81\xaf\xe6\x99\xb4\xe3\x82\x8c\xe3\x80\x82\n";
        let seqs: [&[u8]; 2] = [s0, s1];
        let total_b = (s0.len() + s1.len()) as f64;
        let scale_nll = total_b * std::f64::consts::LN_2;

        model.zero_grad();
        eng.zero_all_grad_including_sparse();
        let _ = forward_backward_chinchilla_step(
            &mut model,
            Some(&mut eng),
            &seqs,
            2,
            20261221,
            0.25,
            None,
            true,
            false,
        );

        let act_w_i32: Vec<i32> = eng
            .last_act_w_pre
            .as_ref()
            .unwrap()
            .to_vec()
            .into_iter()
            .map(|f| f.to_bits() as i32)
            .collect();
        let act_b_i32: Vec<i32> = eng
            .last_act_byte
            .as_ref()
            .unwrap()
            .to_vec()
            .into_iter()
            .map(|f| f.to_bits() as i32)
            .collect();
        let row_w = act_w_i32[0] as usize;
        let row_b = act_b_i32[5] as usize;

        let eps = 1e-3f32;
        let mut max_abs_err = 0.0f64;

        // 1) Check Sparse WordEngram active row
        for d in 0..4 {
            let orig = eng.word_table.get_w(row_w, d);
            let ana = eng.word_table.get_g(row_w, d) as f64;
            eng.word_table.set_w(row_w, d, orig + eps);
            let lp = forward_backward_chinchilla_step(
                &mut model,
                Some(&mut eng),
                &seqs,
                2,
                20261221,
                0.25,
                None,
                false,
                false,
            )
            .bpb * scale_nll
                / total_b;
            eng.word_table.set_w(row_w, d, orig - eps);
            let lm = forward_backward_chinchilla_step(
                &mut model,
                Some(&mut eng),
                &seqs,
                2,
                20261221,
                0.25,
                None,
                false,
                false,
            )
            .bpb * scale_nll
                / total_b;
            eng.word_table.set_w(row_w, d, orig);
            let num = (lp - lm) / (2.0 * (eps as f64));
            max_abs_err = max_abs_err.max((ana - num).abs());
        }

        // 2) Check Sparse ByteEngram active row
        for d in 0..4 {
            let orig = eng.byte_table.get_w(row_b, d);
            let ana = eng.byte_table.get_g(row_b, d) as f64;
            eng.byte_table.set_w(row_b, d, orig + eps);
            let lp = forward_backward_chinchilla_step(
                &mut model,
                Some(&mut eng),
                &seqs,
                2,
                20261221,
                0.25,
                None,
                false,
                false,
            )
            .bpb * scale_nll
                / total_b;
            eng.byte_table.set_w(row_b, d, orig - eps);
            let lm = forward_backward_chinchilla_step(
                &mut model,
                Some(&mut eng),
                &seqs,
                2,
                20261221,
                0.25,
                None,
                false,
                false,
            )
            .bpb * scale_nll
                / total_b;
            eng.byte_table.set_w(row_b, d, orig);
            let num = (lp - lm) / (2.0 * (eps as f64));
            max_abs_err = max_abs_err.max((ana - num).abs());
        }

        // 3) Check Context Gate dense parameters (`pre_word_gate.w_k`, `post_byte_gate.b_gate`, `post_word_gate.w_v`)
        {
            let mut wk = eng.pre_word_gate.w_k.w.to_vec();
            let gk = eng.pre_word_gate.w_k.g.to_vec();
            for idx in [0usize, 7, 19] {
                let orig = wk[idx];
                wk[idx] = orig + eps;
                eng.pre_word_gate.w_k.w = Buf::from_slice(&wk);
                let lp = forward_backward_chinchilla_step(
                    &mut model,
                    Some(&mut eng),
                    &seqs,
                    2,
                    20261221,
                    0.25,
                    None,
                    false,
                    false,
                )
                .bpb * scale_nll
                    / total_b;
                wk[idx] = orig - eps;
                eng.pre_word_gate.w_k.w = Buf::from_slice(&wk);
                let lm = forward_backward_chinchilla_step(
                    &mut model,
                    Some(&mut eng),
                    &seqs,
                    2,
                    20261221,
                    0.25,
                    None,
                    false,
                    false,
                )
                .bpb * scale_nll
                    / total_b;
                wk[idx] = orig;
                eng.pre_word_gate.w_k.w = Buf::from_slice(&wk);
                let num = (lp - lm) / (2.0 * (eps as f64));
                max_abs_err = max_abs_err.max(((gk[idx] as f64) - num).abs());
            }

            let mut bg = eng.post_byte_gate.b_gate.w.to_vec();
            let gbg = eng.post_byte_gate.b_gate.g.to_vec()[0] as f64;
            let orig_b = bg[0];
            bg[0] = orig_b + eps;
            eng.post_byte_gate.b_gate.w = Buf::from_slice(&bg);
            let lp = forward_backward_chinchilla_step(
                &mut model,
                Some(&mut eng),
                &seqs,
                2,
                20261221,
                0.25,
                None,
                false,
                false,
            )
            .bpb * scale_nll
                / total_b;
            bg[0] = orig_b - eps;
            eng.post_byte_gate.b_gate.w = Buf::from_slice(&bg);
            let lm = forward_backward_chinchilla_step(
                &mut model,
                Some(&mut eng),
                &seqs,
                2,
                20261221,
                0.25,
                None,
                false,
                false,
            )
            .bpb * scale_nll
                / total_b;
            bg[0] = orig_b;
            eng.post_byte_gate.b_gate.w = Buf::from_slice(&bg);
            let num_b = (lp - lm) / (2.0 * (eps as f64));
            max_abs_err = max_abs_err.max((gbg - num_b).abs());
        }

        assert!(
            max_abs_err < 1.5e-4,
            "Gate CB-1 FAILED: gradcheck max_abs_err = {:.3e}",
            max_abs_err
        );
        println!(
            "  [GATE CB-1 PASS] End-to-End Finite-Diff Gradcheck (WordEngram + ByteEngram + CtxDotGate) | max_abs = {:.3e}",
            max_abs_err
        );
    }

    // Gate CB-2: Deduplicated O(batch) SparseAdam Exactness & Untouched-Row Isolation
    {
        let mut tbl = SparseEngramTable::new(16, 8, 0.05, 20261222);
        let untouched_before = tbl.get_w(13, 3);
        let row_hit = 5usize;
        let w0: Vec<f32> = (0..8).map(|d| tbl.get_w(row_hit, d)).collect();

        // Inject two duplicate references to `row_hit = 5` in `active_rows` and accumulate a known gradient
        let dout = Buf::from_slice(&[
            0.2f32, -0.1, 0.3, -0.4, 0.15, 0.05, -0.25, 0.1, // item 0 head 0 -> row 5
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ]);
        let act_i32 = [5i32, 1, 2, 3];
        let act_f32: Vec<f32> = act_i32.iter().map(|&x| f32::from_bits(x as u32)).collect();
        let act_buf = Buf::from_slice(&act_f32);
        tbl.backward_saved(&dout, &act_buf, 1);

        // Call step_sparse_adamw TWICE with the same `cur_step = 1` to test cross-pass deduplication!
        let lr = 4.5e-3f32;
        let wd = 0.01f32;
        tbl.step_sparse_adamw(&act_buf, 4, 1, lr, wd, 0.90, 0.98, 10.0);
        tbl.step_sparse_adamw(&act_buf, 4, 1, lr, wd, 0.90, 0.98, 10.0);

        let untouched_after = tbl.get_w(13, 3);
        assert_eq!(
            untouched_before.to_bits(),
            untouched_after.to_bits(),
            "Gate CB-2 FAILED: untouched row mutated!"
        );

        let expected_g = [0.2f32, -0.1, 0.3, -0.4, 0.15, 0.05, -0.25, 0.1];
        let mut max_step_diff = 0.0f32;
        let mut max_rem_g = 0.0f32;
        for d in 0..8 {
            let g = expected_g[d];
            // Exact step 1 bias-corrected AdamW: m_hat = g, v_hat = g^2 -> step = g / (|g| + 1e-8)
            let w_ref = w0[d] * (1.0 - lr * wd) - lr * (g / (g.abs() + 1e-8));
            let w_gpu = tbl.get_w(row_hit, d);
            max_step_diff = max_step_diff.max((w_ref - w_gpu).abs());
            max_rem_g = max_rem_g.max(tbl.get_g(row_hit, d).abs());
        }
        assert!(
            max_step_diff < 1e-6 && max_rem_g == 0.0,
            "Gate CB-2 FAILED: step_diff={:.3e} rem_g={:.3e}",
            max_step_diff,
            max_rem_g
        );
        println!(
            "  [GATE CB-2 PASS] O(batch) Deduplicated SparseAdam | Ref Diff = {:.3e} | In-Place ZeroGrad = {:.1e} | Untouched XOR = 0x0",
            max_step_diff, max_rem_g
        );
    }

    // Gate CB-3: GPU Word-Coherent `Rho-1` Weight Normalization & Weighted CE Parity
    {
        let model = Galois02Model::new(SPEC_MICRO, 20261223);
        let s0: &[u8] = b"fn rho_test(x: f32) -> f32 { x * x + 1.0 }\n";
        let s1: &[u8] = b"\xe3\x83\x81\xe3\x83\xb3\xe3\x83\x81\xe3\x83\xa9\xe5\x89\x87\xe3\x82\x92\xe7\xa0\xb4\xe3\x82\x8b\xe6\xa4\x9c\xe8\xa8\xbc\xe3\x83\x86\xe3\x82\xb9\xe3\x83\x88\xe3\x81\xa7\xe3\x81\x99\xe3\x80\x82\n";
        let tb = TreeBatch::from_sequences(&[s0, s1]);
        let tdev = TreeBatchDev::upload(&tb);
        let nb = tb.total_bytes;
        let db = SPEC_MICRO.d2;

        let s_byte = Buf::from_slice(
            &(0..(nb * db))
                .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.05)
                .collect::<Vec<f32>>(),
        );
        let ref_u8: Vec<u8> = (0..nb).map(|i| ((i * 13) % 120) as u8).collect();
        let d_ref = G02RawDev::from_u8(&ref_u8);

        // 1) Uniform (`keep_frac = 1.0`) must match standard `nibble_dfa_ce_fwd_bwd`
        let mut dwh_std = Buf::zeros(16 * db);
        let mut dwl_std = Buf::zeros(256 * db);
        let (nll_std_ret, ds_std) = ffi::nibble_dfa_ce_fwd_bwd(
            &s_byte,
            &tdev.targets_u8,
            &tdev.dfa_states_u8,
            &model.byte_wing.w_hi.w,
            &model.byte_wing.w_lo.w,
            model.byte_wing.dfa_penalty,
            1.0 / (nb as f32),
            Some((&mut dwh_std, &mut dwl_std)),
            nb,
            db,
        );
        let nll_std = if nll_std_ret == 0.0 {
            ffi::read_last_nll()
        } else {
            nll_std_ret
        };

        let mut dwh_rho = Buf::zeros(16 * db);
        let mut dwl_rho = Buf::zeros(256 * db);
        let (nll_uni, ds_uni, _) = ffi::nibble_dfa_rho1_ce_fwd_bwd(
            &s_byte,
            &tdev.targets_u8,
            &tdev.dfa_states_u8,
            &model.byte_wing.w_hi.w,
            &model.byte_wing.w_lo.w,
            &d_ref,
            &tdev.seq_byte_offs,
            &tdev.seq_word_offs,
            &tdev.byte_to_word,
            model.byte_wing.dfa_penalty,
            1.0,
            0.25,
            tb.batch_size,
            Some((&mut dwh_rho, &mut dwl_rho)),
            false,
            false,
            nb,
            db,
        );
        let ds_diff = ds_std
            .unwrap()
            .to_vec()
            .iter()
            .zip(ds_uni.unwrap().to_vec().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        // 2) Active `keep_frac = 0.50, w_floor = 0.25` must preserve exact total weight sum `== 1.000000`
        let (_, _, w_opt) = ffi::nibble_dfa_rho1_ce_fwd_bwd(
            &s_byte,
            &tdev.targets_u8,
            &tdev.dfa_states_u8,
            &model.byte_wing.w_hi.w,
            &model.byte_wing.w_lo.w,
            &d_ref,
            &tdev.seq_byte_offs,
            &tdev.seq_word_offs,
            &tdev.byte_to_word,
            model.byte_wing.dfa_penalty,
            0.50,
            0.25,
            tb.batch_size,
            None,
            false,
            true,
            nb,
            db,
        );
        let w_vec = w_opt.unwrap().to_vec();
        let w_sum: f32 = w_vec.iter().sum();
        assert!(
            (nll_std - nll_uni).abs() < 1e-5 && ds_diff < 1e-6 && (w_sum - 1.0).abs() < 1e-5,
            "Gate CB-3 FAILED: nll_diff={:.3e} ds_diff={:.3e} w_sum={:.6}",
            (nll_std - nll_uni).abs(),
            ds_diff,
            w_sum
        );
        println!(
            "  [GATE CB-3 PASS] GPU Word-Coherent Rho-1 Excess-Loss | Uniform Parity = {:.3e} | Batch Weight Sum = {:.6}",
            ds_diff, w_sum
        );
    }

    // Gate CB-4: Fine-Grained Aux-Loss-Free `1 Shared + E Routed Top-2` Coarse-MoE Causality, Gradcheck & Bias Balance
    {
        let mut model = Galois02Model::new(SPEC_MICRO, 20261224);
        model
            .tier3
            .enable_coarse_topk_moe(6, 16, 16, 0.80, 20261224);

        // 1) 0.000000e0 Future Causal Leak & Sum(P)==1 across R=2 Looped Top-2 Coarse-MoE
        let seq_a: &[u8] = b"fn topk_moe(x: i32) -> i32 { x * 3 + 7 } // \xe7\xb4\xb0\xe7\xb2\x92\xe5\xba\xa6Top2-MoE\xe3\x81\xae\xe5\x9b\xa0\xe6\x9e\x9c\xe6\x80\xa7\xe6\xa4\x9c\xe8\xa8\xbc\n";
        let cut = 38usize;
        let mut seq_b = seq_a.to_vec();
        for b in &mut seq_b[cut..] {
            *b = b'?';
        }
        let lp_a = model.forward_logprobs256(seq_a, 2);
        let lp_b = model.forward_logprobs256(&seq_b, 2);
        let mut max_leak = 0.0f32;
        let mut max_norm_err = 0.0f32;
        for t in 0..cut {
            let mut s = 0.0f64;
            for c in 0..256 {
                let va = lp_a[t * 256 + c];
                let vb = lp_b[t * 256 + c];
                max_leak = max_leak.max((va - vb).abs());
                s += (va as f64).exp();
            }
            max_norm_err = max_norm_err.max(((s - 1.0).abs()) as f32);
        }
        assert!(
            max_leak == 0.0 && max_norm_err < 1e-5,
            "Gate CB-4 FAILED: MoE causal leak={:.3e} norm_err={:.3e}",
            max_leak,
            max_norm_err
        );

        // 2) End-to-End Central Finite-Difference Gradcheck across Shared FFN, Routed Experts & Sigmoid Router
        //    Set distinct non-degenerate biases on experts 0..6 so small +-eps perturbations stay strictly
        //    inside smooth Top-2 routing regions without discrete tie-flip discontinuities.
        for (ell, blk) in model.tier3.core_blocks.iter_mut().enumerate() {
            let bias_init = if ell == 0 {
                [1.50f32, 1.20, -1.50, -1.50, -1.50, -2.00]
            } else {
                [-2.00f32, -1.50, 1.50, 1.20, -1.50, -1.50]
            };
            blk.topk_moe_ffn.as_mut().unwrap().router_bias = Buf::from_slice(&bias_init);
        }

        let s0: &[u8] = b"fn main() { let z = 99; }\n";
        let s1: &[u8] = b"\xe6\x9d\xb1\xe4\xba\xac\xe3\x81\xa8\xe4\xba\xac\xe9\x83\xbd\xe3\x81\xae\xe5\xa4\xa9\xe6\xb0\x97\xe3\x80\x82\n";
        let seqs: [&[u8]; 2] = [s0, s1];
        let ln2 = std::f64::consts::LN_2;

        model.zero_grad();
        let _ = forward_backward_chinchilla_step(
            &mut model, None, &seqs, 1, 20261224, 0.0, None, true, false,
        );

        let eps = 1e-3f32;
        let mut max_abs_err = 0.0f64;

        // Check Shared w_up_sh (blk 0), Shared w_down_sh (blk 1), Routed w_up_exp (blk 0 exp 0 & 1),
        // Routed w_down_exp (blk 1 exp 2 & 3), and Sigmoid Router w_router_ffn (blk 1 exp 2)!
        {
            let mut w = model.tier3.core_blocks[0]
                .topk_moe_ffn
                .as_ref()
                .unwrap()
                .w_up_sh
                .w
                .to_vec();
            let g = model.tier3.core_blocks[0]
                .topk_moe_ffn
                .as_ref()
                .unwrap()
                .w_up_sh
                .g
                .to_vec();
            for idx in [0usize, 17, 131] {
                let orig = w[idx];
                w[idx] = orig + eps;
                model.tier3.core_blocks[0]
                    .topk_moe_ffn
                    .as_mut()
                    .unwrap()
                    .w_up_sh
                    .w = Buf::from_slice(&w);
                let lp = forward_backward_chinchilla_step(
                    &mut model, None, &seqs, 1, 20261224, 0.0, None, false, false,
                )
                .bpb * ln2;
                w[idx] = orig - eps;
                model.tier3.core_blocks[0]
                    .topk_moe_ffn
                    .as_mut()
                    .unwrap()
                    .w_up_sh
                    .w = Buf::from_slice(&w);
                let lm = forward_backward_chinchilla_step(
                    &mut model, None, &seqs, 1, 20261224, 0.0, None, false, false,
                )
                .bpb * ln2;
                w[idx] = orig;
                model.tier3.core_blocks[0]
                    .topk_moe_ffn
                    .as_mut()
                    .unwrap()
                    .w_up_sh
                    .w = Buf::from_slice(&w);
                let num = (lp - lm) / (2.0 * (eps as f64));
                max_abs_err = max_abs_err.max(((g[idx] as f64) - num).abs());
            }
        }
        {
            let mut w = model.tier3.core_blocks[0]
                .topk_moe_ffn
                .as_ref()
                .unwrap()
                .w_up_exp
                .w
                .to_vec();
            let g = model.tier3.core_blocks[0]
                .topk_moe_ffn
                .as_ref()
                .unwrap()
                .w_up_exp
                .g
                .to_vec();
            // Expert 0 (`0..1024`) and Expert 1 (`1024..2048`) are active in block 0; Expert 5 (`5*1024..`) has bias=-2.0 (`g == 0`)
            assert_eq!(
                g[5 * 16 * 64 + 5],
                0.0,
                "Gate CB-4 FAILED: unrouted expert received non-zero gradient!"
            );
            for idx in [3usize, 69, 1024 + 11, 1024 + 145] {
                let orig = w[idx];
                w[idx] = orig + eps;
                model.tier3.core_blocks[0]
                    .topk_moe_ffn
                    .as_mut()
                    .unwrap()
                    .w_up_exp
                    .w = Buf::from_slice(&w);
                let lp = forward_backward_chinchilla_step(
                    &mut model, None, &seqs, 1, 20261224, 0.0, None, false, false,
                )
                .bpb * ln2;
                w[idx] = orig - eps;
                model.tier3.core_blocks[0]
                    .topk_moe_ffn
                    .as_mut()
                    .unwrap()
                    .w_up_exp
                    .w = Buf::from_slice(&w);
                let lm = forward_backward_chinchilla_step(
                    &mut model, None, &seqs, 1, 20261224, 0.0, None, false, false,
                )
                .bpb * ln2;
                w[idx] = orig;
                model.tier3.core_blocks[0]
                    .topk_moe_ffn
                    .as_mut()
                    .unwrap()
                    .w_up_exp
                    .w = Buf::from_slice(&w);
                let num = (lp - lm) / (2.0 * (eps as f64));
                max_abs_err = max_abs_err.max(((g[idx] as f64) - num).abs());
            }
        }
        {
            let mut w = model.tier3.core_blocks[1]
                .topk_moe_ffn
                .as_ref()
                .unwrap()
                .w_down_exp
                .w
                .to_vec();
            let g = model.tier3.core_blocks[1]
                .topk_moe_ffn
                .as_ref()
                .unwrap()
                .w_down_exp
                .g
                .to_vec();
            // Experts 2 (`2*1024..3*1024`) & 3 (`3*1024..4*1024`) are active in block 1
            for idx in [2 * 1024 + 5, 2 * 1024 + 88, 3 * 1024 + 19] {
                let orig = w[idx];
                w[idx] = orig + eps;
                model.tier3.core_blocks[1]
                    .topk_moe_ffn
                    .as_mut()
                    .unwrap()
                    .w_down_exp
                    .w = Buf::from_slice(&w);
                let lp = forward_backward_chinchilla_step(
                    &mut model, None, &seqs, 1, 20261224, 0.0, None, false, false,
                )
                .bpb * ln2;
                w[idx] = orig - eps;
                model.tier3.core_blocks[1]
                    .topk_moe_ffn
                    .as_mut()
                    .unwrap()
                    .w_down_exp
                    .w = Buf::from_slice(&w);
                let lm = forward_backward_chinchilla_step(
                    &mut model, None, &seqs, 1, 20261224, 0.0, None, false, false,
                )
                .bpb * ln2;
                w[idx] = orig;
                model.tier3.core_blocks[1]
                    .topk_moe_ffn
                    .as_mut()
                    .unwrap()
                    .w_down_exp
                    .w = Buf::from_slice(&w);
                let num = (lp - lm) / (2.0 * (eps as f64));
                max_abs_err = max_abs_err.max(((g[idx] as f64) - num).abs());
            }
        }
        {
            let mut w = model.tier3.core_blocks[1]
                .topk_moe_ffn
                .as_ref()
                .unwrap()
                .w_router_ffn
                .w
                .to_vec();
            let g = model.tier3.core_blocks[1]
                .topk_moe_ffn
                .as_ref()
                .unwrap()
                .w_router_ffn
                .g
                .to_vec();
            // Expert 2 row (`2*64..3*64`) in block 1 router
            for idx in [2 * 64 + 1, 2 * 64 + 13, 3 * 64 + 7] {
                let orig = w[idx];
                w[idx] = orig + eps;
                model.tier3.core_blocks[1]
                    .topk_moe_ffn
                    .as_mut()
                    .unwrap()
                    .w_router_ffn
                    .w = Buf::from_slice(&w);
                let lp = forward_backward_chinchilla_step(
                    &mut model, None, &seqs, 1, 20261224, 0.0, None, false, false,
                )
                .bpb * ln2;
                w[idx] = orig - eps;
                model.tier3.core_blocks[1]
                    .topk_moe_ffn
                    .as_mut()
                    .unwrap()
                    .w_router_ffn
                    .w = Buf::from_slice(&w);
                let lm = forward_backward_chinchilla_step(
                    &mut model, None, &seqs, 1, 20261224, 0.0, None, false, false,
                )
                .bpb * ln2;
                w[idx] = orig;
                model.tier3.core_blocks[1]
                    .topk_moe_ffn
                    .as_mut()
                    .unwrap()
                    .w_router_ffn
                    .w = Buf::from_slice(&w);
                let num = (lp - lm) / (2.0 * (eps as f64));
                max_abs_err = max_abs_err.max(((g[idx] as f64) - num).abs());
            }
        }

        // 3) Verify BF16 Tensor-Core vs Exact FP32 MoE Gradient Cosine under matched routing (`cos > 0.999`),
        //    then reset `router_bias = 0` to verify multi-expert routing load distribution + chunked Batched RC-Muon!
        backend::set_tf32(false);
        model.zero_grad();
        let _ = forward_backward_chinchilla_step(
            &mut model, None, &seqs, 1, 20261224, 0.0, None, true, false,
        );
        let g_up_fp32 = model.tier3.core_blocks[0]
            .topk_moe_ffn
            .as_ref()
            .unwrap()
            .w_up_exp
            .g
            .to_vec();
        let g_rt_fp32 = model.tier3.core_blocks[1]
            .topk_moe_ffn
            .as_ref()
            .unwrap()
            .w_router_ffn
            .g
            .to_vec();

        backend::set_tf32(true);
        model.zero_grad();
        let _ = forward_backward_chinchilla_step(
            &mut model, None, &seqs, 1, 20261224, 0.0, None, true, false,
        );
        let g_up_bf16 = model.tier3.core_blocks[0]
            .topk_moe_ffn
            .as_ref()
            .unwrap()
            .w_up_exp
            .g
            .to_vec();
        let g_rt_bf16 = model.tier3.core_blocks[1]
            .topk_moe_ffn
            .as_ref()
            .unwrap()
            .w_router_ffn
            .g
            .to_vec();

        let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nb.sqrt() + 1e-12)
        };
        let cos_up = cos_sim(&g_up_fp32, &g_up_bf16);
        let cos_rt = cos_sim(&g_rt_fp32, &g_rt_bf16);

        // Multi-expert zero-bias routing + Aux-Loss-Free bias update + chunked RC-Muon step
        for blk in &mut model.tier3.core_blocks {
            blk.topk_moe_ffn.as_mut().unwrap().router_bias = Buf::zeros(6);
        }
        model.zero_grad();
        let _ = forward_backward_chinchilla_step(
            &mut model, None, &seqs, 2, 20261224, 0.0, None, true, false,
        );
        let (min_f, max_f) = model.tier3.update_topk_moe_balance(0.01);
        let gnorm = step_rc_muon_adamw_chinchilla(&mut model, None, 1, 1.5e-3, 0.05, 1.0);
        backend::set_tf32(false);
        assert!(
            max_abs_err < 1.0e-4
                && cos_up > 0.999
                && cos_rt > 0.999
                && gnorm.is_finite()
                && min_f > 0.05
                && max_f < 0.85,
            "Gate CB-4 FAILED: gradcheck max_abs={:.3e} cos_up={:.5} cos_rt={:.5} gnorm={} load=({:.3},{:.3})",
            max_abs_err,
            cos_up,
            cos_rt,
            gnorm,
            min_f,
            max_f
        );
        println!(
            "  [GATE CB-4 PASS] Aux-Loss-Free Shared+Top-2 Coarse-MoE | Leak={:.6e} | Gradcheck={:.3e} | BF16/FP32 Cos=({:.5},{:.5})",
            max_leak, max_abs_err, cos_up, cos_rt
        );
    }

    // Gate CB-5: Multi-Microstep Gradient Accumulation (`4 x B=1 @ 0.25 == 1 x B=4 @ 1.0`) + Per-Expert Data-Clock RC-Muon Parity
    {
        backend::set_tf32(false);
        let mut m_acc = Galois02Model::new(SPEC_MICRO, 20261225);
        m_acc
            .tier3
            .enable_coarse_topk_moe(6, 16, 16, 0.80, 20261225);
        let mut e_acc = JointSparseEngram::new(SPEC_MICRO.d2, 32, 8, 20261225);

        let mut m_ref = Galois02Model::new(SPEC_MICRO, 20261225);
        m_ref
            .tier3
            .enable_coarse_topk_moe(6, 16, 16, 0.80, 20261225);
        let mut e_ref = JointSparseEngram::new(SPEC_MICRO.d2, 32, 8, 20261225);

        // Four distinct 48-byte UTF-8 sequences (ASCII code + Japanese UTF-8) so every microstep has exact `nb = 48` (`4 * 48 = 192`)
        let pad48 = |raw: &[u8]| -> Vec<u8> {
            let mut v = raw.to_vec();
            while v.len() + 1 < 48 {
                v.push(b' ');
            }
            v.truncate(47);
            v.push(b'\n');
            assert_eq!(v.len(), 48);
            v
        };
        let v0 = pad48(b"fn f(x: i32) -> i32 { x + 42 } // a");
        let v1 = pad48(b"let y = f(10) * 3; // rust code 123");
        let v2 = pad48("東京と京都の天気です。".as_bytes());
        let v3 = pad48("勾配累積とRC-Muonの検証!".as_bytes());
        let all_seqs: [&[u8]; 4] = [&v0, &v1, &v2, &v3];

        m_acc.zero_grad();
        e_acc.zero_all_grad_including_sparse();
        let mut bpb_acc = 0.0f64;
        for s in &all_seqs {
            let st = forward_backward_chinchilla_microstep(
                &mut m_acc,
                Some(&mut e_acc),
                &[*s],
                2,
                0,
                0.0,
                None,
                0.25,
                true,
                false,
            );
            bpb_acc += 0.25 * st.bpb;
        }

        m_ref.zero_grad();
        e_ref.zero_all_grad_including_sparse();
        let st_ref = forward_backward_chinchilla_microstep(
            &mut m_ref,
            Some(&mut e_ref),
            &all_seqs,
            2,
            0,
            0.0,
            None,
            1.0,
            true,
            false,
        );

        let bpb_diff = (bpb_acc - st_ref.bpb).abs();
        let loads_acc = m_acc.tier3.peek_topk_moe_load().unwrap();
        let loads_ref = m_ref.tier3.peek_topk_moe_load().unwrap();
        let mut max_load_diff = 0.0f32;
        for (la, lr_blk) in loads_acc.iter().zip(loads_ref.iter()) {
            for (&fa, &fr) in la.iter().zip(lr_blk.iter()) {
                max_load_diff = max_load_diff.max((fa - fr).abs());
            }
        }

        let mut max_grad_diff = 0.0f32;
        let mut max_sparse_grad_diff = 0.0f32;
        let w0_ref: Vec<Vec<f32>> = {
            let mut pa = m_acc.collect_params();
            e_acc.collect_dense_params(&mut pa);
            let mut pr = m_ref.collect_params();
            e_ref.collect_dense_params(&mut pr);
            for (a, r) in pa.iter().zip(pr.iter()) {
                for (&ga, &gr) in a.g.to_vec().iter().zip(r.g.to_vec().iter()) {
                    max_grad_diff = max_grad_diff.max((ga - gr).abs());
                }
            }
            for row in 0..(4 * 32) {
                for d in 0..8 {
                    max_sparse_grad_diff = max_sparse_grad_diff
                        .max(
                            (e_acc.word_table.get_g(row, d) - e_ref.word_table.get_g(row, d)).abs(),
                        )
                        .max(
                            (e_acc.byte_table.get_g(row, d) - e_ref.byte_table.get_g(row, d)).abs(),
                        );
                }
            }
            pr.iter().map(|p| p.w.to_vec()).collect()
        };

        let gn_acc = step_rc_muon_adamw_chinchilla_dtau(
            &mut m_acc,
            Some(&mut e_acc),
            1,
            1.2e-3,
            0.05,
            1.0,
            4.0,
        );
        let gn_ref = step_rc_muon_adamw_chinchilla_dtau(
            &mut m_ref,
            Some(&mut e_ref),
            1,
            1.2e-3,
            0.05,
            1.0,
            4.0,
        );

        let mut max_adam_w_diff = 0.0f32;
        let mut max_sparse_w_diff = 0.0f32;
        let mut max_muon_w_diff = 0.0f32;
        let (mut dot_dw, mut na_dw, mut nr_dw) = (0.0f64, 0.0f64, 0.0f64);
        {
            let mut pa = m_acc.collect_params();
            e_acc.collect_dense_params(&mut pa);
            let mut pr = m_ref.collect_params();
            e_ref.collect_dense_params(&mut pr);
            for ((a, r), w0) in pa.iter().zip(pr.iter()).zip(w0_ref.iter()) {
                let wa_v = a.w.to_vec();
                let wr_v = r.w.to_vec();
                for ((&wa, &wr), &w_init) in wa_v.iter().zip(wr_v.iter()).zip(w0.iter()) {
                    let d = (wa - wr).abs();
                    if a.use_rc_muon {
                        max_muon_w_diff = max_muon_w_diff.max(d);
                        let dwa = (wa - w_init) as f64;
                        let dwr = (wr - w_init) as f64;
                        dot_dw += dwa * dwr;
                        na_dw += dwa * dwa;
                        nr_dw += dwr * dwr;
                    } else {
                        max_adam_w_diff = max_adam_w_diff.max(d);
                    }
                }
            }
            for row in 0..(4 * 32) {
                for d in 0..8 {
                    max_sparse_w_diff = max_sparse_w_diff
                        .max(
                            (e_acc.word_table.get_w(row, d) - e_ref.word_table.get_w(row, d)).abs(),
                        )
                        .max(
                            (e_acc.byte_table.get_w(row, d) - e_ref.byte_table.get_w(row, d)).abs(),
                        );
                }
            }
        }
        let muon_dw_cos = dot_dw / (na_dw.sqrt() * nr_dw.sqrt() + 1e-18);
        assert!(
            bpb_diff < 1e-5
                && max_load_diff < 1e-6
                && max_grad_diff < 1e-5
                && max_sparse_grad_diff < 1e-5
                && (gn_acc - gn_ref).abs() < 1e-5
                && max_adam_w_diff < 1e-5
                && max_sparse_w_diff < 1e-5
                && muon_dw_cos > 0.99995,
            "Gate CB-5 FAILED: bpb={:.3e} load={:.3e} g={:.3e} sg={:.3e} adam_w={:.3e} sp_w={:.3e} muon_w={:.3e} muon_cos={:.6}",
            bpb_diff,
            max_load_diff,
            max_grad_diff,
            max_sparse_grad_diff,
            max_adam_w_diff,
            max_sparse_w_diff,
            max_muon_w_diff,
            muon_dw_cos
        );
        println!(
            "  [GATE CB-5 PASS] 4x Microstep GradAccum + Per-Expert Data-Clock RC-Muon(dtau=4) | GradDiff={:.3e} | SparseWDiff={:.3e} | AdamWDiff={:.3e} | MuonBF16Cos={:.6}",
            max_grad_diff.max(max_sparse_grad_diff), max_sparse_w_diff, max_adam_w_diff, muon_dw_cos
        );
    }

    // Gate CB-6: Multi-Rate Data-Clock `RC-Muon` (`K_exp = 3` Backbone-Every-Step / Expert-Accumulated
    //            Exactness, `0x0` Intermediate & Idle-Expert XOR, and Dedicated MoE BF16 Cache Epoch)
    {
        ffi::moe_clear_cache();
        backend::set_tf32(true);
        let seed_mr = 20261226u64;
        let mut model = Galois02Model::new(SPEC_MICRO, seed_mr);
        model.tier3.enable_coarse_topk_moe(6, 32, 32, 0.50, seed_mr);
        let mut eng = JointSparseEngram::new(SPEC_MICRO.d2, 128, 16, seed_mr);

        let mut model_ref = Galois02Model::new(SPEC_MICRO, seed_mr);
        model_ref
            .tier3
            .enable_coarse_topk_moe(6, 32, 32, 0.50, seed_mr);
        let mut eng_ref = JointSparseEngram::new(SPEC_MICRO.d2, 128, 16, seed_mr);

        let s_a0: &[u8] = b"fn multirate_step1(x: f32) -> f32 { x * x + 2.0 }\n";
        let s_a1: &[u8] = b"\xe3\x83\x9e\xe3\x83\xab\xe3\x83\x81\xe3\x83\xac\xe3\x83\xbc\xe3\x83\x88RC-Muon\xe3\x81\xae1\xe3\x82\xb9\xe3\x83\x86\xe3\x83\x83\xe3\x83\x97\xe7\x9b\xae\xe6\xa4\x9c\xe8\xa8\xbc\n";
        let s_b0: &[u8] = b"pub struct MultiRateMoE { pub k_exp: usize, pub eta: f32 }\n";
        let s_b1: &[u8] = b"\xe5\x85\xb1\xe6\x9c\x89\xe5\xb9\xb9\xe3\x81\xaf\xe6\xaf\x8e\xe3\x82\xb9\xe3\x83\x86\xe3\x83\x83\xe3\x83\x97\xe6\x9b\xb4\xe6\x96\xb0\xe3\x81\x97\xe5\xb0\x82\xe9\x96\x80\xe5\xae\xb6\xe3\x81\xaf\xe8\x93\x84\xe7\xa9\x8d\xe3\x81\x99\xe3\x82\x8b\n";
        let s_c0: &[u8] = b"let dtau_e = (k_exp as f32) * (f_e / target).clamp(0.25, 1.15);\n";
        let s_c1: &[u8] = b"\xe9\x81\xb7\xe7\xa7\xbb\xe5\x91\xa8\xe6\x9c\x9f\xe3\x81\xa7BF16\xe9\x87\x8d\xe3\x81\xbf\xe3\x82\xad\xe3\x83\xa3\xe3\x83\x83\xe3\x82\xb7\xe3\x83\xa5\xe3\x82\x92\xe6\x9b\xb4\xe6\x96\xb0\xe3\x81\x99\xe3\x82\x8b\n";

        let w_exp0_init = model.tier3.core_blocks[0]
            .topk_moe_ffn
            .as_ref()
            .unwrap()
            .w_up_exp
            .w
            .to_vec();
        let w_sh0_init = model.tier3.core_blocks[0]
            .topk_moe_ffn
            .as_ref()
            .unwrap()
            .w_up_sh
            .w
            .to_vec();

        // Step 1 (`step_experts = false`): Backbone updates, Routed Experts accumulate (`0x0` weight XOR!)
        model.zero_grad();
        eng.zero_all_grad_including_sparse();
        let _ = forward_backward_chinchilla_microstep(
            &mut model,
            Some(&mut eng),
            &[s_a0, s_a1],
            2,
            20261227,
            0.0,
            None,
            1.0,
            true,
            false,
        );
        let g_exp_step1 = model.tier3.core_blocks[0]
            .topk_moe_ffn
            .as_ref()
            .unwrap()
            .w_up_exp
            .g
            .to_vec();
        let _ = step_rc_muon_adamw_chinchilla_multirate(
            &mut model,
            Some(&mut eng),
            1,
            1.5e-3,
            0.05,
            1.0,
            false,
            1,
            None,
        );

        let w_exp_after1 = model.tier3.core_blocks[0]
            .topk_moe_ffn
            .as_ref()
            .unwrap()
            .w_up_exp
            .w
            .to_vec();
        let w_sh_after1 = model.tier3.core_blocks[0]
            .topk_moe_ffn
            .as_ref()
            .unwrap()
            .w_up_sh
            .w
            .to_vec();
        let g_exp_after1 = model.tier3.core_blocks[0]
            .topk_moe_ffn
            .as_ref()
            .unwrap()
            .w_up_exp
            .g
            .to_vec();

        let xor_exp1: u32 = w_exp0_init
            .iter()
            .zip(w_exp_after1.iter())
            .map(|(a, b)| a.to_bits() ^ b.to_bits())
            .fold(0u32, |acc, x| acc | x);
        let xor_g1: u32 = g_exp_step1
            .iter()
            .zip(g_exp_after1.iter())
            .map(|(a, b)| a.to_bits() ^ b.to_bits())
            .fold(0u32, |acc, x| acc | x);
        let sh_diff1 = w_sh0_init
            .iter()
            .zip(w_sh_after1.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            xor_exp1 == 0 && xor_g1 == 0 && sh_diff1 > 1e-4,
            "Gate CB-6 Step 1 FAILED: xor_exp1=0x{:x} xor_g1=0x{:x} sh_diff1={:.3e}",
            xor_exp1,
            xor_g1,
            sh_diff1
        );

        // Run the exact same Step 1 on `(model_ref, eng_ref)` so post-Step-1 Backbone & SparseEngram weights are bit-identical!
        model_ref.zero_grad();
        eng_ref.zero_all_grad_including_sparse();
        let _ = forward_backward_chinchilla_microstep(
            &mut model_ref,
            Some(&mut eng_ref),
            &[s_a0, s_a1],
            2,
            20261227,
            0.0,
            None,
            1.0,
            true,
            false,
        );
        let _ = step_rc_muon_adamw_chinchilla_multirate(
            &mut model_ref,
            Some(&mut eng_ref),
            1,
            1.5e-3,
            0.05,
            1.0,
            false,
            1,
            None,
        );

        // Step 2 (`step_experts = false`): `zero_grad_selective(false)` must preserve Step 1 expert `.g` and add Step 2!
        model.zero_grad_selective(false);
        eng.zero_dense_grad();
        let _ = forward_backward_chinchilla_microstep(
            &mut model,
            Some(&mut eng),
            &[s_b0, s_b1],
            2,
            20261228,
            0.0,
            None,
            1.0,
            true,
            false,
        );
        model_ref.zero_grad();
        eng_ref.zero_all_grad_including_sparse();
        let _ = forward_backward_chinchilla_microstep(
            &mut model_ref,
            Some(&mut eng_ref),
            &[s_b0, s_b1],
            2,
            20261228,
            0.0,
            None,
            1.0,
            true,
            false,
        );
        let g_exp_accum2 = model.tier3.core_blocks[0]
            .topk_moe_ffn
            .as_ref()
            .unwrap()
            .w_up_exp
            .g
            .to_vec();
        let g_exp_only2 = model_ref.tier3.core_blocks[0]
            .topk_moe_ffn
            .as_ref()
            .unwrap()
            .w_up_exp
            .g
            .to_vec();
        let max_accum2_err = g_exp_accum2
            .iter()
            .zip(g_exp_step1.iter().zip(g_exp_only2.iter()))
            .map(|(&ga, (&g1, &g2))| (ga - (g1 + g2)).abs())
            .fold(0.0f32, f32::max);
        let _ = step_rc_muon_adamw_chinchilla_multirate(
            &mut model,
            Some(&mut eng),
            2,
            1.5e-3,
            0.05,
            1.0,
            false,
            2,
            None,
        );
        let w_exp_after2 = model.tier3.core_blocks[0]
            .topk_moe_ffn
            .as_ref()
            .unwrap()
            .w_up_exp
            .w
            .to_vec();
        let xor_exp2: u32 = w_exp0_init
            .iter()
            .zip(w_exp_after2.iter())
            .map(|(a, b)| a.to_bits() ^ b.to_bits())
            .fold(0u32, |acc, x| acc | x);
        assert!(
            max_accum2_err < 1e-6 && xor_exp2 == 0,
            "Gate CB-6 Step 2 FAILED: max_accum2_err={:.3e} xor_exp2=0x{:x}",
            max_accum2_err,
            xor_exp2
        );

        // Step 3 (`step_experts = true`, `m_exp = 3`): active experts update, idle expert (`e = 5`, `load = 0.0`) freezes (`0x0`), `.g` zeros, BF16 cache refreshes!
        model.zero_grad_selective(false);
        eng.zero_dense_grad();
        let _ = forward_backward_chinchilla_microstep(
            &mut model,
            Some(&mut eng),
            &[s_c0, s_c1],
            2,
            20261229,
            0.0,
            None,
            1.0,
            true,
            false,
        );
        let n_blk = model.tier3.core_blocks.len();
        let mut fake_loads = vec![vec![2.0f32 / 6.0; 6]; n_blk];
        for bl in &mut fake_loads {
            bl[5] = 0.0; // Force expert 5 idle
        }
        let _ = step_rc_muon_adamw_chinchilla_multirate(
            &mut model,
            Some(&mut eng),
            3,
            1.5e-3,
            0.05,
            1.0,
            true,
            3,
            Some(&fake_loads),
        );
        let w_exp_after3 = model.tier3.core_blocks[0]
            .topk_moe_ffn
            .as_ref()
            .unwrap()
            .w_up_exp
            .w
            .to_vec();
        let g_exp_after3 = model.tier3.core_blocks[0]
            .topk_moe_ffn
            .as_ref()
            .unwrap()
            .w_up_exp
            .g
            .to_vec();
        let sub_elems = 32 * SPEC_MICRO.d3;
        let act_exp_diff = w_exp0_init[0..(5 * sub_elems)]
            .iter()
            .zip(w_exp_after3[0..(5 * sub_elems)].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let idle_exp_xor: u32 = w_exp0_init[(5 * sub_elems)..(6 * sub_elems)]
            .iter()
            .zip(w_exp_after3[(5 * sub_elems)..(6 * sub_elems)].iter())
            .map(|(a, b)| a.to_bits() ^ b.to_bits())
            .fold(0u32, |acc, x| acc | x);
        let max_rem_g3 = g_exp_after3.iter().map(|x| x.abs()).fold(0.0f32, f32::max);

        // Verify BF16 expert weight cache was properly invalidated on Step 3 (`eval_bpb` before vs after `moe_clear_cache` == `0x0`!)
        let bpb_cached = eval_heldout_bpb(&mut model, Some(&mut eng), &[s_a0, s_b1], 2, 2);
        ffi::moe_clear_cache();
        let bpb_fresh = eval_heldout_bpb(&mut model, Some(&mut eng), &[s_a0, s_b1], 2, 2);
        let cache_bpb_diff = (bpb_cached - bpb_fresh).abs();

        assert!(
            act_exp_diff > 1e-4 && idle_exp_xor == 0 && max_rem_g3 == 0.0 && cache_bpb_diff < 1e-9,
            "Gate CB-6 Step 3 FAILED: act_diff={:.3e} idle_xor=0x{:x} rem_g={:.3e} cache_diff={:.3e}",
            act_exp_diff,
            idle_exp_xor,
            max_rem_g3,
            cache_bpb_diff
        );
        println!(
            "  [GATE CB-6 PASS] Multi-Rate Data-Clock RC-Muon (Backbone=1, Experts K=3) | AccumDiff={:.3e} | Interm/IdleXOR=0x0 | CacheParity={:.1e}",
            max_accum2_err,
            cache_bpb_diff
        );
    }

    // Gate CB-7: v6 Coarse-MoE + JointSparseEngram Atomic Checkpoint Save -> Load -> Resume Bit-Exactness (`0x0` XOR)
    {
        ffi::moe_clear_cache();
        backend::set_tf32(true);
        let seed_ck = 20261230u64;
        let mut m1 = Galois02Model::new(SPEC_MICRO, seed_ck);
        m1.tier3.enable_coarse_topk_moe(6, 32, 32, 0.16, seed_ck);
        let mut e1 = JointSparseEngram::new(SPEC_MICRO.d2, 128, 16, seed_ck);

        let s0: &[u8] =
            b"fn ckpt_roundtrip(a: u64) -> u64 { a.wrapping_mul(6364136223846793005) }\n";
        let s1: &[u8] = b"\xe3\x83\x81\xe3\x82\xa7\xe3\x83\x83\xe3\x82\xaf\xe3\x83\x9d\xe3\x82\xa4\xe3\x83\xb3\xe3\x83\x88\xe5\xae\x8c\xe5\x85\xa8\xe5\x86\x8d\xe9\x96\x8b\xe3\x81\xae\xe6\xa4\x9c\xe8\xa8\xbc\n";

        m1.zero_grad();
        e1.zero_all_grad_including_sparse();
        let _ = forward_backward_chinchilla_microstep(
            &mut m1,
            Some(&mut e1),
            &[s0, s1],
            2,
            20261231,
            0.0,
            None,
            1.0,
            true,
            false,
        );
        let _ = m1.tier3.update_topk_moe_balance(0.02);
        let loads1 = m1.tier3.peek_topk_moe_load();
        let _ = step_rc_muon_adamw_chinchilla_multirate(
            &mut m1,
            Some(&mut e1),
            1,
            1.5e-3,
            0.05,
            1.0,
            true,
            1,
            loads1.as_deref(),
        );

        let tmp_m = PathBuf::from("/tmp/galois02_gate_cb7_test.galois02.ckpt");
        let tmp_e = JointSparseEngram::companion_path(&tmp_m);
        let meta_in = super::model::CheckpointMeta {
            preset_name: SPEC_MICRO.name.to_string(),
            step: 1,
            active_loops: 2,
            dataset_cursor: 16,
            rng_state: 777,
            best_val_bpb: 4.5,
            wsd_phase: "stable".to_string(),
            decay_start_step: 80,
            total_steps: 100,
            base_lr: 1.5e-3,
            total_bytes_seen: 128,
        };
        m1.save_checkpoint(&tmp_m, &meta_in)
            .expect("save v6 MoE checkpoint");
        e1.save_checkpoint(&tmp_e)
            .expect("save JointSparseEngram checkpoint");

        let (mut m2, meta_out) =
            Galois02Model::load_checkpoint(&tmp_m).expect("load v6 MoE checkpoint");
        let mut e2 =
            JointSparseEngram::load_checkpoint(&tmp_e).expect("load JointSparseEngram checkpoint");
        let _ = fs::remove_file(&tmp_m);
        let _ = fs::remove_file(&tmp_e);
        assert_eq!(meta_out.step, 1);

        // 1) Bit-exact (`0x0` XOR) restored state across ALL model `(w, m, v, router_bias)` & SparseEngram `(w, m, v, upd)` + Eval parity (`0.0`)
        let mut load_xor = 0u32;
        for (pa, pb) in m1.collect_params().iter().zip(m2.collect_params().iter()) {
            for (xa, xb) in pa.w.to_vec().iter().zip(pb.w.to_vec().iter()) {
                load_xor |= xa.to_bits() ^ xb.to_bits();
            }
            for (xa, xb) in pa.m.to_vec().iter().zip(pb.m.to_vec().iter()) {
                load_xor |= xa.to_bits() ^ xb.to_bits();
            }
            for (xa, xb) in pa.v.to_vec().iter().zip(pb.v.to_vec().iter()) {
                load_xor |= xa.to_bits() ^ xb.to_bits();
            }
        }
        for (ba, bb) in m1.tier3.core_blocks.iter().zip(m2.tier3.core_blocks.iter()) {
            let rba = ba.topk_moe_ffn.as_ref().unwrap().router_bias.to_vec();
            let rbb = bb.topk_moe_ffn.as_ref().unwrap().router_bias.to_vec();
            for (xa, xb) in rba.iter().zip(rbb.iter()) {
                load_xor |= xa.to_bits() ^ xb.to_bits();
            }
        }
        let (sw1_0, sm1_0, sv1_0, su1_0) = e1.word_table.dump_state();
        let (sw2_0, sm2_0, sv2_0, su2_0) = e2.word_table.dump_state();
        for (xa, xb) in sw1_0.iter().zip(sw2_0.iter()) {
            load_xor |= xa.to_bits() ^ xb.to_bits();
        }
        for (xa, xb) in sm1_0.iter().zip(sm2_0.iter()) {
            load_xor |= xa.to_bits() ^ xb.to_bits();
        }
        for (xa, xb) in sv1_0.iter().zip(sv2_0.iter()) {
            load_xor |= xa.to_bits() ^ xb.to_bits();
        }
        for (ua, ub) in su1_0.iter().zip(su2_0.iter()) {
            load_xor |= ua ^ ub;
        }

        let eval1 = eval_heldout_bpb(&mut m1, Some(&mut e1), &[s0, s1], 2, 2);
        let eval2 = eval_heldout_bpb(&mut m2, Some(&mut e2), &[s0, s1], 2, 2);
        let eval_diff = (eval1 - eval2).abs();

        // 2) Next Multi-Rate step parity (within atomic bucket-order FP32/BF16 roundoff `< 2e-5`)
        m1.zero_grad();
        e1.zero_dense_grad();
        let _ = forward_backward_chinchilla_microstep(
            &mut m1,
            Some(&mut e1),
            &[s1, s0],
            2,
            20261300,
            0.0,
            None,
            1.0,
            true,
            false,
        );
        let l1 = m1.tier3.peek_topk_moe_load();
        let _ = step_rc_muon_adamw_chinchilla_multirate(
            &mut m1,
            Some(&mut e1),
            2,
            1.5e-3,
            0.05,
            1.0,
            true,
            1,
            l1.as_deref(),
        );

        m2.zero_grad();
        e2.zero_dense_grad();
        let _ = forward_backward_chinchilla_microstep(
            &mut m2,
            Some(&mut e2),
            &[s1, s0],
            2,
            20261300,
            0.0,
            None,
            1.0,
            true,
            false,
        );
        let l2 = m2.tier3.peek_topk_moe_load();
        let _ = step_rc_muon_adamw_chinchilla_multirate(
            &mut m2,
            Some(&mut e2),
            2,
            1.5e-3,
            0.05,
            1.0,
            true,
            1,
            l2.as_deref(),
        );

        let mut max_resumed_diff = 0.0f32;
        for (pa, pb) in m1.collect_params().iter().zip(m2.collect_params().iter()) {
            for (xa, xb) in pa.w.to_vec().iter().zip(pb.w.to_vec().iter()) {
                max_resumed_diff = max_resumed_diff.max((xa - xb).abs());
            }
        }
        let (sw1, _, _, _) = e1.word_table.dump_state();
        let (sw2, _, _, _) = e2.word_table.dump_state();
        for (xa, xb) in sw1.iter().zip(sw2.iter()) {
            max_resumed_diff = max_resumed_diff.max((xa - xb).abs());
        }
        assert!(
            load_xor == 0 && eval_diff == 0.0 && max_resumed_diff < 2e-5,
            "Gate CB-7 FAILED: load_xor=0x{:x} eval_diff={:.3e} resumed_diff={:.3e}",
            load_xor,
            eval_diff,
            max_resumed_diff
        );
        println!(
            "  [GATE CB-7 PASS] v6 Coarse-MoE + SparseEngram Checkpoint Save/Resume | LoadXOR=0x{:x} | EvalDiff={:.1e} | ResumedStepDiff={:.3e}",
            load_xor, eval_diff, max_resumed_diff
        );
    }

    println!("=========================================================================================================");
    println!("  [ALL 8 CHINCHILLA-BREAKER RIGOR GATES (CB-0 .. CB-7) PASSED!]");
    println!("=========================================================================================================");
}

// =============================================================================
// Multi-Arm Iso-Time & Iso-FLOPs GPU Chinchilla-Breaking Falsification Arena
// =============================================================================

#[derive(Clone, Debug)]
pub struct TrajectoryPoint {
    pub wall_sec: f64,
    pub steps: usize,
    pub seen_mb: f64,
    pub active_tflops_cum: f64,
    pub hd_val_bpb: f64,
    pub ja_val_bpb: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct CoarseMoEConfig {
    pub n_routed: usize,
    pub f_shared: usize,
    pub f_exp: usize,
    pub router_std_scale: f32,
    pub bias_gamma: f32,
}

#[derive(Clone, Debug)]
pub struct ArmReport {
    pub name: String,
    pub active_dense_m: f64,
    pub sparse_o1_m: f64,
    pub total_unique_m: f64,
    pub uses_ref_prior: bool,
    pub ref_score_sec: f64,
    pub target_wall_sec: f64,
    pub final_steps: usize,
    pub avg_loops: f64,
    pub seen_mb: f64,
    pub kb_per_sec: f64,
    pub active_tflops_cum: f64,
    pub final_hd_val_bpb: f64,
    pub final_ja_val_bpb: f64,
    pub moe_load_min_max: Option<(f32, f32)>,
    pub points: Vec<TrajectoryPoint>,
}

pub fn eval_heldout_bpb(
    model: &mut Galois02Model,
    mut eng_opt: Option<&mut JointSparseEngram>,
    val_slices: &[&[u8]],
    batch_size: usize,
    eval_loops: usize,
) -> f64 {
    let mut sum_bpb = 0.0f64;
    let mut n_batches = 0usize;
    for chunk in val_slices.chunks(batch_size) {
        let st = forward_backward_chinchilla_step(
            model,
            eng_opt.as_deref_mut(),
            chunk,
            eval_loops,
            0,
            0.0,
            None,
            false,
            false,
        );
        sum_bpb += st.bpb;
        n_batches += 1;
    }
    sum_bpb / (n_batches.max(1) as f64)
}

/// Wall-clock-synchronized WSD schedule (`0..8%` linear warmup, `8..75%` stable, `75..100%` cosine cooldown)
/// so every arm experiences identical LR warmup, plateau, and cosine cooldown over its exact wall-clock budget.
fn wallclock_wsd_lr(elapsed_s: f64, budget_s: f64, base_lr: f32) -> f32 {
    let p = (elapsed_s / budget_s.max(1.0)).clamp(0.0, 1.0) as f32;
    let min_lr = base_lr * 0.02;
    if p < 0.08 {
        let f = (p / 0.08).max(0.04);
        base_lr * f
    } else if p < 0.75 {
        base_lr
    } else {
        let q = ((p - 0.75) / 0.25).clamp(0.0, 1.0);
        let cos = 0.5 * (1.0 + (std::f32::consts::PI * q).cos());
        min_lr + (base_lr - min_lr) * cos
    }
}

/// Non-collapsing multi-loop dynamic compute schedule:
///   - `0..55%` budget: deterministic cycle `[1, 2, 3, 2]` (`E[R] = 2.00`, keeps both `alpha_loop[1]` & `alpha_loop[2]` active!)
///   - `55..78%` budget: `[2, 3]` (`E[R] = 2.50`)
///   - `78..100%` WSD Cooldown: `100% R = 3` so final evaluation at `R = 3` is 100% aligned!
fn dynamic_loops_at_progress(step: usize, elapsed_s: f64, budget_s: f64) -> usize {
    let p = (elapsed_s / budget_s.max(1.0)).clamp(0.0, 1.0);
    if p < 0.55 {
        match step & 3 {
            0 => 1,
            1 => 2,
            2 => 3,
            _ => 2,
        }
    } else if p < 0.78 {
        if (step & 1) == 0 {
            2
        } else {
            3
        }
    } else {
        3
    }
}

#[allow(clippy::too_many_arguments)]
fn run_single_arm(
    arm_name: &str,
    spec: Galois02Spec,
    train_corpus: &StreamingUtf8Corpus,
    hd_val_slices: &[&[u8]],
    ja_val_slices: &[&[u8]],
    cursor_start: u64,
    seed: u64,
    batch_size: usize,
    seq_bytes: usize,
    base_lr: f32,
    wd: f32,
    budget_sec: f64,
    moe_cfg: Option<CoarseMoEConfig>,
    use_sparse_engram: bool,
    engram_slots: usize,
    engram_dim: usize,
    use_dynamic_loops: bool,
    rho1_prescored: Option<(&[Vec<u8>], f64)>,
) -> ArmReport {
    run_single_arm_accum(
        arm_name,
        spec,
        train_corpus,
        hd_val_slices,
        ja_val_slices,
        cursor_start,
        seed,
        batch_size,
        seq_bytes,
        1,
        base_lr,
        wd,
        budget_sec,
        moe_cfg,
        use_sparse_engram,
        engram_slots,
        engram_dim,
        use_dynamic_loops,
        rho1_prescored,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_single_arm_accum(
    arm_name: &str,
    spec: Galois02Spec,
    train_corpus: &StreamingUtf8Corpus,
    hd_val_slices: &[&[u8]],
    ja_val_slices: &[&[u8]],
    cursor_start: u64,
    seed: u64,
    batch_size: usize,
    seq_bytes: usize,
    accum_steps: usize,
    base_lr: f32,
    wd: f32,
    budget_sec: f64,
    moe_cfg: Option<CoarseMoEConfig>,
    use_sparse_engram: bool,
    engram_slots: usize,
    engram_dim: usize,
    use_dynamic_loops: bool,
    rho1_prescored: Option<(&[Vec<u8>], f64)>,
) -> ArmReport {
    let accum = accum_steps.max(1);
    ffi::moe_clear_cache();
    backend::clear_pool();
    backend::set_tf32(true);

    let mut model = Galois02Model::new(spec, seed);
    if let Some(mc) = moe_cfg {
        model.tier3.enable_coarse_topk_moe(
            mc.n_routed,
            mc.f_shared,
            mc.f_exp,
            mc.router_std_scale,
            seed,
        );
    }
    let mut engram_opt = if use_sparse_engram {
        Some(JointSparseEngram::new(
            spec.d2,
            engram_slots,
            engram_dim,
            seed,
        ))
    } else {
        None
    };

    let n_core = model.spec.n_core;
    let d3 = model.spec.d3;
    let inactive_moe_params = moe_cfg
        .map(|mc| n_core * 2 * d3 * mc.n_routed.saturating_sub(2) * mc.f_exp)
        .unwrap_or(0);
    let delta_core_active_per_loop: isize = moe_cfg
        .map(|mc| {
            let moe_act = 2 * d3 * (mc.f_shared + 2 * mc.f_exp) + d3 * mc.n_routed;
            let dense_act = 2 * d3 * model.spec.ffn3_core;
            (n_core as isize) * ((moe_act as isize) - (dense_act as isize))
        })
        .unwrap_or(0);

    let base_unique = model.exact_unique_params();
    let base_active = base_unique.saturating_sub(inactive_moe_params);
    let extra_dense = engram_opt
        .as_ref()
        .map(|e| e.dense_param_count())
        .unwrap_or(0);
    let sparse_params = engram_opt
        .as_ref()
        .map(|e| e.sparse_param_count())
        .unwrap_or(0);
    let extra_gflops_b = engram_opt
        .as_ref()
        .map(|e| e.extra_gflops_per_byte())
        .unwrap_or(0.0);

    let active_dense_m = ((base_active + extra_dense) as f64) / 1e6;
    let sparse_o1_m = (sparse_params as f64) / 1e6;
    let total_unique_m = ((base_unique + extra_dense + sparse_params) as f64) / 1e6;

    println!("---------------------------------------------------------------------------------------------------------");
    println!(
        "  [Arm Start] {} | Budget={:.0}s | Accum={} ({}KB/step, dtau={:.1}) | Active={:.2}M | SparseO(1)={:.2}M | TotalUnique={:.2}M | MoE={} | DynLoop={}",
        arm_name,
        budget_sec,
        accum,
        (batch_size * seq_bytes * accum) / 1024,
        accum as f32,
        active_dense_m,
        sparse_o1_m,
        total_unique_m,
        moe_cfg
            .map(|m| format!("1+{}Top2@{}d", m.n_routed, m.f_exp))
            .unwrap_or_else(|| "Dense".to_string()),
        use_dynamic_loops
    );

    let mut rng = Rng::new(seed);
    let mut cursor = cursor_start;
    let mut step = 0usize;
    let mut sum_loops = 0usize;
    let mut cum_bytes = 0u64;
    let mut cum_tflops = 0.0f64;
    let mut accum_train_sec = 0.0f64;
    let ckpt_every_sec = if budget_sec >= 90.0 { 30.0f64 } else { 15.0f64 };
    let mut next_ckpt_sec = ckpt_every_sec;
    let mut last_moe_load: Option<(f32, f32)> = None;
    let mut points: Vec<TrajectoryPoint> = Vec::new();

    // Warmup 1 step to ensure BF16 weight cache & cublas/kernels are hot before clock starts
    {
        let mut warm_cur = cursor_start;
        let mut warm_rng = Rng::new(seed ^ 0xDEAD_BEEF);
        let warm_slices = train_corpus.sample_chinchilla_batch(
            &mut warm_rng,
            &mut warm_cur,
            batch_size,
            seq_bytes,
            seed,
        );
        let _ = forward_backward_chinchilla_step(
            &mut model,
            engram_opt.as_mut(),
            &warm_slices,
            3,
            0,
            0.0,
            None,
            false,
            false,
        );
        backend::sync();
        println!(
            "    [Warmup Ready] Live VRAM = {:.0} MiB",
            backend::vram_used_mb()
        );
    }

    while accum_train_sec < budget_sec {
        let step_idx = step;
        let next_step = step + 1;
        let lr_raw = wallclock_wsd_lr(accum_train_sec, budget_sec, base_lr);
        let lr = if accum > 1 && (accum_train_sec / budget_sec.max(1.0)) < 0.75 {
            let min_warm_steps = 5.0f32;
            let step_ramp = ((next_step as f32) / min_warm_steps).clamp(0.20, 1.0);
            lr_raw.min(base_lr * step_ramp)
        } else {
            lr_raw
        };

        let t0 = Instant::now();
        model.zero_grad();
        if let Some(ref mut eng) = engram_opt {
            eng.zero_dense_grad();
        }
        let grad_mult = 1.0f32 / (accum as f32);
        let mut mean_bpb = 0.0f64;
        let mut step_micro_loops = 0usize;
        let mut step_tflops = 0.0f64;
        let micro_b = (batch_size * seq_bytes) as f64;
        let mut avg_blk_util = vec![[0.0f32; 4]; n_core];
        let mut avg_moe_loads: Option<Vec<Vec<f32>>> =
            moe_cfg.map(|mc| vec![vec![0.0f32; mc.n_routed]; n_core]);
        for m_idx in 0..accum {
            if m_idx > 0 && moe_cfg.is_some() {
                ffi::moe_zero_load();
            }
            let micro_global_idx = step_idx * accum + m_idx;
            let r_micro = if use_dynamic_loops {
                dynamic_loops_at_progress(micro_global_idx + 1, accum_train_sec, budget_sec)
            } else {
                3
            };
            step_micro_loops += r_micro;
            let moe_delta_gflops_b =
                6.0 * ((r_micro as f64) * (delta_core_active_per_loop as f64) / 4.20) / 1e9;
            let gflops_b = (model.spec.breakdown(r_micro).est_gflops_per_byte
                + moe_delta_gflops_b
                + extra_gflops_b)
                .max(1e-6);
            step_tflops += (gflops_b * micro_b) / 1e3;

            let batch_slices = train_corpus.sample_chinchilla_batch(
                &mut rng,
                &mut cursor,
                batch_size,
                seq_bytes,
                seed,
            );
            let d_ref_opt = if let Some((ref_table, _)) = rho1_prescored {
                if micro_global_idx < ref_table.len() {
                    Some(G02RawDev::from_u8(&ref_table[micro_global_idx]))
                } else {
                    None
                }
            } else {
                None
            };
            let rho_arg = d_ref_opt.as_ref().map(|d| (d, 0.50f32, 0.25f32));
            let drop_seed = rng.next_u64() | 1;
            let st = forward_backward_chinchilla_microstep(
                &mut model,
                engram_opt.as_mut(),
                &batch_slices,
                r_micro,
                drop_seed,
                0.25,
                rho_arg,
                grad_mult,
                true,
                false,
            );
            mean_bpb += (grad_mult as f64) * st.bpb;
            for (dst, src) in avg_blk_util
                .iter_mut()
                .zip(st.trunk.per_blk_expert_util.iter())
            {
                for k in 0..4 {
                    dst[k] += grad_mult * src[k];
                }
            }
            if let (Some(mc), Some(ref mut acc_loads)) = (moe_cfg, avg_moe_loads.as_mut()) {
                if let Some(cur_l) = model.tier3.peek_topk_moe_load() {
                    for (dst_b, src_b) in acc_loads.iter_mut().zip(cur_l.iter()) {
                        for (d_e, &s_e) in dst_b.iter_mut().zip(src_b.iter()) {
                            *d_e += grad_mult * s_e;
                        }
                    }
                }
                // Aux-Loss-Free per-microstep (8 KB cadence) router bias regulation (0 gradient distortion!)
                let gamma_micro = mc.bias_gamma * (lr / base_lr).clamp(0.15, 1.0);
                last_moe_load = Some(model.tier3.update_topk_moe_balance(gamma_micro));
            }
        }
        let _gnorm = step_rc_muon_adamw_chinchilla_dtau_loads(
            &mut model,
            engram_opt.as_mut(),
            next_step,
            lr,
            wd,
            1.0,
            accum as f32,
            avg_moe_loads.as_deref(),
        );
        let bal_scale = (accum as f32).sqrt().min(2.5);
        model
            .tier3
            .update_router_balance_blocks(&avg_blk_util, 0.60 * bal_scale);
        backend::sync();
        let dt = t0.elapsed().as_secs_f64();

        accum_train_sec += dt;
        step = next_step;
        sum_loops += step_micro_loops;
        let step_b = (batch_size * seq_bytes * accum) as u64;
        cum_bytes += step_b;
        cum_tflops += step_tflops;

        if accum_train_sec >= next_ckpt_sec || accum_train_sec >= budget_sec {
            let hd_val = eval_heldout_bpb(
                &mut model,
                engram_opt.as_mut(),
                hd_val_slices,
                batch_size,
                3,
            );
            let ja_val = eval_heldout_bpb(
                &mut model,
                engram_opt.as_mut(),
                ja_val_slices,
                batch_size,
                3,
            );
            backend::sync();
            let seen_mb = (cum_bytes as f64) / (1024.0 * 1024.0);
            let load_tag = last_moe_load
                .map(|(mn, mx)| format!(" | MoELoad={:4.1}%..{:4.1}%", mn * 100.0, mx * 100.0))
                .unwrap_or_default();
            println!(
                "    t={:5.1}s | step={:4} | R_avg={:.2} | lr={:.5} | seen={:5.2} MB | FLOPs={:6.1} TF | TrainBPB={:.4} | HD-Val={:.5} | JA-Val={:.5}{}",
                accum_train_sec,
                step,
                (sum_loops as f64) / ((step * accum) as f64),
                lr,
                seen_mb,
                cum_tflops,
                mean_bpb,
                hd_val,
                ja_val,
                load_tag
            );
            points.push(TrajectoryPoint {
                wall_sec: accum_train_sec,
                steps: step,
                seen_mb,
                active_tflops_cum: cum_tflops,
                hd_val_bpb: hd_val,
                ja_val_bpb: ja_val,
            });
            while next_ckpt_sec <= accum_train_sec {
                next_ckpt_sec += ckpt_every_sec;
            }
        }
    }

    let last = points.last().expect("at least one eval point");
    let seen_mb = (cum_bytes as f64) / (1024.0 * 1024.0);
    let kb_per_sec = ((cum_bytes as f64) / 1024.0) / accum_train_sec.max(1e-6);

    drop(engram_opt);
    drop(model);
    ffi::moe_clear_cache();
    backend::clear_pool();

    ArmReport {
        name: arm_name.to_string(),
        active_dense_m,
        sparse_o1_m,
        total_unique_m,
        uses_ref_prior: rho1_prescored.is_some(),
        ref_score_sec: rho1_prescored.map(|(_, s)| s).unwrap_or(0.0),
        target_wall_sec: accum_train_sec,
        final_steps: step,
        avg_loops: (sum_loops as f64) / ((step.max(1) * accum) as f64),
        seen_mb,
        kb_per_sec,
        active_tflops_cum: cum_tflops,
        final_hd_val_bpb: last.hd_val_bpb,
        final_ja_val_bpb: last.ja_val_bpb,
        moe_load_min_max: last_moe_load,
        points,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_single_arm_multirate(
    arm_name: &str,
    spec: Galois02Spec,
    train_corpus: &StreamingUtf8Corpus,
    hd_val_slices: &[&[u8]],
    ja_val_slices: &[&[u8]],
    cursor_start: u64,
    seed: u64,
    batch_size: usize,
    seq_bytes: usize,
    k_exp_steps: usize,
    base_lr: f32,
    wd: f32,
    budget_sec: f64,
    moe_cfg: CoarseMoEConfig,
    use_sparse_engram: bool,
    engram_slots: usize,
    engram_dim: usize,
    use_dynamic_loops: bool,
) -> ArmReport {
    let k_exp = k_exp_steps.max(1);
    ffi::moe_clear_cache();
    backend::clear_pool();
    backend::set_tf32(true);

    let mut model = Galois02Model::new(spec, seed);
    model.tier3.enable_coarse_topk_moe(
        moe_cfg.n_routed,
        moe_cfg.f_shared,
        moe_cfg.f_exp,
        moe_cfg.router_std_scale,
        seed,
    );
    let mut engram_opt = if use_sparse_engram {
        Some(JointSparseEngram::new(
            spec.d2,
            engram_slots,
            engram_dim,
            seed,
        ))
    } else {
        None
    };

    let n_core = model.spec.n_core;
    let d3 = model.spec.d3;
    let inactive_moe_params = n_core * 2 * d3 * moe_cfg.n_routed.saturating_sub(2) * moe_cfg.f_exp;
    let moe_act = 2 * d3 * (moe_cfg.f_shared + 2 * moe_cfg.f_exp) + d3 * moe_cfg.n_routed;
    let dense_act = 2 * d3 * model.spec.ffn3_core;
    let delta_core_active_per_loop: isize =
        (n_core as isize) * ((moe_act as isize) - (dense_act as isize));

    let base_unique = model.exact_unique_params();
    let base_active = base_unique.saturating_sub(inactive_moe_params);
    let extra_dense = engram_opt
        .as_ref()
        .map(|e| e.dense_param_count())
        .unwrap_or(0);
    let sparse_params = engram_opt
        .as_ref()
        .map(|e| e.sparse_param_count())
        .unwrap_or(0);
    let extra_gflops_b = engram_opt
        .as_ref()
        .map(|e| e.extra_gflops_per_byte())
        .unwrap_or(0.0);

    let active_dense_m = ((base_active + extra_dense) as f64) / 1e6;
    let sparse_o1_m = (sparse_params as f64) / 1e6;
    let total_unique_m = ((base_unique + extra_dense + sparse_params) as f64) / 1e6;

    println!("---------------------------------------------------------------------------------------------------------");
    println!(
        "  [Arm Start] {} | Budget={:.0}s | MultiRate(Backbone=1, Experts K_exp={}) | Active={:.2}M | SparseO(1)={:.2}M | TotalUnique={:.2}M | MoE=1+{}Top2@{}d | DynLoop={}",
        arm_name,
        budget_sec,
        k_exp,
        active_dense_m,
        sparse_o1_m,
        total_unique_m,
        moe_cfg.n_routed,
        moe_cfg.f_exp,
        use_dynamic_loops
    );

    let mut rng = Rng::new(seed);
    let mut cursor = cursor_start;
    let mut step = 0usize;
    let mut exp_updates = 0usize;
    let mut sum_loops = 0usize;
    let mut cum_bytes = 0u64;
    let mut cum_tflops = 0.0f64;
    let mut accum_train_sec = 0.0f64;
    let ckpt_every_sec = if budget_sec >= 90.0 { 30.0f64 } else { 15.0f64 };
    let mut next_ckpt_sec = ckpt_every_sec;
    let mut last_moe_load: Option<(f32, f32)> = None;
    let mut points: Vec<TrajectoryPoint> = Vec::new();

    // Warmup 1 step so BF16 weight caches & cublas/kernels are hot, then zero all warmup gradients cleanly
    {
        let mut warm_cur = cursor_start;
        let mut warm_rng = Rng::new(seed ^ 0xDEAD_BEEF);
        let warm_slices = train_corpus.sample_chinchilla_batch(
            &mut warm_rng,
            &mut warm_cur,
            batch_size,
            seq_bytes,
            seed,
        );
        let _ = forward_backward_chinchilla_step(
            &mut model,
            engram_opt.as_mut(),
            &warm_slices,
            3,
            0,
            0.0,
            None,
            false,
            false,
        );
        model.zero_grad();
        if let Some(ref mut eng) = engram_opt {
            eng.zero_all_grad_including_sparse();
        }
        backend::sync();
        println!(
            "    [Warmup Ready] Live VRAM = {:.0} MiB",
            backend::vram_used_mb()
        );
    }

    let mut pending_exp_steps = 0usize;
    let mut pending_exp_loads = vec![vec![0.0f32; moe_cfg.n_routed]; n_core];
    let micro_b = (batch_size * seq_bytes) as f64;

    while accum_train_sec < budget_sec {
        let next_step = step + 1;
        let lr = wallclock_wsd_lr(accum_train_sec, budget_sec, base_lr);

        let t0 = Instant::now();
        // Zero ONLY Backbone gradients (and per-step MoE load counters); keep accumulated Routed Expert `.g`!
        model.zero_grad_selective(false);
        if let Some(ref mut eng) = engram_opt {
            eng.zero_dense_grad();
        }

        let r_loops = if use_dynamic_loops {
            dynamic_loops_at_progress(next_step, accum_train_sec, budget_sec)
        } else {
            3
        };
        let moe_delta_gflops_b =
            6.0 * ((r_loops as f64) * (delta_core_active_per_loop as f64) / 4.20) / 1e9;
        let gflops_b = (model.spec.breakdown(r_loops).est_gflops_per_byte
            + moe_delta_gflops_b
            + extra_gflops_b)
            .max(1e-6);
        let step_tflops = (gflops_b * micro_b) / 1e3;

        let batch_slices = train_corpus.sample_chinchilla_batch(
            &mut rng,
            &mut cursor,
            batch_size,
            seq_bytes,
            seed,
        );
        let drop_seed = rng.next_u64() | 1;
        let st = forward_backward_chinchilla_microstep(
            &mut model,
            engram_opt.as_mut(),
            &batch_slices,
            r_loops,
            drop_seed,
            0.25,
            None,
            1.0,
            true,
            false,
        );

        pending_exp_steps += 1;
        if let Some(cur_l) = model.tier3.peek_topk_moe_load() {
            for (dst_b, src_b) in pending_exp_loads.iter_mut().zip(cur_l.iter()) {
                for (d_e, &s_e) in dst_b.iter_mut().zip(src_b.iter()) {
                    *d_e += s_e;
                }
            }
        }
        // Per-step (8 KB cadence) Aux-Loss-Free router bias update & SharedBank balance
        let gamma_step = moe_cfg.bias_gamma * (lr / base_lr).clamp(0.15, 1.0);
        last_moe_load = Some(model.tier3.update_topk_moe_balance(gamma_step));

        let step_experts_now = pending_exp_steps >= k_exp;
        let avg_exp_loads_opt = if step_experts_now {
            let inv_m = 1.0f32 / (pending_exp_steps as f32);
            Some(
                pending_exp_loads
                    .iter()
                    .map(|bl| bl.iter().map(|&v| v * inv_m).collect::<Vec<f32>>())
                    .collect::<Vec<Vec<f32>>>(),
            )
        } else {
            None
        };

        let _gnorm = step_rc_muon_adamw_chinchilla_multirate(
            &mut model,
            engram_opt.as_mut(),
            next_step,
            lr,
            wd,
            1.0,
            step_experts_now,
            pending_exp_steps,
            avg_exp_loads_opt.as_deref(),
        );
        if step_experts_now {
            exp_updates += 1;
            pending_exp_steps = 0;
            for bl in &mut pending_exp_loads {
                bl.fill(0.0);
            }
        }
        model
            .tier3
            .update_router_balance_blocks(&st.trunk.per_blk_expert_util, 0.60);
        backend::sync();
        let mut dt = t0.elapsed().as_secs_f64();

        // Final-step flush: if training budget just completed with unapplied expert gradients (`1..k_exp-1`),
        // apply them via exact Data-Clock `RC-Muon(m_exp)` so 0% of computed expert gradients are discarded!
        if accum_train_sec + dt >= budget_sec && pending_exp_steps > 0 {
            let tf0 = Instant::now();
            let inv_m = 1.0f32 / (pending_exp_steps as f32);
            let flush_loads: Vec<Vec<f32>> = pending_exp_loads
                .iter()
                .map(|bl| bl.iter().map(|&v| v * inv_m).collect::<Vec<f32>>())
                .collect();
            flush_routed_experts_rc_muon(
                &mut model,
                pending_exp_steps,
                Some(&flush_loads),
                lr,
                wd,
                1.0,
            );
            backend::sync();
            dt += tf0.elapsed().as_secs_f64();
            exp_updates += 1;
            pending_exp_steps = 0;
            for bl in &mut pending_exp_loads {
                bl.fill(0.0);
            }
        }

        accum_train_sec += dt;
        step = next_step;
        sum_loops += r_loops;
        cum_bytes += (batch_size * seq_bytes) as u64;
        cum_tflops += step_tflops;

        if accum_train_sec >= next_ckpt_sec || accum_train_sec >= budget_sec {
            let hd_val = eval_heldout_bpb(
                &mut model,
                engram_opt.as_mut(),
                hd_val_slices,
                batch_size,
                3,
            );
            let ja_val = eval_heldout_bpb(
                &mut model,
                engram_opt.as_mut(),
                ja_val_slices,
                batch_size,
                3,
            );
            backend::sync();
            let seen_mb = (cum_bytes as f64) / (1024.0 * 1024.0);
            let load_tag = last_moe_load
                .map(|(mn, mx)| format!(" | MoELoad={:4.1}%..{:4.1}%", mn * 100.0, mx * 100.0))
                .unwrap_or_default();
            println!(
                "    t={:5.1}s | step={:4} (exp={:3}) | R_avg={:.2} | lr={:.5} | seen={:5.2} MB | FLOPs={:6.1} TF | TrainBPB={:.4} | HD-Val={:.5} | JA-Val={:.5}{}",
                accum_train_sec,
                step,
                exp_updates,
                (sum_loops as f64) / (step as f64),
                lr,
                seen_mb,
                cum_tflops,
                st.bpb,
                hd_val,
                ja_val,
                load_tag
            );
            points.push(TrajectoryPoint {
                wall_sec: accum_train_sec,
                steps: step,
                seen_mb,
                active_tflops_cum: cum_tflops,
                hd_val_bpb: hd_val,
                ja_val_bpb: ja_val,
            });
            while next_ckpt_sec <= accum_train_sec {
                next_ckpt_sec += ckpt_every_sec;
            }
        }
    }

    let last = points.last().expect("at least one eval point");
    let seen_mb = (cum_bytes as f64) / (1024.0 * 1024.0);
    let kb_per_sec = ((cum_bytes as f64) / 1024.0) / accum_train_sec.max(1e-6);

    drop(engram_opt);
    drop(model);
    ffi::moe_clear_cache();
    backend::clear_pool();

    ArmReport {
        name: arm_name.to_string(),
        active_dense_m,
        sparse_o1_m,
        total_unique_m,
        uses_ref_prior: false,
        ref_score_sec: 0.0,
        target_wall_sec: accum_train_sec,
        final_steps: step,
        avg_loops: (sum_loops as f64) / (step.max(1) as f64),
        seen_mb,
        kb_per_sec,
        active_tflops_cum: cum_tflops,
        final_hd_val_bpb: last.hd_val_bpb,
        final_ja_val_bpb: last.ja_val_bpb,
        moe_load_min_max: last_moe_load,
        points,
    }
}

pub fn run_chinchilla_bench_cli(args: &[String]) {
    let mut preset_name = "mini-8m".to_string();
    let mut base_sec = 60.0f64;
    let mut ext_sec = 105.0f64;
    let mut engram_slots = 131_072usize; // 4 * 131072 * d_eng * 2 tables
    let mut engram_dim_opt: Option<usize> = None;
    let mut lr_opt: Option<f32> = None;
    let mut batch_size = 16usize;
    let mut ref_ckpt =
        PathBuf::from("checkpoints_galois_02/studio_run/base_45k_1.2104.galois02.ckpt");
    let mut out_log = PathBuf::from("checkpoints_galois_02/chinchilla_breaker_report.log");
    let mut out_overridden = false;
    let mut gates_only = false;
    let mut moe_bench = false;
    let mut accum_bench = false;
    let mut trust_long_bench = false;
    let mut multirate_bench = false;
    let mut smoke_moe_only = false;
    let mut cli_accum = 1usize;
    let mut cli_k_exp = 7usize;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" if i + 1 < args.len() => {
                preset_name = args[i + 1].clone();
                i += 2;
            }
            "--secs" if i + 1 < args.len() => {
                base_sec = args[i + 1].parse().unwrap_or(60.0);
                ext_sec = (base_sec * 1.75).round();
                i += 2;
            }
            "--ext-secs" if i + 1 < args.len() => {
                ext_sec = args[i + 1].parse().unwrap_or(105.0);
                i += 2;
            }
            "--slots" if i + 1 < args.len() => {
                engram_slots = args[i + 1].parse().unwrap_or(131_072);
                i += 2;
            }
            "--engram-dim" if i + 1 < args.len() => {
                engram_dim_opt = args[i + 1].parse().ok();
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                lr_opt = args[i + 1].parse().ok();
                i += 2;
            }
            "--batch" if i + 1 < args.len() => {
                batch_size = args[i + 1].parse().unwrap_or(16).max(1);
                i += 2;
            }
            "--ref-ckpt" if i + 1 < args.len() => {
                ref_ckpt = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_log = PathBuf::from(&args[i + 1]);
                out_overridden = true;
                i += 2;
            }
            "--accum" if i + 1 < args.len() => {
                cli_accum = args[i + 1].parse().unwrap_or(1).max(1);
                i += 2;
            }
            "--k-exp" if i + 1 < args.len() => {
                cli_k_exp = args[i + 1].parse().unwrap_or(7).max(1);
                i += 2;
            }
            "--multirate-bench" | "--multirate" => {
                multirate_bench = true;
                moe_bench = true;
                i += 1;
            }
            "--smoke-moe" => {
                smoke_moe_only = true;
                accum_bench = true;
                moe_bench = true;
                i += 1;
            }
            "--trust-bench" => {
                trust_long_bench = true;
                accum_bench = true;
                moe_bench = true;
                i += 1;
            }
            "--accum-bench" => {
                accum_bench = true;
                moe_bench = true;
                i += 1;
            }
            "--moe-bench" | "--topk-moe" => {
                moe_bench = true;
                i += 1;
            }
            "--gates-only" => {
                gates_only = true;
                i += 1;
            }
            _ => i += 1,
        }
    }
    let spec = resolve_preset(&preset_name);
    let engram_dim = engram_dim_opt.unwrap_or(if spec.d2 >= 256 { 64 } else { 32 });
    if multirate_bench && !out_overridden {
        out_log = PathBuf::from(format!(
            "checkpoints_galois_02/topk_moe_{}_multirate_report.log",
            spec.name.replace('-', "_")
        ));
    } else if accum_bench && !out_overridden {
        out_log = PathBuf::from(format!(
            "checkpoints_galois_02/topk_moe_{}_accum_report.log",
            spec.name.replace('-', "_")
        ));
    } else if moe_bench && !out_overridden {
        out_log = PathBuf::from(format!(
            "checkpoints_galois_02/topk_moe_{}_report.log",
            spec.name.replace('-', "_")
        ));
    }

    run_chinchilla_breaker_gates();
    if gates_only {
        return;
    }

    let train_path = Path::new("data/flagship/galois02_high_density_mix_train.utf8");
    let hd_val_path = Path::new("data/flagship/galois02_high_density_mix_val.utf8");
    let ja_val_path = Path::new("data/flagship/fineweb2_ja_val.utf8");

    let train_corpus = StreamingUtf8Corpus::load(train_path)
        .expect("Failed to mmap galois02_high_density_mix_train.utf8");
    let hd_val_corpus = RealUtf8Corpus::load(hd_val_path, None)
        .expect("Failed to load galois02_high_density_mix_val.utf8");
    let ja_val_corpus =
        RealUtf8Corpus::load(ja_val_path, None).expect("Failed to load fineweb2_ja_val.utf8");

    let seq_bytes = 1024usize;
    // Strict 64-window (65,536 B) in-domain & 32-window (32,768 B) OOD strided unweighted validation sets!
    let hd_val_slices = hd_val_corpus.strided_val_batch(64, seq_bytes);
    let ja_val_slices = ja_val_corpus.strided_val_batch(32, seq_bytes);

    // Start at Feistel cursor 55,000 * 16 = 880,000 (> 860 MB into the 1-epoch bijection),
    // which is 100% UNSEEN even by `base_45k_1.2104.galois02.ckpt` (stopped at step 45,000 = 720,000)!
    let cursor_start: u64 = 880_000;
    let seed: u64 = 20261219;
    let base_lr = lr_opt.unwrap_or_else(|| {
        if spec.d3 >= 1024 {
            1.2e-3
        } else if spec.d3 >= 512 {
            1.5e-3
        } else {
            1.8e-3
        }
    });
    let wd = 0.05f32;
    println!(
        "\n[Chinchilla-Breaker Arena] Preset=`{}` (d1/d2/d3={}/{}/{}, n_core={}, ffn3_core={}) | B={}x{}B | lr={:.5} (RC-Muon default) | Base={:.0}s / Ext={:.0}s",
        spec.name, spec.d1, spec.d2, spec.d3, spec.n_core, spec.ffn3_core, batch_size, seq_bytes, base_lr, base_sec, ext_sec
    );

    // Pre-score unseen batches once with `base_45k` if available for Arm 2 (`Rho-1`, skipped in `--moe-bench`)
    let max_rho_steps = ((base_sec / 0.095).ceil() as usize).clamp(128, 1200);
    let rho1_cache: Option<(Vec<Vec<u8>>, f64)> = if !moe_bench && ref_ckpt.exists() {
        backend::set_tf32(true);
        println!(
            "\n[Rho-1 Pre-Scoring] Scoring {} strictly unseen batches (cursor >= {}) with {} ...",
            max_rho_steps,
            cursor_start,
            ref_ckpt.display()
        );
        let t_ref = Instant::now();
        let (ref_model, ref_meta) =
            Galois02Model::load_checkpoint(&ref_ckpt).expect("load reference ckpt");
        let mut rng_ref = Rng::new(seed);
        let mut cur_ref = cursor_start;
        let mut table = Vec::with_capacity(max_rho_steps);
        for _ in 0..max_rho_steps {
            let slices = train_corpus.sample_chinchilla_batch(
                &mut rng_ref,
                &mut cur_ref,
                batch_size,
                seq_bytes,
                seed,
            );
            let tb = TreeBatch::from_sequences(&slices);
            let tdev = TreeBatchDev::upload(&tb);
            let (x_bl, w_l, _) = ref_model.byte_wing.forward_left(&tb, &tdev, false);
            let (zw, zb, _, _) = ref_model.tier3.forward(
                &w_l,
                &tb,
                &tdev,
                ref_meta.active_loops.max(3),
                false,
                false,
            );
            let q_u8 = ref_model
                .byte_wing
                .forward_right_per_byte_nll_u8(&x_bl, &w_l, &zw, &zb, &tb, &tdev);
            table.push(q_u8);
        }
        backend::sync();
        let dt_ref = t_ref.elapsed().as_secs_f64();
        println!(
            "[Rho-1 Pre-Scoring] Done in {:.2}s ({:.2} MB @ {:.1} KB/s, quantized 1B/byte)",
            dt_ref,
            ((max_rho_steps * batch_size * seq_bytes) as f64) / (1024.0 * 1024.0),
            ((max_rho_steps * batch_size * seq_bytes) as f64 / 1024.0) / dt_ref.max(1e-6)
        );
        Some((table, dt_ref))
    } else {
        None
    };

    let mut reports: Vec<ArmReport> = Vec::new();

    if smoke_moe_only {
        let f_lite = if spec.d3 == 1024 { 640usize } else { 256usize };
        let moe_lite = CoarseMoEConfig {
            n_routed: 14,
            f_shared: f_lite,
            f_exp: f_lite,
            router_std_scale: 0.35,
            bias_gamma: if multirate_bench { 0.010 } else { 0.012 },
        };
        if multirate_bench {
            let _ = run_single_arm_multirate(
                &format!("SMOKE MoE-Lite(1+14@{})+E+D (MR K={})", f_lite, cli_k_exp),
                spec,
                &train_corpus,
                &hd_val_slices,
                &ja_val_slices,
                cursor_start,
                seed,
                batch_size,
                seq_bytes,
                cli_k_exp,
                base_lr,
                wd,
                base_sec,
                moe_lite,
                true,
                engram_slots,
                engram_dim,
                true,
            );
            return;
        }
        let ac = if cli_accum > 1 { cli_accum } else { 8usize };
        let _ = run_single_arm_accum(
            &format!("SMOKE MoE-Lite(1+14@{})+E+D (ac={})", f_lite, ac),
            spec,
            &train_corpus,
            &hd_val_slices,
            &ja_val_slices,
            cursor_start,
            seed,
            batch_size,
            seq_bytes,
            ac,
            base_lr,
            wd,
            base_sec,
            Some(moe_lite),
            true,
            engram_slots,
            engram_dim,
            true,
            None,
        );
        return;
    }

    // Arm 1: Pure Chinchilla Dense Baseline (`base_sec` WSD)
    let arm1 = run_single_arm(
        "1. Dense-Baseline (Fixed R=3)",
        spec,
        &train_corpus,
        &hd_val_slices,
        &ja_val_slices,
        cursor_start,
        seed,
        batch_size,
        seq_bytes,
        base_lr,
        wd,
        base_sec,
        None,
        false,
        engram_slots,
        engram_dim,
        false,
        None,
    );
    reports.push(arm1.clone());

    // Arm 1-Ext: Extended Chinchilla Dense Baseline (`1.75x` Compute & Wall-Clock Anchor)
    let arm1_ext = run_single_arm(
        "1b. Dense-Baseline 1.75x Anchor",
        spec,
        &train_corpus,
        &hd_val_slices,
        &ja_val_slices,
        cursor_start,
        seed,
        batch_size,
        seq_bytes,
        base_lr,
        wd,
        ext_sec,
        None,
        false,
        engram_slots,
        engram_dim,
        false,
        None,
    );
    reports.push(arm1_ext.clone());

    if moe_bench {
        let (f_lite, f_iso) = match spec.d3 {
            1024 => (640usize, 1024usize),
            512 => (512usize, 896usize),
            256 => (256usize, 448usize),
            _ => (
                ((spec.ffn3_core * 18 / 100 + 31) & !31).max(64),
                ((spec.ffn3_core / 3) & !31).max(64),
            ),
        };
        let bias_gamma = if multirate_bench {
            0.015
        } else if accum_bench {
            0.012
        } else if spec.d3 >= 512 {
            0.010
        } else {
            0.006
        };
        let router_std_scale = if multirate_bench {
            0.16
        } else if accum_bench || spec.d3 >= 512 {
            0.35
        } else {
            0.50
        };
        let moe_lite = CoarseMoEConfig {
            n_routed: 14,
            f_shared: f_lite,
            f_exp: f_lite,
            router_std_scale,
            bias_gamma,
        };
        let moe_iso = CoarseMoEConfig {
            n_routed: 14,
            f_shared: f_iso,
            f_exp: f_iso,
            router_std_scale,
            bias_gamma,
        };

        if multirate_bench {
            let arm_lite_base = run_single_arm_multirate(
                &format!(
                    "2. MoE-Lite(1+14@{})+E+D(MR K={},{:.0}s)",
                    f_lite, cli_k_exp, base_sec
                ),
                spec,
                &train_corpus,
                &hd_val_slices,
                &ja_val_slices,
                cursor_start,
                seed,
                batch_size,
                seq_bytes,
                cli_k_exp,
                base_lr,
                wd,
                base_sec,
                moe_lite,
                true,
                engram_slots,
                engram_dim,
                true,
            );
            reports.push(arm_lite_base);

            let arm_iso_base = run_single_arm_multirate(
                &format!(
                    "3. MoE-Iso (1+14@{})+E+D(MR K={},{:.0}s)",
                    f_iso, cli_k_exp, base_sec
                ),
                spec,
                &train_corpus,
                &hd_val_slices,
                &ja_val_slices,
                cursor_start,
                seed,
                batch_size,
                seq_bytes,
                cli_k_exp,
                base_lr,
                wd,
                base_sec,
                moe_iso,
                true,
                engram_slots,
                engram_dim,
                true,
            );
            reports.push(arm_iso_base);

            if (ext_sec - base_sec).abs() > 15.0 {
                let arm_lite_long = run_single_arm_multirate(
                    &format!(
                        "4. MoE-Lite(1+14@{})+E+D(MR K={},{:.0}s)",
                        f_lite, cli_k_exp, ext_sec
                    ),
                    spec,
                    &train_corpus,
                    &hd_val_slices,
                    &ja_val_slices,
                    cursor_start,
                    seed,
                    batch_size,
                    seq_bytes,
                    cli_k_exp,
                    base_lr,
                    wd,
                    ext_sec,
                    moe_lite,
                    true,
                    engram_slots,
                    engram_dim,
                    true,
                );
                reports.push(arm_lite_long);

                let arm_iso_long = run_single_arm_multirate(
                    &format!(
                        "5. MoE-Iso (1+14@{})+E+D(MR K={},{:.0}s)",
                        f_iso, cli_k_exp, ext_sec
                    ),
                    spec,
                    &train_corpus,
                    &hd_val_slices,
                    &ja_val_slices,
                    cursor_start,
                    seed,
                    batch_size,
                    seq_bytes,
                    cli_k_exp,
                    base_lr,
                    wd,
                    ext_sec,
                    moe_iso,
                    true,
                    engram_slots,
                    engram_dim,
                    true,
                );
                reports.push(arm_iso_long);
            }
        } else if trust_long_bench {
            let ac_hi = if cli_accum > 1 { cli_accum } else { 8usize };
            // 1) 120s Sprint (`base_sec`) at `accum = 8` (apples-to-apples with 120s ac=1 / ac=4)
            let arm_lite_120 = run_single_arm_accum(
                &format!("2. MoE-Lite(1+14@{})+E+D(ac={},120s)", f_lite, ac_hi),
                spec,
                &train_corpus,
                &hd_val_slices,
                &ja_val_slices,
                cursor_start,
                seed,
                batch_size,
                seq_bytes,
                ac_hi,
                base_lr,
                wd,
                base_sec,
                Some(moe_lite),
                true,
                engram_slots,
                engram_dim,
                true,
                None,
            );
            reports.push(arm_lite_120);

            let arm_iso_120 = run_single_arm_accum(
                &format!("3. MoE-Iso (1+14@{})+E+D(ac={},120s)", f_iso, ac_hi),
                spec,
                &train_corpus,
                &hd_val_slices,
                &ja_val_slices,
                cursor_start,
                seed,
                batch_size,
                seq_bytes,
                ac_hi,
                base_lr,
                wd,
                base_sec,
                Some(moe_iso),
                true,
                engram_slots,
                engram_dim,
                true,
                None,
            );
            reports.push(arm_iso_120);

            // 2) Long-Run Horizon (`ext_sec`, e.g. 300s = 2.5x Anchor) at `accum = 8`
            let arm_d_long = run_single_arm_accum(
                &format!("4. Dense+Eng+Dyn (ac={},{:.0}s)", ac_hi, ext_sec),
                spec,
                &train_corpus,
                &hd_val_slices,
                &ja_val_slices,
                cursor_start,
                seed,
                batch_size,
                seq_bytes,
                ac_hi,
                base_lr,
                wd,
                ext_sec,
                None,
                true,
                engram_slots,
                engram_dim,
                true,
                None,
            );
            reports.push(arm_d_long);

            let arm_lite_long = run_single_arm_accum(
                &format!(
                    "5. MoE-Lite(1+14@{})+E+D(ac={},{:.0}s)",
                    f_lite, ac_hi, ext_sec
                ),
                spec,
                &train_corpus,
                &hd_val_slices,
                &ja_val_slices,
                cursor_start,
                seed,
                batch_size,
                seq_bytes,
                ac_hi,
                base_lr,
                wd,
                ext_sec,
                Some(moe_lite),
                true,
                engram_slots,
                engram_dim,
                true,
                None,
            );
            reports.push(arm_lite_long);

            let arm_iso_long = run_single_arm_accum(
                &format!(
                    "6. MoE-Iso (1+14@{})+E+D(ac={},{:.0}s)",
                    f_iso, ac_hi, ext_sec
                ),
                spec,
                &train_corpus,
                &hd_val_slices,
                &ja_val_slices,
                cursor_start,
                seed,
                batch_size,
                seq_bytes,
                ac_hi,
                base_lr,
                wd,
                ext_sec,
                Some(moe_iso),
                true,
                engram_slots,
                engram_dim,
                true,
                None,
            );
            reports.push(arm_iso_long);
        } else if accum_bench {
            let ac_hi = if cli_accum > 1 { cli_accum } else { 8usize };
            let ac_mid = (ac_hi / 2).max(2);
            let arm_d_ac = run_single_arm_accum(
                &format!("2. Dense+Eng+Dyn (accum={})", ac_mid),
                spec,
                &train_corpus,
                &hd_val_slices,
                &ja_val_slices,
                cursor_start,
                seed,
                batch_size,
                seq_bytes,
                ac_mid,
                base_lr,
                wd,
                base_sec,
                None,
                true,
                engram_slots,
                engram_dim,
                true,
                None,
            );
            reports.push(arm_d_ac);

            let arm_lite_mid = run_single_arm_accum(
                &format!("3. MoE-Lite(1+14@{})+E+D (ac={})", f_lite, ac_mid),
                spec,
                &train_corpus,
                &hd_val_slices,
                &ja_val_slices,
                cursor_start,
                seed,
                batch_size,
                seq_bytes,
                ac_mid,
                base_lr,
                wd,
                base_sec,
                Some(moe_lite),
                true,
                engram_slots,
                engram_dim,
                true,
                None,
            );
            reports.push(arm_lite_mid);

            let arm_lite_hi = run_single_arm_accum(
                &format!("4. MoE-Lite(1+14@{})+E+D (ac={})", f_lite, ac_hi),
                spec,
                &train_corpus,
                &hd_val_slices,
                &ja_val_slices,
                cursor_start,
                seed,
                batch_size,
                seq_bytes,
                ac_hi,
                base_lr,
                wd,
                base_sec,
                Some(moe_lite),
                true,
                engram_slots,
                engram_dim,
                true,
                None,
            );
            reports.push(arm_lite_hi);

            let arm_iso_hi = run_single_arm_accum(
                &format!("5. MoE-Iso (1+14@{})+E+D (ac={})", f_iso, ac_hi),
                spec,
                &train_corpus,
                &hd_val_slices,
                &ja_val_slices,
                cursor_start,
                seed,
                batch_size,
                seq_bytes,
                ac_hi,
                base_lr,
                wd,
                base_sec,
                Some(moe_iso),
                true,
                engram_slots,
                engram_dim,
                true,
                None,
            );
            reports.push(arm_iso_hi);
        } else if spec.d3 >= 512 {
            // Direct apple-to-apple control at larger scale (`d3 >= 512`):
            //   Arm 2: Dense + JointSparseEngram + DynLoop
            //   Arm 3: MoE-Lite (Half-FLOP 1+14 Top-2) + JointSparseEngram + DynLoop
            //   Arm 4: MoE-Iso  (Iso-FLOP  1+14 Top-2) + JointSparseEngram + DynLoop
            let arm_d_stack = run_single_arm(
                "2. Dense + Engram + DynLoop",
                spec,
                &train_corpus,
                &hd_val_slices,
                &ja_val_slices,
                cursor_start,
                seed,
                batch_size,
                seq_bytes,
                base_lr,
                wd,
                base_sec,
                None,
                true,
                engram_slots,
                engram_dim,
                true,
                None,
            );
            reports.push(arm_d_stack);

            let name_lite = format!("3. MoE-Lite(1+14@{}) + Eng + Dyn", f_lite);
            let arm_m_lite = run_single_arm(
                &name_lite,
                spec,
                &train_corpus,
                &hd_val_slices,
                &ja_val_slices,
                cursor_start,
                seed,
                batch_size,
                seq_bytes,
                base_lr,
                wd,
                base_sec,
                Some(moe_lite),
                true,
                engram_slots,
                engram_dim,
                true,
                None,
            );
            reports.push(arm_m_lite);

            let name_iso = format!("4. MoE-Iso (1+14@{}) + Eng + Dyn", f_iso);
            let arm_m_iso = run_single_arm(
                &name_iso,
                spec,
                &train_corpus,
                &hd_val_slices,
                &ja_val_slices,
                cursor_start,
                seed,
                batch_size,
                seq_bytes,
                base_lr,
                wd,
                base_sec,
                Some(moe_iso),
                true,
                engram_slots,
                engram_dim,
                true,
                None,
            );
            reports.push(arm_m_iso);
        } else {
            let arm_m1 = run_single_arm(
                "2. Coarse-MoE Lite (1+14@256 R=3)",
                spec,
                &train_corpus,
                &hd_val_slices,
                &ja_val_slices,
                cursor_start,
                seed,
                batch_size,
                seq_bytes,
                base_lr,
                wd,
                base_sec,
                Some(moe_lite),
                false,
                engram_slots,
                engram_dim,
                false,
                None,
            );
            reports.push(arm_m1);

            let arm_m2 = run_single_arm(
                "3. Coarse-MoE Iso  (1+14@448 R=3)",
                spec,
                &train_corpus,
                &hd_val_slices,
                &ja_val_slices,
                cursor_start,
                seed,
                batch_size,
                seq_bytes,
                base_lr,
                wd,
                base_sec,
                Some(moe_iso),
                false,
                engram_slots,
                engram_dim,
                false,
                None,
            );
            reports.push(arm_m2);

            let arm_m3 = run_single_arm(
                "4. MoE-Lite + Engram-34M + DynLoop",
                spec,
                &train_corpus,
                &hd_val_slices,
                &ja_val_slices,
                cursor_start,
                seed,
                batch_size,
                seq_bytes,
                base_lr,
                wd,
                base_sec,
                Some(moe_lite),
                true,
                engram_slots,
                engram_dim,
                true,
                None,
            );
            reports.push(arm_m3);

            let arm_m4 = run_single_arm(
                "5. MoE-Iso  + Engram-34M + DynLoop",
                spec,
                &train_corpus,
                &hd_val_slices,
                &ja_val_slices,
                cursor_start,
                seed,
                batch_size,
                seq_bytes,
                base_lr,
                wd,
                base_sec,
                Some(moe_iso),
                true,
                engram_slots,
                engram_dim,
                true,
                None,
            );
            reports.push(arm_m4);
        }
    } else {
        // Arm 2: Rho-1 Word-Coherent Excess-Loss Selection (`base_45k` reference on unseen chunks)
        let mut rho1_helped_unweighted = false;
        if let Some((ref tbl, dt_ref)) = rho1_cache {
            let arm2 = run_single_arm(
                "2. Dense + Rho-1 Word-Excess",
                spec,
                &train_corpus,
                &hd_val_slices,
                &ja_val_slices,
                cursor_start,
                seed,
                batch_size,
                seq_bytes,
                base_lr,
                wd,
                base_sec,
                None,
                false,
                engram_slots,
                engram_dim,
                false,
                Some((tbl.as_slice(), dt_ref)),
            );
            rho1_helped_unweighted = arm2.final_hd_val_bpb + 0.002 < arm1.final_hd_val_bpb;
            reports.push(arm2);
        }

        // Arm 3: Non-Collapsing Dynamic Multi-Loop Allocation (`C_prior = 0`, 0 extra params)
        let arm3 = run_single_arm(
            "3. Dense + Dynamic Multi-Loop",
            spec,
            &train_corpus,
            &hd_val_slices,
            &ja_val_slices,
            cursor_start,
            seed,
            batch_size,
            seq_bytes,
            base_lr,
            wd,
            base_sec,
            None,
            false,
            engram_slots,
            engram_dim,
            true,
            None,
        );
        reports.push(arm3);

        // Arm 4: Joint Pretrained O(1) Sparse Engram (`+33.55M` Sparse, Fixed R=3, `C_prior = 0`)
        let arm4 = run_single_arm(
            "4. +Joint Sparse Engram-34M (R=3)",
            spec,
            &train_corpus,
            &hd_val_slices,
            &ja_val_slices,
            cursor_start,
            seed,
            batch_size,
            seq_bytes,
            base_lr,
            wd,
            base_sec,
            None,
            true,
            engram_slots,
            engram_dim,
            false,
            None,
        );
        reports.push(arm4);

        // Arm 5: Unified From-Scratch Chinchilla-Breaker (`Joint Sparse Engram-34M` + `Dynamic Multi-Loop`, `C_prior = 0`)
        let arm5 = run_single_arm(
            "5. Breaker (Engram-34M + DynLoop)",
            spec,
            &train_corpus,
            &hd_val_slices,
            &ja_val_slices,
            cursor_start,
            seed,
            batch_size,
            seq_bytes,
            base_lr,
            wd,
            base_sec,
            None,
            true,
            engram_slots,
            engram_dim,
            true,
            None,
        );
        reports.push(arm5);

        // Arm 6 (Optional): Unified + Rho-1
        if let Some((ref tbl, dt_ref)) = rho1_cache {
            let arm6 = run_single_arm(
                "6. Breaker + Rho-1 Word-Excess",
                spec,
                &train_corpus,
                &hd_val_slices,
                &ja_val_slices,
                cursor_start,
                seed,
                batch_size,
                seq_bytes,
                base_lr,
                wd,
                base_sec,
                None,
                true,
                engram_slots,
                engram_dim,
                true,
                Some((tbl.as_slice(), dt_ref)),
            );
            reports.push(arm6);
        }
        let _ = rho1_helped_unweighted;
    }

    // Fit empirical Chinchilla power-law curve `L(C) - E_inf = K * C^{-gamma}` from Arm 1 (`base_sec`) & Arm 1b (`ext_sec`)
    // using irreducible UTF-8 entropy floor `E_inf = 0.95 BPB` to compute exact Iso-Loss Compute & Time Multipliers!
    let e_inf = 0.95f64;
    let c1 = arm1.active_tflops_cum;
    let c2 = arm1_ext.active_tflops_cum;
    let l1 = (arm1.final_hd_val_bpb - e_inf).max(0.05);
    let l2 = (arm1_ext.final_hd_val_bpb - e_inf).max(0.04);
    let gamma_c = ((l1 / l2).ln() / (c2 / c1).ln()).clamp(0.10, 0.80);
    let t1 = arm1.target_wall_sec;
    let t2 = arm1_ext.target_wall_sec;
    let gamma_t = ((l1 / l2).ln() / (t2 / t1).ln()).clamp(0.10, 0.80);

    let mut summary = String::new();
    summary.push_str("=============================================================================================================================\n");
    summary.push_str("  [Galois-02 Chinchilla-Breaker Falsification Summary — Unweighted Held-Out BPB (64x1024B In-Domain & 32x1024B JA-Web)]\n");
    summary.push_str(&format!(
        "  Empirical Dense Scaling Fit (Arm 1 -> Arm 1b): gamma_FLOP = {:.3} | gamma_Time = {:.3} (E_inf = {:.2} BPB)\n",
        gamma_c, gamma_t, e_inf
    ));
    summary.push_str("=============================================================================================================================\n");
    summary.push_str("  Arm                                | Params (Act/Tot) | Wall(s) | Steps | SeenMB | ActTFLOPs | HD-Val BPB | JA-Val BPB | EquivFLOPx | EquivTimex\n");
    summary.push_str("-----------------------------------------------------------------------------------------------------------------------------\n");

    for r in &reports {
        let l_r = (r.final_hd_val_bpb - e_inf).max(0.04);
        let c_equiv = c1 * (l1 / l_r).powf(1.0 / gamma_c);
        let t_equiv = t1 * (l1 / l_r).powf(1.0 / gamma_t);
        let flop_mult = c_equiv / r.active_tflops_cum.max(1e-6);
        let time_mult = t_equiv / r.target_wall_sec.max(1e-6);
        summary.push_str(&format!(
            "  {:<34} | {:5.2}M / {:6.2}M | {:6.1}s | {:5} | {:6.2} | {:9.1} | {:10.5} | {:10.5} | {:9.2}x | {:9.2}x\n",
            r.name,
            r.active_dense_m,
            r.total_unique_m,
            r.target_wall_sec,
            r.final_steps,
            r.seen_mb,
            r.active_tflops_cum,
            r.final_hd_val_bpb,
            r.final_ja_val_bpb,
            flop_mult,
            time_mult
        ));
    }
    summary.push_str("=============================================================================================================================\n");

    println!("\n{}", summary);

    if let Some(parent) = out_log.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(mut f) = File::create(&out_log) {
        let _ = f.write_all(summary.as_bytes());
        for r in &reports {
            let load_note = r
                .moe_load_min_max
                .map(|(mn, mx)| format!(", MoELoad={:.2}%..{:.2}%", mn * 100.0, mx * 100.0))
                .unwrap_or_default();
            let _ = writeln!(
                f,
                "\n[Trajectory] {} (Active={:.2}M, SparseO1={:.2}M, Total={:.2}M, RefScoreSec={:.2}s{})",
                r.name, r.active_dense_m, r.sparse_o1_m, r.total_unique_m, r.ref_score_sec, load_note
            );
            for pt in &r.points {
                let _ = writeln!(
                    f,
                    "  t={:5.1}s | steps={:4} | seen={:5.2} MB | TFLOPs={:6.1} | HD_Val={:.5} | JA_Val={:.5}",
                    pt.wall_sec,
                    pt.steps,
                    pt.seen_mb,
                    pt.active_tflops_cum,
                    pt.hd_val_bpb,
                    pt.ja_val_bpb
                );
            }
        }
    }
    println!(
        "[Chinchilla-Breaker] Full trajectory report saved to {}",
        out_log.display()
    );
}
