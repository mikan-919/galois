//! Galois-02 Training Engine:
//!   - `RC-Muon` (2D hidden matrices via batched Newton-Schulz + RMS-adaptive Cauchy trust)
//!     + `AdamW` (embeddings, 16D nibble heads, norms & scalar router gates)
//!   - **WSD (Warmup-Stable-Decay)** learning-rate schedule + **1-Click WSD Decay Fork**
//!   - **Progressive Loop Curriculum** (`R: 1 -> 2 -> 3`)
//!   - Real-corpus UTF-8 streaming reader (`data/flagship/fineweb2_ja_{train,val}.utf8`, 0 synthetic text).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::backend;
use crate::model::Rng;

use super::chinchilla_break::{self, CoarseMoEConfig, JointSparseEngram};
use super::ffi;
use super::model::{CheckpointMeta, Galois02Model};
use super::spec::resolve_preset;
use super::studio::ipc::{self, StudioCommand, TelemetryPoint, WorkerStatus};

#[derive(Clone, Debug)]
pub struct WsdTrainConfig {
    pub preset: String,
    pub train_corpus: PathBuf,
    pub val_corpus: PathBuf,
    pub ckpt_dir: PathBuf,
    pub resume_ckpt: Option<PathBuf>,
    pub batch_size: usize,
    pub seq_bytes: usize,
    pub total_steps: usize,
    pub warmup_steps: usize,
    pub decay_steps: usize,
    pub base_lr: f32,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub progressive_loops: bool,
    pub fixed_loops: Option<usize>,
    pub eval_every: usize,
    pub save_every: usize,
    pub seed: u64,
    pub studio_dir: Option<PathBuf>,
    pub moe_mode: String,        // "none", "lite", or "iso"
    pub engram_slots: usize,     // 0 = disabled, e.g. 65536 / 131072 = +33.55M Sparse O(1) Engram
    pub multirate_k_exp: usize,  // e.g. 7 (Backbone every step, 14 Routed Experts every 7 steps)
    pub dynamic_multiloop: bool, // Non-collapsing [1,2,3,2] -> [2,3] -> [3] curriculum
}

impl Default for WsdTrainConfig {
    fn default() -> Self {
        Self {
            preset: "mini-8m".to_string(),
            train_corpus: PathBuf::from("data/flagship/fineweb2_ja_train.utf8"),
            val_corpus: PathBuf::from("data/flagship/fineweb2_ja_val.utf8"),
            ckpt_dir: PathBuf::from("checkpoints_galois_02/default"),
            resume_ckpt: None,
            batch_size: 8,
            seq_bytes: 512,
            total_steps: 2000,
            warmup_steps: 0,
            decay_steps: 0,
            base_lr: 1.5e-3,
            weight_decay: 0.05,
            grad_clip: 1.0,
            progressive_loops: true,
            fixed_loops: None,
            eval_every: 0,
            save_every: 0,
            seed: 20261218,
            studio_dir: None,
            moe_mode: "none".to_string(),
            engram_slots: 0,
            multirate_k_exp: 7,
            dynamic_multiloop: false,
        }
    }
}

/// Computes WSD (Warmup-Stable-Decay) learning rate and phase name at `step` (1-indexed).
pub fn wsd_lr_at_step(
    step: usize,
    total_steps: usize,
    warmup_steps: usize,
    decay_start_step: usize,
    base_lr: f32,
    force_phase: Option<&str>,
) -> (f32, &'static str) {
    let min_lr = base_lr * 0.02;
    if let Some("decay") = force_phase {
        let d_start = decay_start_step.max(1).min(step);
        let span = total_steps.saturating_sub(d_start).max(1);
        let prog = ((step.saturating_sub(d_start)) as f32 / (span as f32)).clamp(0.0, 1.0);
        let cos = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
        return (min_lr + (base_lr - min_lr) * cos, "decay");
    }
    if step <= warmup_steps && warmup_steps > 0 {
        let frac = (step as f32) / (warmup_steps as f32);
        return (base_lr * frac.max(0.02), "warmup");
    }
    if decay_start_step > 0 && step >= decay_start_step {
        let span = total_steps.saturating_sub(decay_start_step).max(1);
        let prog = ((step - decay_start_step) as f32 / (span as f32)).clamp(0.0, 1.0);
        let cos = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
        return (min_lr + (base_lr - min_lr) * cos, "decay");
    }
    (base_lr, "stable")
}

/// Progressive Loop Curriculum (short sprints & legacy 4-arg callers).
pub fn progressive_loops_at_step(
    step: usize,
    total_steps: usize,
    target_loops: usize,
    progressive: bool,
) -> usize {
    if !progressive || target_loops <= 1 {
        return target_loops.max(1);
    }
    let warm_cut = (total_steps / 8).max(40);
    if step <= warm_cut {
        (target_loops - 1).max(1)
    } else {
        target_loops
    }
}

/// Deterministic Non-Collapsing Progressive Loop Curriculum (`R = 2 -> R = 3`, strictly `0% R = 1`):
///   - Never trains at `R = 1` (`target_loops >= 3`), preventing `Coda` from locking onto unrefined 1-pass `h^(1)`
///     and driving `alpha_loop[1..2]` toward identity bypass!
///   - Runs `R = target_loops - 1` (`R = 2`) for the initial 10% warmup/early-stable ramp, then full `R = target_loops`
///     (`R = 3`) for the remaining 90% of training + WSD Cooldown so `R3 < R2 < R1` refines monotonically.
pub fn wsd_stochastic_loops_at_step(
    step: usize,
    total_steps: usize,
    decay_start_step: usize,
    target_loops: usize,
    progressive: bool,
    _seed: u64,
) -> usize {
    if !progressive || target_loops <= 1 {
        return target_loops.max(1);
    }
    if decay_start_step > 0 && step >= decay_start_step {
        return target_loops;
    }
    let warm_r2_cut = (total_steps / 10).clamp(40, 4500);
    if step <= warm_r2_cut {
        (target_loops - 1).max(2).min(target_loops)
    } else {
        target_loops
    }
}

/// Executes 1 fused `RC-Muon + AdamW` clipped optimizer step across all `Galois02Model` parameters.
pub fn step_rc_muon_adamw(
    model: &mut Galois02Model,
    step: usize,
    lr: f32,
    wd: f32,
    max_grad_norm: f32,
) -> f32 {
    #[cfg(feature = "cuda")]
    {
        let mut params = model.collect_params_mut();
        let main_ptrs: Vec<*const f32> = params.iter().map(|p| p.g.as_ptr()).collect();
        let main_lens: Vec<i32> = params.iter().map(|p| p.g.len() as i32).collect();
        let norm_sq_dev = backend::multi_grad_norm2_ptrs(&main_ptrs, &main_lens, &[], &[]);
        let (grad_norm, _) = backend::read_grad_norm2(1.0);

        // Group 2D matrices by `(rows, cols)` for batched CUDA RC-Muon!
        let mut muon_groups: BTreeMap<
            (usize, usize),
            (Vec<*mut f32>, Vec<*const f32>, Vec<*mut f32>, Vec<*mut f32>),
        > = BTreeMap::new();
        let mut adam_descs: Vec<backend::CudaAdamWDesc> = Vec::new();

        for p in params.iter_mut() {
            if p.use_rc_muon {
                let chunks = p.muon_chunks.max(1);
                let sub_rows = p.rows / chunks;
                let sub_elems = sub_rows * p.cols;
                let sub_v_stride = sub_rows + 2;
                let entry = muon_groups
                    .entry((sub_rows, p.cols))
                    .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new(), Vec::new()));
                for c in 0..chunks {
                    unsafe {
                        entry.0.push(p.w.as_mut_ptr().add(c * sub_elems));
                        entry.1.push(p.g.as_ptr().add(c * sub_elems));
                        entry.2.push(p.m.as_mut_ptr().add(c * sub_elems));
                        entry.3.push(p.v.as_mut_ptr().add(c * sub_v_stride));
                    }
                }
            } else {
                // muP width-aware AdamW LR:
                //   - Sparse lookup tables (`wd_mult < 0.25`: byte_emb, prefix3, engram4, slot_emb): `3.0 * lr`
                //   - Dense dot-product heads & slot unpackers (`wd_mult >= 0.25`: w_hi, w_lo, w_word_to_byte_slots):
                //     `2.5 * lr * min(1.0, 128.0 / cols)` so 1-step logit/feature jump is invariant across widths!
                //   - Norms, router biases, scalar gates: `1.0 * lr`
                let p_lr = if p.rows >= 10 {
                    if p.wd_mult >= 0.25 {
                        lr * 2.5 * (128.0 / (p.cols.max(1) as f32)).min(1.0)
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

        // Match Galois-00 RC-Muon calibration (`nm_lr = lr * 6.0`, `dtau = 1.0` unit step clock)
        let muon_lr = (lr * 6.0).min(0.025);
        for ((rows, cols), (p_ptrs, g_ptrs, m_ptrs, v_ptrs)) in &muon_groups {
            backend::rc_muon_step_batched_clipped_ex(
                p_ptrs,
                g_ptrs,
                m_ptrs,
                v_ptrs,
                *rows,
                *cols,
                muon_lr,
                muon_lr,
                wd,
                1.0,
                norm_sq_dev,
                1.0,
                max_grad_norm,
                false,
                false,
            );
        }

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
        grad_norm
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (model, step, lr, wd, max_grad_norm);
        0.0
    }
}

/// Zero-copy read-only POSIX `mmap` buffer (`0` external crates, `0 MB` heap RAM for multi-GB Chinchilla corpora).
#[cfg(unix)]
pub struct MmapBytes {
    ptr: *const u8,
    map_len: usize,
    valid_len: usize,
}

#[cfg(unix)]
unsafe impl Send for MmapBytes {}
#[cfg(unix)]
unsafe impl Sync for MmapBytes {}

#[cfg(unix)]
extern "C" {
    fn mmap(
        addr: *mut std::ffi::c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
}

#[cfg(unix)]
impl MmapBytes {
    pub fn open_utf8(path: &Path) -> std::io::Result<Self> {
        use std::os::unix::io::AsRawFd;
        let file = fs::File::open(path)?;
        let map_len = file.metadata()?.len() as usize;
        if map_len == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "Cannot mmap empty corpus file",
            ));
        }
        const PROT_READ: i32 = 1;
        const MAP_PRIVATE: i32 = 2;
        let map_failed = usize::MAX as *mut std::ffi::c_void;
        let raw = unsafe {
            mmap(
                std::ptr::null_mut(),
                map_len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if raw == map_failed || raw.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        let ptr = raw as *const u8;
        let slice_all = unsafe { std::slice::from_raw_parts(ptr, map_len) };
        let mut end = map_len;
        while end > 0 && (slice_all[end - 1] & 0xC0) == 0x80 && end < map_len {
            end -= 1;
        }
        let valid_len = if end >= 64 { end } else { map_len };
        Ok(Self {
            ptr,
            map_len,
            valid_len,
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.valid_len) }
    }
}

#[cfg(unix)]
impl Drop for MmapBytes {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.map_len > 0 {
            unsafe {
                let _ = munmap(self.ptr as *mut std::ffi::c_void, self.map_len);
            }
        }
    }
}

/// O(1) memory, O(1) time cycle-walking 4-round Feistel bijection over `0..domain` (`domain >= 1`).
/// Guarantees 100.0% without-replacement corpus coverage per Chinchilla epoch in randomized document order.
#[inline]
fn feistel_permute(idx: usize, domain: usize, seed: u64) -> usize {
    if domain <= 1 {
        return 0;
    }
    let bits = (usize::BITS - (domain - 1).leading_zeros()).max(2);
    let half_lo = bits / 2;
    let half_hi = bits - half_lo;
    let mask_lo = (1usize << half_lo) - 1;
    let mask_hi = (1usize << half_hi) - 1;
    let mut x = idx % domain;
    loop {
        let mut l = x & mask_lo;
        let mut r = (x >> half_lo) & mask_hi;
        for round in 0..4u64 {
            let mut h = (r as u64)
                .wrapping_add(seed)
                .wrapping_add(round.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            h ^= h >> 31;
            let new_l = r & mask_lo;
            let new_r = (l ^ (h as usize)) & mask_hi;
            l = new_l;
            r = new_r;
        }
        x = l | (r << half_lo);
        if x < domain {
            return x;
        }
    }
}

/// Streaming zero-copy Chinchilla UTF-8 corpus backed by POSIX `mmap` for raw `.utf8` streams
/// or decoded `RealUtf8Corpus` for `GAL1MMT1` `.bin` SFT archives.
pub enum StreamingUtf8Corpus {
    #[cfg(unix)]
    Mapped {
        map: MmapBytes,
        path: PathBuf,
    },
    Owned(RealUtf8Corpus),
}

impl StreamingUtf8Corpus {
    pub fn load(path: &Path) -> std::io::Result<Self> {
        #[cfg(unix)]
        {
            use std::io::Read;
            let mut f = fs::File::open(path)?;
            let len = f.metadata()?.len();
            let mut hdr = [0u8; 8];
            let is_gal1m = len >= 16 && f.read_exact(&mut hdr).is_ok() && &hdr == b"GAL1MMT1";
            drop(f);
            if !is_gal1m && len >= 4096 {
                if let Ok(map) = MmapBytes::open_utf8(path) {
                    return Ok(Self::Mapped {
                        map,
                        path: path.to_path_buf(),
                    });
                }
            }
        }
        RealUtf8Corpus::load(path, None).map(Self::Owned)
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            #[cfg(unix)]
            Self::Mapped { map, .. } => map.as_slice(),
            Self::Owned(c) => &c.bytes,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.as_bytes().len()
    }

    #[inline]
    pub fn path(&self) -> &Path {
        match self {
            #[cfg(unix)]
            Self::Mapped { path, .. } => path.as_path(),
            Self::Owned(c) => c.path.as_path(),
        }
    }

    #[inline]
    pub fn is_mmap(&self) -> bool {
        match self {
            #[cfg(unix)]
            Self::Mapped { .. } => true,
            Self::Owned(_) => false,
        }
    }

    /// Shuffled 1-epoch without-replacement block sampler (`meta.dataset_cursor`-persisted across Pause/Resume).
    pub fn sample_chinchilla_batch<'a>(
        &'a self,
        rng: &mut Rng,
        cursor: &mut u64,
        batch_size: usize,
        seq_bytes: usize,
        base_seed: u64,
    ) -> Vec<&'a [u8]> {
        let buf = self.as_bytes();
        let n = buf.len();
        assert!(
            n > seq_bytes + 8,
            "Corpus {} ({} B) smaller than seq_bytes {}",
            self.path().display(),
            n,
            seq_bytes
        );
        let max_start = n - seq_bytes - 4;
        let blocks = max_start / seq_bytes.max(1);
        let mut out = Vec::with_capacity(batch_size);
        if blocks >= batch_size * 2 {
            for _ in 0..batch_size {
                let seq_idx = (*cursor / (seq_bytes.max(1) as u64)) as usize;
                let epoch = seq_idx / blocks;
                let blk_in_epoch = seq_idx % blocks;
                let epoch_seed = base_seed ^ (epoch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let perm_blk = feistel_permute(blk_in_epoch, blocks, epoch_seed);
                let phase_jitter = (epoch.wrapping_mul(251)) % seq_bytes.min(64).max(1);
                let mut off = (perm_blk * seq_bytes + phase_jitter).min(max_start - 1);
                while off < max_start && (buf[off] & 0xC0) == 0x80 {
                    off += 1;
                }
                out.push(&buf[off..off + seq_bytes]);
                *cursor = cursor.wrapping_add(seq_bytes as u64);
            }
        } else {
            for _ in 0..batch_size {
                let mut off = (rng.next_u64() as usize) % max_start;
                while off < max_start && (buf[off] & 0xC0) == 0x80 {
                    off += 1;
                }
                out.push(&buf[off..off + seq_bytes]);
                *cursor = cursor.wrapping_add(seq_bytes as u64);
            }
        }
        out
    }

    pub fn strided_val_batch<'a>(&'a self, n_seqs: usize, seq_bytes: usize) -> Vec<&'a [u8]> {
        let buf = self.as_bytes();
        let n = buf.len();
        assert!(
            n > seq_bytes + 8,
            "Corpus {} ({} B) smaller than seq_bytes {}",
            self.path().display(),
            n,
            seq_bytes
        );
        let max_start = n - seq_bytes - 4;
        let count = n_seqs.max(1);
        let stride = (max_start / count).max(1);
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let mut off = (i * stride) % max_start;
            while off < max_start && (buf[off] & 0xC0) == 0x80 {
                off += 1;
            }
            out.push(&buf[off..off + seq_bytes]);
        }
        out
    }
}

/// Real UTF-8 byte corpus buffer with codepoint-aligned slicing (strictly real corpus files, 0 synthetic text).
pub struct RealUtf8Corpus {
    pub bytes: Vec<u8>,
    pub path: PathBuf,
}

impl RealUtf8Corpus {
    pub fn load(path: &Path, max_bytes: Option<usize>) -> std::io::Result<Self> {
        let raw = fs::read(path)?;
        // Transparently decode `GAL1MMT1` multi-turn Japanese SFT/Thinking binary datasets (`thinking_01m_sft_*.bin`, `galois_1m_general_ja_*.bin`)
        let decoded = if raw.len() >= 16 && &raw[0..8] == b"GAL1MMT1" {
            let n_rec = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
            let mut pos = 12usize;
            let mut text = Vec::with_capacity(raw.len());
            for _ in 0..n_rec {
                if pos + 4 > raw.len() {
                    break;
                }
                let n_seats = raw[pos + 3] as usize;
                pos += 4;
                let mut ok = true;
                for _ in 0..n_seats {
                    if pos + 2 > raw.len() {
                        ok = false;
                        break;
                    }
                    let slen = u16::from_le_bytes([raw[pos], raw[pos + 1]]) as usize;
                    pos += 2;
                    if pos + slen > raw.len() {
                        ok = false;
                        break;
                    }
                    text.extend_from_slice(&raw[pos..pos + slen]);
                    text.push(b'\n');
                    pos += slen;
                }
                if !ok || pos + 2 > raw.len() {
                    break;
                }
                let rlen = u16::from_le_bytes([raw[pos], raw[pos + 1]]) as usize;
                pos += 2;
                if pos + rlen > raw.len() {
                    break;
                }
                text.extend_from_slice(&raw[pos..pos + rlen]);
                text.extend_from_slice(b"\n\n");
                pos += rlen;
            }
            text
        } else {
            raw
        };
        let cap = max_bytes.unwrap_or(decoded.len()).min(decoded.len());
        let mut end = cap;
        while end > 0 && (decoded[end - 1] & 0xC0) == 0x80 && end < decoded.len() {
            end -= 1;
        }
        let slice = if end >= 64 {
            &decoded[..end]
        } else {
            &decoded[..cap]
        };
        Ok(Self {
            bytes: slice.to_vec(),
            path: path.to_path_buf(),
        })
    }

    /// Draws `batch_size` independent UTF-8 lead-byte-aligned slices uniformly across the corpus via `rng`.
    pub fn sample_random_batch<'a>(
        &'a self,
        rng: &mut Rng,
        cursor: &mut u64,
        batch_size: usize,
        seq_bytes: usize,
    ) -> Vec<&'a [u8]> {
        let n = self.bytes.len();
        assert!(
            n > seq_bytes + 8,
            "Corpus {} ({} B) smaller than seq_bytes {}",
            self.path.display(),
            n,
            seq_bytes
        );
        let max_start = n - seq_bytes - 4;
        let mut out = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            let mut off = (rng.next_u64() as usize) % max_start;
            while off < max_start && (self.bytes[off] & 0xC0) == 0x80 {
                off += 1;
            }
            out.push(&self.bytes[off..off + seq_bytes]);
            *cursor = cursor.wrapping_add(seq_bytes as u64);
        }
        out
    }

    /// Extracts `batch_size` deterministic sequential UTF-8 slices for fixed validation evaluation.
    pub fn next_batch<'a>(
        &'a self,
        cursor: &mut u64,
        batch_size: usize,
        seq_bytes: usize,
    ) -> Vec<&'a [u8]> {
        let n = self.bytes.len();
        assert!(
            n > seq_bytes + 8,
            "Corpus {} ({} B) smaller than seq_bytes {}",
            self.path.display(),
            n,
            seq_bytes
        );
        let max_start = n - seq_bytes - 4;
        let mut out = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            let mut off = (*cursor as usize) % max_start;
            while off < max_start && (self.bytes[off] & 0xC0) == 0x80 {
                off += 1;
            }
            out.push(&self.bytes[off..off + seq_bytes]);
            *cursor = cursor.wrapping_add(seq_bytes as u64);
        }
        out
    }

    /// Extracts `n_seqs` deterministic UTF-8-aligned slices evenly strided across the entire validation corpus
    /// (matching `iso_cfl_100m` & `icenet` strided corpus-wide validation, immune to single-page outliers).
    pub fn strided_val_batch<'a>(&'a self, n_seqs: usize, seq_bytes: usize) -> Vec<&'a [u8]> {
        let n = self.bytes.len();
        assert!(
            n > seq_bytes + 8,
            "Corpus {} ({} B) smaller than seq_bytes {}",
            self.path.display(),
            n,
            seq_bytes
        );
        let max_start = n - seq_bytes - 4;
        let count = n_seqs.max(1);
        let stride = (max_start / count).max(1);
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let mut off = (i * stride) % max_start;
            while off < max_start && (self.bytes[off] & 0xC0) == 0x80 {
                off += 1;
            }
            out.push(&self.bytes[off..off + seq_bytes]);
        }
        out
    }
}

pub fn run_wsd_training(mut cfg: WsdTrainConfig) -> std::io::Result<()> {
    backend::set_tf32(true);
    fs::create_dir_all(&cfg.ckpt_dir)?;

    // Auto-pair `_train.bin` / `_train.utf8` with matching `_val.*` when val_corpus is still at default
    if cfg.val_corpus == Path::new("data/flagship/fineweb2_ja_val.utf8") {
        let tr_str = cfg.train_corpus.to_string_lossy();
        if let Some(stem) = tr_str.strip_suffix("_train.bin") {
            let cand = PathBuf::from(format!("{}_val.bin", stem));
            if cand.exists() {
                cfg.val_corpus = cand;
            }
        } else if let Some(stem) = tr_str.strip_suffix("_train.utf8") {
            let cand = PathBuf::from(format!("{}_val.utf8", stem));
            if cand.exists() {
                cfg.val_corpus = cand;
            }
        }
    }

    let train_data = StreamingUtf8Corpus::load(&cfg.train_corpus)?;
    let val_data = StreamingUtf8Corpus::load(&cfg.val_corpus)?;
    let ja_ood_path = Path::new("data/flagship/fineweb2_ja_val.utf8");
    let ja_ood_data = if cfg.val_corpus != ja_ood_path && ja_ood_path.exists() {
        StreamingUtf8Corpus::load(ja_ood_path).ok()
    } else {
        None
    };

    if cfg.warmup_steps == 0 {
        cfg.warmup_steps = (cfg.total_steps / 40).clamp(60, 2000);
    }
    let auto_decay_steps = if cfg.decay_steps > 0 {
        cfg.decay_steps.min(cfg.total_steps)
    } else if cfg.total_steps <= 3000 {
        (cfg.total_steps * 7) / 10
    } else if cfg.total_steps >= 10_000 {
        // True Chinchilla WSD: 80% Warmup+Stable feature learning + 20% cosine WSD cooldown!
        (cfg.total_steps * 2) / 10
    } else {
        let t = (cfg.total_steps - 3000) as f64 / 7000.0;
        let frac = 0.70 - 0.50 * t;
        ((cfg.total_steps as f64) * frac).round() as usize
    };
    if cfg.eval_every == 0 {
        cfg.eval_every = if cfg.total_steps <= 3000 {
            25
        } else {
            (cfg.total_steps / 400).clamp(50, 500)
        };
    }
    if cfg.save_every == 0 {
        cfg.save_every = if cfg.total_steps <= 5000 { 100 } else { 500 };
    }

    let (mut model, mut meta, mut engram_opt) = if let Some(ref ckpt_path) = cfg.resume_ckpt {
        println!(
            "[Galois-02] Resuming full checkpoint from {}",
            ckpt_path.display()
        );
        let (mut m_loaded, meta_loaded) = Galois02Model::load_checkpoint(ckpt_path)?;
        // Hot-revive any collapsed loop gates (`alpha_loop[1..target_loops]` crushed near 0 by prior R=1 dropout)
        let tgt_r = m_loaded.spec.default_loops.min(6);
        let mut aw = m_loaded.tier3.alpha_loop.w.to_vec();
        let mut am = m_loaded.tier3.alpha_loop.m.to_vec();
        let mut av = m_loaded.tier3.alpha_loop.v.to_vec();
        let mut revived = false;
        let revive_targets = [1.30f32, -0.55, -0.75, -1.60, -1.80, -2.00];
        for r in 1..tgt_r {
            if aw[r].abs() < 0.08 {
                aw[r] = revive_targets[r];
                am[r] = 0.0;
                av[r] = 0.0;
                revived = true;
            }
        }
        for r in tgt_r..aw.len().min(6) {
            if (aw[r] - 0.50).abs() < 1e-4
                || (aw[r] - 0.40).abs() < 1e-4
                || (aw[r] - 0.35).abs() < 1e-4
            {
                aw[r] = revive_targets[r];
                revived = true;
            }
        }
        if revived {
            println!(
                "[Galois-02] Hot-revived collapsed loop gates alpha_loop -> {:?}",
                &aw[..aw.len().min(4)]
            );
            m_loaded.tier3.alpha_loop.w = backend::Buf::from_slice(&aw);
            m_loaded.tier3.alpha_loop.m = backend::Buf::from_slice(&am);
            m_loaded.tier3.alpha_loop.v = backend::Buf::from_slice(&av);
        }
        let eng_path = JointSparseEngram::companion_path(ckpt_path);
        let eng_loaded = if eng_path.exists() {
            println!(
                "[Galois-02] Resuming companion JointSparseEngram from {}",
                eng_path.display()
            );
            Some(JointSparseEngram::load_checkpoint(&eng_path)?)
        } else if cfg.engram_slots > 0 {
            let d_eng = if m_loaded.spec.d2 >= 256 { 64 } else { 32 };
            Some(JointSparseEngram::new(
                m_loaded.spec.d2,
                cfg.engram_slots,
                d_eng,
                cfg.seed,
            ))
        } else {
            None
        };
        (m_loaded, meta_loaded, eng_loaded)
    } else {
        let spec = resolve_preset(&cfg.preset);
        let mut m = Galois02Model::new(spec, cfg.seed);
        if cfg.moe_mode == "lite" || cfg.moe_mode == "iso" {
            let mc = chinchilla_break::default_moe_config(&spec, cfg.moe_mode == "iso");
            m.tier3.enable_coarse_topk_moe(
                mc.n_routed,
                mc.f_shared,
                mc.f_exp,
                mc.router_std_scale,
                cfg.seed,
            );
        }
        let eng_init = if cfg.engram_slots > 0 {
            let d_eng = if spec.d2 >= 256 { 64 } else { 32 };
            Some(JointSparseEngram::new(
                spec.d2,
                cfg.engram_slots,
                d_eng,
                cfg.seed,
            ))
        } else {
            None
        };
        let decay_start = cfg.total_steps.saturating_sub(auto_decay_steps);
        let meta = CheckpointMeta {
            preset_name: spec.name.to_string(),
            step: 0,
            active_loops: cfg.fixed_loops.unwrap_or(spec.default_loops),
            dataset_cursor: 0,
            rng_state: cfg.seed,
            best_val_bpb: 99.0,
            wsd_phase: "warmup".to_string(),
            decay_start_step: decay_start,
            total_steps: cfg.total_steps,
            base_lr: cfg.base_lr,
            total_bytes_seen: 0,
        };
        (m, meta, eng_init)
    };

    let mut resume_rewarm_start = 0usize;
    if cfg.total_steps > meta.total_steps {
        let added = cfg.total_steps - meta.total_steps;
        resume_rewarm_start = meta.step;
        meta.total_steps = cfg.total_steps;
        let tail_decay = if cfg.decay_steps > 0 {
            cfg.decay_steps.min(added)
        } else if added >= 10_000 {
            (added * 2) / 10
        } else {
            (added * 7) / 10
        };
        meta.decay_start_step = cfg.total_steps.saturating_sub(tail_decay);
    }

    let moe_active_cfg: Option<CoarseMoEConfig> = model
        .tier3
        .core_blocks
        .first()
        .and_then(|b| b.topk_moe_ffn.as_ref())
        .map(|m| CoarseMoEConfig {
            n_routed: m.n_routed,
            f_shared: m.f_shared,
            f_exp: m.f_exp,
            router_std_scale: 0.16,
            bias_gamma: 0.015,
        });
    let breaker_active = moe_active_cfg.is_some() || engram_opt.is_some();
    let k_exp = if moe_active_cfg.is_some() {
        cfg.multirate_k_exp.max(1)
    } else {
        1
    };

    let n_core = model.spec.n_core;
    let d3 = model.spec.d3;
    let inactive_moe_params = moe_active_cfg
        .map(|mc| n_core * 2 * d3 * mc.n_routed.saturating_sub(2) * mc.f_exp)
        .unwrap_or(0);
    let delta_core_active_per_loop: isize = moe_active_cfg
        .map(|mc| {
            let moe_act = 2 * d3 * (mc.f_shared + 2 * mc.f_exp) + d3 * mc.n_routed;
            let dense_act = 2 * d3 * model.spec.ffn3_core;
            (n_core as isize) * ((moe_act as isize) - (dense_act as isize))
        })
        .unwrap_or(0);

    let base_unique = model.exact_unique_params();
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
    let active_p = base_unique.saturating_sub(inactive_moe_params) + extra_dense;
    let unique_p = base_unique + extra_dense + sparse_params;
    let bd = model.breakdown(model.spec.default_loops);
    let chinchilla_target_mb = ((active_p as f64) * 20.0 * 4.18) / (1024.0 * 1024.0);
    println!(
        "[Galois-02] Preset `{}` | Active={:.2}M | SparseO(1)={:.2}M | TotalUnique={:.2}M | MoE={} (MR K={}) | Train={} ({:.1} MB, {}) | Chinchilla(Act)~{:.0} MB | WSD(warm={}, decay_at={}/{})",
        model.spec.name,
        (active_p as f64) / 1e6,
        (sparse_params as f64) / 1e6,
        (unique_p as f64) / 1e6,
        moe_active_cfg
            .map(|mc| format!("1+{}Top2@{}d", mc.n_routed, mc.f_exp))
            .unwrap_or_else(|| "Dense".to_string()),
        k_exp,
        train_data.path().display(),
        (train_data.len() as f64) / (1024.0 * 1024.0),
        if train_data.is_mmap() { "zero-copy mmap" } else { "RAM" },
        chinchilla_target_mb,
        cfg.warmup_steps,
        meta.decay_start_step,
        meta.total_steps,
    );

    let save_full_bundle = |m: &Galois02Model,
                            eng: Option<&JointSparseEngram>,
                            ckpt_path: &Path,
                            mt: &CheckpointMeta|
     -> std::io::Result<()> {
        m.save_checkpoint(ckpt_path, mt)?;
        if let Some(e) = eng {
            e.save_checkpoint(&JointSparseEngram::companion_path(ckpt_path))?;
        }
        Ok(())
    };

    let mut pending_exp_steps = 0usize;
    let mut pending_exp_loads = moe_active_cfg
        .map(|mc| vec![vec![0.0f32; mc.n_routed]; n_core])
        .unwrap_or_default();
    let mut last_moe_load: Option<(f32, f32)> = None;

    let mut hot_prompt = String::from("Galois-02は、");
    let mut rng = Rng::from_state(meta.rng_state);
    let t_run_start = Instant::now();

    if let Some(ref sdir) = cfg.studio_dir {
        let _ = ipc::write_worker_status(
            sdir,
            &WorkerStatus {
                state: "running".to_string(),
                pid: std::process::id(),
                preset: model.spec.name.to_string(),
                unique_params: unique_p,
                effective_params: bd.effective_total,
                step: meta.step,
                total_steps: meta.total_steps,
                active_loops: meta.active_loops,
                wsd_phase: meta.wsd_phase.clone(),
                lr: meta.base_lr,
                last_ckpt: cfg
                    .resume_ckpt
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default(),
                message: "GPU Worker active".to_string(),
            },
        );
    }

    while meta.step < meta.total_steps {
        // 1. Poll live Studio IPC commands & hot-knobs at step boundary (zero overhead, instant apply!)
        let mut force_phase: Option<String> = None;
        if let Some(ref sdir) = cfg.studio_dir {
            if let Some(knobs) = ipc::read_hot_knobs(sdir) {
                if let Some(lr_ov) = knobs.base_lr {
                    meta.base_lr = lr_ov.clamp(1e-6, 5e-2);
                }
                if let Some(wd_ov) = knobs.weight_decay {
                    cfg.weight_decay = wd_ov.clamp(0.0, 0.5);
                }
                if let Some(gc_ov) = knobs.grad_clip {
                    cfg.grad_clip = gc_ov.clamp(0.05, 10.0);
                }
                if let Some(r_ov) = knobs.active_loops {
                    cfg.fixed_loops = if r_ov == 0 {
                        None
                    } else {
                        Some(r_ov.clamp(1, 6))
                    };
                }
                if let Some(ts_ov) = knobs.total_steps {
                    if ts_ov > meta.step && ts_ov != meta.total_steps {
                        let old_total = meta.total_steps;
                        meta.total_steps = ts_ov;
                        if meta.wsd_phase != "decay" || meta.decay_start_step < old_total {
                            let tail_decay = if cfg.decay_steps > 0 {
                                cfg.decay_steps.min(ts_ov)
                            } else if ts_ov <= 3000 {
                                (ts_ov * 7) / 10
                            } else if ts_ov >= 10_000 {
                                (ts_ov * 2) / 10
                            } else {
                                let t = (ts_ov - 3000) as f64 / 7000.0;
                                let frac = 0.70 - 0.50 * t;
                                ((ts_ov as f64) * frac).round() as usize
                            };
                            meta.decay_start_step = ts_ov.saturating_sub(tail_decay);
                        }
                    }
                }
                if let Some(ref ph) = knobs.force_wsd_phase {
                    if !ph.is_empty() && ph != "auto" {
                        force_phase = Some(ph.clone());
                    }
                }
                if let Some(ref pr) = knobs.sample_prompt {
                    if !pr.is_empty() {
                        hot_prompt = pr.clone();
                    }
                }
            }

            if let Some(cmd) = ipc::pop_worker_command(sdir) {
                if pending_exp_steps > 0 {
                    let inv_m = 1.0f32 / (pending_exp_steps as f32);
                    let flush_loads: Vec<Vec<f32>> = pending_exp_loads
                        .iter()
                        .map(|bl| bl.iter().map(|&v| v * inv_m).collect())
                        .collect();
                    chinchilla_break::flush_routed_experts_rc_muon(
                        &mut model,
                        pending_exp_steps,
                        Some(&flush_loads),
                        meta.base_lr,
                        cfg.weight_decay,
                        cfg.grad_clip,
                    );
                    backend::sync();
                    pending_exp_steps = 0;
                    for bl in &mut pending_exp_loads {
                        bl.fill(0.0);
                    }
                }
                match cmd {
                    StudioCommand::PauseAndSave => {
                        let ckpt_path = cfg.ckpt_dir.join("latest.galois02.ckpt");
                        meta.rng_state = rng.state();
                        save_full_bundle(&model, engram_opt.as_ref(), &ckpt_path, &meta)?;
                        println!(
                            "[Galois-02] Graceful Pause & Save completed at step {} -> {} (exiting GPU worker to free 100% VRAM)",
                            meta.step,
                            ckpt_path.display()
                        );
                        let _ = ipc::write_worker_status(
                            sdir,
                            &WorkerStatus {
                                state: "paused".to_string(),
                                pid: 0,
                                preset: model.spec.name.to_string(),
                                unique_params: unique_p,
                                effective_params: model
                                    .breakdown(meta.active_loops)
                                    .effective_total,
                                step: meta.step,
                                total_steps: meta.total_steps,
                                active_loops: meta.active_loops,
                                wsd_phase: meta.wsd_phase.clone(),
                                lr: meta.base_lr,
                                last_ckpt: ckpt_path.display().to_string(),
                                message: "Paused & saved; 100% GPU VRAM released".to_string(),
                            },
                        );
                        return Ok(());
                    }
                    StudioCommand::ForkWsdDecay { decay_steps } => {
                        let stable_snap = cfg
                            .ckpt_dir
                            .join(format!("stable_trunk_step_{:06}.galois02.ckpt", meta.step));
                        meta.rng_state = rng.state();
                        save_full_bundle(&model, engram_opt.as_ref(), &stable_snap, &meta)?;
                        let d_steps = decay_steps.max(20);
                        meta.decay_start_step = meta.step.max(1);
                        meta.total_steps = meta.step + d_steps;
                        meta.wsd_phase = "decay".to_string();
                        ipc::sync_hot_knobs_on_decay_fork(sdir, meta.total_steps);
                        force_phase = None;
                        println!(
                            "[Galois-02] 1-Click WSD Decay Fork: Stable trunk preserved at {} | Decaying steps {} -> {}",
                            stable_snap.display(),
                            meta.step,
                            meta.total_steps
                        );
                    }
                    StudioCommand::SaveSnapshot => {
                        let snap = cfg
                            .ckpt_dir
                            .join(format!("snapshot_step_{:06}.galois02.ckpt", meta.step));
                        meta.rng_state = rng.state();
                        save_full_bundle(&model, engram_opt.as_ref(), &snap, &meta)?;
                    }
                }
            }
        }

        let next_step = meta.step + 1;
        let r_loops = if let Some(r_fix) = cfg.fixed_loops {
            r_fix.clamp(1, 6)
        } else if cfg.dynamic_multiloop || breaker_active {
            chinchilla_break::dynamic_loops_at_step_progress(
                next_step,
                meta.total_steps,
                meta.decay_start_step,
                model.spec.default_loops,
            )
        } else {
            wsd_stochastic_loops_at_step(
                next_step,
                meta.total_steps,
                meta.decay_start_step,
                model.spec.default_loops,
                cfg.progressive_loops,
                cfg.seed,
            )
        };
        let (mut lr, mut phase_str) = wsd_lr_at_step(
            next_step,
            meta.total_steps,
            cfg.warmup_steps,
            meta.decay_start_step,
            meta.base_lr,
            force_phase.as_deref(),
        );
        if resume_rewarm_start > 0 && next_step <= resume_rewarm_start + 40 {
            let rw_frac = ((next_step - resume_rewarm_start) as f32 / 40.0).clamp(0.05, 1.0);
            lr *= rw_frac;
            phase_str = "warmup";
        }

        let t_step = Instant::now();
        let batch_slices = train_data.sample_chinchilla_batch(
            &mut rng,
            &mut meta.dataset_cursor,
            cfg.batch_size,
            cfg.seq_bytes,
            cfg.seed,
        );

        let telem_every = if meta.total_steps <= 5000 {
            1
        } else {
            (meta.total_steps / 4000).clamp(5, 50)
        };
        let will_eval = next_step == 1
            || next_step % cfg.eval_every.max(1) == 0
            || next_step == meta.total_steps;
        let will_telem = next_step == 1
            || will_eval
            || next_step % telem_every == 0
            || next_step == meta.total_steps;
        let collect_telem = will_telem;
        let will_save =
            next_step % cfg.save_every.max(1) == 0 || next_step == meta.total_steps || will_eval;
        let drop_seed = rng.next_u64() | 1;

        let (stats, grad_norm) = if breaker_active {
            model.zero_grad_selective_ex(false, false);
            if let Some(ref mut eng) = engram_opt {
                eng.zero_dense_grad();
            }
            // On 16 GB WDDM GPUs (where Windows DWM + browsers reserve ~1.5-2.0 GiB VRAM),
            // auto-chunk >=100M-param `B > 4` batches into `micro_bsz = 4` exact gradient-accumulation
            // micro-steps so peak activation + slab pool VRAM stays ~12.8 GiB instead of spilling at 15.1 GiB!
            let micro_bsz = if model.spec.d3 >= 768 && cfg.seq_bytes >= 1024 {
                cfg.batch_size.min(4).max(1)
            } else {
                cfg.batch_size.max(1)
            };
            let _n_micro = cfg.batch_size.div_ceil(micro_bsz).max(1);
            let mut acc_bpb = 0.0f64;
            let mut acc_b_char = 0.0f64;
            let mut acc_b_word = 0.0f64;
            let mut acc_b_macro = 0.0f64;
            let mut acc_exp_util = [0.0f32; 4];
            let mut acc_blk_util = vec![[0.0f32; 4]; model.spec.n_core];
            let mut last_st = None;

            for (m_idx, sub_slices) in batch_slices.chunks(micro_bsz).enumerate() {
                let w_micro = (sub_slices.len() as f32) / (cfg.batch_size.max(1) as f32);
                let sub_drop_seed =
                    drop_seed.wrapping_add((m_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) | 1;
                let st_m = chinchilla_break::forward_backward_chinchilla_microstep(
                    &mut model,
                    engram_opt.as_mut(),
                    sub_slices,
                    r_loops,
                    sub_drop_seed,
                    0.25,
                    None,
                    w_micro,
                    true,
                    collect_telem,
                );
                let wf = w_micro as f64;
                acc_bpb += wf * st_m.bpb;
                acc_b_char += wf * st_m.avg_b_per_char;
                acc_b_word += wf * st_m.avg_b_per_word;
                acc_b_macro += wf * st_m.avg_b_per_macro;
                for k in 0..4 {
                    acc_exp_util[k] += w_micro * st_m.trunk.expert_util[k];
                }
                for (dst, src) in acc_blk_util
                    .iter_mut()
                    .zip(st_m.trunk.per_blk_expert_util.iter())
                {
                    for k in 0..4 {
                        dst[k] += w_micro * src[k];
                    }
                }
                last_st = Some(st_m);
            }
            let mut st = last_st.expect("at least 1 microstep");
            st.bpb = acc_bpb;
            st.avg_b_per_char = acc_b_char;
            st.avg_b_per_word = acc_b_word;
            st.avg_b_per_macro = acc_b_macro;
            st.trunk.expert_util = acc_exp_util;
            st.trunk.per_blk_expert_util = acc_blk_util;

            if moe_active_cfg.is_some() {
                pending_exp_steps += 1;
            }
            let step_experts_now =
                moe_active_cfg.is_some() && (pending_exp_steps >= k_exp || will_save);
            let avg_exp_loads_opt = if let Some(mc) = moe_active_cfg {
                if step_experts_now {
                    let cur_loads = model.tier3.peek_topk_moe_load().unwrap_or_else(|| {
                        vec![vec![2.0 / (mc.n_routed as f32); mc.n_routed]; n_core]
                    });
                    let gamma_step = mc.bias_gamma
                        * ((pending_exp_steps.max(1) as f32).sqrt().min(3.0))
                        * (lr / meta.base_lr.max(1e-6)).clamp(0.15, 1.0);
                    last_moe_load = Some(
                        model
                            .tier3
                            .update_topk_moe_balance_from_loads(&cur_loads, gamma_step),
                    );
                    ffi::moe_zero_load();
                    Some(cur_loads)
                } else {
                    None
                }
            } else {
                None
            };
            let gn = chinchilla_break::step_rc_muon_adamw_chinchilla_multirate_ex(
                &mut model,
                engram_opt.as_mut(),
                next_step,
                lr,
                cfg.weight_decay,
                cfg.grad_clip,
                step_experts_now,
                pending_exp_steps.max(1),
                avg_exp_loads_opt.as_deref(),
                collect_telem,
            );
            if step_experts_now {
                pending_exp_steps = 0;
                for bl in &mut pending_exp_loads {
                    bl.fill(0.0);
                }
            }
            (st, gn)
        } else {
            model.zero_grad();
            let st = model.forward_backward_batch_with_drop(
                &batch_slices,
                r_loops,
                collect_telem,
                drop_seed,
                0.25,
            );
            let gn = step_rc_muon_adamw(&mut model, next_step, lr, cfg.weight_decay, cfg.grad_clip);
            (st, gn)
        };
        if collect_telem {
            model
                .tier3
                .update_router_balance_blocks(&stats.trunk.per_blk_expert_util, 0.60);
            backend::sync();
        }

        let dt_s = t_step.elapsed().as_secs_f64().max(1e-6);
        let step_bytes = (cfg.batch_size * cfg.seq_bytes) as u64;
        meta.step = next_step;
        meta.active_loops = r_loops;
        meta.wsd_phase = phase_str.to_string();
        meta.total_bytes_seen += step_bytes;
        let kb_per_sec = (step_bytes as f64 / 1024.0) / dt_s;
        let step_bd = model.breakdown(r_loops);
        let moe_delta_gflops_b =
            6.0 * ((r_loops as f64) * (delta_core_active_per_loop as f64) / 4.20) / 1e9;
        let eff_gflops_b =
            (step_bd.est_gflops_per_byte + moe_delta_gflops_b + extra_gflops_b).max(1e-6);
        let est_tflops = (eff_gflops_b * (step_bytes as f64)) / (dt_s * 1000.0);

        let mut val_bpb_opt: Option<f64> = None;
        let mut val_loops_bpb: Option<[f64; 4]> = None;
        let mut val_loop_res_opt: Option<Vec<f32>> = None;
        let mut sample_text: Option<String> = None;

        if will_eval {
            let eval_loops = cfg
                .fixed_loops
                .unwrap_or(model.spec.default_loops)
                .clamp(1, 6);
            let val_seq_len = 1024usize.min(val_data.len().saturating_sub(16).max(64));
            let val_n_seqs = if breaker_active { 64 } else { 16 };
            let val_all = val_data.strided_val_batch(val_n_seqs, val_seq_len);
            let eval_chunk = if breaker_active && model.spec.d3 >= 768 {
                cfg.batch_size.clamp(1, 4)
            } else {
                cfg.batch_size.clamp(1, 16)
            };

            let v_cur = if breaker_active {
                chinchilla_break::eval_heldout_bpb(
                    &mut model,
                    engram_opt.as_mut(),
                    &val_all,
                    eval_chunk,
                    eval_loops,
                )
            } else {
                let eval_full_16 = cfg.batch_size == 16 && cfg.seq_bytes == val_seq_len;
                if eval_full_16 {
                    let ev = model.eval_bpb_batch(&val_all, eval_loops);
                    val_loop_res_opt = Some(ev.trunk.loop_rel_residuals);
                    ev.bpb
                } else {
                    let ev0 = model.eval_bpb_batch(&val_all[..8], eval_loops);
                    let ev1 = model.eval_bpb_batch(&val_all[8..16], eval_loops);
                    val_loop_res_opt = Some(ev0.trunk.loop_rel_residuals);
                    0.5 * (ev0.bpb + ev1.bpb)
                }
            };
            let ja_ood_bpb_opt = ja_ood_data.as_ref().map(|jd| {
                let ja_slices = jd.strided_val_batch(32, val_seq_len);
                chinchilla_break::eval_heldout_bpb(
                    &mut model,
                    engram_opt.as_mut(),
                    &ja_slices,
                    eval_chunk,
                    eval_loops,
                )
            });

            val_bpb_opt = Some(v_cur);
            if v_cur < meta.best_val_bpb {
                meta.best_val_bpb = v_cur;
                if next_step >= 50 {
                    let best_path = cfg.ckpt_dir.join("best.galois02.ckpt");
                    meta.rng_state = rng.state();
                    let _ = save_full_bundle(&model, engram_opt.as_ref(), &best_path, &meta);
                }
            }
            // Evaluate Loop Monotonicity probe @ R = 1, 2, 3, 4 on 16 strided windows!
            let val_probe = &val_all[..16.min(val_all.len())];
            let mut eval_r = |r: usize| -> f64 {
                if breaker_active {
                    chinchilla_break::eval_heldout_bpb(
                        &mut model,
                        engram_opt.as_mut(),
                        val_probe,
                        eval_chunk,
                        r,
                    )
                } else if cfg.batch_size == 16 && cfg.seq_bytes == val_seq_len {
                    model.eval_bpb_batch(val_probe, r).bpb
                } else {
                    0.5 * (model.eval_bpb_batch(&val_probe[..8], r).bpb
                        + model.eval_bpb_batch(&val_probe[8..16], r).bpb)
                }
            };
            let vr1 = eval_r(1);
            let vr2 = eval_r(2);
            let vr3 = if eval_loops == 3 && !breaker_active {
                v_cur
            } else {
                eval_r(3)
            };
            let vr4 = eval_r(4);
            val_loops_bpb = Some([vr1, vr2, vr3, vr4]);

            let sample_every = if meta.total_steps >= 10_000 {
                cfg.eval_every.max(1) * 4
            } else {
                cfg.eval_every.max(1)
            };
            if next_step == 1 || next_step % sample_every == 0 || next_step == meta.total_steps {
                let gen_seed = rng.next_u64();
                let gen_bytes = if let Some(ref eng) = engram_opt {
                    chinchilla_break::generate_utf8_with_engram(
                        &model,
                        eng,
                        hot_prompt.as_bytes(),
                        56,
                        eval_loops,
                        0.78,
                        0.9,
                        gen_seed,
                    )
                } else {
                    model.generate_utf8(hot_prompt.as_bytes(), 56, eval_loops, 0.78, 0.9, gen_seed)
                };
                sample_text = Some(String::from_utf8_lossy(&gen_bytes).into_owned());
            }

            let ja_tag = ja_ood_bpb_opt
                .map(|j| format!(" ja_ood={:.4}", j))
                .unwrap_or_default();
            let moe_tag = last_moe_load
                .map(|(mn, mx)| format!(" | MoE={:.1}%..{:.1}%", mn * 100.0, mx * 100.0))
                .unwrap_or_default();
            println!(
                "  [step {:>6}/{}] phase={:<6} R={} lr={:.2e} | seen={:6.1}MB | train={:.4} val_bpb={:.4}{} | {:.1} KB/s ({:.2} TF){}",
                next_step,
                meta.total_steps,
                phase_str,
                r_loops,
                lr,
                (meta.total_bytes_seen as f64) / (1024.0 * 1024.0),
                stats.bpb,
                v_cur,
                ja_tag,
                kb_per_sec,
                est_tflops,
                moe_tag,
            );
        }

        if next_step % cfg.save_every.max(1) == 0 || next_step == meta.total_steps {
            let latest = cfg.ckpt_dir.join("latest.galois02.ckpt");
            meta.rng_state = rng.state();
            save_full_bundle(&model, engram_opt.as_ref(), &latest, &meta)?;
        }

        if let Some(ref sdir) = cfg.studio_dir {
            let telem_every = if meta.total_steps <= 5000 {
                1
            } else {
                (meta.total_steps / 4000).clamp(5, 50)
            };
            if next_step == 1
                || val_bpb_opt.is_some()
                || next_step % telem_every == 0
                || next_step == meta.total_steps
            {
                let pt = TelemetryPoint {
                    step: next_step,
                    elapsed_s: t_run_start.elapsed().as_secs_f64(),
                    train_bpb: stats.bpb,
                    val_bpb: val_bpb_opt,
                    val_bpb_by_loop: val_loops_bpb,
                    lr,
                    grad_norm,
                    wsd_phase: phase_str.to_string(),
                    active_loops: r_loops,
                    kb_per_sec,
                    tflops: est_tflops,
                    bytes_per_char: stats.avg_b_per_char,
                    bytes_per_word: stats.avg_b_per_word,
                    bytes_per_macro: stats.avg_b_per_macro,
                    expert_util: stats.trunk.expert_util,
                    loop_rel_residuals: val_loop_res_opt
                        .unwrap_or_else(|| stats.trunk.loop_rel_residuals.clone()),
                    vram_used_mb: backend::vram_used_mb(),
                    sample_text,
                };
                let _ = ipc::append_telemetry(sdir, &pt);
                let _ = ipc::write_worker_status(
                    sdir,
                    &WorkerStatus {
                        state: "running".to_string(),
                        pid: std::process::id(),
                        preset: model.spec.name.to_string(),
                        unique_params: unique_p,
                        effective_params: step_bd.effective_total,
                        step: meta.step,
                        total_steps: meta.total_steps,
                        active_loops: meta.active_loops,
                        wsd_phase: phase_str.to_string(),
                        lr,
                        last_ckpt: cfg
                            .ckpt_dir
                            .join("latest.galois02.ckpt")
                            .display()
                            .to_string(),
                        message: format!(
                            "Step {}/{} ({:.1} KB/s | {:.1} MB seen)",
                            meta.step,
                            meta.total_steps,
                            kb_per_sec,
                            (meta.total_bytes_seen as f64) / (1024.0 * 1024.0),
                        ),
                    },
                );
            }
        }
    }

    if pending_exp_steps > 0 {
        let inv_m = 1.0f32 / (pending_exp_steps as f32);
        let flush_loads: Vec<Vec<f32>> = pending_exp_loads
            .iter()
            .map(|bl| bl.iter().map(|&v| v * inv_m).collect())
            .collect();
        chinchilla_break::flush_routed_experts_rc_muon(
            &mut model,
            pending_exp_steps,
            Some(&flush_loads),
            meta.base_lr * 0.02,
            cfg.weight_decay,
            cfg.grad_clip,
        );
        backend::sync();
    }
    let final_ckpt = cfg.ckpt_dir.join("latest.galois02.ckpt");
    meta.rng_state = rng.state();
    save_full_bundle(&model, engram_opt.as_ref(), &final_ckpt, &meta)?;
    ffi::moe_clear_cache();
    if let Some(ref sdir) = cfg.studio_dir {
        let _ = ipc::write_worker_status(
            sdir,
            &WorkerStatus {
                state: "completed".to_string(),
                pid: 0,
                preset: model.spec.name.to_string(),
                unique_params: unique_p,
                effective_params: model.breakdown(meta.active_loops).effective_total,
                step: meta.step,
                total_steps: meta.total_steps,
                active_loops: meta.active_loops,
                wsd_phase: meta.wsd_phase,
                lr: meta.base_lr,
                last_ckpt: final_ckpt.display().to_string(),
                message: "Completed target steps & released 100% GPU VRAM".to_string(),
            },
        );
    }
    println!(
        "[Galois-02] Training finished cleanly at step {} -> {}",
        meta.step,
        final_ckpt.display()
    );
    Ok(())
}
