#[allow(unused_imports)]
use super::*;

// =============================================================================
// 10. Subcommand 2: `pretrain` (Disk-Streamed Multi-Domain Pretraining)
// =============================================================================

#[cfg(unix)]
extern "C" {
    pub(crate) fn mmap(
        addr: *mut core::ffi::c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut core::ffi::c_void;
    pub(crate) fn munmap(addr: *mut core::ffi::c_void, len: usize) -> i32;
    pub(crate) fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
}

pub(crate) struct DiskStreamSource {
    #[cfg(unix)]
    pub(crate) ptr: *const u8,
    #[cfg(not(unix))]
    pub(crate) file: File,
    #[cfg(not(unix))]
    pub(crate) scratch: Vec<u8>,
    pub(crate) len: u64,
}

#[cfg(unix)]
impl Drop for DiskStreamSource {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                let _ = munmap(self.ptr as *mut core::ffi::c_void, self.len as usize);
            }
        }
    }
}

impl DiskStreamSource {
    pub(crate) fn open(path: &str) -> Option<Self> {
        let f = File::open(path).ok()?;
        let len = f.metadata().ok()?.len();
        if len < 8192 {
            return None;
        }
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            const PROT_READ: i32 = 1;
            const MAP_PRIVATE: i32 = 2;
            const MADV_RANDOM: i32 = 1;
            let raw = unsafe {
                mmap(
                    core::ptr::null_mut(),
                    len as usize,
                    PROT_READ,
                    MAP_PRIVATE,
                    f.as_raw_fd(),
                    0,
                )
            };
            if (raw as isize) == -1 || raw.is_null() {
                return None;
            }
            unsafe {
                let _ = madvise(raw, len as usize, MADV_RANDOM);
            }
            Some(Self {
                ptr: raw as *const u8,
                len,
            })
        }
        #[cfg(not(unix))]
        {
            Some(Self {
                file: f,
                scratch: Vec::new(),
                len,
            })
        }
    }

    pub(crate) fn sample_utf8_window(
        &mut self,
        seq_plus_1: usize,
        rng: &mut Rng,
        dst_x: &mut [usize],
        dst_y: &mut [usize],
    ) {
        let margin = (seq_plus_1 + 16) as u64;
        let max_off = self.len.saturating_sub(margin).max(1);
        let off = rng.next_u64() % max_off;

        #[cfg(unix)]
        let raw: &[u8] =
            unsafe { std::slice::from_raw_parts(self.ptr.add(off as usize), seq_plus_1 + 8) };
        #[cfg(not(unix))]
        let raw: &[u8] = {
            use std::io::{Seek, SeekFrom};
            self.scratch.resize(seq_plus_1 + 8, b' ');
            if self.file.seek(SeekFrom::Start(off)).is_ok() {
                let _ = self.file.read_exact(&mut self.scratch);
            }
            &self.scratch
        };

        // Advance past any leading UTF-8 continuation bytes (0x80..0xBF) so window starts cleanly on a character boundary!
        let mut st = 0usize;
        while st < 4 && (raw[st] & 0xC0) == 0x80 {
            st += 1;
        }
        for j in 0..seq_plus_1 {
            let b = raw[st + j];
            if j < seq_plus_1 - 1 {
                dst_x[j] = b as usize;
            }
            if j > 0 {
                dst_y[j - 1] = b as usize;
            }
        }
    }
}

pub(crate) fn load_ja_fallback() -> Vec<u8> {
    if let Ok(b) = fs::read("data/flagship/ja_train.utf8") {
        if b.len() > 32768 {
            return b;
        }
    }
    if let Ok(tok) = BpeTokenizer::load_from_json("data/tokenizer_ja.json") {
        if let Ok(raw) = fs::read("data/val_ja.bin") {
            let n_tok = raw.len() / 2;
            let mut ids = Vec::with_capacity(n_tok);
            for i in 0..(n_tok * 9 / 10) {
                ids.push(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]) as usize);
            }
            return tok.decode(&ids).into_bytes();
        }
    }
    "日本語のサンプルテキストです。トークナイザ不要の定数メモリ言語モデルを学習しています。\n"
        .repeat(1024)
        .into_bytes()
}

pub(crate) fn load_ja_val_fallback() -> Vec<u8> {
    if let Ok(b) = fs::read("data/flagship/ja_val.utf8") {
        if b.len() > 8192 {
            return b;
        }
    }
    if let Ok(tok) = BpeTokenizer::load_from_json("data/tokenizer_ja.json") {
        if let Ok(raw) = fs::read("data/val_ja.bin") {
            let n_tok = raw.len() / 2;
            let mut ids = Vec::with_capacity(n_tok / 10);
            for i in (n_tok * 9 / 10)..n_tok {
                ids.push(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]) as usize);
            }
            return tok.decode(&ids).into_bytes();
        }
    }
    "日本語の検証用テキストです。定数メモリでの精度を計測します。\n"
        .repeat(256)
        .into_bytes()
}

pub(crate) fn load_code_corpus(is_val: bool) -> Vec<u8> {
    let custom = if is_val {
        "data/flagship/code_val.utf8"
    } else {
        "data/flagship/code_train.utf8"
    };
    if let Ok(b) = fs::read(custom) {
        if b.len() > 8192 {
            return b;
        }
    }
    let mut s = String::new();
    if is_val {
        for p in ["src/bpe.rs", "src/hnet_arena.rs"] {
            if let Ok(t) = fs::read_to_string(p) {
                s.push_str(&t);
                s.push('\n');
            }
        }
    } else {
        for dir in ["src", "kernels"] {
            if let Ok(entries) = fs::read_dir(dir) {
                let mut paths: Vec<_> = entries.flatten().map(|e| e.path()).collect();
                paths.sort();
                for p in paths {
                    let fname = p.file_name().and_then(|x| x.to_str()).unwrap_or("");
                    if fname == "bpe.rs" || fname == "hnet_arena.rs" {
                        continue;
                    }
                    if (fname.ends_with(".rs") || fname.ends_with(".cu")) && p.is_file() {
                        if let Ok(t) = fs::read_to_string(&p) {
                            s.push_str(&t);
                            s.push('\n');
                        }
                    }
                }
            }
        }
    }
    s.into_bytes()
}

pub(crate) fn eval_domain_bpb(model: &FlagshipModel, buf: &[u8], n_wins: usize, seq: usize) -> f64 {
    if buf.len() <= seq + 8 {
        return 8.0;
    }
    let stride = (buf.len() - seq - 2) / n_wins.max(1);
    let mut tot_nats = 0.0f64;
    let mut tot_bytes = 0usize;
    for w in 0..n_wins {
        let mut st = w * stride;
        while st + seq + 2 < buf.len() && (buf[st] & 0xC0) == 0x80 {
            st += 1;
        }
        if st + seq + 1 >= buf.len() {
            break;
        }
        let x: Vec<usize> = buf[st..st + seq].iter().map(|&b| b as usize).collect();
        let y: Vec<usize> = buf[st + 1..st + 1 + seq]
            .iter()
            .map(|&b| b as usize)
            .collect();
        let (lg, _) = model.forward_logits(&x, 1, seq);
        let (ce, _) = backend::cross_entropy(&lg, &y, seq, VOCAB_PAD);
        tot_nats += (ce as f64) * (seq as f64);
        tot_bytes += seq;
    }
    (tot_nats / (tot_bytes.max(1) as f64)) / std::f64::consts::LN_2
}

pub fn generate_preview(
    model: &FlagshipModel,
    prompt: &str,
    max_bytes: usize,
    temp: f32,
    allow_eos: bool,
    seed: u64,
) -> (String, f64, f64) {
    let mut st = FlagshipStreamState::new(model);
    let mut rng = Rng::new(seed);
    let p_toks: Vec<usize> = prompt.as_bytes().iter().map(|&b| b as usize).collect();
    let init_lg = st.prefill(model, &p_toks);
    backend::sync();

    let t0 = Instant::now();
    let calls_before = st.trunk_calls;
    let steps_before = st.byte_steps;
    let (out_bytes, _) = st.generate_speculative(
        model,
        &init_lg,
        max_bytes,
        1,
        temp,
        0.90,
        1.06,
        allow_eos,
        false,
        false,
        &mut rng,
        |_| {},
    );
    backend::sync();
    let dt = t0.elapsed().as_secs_f64().max(1e-6);
    let gen_steps = (st.byte_steps - steps_before).max(1);
    let gen_calls = st.trunk_calls - calls_before;
    let skip_pct = 100.0 * (1.0 - (gen_calls as f64) / (gen_steps as f64));
    let bps = (out_bytes.len() as f64) / dt;
    (
        String::from_utf8_lossy(&out_bytes).into_owned(),
        bps,
        skip_pct,
    )
}

pub(crate) fn cosine_wsd_lr(frac: f64, max_lr: f32) -> f32 {
    if frac < 0.06 {
        return max_lr * ((frac / 0.06).max(0.05) as f32);
    }
    let p = (frac - 0.06) / 0.94;
    let min_lr = max_lr * 0.12;
    min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f64::consts::PI * p).cos() as f32)
}

pub fn run_pretrain(args: &[String]) {
    let mut tier = String::from("255m");
    let mut minutes = 45.0f64;
    let mut max_steps = 0usize;
    let mut batch = 0usize;
    let mut seq = 1024usize;
    let mut accum = 2usize;
    let mut explicit_accum = false;
    let mut core_tokens_opt: Option<usize> = None;
    let mut max_tiles_opt: Option<usize> = None;
    let mut lr = 0.0f32;
    let mut ckpt_dir = String::from("checkpoints_flagship/255m");
    let mut resume_path: Option<String> = None;
    let home_dir = std::env::var("HOME").unwrap_or_else(|_| String::from("."));
    let mut en_path = format!("{}/.hyph/data/train.bin", home_dir);
    let val_en_path = format!("{}/.hyph/data/val.bin", home_dir);
    let mut eval_every_s = 120.0f64;
    let mut use_rc_muon = false;
    let mut ref_bytes_opt: Option<usize> = None;
    let mut spin_swa_opt: Option<bool> = None;
    let mut mem_kind_opt: Option<u8> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--opt" if i + 1 < args.len() => {
                use_rc_muon = matches!(
                    args[i + 1].as_str(),
                    "rc-muon" | "rc_muon" | "rcmuon" | "rc"
                );
                i += 2;
            }
            "--rc-muon" => {
                use_rc_muon = true;
                i += 1;
            }
            "--galois1" | "--g1" => {
                spin_swa_opt = Some(true);
                mem_kind_opt = Some(1);
                i += 1;
            }
            "--galois1-kv" | "--g1-kv" => {
                spin_swa_opt = Some(true);
                mem_kind_opt = Some(2);
                i += 1;
            }
            "--spin-swa" => {
                spin_swa_opt = Some(true);
                i += 1;
            }
            "--mem-mode" if i + 1 < args.len() => {
                mem_kind_opt = Some(match args[i + 1].to_ascii_lowercase().as_str() {
                    "1" | "spin-mes-moe" | "spin_mes_moe" | "spin-moe" => 1,
                    "2" | "pure-spin-kv" | "pure_spin_kv" | "spin-kv" => 2,
                    _ => 0,
                });
                i += 2;
            }
            "--ref-bytes" if i + 1 < args.len() => {
                ref_bytes_opt = Some(args[i + 1].parse().unwrap_or(8192).max(256));
                i += 2;
            }
            "--tier" if i + 1 < args.len() => {
                tier = args[i + 1].clone();
                ckpt_dir = format!("checkpoints_flagship/{}", tier);
                i += 2;
            }
            "--minutes" if i + 1 < args.len() => {
                minutes = args[i + 1].parse().unwrap_or(45.0);
                i += 2;
            }
            "--steps" if i + 1 < args.len() => {
                max_steps = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--batch" if i + 1 < args.len() => {
                batch = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--seq" if i + 1 < args.len() => {
                seq = args[i + 1].parse().unwrap_or(1024);
                i += 2;
            }
            "--accum" if i + 1 < args.len() => {
                accum = args[i + 1].parse().unwrap_or(2).max(1);
                explicit_accum = true;
                i += 2;
            }
            "--core-tokens" if i + 1 < args.len() => {
                core_tokens_opt = Some(args[i + 1].parse().unwrap_or(0));
                i += 2;
            }
            "--max-tiles" if i + 1 < args.len() => {
                max_tiles_opt = Some(args[i + 1].parse().unwrap_or(12).max(1));
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                lr = args[i + 1].parse().unwrap_or(0.0);
                i += 2;
            }
            "--ckpt-dir" if i + 1 < args.len() => {
                ckpt_dir = args[i + 1].clone();
                i += 2;
            }
            "--resume" if i + 1 < args.len() => {
                resume_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--en-bin" if i + 1 < args.len() => {
                en_path = args[i + 1].clone();
                i += 2;
            }
            "--eval-every-s" if i + 1 < args.len() => {
                eval_every_s = args[i + 1].parse().unwrap_or(120.0);
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    let (model, start_step, init_best) = if let Some(ref rp) = resume_path {
        let (m, st, bpb) = FlagshipModel::load_weights(rp).expect("load resume checkpoint");
        println!(
            "  Resumed GALFLAG1 checkpoint `{}` at step {} (val_bpb={:.4})",
            rp, st, bpb
        );
        (m, st, if bpb > 0.0 { bpb } else { 99.0 })
    } else {
        let mut cfg = FlagshipConfig::from_tier(&tier);
        if spin_swa_opt.is_some() || mem_kind_opt.is_some() {
            let ss = spin_swa_opt.unwrap_or(cfg.spin_swa);
            let mk = mem_kind_opt.unwrap_or(cfg.mem_kind);
            cfg = cfg.with_galois1_isoparam(ss, mk);
        }
        (FlagshipModel::new(cfg, 42), 0, 99.0)
    };

    let (default_core_tokens, default_max_tiles) = if model.cfg.is_multiscale() {
        if model.cfg.d_trunk >= 1792 {
            (1280usize, 6usize)
        } else {
            (2560usize, 6usize)
        }
    } else if model.cfg.d_trunk >= 1536 {
        (2048usize, 4usize)
    } else {
        (3072usize, 4usize)
    };
    let core_tokens = match core_tokens_opt {
        Some(ct) => ct,
        None if explicit_accum => 0,
        None => default_core_tokens,
    };
    let max_tiles = max_tiles_opt.unwrap_or(default_max_tiles).max(accum);

    let is_large = model.cfg.d_trunk >= 1536;
    let use_ckpt = if args.iter().any(|a| a == "--no-grad-ckpt") {
        false
    } else if args.iter().any(|a| a == "--grad-ckpt") {
        true
    } else {
        is_large || (core_tokens > 0 && cfg!(feature = "cuda"))
    };
    if batch == 0 {
        batch = if model.cfg.d_trunk >= 1536 {
            if core_tokens > 0 && cfg!(feature = "cuda") {
                4
            } else {
                2
            }
        } else if core_tokens > 0 && cfg!(feature = "cuda") {
            8
        } else {
            4
        };
    }
    if lr <= 0.0 {
        lr = if model.cfg.d_trunk >= 2560 {
            2.2e-4
        } else if model.cfg.d_trunk >= 1792 {
            2.8e-4
        } else if model.cfg.d_trunk >= 1536 {
            3.2e-4
        } else {
            4.2e-4
        };
    }

    let n_params = model.num_params();
    let state_mib = model.cfg.constant_state_bytes() as f64 / (1024.0 * 1024.0);
    let mut tr = FlagshipTrainer::new(model, true, use_ckpt);
    tr.step = start_step;
    if use_rc_muon {
        let ref_b = ref_bytes_opt.unwrap_or(batch * seq);
        tr.enable_rc_muon(ref_b);
        println!("  [Optimizer] RC-Muon enabled (Rate- & Coherence-Aware Spectral Update, ref_step_bytes={} B)", ref_b);
    }

    let mut en_disk = DiskStreamSource::open(&en_path);
    let mut ja_disk = DiskStreamSource::open("data/flagship/ja_train.utf8");
    let mut cd_disk = DiskStreamSource::open("data/flagship/code_train.utf8");
    let ja_mem = if ja_disk.is_none() {
        load_ja_fallback()
    } else {
        Vec::new()
    };
    let cd_mem = if cd_disk.is_none() {
        load_code_corpus(false)
    } else {
        Vec::new()
    };

    let en_val = {
        let mut v = vec![0u8; 512 * 1024];
        if let Ok(mut f) = File::open(&val_en_path) {
            let n = f.read(&mut v).unwrap_or(0);
            v.truncate(n);
        }
        if v.len() < 16384 {
            v = "Constant-memory language modeling on raw UTF-8 bytes without BPE tokenization.\n"
                .repeat(512)
                .into_bytes();
        }
        v
    };
    let ja_val = load_ja_val_fallback();
    let cd_val = load_code_corpus(true);

    fs::create_dir_all(&ckpt_dir).expect("create ckpt_dir");
    let log_path = format!("{}/pretrain_log.jsonl", ckpt_dir);

    println!("==========================================================================================");
    println!(
        "  GALOIS FLAGSHIP PRETRAIN | Tier={} ({:.2}M params, O(1) State={:.2} MiB)",
        tr.model.cfg.tier_name.to_uppercase(),
        n_params as f64 / 1e6,
        state_mib
    );
    if core_tokens > 0 {
        println!(
            "  3-Phase Tiled Core Packing: Tile={}x{} | TargetCoreTokens={} (max_tiles={}) | LR={:.1e} | Budget={:.1} min (max_steps={})",
            batch, seq, core_tokens, max_tiles, lr, minutes, max_steps
        );
    } else {
        println!(
            "  3-Phase Tiled Core Packing: Tile={}x{} x Tiles={} ({} B/step) | LR={:.1e} | Budget={:.1} min (max_steps={})",
            batch, seq, accum, batch * seq * accum, lr, minutes, max_steps
        );
    }
    println!(
        "  Streams: EN={} ({:.1} MB) | JA={} | Code={} -> CkptDir={}",
        en_path,
        en_disk.as_ref().map(|d| d.len as f64 / 1e6).unwrap_or(0.0),
        ja_disk
            .as_ref()
            .map(|d| format!("disk {:.1} MB", d.len as f64 / 1e6))
            .unwrap_or_else(|| format!("mem {:.2} MB", ja_mem.len() as f64 / 1e6)),
        cd_disk
            .as_ref()
            .map(|d| format!("disk {:.1} MB", d.len as f64 / 1e6))
            .unwrap_or_else(|| format!("mem {:.2} MB", cd_mem.len() as f64 / 1e6)),
        ckpt_dir
    );
    println!("==========================================================================================");
    let _ = io::stdout().flush();

    let total_secs = minutes * 60.0;
    let mut rng = Rng::new(20261213 + start_step as u64);
    let tile_rows = batch * seq;
    let mut x_all = vec![0usize; max_tiles * tile_rows];
    let mut y_all = vec![0usize; max_tiles * tile_rows];
    let mut ema_core_bytes = if tr.model.cfg.is_multiscale() {
        if start_step < 30 {
            7.5f32
        } else {
            15.0f32
        }
    } else if start_step < 30 {
        2.2f32
    } else {
        4.0f32
    };
    let mut locked_tiles = 0usize;

    let t_start = Instant::now();
    let mut last_eval_t = 0.0f64;
    let mut last_print_t = 0.0f64;
    let mut best_bpb = init_best;
    let mut bytes_processed = 0u64;
    let mut ema_bpb = 0.0f64;

    loop {
        let elapsed = t_start.elapsed().as_secs_f64();
        if (max_steps == 0 && elapsed >= total_secs)
            || (max_steps > 0 && tr.step >= start_step + max_steps)
        {
            break;
        }
        let frac = if max_steps > 0 {
            ((tr.step - start_step) as f64 / (max_steps as f64)).clamp(0.0, 1.0)
        } else {
            (elapsed / total_secs).clamp(0.0, 1.0)
        };
        tr.toll_warmup_frac = frac as f32;
        let cur_lr = cosine_wsd_lr(frac, lr);

        let n_tiles = if core_tokens > 0 && cfg!(feature = "cuda") {
            let est_core_per_tile = ((tile_rows as f32) / ema_core_bytes.max(1.0)).max(1.0);
            let raw_t = (((core_tokens as f32) / est_core_per_tile).round() as usize)
                .clamp(accum.max(1), max_tiles);
            if locked_tiles == 0 {
                locked_tiles = raw_t;
            } else {
                let cur_est = (locked_tiles as f32) * est_core_per_tile;
                let lo = (core_tokens as f32) * 0.80;
                let hi = (core_tokens as f32) * 1.25;
                if cur_est < lo || cur_est > hi {
                    locked_tiles = raw_t;
                }
            }
            locked_tiles
        } else {
            accum.max(1)
        };
        let n_seqs = n_tiles * batch;
        let step_rows = n_tiles * tile_rows;

        tr.zero_grad();
        backend::fast_loss_reset();
        for g_bi in 0..n_seqs {
            let pick = (rng.next_u64() % 100) as usize;
            let dst_x = &mut x_all[g_bi * seq..(g_bi + 1) * seq];
            let dst_y = &mut y_all[g_bi * seq..(g_bi + 1) * seq];
            if pick < 40 {
                if let Some(ref mut d) = en_disk {
                    d.sample_utf8_window(seq + 1, &mut rng, dst_x, dst_y);
                } else {
                    sample_mem_window(&en_val, seq, &mut rng, dst_x, dst_y);
                }
            } else if pick < 75 {
                if let Some(ref mut d) = ja_disk {
                    d.sample_utf8_window(seq + 1, &mut rng, dst_x, dst_y);
                } else {
                    sample_mem_window(&ja_mem, seq, &mut rng, dst_x, dst_y);
                }
            } else if let Some(ref mut d) = cd_disk {
                d.sample_utf8_window(seq + 1, &mut rng, dst_x, dst_y);
            } else {
                sample_mem_window(&cd_mem, seq, &mut rng, dst_x, dst_y);
            }
        }
        let step_loss = tr.forward_backward_tiled_core(
            &x_all[..step_rows],
            &y_all[..step_rows],
            n_tiles,
            batch,
            seq,
            1.0,
            true,
            true,
        );
        bytes_processed += step_rows as u64;
        let obs_cb = if tr.model.cfg.is_multiscale() {
            tr.last_c2_bytes
        } else {
            tr.last_c1_bytes
        };
        let alpha_cb = if tr.step < start_step + 40 {
            0.35
        } else {
            0.15
        };
        ema_core_bytes = (1.0 - alpha_cb) * ema_core_bytes + alpha_cb * obs_cb.clamp(1.5, 48.0);

        let should_print = (t_start.elapsed().as_secs_f64() - last_print_t >= 15.0)
            || (tr.step == start_step)
            || (max_steps > 0 && tr.step + 1 >= start_step + max_steps);
        let gnorm = tr.step_opt_ex(cur_lr, 0.05, 1.0, 1.0, should_print);

        let now_s = t_start.elapsed().as_secs_f64();
        if should_print {
            let cur_loss = if cfg!(feature = "cuda") {
                backend::fast_loss_read()
            } else {
                step_loss
            };
            let train_bpb = (cur_loss as f64) / std::f64::consts::LN_2;
            ema_bpb = if ema_bpb == 0.0 {
                train_bpb
            } else {
                0.85 * ema_bpb + 0.15 * train_bpb
            };
            backend::sync();
            let kb_s = (bytes_processed as f64 / 1024.0) / now_s.max(1e-6);
            let gates = tr.model.avg_expert_gates();
            let chunk_str = if tr.model.cfg.is_multiscale() {
                format!(
                    "c1={:.2}B c2={:.2}B ({}t M2={})",
                    tr.last_c1_bytes, tr.last_c2_bytes, n_tiles, tr.last_core_tokens
                )
            } else {
                format!(
                    "chunk={:.2}B ({}t M1={})",
                    tr.last_c1_bytes, n_tiles, tr.last_core_tokens
                )
            };
            let rc_str = if tr.rc_muon {
                let (rm, rsnr, rcos) = tr.last_rc_telem;
                format!(" | RC=[x{:.2} snr={:.2} cos={:+.2}]", rm, rsnr, rcos)
            } else {
                String::new()
            };
            println!(
                "  [step {:>5} | {:>5.1}m | {:>6.1} MB | {:>5.1} KB/s] train_bpb={:.4} (ema={:.4}) | lr={:.2e} gn={:.2} | {} | MoE=[KV {:.0}/{:.0}% TPR {:.0}/{:.0}%]{}",
                tr.step, now_s / 60.0, bytes_processed as f64 / 1e6, kb_s,
                train_bpb, ema_bpb, cur_lr, gnorm, chunk_str,
                gates[0] * 100.0, gates[1] * 100.0, gates[2] * 100.0, gates[3] * 100.0, rc_str
            );
            let _ = io::stdout().flush();
            last_print_t = now_s;
        }

        if now_s - last_eval_t >= eval_every_s {
            tr.sync_gpu_routers();
            backend::sync();
            let bpb_en = eval_domain_bpb(&tr.model, &en_val, 6, 1024);
            let bpb_ja = eval_domain_bpb(&tr.model, &ja_val, 6, 1024);
            let bpb_cd = eval_domain_bpb(&tr.model, &cd_val, 4, 1024);
            let bpb_all = 0.40 * bpb_en + 0.35 * bpb_ja + 0.25 * bpb_cd;

            let latest_p = format!("{}/latest.galois", ckpt_dir);
            tr.model
                .save_weights(&latest_p, tr.step, bpb_all)
                .expect("save latest.galois");
            let mut tag = "";
            if bpb_all < best_bpb {
                best_bpb = bpb_all;
                let best_p = format!("{}/best.galois", ckpt_dir);
                tr.model
                    .save_weights(&best_p, tr.step, bpb_all)
                    .expect("save best.galois");
                tag = " *BEST*";
            }

            let (samp_ja, bps, skip_pct) = generate_preview(
                &tr.model,
                "言語モデルのメモリ効率において、",
                140,
                0.8,
                false,
                777 + tr.step as u64,
            );
            println!(
                "  >>> [EVAL step {} @ {:.1}m] Val BPB={:.4} (EN={:.4} JA={:.4} Code={:.4}){} | Stream {:.0} B/s ({:.1}% skip)\n      Sample: {}",
                tr.step, now_s / 60.0, bpb_all, bpb_en, bpb_ja, bpb_cd, tag,
                bps, skip_pct, samp_ja.replace('\n', "⏎")
            );
            let _ = io::stdout().flush();

            if let Ok(mut lf) = OpenOptions::new().create(true).append(true).open(&log_path) {
                let gates = tr.model.avg_expert_gates();
                let _ = writeln!(
                    lf,
                    "{{\"step\":{},\"elapsed_s\":{:.1},\"mb_seen\":{:.2},\"train_ema_bpb\":{:.5},\"val_all\":{:.5},\"val_en\":{:.5},\"val_ja\":{:.5},\"val_code\":{:.5},\"chunk_b\":{:.3},\"gates\":[{:.4},{:.4},{:.4},{:.4}]}}",
                    tr.step, now_s, bytes_processed as f64 / 1e6, ema_bpb, bpb_all, bpb_en, bpb_ja, bpb_cd,
                    tr.last_c1_bytes, gates[0], gates[1], gates[2], gates[3]
                );
            }
            last_eval_t = now_s;
        }
    }

    tr.sync_gpu_routers();
    backend::sync();
    let bpb_en = eval_domain_bpb(&tr.model, &en_val, 8, 1024);
    let bpb_ja = eval_domain_bpb(&tr.model, &ja_val, 8, 1024);
    let bpb_cd = eval_domain_bpb(&tr.model, &cd_val, 6, 1024);
    let bpb_all = 0.40 * bpb_en + 0.35 * bpb_ja + 0.25 * bpb_cd;
    let latest_p = format!("{}/latest.galois", ckpt_dir);
    tr.model
        .save_weights(&latest_p, tr.step, bpb_all)
        .expect("save final latest.galois");
    if bpb_all <= best_bpb {
        let best_p = format!("{}/best.galois", ckpt_dir);
        tr.model
            .save_weights(&best_p, tr.step, bpb_all)
            .expect("save final best.galois");
    }
    println!(
        "  [PRETRAIN COMPLETE] step={} | Final Val BPB={:.4} (EN={:.4} JA={:.4} Code={:.4}) -> saved `{}`",
        tr.step, bpb_all, bpb_en, bpb_ja, bpb_cd, latest_p
    );
}

pub(crate) fn sample_mem_window(
    src: &[u8],
    seq: usize,
    rng: &mut Rng,
    dst_x: &mut [usize],
    dst_y: &mut [usize],
) {
    let max_off = src.len().saturating_sub(seq + 8).max(1);
    let mut off = (rng.next_u64() as usize) % max_off;
    while off + seq + 2 < src.len() && (src[off] & 0xC0) == 0x80 {
        off += 1;
    }
    for j in 0..seq {
        dst_x[j] = src[(off + j) % src.len()] as usize;
        dst_y[j] = src[(off + j + 1) % src.len()] as usize;
    }
}

// =============================================================================
// 11. Subcommand 3: `sft` (Stage-2 Conversational & Code Assistant SFT w/ EOS=256)
// =============================================================================
//
// Binary SFT Record Format (`data/flagship/chat_sft.bin`):
//   Repeated records of `[u32 prompt_len_le][u32 resp_len_le][prompt UTF-8 bytes][resp UTF-8 bytes]`
//   Formatted into causal sequences:
//     `<|user|>\n{prompt}\n<|assistant|>\n{resp}` + `EOS_TOKEN (256)`
//   Loss is masked strictly onto `{resp}` bytes + `EOS_TOKEN (256)`!

pub(crate) struct SftTurn {
    pub(crate) prompt: Vec<u8>,
    pub(crate) response: Vec<u8>,
}

pub(crate) fn load_sft_turns(path: &str) -> Vec<SftTurn> {
    let mut turns = Vec::new();
    if let Ok(raw) = fs::read(path) {
        let mut pos = 0usize;
        while pos + 8 <= raw.len() {
            let plen =
                u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
            let rlen = u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]])
                as usize;
            pos += 8;
            if pos + plen + rlen > raw.len() {
                break;
            }
            if plen > 0 && rlen > 0 {
                turns.push(SftTurn {
                    prompt: raw[pos..pos + plen].to_vec(),
                    response: raw[pos + plen..pos + plen + rlen].to_vec(),
                });
            }
            pos += plen + rlen;
        }
    }
    if turns.is_empty() {
        panic!(
            "SFT dataset file `{}` not found or empty; run `cargo run --release --features tools -- data flagship` first.",
            path
        );
    }
    turns
}

pub(crate) fn pack_sft_batch(
    turns: &[SftTurn],
    batch: usize,
    seq: usize,
    rng: &mut Rng,
) -> (Vec<usize>, Vec<usize>, Vec<i32>, Vec<usize>) {
    let mut x_b = vec![b'\n' as usize; batch * seq];
    let mut y_b = vec![b'\n' as usize; batch * seq];
    let mut scored_rows: Vec<i32> = Vec::with_capacity(batch * seq / 2);
    let mut scored_tgts: Vec<usize> = Vec::with_capacity(batch * seq / 2);

    for bi in 0..batch {
        let base = bi * seq;
        let mut cur = 0usize;
        let mut attempts = 0usize;
        while cur + 64 < seq && attempts < 8 {
            attempts += 1;
            let turn = &turns[(rng.next_u64() as usize) % turns.len()];
            let mut prefix = Vec::with_capacity(32 + turn.prompt.len());
            prefix.extend_from_slice(b"<|user|>\n");
            prefix.extend_from_slice(&turn.prompt);
            prefix.extend_from_slice(b"\n<|assistant|>\n");

            let total_need = prefix.len() + turn.response.len() + 2; // + EOS + trailing \n
            if cur > 0 && cur + total_need > seq {
                break;
            }
            if prefix.len() + 16 >= seq {
                continue;
            }

            // Write prefix bytes (unscored inputs)
            for &b in &prefix {
                if cur >= seq {
                    break;
                }
                x_b[base + cur] = b as usize;
                cur += 1;
            }
            // Write assistant response bytes: prediction happens at `pos - 1 -> resp[k]`,
            // and final byte of response predicts `EOS_TOKEN (256)`!
            let max_resp = (seq.saturating_sub(cur + 1)).min(turn.response.len());
            let truncated = max_resp < turn.response.len();
            for k in 0..max_resp {
                let tok = turn.response[k] as usize;
                // Position `cur - 1` predicts `tok`!
                let pred_row = base + cur - 1;
                y_b[pred_row] = tok;
                scored_rows.push(pred_row as i32);
                scored_tgts.push(tok);

                x_b[base + cur] = tok;
                cur += 1;
            }
            if !truncated && cur <= seq {
                let eos_pred_row = base + cur - 1;
                y_b[eos_pred_row] = EOS_TOKEN;
                scored_rows.push(eos_pred_row as i32);
                scored_tgts.push(EOS_TOKEN);
                if cur < seq {
                    x_b[base + cur] = b'\n' as usize;
                    cur += 1;
                }
            }
        }
        // Fill unweighted dense targets for Aux byte head continuity
        for t in 0..(seq - 1) {
            if y_b[base + t] == b'\n' as usize {
                let nx = x_b[base + t + 1];
                y_b[base + t] = if nx < 256 { nx } else { b'\n' as usize };
            }
        }
    }

    if scored_rows.is_empty() {
        scored_rows.push(0);
        scored_tgts.push(y_b[0]);
    }
    (x_b, y_b, scored_rows, scored_tgts)
}

pub fn run_sft(args: &[String]) {
    let mut from_ckpt = String::from("checkpoints_flagship/255m/best.galois");
    let mut out_ckpt = String::from("checkpoints_flagship/255m/chat.galois");
    let mut sft_bin = String::from("data/flagship/chat_sft_train.bin");
    let mut minutes = 20.0f64;
    let mut max_steps = 0usize;
    let mut batch = 0usize;
    let mut seq = 1024usize;
    let mut accum = 2usize;
    let mut lr = 1.5e-4f32;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--from" if i + 1 < args.len() => {
                from_ckpt = args[i + 1].clone();
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_ckpt = args[i + 1].clone();
                i += 2;
            }
            "--data" if i + 1 < args.len() => {
                sft_bin = args[i + 1].clone();
                i += 2;
            }
            "--minutes" if i + 1 < args.len() => {
                minutes = args[i + 1].parse().unwrap_or(20.0);
                i += 2;
            }
            "--steps" if i + 1 < args.len() => {
                max_steps = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--batch" if i + 1 < args.len() => {
                batch = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--seq" if i + 1 < args.len() => {
                seq = args[i + 1].parse().unwrap_or(1024);
                i += 2;
            }
            "--accum" if i + 1 < args.len() => {
                accum = args[i + 1].parse().unwrap_or(2).max(1);
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                lr = args[i + 1].parse().unwrap_or(1.5e-4);
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    let (model, pre_step, pre_bpb) =
        FlagshipModel::load_weights(&from_ckpt).expect("load --from pretrained checkpoint");
    if batch == 0 {
        batch = if model.cfg.d_trunk >= 1536 { 2 } else { 4 };
    }
    let turns = load_sft_turns(&sft_bin);
    println!("==========================================================================================");
    println!(
        "  GALOIS STAGE-2 CHAT SFT | From `{}` (step {}, pre_bpb={:.4}) -> `{}`",
        from_ckpt, pre_step, pre_bpb, out_ckpt
    );
    println!(
        "  Loaded {} conversational/code SFT turns | Batch={}x{}x{} | LR={:.1e} | Budget={:.1}m",
        turns.len(),
        batch,
        seq,
        accum,
        lr,
        minutes
    );
    println!("==========================================================================================");

    let mut tr = FlagshipTrainer::new(model, true, true);
    let mut rng = Rng::new(9192026);
    let inv_acc = 1.0 / (accum as f32);
    let total_secs = minutes * 60.0;
    let t0 = Instant::now();
    let mut last_print = 0.0f64;
    let mut last_save = 0.0f64;
    let mut ema_loss = 0.0f64;

    loop {
        let el = t0.elapsed().as_secs_f64();
        if (max_steps == 0 && el >= total_secs) || (max_steps > 0 && tr.step >= max_steps) {
            break;
        }
        let frac = if max_steps > 0 {
            (tr.step as f64 / max_steps as f64).clamp(0.0, 1.0)
        } else {
            (el / total_secs).clamp(0.0, 1.0)
        };
        let cur_lr = cosine_wsd_lr(frac, lr);

        tr.zero_grad();
        backend::loss_reset();
        let mut st_loss = 0.0f32;
        for ac in 0..accum {
            let (xb, yb, s_rows, s_tgts) = pack_sft_batch(&turns, batch, seq, &mut rng);
            st_loss += tr.forward_backward_accum_ex(
                &xb,
                &yb,
                Some((&s_rows, &s_tgts)),
                batch,
                seq,
                inv_acc,
                ac + 1 == accum,
                true,
            );
        }
        let should_print = (t0.elapsed().as_secs_f64() - last_print >= 15.0)
            || (tr.step == 0)
            || (max_steps > 0 && tr.step + 1 >= max_steps);
        let gn = tr.step_opt_ex(cur_lr, 0.03, 1.0, 1.0, should_print);

        let now = t0.elapsed().as_secs_f64();
        if should_print {
            let cur_loss = if cfg!(feature = "cuda") {
                backend::loss_read()
            } else {
                st_loss
            };
            let bpb = (cur_loss as f64) / std::f64::consts::LN_2;
            ema_loss = if ema_loss == 0.0 {
                bpb
            } else {
                0.85 * ema_loss + 0.15 * bpb
            };
            backend::sync();
            println!(
                "  [SFT step {:>4} | {:>4.1}m] resp_bpb={:.4} (ema={:.4}) | lr={:.2e} gn={:.2}",
                tr.step,
                now / 60.0,
                bpb,
                ema_loss,
                cur_lr,
                gn
            );
            let _ = io::stdout().flush();
            last_print = now;
        }
        if now - last_save >= 120.0 {
            tr.sync_gpu_routers();
            backend::sync();
            tr.model
                .save_weights(&out_ckpt, pre_step + tr.step, ema_loss)
                .expect("save chat.galois");
            let test_p =
                "<|user|>\nRustでベクタの合計を求める短い関数を書いてください。\n<|assistant|>\n";
            let (ans, bps, skip_p) =
                generate_preview(&tr.model, test_p, 220, 0.65, true, 1234 + tr.step as u64);
            println!(
                "  >>> [SFT SAMPLE @ {:.1}m | {:.0} B/s, {:.1}% skip]: {}",
                now / 60.0,
                bps,
                skip_p,
                ans.replace('\n', "⏎")
            );
            let _ = io::stdout().flush();
            last_save = now;
        }
    }

    tr.sync_gpu_routers();
    backend::sync();
    tr.model
        .save_weights(&out_ckpt, pre_step + tr.step, ema_loss)
        .expect("save final chat.galois");
    println!(
        "  [SFT COMPLETE] Saved conversational O(1) model -> `{}`",
        out_ckpt
    );
}
