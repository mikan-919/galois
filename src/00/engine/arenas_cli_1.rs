#[allow(unused_imports)]
use super::*;

pub fn run_rc_muon_arena(args: &[String]) {
    let mut tier = String::from("2stage_tiny");
    let mut total_tiles = 400usize; // 400 tiles * 8192 B = 3.28 MB exact Iso-Byte stream
    let mut batch = 8usize;
    let mut seq = 1024usize;
    let mut base_lr = 4.2e-4f32;
    let mut wall_secs = 20.0f64;
    let mut audit = false;
    let mut rev3_audit = false;
    let mut rev7_clean = false;
    let mut rev8_5seed = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--tier" if i + 1 < args.len() => {
                tier = args[i + 1].clone();
                i += 2;
            }
            "--tiles" if i + 1 < args.len() => {
                total_tiles = (args[i + 1].parse().unwrap_or(400) / 4 * 4).max(16);
                i += 2;
            }
            "--batch" if i + 1 < args.len() => {
                batch = args[i + 1].parse().unwrap_or(8).max(1);
                i += 2;
            }
            "--seq" if i + 1 < args.len() => {
                seq = args[i + 1].parse().unwrap_or(1024).max(64);
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                base_lr = args[i + 1].parse().unwrap_or(4.2e-4);
                i += 2;
            }
            "--wall-secs" if i + 1 < args.len() => {
                wall_secs = args[i + 1].parse().unwrap_or(20.0);
                i += 2;
            }
            "--audit" => {
                audit = true;
                i += 1;
            }
            "--rev3-audit" => {
                rev3_audit = true;
                i += 1;
            }
            "--rev7-clean" => {
                rev3_audit = true;
                rev7_clean = true;
                i += 1;
            }
            "--rev8-5seed" => {
                rev8_5seed = true;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    let home_dir = std::env::var("HOME").unwrap_or_else(|_| String::from("."));
    let rc_dir = std::env::var("GALOIS_RC_CORPUS_DIR").ok();
    let en_path = rc_dir
        .as_ref()
        .map(|d| format!("{}/en_train.utf8", d))
        .filter(|p| std::path::Path::new(p).exists())
        .unwrap_or_else(|| format!("{}/.hyph/data/train.bin", home_dir));
    let val_en_path = rc_dir
        .as_ref()
        .map(|d| format!("{}/en_val.utf8", d))
        .filter(|p| std::path::Path::new(p).exists())
        .unwrap_or_else(|| format!("{}/.hyph/data/val.bin", home_dir));
    let ja_tr_path = rc_dir
        .as_ref()
        .map(|d| format!("{}/ja_train.utf8", d))
        .filter(|p| std::path::Path::new(p).exists())
        .unwrap_or_else(|| String::from("data/flagship/ja_train.utf8"));
    let cd_tr_path = rc_dir
        .as_ref()
        .map(|d| format!("{}/code_train.utf8", d))
        .filter(|p| std::path::Path::new(p).exists())
        .unwrap_or_else(|| String::from("data/flagship/code_train.utf8"));
    let mut en_disk = DiskStreamSource::open(&en_path);
    let mut ja_disk = DiskStreamSource::open(&ja_tr_path);
    let mut cd_disk = DiskStreamSource::open(&cd_tr_path);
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
    let ja_val = rc_dir
        .as_ref()
        .and_then(|d| fs::read(format!("{}/ja_val.utf8", d)).ok())
        .filter(|v| v.len() >= 16384)
        .unwrap_or_else(load_ja_val_fallback);
    let cd_val = rc_dir
        .as_ref()
        .and_then(|d| fs::read(format!("{}/code_val.utf8", d)).ok())
        .filter(|v| v.len() >= 16384)
        .unwrap_or_else(|| load_code_corpus(true));
    let (n_win_prose, n_win_code) = if rc_dir.is_some() {
        (16usize, 64usize)
    } else {
        (6usize, 4usize)
    };

    let cfg = FlagshipConfig::from_tier(&tier);
    let m0 = FlagshipModel::new(cfg.clone(), 42);
    let n_params = m0.num_params();
    drop(m0);
    let tile_rows = batch * seq;
    let total_bytes = total_tiles * tile_rows;

    println!("==========================================================================================");
    println!(
        "  RC-MUON VERIFICATION & A/B ARENA | Tier={} ({:.2}M params, Multiscale={})",
        cfg.tier_name,
        n_params as f64 / 1e6,
        cfg.is_multiscale()
    );
    println!(
        "  Tile={}x{} ({} B) | Iso-Byte Stream={} tiles ({:.2} MB) | Base LR={:.2e} | WallClk={:.0}s",
        batch, seq, tile_rows, total_tiles, total_bytes as f64 / 1e6, base_lr, wall_secs
    );
    println!("==========================================================================================");

    if rev8_5seed {
        fn mean_sd_f64(v: &[f64]) -> (f64, f64) {
            let n = v.len();
            if n == 0 {
                return (0.0, 0.0);
            }
            let m = v.iter().sum::<f64>() / (n as f64);
            if n < 2 {
                return (m, 0.0);
            }
            let var = v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / ((n - 1) as f64);
            (m, var.sqrt())
        }
        fn paired_t4(ref_v: &[f64], row_v: &[f64]) -> (f64, f64, f64, f64, f64, usize) {
            let n = ref_v.len().min(row_v.len());
            let d: Vec<f64> = (0..n).map(|i| ref_v[i] - row_v[i]).collect();
            let (m, sd) = mean_sd_f64(&d);
            let se = sd / (n as f64).sqrt();
            let t = if se > 1e-15 { m / se } else { 0.0 };
            let tc = 2.7764451; // df = 4, two-sided 95%
            let wins = d.iter().filter(|&&x| x < 0.0).count();
            (m, sd, t, m - tc * se, m + tc * se, wins)
        }

        // (name, use_rc, rc_mode, lr_mult) — 6 main rows across 5 paired seeds
        let g2_rows: &[(&str, bool, i32, f32)] = &[
            ("4T NorMuon 2.00x (=Sqrt) + H-Net App.C", false, 0, 2.0),
            ("4T NorMuon 3.00x (Oracle) + H-Net AppC", false, 0, 3.0),
            ("4T Token-Sum + Sqrt (rc=10) + H-Net C ", true, 10, 1.0),
            ("4T Data-Clock Only (rc=7) + H-Net C   ", true, 7, 1.0),
            ("4T Canonical RC-Muon (rc=8) + H-Net C ", true, 8, 1.0),
            ("4T RC-Muon + Persistence (rc=5)+HNet C", true, 5, 1.0),
        ];
        // (name, use_rc, rc_mode, lr_mult, dyn_k: 0=static, 1=sqrt, 2=linear) — 6 main rows across 5 paired seeds
        let g3_rows: &[(&str, bool, i32, f32, i32)] = &[
            ("20s NorMuon Static 2.00x + H-Net App.C", false, 0, 2.0, 0),
            ("20s NorMuon Dynamic Sqrt + H-Net App.C", false, 0, 1.0, 1),
            ("20s NorMuon Dynamic Lin  + H-Net App.C", false, 0, 1.0, 2),
            ("20s Token-Sum + Sqrt(10) + H-Net App.C", true, 10, 1.0, 0),
            ("20s Canonical RC-Muon(8) + H-Net App.C", true, 8, 1.0, 0),
            ("20s RC-Muon + Persist(5) + H-Net App.C", true, 5, 1.0, 0),
        ];

        let mut g2_all = vec![Vec::new(); g2_rows.len()];
        let mut g2_pr = vec![Vec::new(); g2_rows.len()];
        let mut g2_en = vec![Vec::new(); g2_rows.len()];
        let mut g2_ja = vec![Vec::new(); g2_rows.len()];
        let mut g2_cd = vec![Vec::new(); g2_rows.len()];
        let mut g2_kbs = vec![Vec::new(); g2_rows.len()];

        let mut g3_all = vec![Vec::new(); g3_rows.len()];
        let mut g3_pr = vec![Vec::new(); g3_rows.len()];
        let mut g3_en = vec![Vec::new(); g3_rows.len()];
        let mut g3_ja = vec![Vec::new(); g3_rows.len()];
        let mut g3_cd = vec![Vec::new(); g3_rows.len()];
        let mut g3_kbs = vec![Vec::new(); g3_rows.len()];

        let win_bounds: [(usize, usize, &str); 6] = [
            (0, 5, "Steps  1..5  "),
            (5, 15, "Steps  6..15 "),
            (15, 30, "Steps 16..30 "),
            (30, 50, "Steps 31..50 "),
            (50, 75, "Steps 51..75 "),
            (75, 100, "Steps 76..100"),
        ];
        let mut ts_4t = [[[0.0f64; 6]; 4]; 6];
        let mut ts_dyn = [[[0.0f64; 6]; 4]; 4];
        let dyn_bounds: [(usize, usize, &str); 4] = [
            (0, 15, "DynCore Steps  1..15 "),
            (15, 40, "DynCore Steps 16..40 "),
            (40, 80, "DynCore Steps 41..80 "),
            (80, 120, "DynCore Steps 81..120"),
        ];

        for s_idx in 0..5usize {
            let init_seed = 42u64 + (s_idx as u64);
            let stream_seed = 20261214u64 + (s_idx as u64);
            let g3_seed = 77777u64 + (s_idx as u64) * 1009;

            let mut rng_s = Rng::new(stream_seed);
            let mut sx = vec![0usize; total_bytes];
            let mut sy = vec![0usize; total_bytes];
            for g_bi in 0..(total_tiles * batch) {
                let pick = (rng_s.next_u64() % 100) as usize;
                let dx = &mut sx[g_bi * seq..(g_bi + 1) * seq];
                let dy = &mut sy[g_bi * seq..(g_bi + 1) * seq];
                if pick < 40 {
                    if let Some(ref mut d) = en_disk {
                        d.sample_utf8_window(seq + 1, &mut rng_s, dx, dy);
                    } else {
                        sample_mem_window(&en_val, seq, &mut rng_s, dx, dy);
                    }
                } else if pick < 75 {
                    if let Some(ref mut d) = ja_disk {
                        d.sample_utf8_window(seq + 1, &mut rng_s, dx, dy);
                    } else {
                        sample_mem_window(&ja_mem, seq, &mut rng_s, dx, dy);
                    }
                } else if let Some(ref mut d) = cd_disk {
                    d.sample_utf8_window(seq + 1, &mut rng_s, dx, dy);
                } else {
                    sample_mem_window(&cd_mem, seq, &mut rng_s, dx, dy);
                }
            }

            println!("\n  ==================== [SUITE 4 SEED {}/5 (init={}, stream={})] ====================", s_idx + 1, init_seed, stream_seed);
            let _ = io::stdout().flush();

            // Gate 2: 4-Tile Packed (100 steps)
            let n_tiles_4t = 4usize;
            let n_steps_4t = total_tiles / n_tiles_4t;
            let step_bytes_4t = n_tiles_4t * tile_rows;
            for (ri, &(rname, use_rc, rc_m, lr_m)) in g2_rows.iter().enumerate() {
                backend::clear_pool();
                let mut tr =
                    FlagshipTrainer::new(FlagshipModel::new(cfg.clone(), init_seed), true, true);
                if use_rc {
                    tr.enable_rc_muon_ex(tile_rows, rc_m, 2);
                } else {
                    tr.stage_mod_kind = 2;
                }
                let log_ts = use_rc && rc_m == 5;
                backend::sync();
                let t0 = Instant::now();
                for st in 0..n_steps_4t {
                    let frac = (st as f64) / (n_steps_4t.max(1) as f64);
                    tr.toll_warmup_frac = frac as f32;
                    let cur_lr = cosine_wsd_lr(frac, base_lr * lr_m);
                    let off = st * step_bytes_4t;
                    tr.zero_grad();
                    backend::fast_loss_reset();
                    let _ = tr.forward_backward_tiled_core(
                        &sx[off..off + step_bytes_4t],
                        &sy[off..off + step_bytes_4t],
                        n_tiles_4t,
                        batch,
                        seq,
                        1.0,
                        true,
                        true,
                    );
                    let _ = tr.step_opt_ex(cur_lr, 0.05, 1.0, 1.0, log_ts);
                    if log_ts {
                        for (wi, &(lo, hi, _)) in win_bounds.iter().enumerate() {
                            if st >= lo && st < hi {
                                for k in 0..3 {
                                    let (m_k, c_k, a_k) = tr.last_stage_rc_telem[k];
                                    ts_4t[wi][k][0] += m_k as f64;
                                    ts_4t[wi][k][1] += c_k as f64;
                                    ts_4t[wi][k][2] += a_k as f64;
                                    ts_4t[wi][k][3] += tr.last_c1_bytes as f64;
                                    ts_4t[wi][k][4] += tr.last_c2_bytes as f64;
                                    ts_4t[wi][k][5] += 1.0;
                                }
                                let (mo, co, ao) = tr.last_rc_telem;
                                ts_4t[wi][3][0] += mo as f64;
                                ts_4t[wi][3][1] += co as f64;
                                ts_4t[wi][3][2] += ao as f64;
                                ts_4t[wi][3][3] += tr.last_c1_bytes as f64;
                                ts_4t[wi][3][4] += tr.last_c2_bytes as f64;
                                ts_4t[wi][3][5] += 1.0;
                            }
                        }
                    }
                }
                tr.sync_gpu_routers();
                backend::sync();
                let dt = t0.elapsed().as_secs_f64();
                let kb_s = (total_bytes as f64 / 1024.0) / dt.max(1e-6);
                let b_en = eval_domain_bpb(&tr.model, &en_val, n_win_prose, 1024);
                let b_ja = eval_domain_bpb(&tr.model, &ja_val, n_win_prose, 1024);
                let b_cd = eval_domain_bpb(&tr.model, &cd_val, n_win_code, 1024);
                let b_pr = (0.40 * b_en + 0.35 * b_ja) / 0.75;
                let b_all = 0.40 * b_en + 0.35 * b_ja + 0.25 * b_cd;
                println!("    [S{}] {} | {:>5.1} KB/s | All={:.4} Prose={:.4} (EN={:.4} JA={:.4} Code={:.4})", s_idx + 1, rname, kb_s, b_all, b_pr, b_en, b_ja, b_cd);
                let _ = io::stdout().flush();
                g2_all[ri].push(b_all);
                g2_pr[ri].push(b_pr);
                g2_en[ri].push(b_en);
                g2_ja[ri].push(b_ja);
                g2_cd[ri].push(b_cd);
                g2_kbs[ri].push(kb_s);
            }

            // Gate 3: 20s Equal Wall-Clock Dynamic Core
            if wall_secs > 1.0 {
                let max_tiles = 6usize;
                let core_tokens = 2048usize;
                for (ri, &(rname, use_rc, rc_m, lr_m, dyn_k)) in g3_rows.iter().enumerate() {
                    backend::clear_pool();
                    let mut tr = FlagshipTrainer::new(
                        FlagshipModel::new(cfg.clone(), init_seed),
                        true,
                        true,
                    );
                    if use_rc {
                        tr.enable_rc_muon_ex(tile_rows, rc_m, 2);
                    } else {
                        tr.stage_mod_kind = 2;
                    }
                    let mut rng_g3 = Rng::new(g3_seed);
                    let mut x_all = vec![0usize; max_tiles * tile_rows];
                    let mut y_all = vec![0usize; max_tiles * tile_rows];
                    let mut ema_cb = if cfg.is_multiscale() { 9.0f32 } else { 3.0f32 };
                    let mut locked_tiles = 0usize;
                    let mut bytes_seen = 0u64;
                    backend::sync();
                    let t0 = Instant::now();
                    loop {
                        let el = t0.elapsed().as_secs_f64();
                        if el >= wall_secs {
                            break;
                        }
                        let frac = (el / wall_secs).clamp(0.0, 1.0);
                        tr.toll_warmup_frac = frac as f32;
                        let est_core_per_tile = ((tile_rows as f32) / ema_cb.max(1.0)).max(1.0);
                        let raw_t = (((core_tokens as f32) / est_core_per_tile).round() as usize)
                            .clamp(1, max_tiles);
                        if locked_tiles == 0 {
                            locked_tiles = raw_t;
                        } else {
                            let cur_est = (locked_tiles as f32) * est_core_per_tile;
                            if cur_est < (core_tokens as f32) * 0.80
                                || cur_est > (core_tokens as f32) * 1.25
                            {
                                locked_tiles = raw_t;
                            }
                        }
                        let n_tiles = locked_tiles;
                        let dyn_mult = match dyn_k {
                            1 => (n_tiles as f32).sqrt(),
                            2 => n_tiles as f32,
                            _ => lr_m,
                        };
                        let cur_lr = cosine_wsd_lr(frac, base_lr * dyn_mult);
                        let n_seqs = n_tiles * batch;
                        let step_rows = n_tiles * tile_rows;
                        for g_bi in 0..n_seqs {
                            let base_tile =
                                ((rng_g3.next_u64() as usize) % (total_tiles * batch)) * seq;
                            x_all[g_bi * seq..(g_bi + 1) * seq]
                                .copy_from_slice(&sx[base_tile..base_tile + seq]);
                            y_all[g_bi * seq..(g_bi + 1) * seq]
                                .copy_from_slice(&sy[base_tile..base_tile + seq]);
                        }
                        tr.zero_grad();
                        backend::fast_loss_reset();
                        let _ = tr.forward_backward_tiled_core(
                            &x_all[..step_rows],
                            &y_all[..step_rows],
                            n_tiles,
                            batch,
                            seq,
                            1.0,
                            true,
                            true,
                        );
                        bytes_seen += step_rows as u64;
                        let obs_cb = if cfg.is_multiscale() {
                            tr.last_c2_bytes
                        } else {
                            tr.last_c1_bytes
                        };
                        ema_cb = 0.85 * ema_cb + 0.15 * obs_cb.clamp(1.5, 48.0);
                        let _ = tr.step_opt_ex(cur_lr, 0.05, 1.0, 1.0, false);
                    }
                    tr.sync_gpu_routers();
                    backend::sync();
                    let dt = t0.elapsed().as_secs_f64();
                    let kb_s = (bytes_seen as f64 / 1024.0) / dt.max(1e-6);
                    let b_en = eval_domain_bpb(&tr.model, &en_val, n_win_prose, 1024);
                    let b_ja = eval_domain_bpb(&tr.model, &ja_val, n_win_prose, 1024);
                    let b_cd = eval_domain_bpb(&tr.model, &cd_val, n_win_code, 1024);
                    let b_pr = (0.40 * b_en + 0.35 * b_ja) / 0.75;
                    let b_all = 0.40 * b_en + 0.35 * b_ja + 0.25 * b_cd;
                    println!("    [S{}] {} | steps={:>3} {:>5.1} KB/s | All={:.4} Prose={:.4} (EN={:.4} JA={:.4} Code={:.4})", s_idx + 1, rname, tr.step, kb_s, b_all, b_pr, b_en, b_ja, b_cd);
                    let _ = io::stdout().flush();
                    g3_all[ri].push(b_all);
                    g3_pr[ri].push(b_pr);
                    g3_en[ri].push(b_en);
                    g3_ja[ri].push(b_ja);
                    g3_cd[ri].push(b_cd);
                    g3_kbs[ri].push(kb_s);
                }

                // Separate untimed 120-step Dynamic-Core c_snr trajectory probe (3 seeds, does not touch timed Gate 3!)
                if s_idx < 3 {
                    backend::clear_pool();
                    let mut tr = FlagshipTrainer::new(
                        FlagshipModel::new(cfg.clone(), init_seed),
                        true,
                        true,
                    );
                    tr.enable_rc_muon_ex(tile_rows, 5, 2);
                    let mut rng_g3 = Rng::new(g3_seed);
                    let mut x_all = vec![0usize; max_tiles * tile_rows];
                    let mut y_all = vec![0usize; max_tiles * tile_rows];
                    let mut ema_cb = if cfg.is_multiscale() { 9.0f32 } else { 3.0f32 };
                    let mut locked_tiles = 0usize;
                    for st in 0..120usize {
                        let frac = (st as f64) / 120.0;
                        tr.toll_warmup_frac = frac as f32;
                        let est_core_per_tile = ((tile_rows as f32) / ema_cb.max(1.0)).max(1.0);
                        let raw_t = (((core_tokens as f32) / est_core_per_tile).round() as usize)
                            .clamp(1, max_tiles);
                        if locked_tiles == 0 {
                            locked_tiles = raw_t;
                        } else {
                            let cur_est = (locked_tiles as f32) * est_core_per_tile;
                            if cur_est < (core_tokens as f32) * 0.80
                                || cur_est > (core_tokens as f32) * 1.25
                            {
                                locked_tiles = raw_t;
                            }
                        }
                        let n_tiles = locked_tiles;
                        let cur_lr = cosine_wsd_lr(frac, base_lr);
                        let n_seqs = n_tiles * batch;
                        let step_rows = n_tiles * tile_rows;
                        for g_bi in 0..n_seqs {
                            let base_tile =
                                ((rng_g3.next_u64() as usize) % (total_tiles * batch)) * seq;
                            x_all[g_bi * seq..(g_bi + 1) * seq]
                                .copy_from_slice(&sx[base_tile..base_tile + seq]);
                            y_all[g_bi * seq..(g_bi + 1) * seq]
                                .copy_from_slice(&sy[base_tile..base_tile + seq]);
                        }
                        tr.zero_grad();
                        backend::fast_loss_reset();
                        let _ = tr.forward_backward_tiled_core(
                            &x_all[..step_rows],
                            &y_all[..step_rows],
                            n_tiles,
                            batch,
                            seq,
                            1.0,
                            true,
                            true,
                        );
                        let obs_cb = if cfg.is_multiscale() {
                            tr.last_c2_bytes
                        } else {
                            tr.last_c1_bytes
                        };
                        ema_cb = 0.85 * ema_cb + 0.15 * obs_cb.clamp(1.5, 48.0);
                        let _ = tr.step_opt_ex(cur_lr, 0.05, 1.0, 1.0, true);
                        for (wi, &(lo, hi, _)) in dyn_bounds.iter().enumerate() {
                            if st >= lo && st < hi {
                                for k in 0..3 {
                                    let (m_k, c_k, a_k) = tr.last_stage_rc_telem[k];
                                    ts_dyn[wi][k][0] += m_k as f64;
                                    ts_dyn[wi][k][1] += c_k as f64;
                                    ts_dyn[wi][k][2] += a_k as f64;
                                    ts_dyn[wi][k][3] += n_tiles as f64;
                                    ts_dyn[wi][k][4] += tr.last_c2_bytes as f64;
                                    ts_dyn[wi][k][5] += 1.0;
                                }
                                let (mo, co, ao) = tr.last_rc_telem;
                                ts_dyn[wi][3][0] += mo as f64;
                                ts_dyn[wi][3][1] += co as f64;
                                ts_dyn[wi][3][2] += ao as f64;
                                ts_dyn[wi][3][3] += n_tiles as f64;
                                ts_dyn[wi][3][4] += tr.last_c2_bytes as f64;
                                ts_dyn[wi][3][5] += 1.0;
                            }
                        }
                    }
                }
            }
        }

        println!(
            "\n  === [SUITE 4 (5 PAIRED SEEDS) 4-TILE PACKED SUMMARY & PAIRED t(4) STATS] ==="
        );
        let rc_g2 = g2_rows.len() - 2;
        let rp_g2 = g2_rows.len() - 1;
        for (ri, &(rname, _, _, _)) in g2_rows.iter().enumerate() {
            let (ma, sa) = mean_sd_f64(&g2_all[ri]);
            let (mp, sp) = mean_sd_f64(&g2_pr[ri]);
            let (me, _) = mean_sd_f64(&g2_en[ri]);
            let (mj, _) = mean_sd_f64(&g2_ja[ri]);
            let (mc, sc) = mean_sd_f64(&g2_cd[ri]);
            let (mk, _) = mean_sd_f64(&g2_kbs[ri]);
            let (d_rc, s_rc, t_rc, cl_rc, ch_rc, w_rc) = if ri == rc_g2 {
                (0.0, 0.0, 0.0, 0.0, 0.0, 5)
            } else {
                paired_t4(&g2_all[rc_g2], &g2_all[ri])
            };
            let (d_rp, _, t_rp, cl_rp, ch_rp, w_rp) = if ri == rp_g2 {
                (0.0, 0.0, 0.0, 0.0, 0.0, 5)
            } else {
                paired_t4(&g2_all[rp_g2], &g2_all[ri])
            };
            let (dp_rc, _, tp_rc, _, _, wp_rc) = if ri == rc_g2 {
                (0.0, 0.0, 0.0, 0.0, 0.0, 5)
            } else {
                paired_t4(&g2_pr[rc_g2], &g2_pr[ri])
            };
            println!(
                "  {} | {:>5.1} KB/s | All={:.4}+/-{:.4} | Prose={:.4}+/-{:.4} (EN={:.4} JA={:.4}) | Code={:.4}+/-{:.4} | RC-Row All d={:+.4}+/-{:.4} t(4)={:+.2} CI=[{:+.4},{:+.4}]({}/5) Pr d={:+.4} t={:+.2}({}/5) | Pers-Row All d={:+.4} t(4)={:+.2} CI=[{:+.4},{:+.4}]({}/5)",
                rname, mk, ma, sa, mp, sp, me, mj, mc, sc, d_rc, s_rc, t_rc, cl_rc, ch_rc, w_rc, dp_rc, tp_rc, wp_rc, d_rp, t_rp, cl_rp, ch_rp, w_rp
            );
        }

        println!("\n  === [SUITE 4 (5 PAIRED SEEDS) PER-STAGE c_snr, cos(theta) & mu TIME-SERIES ON 4-TILE] ===");
        for (wi, &(_, _, wlbl)) in win_bounds.iter().enumerate() {
            let fmt_s = |k: usize| -> String {
                let c = ts_4t[wi][k][5].max(1.0);
                format!(
                    "csnr={:.4} cos={:+.3} mu=x{:.3}",
                    ts_4t[wi][k][1] / c,
                    ts_4t[wi][k][2] / c,
                    ts_4t[wi][k][0] / c
                )
            };
            let c_all = ts_4t[wi][3][5].max(1.0);
            println!(
                "  {} (c1={:.2}B, c2={:.2}B) | Stage0(Byte 2.0x): [{}] | Stage1(Mid 1.5x): [{}] | Stage2(Core 1.0x): [{}] | Overall: [{}]",
                wlbl, ts_4t[wi][3][3] / c_all, ts_4t[wi][3][4] / c_all, fmt_s(0), fmt_s(1), fmt_s(2), fmt_s(3)
            );
        }

        if wall_secs > 1.0 {
            println!("\n  === [SUITE 4 (5 PAIRED SEEDS) 20s EQUAL WALL-CLOCK DYNAMIC CORE SUMMARY & PAIRED t(4) STATS] ===");
            let rc_g3 = g3_rows.len() - 2;
            let rp_g3 = g3_rows.len() - 1;
            for (ri, &(rname, _, _, _, _)) in g3_rows.iter().enumerate() {
                let (ma, sa) = mean_sd_f64(&g3_all[ri]);
                let (mp, sp) = mean_sd_f64(&g3_pr[ri]);
                let (me, _) = mean_sd_f64(&g3_en[ri]);
                let (mj, _) = mean_sd_f64(&g3_ja[ri]);
                let (mc, sc) = mean_sd_f64(&g3_cd[ri]);
                let (mk, _) = mean_sd_f64(&g3_kbs[ri]);
                let (d_rc, s_rc, t_rc, cl_rc, ch_rc, w_rc) = if ri == rc_g3 {
                    (0.0, 0.0, 0.0, 0.0, 0.0, 5)
                } else {
                    paired_t4(&g3_all[rc_g3], &g3_all[ri])
                };
                let (d_rp, _, t_rp, cl_rp, ch_rp, w_rp) = if ri == rp_g3 {
                    (0.0, 0.0, 0.0, 0.0, 0.0, 5)
                } else {
                    paired_t4(&g3_all[rp_g3], &g3_all[ri])
                };
                let (dp_rc, _, tp_rc, _, _, wp_rc) = if ri == rc_g3 {
                    (0.0, 0.0, 0.0, 0.0, 0.0, 5)
                } else {
                    paired_t4(&g3_pr[rc_g3], &g3_pr[ri])
                };
                println!(
                    "  {} | {:>5.1} KB/s | All={:.4}+/-{:.4} | Prose={:.4}+/-{:.4} (EN={:.4} JA={:.4}) | Code={:.4}+/-{:.4} | RC-Row All d={:+.4}+/-{:.4} t(4)={:+.2} CI=[{:+.4},{:+.4}]({}/5) Pr d={:+.4} t={:+.2}({}/5) | Pers-Row All d={:+.4} t(4)={:+.2} CI=[{:+.4},{:+.4}]({}/5)",
                    rname, mk, ma, sa, mp, sp, me, mj, mc, sc, d_rc, s_rc, t_rc, cl_rc, ch_rc, w_rc, dp_rc, tp_rc, wp_rc, d_rp, t_rp, cl_rp, ch_rp, w_rp
                );
            }
            println!("\n  === [SUITE 4 (5 PAIRED SEEDS) PER-STAGE c_snr, cos(theta) & mu TIME-SERIES ON DYNAMIC CORE] ===");
            for (wi, &(_, _, wlbl)) in dyn_bounds.iter().enumerate() {
                let fmt_s = |k: usize| -> String {
                    let c = ts_dyn[wi][k][5].max(1.0);
                    format!(
                        "csnr={:.4} cos={:+.3} mu=x{:.3}",
                        ts_dyn[wi][k][1] / c,
                        ts_dyn[wi][k][2] / c,
                        ts_dyn[wi][k][0] / c
                    )
                };
                let c_all = ts_dyn[wi][3][5].max(1.0);
                println!(
                    "  {} (mean_nt={:.2}, c2={:.2}B) | Stage0(Byte 2.0x): [{}] | Stage1(Mid 1.5x): [{}] | Stage2(Core 1.0x): [{}] | Overall: [{}]",
                    wlbl, ts_dyn[wi][3][3] / c_all, ts_dyn[wi][3][4] / c_all, fmt_s(0), fmt_s(1), fmt_s(2), fmt_s(3)
                );
            }
        }
        println!("\n[REV8 SUITE4 5-SEED COMPLETE]");
        let _ = io::stdout().flush();
        return;
    }

    // Pre-sample deterministic tile stream so 1-Tile and 4-Tile models consume the EXACT same bytes
    let mut rng_data = Rng::new(20261214);
    let mut stream_x = vec![0usize; total_bytes];
    let mut stream_y = vec![0usize; total_bytes];
    for g_bi in 0..(total_tiles * batch) {
        let pick = (rng_data.next_u64() % 100) as usize;
        let dx = &mut stream_x[g_bi * seq..(g_bi + 1) * seq];
        let dy = &mut stream_y[g_bi * seq..(g_bi + 1) * seq];
        if pick < 40 {
            if let Some(ref mut d) = en_disk {
                d.sample_utf8_window(seq + 1, &mut rng_data, dx, dy);
            } else {
                sample_mem_window(&en_val, seq, &mut rng_data, dx, dy);
            }
        } else if pick < 75 {
            if let Some(ref mut d) = ja_disk {
                d.sample_utf8_window(seq + 1, &mut rng_data, dx, dy);
            } else {
                sample_mem_window(&ja_mem, seq, &mut rng_data, dx, dy);
            }
        } else if let Some(ref mut d) = cd_disk {
            d.sample_utf8_window(seq + 1, &mut rng_data, dx, dy);
        } else {
            sample_mem_window(&cd_mem, seq, &mut rng_data, dx, dy);
        }
    }

    // -------------------------------------------------------------------------
    // Gate 1: Mathematical & Dynamic Tile-Switching Rigor Check (`1t -> 4t -> 2t -> 3t`)
    // -------------------------------------------------------------------------
    {
        let mut tr = FlagshipTrainer::new(FlagshipModel::new(cfg.clone(), 42), true, true);
        tr.enable_rc_muon(tile_rows);
        let schedule = [1usize, 4, 2, 3, 4, 1];
        let mut cur_off = 0usize;
        for (si, &nt) in schedule.iter().enumerate() {
            let sr = nt * tile_rows;
            tr.zero_grad();
            backend::fast_loss_reset();
            let sl = tr.forward_backward_tiled_core(
                &stream_x[cur_off..cur_off + sr],
                &stream_y[cur_off..cur_off + sr],
                nt,
                batch,
                seq,
                1.0,
                true,
                false,
            );
            let gn = tr.step_opt_ex(base_lr, 0.05, 1.0, 1.0, true);
            let loss_v = if cfg!(feature = "cuda") {
                backend::fast_loss_read()
            } else {
                sl
            };
            let (rm, rsnr, rcos) = tr.last_rc_telem;
            assert!(
                loss_v.is_finite() && gn.is_finite() && rm.is_finite(),
                "RC-Muon non-finite at step {}",
                si
            );
            assert!(
                (0.0..=1.0001).contains(&rsnr),
                "RC-Muon c_snr out of [0,1]: {}",
                rsnr
            );
            assert!(
                (-1.0001..=1.0001).contains(&rcos),
                "RC-Muon cos out of [-1,1]: {}",
                rcos
            );
            cur_off += sr;
        }
        println!(
            "  [Gate 1 PASS] Dynamic Tile-Switching (1t->4t->2t->3t->4t->1t) finite & convexity-bounded | tau_cum={:.1}",
            tr.tau_data_cum
        );
    }

    if rev3_audit && !rev7_clean {
        println!("\n  --- [Rev 3 Step 4A] 1-Tile U-Curve Calibration of {} + H-Net App.C (2.0,1.5,1.0) ---", cfg.tier_name);
        let grid_2s = [6.0e-4f32, 1.0e-3, 1.5e-3, 2.2e-3, 3.2e-3, 4.5e-3];
        let mut best_2s_lr = grid_2s[0];
        let mut best_2s_bpb = f64::INFINITY;
        for &cand_lr in &grid_2s {
            let mut tr = FlagshipTrainer::new(FlagshipModel::new(cfg.clone(), 42), true, true);
            tr.stage_mod_kind = 2; // H-Net Appendix C (2.0, 1.5, 1.0)
            backend::sync();
            let t0 = Instant::now();
            for st in 0..total_tiles {
                let frac = (st as f64) / (total_tiles.max(1) as f64);
                tr.toll_warmup_frac = frac as f32;
                let cur_lr = cosine_wsd_lr(frac, cand_lr);
                let off = st * tile_rows;
                tr.zero_grad();
                backend::fast_loss_reset();
                let _ = tr.forward_backward_tiled_core(
                    &stream_x[off..off + tile_rows],
                    &stream_y[off..off + tile_rows],
                    1,
                    batch,
                    seq,
                    1.0,
                    true,
                    true,
                );
                let _ = tr.step_opt_ex(cur_lr, 0.05, 1.0, 1.0, false);
            }
            tr.sync_gpu_routers();
            backend::sync();
            let dt = t0.elapsed().as_secs_f64();
            let kb_s = (total_bytes as f64 / 1024.0) / dt.max(1e-6);
            let bpb_en = eval_domain_bpb(&tr.model, &en_val, n_win_prose, 1024);
            let bpb_ja = eval_domain_bpb(&tr.model, &ja_val, n_win_prose, 1024);
            let bpb_cd = eval_domain_bpb(&tr.model, &cd_val, n_win_code, 1024);
            let bpb_all = 0.40 * bpb_en + 0.35 * bpb_ja + 0.25 * bpb_cd;
            println!(
                "  1T NorMuon+HNetAppC lr={:.2e} | {:>5.1} KB/s | Val BPB={:.4} (EN={:.4} JA={:.4} Code={:.4})",
                cand_lr, kb_s, bpb_all, bpb_en, bpb_ja, bpb_cd
            );
            let _ = io::stdout().flush();
            if bpb_all < best_2s_bpb {
                best_2s_bpb = bpb_all;
                best_2s_lr = cand_lr;
            }
        }
        println!(
            "  => Selected 1-Tile Calibrated Operating Point: eta*_2s(1) = {:.2e} (1T BPB = {:.4})",
            best_2s_lr, best_2s_bpb
        );
        base_lr = best_2s_lr;
    }

    // -------------------------------------------------------------------------
    // Gate 2: Iso-Byte Tile-Invariance & Convergence Arena (Identical Seed & Exact Same Byte Stream)
    // -------------------------------------------------------------------------
    println!("\n  --- Gate 2: Iso-Byte Convergence Arena ({:.2} MB exact shared byte stream, seed=42, base_lr={:.2e}) ---", total_bytes as f64 / 1e6, base_lr);
    struct Variant {
        name: &'static str,
        n_tiles: usize,
        use_rc: bool,
        rc_mode: i32,
        stage_mod: i32,
        lr_mult: f32,
    }
    let default_variants = [
        Variant {
            name: "1. NorMuon (1-Tile, 8KB/step)       ",
            n_tiles: 1,
            use_rc: false,
            rc_mode: 0,
            stage_mod: 0,
            lr_mult: 1.0,
        },
        Variant {
            name: "2. NorMuon (4-Tile, 32KB/step, 1xLR)",
            n_tiles: 4,
            use_rc: false,
            rc_mode: 0,
            stage_mod: 0,
            lr_mult: 1.0,
        },
        Variant {
            name: "3. NorMuon (4-Tile, Sqrt-2xLR)      ",
            n_tiles: 4,
            use_rc: false,
            rc_mode: 0,
            stage_mod: 0,
            lr_mult: 2.0,
        },
        Variant {
            name: "4. RC-Muon (1-Tile, 0-Const+HNet-C) ",
            n_tiles: 1,
            use_rc: true,
            rc_mode: 5,
            stage_mod: 2,
            lr_mult: 1.0,
        },
        Variant {
            name: "5. RC-Muon (4-Tile, 0-Const+HNet-C) ",
            n_tiles: 4,
            use_rc: true,
            rc_mode: 5,
            stage_mod: 2,
            lr_mult: 1.0,
        },
    ];
    let rev3_variants = [
        Variant {
            name: "4T NorMuon 1.00x + H-Net App.C      ",
            n_tiles: 4,
            use_rc: false,
            rc_mode: 0,
            stage_mod: 2,
            lr_mult: 1.0,
        },
        Variant {
            name: "4T NorMuon 1.50x + H-Net App.C      ",
            n_tiles: 4,
            use_rc: false,
            rc_mode: 0,
            stage_mod: 2,
            lr_mult: 1.5,
        },
        Variant {
            name: "4T NorMuon 2.00x (Sqrt) + H-Net AppC",
            n_tiles: 4,
            use_rc: false,
            rc_mode: 0,
            stage_mod: 2,
            lr_mult: 2.0,
        },
        Variant {
            name: "4T NorMuon 3.00x + H-Net App.C      ",
            n_tiles: 4,
            use_rc: false,
            rc_mode: 0,
            stage_mod: 2,
            lr_mult: 3.0,
        },
        Variant {
            name: "4T NorMuon 4.00x (Lin)  + H-Net AppC",
            n_tiles: 4,
            use_rc: false,
            rc_mode: 0,
            stage_mod: 2,
            lr_mult: 4.0,
        },
        Variant {
            name: "4T DC-Muon Only (mu=1)  + H-Net AppC",
            n_tiles: 4,
            use_rc: true,
            rc_mode: 7,
            stage_mod: 2,
            lr_mult: 1.0,
        },
        Variant {
            name: "4T DC-Muon + Sqrt       + H-Net AppC",
            n_tiles: 4,
            use_rc: true,
            rc_mode: 8,
            stage_mod: 2,
            lr_mult: 1.0,
        },
        Variant {
            name: "4T RC-Muon (+SNR)       + H-Net AppC",
            n_tiles: 4,
            use_rc: true,
            rc_mode: 5,
            stage_mod: 2,
            lr_mult: 1.0,
        },
    ];
    let audit_variants = [
        // 1-Tile Stage-Modulation Comparison (H-Net Appendix C vs RC-Muon psi_0, psi_1)
        Variant {
            name: "1T NorMuon (Uniform 1,1,1)          ",
            n_tiles: 1,
            use_rc: false,
            rc_mode: 0,
            stage_mod: 0,
            lr_mult: 1.0,
        },
        Variant {
            name: "1T NorMuon + H-Net App.C (2,1.5,1)  ",
            n_tiles: 1,
            use_rc: false,
            rc_mode: 0,
            stage_mod: 2,
            lr_mult: 1.0,
        },
        Variant {
            name: "1T NorMuon + H-Net Eq.11 Ratio      ",
            n_tiles: 1,
            use_rc: false,
            rc_mode: 0,
            stage_mod: 3,
            lr_mult: 1.0,
        },
        Variant {
            name: "1T Orig RC-Muon (Orig psi_0,psi_1)  ",
            n_tiles: 1,
            use_rc: true,
            rc_mode: 0,
            stage_mod: 1,
            lr_mult: 1.0,
        },
        // 4-Tile Packed Full NorMuon LR Sweep + H-Net App.C + Slimmed RC-Muon
        Variant {
            name: "4T NorMuon 1.0x LR (Uniform)        ",
            n_tiles: 4,
            use_rc: false,
            rc_mode: 0,
            stage_mod: 0,
            lr_mult: 1.0,
        },
        Variant {
            name: "4T NorMuon 1.5x LR (Uniform)        ",
            n_tiles: 4,
            use_rc: false,
            rc_mode: 0,
            stage_mod: 0,
            lr_mult: 1.5,
        },
        Variant {
            name: "4T NorMuon 2.0x LR (Sqrt, Uniform)  ",
            n_tiles: 4,
            use_rc: false,
            rc_mode: 0,
            stage_mod: 0,
            lr_mult: 2.0,
        },
        Variant {
            name: "4T NorMuon 2.5x LR (Uniform)        ",
            n_tiles: 4,
            use_rc: false,
            rc_mode: 0,
            stage_mod: 0,
            lr_mult: 2.5,
        },
        Variant {
            name: "4T NorMuon 3.0x LR (Uniform)        ",
            n_tiles: 4,
            use_rc: false,
            rc_mode: 0,
            stage_mod: 0,
            lr_mult: 3.0,
        },
        Variant {
            name: "4T NorMuon 4.0x LR (Linear, Uniform)",
            n_tiles: 4,
            use_rc: false,
            rc_mode: 0,
            stage_mod: 0,
            lr_mult: 4.0,
        },
        Variant {
            name: "4T NorMuon 2.5x + H-Net App.C       ",
            n_tiles: 4,
            use_rc: false,
            rc_mode: 0,
            stage_mod: 2,
            lr_mult: 2.5,
        },
        Variant {
            name: "4T NorMuon 3.0x + H-Net App.C       ",
            n_tiles: 4,
            use_rc: false,
            rc_mode: 0,
            stage_mod: 2,
            lr_mult: 3.0,
        },
        Variant {
            name: "4T Slim-0 RC-Muon (1x, Uniform 1,1) ",
            n_tiles: 4,
            use_rc: true,
            rc_mode: 5,
            stage_mod: 0,
            lr_mult: 1.0,
        },
        Variant {
            name: "4T Slim-0 RC-Muon (1x + H-Net App.C)",
            n_tiles: 4,
            use_rc: true,
            rc_mode: 5,
            stage_mod: 2,
            lr_mult: 1.0,
        },
        Variant {
            name: "4T Slim-1 RC-Muon (1x, Uniform 1,1) ",
            n_tiles: 4,
            use_rc: true,
            rc_mode: 6,
            stage_mod: 0,
            lr_mult: 1.0,
        },
        Variant {
            name: "4T Slim-1 RC-Muon (1x + H-Net App.C)",
            n_tiles: 4,
            use_rc: true,
            rc_mode: 6,
            stage_mod: 2,
            lr_mult: 1.0,
        },
        Variant {
            name: "4T Orig   RC-Muon (1x, Orig psi)    ",
            n_tiles: 4,
            use_rc: true,
            rc_mode: 0,
            stage_mod: 1,
            lr_mult: 1.0,
        },
    ];
    let variants: &[Variant] = if rev3_audit {
        &rev3_variants
    } else if audit {
        &audit_variants
    } else {
        &default_variants
    };

    for v in variants {
        let mut tr = FlagshipTrainer::new(FlagshipModel::new(cfg.clone(), 42), true, true);
        if v.use_rc {
            tr.enable_rc_muon_ex(tile_rows, v.rc_mode, v.stage_mod);
        } else {
            tr.stage_mod_kind = v.stage_mod;
        }
        let n_steps = total_tiles / v.n_tiles;
        let step_bytes = v.n_tiles * tile_rows;
        backend::sync();
        let t0 = Instant::now();
        let mut mid_bpb = 0.0f64;
        for st in 0..n_steps {
            let frac = (st as f64) / (n_steps.max(1) as f64);
            tr.toll_warmup_frac = frac as f32;
            let cur_lr = cosine_wsd_lr(frac, base_lr * v.lr_mult);
            let off = st * step_bytes;
            tr.zero_grad();
            backend::fast_loss_reset();
            let _ = tr.forward_backward_tiled_core(
                &stream_x[off..off + step_bytes],
                &stream_y[off..off + step_bytes],
                v.n_tiles,
                batch,
                seq,
                1.0,
                true,
                true,
            );
            let read_stat = st + 1 == n_steps || st + 1 == n_steps / 2;
            let _ = tr.step_opt_ex(cur_lr, 0.05, 1.0, 1.0, read_stat);
            if st + 1 == n_steps / 2 {
                tr.sync_gpu_routers();
                backend::sync();
                let e_en = eval_domain_bpb(&tr.model, &en_val, 4, 1024);
                let e_ja = eval_domain_bpb(&tr.model, &ja_val, 4, 1024);
                let e_cd = eval_domain_bpb(&tr.model, &cd_val, 3, 1024);
                mid_bpb = 0.40 * e_en + 0.35 * e_ja + 0.25 * e_cd;
            }
        }
        tr.sync_gpu_routers();
        backend::sync();
        let dt = t0.elapsed().as_secs_f64();
        let kb_s = (total_bytes as f64 / 1024.0) / dt.max(1e-6);
        let bpb_en = eval_domain_bpb(&tr.model, &en_val, n_win_prose, 1024);
        let bpb_ja = eval_domain_bpb(&tr.model, &ja_val, n_win_prose, 1024);
        let bpb_cd = eval_domain_bpb(&tr.model, &cd_val, n_win_code, 1024);
        let bpb_all = 0.40 * bpb_en + 0.35 * bpb_ja + 0.25 * bpb_cd;
        let rc_note = if v.use_rc {
            let (rm, rsnr, rcos) = tr.last_rc_telem;
            format!(" | RC=[x{:.2} snr={:.2} cos={:+.2}]", rm, rsnr, rcos)
        } else {
            String::new()
        };
        println!(
            "  {} | steps={:>3} | {:>5.1} KB/s | @50%={:.4} -> Final Val={:.4} (EN={:.4} JA={:.4} Code={:.4}){}",
            v.name, n_steps, kb_s, mid_bpb, bpb_all, bpb_en, bpb_ja, bpb_cd, rc_note
        );
        let _ = io::stdout().flush();
    }

    // -------------------------------------------------------------------------
    // Gate 3: Equal Wall-Clock Dynamic Tiled-Core Arena (`wall_secs` each, TargetCoreTokens=2048)
    // -------------------------------------------------------------------------
    if wall_secs > 1.0 {
        println!("\n  --- Gate 3: Equal Wall-Clock Dynamic Tiled-Core Showdown ({:.1}s each, TargetCoreTokens=2048) ---", wall_secs);
        // (label, use_rc, rc_mode, stage_mod, dyn_kind: 0=static lr_mult, 1=sqrt(n_tiles), 2=linear(n_tiles))
        let default_g3: &[(&str, bool, i32, i32, f32, i32)] = &[
            (
                "Baseline NorMuon (Dynamic Tiled Core, 1x)",
                false,
                0,
                0,
                1.0,
                0,
            ),
            (
                "RC-Muon 0-Const  (Dynamic Core + HNet-C) ",
                true,
                5,
                2,
                1.0,
                0,
            ),
        ];
        let audit_g3: &[(&str, bool, i32, i32, f32, i32)] = &[
            (
                "NorMuon Dynamic Core 1.0x LR             ",
                false,
                0,
                0,
                1.0,
                0,
            ),
            (
                "NorMuon Dynamic Core 2.0x LR             ",
                false,
                0,
                0,
                2.0,
                0,
            ),
            (
                "NorMuon Dynamic Core 3.0x LR             ",
                false,
                0,
                0,
                3.0,
                0,
            ),
            (
                "NorMuon Dynamic Core Sqrt(nt) LR         ",
                false,
                0,
                0,
                1.0,
                1,
            ),
            (
                "NorMuon Dynamic Core Linear(nt) LR       ",
                false,
                0,
                0,
                1.0,
                2,
            ),
            (
                "NorMuon Dynamic Core Sqrt(nt)+H-Net App.C",
                false,
                0,
                2,
                1.0,
                1,
            ),
            (
                "Slim-0 RC-Muon (1x, 0-Const, Uniform)    ",
                true,
                5,
                0,
                1.0,
                0,
            ),
            (
                "Slim-0 RC-Muon (1x, 0-Const + H-Net AppC)",
                true,
                5,
                2,
                1.0,
                0,
            ),
            (
                "Slim-1 RC-Muon (1x, 1-Const + H-Net AppC)",
                true,
                6,
                2,
                1.0,
                0,
            ),
            (
                "Orig   RC-Muon (1x, Orig psi)            ",
                true,
                0,
                1,
                1.0,
                0,
            ),
        ];
        let rev3_g3: &[(&str, bool, i32, i32, f32, i32)] = &[
            (
                "NorMuon Static 1.00x    + H-Net App.C    ",
                false,
                0,
                2,
                1.0,
                0,
            ),
            (
                "NorMuon Static 1.50x    + H-Net App.C    ",
                false,
                0,
                2,
                1.5,
                0,
            ),
            (
                "NorMuon Static 2.00x    + H-Net App.C    ",
                false,
                0,
                2,
                2.0,
                0,
            ),
            (
                "NorMuon Dynamic Sqrt    + H-Net App.C    ",
                false,
                0,
                2,
                1.0,
                1,
            ),
            (
                "NorMuon Dynamic Linear  + H-Net App.C    ",
                false,
                0,
                2,
                1.0,
                2,
            ),
            (
                "DC-Muon Only (mu=1)     + H-Net App.C    ",
                true,
                7,
                2,
                1.0,
                0,
            ),
            (
                "DC-Muon + Sqrt          + H-Net App.C    ",
                true,
                8,
                2,
                1.0,
                0,
            ),
            (
                "RC-Muon (+SNR)          + H-Net App.C    ",
                true,
                5,
                2,
                1.0,
                0,
            ),
        ];
        let g3_list = if rev3_audit {
            rev3_g3
        } else if audit {
            audit_g3
        } else {
            default_g3
        };
        for &(label, use_rc, rc_m, stg_m, lr_m, dyn_k) in g3_list {
            let mut tr = FlagshipTrainer::new(FlagshipModel::new(cfg.clone(), 42), true, true);
            if use_rc {
                tr.enable_rc_muon_ex(tile_rows, rc_m, stg_m);
            } else {
                tr.stage_mod_kind = stg_m;
            }
            let max_tiles = 6usize;
            let core_tokens = 2048usize;
            let mut rng = Rng::new(77777);
            let mut x_all = vec![0usize; max_tiles * tile_rows];
            let mut y_all = vec![0usize; max_tiles * tile_rows];
            let mut ema_cb = if cfg.is_multiscale() { 9.0f32 } else { 3.0f32 };
            let mut locked_tiles = 0usize;
            let mut bytes_seen = 0u64;
            backend::sync();
            let t0 = Instant::now();
            loop {
                let el = t0.elapsed().as_secs_f64();
                if el >= wall_secs {
                    break;
                }
                let frac = (el / wall_secs).clamp(0.0, 1.0);
                tr.toll_warmup_frac = frac as f32;
                let est_core_per_tile = ((tile_rows as f32) / ema_cb.max(1.0)).max(1.0);
                let raw_t = (((core_tokens as f32) / est_core_per_tile).round() as usize)
                    .clamp(1, max_tiles);
                if locked_tiles == 0 {
                    locked_tiles = raw_t;
                } else {
                    let cur_est = (locked_tiles as f32) * est_core_per_tile;
                    if cur_est < (core_tokens as f32) * 0.80
                        || cur_est > (core_tokens as f32) * 1.25
                    {
                        locked_tiles = raw_t;
                    }
                }
                let n_tiles = locked_tiles;
                let dyn_mult = match dyn_k {
                    1 => (n_tiles as f32).sqrt(),
                    2 => n_tiles as f32,
                    _ => lr_m,
                };
                let cur_lr = cosine_wsd_lr(frac, base_lr * dyn_mult);
                let n_seqs = n_tiles * batch;
                let step_rows = n_tiles * tile_rows;
                for g_bi in 0..n_seqs {
                    let base_tile = ((rng.next_u64() as usize) % (total_tiles * batch)) * seq;
                    x_all[g_bi * seq..(g_bi + 1) * seq]
                        .copy_from_slice(&stream_x[base_tile..base_tile + seq]);
                    y_all[g_bi * seq..(g_bi + 1) * seq]
                        .copy_from_slice(&stream_y[base_tile..base_tile + seq]);
                }
                tr.zero_grad();
                backend::fast_loss_reset();
                let _ = tr.forward_backward_tiled_core(
                    &x_all[..step_rows],
                    &y_all[..step_rows],
                    n_tiles,
                    batch,
                    seq,
                    1.0,
                    true,
                    true,
                );
                bytes_seen += step_rows as u64;
                let obs_cb = if cfg.is_multiscale() {
                    tr.last_c2_bytes
                } else {
                    tr.last_c1_bytes
                };
                ema_cb = 0.85 * ema_cb + 0.15 * obs_cb.clamp(1.5, 48.0);
                let _ = tr.step_opt_ex(cur_lr, 0.05, 1.0, 1.0, false);
            }
            let _ = backend::rc_muon_read_telemetry();
            tr.sync_gpu_routers();
            backend::sync();
            let dt = t0.elapsed().as_secs_f64();
            let kb_s = (bytes_seen as f64 / 1024.0) / dt.max(1e-6);
            let bpb_en = eval_domain_bpb(&tr.model, &en_val, n_win_prose, 1024);
            let bpb_ja = eval_domain_bpb(&tr.model, &ja_val, n_win_prose, 1024);
            let bpb_cd = eval_domain_bpb(&tr.model, &cd_val, n_win_code, 1024);
            let bpb_all = 0.40 * bpb_en + 0.35 * bpb_ja + 0.25 * bpb_cd;
            println!(
                "  {} | steps={:>4} ({:>5.2} MB, {:>5.1} KB/s) | Val BPB={:.4} (EN={:.4} JA={:.4} Code={:.4})",
                label, tr.step, bytes_seen as f64 / 1e6, kb_s, bpb_all, bpb_en, bpb_ja, bpb_cd
            );
            let _ = io::stdout().flush();
        }
    }
    println!("==========================================================================================");
}
