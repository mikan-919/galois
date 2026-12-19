#[allow(unused_imports)]
use super::*;

pub fn run_rc_muon_rev9_arena(args: &[String]) {
    let mut tier = String::from("2stage_tiny");
    let mut base_lr = 1.00e-3f32;
    let mut long_tiles = 12000usize; // 12,000 * 8192 = 98.30 MB (exact 30x of 400-tile 3.28 MB horizon)
    let mut run_short = true;
    let mut run_long = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--tier" if i + 1 < args.len() => {
                tier = args[i + 1].clone();
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                base_lr = args[i + 1].parse().unwrap_or(1.00e-3);
                i += 2;
            }
            "--long-tiles" if i + 1 < args.len() => {
                long_tiles = args[i + 1].parse().unwrap_or(12000).max(400);
                i += 2;
            }
            "--short-only" => {
                run_short = true;
                run_long = false;
                i += 1;
            }
            "--long-only" => {
                run_short = false;
                run_long = true;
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
    let batch = 8usize;
    let seq = 1024usize;
    let tile_rows = batch * seq;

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
        let tc = 2.7764451;
        let wins = d.iter().filter(|&&x| x < 0.0).count();
        (m, sd, t, m - tc * se, m + tc * se, wins)
    }

    println!("==========================================================================================");
    println!(
        "  RC-MUON REV9 SUITE 4 AUDIT | Tier={} ({:.2}M params) | Base LR={:.2e}",
        cfg.tier_name,
        n_params as f64 / 1e6,
        base_lr
    );
    println!("==========================================================================================");
    let _ = io::stdout().flush();

    if run_short {
        let total_tiles = 400usize;
        let total_bytes = total_tiles * tile_rows;
        let wall_secs = 20.0f64;

        // Verified Rev 8 5-seed Canonical RC-Muon baselines (init=42..46, stream=20261214..18):
        let rev8_rc_4t_all: [f64; 5] = [2.3063, 2.2865, 2.2953, 2.2912, 2.2851];
        let rev8_rc_4t_pr: [f64; 5] = [2.3207, 2.3134, 2.3193, 2.3105, 2.3036];
        let rev8_rc_20s_all: [f64; 5] = [2.4070, 2.3993, 2.3939, 2.3688, 2.3761];
        let rev8_rc_20s_pr: [f64; 5] = [2.4222, 2.4109, 2.3996, 2.3885, 2.3831];

        #[derive(Clone, Copy)]
        struct S4Cell {
            name: &'static str,
            use_rc: bool,
            rc_mode: i32,
            stage_mod: i32,
            custom_psi: Option<(f32, f32)>,
            lr_mult: f32,
            fixed_dtau: Option<f32>,
            per_stage_clk: bool,
            dyn_k: i32,
        }

        // 4A: 4 new rows across 5 paired seeds (grad_ckpt=false gives exact same weights faster)
        let rows_4t: &[S4Cell] = &[
            S4Cell {
                name: "4T Per-Stage Inner-Atten (4.0,2.0,1.0) [step b]",
                use_rc: false,
                rc_mode: 0,
                stage_mod: 2,
                custom_psi: Some((4.0, 2.0)),
                lr_mult: 1.0,
                fixed_dtau: None,
                per_stage_clk: false,
                dyn_k: 0,
            },
            S4Cell {
                name: "4T Per-Stage SqrtComp (4.95,2.70,1.50) [step b]",
                use_rc: false,
                rc_mode: 0,
                stage_mod: 2,
                custom_psi: Some((3.3, 1.8)),
                lr_mult: 1.5,
                fixed_dtau: None,
                per_stage_clk: false,
                dyn_k: 0,
            },
            S4Cell {
                name: "4T Live H-Net Eq.(11) Stage-LR (2.0x, step b)  ",
                use_rc: false,
                rc_mode: 0,
                stage_mod: 3,
                custom_psi: None,
                lr_mult: 2.0,
                fixed_dtau: None,
                per_stage_clk: false,
                dyn_k: 0,
            },
            S4Cell {
                name: "4T Decomp: 2D-Only Clock+Sqrt (rc=19, Step 1D) ",
                use_rc: true,
                rc_mode: 19,
                stage_mod: 2,
                custom_psi: None,
                lr_mult: 1.0,
                fixed_dtau: None,
                per_stage_clk: false,
                dyn_k: 0,
            },
            S4Cell {
                name: "4T Per-Stage Live Chunk-Clock + Persist (rc=5) ",
                use_rc: true,
                rc_mode: 5,
                stage_mod: 2,
                custom_psi: None,
                lr_mult: 1.0,
                fixed_dtau: None,
                per_stage_clk: true,
                dyn_k: 0,
            },
        ];

        // 4B: 2 new rows on 20s Equal Wall-Clock Dynamic Core (grad_ckpt=true for exact wall-clock parity with Rev 8)
        let rows_dyn: &[S4Cell] = &[
            S4Cell {
                name: "20s Malladi Static Mean-dtau=2.70 + H-Net C    ",
                use_rc: true,
                rc_mode: 8,
                stage_mod: 2,
                custom_psi: None,
                lr_mult: 1.0,
                fixed_dtau: Some(2.70),
                per_stage_clk: false,
                dyn_k: 0,
            },
            S4Cell {
                name: "20s Per-Stage Live Chunk-Clock + Persist (rc=5)",
                use_rc: true,
                rc_mode: 5,
                stage_mod: 2,
                custom_psi: None,
                lr_mult: 1.0,
                fixed_dtau: None,
                per_stage_clk: true,
                dyn_k: 0,
            },
        ];

        let mut r4t_all = vec![Vec::new(); rows_4t.len()];
        let mut r4t_pr = vec![Vec::new(); rows_4t.len()];
        let mut r4t_kbs = vec![Vec::new(); rows_4t.len()];

        let mut rdyn_all = vec![Vec::new(); rows_dyn.len()];
        let mut rdyn_pr = vec![Vec::new(); rows_dyn.len()];
        let mut rdyn_kbs = vec![Vec::new(); rows_dyn.len()];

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

            println!(
                "\n  ==================== [REV9 SUITE 4 SEED {}/5 (init={}, stream={})] ====================",
                s_idx + 1, init_seed, stream_seed
            );
            let _ = io::stdout().flush();

            let n_tiles_4t = 4usize;
            let n_steps_4t = total_tiles / n_tiles_4t;
            let step_bytes_4t = n_tiles_4t * tile_rows;
            for (ri, c) in rows_4t.iter().enumerate() {
                backend::clear_pool();
                let mut tr =
                    FlagshipTrainer::new(FlagshipModel::new(cfg.clone(), init_seed), true, true);
                if c.use_rc {
                    tr.enable_rc_muon_ex(tile_rows, c.rc_mode, c.stage_mod);
                } else {
                    tr.stage_mod_kind = c.stage_mod;
                }
                tr.custom_stage_psi = c.custom_psi;
                tr.fixed_dtau_override = c.fixed_dtau;
                tr.per_stage_chunk_clock = c.per_stage_clk;
                if c.per_stage_clk {
                    tr.c1_cal_ref = 2.27;
                    tr.c2_cal_ref = 8.63;
                }
                backend::sync();
                let t0 = Instant::now();
                for st in 0..n_steps_4t {
                    let frac = (st as f64) / (n_steps_4t.max(1) as f64);
                    tr.toll_warmup_frac = frac as f32;
                    let cur_lr = cosine_wsd_lr(frac, base_lr * c.lr_mult);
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
                    let _ = tr.step_opt_ex(cur_lr, 0.05, 1.0, 1.0, false);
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
                println!(
                    "    [4T S{}] {} | {:>5.1} KB/s | All={:.4} Prose={:.4} (EN={:.4} JA={:.4} Code={:.4})",
                    s_idx + 1, c.name, kb_s, b_all, b_pr, b_en, b_ja, b_cd
                );
                let _ = io::stdout().flush();
                r4t_all[ri].push(b_all);
                r4t_pr[ri].push(b_pr);
                r4t_kbs[ri].push(kb_s);
            }

            let max_tiles = 6usize;
            let core_tokens = 2048usize;
            for (ri, c) in rows_dyn.iter().enumerate() {
                backend::clear_pool();
                let mut tr =
                    FlagshipTrainer::new(FlagshipModel::new(cfg.clone(), init_seed), true, true);
                if c.use_rc {
                    tr.enable_rc_muon_ex(tile_rows, c.rc_mode, c.stage_mod);
                } else {
                    tr.stage_mod_kind = c.stage_mod;
                }
                tr.custom_stage_psi = c.custom_psi;
                tr.fixed_dtau_override = c.fixed_dtau;
                tr.per_stage_chunk_clock = c.per_stage_clk;
                if c.per_stage_clk {
                    tr.c1_cal_ref = 2.27;
                    tr.c2_cal_ref = 8.63;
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
                    let dyn_mult = match c.dyn_k {
                        1 => (n_tiles as f32).sqrt(),
                        2 => n_tiles as f32,
                        _ => c.lr_mult,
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
                println!(
                    "    [20s S{}] {} | {:>5.1} KB/s | All={:.4} Prose={:.4}",
                    s_idx + 1,
                    c.name,
                    kb_s,
                    b_all,
                    b_pr
                );
                let _ = io::stdout().flush();
                rdyn_all[ri].push(b_all);
                rdyn_pr[ri].push(b_pr);
                rdyn_kbs[ri].push(kb_s);
            }
        }

        println!("\n  === [REV9 SUITE 4A SUMMARY: 5-SEED 4-TILE PER-STAGE LR & CLOCK DECOMPOSITION (vs Rev8 RC=2.2929)] ===");
        for (ri, c) in rows_4t.iter().enumerate() {
            let (ma, sa) = mean_sd_f64(&r4t_all[ri]);
            let (mp, sp) = mean_sd_f64(&r4t_pr[ri]);
            let (mk, _) = mean_sd_f64(&r4t_kbs[ri]);
            let (da, sda, ta, cl, ch, w) = paired_t4(&rev8_rc_4t_all, &r4t_all[ri]);
            let (dp, _, tp, _, _, wp) = paired_t4(&rev8_rc_4t_pr, &r4t_pr[ri]);
            println!(
                "  {} | {:>5.1} KB/s | All={:.4}+/-{:.4} | Prose={:.4}+/-{:.4} | RC-Row All d={:+.4}+/-{:.4} t(4)={:+.2} [{:+.4},{:+.4}]({}/5) | Pr d={:+.4} t={:+.2}({}/5)",
                c.name, mk, ma, sa, mp, sp, da, sda, ta, cl, ch, w, dp, tp, wp
            );
        }

        println!("\n  === [REV9 SUITE 4B SUMMARY: 5-SEED 20s DYNAMIC CORE STATIC MEAN-CLOCK VS DYNAMIC (vs Rev8 RC=2.3890)] ===");
        for (ri, c) in rows_dyn.iter().enumerate() {
            let (ma, sa) = mean_sd_f64(&rdyn_all[ri]);
            let (mp, sp) = mean_sd_f64(&rdyn_pr[ri]);
            let (mk, _) = mean_sd_f64(&rdyn_kbs[ri]);
            let (da, sda, ta, cl, ch, w) = paired_t4(&rev8_rc_20s_all, &rdyn_all[ri]);
            let (dp, _, tp, _, _, wp) = paired_t4(&rev8_rc_20s_pr, &rdyn_pr[ri]);
            println!(
                "  {} | {:>5.1} KB/s | All={:.4}+/-{:.4} | Prose={:.4}+/-{:.4} | RC-Row All d={:+.4}+/-{:.4} t(4)={:+.2} [{:+.4},{:+.4}]({}/5) | Pr d={:+.4} t={:+.2}({}/5)",
                c.name, mk, ma, sa, mp, sp, da, sda, ta, cl, ch, w, dp, tp, wp
            );
        }
        let _ = io::stdout().flush();
    }

    // =========================================================================
    // REV9 SUITE 4C: 30x LONG-HORIZON FULL COSINE-DECAY CONVERGENCE (12,000 TILES = 98.30 MB)
    //   Multi-Rate [1t, 6t, 1t, 4t] (mean dtau = 3.0, 4,000 updates = 12,000 tiles = 98.30 MB)
    //   Cosine decay all the way from peak LR down to terminal floor 0.02 * peak_lr!
    // =========================================================================
    if run_long {
        let mr_sched = [1usize, 6, 1, 4];
        let n_cycles = (long_tiles / 12).max(1);
        let eff_tiles = n_cycles * 12;
        let n_updates = n_cycles * 4;
        let total_long_bytes = (eff_tiles as u64) * (tile_rows as u64);

        println!("\n==========================================================================================");
        println!(
            "  REV9 SUITE 4C: 30x LONG-HORIZON FULL COSINE-DECAY CONVERGENCE ({} tiles = {:.2} MB, {} updates)",
            eff_tiles,
            total_long_bytes as f64 / 1e6,
            n_updates
        );
        println!("  Schedule: Multi-Rate [1t, 6t, 1t, 4t] (mean dtau = 3.00, 6x swing), terminal cosine floor = 0.02 * peak");
        println!("==========================================================================================");
        let _ = io::stdout().flush();

        let curves: &[(&str, bool, i32, f32, Option<f32>, bool)] = &[
            (
                "Long-30x NorMuon Static Oracle 2.50x + H-Net C ",
                false,
                0,
                2.50,
                None,
                false,
            ),
            (
                "Long-30x Malladi Static Mean-dtau=3.0 + H-Net C",
                true,
                8,
                1.00,
                Some(3.0),
                false,
            ),
            (
                "Long-30x Canonical RC-Muon (Dynamic, rc=8)     ",
                true,
                8,
                1.00,
                None,
                false,
            ),
        ];

        let milestones: &[usize] = &[400, 2400, 4800, 7200, 9600, 12000];

        for &(cname, use_rc, rc_m, lr_m, fixed_dt, ps_clk) in curves {
            backend::clear_pool();
            let mut tr = FlagshipTrainer::new(FlagshipModel::new(cfg.clone(), 42), true, true);
            if use_rc {
                tr.enable_rc_muon_ex(tile_rows, rc_m, 2);
            } else {
                tr.stage_mod_kind = 2;
            }
            tr.fixed_dtau_override = fixed_dt;
            tr.per_stage_chunk_clock = ps_clk;
            if ps_clk {
                tr.c1_cal_ref = 2.27;
                tr.c2_cal_ref = 8.63;
            }

            let mut rng_s = Rng::new(20261214);
            let mut x_buf = vec![0usize; 6 * tile_rows];
            let mut y_buf = vec![0usize; 6 * tile_rows];
            let mut tiles_done = 0usize;
            let mut next_ms = 0usize;

            println!("\n  >>> Starting Curve: {}", cname);
            let _ = io::stdout().flush();
            backend::sync();
            let t0 = Instant::now();

            for st in 0..n_updates {
                let nt = mr_sched[st % 4];
                let n_seqs = nt * batch;
                let sb = nt * tile_rows;
                for g_bi in 0..n_seqs {
                    let pick = (rng_s.next_u64() % 100) as usize;
                    let dx = &mut x_buf[g_bi * seq..(g_bi + 1) * seq];
                    let dy = &mut y_buf[g_bi * seq..(g_bi + 1) * seq];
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

                let frac = (tiles_done as f64) / (eff_tiles as f64);
                tr.toll_warmup_frac = (frac * 3.0).min(1.0) as f32;
                let peak = base_lr * lr_m;
                let cur_lr = if frac < 0.03 {
                    peak * ((frac / 0.03).max(0.10) as f32)
                } else {
                    let p = ((frac - 0.03) / 0.97).clamp(0.0, 1.0);
                    let cos_f = 0.5 * (1.0 + (std::f64::consts::PI * p).cos());
                    peak * ((0.02 + 0.98 * cos_f) as f32)
                };

                tr.zero_grad();
                backend::fast_loss_reset();
                let _ = tr.forward_backward_tiled_core(
                    &x_buf[..sb],
                    &y_buf[..sb],
                    nt,
                    batch,
                    seq,
                    1.0,
                    true,
                    true,
                );
                let _ = tr.step_opt_ex(cur_lr, 0.05, 1.0, 1.0, false);
                tiles_done += nt;

                while next_ms < milestones.len() && tiles_done >= milestones[next_ms] {
                    let ms_t = milestones[next_ms];
                    next_ms += 1;
                    if ms_t > eff_tiles {
                        break;
                    }
                    tr.sync_gpu_routers();
                    backend::sync();
                    let el = t0.elapsed().as_secs_f64();
                    let mb_seen = (tiles_done * tile_rows) as f64 / 1e6;
                    let kb_s = ((tiles_done * tile_rows) as f64 / 1024.0) / el.max(1e-6);
                    let b_en = eval_domain_bpb(&tr.model, &en_val, n_win_prose, 1024);
                    let b_ja = eval_domain_bpb(&tr.model, &ja_val, n_win_prose, 1024);
                    let b_cd = eval_domain_bpb(&tr.model, &cd_val, n_win_code, 1024);
                    let b_pr = (0.40 * b_en + 0.35 * b_ja) / 0.75;
                    let b_all = 0.40 * b_en + 0.35 * b_ja + 0.25 * b_cd;
                    println!(
                        "    [LONG {:>5}t ({:>5.2} MB, upd={:>4})] lr={:.2e} | {:>5.1} KB/s | All={:.4} Prose={:.4} (EN={:.4} JA={:.4} Code={:.4}) | c1={:.2} c2={:.2}",
                        tiles_done, mb_seen, st + 1, cur_lr, kb_s, b_all, b_pr, b_en, b_ja, b_cd, tr.last_c1_bytes, tr.last_c2_bytes
                    );
                    let _ = io::stdout().flush();
                }
            }
        }
    }

    println!("\n[REV9 SUITE 4 AUDIT COMPLETE]");
    let _ = io::stdout().flush();
}
