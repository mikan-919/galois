#[allow(unused_imports)]
use super::*;

fn p_two_sided_t_s4(t_abs: f64, df: usize) -> f64 {
    if t_abs <= 0.0 {
        return 1.0;
    }
    let d = df as f64;
    let x = d / (d + t_abs * t_abs);
    let a = 0.5 * d;
    let beta_a_half = if df % 2 == 0 {
        let mut b = 2.0f64;
        let mut k = 1usize;
        while k < df / 2 {
            let kf = k as f64;
            b *= kf / (kf + 0.5);
            k += 1;
        }
        b
    } else {
        let mut b = std::f64::consts::PI;
        let mut k = 0usize;
        while 2 * k + 1 < df {
            let af = (k as f64) + 0.5;
            b *= af / (af + 0.5);
            k += 1;
        }
        b
    };
    let mut sum = 0.0f64;
    let mut coeff = 1.0f64;
    for n in 0..200 {
        let term = coeff / (a + (n as f64));
        sum += term;
        if term <= sum * 1e-15 {
            break;
        }
        let nf = n as f64;
        coeff *= ((0.5 + nf) / (1.0 + nf)) * x;
    }
    ((x.powf(a) * sum) / beta_a_half).clamp(0.0, 1.0)
}

fn mean_sd_s4(v: &[f64]) -> (f64, f64) {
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

fn paired_t4_s4(ref_v: &[f64], row_v: &[f64]) -> (f64, f64, f64, f64, f64, f64, usize) {
    let n = ref_v.len().min(row_v.len());
    assert_eq!(n, 5);
    let d: Vec<f64> = (0..n).map(|i| ref_v[i] - row_v[i]).collect();
    let (m, sd) = mean_sd_s4(&d);
    let se = sd / (n as f64).sqrt();
    let t = if se > 1e-15 { m / se } else { 0.0 };
    let tc = 2.7764451;
    let p = p_two_sided_t_s4(t.abs(), 4);
    let wins = d.iter().filter(|&&x| x < 0.0).count();
    (m, sd, t, p, m - tc * se, m + tc * se, wins)
}

fn visit_opt1d(o: &mut Opt1D, f: &mut dyn FnMut(&mut Buf)) {
    f(&mut o.m);
    f(&mut o.v);
}

fn visit_opt2d(o: &mut Opt2D, f: &mut dyn FnMut(&mut Buf)) {
    f(&mut o.m);
    f(&mut o.v);
}

fn visit_local_opt(lo: &mut LocalOpt, f: &mut dyn FnMut(&mut Buf)) {
    visit_opt1d(&mut lo.norm1, f);
    visit_opt2d(&mut lo.qkv_w, f);
    visit_opt1d(&mut lo.q_norm, f);
    visit_opt1d(&mut lo.k_norm, f);
    visit_opt2d(&mut lo.ks_w, f);
    visit_opt2d(&mut lo.gate_w, f);
    visit_opt2d(&mut lo.out_proj_w, f);
    visit_opt1d(&mut lo.canon_w, f);
    visit_opt1d(&mut lo.norm2, f);
    visit_opt2d(&mut lo.w1, f);
    visit_opt2d(&mut lo.w2, f);
    visit_opt2d(&mut lo.engram_proj, f);
    visit_opt1d(&mut lo.engram_gate, f);
}

fn visit_trunk_opt(to: &mut TrunkBlockOpt, f: &mut dyn FnMut(&mut Buf)) {
    visit_opt1d(&mut to.norm1, f);
    visit_opt1d(&mut to.post_norm1, f);
    visit_opt1d(&mut to.norm2, f);
    visit_opt1d(&mut to.post_norm2, f);
    if let Some(ref mut x) = to.swa_qkv {
        visit_opt2d(x, f);
    }
    if let Some(ref mut x) = to.swa_qn {
        visit_opt1d(x, f);
    }
    if let Some(ref mut x) = to.swa_kn {
        visit_opt1d(x, f);
    }
    if let Some(ref mut x) = to.kv_ks_w {
        visit_opt2d(x, f);
    }
    if let Some(ref mut x) = to.kv_qkv {
        visit_opt2d(x, f);
    }
    if let Some(ref mut x) = to.kv_qn {
        visit_opt1d(x, f);
    }
    if let Some(ref mut x) = to.kv_kn {
        visit_opt1d(x, f);
    }
    if let Some(ref mut x) = to.kv_beta {
        visit_opt2d(x, f);
    }
    if let Some(ref mut x) = to.kv_gloc {
        visit_opt2d(x, f);
    }
    if let Some(ref mut x) = to.kv_gglb {
        visit_opt2d(x, f);
    }
    if let Some(ref mut x) = to.tpr_main {
        visit_opt2d(x, f);
    }
    if let Some(ref mut x) = to.tpr_gates {
        visit_opt2d(x, f);
    }
    if let Some(ref mut x) = to.tpr_qaks {
        visit_opt2d(x, f);
    }
    if let Some(ref mut x) = to.r_wfam {
        visit_opt1d(x, f);
    }
    if let Some(ref mut x) = to.r_bfam {
        visit_opt1d(x, f);
    }
    if let Some(ref mut x) = to.r_wkv_sh {
        visit_opt1d(x, f);
    }
    if let Some(ref mut x) = to.r_wtpr_sh {
        visit_opt1d(x, f);
    }
    if let Some(ref mut x) = to.spin_conv_w {
        visit_opt1d(x, f);
    }
    if let Some(ref mut x) = to.spin_conv_scale {
        visit_opt1d(x, f);
    }
    if let Some(ref mut x) = to.spin_w_omega {
        visit_opt2d(x, f);
    }
    visit_opt2d(&mut to.o_w, f);
    visit_opt2d(&mut to.ffn_w1, f);
    visit_opt2d(&mut to.ffn_w2, f);
}

fn for_each_trainer_state_buf_mut(tr: &mut FlagshipTrainer, mut f: impl FnMut(&mut Buf)) {
    f(&mut tr.d_mlp1_state);
    if let Some(ref mut d2) = tr.d_mlp2_state {
        f(d2);
    }
    visit_opt1d(&mut tr.o_emb, &mut f);
    for x in &mut tr.o_engram {
        visit_opt1d(x, &mut f);
    }
    visit_local_opt(&mut tr.o_enc, &mut f);
    visit_opt1d(&mut tr.o_aux_norm, &mut f);
    visit_opt2d(&mut tr.o_w_aux, &mut f);
    visit_opt1d(&mut tr.o_w_route1, &mut f);
    for x in &mut tr.o_span {
        visit_opt1d(x, &mut f);
    }
    visit_opt2d(&mut tr.o_w_span_proj, &mut f);
    visit_opt1d(&mut tr.o_span_gate, &mut f);
    visit_opt1d(&mut tr.o_pool_norm, &mut f);
    visit_opt1d(&mut tr.o_pool_scale, &mut f);
    visit_opt2d(&mut tr.o_w_up, &mut f);
    for x in &mut tr.o_mid_enc {
        visit_trunk_opt(x, &mut f);
    }
    if let Some(ref mut x) = tr.o_route2_norm {
        visit_opt1d(x, &mut f);
    }
    if let Some(ref mut x) = tr.o_w_route2 {
        visit_opt1d(x, &mut f);
    }
    for x in &mut tr.o_span2 {
        visit_opt1d(x, &mut f);
    }
    if let Some(ref mut x) = tr.o_w_span2_proj {
        visit_opt2d(x, &mut f);
    }
    if let Some(ref mut x) = tr.o_span2_gate {
        visit_opt1d(x, &mut f);
    }
    if let Some(ref mut x) = tr.o_pool2_norm {
        visit_opt1d(x, &mut f);
    }
    if let Some(ref mut x) = tr.o_pool2_scale {
        visit_opt1d(x, &mut f);
    }
    if let Some(ref mut x) = tr.o_w_up2 {
        visit_opt2d(x, &mut f);
    }
    for x in &mut tr.o_trunk {
        visit_trunk_opt(x, &mut f);
    }
    if let Some(ref mut x) = tr.o_w_down2 {
        visit_opt2d(x, &mut f);
    }
    if let Some(ref mut x) = tr.o_coarse_scale2 {
        visit_opt1d(x, &mut f);
    }
    if let Some(ref mut x) = tr.o_chunk2_pos_emb {
        visit_opt1d(x, &mut f);
    }
    for x in &mut tr.o_mid_dec {
        visit_trunk_opt(x, &mut f);
    }
    visit_opt2d(&mut tr.o_w_down, &mut f);
    visit_opt1d(&mut tr.o_coarse_scale, &mut f);
    visit_opt1d(&mut tr.o_chunk_pos_emb, &mut f);
    for x in &mut tr.o_dec {
        visit_local_opt(x, &mut f);
    }
    visit_opt2d(&mut tr.o_out_engram_proj, &mut f);
    visit_opt1d(&mut tr.o_out_engram_gate, &mut f);
    visit_opt1d(&mut tr.o_norm_f, &mut f);
    visit_opt2d(&mut tr.o_lm_head, &mut f);
}

struct LongResumeMeta {
    st_done: usize,
    tiles_done: usize,
    next_ms: usize,
    tr_step: usize,
    tau_data_cum: f64,
    rng_state: u64,
    cum_elapsed_secs: f64,
    mlp_dirty: bool,
    last_c1: f32,
    last_c2: f32,
}

fn save_long_trainer_ckpt(prefix: &str, tr: &mut FlagshipTrainer, meta: &LongResumeMeta) {
    tr.sync_gpu_routers();
    let model_tmp = format!("{}.model.tmp", prefix);
    let model_dst = format!("{}.model.galois", prefix);
    tr.model
        .save_weights(&model_tmp, meta.st_done, 0.0)
        .expect("save model weights");
    fs::rename(&model_tmp, &model_dst).expect("rename model ckpt");

    let opt_tmp = format!("{}.opt.tmp", prefix);
    let opt_dst = format!("{}.opt.bin", prefix);
    {
        let f = File::create(&opt_tmp).expect("create opt tmp");
        let mut w = BufWriter::with_capacity(16 * 1024 * 1024, f);
        for_each_trainer_state_buf_mut(tr, |b| {
            let v = b.to_vec();
            let len = v.len() as u64;
            w.write_all(&len.to_le_bytes()).unwrap();
            let raw: &[u8] =
                unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
            w.write_all(raw).unwrap();
        });
        w.flush().unwrap();
    }
    fs::rename(&opt_tmp, &opt_dst).expect("rename opt ckpt");

    let meta_tmp = format!("{}.meta.tmp", prefix);
    let meta_dst = format!("{}.meta.txt", prefix);
    let meta_s = format!(
        "{} {} {} {} {:016x} {} {:016x} {} {:08x} {:08x}\n",
        meta.st_done,
        meta.tiles_done,
        meta.next_ms,
        meta.tr_step,
        meta.tau_data_cum.to_bits(),
        meta.rng_state,
        meta.cum_elapsed_secs.to_bits(),
        if meta.mlp_dirty { 1 } else { 0 },
        meta.last_c1.to_bits(),
        meta.last_c2.to_bits()
    );
    fs::write(&meta_tmp, meta_s.as_bytes()).unwrap();
    fs::rename(&meta_tmp, &meta_dst).unwrap();
}

fn load_long_trainer_ckpt(prefix: &str, tr: &mut FlagshipTrainer) -> Option<LongResumeMeta> {
    let meta_dst = format!("{}.meta.txt", prefix);
    let model_dst = format!("{}.model.galois", prefix);
    let opt_dst = format!("{}.opt.bin", prefix);
    let raw_m = fs::read_to_string(&meta_dst).ok()?;
    let t: Vec<&str> = raw_m.split_whitespace().collect();
    if t.len() < 10 {
        return None;
    }
    let st_done: usize = t[0].parse().ok()?;
    let tiles_done: usize = t[1].parse().ok()?;
    let next_ms: usize = t[2].parse().ok()?;
    let tr_step: usize = t[3].parse().ok()?;
    let tau_bits = u64::from_str_radix(t[4], 16).ok()?;
    let rng_state: u64 = t[5].parse().ok()?;
    let el_bits = u64::from_str_radix(t[6], 16).ok()?;
    let mlp_dirty = t[7] == "1";
    let c1_bits = u32::from_str_radix(t[8], 16).ok()?;
    let c2_bits = u32::from_str_radix(t[9], 16).ok()?;

    let (loaded_m, _, _) = FlagshipModel::load_weights(&model_dst).ok()?;
    for tb in loaded_m
        .mid_enc_blocks
        .iter()
        .chain(loaded_m.trunk_blocks.iter())
        .chain(loaded_m.mid_dec_blocks.iter())
    {
        if tb.is_moe {
            tb.fwd_tick.set(st_done);
        }
    }
    tr.model = loaded_m;
    backend::invalidate_multi_w_cache();

    let file = File::open(&opt_dst).ok()?;
    let mut r = BufReader::with_capacity(16 * 1024 * 1024, file);
    for_each_trainer_state_buf_mut(tr, |b| {
        let mut lb = [0u8; 8];
        r.read_exact(&mut lb).expect("read opt len");
        let len = u64::from_le_bytes(lb) as usize;
        assert_eq!(len, b.len(), "opt buf len mismatch");
        let mut v = vec![0.0f32; len];
        let raw: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, len * 4) };
        r.read_exact(raw).expect("read opt payload");
        *b = Buf::from_slice(&v);
    });

    tr.step = tr_step;
    tr.tau_data_cum = f64::from_bits(tau_bits);
    tr.mlp_gpu_dirty = true;
    tr.last_c1_bytes = f32::from_bits(c1_bits);
    tr.last_c2_bytes = f32::from_bits(c2_bits);

    Some(LongResumeMeta {
        st_done,
        tiles_done,
        next_ms,
        tr_step,
        tau_data_cum: tr.tau_data_cum,
        rng_state,
        cum_elapsed_secs: f64::from_bits(el_bits),
        mlp_dirty,
        last_c1: tr.last_c1_bytes,
        last_c2: tr.last_c2_bytes,
    })
}

fn atomic_write_s4(path: &str, content: &str) {
    let tmp = format!("{}.tmp.{}", path, std::process::id());
    fs::write(&tmp, content.as_bytes()).unwrap();
    fs::rename(&tmp, path).unwrap();
}

#[derive(Clone, Copy)]
struct S4Rev11Cell {
    name: &'static str,
    use_rc: bool,
    rc_mode: i32,
    k1d: f32,
    lr_mult: f32,
    fixed_dtau: Option<f32>,
    per_stage_clk: bool,
    dyn_k: i32,
}

fn s4_4t_aligned_cells() -> &'static [S4Rev11Cell] {
    &[
        S4Rev11Cell {
            name: "4T 1D-Comp(i):  2D-Dyn + 1D Unscaled (1.0x, rc=23)",
            use_rc: true,
            rc_mode: 23,
            k1d: 1.0,
            lr_mult: 1.0,
            fixed_dtau: None,
            per_stage_clk: false,
            dyn_k: 0,
        },
        S4Rev11Cell {
            name: "4T 1D-Comp(ii): 2D-Dyn + 1D LR-Only Sqrt(4) (rc24)",
            use_rc: true,
            rc_mode: 24,
            k1d: 4.0,
            lr_mult: 1.0,
            fixed_dtau: None,
            per_stage_clk: false,
            dyn_k: 0,
        },
        S4Rev11Cell {
            name: "4T 1D-Comp(iii) CANONICAL: 2D-Dyn+1D-Malladi(rc22)",
            use_rc: true,
            rc_mode: 22,
            k1d: 4.0,
            lr_mult: 1.0,
            fixed_dtau: None,
            per_stage_clk: false,
            dyn_k: 0,
        },
    ]
}

fn s4_dyn_20s_cells() -> &'static [S4Rev11Cell] {
    &[
        S4Rev11Cell {
            name: "20s NorMuon Static 2.00x + H-Net App.C            ",
            use_rc: false,
            rc_mode: 0,
            k1d: 1.0,
            lr_mult: 2.0,
            fixed_dtau: None,
            per_stage_clk: false,
            dyn_k: 0,
        },
        S4Rev11Cell {
            name: "20s NorMuon Dynamic Sqrt(n_t) + H-Net App.C       ",
            use_rc: false,
            rc_mode: 0,
            k1d: 1.0,
            lr_mult: 1.0,
            fixed_dtau: None,
            per_stage_clk: false,
            dyn_k: 1,
        },
        S4Rev11Cell {
            name: "20s Token-Sum + Sqrt(n_t) (rc=10) + H-Net App.C   ",
            use_rc: true,
            rc_mode: 10,
            k1d: 1.0,
            lr_mult: 1.0,
            fixed_dtau: None,
            per_stage_clk: false,
            dyn_k: 0,
        },
        S4Rev11Cell {
            name: "20s Malladi Static Mean-dtau=2.70 + H-Net App.C   ",
            use_rc: true,
            rc_mode: 8,
            k1d: 2.70,
            lr_mult: 1.0,
            fixed_dtau: Some(2.70),
            per_stage_clk: false,
            dyn_k: 0,
        },
        S4Rev11Cell {
            name: "20s 1D-Comp(i):  2D-Dyn + 1D Unscaled (1.0x,rc=23)",
            use_rc: true,
            rc_mode: 23,
            k1d: 1.0,
            lr_mult: 1.0,
            fixed_dtau: None,
            per_stage_clk: false,
            dyn_k: 0,
        },
        S4Rev11Cell {
            name: "20s 1D-Comp(ii): 2D-Dyn + 1D LR-Only Sqrt(2.7)(24)",
            use_rc: true,
            rc_mode: 24,
            k1d: 2.70,
            lr_mult: 1.0,
            fixed_dtau: None,
            per_stage_clk: false,
            dyn_k: 0,
        },
        S4Rev11Cell {
            name: "20s 1D-Comp(iii) CANONICAL: 2D-Dyn+1D-Mal(2.7)(22)",
            use_rc: true,
            rc_mode: 22,
            k1d: 2.70,
            lr_mult: 1.0,
            fixed_dtau: None,
            per_stage_clk: false,
            dyn_k: 0,
        },
        S4Rev11Cell {
            name: "20s Online RC-Muon: 2D-Dyn + 1D Causal(tau/t,rc21)",
            use_rc: true,
            rc_mode: 21,
            k1d: 2.70,
            lr_mult: 1.0,
            fixed_dtau: None,
            per_stage_clk: false,
            dyn_k: 0,
        },
        S4Rev11Cell {
            name: "20s 1D-Comp(iv): 1D+2D Dynamic RC-Muon (dtau,rc=8)",
            use_rc: true,
            rc_mode: 8,
            k1d: 1.0,
            lr_mult: 1.0,
            fixed_dtau: None,
            per_stage_clk: false,
            dyn_k: 0,
        },
        S4Rev11Cell {
            name: "20s Canonical RC-Muon + Opt Persistence (rc=25)   ",
            use_rc: true,
            rc_mode: 25,
            k1d: 2.70,
            lr_mult: 1.0,
            fixed_dtau: None,
            per_stage_clk: false,
            dyn_k: 0,
        },
    ]
}

fn load_s4_grid_ckpt(path: &str) -> (String, std::collections::HashMap<(usize, usize), [f64; 6]>) {
    let mut map = std::collections::HashMap::new();
    let mut clean = String::new();
    if let Ok(raw) = fs::read_to_string(path) {
        for line in raw.lines() {
            let t: Vec<&str> = line.split_whitespace().collect();
            if t.len() == 8 {
                if let (Ok(si), Ok(ri), Ok(kbs), Ok(en), Ok(ja), Ok(cd), Ok(pr), Ok(al)) = (
                    t[0].parse(),
                    t[1].parse(),
                    t[2].parse(),
                    t[3].parse(),
                    t[4].parse(),
                    t[5].parse(),
                    t[6].parse(),
                    t[7].parse(),
                ) {
                    if map.insert((si, ri), [kbs, en, ja, cd, pr, al]).is_none() {
                        clean.push_str(line);
                        clean.push('\n');
                    }
                }
            }
        }
    }
    (clean, map)
}

pub fn run_rc_muon_rev11_arena(args: &[String]) {
    let mode = args.first().map(|s| s.as_str()).unwrap_or("--help");
    let ckpt_dir = "/tmp/rev11_s4_ckpt";
    let _ = fs::create_dir_all(ckpt_dir);

    let tier = String::from("2stage_tiny");
    let base_lr = 1.00e-3f32;
    let home_dir = std::env::var("HOME").unwrap_or_else(|_| String::from("."));
    let rc_dir = std::env::var("GALOIS_RC_CORPUS_DIR").ok();
    let en_path = rc_dir
        .as_ref()
        .map(|d| format!("{}/en_train.utf8", d))
        .filter(|p| Path::new(p).exists())
        .unwrap_or_else(|| format!("{}/.hyph/data/train.bin", home_dir));
    let val_en_path = rc_dir
        .as_ref()
        .map(|d| format!("{}/en_val.utf8", d))
        .filter(|p| Path::new(p).exists())
        .unwrap_or_else(|| format!("{}/.hyph/data/val.bin", home_dir));
    let ja_tr_path = rc_dir
        .as_ref()
        .map(|d| format!("{}/ja_train.utf8", d))
        .filter(|p| Path::new(p).exists())
        .unwrap_or_else(|| String::from("data/flagship/ja_train.utf8"));
    let cd_tr_path = rc_dir
        .as_ref()
        .map(|d| format!("{}/code_train.utf8", d))
        .filter(|p| Path::new(p).exists())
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
    let batch = 8usize;
    let seq = 1024usize;
    let tile_rows = batch * seq;

    match mode {
        "--verify-long-ckpt" => {
            set_s4_static_1d_kappa(3.0);
            let test_pref = format!("{}/verify_ckpt_test", ckpt_dir);
            let mut rng1 = Rng::new(20261214);
            let mut xb = vec![0usize; 2 * tile_rows];
            let mut yb = vec![0usize; 2 * tile_rows];
            backend::clear_pool();
            let mut tr_a = FlagshipTrainer::new(FlagshipModel::new(cfg.clone(), 42), true, true);
            tr_a.enable_rc_muon_ex(tile_rows, 22, 2);

            backend::clear_pool();
            let mut tr_b = FlagshipTrainer::new(FlagshipModel::new(cfg.clone(), 42), true, true);
            tr_b.enable_rc_muon_ex(tile_rows, 22, 2);
            let mut rng2 = Rng::new(20261214);

            for st in 0..6usize {
                let nt = if st % 2 == 0 { 1 } else { 2 };
                for g_bi in 0..(nt * batch) {
                    sample_mem_window(
                        &en_val,
                        seq,
                        &mut rng1,
                        &mut xb[g_bi * seq..(g_bi + 1) * seq],
                        &mut yb[g_bi * seq..(g_bi + 1) * seq],
                    );
                }
                tr_a.toll_warmup_frac = 0.5;
                tr_a.zero_grad();
                backend::fast_loss_reset();
                let _ = tr_a.forward_backward_tiled_core(
                    &xb[..nt * tile_rows],
                    &yb[..nt * tile_rows],
                    nt,
                    batch,
                    seq,
                    1.0,
                    true,
                    true,
                );
                let _ = tr_a.step_opt_ex(base_lr, 0.05, 1.0, 1.0, false);
            }
            tr_a.sync_gpu_routers();

            for st in 0..3usize {
                let nt = if st % 2 == 0 { 1 } else { 2 };
                for g_bi in 0..(nt * batch) {
                    sample_mem_window(
                        &en_val,
                        seq,
                        &mut rng2,
                        &mut xb[g_bi * seq..(g_bi + 1) * seq],
                        &mut yb[g_bi * seq..(g_bi + 1) * seq],
                    );
                }
                tr_b.toll_warmup_frac = 0.5;
                tr_b.zero_grad();
                backend::fast_loss_reset();
                let _ = tr_b.forward_backward_tiled_core(
                    &xb[..nt * tile_rows],
                    &yb[..nt * tile_rows],
                    nt,
                    batch,
                    seq,
                    1.0,
                    true,
                    true,
                );
                let _ = tr_b.step_opt_ex(base_lr, 0.05, 1.0, 1.0, false);
            }
            let meta = LongResumeMeta {
                st_done: 3,
                tiles_done: 4,
                next_ms: 0,
                tr_step: tr_b.step,
                tau_data_cum: tr_b.tau_data_cum,
                rng_state: rng2.state(),
                cum_elapsed_secs: 1.0,
                mlp_dirty: tr_b.mlp_gpu_dirty,
                last_c1: tr_b.last_c1_bytes,
                last_c2: tr_b.last_c2_bytes,
            };
            save_long_trainer_ckpt(&test_pref, &mut tr_b, &meta);

            backend::clear_pool();
            let mut tr_c = FlagshipTrainer::new(FlagshipModel::new(cfg.clone(), 42), true, true);
            tr_c.enable_rc_muon_ex(tile_rows, 22, 2);
            let loaded = load_long_trainer_ckpt(&test_pref, &mut tr_c).expect("load verify ckpt");
            let mut rng3 = Rng::from_state(loaded.rng_state);
            for st in 3..6usize {
                let nt = if st % 2 == 0 { 1 } else { 2 };
                for g_bi in 0..(nt * batch) {
                    sample_mem_window(
                        &en_val,
                        seq,
                        &mut rng3,
                        &mut xb[g_bi * seq..(g_bi + 1) * seq],
                        &mut yb[g_bi * seq..(g_bi + 1) * seq],
                    );
                }
                tr_c.toll_warmup_frac = 0.5;
                tr_c.zero_grad();
                backend::fast_loss_reset();
                let _ = tr_c.forward_backward_tiled_core(
                    &xb[..nt * tile_rows],
                    &yb[..nt * tile_rows],
                    nt,
                    batch,
                    seq,
                    1.0,
                    true,
                    true,
                );
                let _ = tr_c.step_opt_ex(base_lr, 0.05, 1.0, 1.0, false);
            }
            tr_c.sync_gpu_routers();

            let mut wa = Vec::new();
            let mut wc = Vec::new();
            tr_a.model.collect_weights(&mut wa);
            tr_c.model.collect_weights(&mut wc);
            let mut diff_w = 0usize;
            let mut tot_w = 0usize;
            for (ba, bc) in wa.into_iter().zip(wc.into_iter()) {
                let va = ba.to_vec();
                let vc = bc.to_vec();
                tot_w += va.len();
                diff_w += va
                    .iter()
                    .zip(&vc)
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count();
            }
            println!(
                "  [VERIFY-LONG-CKPT] 6-step continuous vs 3+3 save/reload: differing_weight_bits = {} / {}",
                diff_w, tot_w
            );
            assert_eq!(diff_w, 0, "Long checkpoint save/reload was not bit-exact!");
            set_s4_static_1d_kappa(1.0);
        }

        "--4t-auto" => {
            let soft_budget: f64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(230.0);
            let t_global = Instant::now();
            let p_ckpt = format!("{}/s4_4t.txt", ckpt_dir);
            let (mut buf, mut done) = load_s4_grid_ckpt(&p_ckpt);
            let rows = s4_4t_aligned_cells();
            let total_tiles = 400usize;
            let total_bytes = total_tiles * tile_rows;
            let n_tiles_4t = 4usize;
            let n_steps_4t = total_tiles / n_tiles_4t;
            let step_bytes_4t = n_tiles_4t * tile_rows;

            let mut cells_ran = 0usize;
            let mut last_secs = 30.0f64;

            for s_idx in 0..5usize {
                if (0..rows.len()).all(|ri| done.contains_key(&(s_idx, ri))) {
                    continue;
                }
                let init_seed = 42u64 + (s_idx as u64);
                let stream_seed = 20261214u64 + (s_idx as u64);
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

                for (ri, c) in rows.iter().enumerate() {
                    if done.contains_key(&(s_idx, ri)) {
                        continue;
                    }
                    let est = (last_secs * 1.25).max(34.0);
                    if cells_ran > 0 && t_global.elapsed().as_secs_f64() + est > soft_budget {
                        println!(
                            "[REV11_S4_4T_STOP] done={}/{} cells_ran={} elapsed={:.1}s/{:.1}s",
                            done.len(),
                            5 * rows.len(),
                            cells_ran,
                            t_global.elapsed().as_secs_f64(),
                            soft_budget
                        );
                        set_s4_static_1d_kappa(1.0);
                        return;
                    }
                    set_s4_static_1d_kappa(c.k1d);
                    backend::clear_pool();
                    let mut tr = FlagshipTrainer::new(
                        FlagshipModel::new(cfg.clone(), init_seed),
                        true,
                        true,
                    );
                    if c.use_rc {
                        tr.enable_rc_muon_ex(tile_rows, c.rc_mode, 2);
                    } else {
                        tr.stage_mod_kind = 2;
                    }
                    tr.fixed_dtau_override = c.fixed_dtau;
                    tr.per_stage_chunk_clock = c.per_stage_clk;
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
                    last_secs = dt + 1.5;
                    cells_ran += 1;
                    let line = format!(
                        "{} {} {:.4} {:.8} {:.8} {:.8} {:.8} {:.8}\n",
                        s_idx, ri, kb_s, b_en, b_ja, b_cd, b_pr, b_all
                    );
                    buf.push_str(&line);
                    done.insert((s_idx, ri), [kb_s, b_en, b_ja, b_cd, b_pr, b_all]);
                    atomic_write_s4(&p_ckpt, &buf);
                    println!(
                        "  [4T S{}/5] [{}] {} | {:>5.1} KB/s | All={:.4} Pr={:.4} (EN={:.4} JA={:.4} Cd={:.4}) ({:.1}s, el={:.1}s)",
                        s_idx + 1,
                        ri,
                        c.name,
                        kb_s,
                        b_all,
                        b_pr,
                        b_en,
                        b_ja,
                        b_cd,
                        dt,
                        t_global.elapsed().as_secs_f64()
                    );
                    let _ = io::stdout().flush();
                }
            }
            set_s4_static_1d_kappa(1.0);
            println!(
                "[REV11_S4_4T_COMPLETE] done={}/{}",
                done.len(),
                5 * rows.len()
            );
            print_s4_grid_summary(
                "SUITE 4A: 5-SEED 4-TILE ALIGNED 1D COMPANION AUDIT",
                &p_ckpt,
                rows,
                2,
            );
        }

        "--4t-summary" => {
            let p_ckpt = format!("{}/s4_4t.txt", ckpt_dir);
            print_s4_grid_summary(
                "SUITE 4A: 5-SEED 4-TILE ALIGNED 1D COMPANION AUDIT",
                &p_ckpt,
                s4_4t_aligned_cells(),
                2,
            );
        }

        "--dyn-auto" => {
            let soft_budget: f64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(250.0);
            let t_global = Instant::now();
            let p_ckpt = format!("{}/s4_20s.txt", ckpt_dir);
            let (mut buf, mut done) = load_s4_grid_ckpt(&p_ckpt);
            let rows = s4_dyn_20s_cells();
            let total_tiles = 400usize;
            let total_bytes = total_tiles * tile_rows;
            let wall_secs = 20.0f64;
            let max_tiles = 6usize;
            let core_tokens = 2048usize;

            let mut cells_ran = 0usize;
            let mut last_secs = 22.0f64;

            for s_idx in 0..5usize {
                if (0..rows.len()).all(|ri| done.contains_key(&(s_idx, ri))) {
                    continue;
                }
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

                for (ri, c) in rows.iter().enumerate() {
                    if done.contains_key(&(s_idx, ri)) {
                        continue;
                    }
                    let est = (last_secs * 1.20).max(25.0);
                    if cells_ran > 0 && t_global.elapsed().as_secs_f64() + est > soft_budget {
                        println!(
                            "[REV11_S4_20S_STOP] done={}/{} cells_ran={} elapsed={:.1}s/{:.1}s",
                            done.len(),
                            5 * rows.len(),
                            cells_ran,
                            t_global.elapsed().as_secs_f64(),
                            soft_budget
                        );
                        set_s4_static_1d_kappa(1.0);
                        return;
                    }
                    set_s4_static_1d_kappa(c.k1d);
                    backend::clear_pool();
                    let mut tr = FlagshipTrainer::new(
                        FlagshipModel::new(cfg.clone(), init_seed),
                        true,
                        true,
                    );
                    if c.use_rc {
                        tr.enable_rc_muon_ex(tile_rows, c.rc_mode, 2);
                    } else {
                        tr.stage_mod_kind = 2;
                    }
                    tr.fixed_dtau_override = c.fixed_dtau;
                    tr.per_stage_chunk_clock = c.per_stage_clk;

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
                    last_secs = dt + 1.8;
                    cells_ran += 1;
                    let line = format!(
                        "{} {} {:.4} {:.8} {:.8} {:.8} {:.8} {:.8}\n",
                        s_idx, ri, kb_s, b_en, b_ja, b_cd, b_pr, b_all
                    );
                    buf.push_str(&line);
                    done.insert((s_idx, ri), [kb_s, b_en, b_ja, b_cd, b_pr, b_all]);
                    atomic_write_s4(&p_ckpt, &buf);
                    println!(
                        "  [20s S{}/5] [{}] {} | steps={:>3} {:>5.1} KB/s | All={:.4} Pr={:.4} (EN={:.4} JA={:.4} Cd={:.4}) (el={:.1}s)",
                        s_idx + 1,
                        ri,
                        c.name,
                        tr.step,
                        kb_s,
                        b_all,
                        b_pr,
                        b_en,
                        b_ja,
                        b_cd,
                        t_global.elapsed().as_secs_f64()
                    );
                    let _ = io::stdout().flush();
                }
            }
            set_s4_static_1d_kappa(1.0);
            println!(
                "[REV11_S4_20S_COMPLETE] done={}/{}",
                done.len(),
                5 * rows.len()
            );
            print_s4_grid_summary(
                "SUITE 4B: 5-SEED 20s DYNAMIC CORE UNIFIED AUDIT",
                &p_ckpt,
                rows,
                6,
            );
        }

        "--dyn-summary" => {
            let p_ckpt = format!("{}/s4_20s.txt", ckpt_dir);
            print_s4_grid_summary(
                "SUITE 4B: 5-SEED 20s DYNAMIC CORE UNIFIED AUDIT",
                &p_ckpt,
                s4_dyn_20s_cells(),
                6,
            );
        }

        "--long-auto" => {
            let tag = args.get(1).map(|s| s.as_str()).unwrap_or("can22");
            let soft_budget: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(240.0);
            let (cname, rc_m, k1d) = match tag {
                "can22" => (
                    "Long-30x CANONICAL RC-Muon (2D-Dyn + 1D-Malladi k=3.0, rc=22)",
                    22i32,
                    3.0f32,
                ),
                "onl21" => (
                    "Long-30x ONLINE RC-Muon (2D-Dyn + 1D-CausalMean tau/t, rc=21)",
                    21i32,
                    3.0f32,
                ),
                "unsc23" => (
                    "Long-30x 1D-Comp(i) (2D-Dyn + 1D-Unscaled k=1.0, rc=23)     ",
                    23i32,
                    1.0f32,
                ),
                "lr24" => (
                    "Long-30x 1D-Comp(ii) (2D-Dyn + 1D-LR-Only Sqrt(3), rc=24)   ",
                    24i32,
                    3.0f32,
                ),
                "pers25" => (
                    "Long-30x Canonical + Opt Persistence (2D-Pers+1D-Mal3, rc=25)",
                    25i32,
                    3.0f32,
                ),
                _ => panic!("unknown long curve tag: {}", tag),
            };

            let mr_sched = [1usize, 6, 1, 4];
            let eff_tiles = 12000usize;
            let n_updates = 4000usize;
            let milestones: &[usize] = &[400, 2400, 4800, 7200, 9600, 12000];

            let pref = format!("{}/long_{}", ckpt_dir, tag);
            let log_path = format!("{}.milestones.txt", pref);

            set_s4_static_1d_kappa(k1d);
            backend::clear_pool();
            let mut tr = FlagshipTrainer::new(FlagshipModel::new(cfg.clone(), 42), true, true);
            tr.enable_rc_muon_ex(tile_rows, rc_m, 2);

            let (mut st_cur, mut tiles_done, mut next_ms, mut rng_s, cum_el) =
                if let Some(m) = load_long_trainer_ckpt(&pref, &mut tr) {
                    println!(
                        "  [LONG RESUME `{}`] resumed at upd={}/{} ({} tiles, cum_el={:.1}s)",
                        tag, m.st_done, n_updates, m.tiles_done, m.cum_elapsed_secs
                    );
                    (
                        m.st_done,
                        m.tiles_done,
                        m.next_ms,
                        Rng::from_state(m.rng_state),
                        m.cum_elapsed_secs,
                    )
                } else {
                    println!("  [LONG START `{}`] {}", tag, cname);
                    (0usize, 0usize, 0usize, Rng::new(20261214), 0.0f64)
                };
            let _ = io::stdout().flush();

            if st_cur >= n_updates {
                println!("  [LONG `{}` ALREADY COMPLETE (4000/4000 updates)]", tag);
                if let Ok(s) = fs::read_to_string(&log_path) {
                    print!("{}", s);
                }
                set_s4_static_1d_kappa(1.0);
                return;
            }

            let mut x_buf = vec![0usize; 6 * tile_rows];
            let mut y_buf = vec![0usize; 6 * tile_rows];
            backend::sync();
            let t_chunk = Instant::now();
            let mut steps_in_chunk = 0usize;

            while st_cur < n_updates {
                // Check soft budget every 20 updates (~4.5s), leaving 15s headroom for checkpoint flush
                if steps_in_chunk > 0
                    && steps_in_chunk % 20 == 0
                    && t_chunk.elapsed().as_secs_f64() + 18.0 > soft_budget
                {
                    backend::sync();
                    let chunk_el = t_chunk.elapsed().as_secs_f64();
                    let meta = LongResumeMeta {
                        st_done: st_cur,
                        tiles_done,
                        next_ms,
                        tr_step: tr.step,
                        tau_data_cum: tr.tau_data_cum,
                        rng_state: rng_s.state(),
                        cum_elapsed_secs: cum_el + chunk_el,
                        mlp_dirty: tr.mlp_gpu_dirty,
                        last_c1: tr.last_c1_bytes,
                        last_c2: tr.last_c2_bytes,
                    };
                    save_long_trainer_ckpt(&pref, &mut tr, &meta);
                    println!(
                        "[REV11_LONG_CHUNK_SAVED] tag={} upd={}/{} tiles={}/{} chunk_steps={} chunk_el={:.1}s/{:.1}s",
                        tag,
                        st_cur,
                        n_updates,
                        tiles_done,
                        eff_tiles,
                        steps_in_chunk,
                        t_chunk.elapsed().as_secs_f64(),
                        soft_budget
                    );
                    let _ = io::stdout().flush();
                    set_s4_static_1d_kappa(1.0);
                    return;
                }

                let nt = mr_sched[st_cur % 4];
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
                let peak = base_lr;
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
                st_cur += 1;
                steps_in_chunk += 1;

                while next_ms < milestones.len() && tiles_done >= milestones[next_ms] {
                    next_ms += 1;
                    tr.sync_gpu_routers();
                    backend::sync();
                    let tot_el = cum_el + t_chunk.elapsed().as_secs_f64();
                    let mb_seen = (tiles_done * tile_rows) as f64 / 1e6;
                    let kb_s = ((tiles_done * tile_rows) as f64 / 1024.0) / tot_el.max(1e-6);
                    let b_en = eval_domain_bpb(&tr.model, &en_val, n_win_prose, 1024);
                    let b_ja = eval_domain_bpb(&tr.model, &ja_val, n_win_prose, 1024);
                    let b_cd = eval_domain_bpb(&tr.model, &cd_val, n_win_code, 1024);
                    let b_pr = (0.40 * b_en + 0.35 * b_ja) / 0.75;
                    let b_all = 0.40 * b_en + 0.35 * b_ja + 0.25 * b_cd;
                    let line = format!(
                        "    [LONG {} {:>5}t ({:>5.2} MB, upd={:>4})] lr={:.2e} | {:>5.1} KB/s | All={:.4} Prose={:.4} (EN={:.4} JA={:.4} Code={:.4}) | c1={:.2} c2={:.2}\n",
                        tag, tiles_done, mb_seen, st_cur, cur_lr, kb_s, b_all, b_pr, b_en, b_ja, b_cd, tr.last_c1_bytes, tr.last_c2_bytes
                    );
                    print!("{}", line);
                    let _ = io::stdout().flush();
                    let mut prev = fs::read_to_string(&log_path).unwrap_or_default();
                    prev.push_str(&line);
                    atomic_write_s4(&log_path, &prev);
                }
            }

            backend::sync();
            let chunk_el = t_chunk.elapsed().as_secs_f64();
            let meta = LongResumeMeta {
                st_done: st_cur,
                tiles_done,
                next_ms,
                tr_step: tr.step,
                tau_data_cum: tr.tau_data_cum,
                rng_state: rng_s.state(),
                cum_elapsed_secs: cum_el + chunk_el,
                mlp_dirty: tr.mlp_gpu_dirty,
                last_c1: tr.last_c1_bytes,
                last_c2: tr.last_c2_bytes,
            };
            save_long_trainer_ckpt(&pref, &mut tr, &meta);
            println!(
                "[REV11_LONG_COMPLETE] tag={} upd={}/{} tiles={}/{} total_el={:.1}s",
                tag, st_cur, n_updates, tiles_done, eff_tiles, meta.cum_elapsed_secs
            );
            set_s4_static_1d_kappa(1.0);
        }

        "--probe-fast" => {
            let r12_dir = "/tmp/rev12_s4_ckpt";
            let _ = fs::create_dir_all(r12_dir);

            // 1) Re-evaluate existing Seed 0 Canonical terminal checkpoint to 8 decimals
            let old_s0_m = "/tmp/rev11_s4_ckpt/long_can22.model.galois";
            if Path::new(old_s0_m).exists() {
                if let Ok((m_s0, st_s0, _)) = FlagshipModel::load_weights(old_s0_m) {
                    let b_en = eval_domain_bpb(&m_s0, &en_val, n_win_prose, 1024);
                    let b_ja = eval_domain_bpb(&m_s0, &ja_val, n_win_prose, 1024);
                    let b_cd = eval_domain_bpb(&m_s0, &cd_val, n_win_code, 1024);
                    let b_pr = (0.40 * b_en + 0.35 * b_ja) / 0.75;
                    let b_all = 0.40 * b_en + 0.35 * b_ja + 0.25 * b_cd;
                    println!(
                        "  [PROBE S0 CAN22 CKPT (st={})] All={:.8} Pr={:.8} EN={:.8} JA={:.8} Cd={:.8}",
                        st_s0, b_all, b_pr, b_en, b_ja, b_cd
                    );
                    let s0_ms_dst = format!("{}/long_can22_s0.milestones.txt", r12_dir);
                    if !Path::new(&s0_ms_dst).exists() {
                        let mut out = String::new();
                        // Known Seed 0 intermediate milestones from long_can22.milestones.txt + exact 8-dec terminal
                        out.push_str("MS 403 3.30 134 2.56260000 2.45140000 2.52540000 2.51070000 2.51440000\n");
                        out.push_str("MS 2400 19.66 800 2.02340000 1.83190000 1.57830000 1.93400000 1.84510000\n");
                        out.push_str("MS 4800 39.32 1600 1.90660000 1.71880000 1.44760000 1.81890000 1.72610000\n");
                        out.push_str("MS 7200 58.98 2400 1.81830000 1.64750000 1.34580000 1.73860000 1.64040000\n");
                        out.push_str("MS 9600 78.64 3200 1.75480000 1.59340000 1.18000000 1.67950000 1.55460000\n");
                        out.push_str(&format!(
                            "MS 12000 98.30 4000 {:.8} {:.8} {:.8} {:.8} {:.8}\n",
                            b_en, b_ja, b_cd, b_pr, b_all
                        ));
                        atomic_write_s4(&s0_ms_dst, &out);
                    }
                }
            }

            // 2) Benchmark grad_ckpt=true vs grad_ckpt=false over 12 updates ([1,6,1,4]t x 3 = 36 tiles)
            let mr_sched = [1usize, 6, 1, 4];
            let mut xb = vec![0usize; 6 * tile_rows];
            let mut yb = vec![0usize; 6 * tile_rows];

            let mut run_probe =
                |use_ckpt: bool, rc_m: i32, fixed_dt: Option<f32>| -> (Vec<Vec<f32>>, f64) {
                    set_s4_static_1d_kappa(3.0);
                    backend::clear_pool();
                    let mut tr =
                        FlagshipTrainer::new(FlagshipModel::new(cfg.clone(), 42), true, use_ckpt);
                    tr.enable_rc_muon_ex(tile_rows, rc_m, 2);
                    tr.fixed_dtau_override = fixed_dt;
                    let mut rng_p = Rng::new(20261214);
                    backend::sync();
                    let t0 = Instant::now();
                    let mut t_acc = 0usize;
                    for st in 0..12usize {
                        let nt = mr_sched[st % 4];
                        for g_bi in 0..(nt * batch) {
                            sample_mem_window(
                                &en_val,
                                seq,
                                &mut rng_p,
                                &mut xb[g_bi * seq..(g_bi + 1) * seq],
                                &mut yb[g_bi * seq..(g_bi + 1) * seq],
                            );
                        }
                        let frac = (t_acc as f64) / 12000.0;
                        tr.toll_warmup_frac = (frac * 3.0).min(1.0) as f32;
                        tr.zero_grad();
                        backend::fast_loss_reset();
                        let _ = tr.forward_backward_tiled_core(
                            &xb[..nt * tile_rows],
                            &yb[..nt * tile_rows],
                            nt,
                            batch,
                            seq,
                            1.0,
                            true,
                            true,
                        );
                        let _ = tr.step_opt_ex(base_lr, 0.05, 1.0, 1.0, false);
                        t_acc += nt;
                    }
                    tr.sync_gpu_routers();
                    backend::sync();
                    let el = t0.elapsed().as_secs_f64();
                    let mut ws = Vec::new();
                    tr.model.collect_weights(&mut ws);
                    let host_ws: Vec<Vec<f32>> = ws.into_iter().map(|b| b.to_vec()).collect();
                    (host_ws, el)
                };

            let (w_ck, el_ck) = run_probe(true, 22, None);
            let (w_no, el_no) = run_probe(false, 22, None);
            let mut diff_b = 0usize;
            let mut tot_b = 0usize;
            let mut max_d = 0.0f32;
            for (va, vb) in w_ck.iter().zip(&w_no) {
                tot_b += va.len();
                for (&x, &y) in va.iter().zip(vb) {
                    if x.to_bits() != y.to_bits() {
                        diff_b += 1;
                        max_d = max_d.max((x - y).abs());
                    }
                }
            }
            let bytes_36 = (36 * tile_rows) as f64 / 1024.0;
            println!(
                "  [PROBE grad_ckpt=true vs false (12 upd, 36 tiles)] diff_bits={}/{} max_abs={:.3e} | ckpt={:.2}s ({:.1} KB/s, est 4000upd={:.0}s) vs nockpt={:.2}s ({:.1} KB/s, est 4000upd={:.0}s)",
                diff_b, tot_b, max_d,
                el_ck, bytes_36 / el_ck, el_ck * (4000.0 / 12.0),
                el_no, bytes_36 / el_no, el_no * (4000.0 / 12.0)
            );

            let (w_m22, _) = run_probe(false, 22, Some(3.0));
            let (w_m8, _) = run_probe(false, 8, Some(3.0));
            let mut diff_m = 0usize;
            let mut max_dm = 0.0f32;
            for (va, vb) in w_m22.iter().zip(&w_m8) {
                for (&x, &y) in va.iter().zip(vb) {
                    if x.to_bits() != y.to_bits() {
                        diff_m += 1;
                        max_dm = max_dm.max((x - y).abs());
                    }
                }
            }
            println!(
                "  [PROBE Malladi rc=22(fix=3,k1d=3) vs rc=8(fix=3)] diff_bits={} max_abs={:.3e}",
                diff_m, max_dm
            );
            set_s4_static_1d_kappa(1.0);
        }

        "--long3s-auto" => {
            let tag = args.get(1).map(|s| s.as_str()).unwrap_or("can22");
            let s_idx: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
            let soft_budget: f64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(360.0);
            let use_nockpt = args.iter().any(|a| a == "--fast-nockpt");
            assert!(s_idx < 3, "seed_idx must be 0, 1, or 2");

            let (cname, rc_m, fixed_dt, k1d) = match tag {
                "can22" => (
                    "CANONICAL RC-Muon (2D-Dyn + 1D-Malladi k=3.0, rc=22)",
                    22i32,
                    None,
                    3.0f32,
                ),
                "mal30" => (
                    "Malladi Static Mean-dtau=3.0 Matched (fix=3.0, k=3.0)",
                    22i32,
                    Some(3.0f32),
                    3.0f32,
                ),
                "dyn8" => (
                    "1D+2D Dynamic RC-Muon (Dynamic 1D+2D, rc=8)          ",
                    8i32,
                    None,
                    1.0f32,
                ),
                _ => panic!("unknown long3s tag: {}", tag),
            };

            let r12_dir = "/tmp/rev12_s4_ckpt";
            let _ = fs::create_dir_all(r12_dir);
            let mr_sched = [1usize, 6, 1, 4];
            let eff_tiles = 12000usize;
            let n_updates = 4000usize;
            let milestones: &[usize] = &[400, 2400, 4800, 7200, 9600, 12000];

            let init_seed = 42u64 + (s_idx as u64);
            let stream_seed = 20261214u64 + (s_idx as u64);
            let pref = format!("{}/long_{}_s{}", r12_dir, tag, s_idx);
            let ms_path = format!("{}.milestones.txt", pref);

            // Fast-path: if milestones file already has MS 12000, skip immediately
            if let Ok(existing_ms) = fs::read_to_string(&ms_path) {
                if existing_ms.lines().any(|l| l.starts_with("MS 12000 ")) {
                    println!("  [LONG3S `{}` S{}/3 ALREADY COMPLETE]", tag, s_idx + 1);
                    return;
                }
            }

            set_s4_static_1d_kappa(k1d);
            backend::clear_pool();
            let mut tr = FlagshipTrainer::new(
                FlagshipModel::new(cfg.clone(), init_seed),
                true,
                !use_nockpt,
            );
            tr.enable_rc_muon_ex(tile_rows, rc_m, 2);
            tr.fixed_dtau_override = fixed_dt;

            let (mut st_cur, mut tiles_done, mut next_ms, mut rng_s, prev_el) =
                if let Some(m) = load_long_trainer_ckpt(&pref, &mut tr) {
                    println!(
                    "  [LONG3S RESUME `{}` S{}/3 (nockpt={})] upd={}/{} ({} tiles, prev_el={:.1}s)",
                    tag,
                    s_idx + 1,
                    use_nockpt,
                    m.st_done,
                    n_updates,
                    m.tiles_done,
                    m.cum_elapsed_secs
                );
                    (
                        m.st_done,
                        m.tiles_done,
                        m.next_ms,
                        Rng::from_state(m.rng_state),
                        m.cum_elapsed_secs,
                    )
                } else {
                    println!(
                        "  [LONG3S START `{}` S{}/3 (init={}, stream={}, nockpt={})] {}",
                        tag,
                        s_idx + 1,
                        init_seed,
                        stream_seed,
                        use_nockpt,
                        cname
                    );
                    (0usize, 0usize, 0usize, Rng::new(stream_seed), 0.0f64)
                };
            let _ = io::stdout().flush();

            let mut x_buf = vec![0usize; 6 * tile_rows];
            let mut y_buf = vec![0usize; 6 * tile_rows];
            backend::sync();
            let t_chunk = Instant::now();
            let mut steps_in_chunk = 0usize;

            while st_cur < n_updates {
                if steps_in_chunk > 0
                    && steps_in_chunk % 20 == 0
                    && t_chunk.elapsed().as_secs_f64() + 18.0 > soft_budget
                {
                    backend::sync();
                    let chunk_el = t_chunk.elapsed().as_secs_f64();
                    let meta = LongResumeMeta {
                        st_done: st_cur,
                        tiles_done,
                        next_ms,
                        tr_step: tr.step,
                        tau_data_cum: tr.tau_data_cum,
                        rng_state: rng_s.state(),
                        cum_elapsed_secs: prev_el + chunk_el,
                        mlp_dirty: tr.mlp_gpu_dirty,
                        last_c1: tr.last_c1_bytes,
                        last_c2: tr.last_c2_bytes,
                    };
                    save_long_trainer_ckpt(&pref, &mut tr, &meta);
                    println!(
                        "[REV12_LONG3S_SAVED] tag={} s={} upd={}/{} tiles={}/{} chunk_steps={} el={:.1}s/{:.1}s",
                        tag, s_idx, st_cur, n_updates, tiles_done, eff_tiles, steps_in_chunk,
                        t_chunk.elapsed().as_secs_f64(), soft_budget
                    );
                    let _ = io::stdout().flush();
                    set_s4_static_1d_kappa(1.0);
                    return;
                }

                let nt = mr_sched[st_cur % 4];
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
                let peak = base_lr;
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
                st_cur += 1;
                steps_in_chunk += 1;

                while next_ms < milestones.len() && tiles_done >= milestones[next_ms] {
                    next_ms += 1;
                    tr.sync_gpu_routers();
                    backend::sync();
                    let tot_el = prev_el + t_chunk.elapsed().as_secs_f64();
                    let mb_seen = (tiles_done * tile_rows) as f64 / 1e6;
                    let kb_s = ((tiles_done * tile_rows) as f64 / 1024.0) / tot_el.max(1e-6);
                    let b_en = eval_domain_bpb(&tr.model, &en_val, n_win_prose, 1024);
                    let b_ja = eval_domain_bpb(&tr.model, &ja_val, n_win_prose, 1024);
                    let b_cd = eval_domain_bpb(&tr.model, &cd_val, n_win_code, 1024);
                    let b_pr = (0.40 * b_en + 0.35 * b_ja) / 0.75;
                    let b_all = 0.40 * b_en + 0.35 * b_ja + 0.25 * b_cd;
                    println!(
                        "    [LONG3S {} S{}/3 {:>5}t ({:>5.2} MB, upd={:>4})] lr={:.2e} | {:>5.1} KB/s | All={:.4} Pr={:.4} (EN={:.4} JA={:.4} Cd={:.4}) | c1={:.2} c2={:.2}",
                        tag, s_idx + 1, tiles_done, mb_seen, st_cur, cur_lr, kb_s, b_all, b_pr, b_en, b_ja, b_cd, tr.last_c1_bytes, tr.last_c2_bytes
                    );
                    let _ = io::stdout().flush();
                    let ms_line = format!(
                        "MS {} {:.2} {} {:.8} {:.8} {:.8} {:.8} {:.8}\n",
                        tiles_done, mb_seen, st_cur, b_en, b_ja, b_cd, b_pr, b_all
                    );
                    let mut prev = fs::read_to_string(&ms_path).unwrap_or_default();
                    prev.push_str(&ms_line);
                    atomic_write_s4(&ms_path, &prev);
                }
            }

            // Free huge intermediate opt/model ckpt files once 12000t is done to keep /tmp tidy
            let _ = fs::remove_file(format!("{}.opt.bin", pref));
            let _ = fs::remove_file(format!("{}.model.galois", pref));
            let _ = fs::remove_file(format!("{}.meta.txt", pref));
            let tot_el = prev_el + t_chunk.elapsed().as_secs_f64();
            println!(
                "[REV12_LONG3S_COMPLETE] tag={} s={} upd={}/{} tiles={}/{} total_el={:.1}s",
                tag, s_idx, st_cur, n_updates, tiles_done, eff_tiles, tot_el
            );
            set_s4_static_1d_kappa(1.0);
        }

        "--long3s-summary" => {
            let r12_dir = "/tmp/rev12_s4_ckpt";
            println!("\n==========================================================================================");
            println!("  REV12 SUITE 4C: 3-SEED LONG-HORIZON (98.30 MB, 4,000 UPDATES) CANONICAL VS MALLADI");
            println!("==========================================================================================");
            // Parse MS lines: MS <tiles> <mb> <upd> <en> <ja> <cd> <pr> <all>
            let load_curve = |tag: &str, s_idx: usize| -> Vec<[f64; 6]> {
                let p = format!("{}/long_{}_s{}.milestones.txt", r12_dir, tag, s_idx);
                let mut rows = Vec::new();
                if let Ok(raw) = fs::read_to_string(&p) {
                    for l in raw.lines() {
                        let t: Vec<&str> = l.split_whitespace().collect();
                        if t.len() == 9 && t[0] == "MS" {
                            if let (Ok(mb), Ok(en), Ok(ja), Ok(cd), Ok(pr), Ok(al)) = (
                                t[2].parse(),
                                t[4].parse(),
                                t[5].parse(),
                                t[6].parse(),
                                t[7].parse(),
                                t[8].parse(),
                            ) {
                                rows.push([mb, en, ja, cd, pr, al]);
                            }
                        }
                    }
                }
                rows
            };

            let mut can_s = Vec::new();
            let mut mal_s = Vec::new();
            for s in 0..3 {
                let c = load_curve("can22", s);
                let m = load_curve("mal30", s);
                println!(
                    "  Seed {}: can22 milestones={}/6, mal30 milestones={}/6",
                    s + 1,
                    c.len(),
                    m.len()
                );
                if c.len() == 6 && m.len() == 6 {
                    can_s.push(c);
                    mal_s.push(m);
                }
            }
            if can_s.len() < 3 {
                println!(
                    "  [WARNING] Incomplete 3-seed milestone set ({}/3 complete pairs).",
                    can_s.len()
                );
                return;
            }
            let tc2 = 4.3026527f64;
            for mi in 0..6 {
                let mb = can_s[0][mi][0];
                let c_all: Vec<f64> = (0..3).map(|s| can_s[s][mi][5]).collect();
                let m_all: Vec<f64> = (0..3).map(|s| mal_s[s][mi][5]).collect();
                let d: Vec<f64> = (0..3).map(|s| c_all[s] - m_all[s]).collect();
                let (cm, csd) = mean_sd_s4(&c_all);
                let (mm, msd) = mean_sd_s4(&m_all);
                let (dm, dsd) = mean_sd_s4(&d);
                let se = dsd / 3.0f64.sqrt();
                let tv = if se > 1e-15 { dm / se } else { 0.0 };
                let pv = p_two_sided_t_s4(tv.abs(), 2);
                let wins = d.iter().filter(|&&x| x < 0.0).count();
                println!(
                    "  [{:>5.2} MB] Canonical={:.4}+/-{:.4} | Malladi={:.4}+/-{:.4} | Can-Mal d={:+.4}+/-{:.4} [{:+.4},{:+.4}] t(2)={:+.2} p={:.4e} ({}/3)",
                    mb, cm, csd, mm, msd, dm, dsd, dm - tc2 * se, dm + tc2 * se, tv, pv, wins
                );
            }
            println!(
                "\n  --- Terminal 98.30 MB (12,000 Tiles, Update 4,000) Per-Domain Breakdown ---"
            );
            for &(dname, col) in &[
                ("EN", 1usize),
                ("JA", 2),
                ("Code", 3),
                ("Prose", 4),
                ("All", 5),
            ] {
                let cv: Vec<f64> = (0..3).map(|s| can_s[s][5][col]).collect();
                let mv: Vec<f64> = (0..3).map(|s| mal_s[s][5][col]).collect();
                let dv: Vec<f64> = (0..3).map(|s| cv[s] - mv[s]).collect();
                let (cm, csd) = mean_sd_s4(&cv);
                let (mm, msd) = mean_sd_s4(&mv);
                let (dm, dsd) = mean_sd_s4(&dv);
                let se = dsd / 3.0f64.sqrt();
                let tv = if se > 1e-15 { dm / se } else { 0.0 };
                let pv = p_two_sided_t_s4(tv.abs(), 2);
                let wins = dv.iter().filter(|&&x| x < 0.0).count();
                println!(
                    "  {:5}: Can={:.4}+/-{:.4} {:?} | Mal={:.4}+/-{:.4} {:?} | d={:+.4}+/-{:.4} [{:+.4},{:+.4}] t(2)={:+.2} p={:.4e} ({}/3)",
                    dname, cm, csd, cv, mm, msd, mv, dm, dsd, dm - tc2 * se, dm + tc2 * se, tv, pv, wins
                );
            }
        }

        _ => {
            println!("Usage: galois_00_runner rc-muon-rev11 <--verify-long-ckpt | --probe-fast | --4t-auto [secs] | --4t-summary | --dyn-auto [secs] | --dyn-summary | --long-auto <tag> [secs] | --long3s-auto <can22|mal30> <seed 0|1|2> [secs] [--fast-nockpt] | --long3s-summary>");
        }
    }
}

fn print_s4_grid_summary(title: &str, p_ckpt: &str, rows: &[S4Rev11Cell], ref_idx: usize) {
    let (_, done) = load_s4_grid_ckpt(p_ckpt);
    println!("\n==========================================================================================");
    println!("  {} (done={}/{})", title, done.len(), 5 * rows.len());
    println!("==========================================================================================");
    if done.len() < 5 * rows.len() {
        return;
    }
    let mut all_v = vec![Vec::new(); rows.len()];
    let mut pr_v = vec![Vec::new(); rows.len()];
    let mut cd_v = vec![Vec::new(); rows.len()];
    let mut en_v = vec![Vec::new(); rows.len()];
    let mut ja_v = vec![Vec::new(); rows.len()];
    let mut kbs_v = vec![Vec::new(); rows.len()];
    for si in 0..5 {
        for ri in 0..rows.len() {
            let v = done[&(si, ri)];
            kbs_v[ri].push(v[0]);
            en_v[ri].push(v[1]);
            ja_v[ri].push(v[2]);
            cd_v[ri].push(v[3]);
            pr_v[ri].push(v[4]);
            all_v[ri].push(v[5]);
        }
    }
    for (ri, c) in rows.iter().enumerate() {
        let (ma, sa) = mean_sd_s4(&all_v[ri]);
        let (mp, sp) = mean_sd_s4(&pr_v[ri]);
        let (mc, sc) = mean_sd_s4(&cd_v[ri]);
        let (mk, _) = mean_sd_s4(&kbs_v[ri]);
        if ri == ref_idx {
            println!(
                "  [{:>2}] {} | {:>5.1} KB/s | All={:.4}+/-{:.4} | Pr={:.4}+/-{:.4} | Cd={:.4}+/-{:.4} [REF]",
                ri, c.name, mk, ma, sa, mp, sp, mc, sc
            );
        } else {
            let (d, sdd, t, p, cl, ch, w) = paired_t4_s4(&all_v[ref_idx], &all_v[ri]);
            let (dp, _, tp, pp, _, _, wp) = paired_t4_s4(&pr_v[ref_idx], &pr_v[ri]);
            println!(
                "  [{:>2}] {} | {:>5.1} KB/s | All={:.4}+/-{:.4} | Pr={:.4}+/-{:.4} | Cd={:.4}+/-{:.4} | Ref-Row All d={:+.4}+/-{:.4} t(4)={:+.2} p={:.3e} CI=[{:+.4},{:+.4}]({}/5) | Pr d={:+.4} t={:+.2} p={:.2e}({}/5)",
                ri, c.name, mk, ma, sa, mp, sp, mc, sc, d, sdd, t, p, cl, ch, w, dp, tp, pp, wp
            );
        }
    }
    println!("  --- Pairwise Contrasts Among All Rows ---");
    for i in 0..rows.len() {
        for j in (i + 1)..rows.len() {
            let (d, sdd, t, p, cl, ch, w) = paired_t4_s4(&all_v[i], &all_v[j]);
            println!(
                "    [{:>2}] - [{:>2}] | All d={:+.4}+/-{:.4} t(4)={:+.2} p={:.3e} CI=[{:+.4},{:+.4}] ({}/5)",
                i, j, d, sdd, t, p, cl, ch, w
            );
        }
    }
    let _ = io::stdout().flush();
}
