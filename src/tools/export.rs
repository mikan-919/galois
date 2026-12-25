//! Pure-Rust Hugging Face `.safetensors` + `config.json` exporters (`0` external crates).
//!
//! Replaces `scripts/export_hf_galois_1m.py` and `scripts/export_hf_mes_moe.py`.

use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use crate::shared::sha256::format_bytes;
use crate::v04::galois_04::spec::Galois04Config;

use super::safetensors::{inspect_safetensors, write_safetensors_f32, TensorOwned};

const VOCAB_PAD: usize = 272;

struct Cursor<'a> {
    raw: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(raw: &'a [u8]) -> Self {
        Self { raw, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.raw.len() {
            return Err(format!(
                "unexpected EOF at offset {} (needed {} bytes, len {})",
                self.pos,
                n,
                self.raw.len()
            ));
        }
        let s = &self.raw[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f64(&mut self) -> Result<f64, String> {
        let b = self.read_bytes(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn next_tensor(
        &mut self,
        name: impl Into<String>,
        expected_len: usize,
        shape: Vec<usize>,
        slice_rows: Option<usize>,
    ) -> Result<TensorOwned, String> {
        let name = name.into();
        let len = self.read_u64()? as usize;
        if len != expected_len {
            return Err(format!(
                "tensor `{}` length mismatch at offset {}: got {}, expected {}",
                name, self.pos, len, expected_len
            ));
        }
        let raw = self.read_bytes(len * 4)?;
        let (final_shape, take_elems) = if let Some(rows) = slice_rows {
            let cols = expected_len / shape[0].max(1);
            let mut s = shape.clone();
            s[0] = rows;
            (s, rows * cols)
        } else {
            (shape, len)
        };
        let mut data = Vec::with_capacity(take_elems);
        for chunk in raw[..take_elems * 4].chunks_exact(4) {
            data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(TensorOwned {
            name,
            shape: final_shape,
            data,
        })
    }
}

fn read_common_council_tensors(
    cur: &mut Cursor<'_>,
    d: usize,
    d_spells: [usize; 3],
    out: &mut Vec<TensorOwned>,
) -> Result<(), String> {
    out.push(cur.next_tensor("e_rgb", 3 * 256 * d, vec![3, 256, d], None)?);
    out.push(cur.next_tensor("conv_w", 4 * d, vec![4, d], None)?);
    out.push(cur.next_tensor("conv_b", d, vec![d], None)?);
    out.push(cur.next_tensor("role_chair", d, vec![d], None)?);
    out.push(cur.next_tensor("ln_f", d, vec![d], None)?);
    out.push(cur.next_tensor("c_r", 256 * d, vec![256, d], None)?);
    out.push(cur.next_tensor("c_g", 256 * d, vec![256, d], None)?);
    out.push(cur.next_tensor("gamma_gb", 2 * d, vec![2, d], None)?);
    // Strip 16-row Tensor-Core padding (272 -> 256 active byte rows)
    out.push(cur.next_tensor("w_r", VOCAB_PAD * d, vec![VOCAB_PAD, d], Some(256))?);
    out.push(cur.next_tensor("w_g", VOCAB_PAD * d, vec![VOCAB_PAD, d], Some(256))?);
    out.push(cur.next_tensor("w_b", VOCAB_PAD * d, vec![VOCAB_PAD, d], Some(256))?);

    for em in ["mid_emitter", "top_emitter"] {
        out.push(cur.next_tensor(format!("{}.slot_emb", em), 8 * d, vec![8, d], None)?);
        out.push(cur.next_tensor(format!("{}.w_rec", em), d * 4, vec![d, 4], None)?);
        out.push(cur.next_tensor(format!("{}.ln_card", em), d, vec![d], None)?);
        out.push(cur.next_tensor(format!("{}.w_vkq", em), 192 * d, vec![192, d], None)?);
        out.push(cur.next_tensor(format!("{}.w_gate", em), 3 * d, vec![3, d], None)?);
    }

    for (sp, d_sp) in ["stem_speller", "mid_speller", "top_speller"]
        .iter()
        .zip(d_spells.iter().copied())
    {
        out.push(cur.next_tensor(format!("{}.pos_emb16", sp), 16 * d, vec![16, d], None)?);
        out.push(cur.next_tensor(format!("{}.ln_chair", sp), d, vec![d], None)?);
        out.push(cur.next_tensor(format!("{}.w_qu", sp), 65 * d, vec![65, d], None)?);
        out.push(cur.next_tensor(format!("{}.bias5", sp), 5, vec![5], None)?);
        out.push(cur.next_tensor(format!("{}.w_ctx", sp), d_sp * d, vec![d_sp, d], None)?);
        out.push(cur.next_tensor(format!("{}.b_ctx", sp), d_sp, vec![d_sp], None)?);
        out.push(cur.next_tensor(format!("{}.w_ev", sp), d_sp * 64, vec![d_sp, 64], None)?);
        out.push(cur.next_tensor(format!("{}.w_out", sp), d * d_sp, vec![d, d_sp], None)?);
        out.push(cur.next_tensor(format!("{}.gamma", sp), d, vec![d], None)?);
    }

    out.push(cur.next_tensor("copy_speller.w_k_cur", 72 * d, vec![72, d], None)?);
    out.push(cur.next_tensor("copy_speller.w_k_prev", 24 * d, vec![24, d], None)?);
    out.push(cur.next_tensor("copy_speller.w_q", 24 * d, vec![24, d], None)?);
    out.push(cur.next_tensor("copy_speller.scale_q_rgb", 72, vec![3, 24], None)?);
    out.push(cur.next_tensor("copy_speller.bias_q_rgb", 72, vec![3, 24], None)?);
    out.push(cur.next_tensor("copy_speller.w_gate_r", d, vec![1, d], None)?);
    out.push(cur.next_tensor("copy_speller.w_gate_g", d, vec![1, d], None)?);
    out.push(cur.next_tensor("copy_speller.w_gate_b", d, vec![1, d], None)?);
    out.push(cur.next_tensor("copy_speller.b_gate_rgb", 3, vec![3], None)?);
    out.push(cur.next_tensor("copy_speller.seat_bias", 8, vec![8], None)?);
    Ok(())
}

// =============================================================================
// 1. GALWF1M4 (`Waterfall-1M`) Exporter
// =============================================================================

pub fn export_hf_1m(ckpt_path: &Path, out_dir: &Path) -> Result<(), String> {
    let raw = fs::read(ckpt_path)
        .map_err(|e| format!("failed to read {}: {}", ckpt_path.display(), e))?;
    let mut cur = Cursor::new(&raw);
    let magic = cur.read_bytes(8)?;
    if magic != b"GALWF1M4" {
        return Err(format!(
            "expected GALWF1M4 magic in {}, got {:?}",
            ckpt_path.display(),
            magic
        ));
    }
    let scale_3m = cur.read_u32()? != 0;
    let step = cur.read_u64()?;
    let val_bpb = cur.read_f64()?;

    let d = if scale_3m { 256 } else { 128 };
    let d_ffn = if scale_3m { 320 } else { 160 };
    let d_spells = if scale_3m {
        [160, 160, 224]
    } else {
        [96, 96, 128]
    };
    let c_dim = d / 32;

    let mut tensors = Vec::with_capacity(96);
    read_common_council_tensors(&mut cur, d, d_spells, &mut tensors)?;
    for li in 0..4 {
        let p = format!("layers.{}", li);
        tensors.push(cur.next_tensor(format!("{}.ln1", p), d, vec![d], None)?);
        tensors.push(cur.next_tensor(format!("{}.w_x", p), 3 * d * d, vec![3 * d, d], None)?);
        tensors.push(cur.next_tensor(
            format!("{}.r_gru", p),
            3 * c_dim * c_dim * 32,
            vec![3, c_dim, c_dim, 32],
            None,
        )?);
        tensors.push(cur.next_tensor(format!("{}.b_gru", p), 3 * d, vec![3, d], None)?);
        tensors.push(cur.next_tensor(format!("{}.w_o", p), d * d, vec![d, d], None)?);
        tensors.push(cur.next_tensor(format!("{}.ln2", p), d, vec![d], None)?);
        tensors.push(cur.next_tensor(
            format!("{}.w_up", p),
            2 * d_ffn * d,
            vec![2 * d_ffn, d],
            None,
        )?);
        tensors.push(cur.next_tensor(format!("{}.w_down", p), d * d_ffn, vec![d, d_ffn], None)?);
    }
    if cur.pos != raw.len() {
        return Err(format!(
            "unconsumed trailing bytes in {}: pos={}, total={}",
            ckpt_path.display(),
            cur.pos,
            raw.len()
        ));
    }

    let total_params: usize = tensors.iter().map(|t| t.data.len()).sum();
    println!(
        "[export hf-1m] scale_3m={} | step={} | ckpt_val_bpb={:.4} | active_params={}",
        scale_3m, step, val_bpb, total_params
    );

    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create {}: {}", out_dir.display(), e))?;
    let st_path = out_dir.join("model.safetensors");
    let step_s = step.to_string();
    let params_s = total_params.to_string();
    let written = write_safetensors_f32(
        &st_path,
        &tensors,
        &[
            ("format", "pt"),
            ("architecture", "Galois1MForCausalLM"),
            ("source_magic", "GALWF1M4"),
            ("step", &step_s),
            ("active_parameters", &params_s),
        ],
    )
    .map_err(|e| format!("write safetensors: {}", e))?;

    let summary =
        inspect_safetensors(&st_path).map_err(|e| format!("verify safetensors: {}", e))?;
    if summary.tensor_count != tensors.len() || summary.data_bytes != (total_params as u64) * 4 {
        return Err("safetensors verification mismatch".to_string());
    }

    let config_json = format!(
        r#"{{
  "architectures": [
    "Galois1MForCausalLM"
  ],
  "auto_map": {{
    "AutoConfig": "configuration_galois_1m.Galois1MConfig",
    "AutoModel": "modeling_galois_1m.Galois1MForCausalLM",
    "AutoModelForCausalLM": "modeling_galois_1m.Galois1MForCausalLM"
  }},
  "model_type": "galois_waterfall_1m",
  "torch_dtype": "float32",
  "vocab_size": 256,
  "d_model": {},
  "d_ffn": {},
  "n_layers": 4,
  "n_heads": 32,
  "d_board": 64,
  "n_cards": 8,
  "d_spell_stem": {},
  "d_spell_mid": {},
  "d_spell_top": {},
  "d_copy": 24,
  "l_sh_bytes": 192,
  "use_orth": true,
  "rmsnorm_eps": 1e-05,
  "eos_marker": "<|end|>",
  "transformers_version": "4.48.0"
}}
"#,
        d, d_ffn, d_spells[0], d_spells[1], d_spells[2]
    );
    fs::write(out_dir.join("config.json"), config_json)
        .map_err(|e| format!("write config.json: {}", e))?;

    println!(
        "[export hf-1m] OK -> {} ({}, {} tensors verified)",
        st_path.display(),
        format_bytes(written),
        summary.tensor_count
    );
    Ok(())
}

// =============================================================================
// 2. GALWFMES (`Waterfall x 4-Expert MES-MoE` 6-Scale Ladder) Exporter
// =============================================================================

struct MesMoeScaleSpec {
    name: &'static str,
    d_model: usize,
    n_layers: usize,
    d_kv: usize,
    d_tpr: usize,
    ffn_d: usize,
    d_spells: [usize; 3],
}

const MES_MOE_SCALES: &[MesMoeScaleSpec] = &[
    MesMoeScaleSpec {
        name: "1m",
        d_model: 128,
        n_layers: 4,
        d_kv: 128,
        d_tpr: 64,
        ffn_d: 52,
        d_spells: [80, 80, 112],
    },
    MesMoeScaleSpec {
        name: "480k",
        d_model: 96,
        n_layers: 3,
        d_kv: 64,
        d_tpr: 32,
        ffn_d: 48,
        d_spells: [64, 64, 64],
    },
    MesMoeScaleSpec {
        name: "240k",
        d_model: 56,
        n_layers: 2,
        d_kv: 64,
        d_tpr: 32,
        ffn_d: 24,
        d_spells: [24, 24, 24],
    },
    MesMoeScaleSpec {
        name: "120k",
        d_model: 32,
        n_layers: 2,
        d_kv: 64,
        d_tpr: 32,
        ffn_d: 16,
        d_spells: [16, 16, 16],
    },
    MesMoeScaleSpec {
        name: "60k",
        d_model: 16,
        n_layers: 2,
        d_kv: 64,
        d_tpr: 32,
        ffn_d: 16,
        d_spells: [8, 8, 16],
    },
    MesMoeScaleSpec {
        name: "30k",
        d_model: 8,
        n_layers: 2,
        d_kv: 64,
        d_tpr: 32,
        ffn_d: 8,
        d_spells: [8, 8, 8],
    },
];

fn lookup_mes_moe_spec(name: &str) -> Result<&'static MesMoeScaleSpec, String> {
    MES_MOE_SCALES
        .iter()
        .find(|s| s.name == name)
        .ok_or_else(|| format!("unknown GALWFMES scale `{}`", name))
}

fn read_galwfmes(ckpt_path: &Path) -> Result<(String, u64, f64, Vec<TensorOwned>), String> {
    let raw = fs::read(ckpt_path)
        .map_err(|e| format!("failed to read {}: {}", ckpt_path.display(), e))?;
    let mut cur = Cursor::new(&raw);
    let magic = cur.read_bytes(8)?;
    if magic != b"GALWFMES" {
        return Err(format!(
            "expected GALWFMES magic in {}, got {:?}",
            ckpt_path.display(),
            magic
        ));
    }
    let nlen = cur.read_u32()? as usize;
    let spec_name = std::str::from_utf8(cur.read_bytes(nlen)?)
        .map_err(|e| format!("invalid UTF-8 scale name: {}", e))?
        .to_string();
    let step = cur.read_u64()?;
    let val_bpb = cur.read_f64()?;

    let sp = lookup_mes_moe_spec(&spec_name)?;
    let d = sp.d_model;
    let nl = sp.n_layers;
    let d_kv = sp.d_kv;
    let hd_kv = 32usize;
    let h_kv = d_kv / hd_kv;
    let d_tpr = sp.d_tpr;
    let h_tpr = d_tpr / 16;
    let ffn_d = sp.ffn_d;

    let mut tensors = Vec::with_capacity(64 + nl * 21);
    read_common_council_tensors(&mut cur, d, sp.d_spells, &mut tensors)?;
    for li in 0..nl {
        let p = format!("layers.{}", li);
        tensors.push(cur.next_tensor(format!("{}.norm1", p), d, vec![d], None)?);
        tensors.push(cur.next_tensor(format!("{}.post_norm1", p), d, vec![d], None)?);
        tensors.push(cur.next_tensor(format!("{}.norm2", p), d, vec![d], None)?);
        tensors.push(cur.next_tensor(format!("{}.post_norm2", p), d, vec![d], None)?);
        tensors.push(cur.next_tensor(
            format!("{}.kv_qkv", p),
            3 * d_kv * d,
            vec![3 * d_kv, d],
            None,
        )?);
        tensors.push(cur.next_tensor(format!("{}.kv_qn", p), hd_kv, vec![hd_kv], None)?);
        tensors.push(cur.next_tensor(format!("{}.kv_kn", p), hd_kv, vec![hd_kv], None)?);
        tensors.push(cur.next_tensor(format!("{}.kv_beta", p), h_kv * d, vec![h_kv, d], None)?);
        tensors.push(cur.next_tensor(format!("{}.kv_gloc", p), h_kv * d, vec![h_kv, d], None)?);
        tensors.push(cur.next_tensor(format!("{}.kv_gglb", p), h_kv * d, vec![h_kv, d], None)?);
        tensors.push(cur.next_tensor(
            format!("{}.tpr_main", p),
            5 * d_tpr * d,
            vec![5 * d_tpr, d],
            None,
        )?);
        tensors.push(cur.next_tensor(
            format!("{}.tpr_gates", p),
            2 * h_tpr * d,
            vec![2 * h_tpr, d],
            None,
        )?);
        tensors.push(cur.next_tensor(
            format!("{}.tpr_qaks", p),
            2 * h_tpr * d,
            vec![2 * h_tpr, d],
            None,
        )?);
        tensors.push(cur.next_tensor(format!("{}.r_wfam", p), d, vec![1, d], None)?);
        tensors.push(cur.next_tensor(format!("{}.r_bfam", p), 1, vec![1], None)?);
        tensors.push(cur.next_tensor(format!("{}.r_wkv_sh", p), d_kv / 2, vec![d_kv / 2], None)?);
        tensors.push(cur.next_tensor(
            format!("{}.r_wtpr_sh", p),
            d_tpr / 2,
            vec![d_tpr / 2],
            None,
        )?);
        tensors.push(cur.next_tensor(
            format!("{}.o_w", p),
            d * (d_kv + d_tpr),
            vec![d, d_kv + d_tpr],
            None,
        )?);
        tensors.push(cur.next_tensor(format!("{}.ffn_w1", p), ffn_d * d, vec![ffn_d, d], None)?);
        tensors.push(cur.next_tensor(format!("{}.ffn_w2", p), d * ffn_d, vec![d, ffn_d], None)?);
        tensors.push(cur.next_tensor(format!("{}.router_bal", p), 3, vec![3], None)?);
    }
    if cur.pos != raw.len() {
        return Err(format!(
            "[{}] trailing bytes in checkpoint: pos={}, total={}",
            spec_name,
            cur.pos,
            raw.len()
        ));
    }
    Ok((spec_name, step, val_bpb, tensors))
}

pub fn export_hf_mes_moe(
    ckpt_root: &Path,
    out_dir: &Path,
    scales: &[String],
) -> Result<(), String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create {}: {}", out_dir.display(), e))?;
    let cfg_py = out_dir.join("configuration_galois_mes_moe.py");
    let mod_py = out_dir.join("modeling_galois_mes_moe.py");

    for sc in scales {
        let ckpt_path = ckpt_root.join(sc).join("best_wf_mes_moe.bin");
        let (spec_name, step, ckpt_bpb, tensors) = read_galwfmes(&ckpt_path)?;
        if spec_name != *sc {
            return Err(format!(
                "scale mismatch in {}: header=`{}`, dir=`{}`",
                ckpt_path.display(),
                spec_name,
                sc
            ));
        }
        let sp = lookup_mes_moe_spec(&spec_name)?;
        let active_params: usize = tensors
            .iter()
            .filter(|t| !t.name.ends_with(".router_bal"))
            .map(|t| t.data.len())
            .sum();

        let sc_dir = out_dir.join("scales").join(sc);
        fs::create_dir_all(&sc_dir).map_err(|e| format!("mkdir {}: {}", sc_dir.display(), e))?;
        if cfg_py.is_file() {
            let _ = fs::copy(&cfg_py, sc_dir.join("configuration_galois_mes_moe.py"));
        }
        if mod_py.is_file() {
            let _ = fs::copy(&mod_py, sc_dir.join("modeling_galois_mes_moe.py"));
        }
        let _ = fs::copy(&ckpt_path, sc_dir.join("best_wf_mes_moe.bin"));

        let config_json = format!(
            r#"{{
  "architectures": [
    "GaloisMesMoeForCausalLM"
  ],
  "auto_map": {{
    "AutoConfig": "configuration_galois_mes_moe.GaloisMesMoeConfig",
    "AutoModelForCausalLM": "modeling_galois_mes_moe.GaloisMesMoeForCausalLM"
  }},
  "model_type": "galois_waterfall_mes_moe",
  "scale_name": "{}",
  "active_parameters": {},
  "vocab_size": 256,
  "d_model": {},
  "n_layers": {},
  "d_kv": {},
  "hd_kv": 32,
  "d_tpr": {},
  "ffn_d": {},
  "chunk_kv": 16,
  "cap_kv": 32,
  "tau_kv": 0.75,
  "d_board": 64,
  "n_cards": 8,
  "d_spell_stem": {},
  "d_spell_mid": {},
  "d_spell_top": {},
  "d_copy": 24,
  "l_sh_bytes": 192,
  "use_orth": true,
  "rmsnorm_eps": 1e-05,
  "layer_rmsnorm_eps": 1e-06,
  "eos_marker": "<|end|>",
  "torch_dtype": "float32"
}}
"#,
            sp.name,
            active_params,
            sp.d_model,
            sp.n_layers,
            sp.d_kv,
            sp.d_tpr,
            sp.ffn_d,
            sp.d_spells[0],
            sp.d_spells[1],
            sp.d_spells[2]
        );
        fs::write(sc_dir.join("config.json"), &config_json)
            .map_err(|e| format!("write config.json: {}", e))?;

        let step_s = step.to_string();
        let params_s = active_params.to_string();
        let meta = [
            ("format", "pt"),
            ("architecture", "GaloisMesMoeForCausalLM"),
            ("source_magic", "GALWFMES"),
            ("scale_name", sp.name),
            ("step", step_s.as_str()),
            ("active_parameters", params_s.as_str()),
        ];
        let st_path = sc_dir.join("model.safetensors");
        let written = write_safetensors_f32(&st_path, &tensors, &meta)
            .map_err(|e| format!("write {}: {}", st_path.display(), e))?;
        let summary = inspect_safetensors(&st_path)
            .map_err(|e| format!("verify {}: {}", st_path.display(), e))?;

        if sc == "1m" {
            fs::write(out_dir.join("config.json"), &config_json)
                .map_err(|e| format!("write root config.json: {}", e))?;
            write_safetensors_f32(&out_dir.join("model.safetensors"), &tensors, &meta)
                .map_err(|e| format!("write root model.safetensors: {}", e))?;
        }
        println!(
            "  [export `{:<4}`] active_params={:>7} | step={:>4} | ckpt_val_bpb={:.4} | {} ({} tensors verified)",
            sc,
            active_params,
            step,
            ckpt_bpb,
            format_bytes(written),
            summary.tensor_count
        );
    }
    println!("[export hf-mes-moe] OK -> {}", out_dir.display());
    Ok(())
}

// =============================================================================
// 3. GAL04CK3 (`Galois-04`: 2-Stage ICENet x 3-Stage Loop Trunk x De-ICE) Exporter
// =============================================================================

#[derive(Clone, Debug)]
pub struct G04ExportSummary {
    pub preset: String,
    pub step: u64,
    pub bytes_seen: u64,
    pub best_val_bpb: f32,
    pub learnable_tensors: usize,
    pub total_tensors: usize,
    pub active_unique_params: usize,
    pub total_unique_params: usize,
    pub plastic_write_count: u64,
    pub toll_bias: f32,
    pub arl_bias: f32,
    pub safetensors_bytes: u64,
}

struct StreamReader {
    r: BufReader<File>,
    bytes_read: u64,
}

impl StreamReader {
    fn open(path: &Path) -> Result<(Self, u64), String> {
        let f =
            File::open(path).map_err(|e| format!("failed to open {}: {}", path.display(), e))?;
        let total_len = f
            .metadata()
            .map_err(|e| format!("stat {}: {}", path.display(), e))?
            .len();
        Ok((
            Self {
                r: BufReader::with_capacity(4 * 1024 * 1024, f),
                bytes_read: 0,
            },
            total_len,
        ))
    }

    fn read_exact_bytes(&mut self, buf: &mut [u8]) -> Result<(), String> {
        self.r
            .read_exact(buf)
            .map_err(|e| format!("unexpected EOF at byte offset {}: {}", self.bytes_read, e))?;
        self.bytes_read += buf.len() as u64;
        Ok(())
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let mut b = [0u8; 8];
        self.read_exact_bytes(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b)?;
        Ok(f32::from_le_bytes(b))
    }

    fn read_f32_vec(&mut self, label: &str, expected_len: usize) -> Result<Vec<f32>, String> {
        let len = self.read_u64()? as usize;
        if len != expected_len {
            return Err(format!(
                "G04 tensor `{}` length mismatch at offset {}: file={}, expected={}",
                label, self.bytes_read, len, expected_len
            ));
        }
        let mut raw = vec![0u8; len * 4];
        self.read_exact_bytes(&mut raw)?;
        let mut out = Vec::with_capacity(len);
        for chunk in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    fn skip_f32_buf(&mut self, label: &str, expected_len: usize) -> Result<(), String> {
        let len = self.read_u64()? as usize;
        if len != expected_len {
            return Err(format!(
                "G04 optimizer buffer `{}` length mismatch at offset {}: file={}, expected={}",
                label, self.bytes_read, len, expected_len
            ));
        }
        let mut rem = len * 4;
        let mut scratch = [0u8; 65536];
        while rem > 0 {
            let take = rem.min(scratch.len());
            self.read_exact_bytes(&mut scratch[..take])?;
            rem -= take;
        }
        Ok(())
    }
}

struct G04ParamSpec {
    name: String,
    shape: Vec<usize>,
    is_muon: bool,
}

fn build_g04_param_specs(cfg: &Galois04Config) -> Vec<G04ParamSpec> {
    let d1 = cfg.d1_byte;
    let d2 = cfg.d2_word;
    let d3 = cfg.d3_phrase;
    let mw = cfg.de_ice2_max_words;
    let mb = cfg.de_ice1_max_bytes;
    let ad = cfg.n_heads * cfg.head_dim;
    let nh = cfg.n_heads;
    let kh = cfg.gopa_k_hyp;
    let ne = cfg.n_routed_experts;
    let inter = cfg.moe_inter_dim;
    let w_hd = if d2.is_multiple_of(64) { 64 } else { 32 };
    let n_wh = d2 / w_hd;

    let mut specs = Vec::with_capacity(224);
    let mut push = |name: String, shape: Vec<usize>, is_muon: bool| {
        specs.push(G04ParamSpec {
            name,
            shape,
            is_muon,
        });
    };

    // 1. Entry: 2-Stage Hierarchical ICENet (`ICE 1 -> ICE 2`)
    push("ice.byte_emb_table".to_string(), vec![256, d1], false);
    push("ice.w_bound1".to_string(), vec![d1], false);
    push("ice.w_proj_1to2".to_string(), vec![d2, 2 * d1], true);
    push("ice.w_bound2".to_string(), vec![d2], false);
    push("ice.w_proj_2to3".to_string(), vec![d3, mw * d2], true);
    for l in 0..cfg.ice1_layers {
        let p = format!("ice.ice1_layers.{l}");
        push(format!("{p}.w_up"), vec![4 * d1, d1], true);
        push(format!("{p}.w_down"), vec![d1, 2 * d1], true);
        push(format!("{p}.rms_w"), vec![d1], false);
        push(format!("{p}.conv_w"), vec![5, d1], false);
        push(format!("{p}.conv_scale"), vec![d1], false);
    }
    for l in 0..cfg.ice2_layers {
        let p = format!("ice.ice2_layers.{l}");
        push(format!("{p}.w_up"), vec![4 * d2, d2], true);
        push(format!("{p}.w_down"), vec![d2, 2 * d2], true);
        push(format!("{p}.rms_w"), vec![d2], false);
        push(format!("{p}.conv_w"), vec![5, d2], false);
        push(format!("{p}.conv_scale"), vec![d2], false);
    }

    // 2. Trunk Blocks: Stage 1 (`GOPA + O(1) Whiteboard S`) & Stage 2 (`Single-Router MES-MoE`)
    for b in 0..cfg.trunk_blocks {
        let s1 = format!("blocks.{b}.stage1");
        push(format!("{s1}.w_q"), vec![ad, d3], true);
        push(format!("{s1}.w_k"), vec![ad, d3], true);
        push(format!("{s1}.w_v"), vec![ad, d3], true);
        push(format!("{s1}.w_o"), vec![d3, ad], true);
        push(format!("{s1}.w_alpha"), vec![nh, d3], nh >= 16 && d3 >= 16);
        push(format!("{s1}.b_alpha"), vec![nh], false);
        push(format!("{s1}.w_beta"), vec![nh, d3], nh >= 16 && d3 >= 16);
        push(format!("{s1}.b_beta"), vec![nh], false);
        push(format!("{s1}.w_branch"), vec![kh, d3], false);
        push(format!("{s1}.quat_params"), vec![kh, d3 / 4, 4], false);
        push(format!("{s1}.rms_w"), vec![d3], false);
        push(format!("{s1}.kv_conv_w"), vec![5, d3], false);
        push(format!("{s1}.kv_conv_scale"), vec![d3], false);
        push(format!("{s1}.swa_log_tau"), vec![nh], false);
        push(format!("{s1}.swa_alibi"), vec![nh], false);
        push(format!("{s1}.swa_scale"), vec![nh], false);

        let s2 = format!("blocks.{b}.stage2");
        push(format!("{s2}.w_router"), vec![ne, d3], false);
        push(format!("{s2}.w_sh_up"), vec![2 * inter, d3], true);
        push(format!("{s2}.w_sh_down"), vec![d3, inter], true);
        push(format!("{s2}.w_routed_gu"), vec![ne, 2 * inter, d3], true);
        push(format!("{s2}.w_routed_dn"), vec![ne, d3, inter], true);
        push(format!("{s2}.w_supp"), vec![d3, ad], true);
        push(format!("{s2}.b_supp"), vec![d3], false);
        push(format!("{s2}.rms_w"), vec![d3], false);
    }

    // 3. Trunk Stage 3: Sparse-Slot ZBT + ARL Commit & Gate
    push("stage3.w_commit".to_string(), vec![d3, d3], true);
    push("stage3.w_arl_gate".to_string(), vec![d3], false);
    push("stage3.rms_commit".to_string(), vec![d3], false);

    // 4. Exit: De-ICE Vector-Split Pyramid + L2-Resident T=2 Micro-Refine
    push("de_ice.w_split_p2w".to_string(), vec![mw * d2, d3], true);
    push("de_ice.w_p_len_head".to_string(), vec![mw, d3], false);
    push("de_ice.w_prev_w".to_string(), vec![d2, d2], true);
    push("de_ice.w_wb_q".to_string(), vec![ad, d2], true);
    push("de_ice.w_wb_o".to_string(), vec![d2, ad], true);
    push("de_ice.w_word_q".to_string(), vec![d2, d2], true);
    push("de_ice.w_word_k".to_string(), vec![d2, d2], true);
    push("de_ice.w_word_v".to_string(), vec![d2, d2], true);
    push("de_ice.w_word_o".to_string(), vec![d2, d2], true);
    push("de_ice.word_refine_up".to_string(), vec![4 * d2, d2], true);
    push(
        "de_ice.word_refine_down".to_string(),
        vec![d2, 2 * d2],
        true,
    );
    push("de_ice.w_split_w2b".to_string(), vec![mb * d1, d2], true);
    push("de_ice.w_w_len_head".to_string(), vec![mb, d2], false);
    push("de_ice.w_byte_head".to_string(), vec![256, d1], true);
    push("de_ice.bos_y".to_string(), vec![d3], false);
    push("de_ice.rms_y".to_string(), vec![d3], false);
    push("de_ice.bos_w".to_string(), vec![d2], false);
    push("de_ice.prev_w_conv_w".to_string(), vec![5, d2], false);
    push("de_ice.prev_w_conv_scale".to_string(), vec![d2], false);
    push("de_ice.rms_prev_w".to_string(), vec![d2], false);
    push("de_ice.word_swa_rms".to_string(), vec![d2], false);
    push("de_ice.word_swa_log_tau".to_string(), vec![n_wh], false);
    push("de_ice.word_swa_alibi".to_string(), vec![n_wh], false);
    push("de_ice.word_refine_rms".to_string(), vec![d2], false);
    push("de_ice.rms_w".to_string(), vec![d2], false);
    push("de_ice.prev_byte_emb".to_string(), vec![272, d1], false);
    push("de_ice.rms_out".to_string(), vec![d1], false);
    for l in 0..cfg.micro_refine_layers {
        let p = format!("de_ice.refine_layers.{l}");
        push(format!("{p}.w_up"), vec![4 * d1, d1], true);
        push(format!("{p}.w_down"), vec![d1, 2 * d1], true);
        push(format!("{p}.dw_conv"), vec![17, d1], false);
        push(format!("{p}.rms_w"), vec![d1], false);
    }
    specs
}

#[allow(clippy::type_complexity)]
fn read_gal04ck3_tensors(
    ckpt_path: &Path,
) -> Result<
    (
        Galois04Config,
        u64,
        u64,
        f32,
        usize,
        u64,
        f32,
        f32,
        Vec<TensorOwned>,
    ),
    String,
> {
    let (mut sr, total_len) = StreamReader::open(ckpt_path)?;
    let mut magic = [0u8; 8];
    sr.read_exact_bytes(&mut magic)?;
    if &magic != b"GAL04CK3" {
        return Err(format!(
            "expected GAL04CK3 magic in {}, got {:?}",
            ckpt_path.display(),
            magic
        ));
    }
    let ver = sr.read_u32()?;
    if ver != 3 {
        return Err(format!(
            "unsupported GAL04CK3 version {} in {}",
            ver,
            ckpt_path.display()
        ));
    }
    let plen = sr.read_u32()? as usize;
    let mut pbuf = vec![0u8; plen];
    sr.read_exact_bytes(&mut pbuf)?;
    let preset = std::str::from_utf8(&pbuf)
        .map_err(|e| format!("invalid UTF-8 preset name: {}", e))?
        .to_string();
    let cfg = Galois04Config::from_preset(&preset)
        .ok_or_else(|| format!("unknown Galois-04 preset `{}`", preset))?;
    cfg.validate_invariants()
        .map_err(|e| format!("Galois-04 preset `{}` invariant failed: {}", preset, e))?;

    let step = sr.read_u64()?;
    let bytes_seen = sr.read_u64()?;
    let best_val_bpb = sr.read_f32()?;
    let n_tensors = sr.read_u32()? as usize;

    let specs = build_g04_param_specs(&cfg);
    if n_tensors != specs.len() {
        return Err(format!(
            "GAL04CK3 tensor count mismatch in {}: file={}, expected={}",
            ckpt_path.display(),
            n_tensors,
            specs.len()
        ));
    }

    let mut tensors = Vec::with_capacity(specs.len() + cfg.trunk_blocks + 4);
    let mut learnable_elem_sum = 0usize;
    for sp in &specs {
        let numel: usize = sp.shape.iter().product();
        let data = sr.read_f32_vec(&sp.name, numel)?;
        learnable_elem_sum += numel;
        let optim_tag = sr.read_u32()?;
        match (optim_tag, sp.is_muon) {
            (1, true) => {
                sr.skip_f32_buf(&format!("{}.mom_bf16", sp.name), numel.div_ceil(2))?;
            }
            (2, false) => {
                sr.skip_f32_buf(&format!("{}.adamw_m", sp.name), numel)?;
                sr.skip_f32_buf(&format!("{}.adamw_v", sp.name), numel)?;
            }
            _ => {
                return Err(format!(
                    "optimizer tag mismatch on `{}`: tag={}, expected_muon={}",
                    sp.name, optim_tag, sp.is_muon
                ));
            }
        }
        tensors.push(TensorOwned {
            name: sp.name.clone(),
            shape: sp.shape.clone(),
            data,
        });
    }

    let est = cfg.estimate_params_and_vram();
    if learnable_elem_sum != est.total_unique_params {
        return Err(format!(
            "Galois-04 unique parameter sum mismatch: ckpt={}, spec={}",
            learnable_elem_sum, est.total_unique_params
        ));
    }

    let n_blks = sr.read_u32()? as usize;
    if n_blks != cfg.trunk_blocks {
        return Err(format!(
            "GAL04CK3 trunk_blocks mismatch: file={}, expected={}",
            n_blks, cfg.trunk_blocks
        ));
    }
    for b in 0..n_blks {
        let name = format!("blocks.{b}.stage2.dynamic_bias");
        let data = sr.read_f32_vec(&name, cfg.n_routed_experts)?;
        tensors.push(TensorOwned {
            name,
            shape: vec![cfg.n_routed_experts],
            data,
        });
    }

    let plastic_write_count = sr.read_u64()?;
    let rp = cfg.zbt_protected_rank.min(cfg.d3_phrase / 2);
    let p_basis = sr.read_f32_vec("stage3.p_basis", cfg.d3_phrase * rp)?;
    tensors.push(TensorOwned {
        name: "stage3.p_basis".to_string(),
        shape: vec![cfg.d3_phrase, rp],
        data: p_basis,
    });

    let slot_vals = sr.read_f32_vec("stage3.slot_vals_perp", cfg.zbt_slots * cfg.d3_phrase)?;
    tensors.push(TensorOwned {
        name: "stage3.slot_vals_perp".to_string(),
        shape: vec![cfg.zbt_slots, cfg.d3_phrase],
        data: slot_vals,
    });

    let toll_bias = sr.read_f32()?;
    let arl_bias = if sr.bytes_read + 4 <= total_len {
        sr.read_f32()?
    } else {
        -0.15
    };
    tensors.push(TensorOwned {
        name: "ice.toll_bias".to_string(),
        shape: vec![1],
        data: vec![toll_bias],
    });
    tensors.push(TensorOwned {
        name: "stage3.arl_bias".to_string(),
        shape: vec![1],
        data: vec![arl_bias],
    });

    if sr.bytes_read != total_len {
        return Err(format!(
            "unconsumed trailing bytes in {}: read={}, total={}",
            ckpt_path.display(),
            sr.bytes_read,
            total_len
        ));
    }

    Ok((
        cfg,
        step,
        bytes_seen,
        best_val_bpb,
        specs.len(),
        plastic_write_count,
        toll_bias,
        arl_bias,
        tensors,
    ))
}

fn render_g04_config_json(cfg: &Galois04Config, toll_bias: f32, arl_bias: f32) -> String {
    let est = cfg.estimate_params_and_vram();
    let rp = cfg.zbt_protected_rank.min(cfg.d3_phrase / 2);
    format!(
        r#"{{
  "architectures": [
    "Galois04ForCausalByteLM"
  ],
  "model_type": "galois_04",
  "preset": "{}",
  "torch_dtype": "float32",
  "vocab_size": 256,
  "tokenizer_free_utf8_byte_dfa": true,
  "allow_fp8": {},
  "global_kv_cache_bytes": {},
  "icenet_entry": {{
    "d1_byte": {},
    "d2_word": {},
    "d3_phrase": {},
    "ice1_layers": {},
    "ice2_layers": {},
    "target_bytes_per_word": {:.1},
    "target_words_per_phrase": {:.1},
    "toll_bias": {:.6}
  }},
  "loop_trunk_stage1_gopa_whiteboard": {{
    "trunk_blocks": {},
    "n_heads": {},
    "head_dim": {},
    "wy_chunk_size": {},
    "gopa_k_hyp": {},
    "whiteboard_s_bytes_per_block": {},
    "total_whiteboard_s_bytes": {}
  }},
  "loop_trunk_stage2_mes_moe": {{
    "n_shared_experts": {},
    "n_routed_experts": {},
    "top_k": {},
    "moe_inter_dim": {},
    "router_cooldown_gamma": {:.2},
    "router_history_decay": {:.2},
    "aux_loss_free_dynamic_bias": true
  }},
  "loop_trunk_stage3_zbt_arl": {{
    "zbt_slots": {},
    "zbt_protected_rank": {},
    "null_space_zero_grammar_drift": true,
    "min_arl_loops": {},
    "max_arl_loops_train": {},
    "max_arl_loops_eval": {},
    "target_arl_depth": {:.2},
    "arl_bias": {:.6}
  }},
  "de_ice_exit": {{
    "de_ice2_max_words": {},
    "de_ice1_max_bytes": {},
    "micro_refine_layers": {},
    "micro_refine_steps": {},
    "micro_refine_kernel_taps": 17,
    "prev_byte_vocab_padded": 272,
    "micro_refine_weight_bytes_bf16": {}
  }},
  "parameter_counts": {{
    "entry_ice_params": {},
    "trunk_stage1_gopa_delta_params": {},
    "trunk_stage2_shared_params": {},
    "trunk_stage2_routed_active_params": {},
    "trunk_stage2_routed_total_params": {},
    "trunk_stage3_zbt_arl_params": {},
    "exit_de_ice_params": {},
    "exit_micro_refine_params": {},
    "active_unique_params": {},
    "total_unique_params": {}
  }},
  "optimizer": "Multi-Rate Data-Clock 8 B/param V-Free RC-Muon (BF16 Tensor-Core NS5 + FP32 Master, No-FP8) + VectorAdamW",
  "eos_marker": "<|end|>",
  "license": "Apache-2.0"
}}
"#,
        cfg.preset,
        cfg.allow_fp8,
        cfg.global_kv_cache_bytes,
        cfg.d1_byte,
        cfg.d2_word,
        cfg.d3_phrase,
        cfg.ice1_layers,
        cfg.ice2_layers,
        cfg.target_bytes_per_word,
        cfg.target_words_per_phrase,
        toll_bias,
        cfg.trunk_blocks,
        cfg.n_heads,
        cfg.head_dim,
        cfg.wy_chunk_size,
        cfg.gopa_k_hyp,
        est.whiteboard_s_bytes,
        est.total_whiteboard_s_bytes,
        cfg.n_shared_experts,
        cfg.n_routed_experts,
        cfg.top_k,
        cfg.moe_inter_dim,
        cfg.router_cooldown_gamma,
        cfg.router_history_decay,
        cfg.zbt_slots,
        rp,
        cfg.min_arl_loops,
        cfg.max_arl_loops_train,
        cfg.max_arl_loops_eval,
        cfg.target_arl_depth,
        arl_bias,
        cfg.de_ice2_max_words,
        cfg.de_ice1_max_bytes,
        cfg.micro_refine_layers,
        cfg.micro_refine_steps,
        est.micro_refine_weight_bytes,
        est.entry_ice_params,
        est.trunk_stage1_gopa_delta_params,
        est.trunk_stage2_shared_params,
        est.trunk_stage2_routed_active_params,
        est.trunk_stage2_routed_total_params,
        est.trunk_stage3_zbt_arl_params,
        est.exit_de_ice_params,
        est.exit_micro_refine_params,
        est.active_unique_params,
        est.total_unique_params,
    )
}

pub fn export_hf_g04(
    chat_ckpt: &Path,
    base_ckpt: Option<&Path>,
    out_dir: &Path,
    copy_native_ckpts: bool,
) -> Result<G04ExportSummary, String> {
    let (
        cfg,
        step,
        bytes_seen,
        best_val_bpb,
        learnable_tensors,
        plastic_write_count,
        toll_bias,
        arl_bias,
        tensors,
    ) = read_gal04ck3_tensors(chat_ckpt)?;
    let est = cfg.estimate_params_and_vram();

    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create {}: {}", out_dir.display(), e))?;
    let st_path = out_dir.join("model.safetensors");
    let step_s = step.to_string();
    let bytes_s = bytes_seen.to_string();
    let bpb_s = format!("{:.6}", best_val_bpb);
    let act_s = est.active_unique_params.to_string();
    let tot_s = est.total_unique_params.to_string();
    let zbt_s = plastic_write_count.to_string();

    let total_tensor_elems: usize = tensors.iter().map(|t| t.data.len()).sum();
    let written = write_safetensors_f32(
        &st_path,
        &tensors,
        &[
            ("format", "pt"),
            ("architecture", "Galois04ForCausalByteLM"),
            ("source_magic", "GAL04CK3"),
            ("preset", cfg.preset),
            ("step", step_s.as_str()),
            ("bytes_seen", bytes_s.as_str()),
            ("best_val_bpb", bpb_s.as_str()),
            ("active_parameters", act_s.as_str()),
            ("total_unique_parameters", tot_s.as_str()),
            ("zbt_plastic_writes", zbt_s.as_str()),
        ],
    )
    .map_err(|e| format!("write {}: {}", st_path.display(), e))?;

    let summary = inspect_safetensors(&st_path)
        .map_err(|e| format!("verify {}: {}", st_path.display(), e))?;
    if summary.tensor_count != tensors.len()
        || summary.data_bytes != (total_tensor_elems as u64) * 4
    {
        return Err(format!(
            "safetensors verification mismatch on {}: tensors={} vs {}, data_bytes={} vs {}",
            st_path.display(),
            summary.tensor_count,
            tensors.len(),
            summary.data_bytes,
            (total_tensor_elems as u64) * 4
        ));
    }

    let config_json = render_g04_config_json(&cfg, toll_bias, arl_bias);
    fs::write(out_dir.join("config.json"), config_json)
        .map_err(|e| format!("write config.json: {}", e))?;

    if copy_native_ckpts {
        let ckpt_dir = out_dir.join("checkpoints");
        fs::create_dir_all(&ckpt_dir)
            .map_err(|e| format!("mkdir {}: {}", ckpt_dir.display(), e))?;
        let dst_chat = ckpt_dir.join("best_chat.g04.ckpt");
        fs::copy(chat_ckpt, &dst_chat).map_err(|e| {
            format!(
                "copy {} -> {}: {}",
                chat_ckpt.display(),
                dst_chat.display(),
                e
            )
        })?;

        if let Some(base_p) = base_ckpt {
            let (base_cfg, base_step, _, base_bpb, _, _, _, _, _) = read_gal04ck3_tensors(base_p)?;
            if base_cfg.preset != cfg.preset {
                return Err(format!(
                    "base_ckpt preset `{}` != chat_ckpt preset `{}`",
                    base_cfg.preset, cfg.preset
                ));
            }
            let dst_base = ckpt_dir.join(format!("base_{}.g04.ckpt", base_step));
            fs::copy(base_p, &dst_base).map_err(|e| {
                format!("copy {} -> {}: {}", base_p.display(), dst_base.display(), e)
            })?;
            println!(
                "  [export hf-04] verified & staged base ckpt -> {} (step={}, val_bpb={:.6})",
                dst_base.display(),
                base_step,
                base_bpb
            );
        }
    }

    println!(
        "[export hf-04] OK -> {} (preset={}, active={:.2}M / total={:.2}M, step={}, ckpt_bpb={:.6}, {}, {} tensors verified)",
        st_path.display(),
        cfg.preset,
        est.active_unique_params as f64 / 1e6,
        est.total_unique_params as f64 / 1e6,
        step,
        best_val_bpb,
        format_bytes(written),
        summary.tensor_count
    );

    Ok(G04ExportSummary {
        preset: cfg.preset.to_string(),
        step,
        bytes_seen,
        best_val_bpb,
        learnable_tensors,
        total_tensors: summary.tensor_count,
        active_unique_params: est.active_unique_params,
        total_unique_params: est.total_unique_params,
        plastic_write_count,
        toll_bias,
        arl_bias,
        safetensors_bytes: written,
    })
}

pub fn run_export_cli(args: &[String]) {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("help");
    let rest = if args.len() > 1 { &args[1..] } else { &[] };
    let res = match sub {
        "hf-1m" | "1m" => {
            let mut ckpt = PathBuf::from(
                "checkpoints_waterfall_swarm/v3_2_1m_copy_general_ja/best_waterfall_1m.bin",
            );
            let mut out = PathBuf::from("dist/hf_galois_1m");
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--ckpt" if i + 1 < rest.len() => {
                        ckpt = PathBuf::from(&rest[i + 1]);
                        i += 2;
                    }
                    "--out" | "--dist-dir" if i + 1 < rest.len() => {
                        out = PathBuf::from(&rest[i + 1]);
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            export_hf_1m(&ckpt, &out)
        }
        "hf-mes-moe" | "mes-moe" => {
            let mut ckpt_dir = PathBuf::from("checkpoints_waterfall_mes_moe");
            let mut out = PathBuf::from("dist/hf_galois_mes_moe");
            let mut scales: Vec<String> =
                MES_MOE_SCALES.iter().map(|s| s.name.to_string()).collect();
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--ckpt-dir" if i + 1 < rest.len() => {
                        ckpt_dir = PathBuf::from(&rest[i + 1]);
                        i += 2;
                    }
                    "--out" | "--dist-dir" if i + 1 < rest.len() => {
                        out = PathBuf::from(&rest[i + 1]);
                        i += 2;
                    }
                    "--scales" if i + 1 < rest.len() => {
                        scales = rest[i + 1]
                            .split(',')
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                            .collect();
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            export_hf_mes_moe(&ckpt_dir, &out, &scales)
        }
        "hf-04" | "g04" | "04" | "galois-04" => {
            let mut chat_ckpt = PathBuf::from(
                "checkpoints_galois_04/runs/base-200m/s3_dpo_after_qwen4_kd/best.g04.ckpt",
            );
            let default_base = PathBuf::from(
                "checkpoints_galois_04/runs/base-200m/s1b_cooldown_from_63940/best.g04.ckpt",
            );
            let mut base_ckpt: Option<PathBuf> = default_base.is_file().then_some(default_base);
            let mut out = PathBuf::from("dist/hf_galois_04");
            let mut copy_native_ckpts = true;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--ckpt" | "--chat-ckpt" if i + 1 < rest.len() => {
                        chat_ckpt = PathBuf::from(&rest[i + 1]);
                        i += 2;
                    }
                    "--base-ckpt" if i + 1 < rest.len() => {
                        base_ckpt = Some(PathBuf::from(&rest[i + 1]));
                        i += 2;
                    }
                    "--no-base-ckpt" => {
                        base_ckpt = None;
                        i += 1;
                    }
                    "--no-native-ckpts" => {
                        copy_native_ckpts = false;
                        i += 1;
                    }
                    "--out" | "--dist-dir" if i + 1 < rest.len() => {
                        out = PathBuf::from(&rest[i + 1]);
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            export_hf_g04(&chat_ckpt, base_ckpt.as_deref(), &out, copy_native_ckpts).map(|_| ())
        }
        "inspect" => {
            let Some(p) = rest.first() else {
                eprintln!("Usage: galois export inspect <path/to/model.safetensors>");
                std::process::exit(1);
            };
            match inspect_safetensors(Path::new(p)) {
                Ok(s) => {
                    println!(
                        "Safetensors: {}\n  file_bytes   : {} ({})\n  header_bytes : {}\n  data_bytes   : {} ({})\n  tensors      : {}",
                        p,
                        s.file_bytes,
                        format_bytes(s.file_bytes),
                        s.header_bytes,
                        s.data_bytes,
                        format_bytes(s.data_bytes),
                        s.tensor_count
                    );
                    Ok(())
                }
                Err(e) => Err(e.to_string()),
            }
        }
        _ => {
            println!(
                r#"Usage: galois export <SUBCOMMAND> [OPTIONS]

Subcommands (pure Rust std, zero external crates):
  hf-1m       [--ckpt <path>] [--out dist/hf_galois_1m]
              Export `GALWF1M4` checkpoint -> `model.safetensors` + `config.json`
  hf-mes-moe  [--ckpt-dir checkpoints_waterfall_mes_moe] [--out dist/hf_galois_mes_moe] [--scales 1m,480k,...]
              Export 6-scale `GALWFMES` ladder -> `model.safetensors` + `config.json`
  hf-04       [--ckpt <chat.g04.ckpt>] [--base-ckpt <base.g04.ckpt>] [--out dist/hf_galois_04] [--no-native-ckpts]
              Export `GAL04CK3` Galois-04 checkpoint -> `model.safetensors` + `config.json` (+ native `.g04.ckpt`)
  inspect     <path/to/model.safetensors>
              Validate and inspect `.safetensors` framing and tensor count"#
            );
            Ok(())
        }
    };
    if let Err(e) = res {
        eprintln!("[export error] {}", e);
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v04::galois_04::ckpt::{save_g04_checkpoint, G04CkptMeta};
    use crate::v04::galois_04::engine::Galois04Engine;

    #[test]
    fn gal04ck3_mini_exports_verified_safetensors_and_config() {
        let cfg = Galois04Config::from_preset("mini").expect("mini preset");
        let est = cfg.estimate_params_and_vram();
        let mut eng = Galois04Engine::new(cfg.clone(), 0x2026_0499);
        let tmp_root =
            std::env::temp_dir().join(format!("g04_hf_export_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_root);
        fs::create_dir_all(&tmp_root).expect("mkdir tmp_root");

        let ckpt_path = tmp_root.join("mini_test.g04.ckpt");
        let meta = G04CkptMeta {
            preset: "mini".to_string(),
            step: 42,
            bytes_seen: 123_456,
            best_val_bpb: 1.4321,
        };
        save_g04_checkpoint(&ckpt_path, &mut eng, &meta).expect("save GAL04CK3");

        let out_dir = tmp_root.join("hf_out");
        let summary = export_hf_g04(&ckpt_path, None, &out_dir, false)
            .expect("export GAL04CK3 -> safetensors");
        assert_eq!(summary.preset, "mini");
        assert_eq!(summary.step, 42);
        assert_eq!(summary.total_unique_params, est.total_unique_params);
        assert_eq!(summary.active_unique_params, est.active_unique_params);
        assert_eq!(
            summary.total_tensors,
            summary.learnable_tensors + cfg.trunk_blocks + 4
        );
        assert!(out_dir.join("model.safetensors").is_file());
        assert!(out_dir.join("config.json").is_file());
        let _ = fs::remove_dir_all(&tmp_root);
    }
}
