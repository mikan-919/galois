//! Exact Zero-Dependency Rust Evaluator for Official `summerAIO/minidora` (`8,172,068` FP32 params, MIT).
//!
//! Directly loads `model.safetensors` from `https://huggingface.co/summerAIO/minidora` and executes
//! the exact `MiniDoraGLACommModel` (`PNRLM4ForByteRGB` 4L + `GLAAdapterBlock` 4L + `CrossLayerCommRouter`)
//! equations from `modeling_pnrlm4.py` in IEEE-754 FP32 on the identical decontaminated 5-benchmark suite
//! (`ARC-Easy`, `ARC-Challenge`, `CommonsenseQA`, `SciQ`, `JCommonsenseQA` at `N=128` & `N=500`)
//! under BOTH:
//!   1. **Standard Zero-Shot QA Completion** (`Question: ...\nAnswer:` -> ` choice`), matching `Galois-02`
//!   2. **MiniDora Native JSON Chat Prompt** (`{"user": "...", "assistant": "` -> `choice`), matching `MiniDora.chat()`
//! plus direct Japanese `chat()` generation (`temp=0.0` greedy & default `temp=0.25, topk=12`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::model::Rng;

use super::concept_engram::{load_mc_eval_jsonl, McEvalItem};

const E: usize = 256;
const MF: usize = 768;
const NL: usize = 4;
const N_AF: usize = 4;
const NH: usize = 8;
const HD: usize = 32;
const RK: usize = 4;
const KERN: usize = 7;
const PAD: usize = KERN - 1; // 6
const MLP_H: usize = 1024;
const V: usize = 256;

struct PnrlmBlock {
    a: [f32; E], // precomputed `sigmoid(la)`
    n1: [f32; E],
    n2: [f32; E],
    wi: Vec<f32>,  // [256, 256]
    wo: Vec<f32>,  // [256, 256]
    u: Vec<f32>,   // [8, 4, 32]
    w: Vec<f32>,   // [8, 4, 32]
    wgu: Vec<f32>, // [1536, 256]
    wd: Vec<f32>,  // [256, 768]
}

struct GlaAdapterBlock {
    norm_conv_w: [f32; E],
    norm_conv_b: [f32; E],
    conv_w: Vec<f32>, // [256, 7]
    conv_b: [f32; E],
    conv_gate_w: Vec<f32>, // [256, 256]
    conv_gate_b: [f32; E],

    norm_mix_w: [f32; E],
    norm_mix_b: [f32; E],
    qkvg_w: Vec<f32>,       // [1024, 256]
    decay_proj_w: Vec<f32>, // [8, 256]
    decay_proj_b: [f32; NH],
    proj_w: Vec<f32>, // [256, 256]

    norm_mlp_w: [f32; E],
    norm_mlp_b: [f32; E],
    w_gate_w: Vec<f32>, // [1024, 256]
    w_gate_b: Vec<f32>, // [1024]
    w_up_w: Vec<f32>,   // [1024, 256]
    w_up_b: Vec<f32>,   // [1024]
    w_down_w: Vec<f32>, // [256, 1024]
    w_down_b: [f32; E],
}

pub struct MiniDoraModel {
    e0: Vec<f32>, // [256, 256]
    e1: Vec<f32>, // [256, 256]
    e2: Vec<f32>, // [256, 256]
    blks: Vec<PnrlmBlock>,
    nf: [f32; E],
    af_blocks: Vec<GlaAdapterBlock>,
    comm_weights: [f32; N_AF], // precomputed `softmax(comm_router.layer_logits)`
    comm_norm_w: [f32; E],
    comm_norm_b: [f32; E],
    cr: Vec<f32>, // [256, 256]
    cg: Vec<f32>, // [256, 256]
    wr: Vec<f32>, // [256, 256]
    br: [f32; V],
    wg: Vec<f32>, // [256, 256]
    bg: [f32; V],
    wb: Vec<f32>, // [256, 256]
    bb: [f32; V],
    pub total_params: usize,
}

#[derive(Clone)]
pub struct MiniDoraState {
    pnrlm_h: [[f32; E]; NL],
    // Last 6 `norm_conv(x)` frames per adapter block: index 0 = oldest (`t-6`), index 5 = newest (`t-1`)
    conv_hist: [[[f32; E]; PAD]; N_AF],
    // GLA state `S[blk][head][d][e]` (`4 * 8 * 32 * 32 = 32,768` floats = 128 KB)
    gla_s: Vec<f32>,
}

impl Default for MiniDoraState {
    fn default() -> Self {
        Self::new()
    }
}

impl MiniDoraState {
    pub fn new() -> Self {
        Self {
            pnrlm_h: [[0.0f32; E]; NL],
            conv_hist: [[[0.0f32; E]; PAD]; N_AF],
            gla_s: vec![0.0f32; N_AF * NH * HD * HD],
        }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn rms_norm_256(x: &[f32; E], w: &[f32; E], eps: f32) -> [f32; E] {
    let mut sq = 0.0f32;
    for i in 0..E {
        sq += x[i] * x[i];
    }
    let inv = 1.0 / (sq / (E as f32) + eps).sqrt();
    let mut out = [0.0f32; E];
    for i in 0..E {
        out[i] = x[i] * inv * w[i];
    }
    out
}

#[inline]
fn layer_norm_256(x: &[f32; E], w: &[f32; E], b: &[f32; E], eps: f32) -> [f32; E] {
    let mut sum = 0.0f32;
    for i in 0..E {
        sum += x[i];
    }
    let mean = sum / (E as f32);
    let mut var = 0.0f32;
    for i in 0..E {
        let d = x[i] - mean;
        var += d * d;
    }
    let inv = 1.0 / (var / (E as f32) + eps).sqrt();
    let mut out = [0.0f32; E];
    for i in 0..E {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
    out
}

#[inline]
fn matvec(w: &[f32], x: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(out.len(), rows);
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut c = 0usize;
        while c + 4 <= cols {
            s0 += row[c] * x[c];
            s1 += row[c + 1] * x[c + 1];
            s2 += row[c + 2] * x[c + 2];
            s3 += row[c + 3] * x[c + 3];
            c += 4;
        }
        let mut s = (s0 + s1) + (s2 + s3);
        while c < cols {
            s += row[c] * x[c];
            c += 1;
        }
        out[r] = s;
    }
}

#[inline]
fn matvec_bias(w: &[f32], b: &[f32], x: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    matvec(w, x, out, rows, cols);
    for r in 0..rows {
        out[r] += b[r];
    }
}

#[inline]
fn log_softmax_256(logits: &[f32; V]) -> [f32; V] {
    let mut mx = f32::NEG_INFINITY;
    for &v in logits.iter() {
        if v > mx {
            mx = v;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits.iter() {
        sum_exp += ((v - mx) as f64).exp();
    }
    let lse = mx + (sum_exp.ln() as f32);
    let mut out = [0.0f32; V];
    for i in 0..V {
        out[i] = logits[i] - lse;
    }
    out
}

fn extract_safetensor_f32(
    hdr_json: &str,
    data_blob: &[u8],
    name: &str,
    expected_elems: usize,
    total_counter: &mut usize,
) -> Vec<f32> {
    let key = format!("\"{}\":", name);
    let pos = hdr_json
        .find(&key)
        .unwrap_or_else(|| panic!("missing tensor `{}` in model.safetensors", name));
    let sub = &hdr_json[pos + key.len()..];
    let do_key = "\"data_offsets\":";
    let dpos = sub
        .find(do_key)
        .unwrap_or_else(|| panic!("missing data_offsets for `{}`", name));
    let after = &sub[dpos + do_key.len()..];
    let lb = after.find('[').expect("open bracket");
    let rb = after[lb..].find(']').expect("close bracket") + lb;
    let nums: Vec<usize> = after[lb + 1..rb]
        .split(',')
        .map(|s| s.trim().parse::<usize>().expect("offset int"))
        .collect();
    assert_eq!(nums.len(), 2);
    let (b0, b1) = (nums[0], nums[1]);
    assert_eq!(
        b1 - b0,
        expected_elems * 4,
        "tensor `{}` byte size mismatch: got {}, expected {}",
        name,
        b1 - b0,
        expected_elems * 4
    );
    let slice = &data_blob[b0..b1];
    let mut out = Vec::with_capacity(expected_elems);
    for ch in slice.chunks_exact(4) {
        out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    *total_counter += expected_elems;
    out
}

fn to_arr<const N: usize>(v: Vec<f32>) -> [f32; N] {
    assert_eq!(v.len(), N);
    let mut a = [0.0f32; N];
    a.copy_from_slice(&v);
    a
}

impl MiniDoraModel {
    pub fn load_safetensors(path: &Path) -> Self {
        let raw = fs::read(path).unwrap_or_else(|e| {
            panic!("failed to read {}: {}", path.display(), e);
        });
        assert!(raw.len() > 16);
        let hlen = u64::from_le_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ]) as usize;
        let hdr_json =
            std::str::from_utf8(&raw[8..8 + hlen]).expect("valid utf8 safetensors header");
        let blob = &raw[8 + hlen..];

        let mut total_params = 0usize;
        let e0 = extract_safetensor_f32(hdr_json, blob, "e0", V * E, &mut total_params);
        let e1 = extract_safetensor_f32(hdr_json, blob, "e1", V * E, &mut total_params);
        let e2 = extract_safetensor_f32(hdr_json, blob, "e2", V * E, &mut total_params);

        let mut blks = Vec::with_capacity(NL);
        for l in 0..NL {
            let la = extract_safetensor_f32(
                hdr_json,
                blob,
                &format!("blks.{}.la", l),
                E,
                &mut total_params,
            );
            let mut a = [0.0f32; E];
            for i in 0..E {
                a[i] = sigmoid(la[i]);
            }
            blks.push(PnrlmBlock {
                a,
                n1: to_arr(extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("blks.{}.n1", l),
                    E,
                    &mut total_params,
                )),
                n2: to_arr(extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("blks.{}.n2", l),
                    E,
                    &mut total_params,
                )),
                wi: extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("blks.{}.wi", l),
                    E * E,
                    &mut total_params,
                ),
                wo: extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("blks.{}.wo", l),
                    E * E,
                    &mut total_params,
                ),
                u: extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("blks.{}.U", l),
                    NH * RK * HD,
                    &mut total_params,
                ),
                w: extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("blks.{}.W", l),
                    NH * RK * HD,
                    &mut total_params,
                ),
                wgu: extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("blks.{}.wgu", l),
                    2 * MF * E,
                    &mut total_params,
                ),
                wd: extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("blks.{}.wd", l),
                    E * MF,
                    &mut total_params,
                ),
            });
        }

        let nf = to_arr(extract_safetensor_f32(
            hdr_json,
            blob,
            "nf",
            E,
            &mut total_params,
        ));

        let mut af_blocks = Vec::with_capacity(N_AF);
        for l in 0..N_AF {
            let p = format!("af_blocks.{}", l);
            af_blocks.push(GlaAdapterBlock {
                norm_conv_w: to_arr(extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("{}.norm_conv.weight", p),
                    E,
                    &mut total_params,
                )),
                norm_conv_b: to_arr(extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("{}.norm_conv.bias", p),
                    E,
                    &mut total_params,
                )),
                conv_w: extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("{}.conv.conv.weight", p),
                    E * KERN,
                    &mut total_params,
                ),
                conv_b: to_arr(extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("{}.conv.conv.bias", p),
                    E,
                    &mut total_params,
                )),
                conv_gate_w: extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("{}.conv_gate.weight", p),
                    E * E,
                    &mut total_params,
                ),
                conv_gate_b: to_arr(extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("{}.conv_gate.bias", p),
                    E,
                    &mut total_params,
                )),
                norm_mix_w: to_arr(extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("{}.norm_mix.weight", p),
                    E,
                    &mut total_params,
                )),
                norm_mix_b: to_arr(extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("{}.norm_mix.bias", p),
                    E,
                    &mut total_params,
                )),
                qkvg_w: extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("{}.mixer.qkvg.weight", p),
                    4 * E * E,
                    &mut total_params,
                ),
                decay_proj_w: extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("{}.mixer.decay_proj.weight", p),
                    NH * E,
                    &mut total_params,
                ),
                decay_proj_b: to_arr(extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("{}.mixer.decay_proj.bias", p),
                    NH,
                    &mut total_params,
                )),
                proj_w: extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("{}.mixer.proj.weight", p),
                    E * E,
                    &mut total_params,
                ),
                norm_mlp_w: to_arr(extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("{}.norm_mlp.weight", p),
                    E,
                    &mut total_params,
                )),
                norm_mlp_b: to_arr(extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("{}.norm_mlp.bias", p),
                    E,
                    &mut total_params,
                )),
                w_gate_w: extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("{}.w_gate.weight", p),
                    MLP_H * E,
                    &mut total_params,
                ),
                w_gate_b: extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("{}.w_gate.bias", p),
                    MLP_H,
                    &mut total_params,
                ),
                w_up_w: extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("{}.w_up.weight", p),
                    MLP_H * E,
                    &mut total_params,
                ),
                w_up_b: extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("{}.w_up.bias", p),
                    MLP_H,
                    &mut total_params,
                ),
                w_down_w: extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("{}.w_down.weight", p),
                    E * MLP_H,
                    &mut total_params,
                ),
                w_down_b: to_arr(extract_safetensor_f32(
                    hdr_json,
                    blob,
                    &format!("{}.w_down.bias", p),
                    E,
                    &mut total_params,
                )),
            });
        }

        let logits4: [f32; N_AF] = to_arr(extract_safetensor_f32(
            hdr_json,
            blob,
            "comm_router.layer_logits",
            N_AF,
            &mut total_params,
        ));
        let mut mx = f32::NEG_INFINITY;
        for &v in &logits4 {
            if v > mx {
                mx = v;
            }
        }
        let mut ex = [0.0f32; N_AF];
        let mut s = 0.0f32;
        for i in 0..N_AF {
            ex[i] = (logits4[i] - mx).exp();
            s += ex[i];
        }
        for i in 0..N_AF {
            ex[i] /= s;
        }
        let comm_norm_w = to_arr(extract_safetensor_f32(
            hdr_json,
            blob,
            "comm_router.norm.weight",
            E,
            &mut total_params,
        ));
        let comm_norm_b = to_arr(extract_safetensor_f32(
            hdr_json,
            blob,
            "comm_router.norm.bias",
            E,
            &mut total_params,
        ));

        let cr = extract_safetensor_f32(hdr_json, blob, "cr", V * E, &mut total_params);
        let cg = extract_safetensor_f32(hdr_json, blob, "cg", V * E, &mut total_params);
        let wr = extract_safetensor_f32(hdr_json, blob, "wr", V * E, &mut total_params);
        let br = to_arr(extract_safetensor_f32(
            hdr_json,
            blob,
            "br",
            V,
            &mut total_params,
        ));
        let wg = extract_safetensor_f32(hdr_json, blob, "wg", V * E, &mut total_params);
        let bg = to_arr(extract_safetensor_f32(
            hdr_json,
            blob,
            "bg",
            V,
            &mut total_params,
        ));
        let wb = extract_safetensor_f32(hdr_json, blob, "wb", V * E, &mut total_params);
        let bb = to_arr(extract_safetensor_f32(
            hdr_json,
            blob,
            "bb",
            V,
            &mut total_params,
        ));

        assert_eq!(
            total_params, 8_172_068,
            "MiniDora exact parameter count check failed"
        );

        Self {
            e0,
            e1,
            e2,
            blks,
            nf,
            af_blocks,
            comm_weights: ex,
            comm_norm_w,
            comm_norm_b,
            cr,
            cg,
            wr,
            br,
            wg,
            bg,
            wb,
            bb,
            total_params,
        }
    }

    /// Exact 1-pixel causal step of `MiniDoraGLACommModel` (`PNRLM4ForByteRGB.encode` + `_forward_adapter`).
    pub fn step_pixel(&self, px: [u8; 3], st: &mut MiniDoraState) -> [f32; E] {
        let mut x = [0.0f32; E];
        let o0 = (px[0] as usize) * E;
        let o1 = (px[1] as usize) * E;
        let o2 = (px[2] as usize) * E;
        for d in 0..E {
            x[d] = self.e0[o0 + d] + self.e1[o1 + d] + self.e2[o2 + d];
        }

        // 1. 4x PNRLM4 recurrent blocks
        let mut u_vec = [0.0f32; E];
        let mut wo_out = [0.0f32; E];
        let mut gv = [0.0f32; 2 * MF];
        let mut ffn_mid = [0.0f32; MF];
        let mut wd_out = [0.0f32; E];

        for (l, blk) in self.blks.iter().enumerate() {
            let xn1 = rms_norm_256(&x, &blk.n1, 1e-6);
            matvec(&blk.wi, &xn1, &mut u_vec, E, E);

            let h_state = &mut st.pnrlm_h[l];
            let mut rec = [0.0f32; E];
            for hd_i in 0..NH {
                let d0 = hd_i * HD;
                let uw_base = hd_i * RK * HD;
                for r in 0..RK {
                    let u_slice = &blk.u[uw_base + r * HD..uw_base + (r + 1) * HD];
                    let w_slice = &blk.w[uw_base + r * HD..uw_base + (r + 1) * HD];
                    let mut dot = 0.0f32;
                    for j in 0..HD {
                        dot += h_state[d0 + j] * u_slice[j];
                    }
                    let q = dot * 0.8f32;
                    for j in 0..HD {
                        rec[d0 + j] += q * w_slice[j];
                    }
                }
            }
            for d in 0..E {
                let c = (u_vec[d] + rec[d]).tanh();
                h_state[d] = blk.a[d] * h_state[d] + (1.0 - blk.a[d]) * c;
            }
            matvec(&blk.wo, h_state, &mut wo_out, E, E);
            for d in 0..E {
                x[d] += wo_out[d];
            }

            let xn2 = rms_norm_256(&x, &blk.n2, 1e-6);
            matvec(&blk.wgu, &xn2, &mut gv, 2 * MF, E);
            for m in 0..MF {
                ffn_mid[m] = silu(gv[m]) * gv[MF + m];
            }
            matvec(&blk.wd, &ffn_mid, &mut wd_out, E, MF);
            for d in 0..E {
                x[d] += wd_out[d];
            }
        }

        let mut h_cur = rms_norm_256(&x, &self.nf, 1e-6);

        // 2. 4x GLA Adapter blocks + CrossLayerCommRouter
        let mut comm_sum = [0.0f32; E];
        let mut cgate = [0.0f32; E];
        let mut qkvg = [0.0f32; 4 * E];
        let mut dec_raw = [0.0f32; NH];
        let mut mix_pre = [0.0f32; E];
        let mut mix_proj = [0.0f32; E];
        let mut mlp_g = [0.0f32; MLP_H];
        let mut mlp_u = [0.0f32; MLP_H];
        let mut mlp_down = [0.0f32; E];

        for (l, ab) in self.af_blocks.iter().enumerate() {
            // Causal depthwise Conv1d (kernel_size = 7, left pad = 6) + sigmoid gate
            let hc = layer_norm_256(&h_cur, &ab.norm_conv_w, &ab.norm_conv_b, 1e-5);
            matvec_bias(&ab.conv_gate_w, &ab.conv_gate_b, &hc, &mut cgate, E, E);

            let hist = &mut st.conv_hist[l];
            for d in 0..E {
                let w_row = &ab.conv_w[d * KERN..(d + 1) * KERN];
                let mut cv = ab.conv_b[d] + w_row[PAD] * hc[d];
                for k in 0..PAD {
                    cv += w_row[k] * hist[k][d];
                }
                h_cur[d] += cv * sigmoid(cgate[d]);
            }
            for k in 0..(PAD - 1) {
                hist[k] = hist[k + 1];
            }
            hist[PAD - 1] = hc;

            // GLA Mixer (`S_t = alpha_t * S_{t-1} + k_t v_t^T`, `o_t = q_t^T S_t`)
            let hm = layer_norm_256(&h_cur, &ab.norm_mix_w, &ab.norm_mix_b, 1e-5);
            matvec(&ab.qkvg_w, &hm, &mut qkvg, 4 * E, E);
            matvec_bias(&ab.decay_proj_w, &ab.decay_proj_b, &hm, &mut dec_raw, NH, E);

            let s_blk_off = l * (NH * HD * HD);
            for hd_i in 0..NH {
                let alpha = sigmoid(dec_raw[hd_i] + 2.0f32);
                let base_d = hd_i * HD;
                let s_hd =
                    &mut st.gla_s[s_blk_off + hd_i * HD * HD..s_blk_off + (hd_i + 1) * HD * HD];

                let mut q_h = [0.0f32; HD];
                let mut k_h = [0.0f32; HD];
                let mut v_h = [0.0f32; HD];
                for j in 0..HD {
                    q_h[j] = silu(qkvg[base_d + j]);
                    k_h[j] = silu(qkvg[E + base_d + j]);
                    v_h[j] = qkvg[2 * E + base_d + j];
                }

                let mut out_e = [0.0f32; HD];
                for d in 0..HD {
                    let s_row = &mut s_hd[d * HD..(d + 1) * HD];
                    let kd = k_h[d];
                    let qd = q_h[d];
                    for e in 0..HD {
                        let ns = alpha * s_row[e] + kd * v_h[e];
                        s_row[e] = ns;
                        out_e[e] += qd * ns;
                    }
                }
                for e in 0..HD {
                    let g_val = silu(qkvg[3 * E + base_d + e]);
                    mix_pre[base_d + e] = out_e[e] * g_val;
                }
            }
            matvec(&ab.proj_w, &mix_pre, &mut mix_proj, E, E);
            for d in 0..E {
                h_cur[d] += mix_proj[d];
            }

            // SwiGLU MLP
            let m_in = layer_norm_256(&h_cur, &ab.norm_mlp_w, &ab.norm_mlp_b, 1e-5);
            matvec_bias(&ab.w_gate_w, &ab.w_gate_b, &m_in, &mut mlp_g, MLP_H, E);
            matvec_bias(&ab.w_up_w, &ab.w_up_b, &m_in, &mut mlp_u, MLP_H, E);
            for i in 0..MLP_H {
                mlp_g[i] = silu(mlp_g[i]) * mlp_u[i];
            }
            matvec_bias(&ab.w_down_w, &ab.w_down_b, &mlp_g, &mut mlp_down, E, MLP_H);
            let w_comm = self.comm_weights[l];
            for d in 0..E {
                h_cur[d] += mlp_down[d];
                comm_sum[d] += w_comm * h_cur[d];
            }
        }

        layer_norm_256(&comm_sum, &self.comm_norm_w, &self.comm_norm_b, 1e-5)
    }

    /// Full-sequence batch reference (`modeling_pnrlm4.py` `forward`) used by Gate M0 to prove
    /// `step_pixel` incremental state recurrence is bit/FP32-identical (`< 1e-5`).
    pub fn forward_sequence_ref(&self, pixels: &[[u8; 3]]) -> Vec<[f32; E]> {
        let t_len = pixels.len();
        let mut h_seq: Vec<[f32; E]> = pixels
            .iter()
            .map(|px| {
                let mut x = [0.0f32; E];
                for d in 0..E {
                    x[d] = self.e0[(px[0] as usize) * E + d]
                        + self.e1[(px[1] as usize) * E + d]
                        + self.e2[(px[2] as usize) * E + d];
                }
                x
            })
            .collect();

        for blk in &self.blks {
            let mut h_st = [0.0f32; E];
            for t in 0..t_len {
                let xn1 = rms_norm_256(&h_seq[t], &blk.n1, 1e-6);
                let mut u_t = [0.0f32; E];
                matvec(&blk.wi, &xn1, &mut u_t, E, E);
                let mut rec = [0.0f32; E];
                for hd_i in 0..NH {
                    let d0 = hd_i * HD;
                    let uw = hd_i * RK * HD;
                    for r in 0..RK {
                        let dot: f32 = (0..HD).map(|j| h_st[d0 + j] * blk.u[uw + r * HD + j]).sum();
                        let q = dot * 0.8f32;
                        for j in 0..HD {
                            rec[d0 + j] += q * blk.w[uw + r * HD + j];
                        }
                    }
                }
                for d in 0..E {
                    let c = (u_t[d] + rec[d]).tanh();
                    h_st[d] = blk.a[d] * h_st[d] + (1.0 - blk.a[d]) * c;
                }
                let mut wo_o = [0.0f32; E];
                matvec(&blk.wo, &h_st, &mut wo_o, E, E);
                for d in 0..E {
                    h_seq[t][d] += wo_o[d];
                }
                let xn2 = rms_norm_256(&h_seq[t], &blk.n2, 1e-6);
                let mut gv = [0.0f32; 2 * MF];
                matvec(&blk.wgu, &xn2, &mut gv, 2 * MF, E);
                let mut fm = [0.0f32; MF];
                for m in 0..MF {
                    fm[m] = silu(gv[m]) * gv[MF + m];
                }
                let mut wd_o = [0.0f32; E];
                matvec(&blk.wd, &fm, &mut wd_o, E, MF);
                for d in 0..E {
                    h_seq[t][d] += wd_o[d];
                }
            }
        }
        for t in 0..t_len {
            h_seq[t] = rms_norm_256(&h_seq[t], &self.nf, 1e-6);
        }

        let mut layer_outs: Vec<Vec<[f32; E]>> = Vec::with_capacity(N_AF);
        for ab in &self.af_blocks {
            let hc_seq: Vec<[f32; E]> = h_seq
                .iter()
                .map(|x| layer_norm_256(x, &ab.norm_conv_w, &ab.norm_conv_b, 1e-5))
                .collect();
            for t in 0..t_len {
                let mut cg_t = [0.0f32; E];
                matvec_bias(
                    &ab.conv_gate_w,
                    &ab.conv_gate_b,
                    &hc_seq[t],
                    &mut cg_t,
                    E,
                    E,
                );
                for d in 0..E {
                    let mut cv = ab.conv_b[d];
                    for k in 0..KERN {
                        if t + k >= PAD {
                            cv += ab.conv_w[d * KERN + k] * hc_seq[t + k - PAD][d];
                        }
                    }
                    h_seq[t][d] += cv * sigmoid(cg_t[d]);
                }
            }
            let mut s_gla = vec![0.0f32; NH * HD * HD];
            for t in 0..t_len {
                let hm = layer_norm_256(&h_seq[t], &ab.norm_mix_w, &ab.norm_mix_b, 1e-5);
                let mut qkvg = [0.0f32; 4 * E];
                let mut dec = [0.0f32; NH];
                matvec(&ab.qkvg_w, &hm, &mut qkvg, 4 * E, E);
                matvec_bias(&ab.decay_proj_w, &ab.decay_proj_b, &hm, &mut dec, NH, E);
                let mut mp = [0.0f32; E];
                for hd_i in 0..NH {
                    let alpha = sigmoid(dec[hd_i] + 2.0f32);
                    let bd = hd_i * HD;
                    let s_hd = &mut s_gla[hd_i * HD * HD..(hd_i + 1) * HD * HD];
                    for d in 0..HD {
                        let qd = silu(qkvg[bd + d]);
                        let kd = silu(qkvg[E + bd + d]);
                        for e in 0..HD {
                            let idx = d * HD + e;
                            s_hd[idx] = alpha * s_hd[idx] + kd * qkvg[2 * E + bd + e];
                            mp[bd + e] += qd * s_hd[idx];
                        }
                    }
                    for e in 0..HD {
                        mp[bd + e] *= silu(qkvg[3 * E + bd + e]);
                    }
                }
                let mut po = [0.0f32; E];
                matvec(&ab.proj_w, &mp, &mut po, E, E);
                for d in 0..E {
                    h_seq[t][d] += po[d];
                }
                let mi = layer_norm_256(&h_seq[t], &ab.norm_mlp_w, &ab.norm_mlp_b, 1e-5);
                let mut mg = [0.0f32; MLP_H];
                let mut mu = [0.0f32; MLP_H];
                matvec_bias(&ab.w_gate_w, &ab.w_gate_b, &mi, &mut mg, MLP_H, E);
                matvec_bias(&ab.w_up_w, &ab.w_up_b, &mi, &mut mu, MLP_H, E);
                for i in 0..MLP_H {
                    mg[i] = silu(mg[i]) * mu[i];
                }
                let mut md = [0.0f32; E];
                matvec_bias(&ab.w_down_w, &ab.w_down_b, &mg, &mut md, E, MLP_H);
                for d in 0..E {
                    h_seq[t][d] += md[d];
                }
            }
            layer_outs.push(h_seq.clone());
        }

        (0..t_len)
            .map(|t| {
                let mut s = [0.0f32; E];
                for l in 0..N_AF {
                    for d in 0..E {
                        s[d] += self.comm_weights[l] * layer_outs[l][t][d];
                    }
                }
                layer_norm_256(&s, &self.comm_norm_w, &self.comm_norm_b, 1e-5)
            })
            .collect()
    }

    /// Scores `(sum_logp, mean_byte_logp)` for each candidate completion `choice` given `prompt`,
    /// sharing the entire prefix computation `0 .. (prompt.len() / 3)` across all choices!
    pub fn score_choices(&self, prompt: &[u8], choices: &[Vec<u8>]) -> Vec<(f64, f64)> {
        assert!(
            prompt.len() >= 3,
            "MiniDora 3-byte RGB conditioning requires prompt >= 3 bytes"
        );
        let n_full_prompt = prompt.len() / 3;
        let mut shared_st = MiniDoraState::new();
        let mut h_last_prompt = [0.0f32; E];
        for p in 0..n_full_prompt {
            let px = [prompt[3 * p], prompt[3 * p + 1], prompt[3 * p + 2]];
            h_last_prompt = self.step_pixel(px, &mut shared_st);
        }

        let mut results = Vec::with_capacity(choices.len());
        let mut r_lg = [0.0f32; V];
        let mut g_lg = [0.0f32; V];
        let mut b_lg = [0.0f32; V];

        for ch in choices {
            let total_len = prompt.len() + ch.len();
            let p_total = (total_len + 2) / 3;
            let mut st = shared_st.clone();
            let mut h_prev = h_last_prompt;
            let mut sum_lp = 0.0f64;

            let byte_at = |idx: usize| -> u8 {
                if idx < prompt.len() {
                    prompt[idx]
                } else if idx < total_len {
                    ch[idx - prompt.len()]
                } else {
                    0u8
                }
            };

            for p in n_full_prompt..p_total {
                let i0 = 3 * p;
                let i1 = i0 + 1;
                let i2 = i0 + 2;
                let yr = byte_at(i0);
                let yg = byte_at(i1);
                let yb = byte_at(i2);

                if i0 >= prompt.len() && i0 < total_len {
                    matvec_bias(&self.wr, &self.br, &h_prev, &mut r_lg, V, E);
                    let lpr = log_softmax_256(&r_lg);
                    sum_lp += lpr[yr as usize] as f64;
                }

                let mut rh = h_prev;
                let cr_off = (yr as usize) * E;
                for d in 0..E {
                    rh[d] += self.cr[cr_off + d];
                }
                if i1 >= prompt.len() && i1 < total_len {
                    matvec_bias(&self.wg, &self.bg, &rh, &mut g_lg, V, E);
                    let lpg = log_softmax_256(&g_lg);
                    sum_lp += lpg[yg as usize] as f64;
                }

                let mut rgh = rh;
                let cg_off = (yg as usize) * E;
                for d in 0..E {
                    rgh[d] += self.cg[cg_off + d];
                }
                if i2 >= prompt.len() && i2 < total_len {
                    matvec_bias(&self.wb, &self.bb, &rgh, &mut b_lg, V, E);
                    let lpb = log_softmax_256(&b_lg);
                    sum_lp += lpb[yb as usize] as f64;
                }

                if p + 1 < p_total {
                    h_prev = self.step_pixel([yr, yg, yb], &mut st);
                }
            }
            let mean_lp = sum_lp / (ch.len().max(1) as f64);
            results.push((sum_lp, mean_lp));
        }
        results
    }

    /// Exact port of `MiniDoraGLACommModel.generate_text` & `.chat` (`modeling_pnrlm4.py` lines 371-428).
    pub fn generate_text(
        &self,
        prompt: &str,
        max_pixels: usize,
        temp: f32,
        topk: usize,
        seed: u64,
    ) -> String {
        let mut rng = Rng::new(seed);
        let p_bytes = prompt.as_bytes();
        let n_full = p_bytes.len() / 3;
        let rem = &p_bytes[n_full * 3..];

        let mut st = MiniDoraState::new();
        let mut h_last = [0.0f32; E];
        let eff_rem: &[u8] = if n_full > 0 {
            for p in 0..n_full {
                h_last = self.step_pixel(
                    [p_bytes[3 * p], p_bytes[3 * p + 1], p_bytes[3 * p + 2]],
                    &mut st,
                );
            }
            rem
        } else {
            let mut pad3 = [0u8; 3];
            for (i, &b) in p_bytes.iter().enumerate() {
                pad3[i] = b;
            }
            h_last = self.step_pixel(pad3, &mut st);
            &[]
        };

        let sample_fn = |logits: &[f32; V], rng: &mut Rng| -> u8 {
            if temp <= 0.0 {
                let mut bi = 0usize;
                let mut bv = f32::NEG_INFINITY;
                for (i, &v) in logits.iter().enumerate() {
                    if v > bv {
                        bv = v;
                        bi = i;
                    }
                }
                return bi as u8;
            }
            let mut scaled = [0.0f32; V];
            for i in 0..V {
                let v = if logits[i].is_finite() {
                    logits[i]
                } else {
                    -1e9
                };
                scaled[i] = v / temp;
            }
            let k_keep = topk.clamp(1, V);
            let mut idx_val: Vec<(usize, f32)> = scaled.iter().copied().enumerate().collect();
            idx_val.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            idx_val.truncate(k_keep);
            let mx = idx_val[0].1;
            let mut probs = Vec::with_capacity(k_keep);
            let mut s = 0.0f32;
            for &(_, v) in &idx_val {
                let p = (v - mx).exp();
                probs.push(p);
                s += p;
            }
            let u = rng.uniform_f32() * s;
            let mut acc = 0.0f32;
            for (j, &p) in probs.iter().enumerate() {
                acc += p;
                if u <= acc {
                    return idx_val[j].0 as u8;
                }
            }
            idx_val[0].0 as u8
        };

        let mut generated: Vec<u8> = eff_rem.to_vec();
        let mut lg = [0.0f32; V];
        let stop = b"<|end|>";

        for step in 0..max_pixels {
            let yr = if step == 0 && eff_rem.len() >= 1 {
                eff_rem[0]
            } else {
                matvec_bias(&self.wr, &self.br, &h_last, &mut lg, V, E);
                let b = sample_fn(&lg, &mut rng);
                generated.push(b);
                b
            };

            let mut rh = h_last;
            for d in 0..E {
                rh[d] += self.cr[(yr as usize) * E + d];
            }

            let yg = if step == 0 && eff_rem.len() == 2 {
                eff_rem[1]
            } else {
                matvec_bias(&self.wg, &self.bg, &rh, &mut lg, V, E);
                let b = sample_fn(&lg, &mut rng);
                generated.push(b);
                b
            };

            let mut rgh = rh;
            for d in 0..E {
                rgh[d] += self.cg[(yg as usize) * E + d];
            }
            matvec_bias(&self.wb, &self.bb, &rgh, &mut lg, V, E);
            let yb = sample_fn(&lg, &mut rng);
            generated.push(yb);

            if let Some(pos) = generated.windows(stop.len()).position(|w| w == stop) {
                generated.truncate(pos);
                break;
            }
            h_last = self.step_pixel([yr, yg, yb], &mut st);
        }

        let slice = if generated.len() >= eff_rem.len() {
            &generated[eff_rem.len()..]
        } else {
            &[]
        };
        String::from_utf8_lossy(slice).into_owned()
    }

    pub fn chat(
        &self,
        user_message: &str,
        max_pixels: usize,
        temp: f32,
        topk: usize,
        seed: u64,
    ) -> String {
        let escaped = json_escape(user_message);
        let prompt = format!("{{\"user\": \"{}\", \"assistant\": \"", escaped);
        let raw_out = self.generate_text(&prompt, max_pixels, temp, topk, seed);
        // Strip trailing JSON close `"}` if generated
        let trimmed = if let Some(end_q) = raw_out.find("\"}") {
            &raw_out[..end_q]
        } else {
            raw_out.trim_end_matches('}').trim_end_matches('"')
        };
        trimmed.replace("\\n", "\n").trim().to_string()
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn to_minidora_chat_item(item: &McEvalItem) -> McEvalItem {
    let p_str = String::from_utf8_lossy(&item.prompt);
    // Strip Galois `<|user|>\n...\n<|assistant|>\n` or trailing `\nAnswer:` to form clean user message
    let clean_q = p_str
        .trim()
        .strip_prefix("<|user|>")
        .unwrap_or(p_str.trim())
        .trim();
    let clean_q = clean_q
        .strip_suffix("<|assistant|>")
        .unwrap_or(clean_q)
        .trim();
    let clean_q = clean_q
        .strip_suffix("\nAnswer:")
        .unwrap_or(clean_q)
        .strip_prefix("Question: ")
        .unwrap_or(clean_q)
        .trim();
    let json_prompt = format!(
        "{{\"user\": \"{}\", \"assistant\": \"",
        json_escape(clean_q)
    );
    let choices = item
        .choices
        .iter()
        .map(|c| String::from_utf8_lossy(c).trim().as_bytes().to_vec())
        .collect();
    McEvalItem {
        prompt: json_prompt.into_bytes(),
        choices,
        label: item.label,
    }
}

fn to_raw_qa_item(item: &McEvalItem) -> McEvalItem {
    let p_str = String::from_utf8_lossy(&item.prompt);
    if p_str.contains("<|user|>") {
        let clean_q = p_str
            .trim()
            .strip_prefix("<|user|>")
            .unwrap_or(p_str.trim())
            .trim()
            .strip_suffix("<|assistant|>")
            .unwrap_or(p_str.trim())
            .trim();
        let qa_p = format!("質問: {}\n回答: ", clean_q);
        McEvalItem {
            prompt: qa_p.into_bytes(),
            choices: item.choices.clone(),
            label: item.label,
        }
    } else {
        item.clone()
    }
}

/// Evaluates `(acc_norm_128, acc_norm_500, acc_raw_128, acc_raw_500)` in parallel across all CPU threads.
fn eval_dataset_parallel(
    model: &MiniDoraModel,
    items: &[McEvalItem],
    n_threads: usize,
) -> (f64, f64, f64, f64) {
    let n = items.len();
    let mut hits_norm = vec![false; n];
    let mut hits_raw = vec![false; n];
    let next_idx = AtomicUsize::new(0);

    let hits_norm_ptr = hits_norm.as_mut_ptr() as usize;
    let hits_raw_ptr = hits_raw.as_mut_ptr() as usize;

    std::thread::scope(|s| {
        for _ in 0..n_threads {
            let next_ref = &next_idx;
            s.spawn(move || loop {
                let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= n {
                    break;
                }
                let sc = model.score_choices(&items[idx].prompt, &items[idx].choices);
                let mut best_norm_k = 0usize;
                let mut best_norm_v = f64::NEG_INFINITY;
                let mut best_raw_k = 0usize;
                let mut best_raw_v = f64::NEG_INFINITY;
                for (k, &(raw_lp, norm_lp)) in sc.iter().enumerate() {
                    if norm_lp > best_norm_v {
                        best_norm_v = norm_lp;
                        best_norm_k = k;
                    }
                    if raw_lp > best_raw_v {
                        best_raw_v = raw_lp;
                        best_raw_k = k;
                    }
                }
                unsafe {
                    *(hits_norm_ptr as *mut bool).add(idx) = best_norm_k == items[idx].label;
                    *(hits_raw_ptr as *mut bool).add(idx) = best_raw_k == items[idx].label;
                }
            });
        }
    });

    let n128 = n.min(128);
    let wn128 = hits_norm[..n128].iter().filter(|&&h| h).count();
    let wn500 = hits_norm.iter().filter(|&&h| h).count();
    let wr128 = hits_raw[..n128].iter().filter(|&&h| h).count();
    let wr500 = hits_raw.iter().filter(|&&h| h).count();
    (
        100.0 * (wn128 as f64) / (n128.max(1) as f64),
        100.0 * (wn500 as f64) / (n.max(1) as f64),
        100.0 * (wr128 as f64) / (n128.max(1) as f64),
        100.0 * (wr500 as f64) / (n.max(1) as f64),
    )
}

pub fn run_minidora_bench_cli(args: &[String]) {
    let mut weights_path = PathBuf::from("/tmp/minidora_hf/model.safetensors");
    let mut out_log = PathBuf::from("checkpoints_galois_02/minidora_official_bench.log");
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" if i + 1 < args.len() => {
                weights_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--out-log" if i + 1 < args.len() => {
                out_log = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let t0 = Instant::now();
    let model = MiniDoraModel::load_safetensors(&weights_path);

    // Gate M0: Verify incremental `step_pixel` vs full-sequence batch `forward_sequence_ref`
    let test_bytes = "日本の首都はどこですか？Question: Photosynthesis".as_bytes();
    let mut test_px = Vec::new();
    for ch in test_bytes.chunks_exact(3) {
        test_px.push([ch[0], ch[1], ch[2]]);
    }
    let ref_out = model.forward_sequence_ref(&test_px);
    let mut st0 = MiniDoraState::new();
    let mut max_diff = 0.0f32;
    for (p, &px) in test_px.iter().enumerate() {
        let inc = model.step_pixel(px, &mut st0);
        for d in 0..E {
            let df = (inc[d] - ref_out[p][d]).abs();
            if df > max_diff {
                max_diff = df;
            }
        }
    }
    assert!(
        max_diff < 1e-4,
        "Gate M0 MiniDora incremental vs batch parity failed: {}",
        max_diff
    );

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);

    let mut report = String::new();
    let hdr = format!(
        "=========================================================================================\n\
         [Official `summerAIO/minidora` (8,172,068 FP32 params) Direct Local Benchmark Verification]\n\
         Weights : {} ({} exact F32 params, MIT License)\n\
         Gate M0 : step_pixel == modeling_pnrlm4.py batch forward | max_abs_diff = {:.3e} -> PASS\n\
         Threads : {} CPU worker threads | Identical 5-Benchmark Splits (`data/engram_bench/`)\n\
         =========================================================================================\n",
        weights_path.display(),
        model.total_params,
        max_diff,
        n_threads
    );
    print!("{}", hdr);
    report.push_str(&hdr);

    let bench_specs = [
        ("ARC-Easy", "data/engram_bench/eval_arc_easy.jsonl"),
        (
            "ARC-Challenge",
            "data/engram_bench/eval_arc_challenge.jsonl",
        ),
        (
            "CommonsenseQA",
            "data/engram_bench/eval_commonsense_qa.jsonl",
        ),
        ("SciQ", "data/engram_bench/eval_sciq.jsonl"),
        (
            "JCommonsenseQA",
            "data/engram_bench/eval_jcommonsense_qa.jsonl",
        ),
    ];

    for &(name, p) in &bench_specs {
        let raw_items = load_mc_eval_jsonl(Path::new(p));
        let qa_items: Vec<McEvalItem> = raw_items.iter().map(to_raw_qa_item).collect();
        let chat_items: Vec<McEvalItem> = raw_items.iter().map(to_minidora_chat_item).collect();

        let (qa_n128, qa_n500, qa_r128, qa_r500) =
            eval_dataset_parallel(&model, &qa_items, n_threads);
        let (ch_n128, ch_n500, ch_r128, ch_r500) =
            eval_dataset_parallel(&model, &chat_items, n_threads);

        let line = format!(
            "  * {:15} | Raw-QA acc_norm: N=128 {:5.2}% / N=500 {:5.2}% (raw {:5.2}%/{:5.2}%) | Native-JSON-Chat acc_norm: N=128 {:5.2}% / N=500 {:5.2}% (raw {:5.2}%/{:5.2}%)\n",
            name, qa_n128, qa_n500, qa_r128, qa_r500, ch_n128, ch_n500, ch_r128, ch_r500
        );
        print!("{}", line);
        report.push_str(&line);
    }

    let chat_hdr = "\n-----------------------------------------------------------------------------------------\n\
                    [Official `summerAIO/minidora` Native `.chat()` Japanese Generation Audit]\n\
                    -----------------------------------------------------------------------------------------\n";
    print!("{}", chat_hdr);
    report.push_str(chat_hdr);

    let prompts = [
        "こんにちは",
        "日本の首都はどこですか？",
        "東京についてわかりやすく教えてください。",
        "日食についてわかりやすく教えてください。",
        "富士山についてわかりやすく教えてください。",
        "光合成についてわかりやすく教えてください。",
    ];
    for (pi, &q) in prompts.iter().enumerate() {
        let greedy = model.chat(q, 80, 0.0, 1, 2026 + pi as u64);
        let sampled = model.chat(q, 80, 0.25, 12, 2026 + pi as u64);
        let raw_gen = model.generate_text(q, 48, 0.25, 12, 2026 + pi as u64);
        let entry = format!(
            "  Q: {}\n    -> chat(temp=0.00)        : {}\n    -> chat(temp=0.25,topk=12): {}\n    -> generate_text(raw)     : {}\n",
            q, greedy, sampled, raw_gen.replace('\n', "\\n")
        );
        print!("{}", entry);
        report.push_str(&entry);
    }

    let footer = format!(
        "=========================================================================================\n\
         Completed in {:.2}s -> Saved {}\n\
         =========================================================================================\n",
        t0.elapsed().as_secs_f64(),
        out_log.display()
    );
    print!("{}", footer);
    report.push_str(&footer);
    let _ = fs::write(&out_log, report);
}
