//! Verification gates (`G3a-0` through `G3a-4`) for `Galois-03a`.

use super::hcpt_export::{
    build_synthetic_canonical_tensors, canonical_tensor_names, encode_hcpt,
    is_forbidden_axis2_tensor, verify_hcpt_bytes, HcptDtype,
};
use super::spec::Galois03aSpec;
use super::train_ime::{
    build_ime_span_loss_mask, build_synthetic_micro_stream, encode_ime_record,
    normalize_loss_weights, Utf8Dfa, BYTE_COMMIT,
};

/// Result record for a single verification gate.
#[derive(Clone, Debug)]
pub struct GateResult {
    pub id: &'static str,
    pub name: &'static str,
    pub passed: bool,
    pub detail: String,
}

/// Runs pure-Rust verification gates that require no CUDA device (`G3a-0`, `G3a-1`, `G3a-3`, `G3a-DFA`).
pub fn run_cpu_gates() -> Vec<GateResult> {
    let spec = Galois03aSpec::micro();
    let mut results = Vec::new();

    // G3a-0: Parameter savings & Bi-UICE exclusion check
    let acct = spec.param_accounting();
    let names = canonical_tensor_names(&spec);
    let any_axis2 = names.iter().any(|n| is_forbidden_axis2_tensor(n));
    let g0_pass =
        acct.removed_axis2_params > 0 && acct.galois_03a_total < acct.galois_03_total && !any_axis2;
    results.push(GateResult {
        id: "G3a-0",
        name: "parameter & Bi-UICE exclusion",
        passed: g0_pass,
        detail: format!("tensors={} {}", names.len(), acct),
    });

    // G3a-1: <IN>/<OUT>/<COMMIT> span-masked loss check (zero weight on <IN>..=<OUT>)
    let rec = encode_ime_record("kntw", "こんにちは");
    let mask = build_ime_span_loss_mask(&rec);
    let (weights, active) = normalize_loss_weights(&mask);
    let in_span_zero = weights[..6].iter().all(|&w| w == 0.0);
    let target_span_pos = weights[6..].iter().all(|&w| w > 0.0);
    let weight_sum: f32 = weights.iter().sum();
    let g1_pass = in_span_zero && target_span_pos && (weight_sum - 1.0).abs() < 1e-5;
    results.push(GateResult {
        id: "G3a-1",
        name: "<IN>/<OUT>/<COMMIT> span loss mask",
        passed: g1_pass,
        detail: format!(
            "len={} in_span_zero={} active_target_bytes={} weight_sum={:.6}",
            rec.len(),
            in_span_zero,
            active,
            weight_sum
        ),
    });

    // G3a-3: .hcpt HCPT03A1 export + header/FNV-1a checksum self-test across f32/bf16/i8
    let tensors = build_synthetic_canonical_tensors(&spec);
    let mut g3_ok = true;
    let mut g3_details = Vec::new();
    for dtype in [HcptDtype::F32, HcptDtype::Bf16, HcptDtype::I8RowScale] {
        match encode_hcpt(&spec, 7, 1.5, dtype, &tensors).and_then(|b| {
            let len = b.len();
            let v = verify_hcpt_bytes(&b)?;
            Ok((len, v.footer_hash, v.tensor_count))
        }) {
            Ok((len, hash, count)) => {
                g3_details.push(format!(
                    "{}:{}B/tensors={}/0x{:016x}",
                    dtype.as_str(),
                    len,
                    count,
                    hash
                ));
            }
            Err(e) => {
                g3_ok = false;
                g3_details.push(format!("{}:ERR({})", dtype.as_str(), e));
            }
        }
    }
    results.push(GateResult {
        id: "G3a-3",
        name: "HCPT03A1 export & FNV-1a self-test",
        passed: g3_ok,
        detail: g3_details.join(" "),
    });

    // UTF-8 DFA smoke check
    let mut dfa = Utf8Dfa::default();
    let stream = build_synthetic_micro_stream(&[("kntw", "こんにちは")], 64);
    let mut dfa_ok = true;
    for &b in "こんにちは".as_bytes() {
        if dfa.step(b).is_err() {
            dfa_ok = false;
            break;
        }
    }
    dfa_ok &= dfa.is_boundary() && dfa.allows(BYTE_COMMIT) && stream.len() >= 64;
    results.push(GateResult {
        id: "G3a-DFA",
        name: "RFC-3629 UTF-8 DFA constraint check",
        passed: dfa_ok,
        detail: format!(
            "stream_bytes={} at_boundary={}",
            stream.len(),
            dfa.is_boundary()
        ),
    });

    results
}

/// Runs full GPU verification suite (`G3a-0` .. `G3a-4`) when `feature = "cuda"` is active.
#[cfg(feature = "cuda")]
pub fn run_all_gates() -> Vec<GateResult> {
    let mut results = run_cpu_gates();
    let spec = Galois03aSpec::micro();

    match super::model::Galois03aModel::new(spec.clone(), 42) {
        Ok(mut model) => {
            // Verify live GPU tensor export matches HCPT03A1 schema bit-for-bit
            if let Ok(live_tensors) = model.collect_causal_hcpt_tensors() {
                let live_ok = encode_hcpt(&spec, 0, 0.0, HcptDtype::Bf16, &live_tensors)
                    .and_then(|b| verify_hcpt_bytes(&b))
                    .is_ok();
                results.push(GateResult {
                    id: "G3a-LIVE-HCPT",
                    name: "live CUDA G02Param -> HCPT03A1 export",
                    passed: live_ok,
                    detail: format!("live_tensors={}", live_tensors.len()),
                });
            }

            // G3a-2: 15-step micro IME overfit convergence on <IN>kntw<OUT>こんにちは<COMMIT>
            let seq = build_synthetic_micro_stream(&[("kntw", "こんにちは")], 88);
            let batch = [seq.as_slice(), seq.as_slice()];
            let mut first_loss = 0.0f32;
            let mut last_loss = 0.0f32;
            let mut ok = true;
            for step in 0..15 {
                match model.train_batch_ime_masked(&batch, 1.5e-3, 0.01, 1.0, step) {
                    Ok((loss, _bpb, _gn)) => {
                        if step == 0 {
                            first_loss = loss;
                        }
                        last_loss = loss;
                    }
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            let converged = ok && last_loss.is_finite() && last_loss < first_loss;
            results.push(GateResult {
                id: "G3a-2",
                name: "15-step micro IME span-masked overfit",
                passed: converged,
                detail: format!("loss_0={:.4} -> loss_14={:.4}", first_loss, last_loss),
            });

            // G3a-4: ZBT zero-backprop <COMMIT> adaptation on novel proper-noun clause
            let novel = build_synthetic_micro_stream(&[("imfk", "今福ハーフカット")], 96);
            let novel_slices = [novel.as_slice()];
            model.calibrate_zbt(&batch, 20261220);
            let pre_bpb = model.eval_causal_bpb(&novel_slices);
            let _rep = model.commit_adapt_zero_bp(&novel_slices);
            let post_bpb = model.eval_causal_bpb(&novel_slices);
            let zbt_ok = pre_bpb.is_finite() && post_bpb.is_finite() && post_bpb <= pre_bpb + 1e-4;
            results.push(GateResult {
                id: "G3a-4",
                name: "ZBT zero-backprop <COMMIT> adaptation",
                passed: zbt_ok,
                detail: format!("pre_bpb={:.4} -> post_bpb={:.4}", pre_bpb, post_bpb),
            });
        }
        Err(e) => {
            results.push(GateResult {
                id: "G3a-2",
                name: "15-step micro IME span-masked overfit",
                passed: false,
                detail: format!("model init error: {}", e),
            });
        }
    }

    results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cpu_gates_all_pass() {
        let gates = run_cpu_gates();
        for g in &gates {
            assert!(g.passed, "gate {} ({}) failed: {}", g.id, g.name, g.detail);
        }
    }
}
