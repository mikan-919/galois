//! Section 4 (`Algorithm 1`): Provenance-Gated Streaming Plasticity & Mini-RSI Verifier Hook (`src/next/zbt/provenance.rs`).
//!
//! Enforces strict 1-bit provenance boundary management `pi_prov in {0, 1}`:
//!   1. `ObserveExternal` (`pi_prov = 1`): External user inputs, unseen repositories, technical docs ->
//!      Clock-0 (SRAM/MES-KV) AND Clock-1/2 weights update in real time.
//!   2. `GenerateUnverified` (`pi_prov = 0`): Model's own sampled decode bytes -> Clock-1/2 weights are
//!      strictly read-only (`0x00000000` bit diff guaranteed by Gate Z0); only Clock-0 slots advance.
//!   3. `CommitVerified` (`pi_prov = 1` retroactive commit): Self-generated code or reasoning trace that
//!      passes an external deterministic verifier (`rustc` compile+test)
//!      is replayed for 1 forward pass with `pi_prov = 1` to commit the verified discovery into Clock-1/2.

use std::process::Command;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProvenanceMode {
    /// External ground-truth input stream (`pi_prov = 1`).
    ObserveExternal,
    /// Unverified self-generated decode tokens (`pi_prov = 0`, zero weight mutation).
    GenerateUnverified,
    /// Retroactive commit after passing deterministic external verification (`pi_prov = 1`).
    CommitVerified,
}

impl ProvenanceMode {
    #[inline]
    pub fn bit(self) -> u8 {
        match self {
            Self::ObserveExternal | Self::CommitVerified => 1,
            Self::GenerateUnverified => 0,
        }
    }

    #[inline]
    pub fn updates_weights(self) -> bool {
        self.bit() != 0
    }
}

/// Compact per-byte provenance mask (`0` = self-generated unverified, `1` = external or verifier-passed).
#[derive(Clone, Debug)]
pub struct ProvenanceMask {
    bits: Vec<u8>,
}

impl ProvenanceMask {
    pub fn uniform(len: usize, mode: ProvenanceMode) -> Self {
        Self {
            bits: vec![mode.bit(); len],
        }
    }

    pub fn from_spans(total_len: usize, verified_ranges: &[(usize, usize)]) -> Self {
        let mut bits = vec![0u8; total_len];
        for &(s, e) in verified_ranges {
            let end = e.min(total_len);
            if s < end {
                bits[s..end].fill(1);
            }
        }
        Self { bits }
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bits
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.bits.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bits.is_empty()
    }

    #[inline]
    pub fn any_plastic(&self) -> bool {
        self.bits.iter().any(|&b| b != 0)
    }

    #[inline]
    pub fn active_count(&self) -> usize {
        self.bits.iter().filter(|&&b| b != 0).count()
    }
}

/// Tracks cumulative provenance audit counters across a resident ZBT session.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProvenanceGate {
    pub external_bytes_observed: u64,
    pub self_gen_bytes_frozen: u64,
    pub verified_commits_accepted: u64,
    pub verified_commits_rejected: u64,
    pub verified_bytes_committed: u64,
}

impl ProvenanceGate {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn mask_for_chunk(&mut self, chunk_len: usize, mode: ProvenanceMode) -> ProvenanceMask {
        match mode {
            ProvenanceMode::ObserveExternal => {
                self.external_bytes_observed += chunk_len as u64;
            }
            ProvenanceMode::GenerateUnverified => {
                self.self_gen_bytes_frozen += chunk_len as u64;
            }
            ProvenanceMode::CommitVerified => {
                self.verified_commits_accepted += 1;
                self.verified_bytes_committed += chunk_len as u64;
            }
        }
        ProvenanceMask::uniform(chunk_len, mode)
    }

    /// Evaluates a candidate generated trajectory with a deterministic `VerifierHook`.
    /// Returns `Some(ProvenanceMask(1))` ONLY if verification succeeds; otherwise returns `None`
    /// so hallucinated or non-compiling outputs never contaminate Clock-1/2 weights.
    pub fn verify_for_commit<V: VerifierHook>(
        &mut self,
        candidate_bytes: &[u8],
        verifier: &V,
    ) -> Option<ProvenanceMask> {
        if verifier.verify(candidate_bytes) {
            self.verified_commits_accepted += 1;
            self.verified_bytes_committed += candidate_bytes.len() as u64;
            Some(ProvenanceMask::uniform(
                candidate_bytes.len(),
                ProvenanceMode::CommitVerified,
            ))
        } else {
            self.verified_commits_rejected += 1;
            None
        }
    }
}

/// Deterministic external verifier interface for `Algorithm 1` Step 3 (`commit_verified` / Mini-RSI hook).
pub trait VerifierHook {
    fn verify(&self, candidate_bytes: &[u8]) -> bool;
}

/// Fast zero-subprocess UTF-8 + balanced-delimiter structural verifier for unit & gate checks.
pub struct StructuralCodeVerifier;

impl VerifierHook for StructuralCodeVerifier {
    fn verify(&self, candidate_bytes: &[u8]) -> bool {
        let Ok(txt) = std::str::from_utf8(candidate_bytes) else {
            return false;
        };
        if txt.trim().is_empty() {
            return false;
        }
        let mut stack = Vec::with_capacity(32);
        for ch in txt.chars() {
            match ch {
                '{' | '(' | '[' => stack.push(ch),
                '}' => {
                    if stack.pop() != Some('{') {
                        return false;
                    }
                }
                ')' => {
                    if stack.pop() != Some('(') {
                        return false;
                    }
                }
                ']' => {
                    if stack.pop() != Some('[') {
                        return false;
                    }
                }
                _ => {}
            }
        }
        stack.is_empty()
    }
}

/// External deterministic compiler / logic solver verifier (`rustc --crate-type lib`).
pub struct ExternalCommandVerifier {
    pub program: String,
    pub args: Vec<String>,
}

impl VerifierHook for ExternalCommandVerifier {
    fn verify(&self, candidate_bytes: &[u8]) -> bool {
        if std::str::from_utf8(candidate_bytes).is_err() {
            return false;
        }
        let tmp_path = format!("/tmp/zbt_verify_cand_{}.rs", std::process::id());
        if std::fs::write(&tmp_path, candidate_bytes).is_err() {
            return false;
        }
        let mut cmd = Command::new(&self.program);
        for a in &self.args {
            cmd.arg(a);
        }
        cmd.arg(&tmp_path);
        let ok = cmd.output().map(|o| o.status.success()).unwrap_or(false);
        let _ = std::fs::remove_file(&tmp_path);
        ok
    }
}
