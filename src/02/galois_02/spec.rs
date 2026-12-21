//! Galois-02 Architecture Specifications, Scale Presets, Parameter Accounting & Optimizer Descriptors.

use crate::backend::Buf;
use crate::model::Rng;

pub const MAX_LOOPS: usize = 6;
pub const MAX_B_PER_CHAR: usize = 4;
pub const MAX_C_PER_WORD: usize = 4;
pub const MAX_B_PER_WORD: usize = 10; // strictly injective: <= 5 prior bytes + <= 4-byte UTF-8 char = <= 9 < 10
pub const MAX_W_PER_MACRO: usize = 5;
pub const UMES_TOTAL_DIM: usize = 64; // 4 heads x 16 hd (128 O(1) erase-copy slots)
pub const ENGRAM_SLOTS: usize = 4096; // 4 orders (N=2,3,4,6) causal byte N-gram hash slots

#[inline]
pub const fn engram_hd_for_dbyte(db: usize) -> usize {
    let h = db / 4;
    if h < 8 {
        8
    } else if h > 64 {
        64
    } else {
        h
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Galois02Spec {
    pub name: &'static str,
    // Tier 1: UTF-8 Character Wing (L2-SRAM resident)
    pub d1: usize,
    pub h1: usize,
    pub ffn1: usize,
    pub n_t1_left: usize,
    pub n_t1_right: usize,
    pub swa_t1: usize,
    // Tier 2: Subword / Word Wing + Delayed O(1) 128-Slot U-MES-KV (L2-SRAM resident)
    pub d2: usize,
    pub h2: usize,
    pub ffn2_left: usize,
    pub ffn2_right: usize,
    pub n_t2_left: usize,
    pub n_t2_right: usize,
    pub swa_t2: usize,
    // Tier 3: Thinking Trunk (Prelude + Weight-Tied Shared-Bank Looped 4-Expert MES-MoE + Coda)
    pub d3: usize,
    pub h3: usize,
    pub h3_mem: usize, // 4-Expert Shared-Bank heads (each hd_mem = 16)
    pub ffn3_outer: usize,
    pub ffn3_core: usize,
    pub n_prelude: usize,
    pub n_core: usize,
    pub n_coda: usize,
    pub default_loops: usize,
    pub swa_t3: usize,
    pub rope_base: f32,
    pub dfa_penalty: f32,
}

/// Fast `< 1.0s` GPU finite-difference gradcheck & causality verification preset (`hd = 32` warp-exact).
pub const SPEC_MICRO: Galois02Spec = Galois02Spec {
    name: "micro-gradcheck",
    d1: 32,
    h1: 1,
    ffn1: 48,
    n_t1_left: 1,
    n_t1_right: 1,
    swa_t1: 8,
    d2: 32,
    h2: 1,
    ffn2_left: 48,
    ffn2_right: 48,
    n_t2_left: 1,
    n_t2_right: 2,
    swa_t2: 8,
    d3: 64,
    h3: 2,
    h3_mem: 2,
    ffn3_outer: 96,
    ffn3_core: 96,
    n_prelude: 1,
    n_core: 2,
    n_coda: 1,
    default_loops: 2,
    swa_t3: 8,
    rope_base: 10000.0,
    dfa_penalty: 12.0,
};

/// Lightweight `~8.2M` unique (`~20M` effective @ R=3) interactive Web Studio preset.
pub const SPEC_MINI_8M: Galois02Spec = Galois02Spec {
    name: "mini-8m",
    d1: 64,
    h1: 1,
    ffn1: 192,
    n_t1_left: 1,
    n_t1_right: 1,
    swa_t1: 8,
    d2: 128,
    h2: 2,
    ffn2_left: 384,
    ffn2_right: 384,
    n_t2_left: 2,
    n_t2_right: 2,
    swa_t2: 8,
    d3: 256,
    h3: 4,
    h3_mem: 8,
    ffn3_outer: 768,
    ffn3_core: 1408,
    n_prelude: 1,
    n_core: 4,
    n_coda: 1,
    default_loops: 3,
    swa_t3: 64,
    rope_base: 10000.0,
    dfa_penalty: 12.0,
};

/// Fast verification gate `~49M` unique (`~109M` effective @ R=3) preset (`d_trunk = 512`).
pub const SPEC_GATE_48M: Galois02Spec = Galois02Spec {
    name: "gate-48m",
    d1: 128,
    h1: 2,
    ffn1: 384,
    n_t1_left: 2,
    n_t1_right: 2,
    swa_t1: 8,
    d2: 256,
    h2: 4,
    ffn2_left: 768,
    ffn2_right: 896,
    n_t2_left: 2,
    n_t2_right: 3,
    swa_t2: 8,
    d3: 512,
    h3: 8,
    h3_mem: 16,
    ffn3_outer: 1536,
    ffn3_core: 2816,
    n_prelude: 2,
    n_core: 6,
    n_coda: 2,
    default_loops: 3,
    swa_t3: 64,
    rope_base: 10000.0,
    dfa_penalty: 12.0,
};

/// Mid-tier `~150M` unique (`~327M` effective @ R=3) preset (`d_trunk = 1024`).
pub const SPEC_BASE_145M: Galois02Spec = Galois02Spec {
    name: "base-145m",
    d1: 192,
    h1: 3,
    ffn1: 640,
    n_t1_left: 2,
    n_t1_right: 2,
    swa_t1: 8,
    d2: 384,
    h2: 6,
    ffn2_left: 1280,
    ffn2_right: 1536,
    n_t2_left: 2,
    n_t2_right: 3,
    swa_t2: 8,
    d3: 1024,
    h3: 16,
    h3_mem: 24,
    ffn3_outer: 2560,
    ffn3_core: 3328,
    n_prelude: 2,
    n_core: 6,
    n_coda: 2,
    default_loops: 3,
    swa_t3: 64,
    rope_base: 10000.0,
    dfa_penalty: 12.0,
};

/// Flagship `Galois-02 Pro`: `~391M` unique -> `~925M` effective @ R=3 (`d1=256, d2=512, d3=1536`).
pub const SPEC_PRO_385M: Galois02Spec = Galois02Spec {
    name: "pro-385m",
    d1: 256,
    h1: 4,
    ffn1: 1152,
    n_t1_left: 3,
    n_t1_right: 3,
    swa_t1: 8,
    d2: 512,
    h2: 8,
    ffn2_left: 2304,
    ffn2_right: 2560,
    n_t2_left: 2,
    n_t2_right: 4,
    swa_t2: 8,
    d3: 1536,
    h3: 24,
    h3_mem: 32,
    ffn3_outer: 2304,
    ffn3_core: 8832,
    n_prelude: 2,
    n_core: 6,
    n_coda: 2,
    default_loops: 3,
    swa_t3: 64,
    rope_base: 10000.0,
    dfa_penalty: 12.0,
};

pub fn resolve_preset(name: &str) -> Galois02Spec {
    match name.trim().to_ascii_lowercase().as_str() {
        "micro" | "micro-gradcheck" | "debug" => SPEC_MICRO,
        "mini" | "mini-8m" | "8m" => SPEC_MINI_8M,
        "gate" | "gate-48m" | "48m" => SPEC_GATE_48M,
        "base" | "base-145m" | "145m" => SPEC_BASE_145M,
        "pro" | "pro-385m" | "385m" | "1b" | "flagship" => SPEC_PRO_385M,
        _ => SPEC_GATE_48M,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ParamBreakdown {
    pub tier1_left: usize,
    pub tier1_right: usize,
    pub tier2_left: usize,
    pub tier2_right: usize,
    pub tier3_outer: usize,
    pub tier3_core_unique: usize,
    pub unique_total: usize,
    pub effective_total: usize,
    pub wings_w4a16_mb: f64,
    pub o1_stream_state_kib: f64,
    pub est_gflops_per_byte: f64,
}

impl Galois02Spec {
    pub fn breakdown(&self, r_loops: usize) -> ParamBreakdown {
        let r = r_loops.max(1);
        let swa_blk = |d: usize, ffn: usize| -> usize { 4 * d * d + 2 * d * ffn + 2 * d };
        let spin_blk = |d: usize, h: usize, ffn: usize| -> usize {
            let b4 = (d / h) / 4;
            4 * d * d + d * (h * b4 * 8) + 2 * d * ffn + 2 * d
        };

        let db = self.d2;
        let hd_eng = engram_hd_for_dbyte(db);
        let cat_eng = 4 * hd_eng;
        let n_bl = self.n_t2_left.min(2).max(1);
        let n_br = self.n_t2_right;
        let win_bl = 4usize;
        let win_br = 6usize;

        let t1_l = 256 * db
            + n_bl * swa_blk(db, self.ffn2_left)
            + (MAX_B_PER_WORD * db) * db
            + 2 * db
            + 2 * (db * UMES_TOTAL_DIM)
            + 4 * db;
        let engram_sparse = 4 * (ENGRAM_SLOTS * hd_eng);
        let t1_r = 3 * (4 * 32 * 16)
            + 4 * db
            + db * db
            + 2 * (db * UMES_TOTAL_DIM)
            + 3 * (257 * db)
            + engram_sparse
            + db * cat_eng
            + MAX_B_PER_WORD * db
            + n_br * swa_blk(db, self.ffn2_right)
            + db
            + 16 * db
            + 256 * db;
        let t2_l = 0usize;
        let t2_r = 0usize;

        let t3_adapters = self.d3 * db
            + 3 * self.d3
            + (MAX_B_PER_WORD * db) * self.d3
            + db * self.d3
            + MAX_LOOPS * self.d3
            + MAX_LOOPS * 6
            + self.n_core * 4;
        let t3_outer = t3_adapters
            + (self.n_prelude + self.n_coda) * spin_blk(self.d3, self.h3, self.ffn3_outer);

        let d_mem = self.h3_mem * 16;
        let core_one = spin_blk(self.d3, self.h3, self.ffn3_core)
            + 3 * (self.d3 * d_mem)
            + d_mem * self.d3
            + self.d3 * 4
            + self.d3 * self.h3_mem
            + self.h3_mem;
        let t3_core_u = self.n_core * core_one;

        let unique_total = t1_l + t1_r + t2_l + t2_r + t3_outer + t3_core_u;
        let effective_total = t1_l + t1_r + t2_l + t2_r + t3_outer + r * t3_core_u;

        let wings_params = t1_l + t1_r;
        // W4A16 (0.5 bytes/weight + group-128 FP16 scale ~0.5625 B/param)
        let wings_w4a16_mb = (wings_params as f64) * 0.5625 / (1024.0 * 1024.0);

        // O(1) streaming inference state:
        //   - Unified Shared 4-Expert Bank across R loops: R * h3_mem * 4 * 256 * 4B
        //   - Delayed 128-slot U-MES-KV + 2-clause delay ring: ~24 KiB
        //   - SWA rings (Byte Causal Wing + Word Trunk): bounded constant window
        let shared_bank_bytes = r * self.h3_mem * 4 * 256 * 4;
        let umes_bytes = 3 * (4 * 32 * 16 * 4);
        let swa_bytes = (n_bl * win_bl + n_br * win_br) * db * 2 * 2
            + (self.n_prelude + r * self.n_core + self.n_coda) * self.swa_t3 * self.d3 * 2 * 2;
        let o1_stream_state_kib = ((shared_bank_bytes + umes_bytes + swa_bytes) as f64) / 1024.0;

        // Training FLOPs/Byte (~6 * N_dense_active / rate_tier; sparse hash tables gather O(1) rows):
        //   Byte Causal Wing runs at 1.00 B/step, Word Looped Trunk runs at ~4.20 B/step
        let dense_wing = (t1_l + t1_r).saturating_sub(engram_sparse);
        let flops_per_byte =
            6.0 * ((dense_wing as f64) / 1.00 + ((t3_outer + r * t3_core_u) as f64) / 4.20);

        ParamBreakdown {
            tier1_left: t1_l,
            tier1_right: t1_r,
            tier2_left: t2_l,
            tier2_right: t2_r,
            tier3_outer: t3_outer,
            tier3_core_unique: t3_core_u,
            unique_total,
            effective_total,
            wings_w4a16_mb,
            o1_stream_state_kib,
            est_gflops_per_byte: flops_per_byte / 1e9,
        }
    }
}

/// Differentiable parameter buffer with RC-Muon / AdamW moments and shape metadata.
pub struct G02Param {
    pub w: Buf,
    pub g: Buf,
    pub m: Buf,
    pub v: Buf,
    pub rows: usize,
    pub cols: usize,
    pub use_rc_muon: bool,
    pub wd_mult: f32,
    pub muon_chunks: usize,
}

impl G02Param {
    pub fn matrix(rows: usize, cols: usize, std: f32, rng: &mut Rng) -> Self {
        let len = rows * cols;
        // RC-Muon orthogonalizes 2D hidden weight matrices with both dims >= 16;
        // note `rc_muon` stores `v[0..rows]` (row variance) + `v_meta[0..2]` at `v[rows..rows+2]`!
        let use_rc_muon = rows >= 16 && cols >= 16;
        let v_len = if use_rc_muon { rows + 2 } else { len };
        Self {
            w: rng.normal_buf(len, std),
            g: Buf::zeros(len),
            m: Buf::zeros(len),
            v: Buf::zeros(v_len),
            rows,
            cols,
            use_rc_muon,
            wd_mult: 1.0,
            muon_chunks: 1,
        }
    }

    /// Contiguous `[n_experts, sub_rows, cols]` expert tensor where each expert `[sub_rows, cols]`
    /// is orthogonalized independently in batched `RC-Muon` with disjoint `v[c * (sub_rows + 2) ..]`.
    pub fn expert_batched_matrix(
        n_experts: usize,
        sub_rows: usize,
        cols: usize,
        std: f32,
        rng: &mut Rng,
    ) -> Self {
        assert!(n_experts >= 1 && sub_rows > 0 && cols > 0);
        let rows = n_experts * sub_rows;
        let len = rows * cols;
        let use_rc_muon = sub_rows >= 16 && cols >= 16;
        let v_len = if use_rc_muon {
            n_experts * (sub_rows + 2)
        } else {
            len
        };
        Self {
            w: rng.normal_buf(len, std),
            g: Buf::zeros(len),
            m: Buf::zeros(len),
            v: Buf::zeros(v_len),
            rows,
            cols,
            use_rc_muon,
            wd_mult: 1.0,
            muon_chunks: if use_rc_muon { n_experts } else { 1 },
        }
    }

    pub fn embed_or_head(rows: usize, cols: usize, std: f32, rng: &mut Rng) -> Self {
        let len = rows * cols;
        Self {
            w: rng.normal_buf(len, std),
            g: Buf::zeros(len),
            m: Buf::zeros(len),
            v: Buf::zeros(len),
            rows,
            cols,
            use_rc_muon: false,
            wd_mult: 0.1,
            muon_chunks: 1,
        }
    }

    pub fn vector_fill(len: usize, val: f32) -> Self {
        Self {
            w: Buf::from_slice(&vec![val; len]),
            g: Buf::zeros(len),
            m: Buf::zeros(len),
            v: Buf::zeros(len),
            rows: 1,
            cols: len,
            use_rc_muon: false,
            wd_mult: 0.0,
            muon_chunks: 1,
        }
    }

    pub fn vector_normal(len: usize, std: f32, rng: &mut Rng) -> Self {
        Self {
            w: rng.normal_buf(len, std),
            g: Buf::zeros(len),
            m: Buf::zeros(len),
            v: Buf::zeros(len),
            rows: 1,
            cols: len,
            use_rc_muon: false,
            wd_mult: 0.0,
            muon_chunks: 1,
        }
    }
}

pub fn print_all_presets() {
    println!("=================================================================================================================");
    println!("  Galois-02: 3-Tier Self-Sync UICE-Net x Shared-Bank Looped 4-Expert MES-MoE — Scale Presets");
    println!("=================================================================================================================");
    println!(
        "  {: <16} | {: >10} | {: >11} | {: >9} | {: >9} | {: >10} | {: >12}",
        "Preset", "Unique", "Eff (R=3)", "d1/d2/d3", "L2 Wings", "O(1) State", "Train Cost"
    );
    for sp in [
        SPEC_MICRO,
        SPEC_MINI_8M,
        SPEC_GATE_48M,
        SPEC_BASE_145M,
        SPEC_PRO_385M,
    ] {
        let b = sp.breakdown(sp.default_loops);
        println!(
            "  {: <16} | {: >8.2}M | {: >9.2}M | {:>3}/{:>3}/{:>4} | {: >6.2} MB | {: >7.1} KiB | {: >7.3} GF/B",
            sp.name,
            (b.unique_total as f64) / 1e6,
            (b.effective_total as f64) / 1e6,
            sp.d1,
            sp.d2,
            sp.d3,
            b.wings_w4a16_mb,
            b.o1_stream_state_kib,
            b.est_gflops_per_byte
        );
    }
    println!("=================================================================================================================");
}
