//! Finalized Galois-04 architectural presets, hard guardrails, and VRAM accounting.

pub const RTX_5060_TI_L2_BYTES: usize = 32 * 1024 * 1024;
pub const RTX_5060_TI_VRAM_BYTES: usize = 16 * 1024 * 1024 * 1024;

pub const GATE_MANIFEST: &[(&str, &str, &str)] = &[
    (
        "G4-0",
        "2-Stage ICENet Compression & Boundary",
        "UTF-8 -> ~4B word -> ~12..16B phrase (3.0..4.0x Trunk stride)",
    ),
    (
        "G4-1",
        "O(1) 128KB Gated-Delta WY Equivalence",
        "W=32 WY lower-triangular solve == sequential delta & multi-overwrite recall",
    ),
    (
        "G4-2",
        "Single-Router Cooldown MES-MoE Tensor-Core",
        "Shared router + gamma cooldown across R=2..8 + BF16 Tensor-Core Grouped SwiGLU",
    ),
    (
        "G4-3",
        "8 B/param V-Free RC-Muon 16GB Envelope",
        "BF16 + FP32 Master (No-FP8) step fits < 16 GiB VRAM",
    ),
    (
        "G4-4",
        "Sparse-Slot ZBT Zero-Drift & ARL R>=2",
        "0.000% R=1 exit rate & ||Delta_W P||_F == 0.0 in null(P^T)",
    ),
    (
        "G4-5",
        "De-ICE Vector-Split + L2 T=2 Micro-Refine",
        "Collision-free parallel byte decode from (y, S) with weights < 32 MiB L2",
    ),
    (
        "G4-6",
        "Iso-Wallclock Convergence vs Galois-03",
        "Multi-block 1-pass Loop Trunk + De-ICE convergence on open-licensed corpora",
    ),
    (
        "G4-7",
        "Strict Causal Zero-Future-Leakage",
        "Prefix spans, Trunk y_p, S_p @ q, and De-ICE next-phrase logits have 0.00e0 future leakage",
    ),
];

#[derive(Clone, Debug)]
pub struct Galois04Config {
    pub preset: &'static str,
    // Entry: 2-Stage Hierarchical ICENet (`ICE 1 -> ICE 2`)
    pub d1_byte: usize,
    pub d2_word: usize,
    pub d3_phrase: usize,
    pub ice1_layers: usize,
    pub ice2_layers: usize,
    pub target_bytes_per_word: f32,
    pub target_words_per_phrase: f32,
    // Trunk Stage 1: GOPA Spin(4) + O(1) Gated-Delta Matrix Whiteboard S
    pub trunk_blocks: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub wy_chunk_size: usize,
    pub gopa_k_hyp: usize,
    // Trunk Stage 2: Single-Router Cooldown MES-MoE + 8 B/param V-Free RC-Muon
    pub n_shared_experts: usize,
    pub n_routed_experts: usize,
    pub top_k: usize,
    pub moe_inter_dim: usize,
    pub router_cooldown_gamma: f32,
    pub router_history_decay: f32,
    // Trunk Stage 3: Sparse-Slot ZBT + ARL (strictly R >= 2)
    pub zbt_slots: usize,
    pub zbt_protected_rank: usize,
    pub min_arl_loops: usize,
    pub max_arl_loops_train: usize,
    pub max_arl_loops_eval: usize,
    pub target_arl_depth: f32,
    // Exit: De-ICE Vector-Split Pyramid + L2-Resident T=2 Surface Micro-Refine
    pub de_ice2_max_words: usize,
    pub de_ice1_max_bytes: usize,
    pub micro_refine_layers: usize,
    pub micro_refine_steps: usize,
    // Hard Guardrails
    pub allow_fp8: bool,
    pub global_kv_cache_bytes: usize,
}

#[derive(Clone, Debug)]
pub struct ParamVramEstimate {
    pub entry_ice_params: usize,
    pub trunk_stage1_gopa_delta_params: usize,
    pub trunk_stage2_shared_params: usize,
    pub trunk_stage2_routed_active_params: usize,
    pub trunk_stage2_routed_total_params: usize,
    pub trunk_stage3_zbt_arl_params: usize,
    pub exit_de_ice_params: usize,
    pub exit_micro_refine_params: usize,
    pub active_unique_params: usize,
    pub total_unique_params: usize,
    pub whiteboard_s_bytes: usize,
    pub total_whiteboard_s_bytes: usize,
    pub micro_refine_weight_bytes: usize,
    pub rc_muon_8b_model_optim_bytes: usize,
    pub adamw_16b_reference_bytes: usize,
}

impl Galois04Config {
    pub fn from_preset(name: &str) -> Option<Self> {
        match name {
            "mini" | "mini-34m" => Some(Self {
                preset: "mini",
                d1_byte: 128,
                d2_word: 256,
                d3_phrase: 512,
                ice1_layers: 2,
                ice2_layers: 2,
                target_bytes_per_word: 4.0,
                target_words_per_phrase: 3.1,
                trunk_blocks: 3,
                n_heads: 8,
                head_dim: 32,
                wy_chunk_size: 32,
                gopa_k_hyp: 4,
                n_shared_experts: 1,
                n_routed_experts: 4,
                top_k: 2,
                moe_inter_dim: 768,
                router_cooldown_gamma: 0.35,
                router_history_decay: 0.5,
                zbt_slots: 256,
                zbt_protected_rank: 64,
                min_arl_loops: 2,
                max_arl_loops_train: 3,
                max_arl_loops_eval: 6,
                target_arl_depth: 2.30,
                de_ice2_max_words: 5,
                de_ice1_max_bytes: 8,
                micro_refine_layers: 2,
                micro_refine_steps: 2,
                allow_fp8: false,
                global_kv_cache_bytes: 0,
            }),
            // Iso-Galois-03 `base-145m` (`~200.8M` unique params) direct comparison & first production preset!
            "base-200m" | "base-145m" | "iso-03" | "default" => Some(Self {
                preset: "base-200m",
                d1_byte: 192,
                d2_word: 384,
                d3_phrase: 1024,
                ice1_layers: 2,
                ice2_layers: 2,
                target_bytes_per_word: 4.0,
                target_words_per_phrase: 3.1,
                trunk_blocks: 6,
                n_heads: 16,
                head_dim: 64,
                wy_chunk_size: 32,
                gopa_k_hyp: 4,
                n_shared_experts: 1,
                n_routed_experts: 6,
                top_k: 2,
                moe_inter_dim: 1280,
                router_cooldown_gamma: 0.35,
                router_history_decay: 0.5,
                zbt_slots: 512,
                zbt_protected_rank: 96,
                min_arl_loops: 2,
                max_arl_loops_train: 3,
                max_arl_loops_eval: 6,
                target_arl_depth: 2.25,
                de_ice2_max_words: 5,
                de_ice1_max_bytes: 8,
                micro_refine_layers: 2,
                micro_refine_steps: 2,
                allow_fp8: false,
                global_kv_cache_bytes: 0,
            }),
            "gate" | "gate-290m" => Some(Self {
                preset: "gate",
                d1_byte: 160,
                d2_word: 384,
                d3_phrase: 896,
                ice1_layers: 2,
                ice2_layers: 3,
                target_bytes_per_word: 4.0,
                target_words_per_phrase: 3.1,
                trunk_blocks: 6,
                n_heads: 14,
                head_dim: 64,
                wy_chunk_size: 32,
                gopa_k_hyp: 4,
                n_shared_experts: 1,
                n_routed_experts: 8,
                top_k: 2,
                moe_inter_dim: 1792,
                router_cooldown_gamma: 0.35,
                router_history_decay: 0.5,
                zbt_slots: 512,
                zbt_protected_rank: 96,
                min_arl_loops: 2,
                max_arl_loops_train: 3,
                max_arl_loops_eval: 6,
                target_arl_depth: 2.30,
                de_ice2_max_words: 5,
                de_ice1_max_bytes: 8,
                micro_refine_layers: 2,
                micro_refine_steps: 2,
                allow_fp8: false,
                global_kv_cache_bytes: 0,
            }),
            "base-1b" | "scale-1b" => Some(Self {
                preset: "base-1b",
                d1_byte: 192,
                d2_word: 512,
                d3_phrase: 1280,
                ice1_layers: 2,
                ice2_layers: 3,
                target_bytes_per_word: 4.0,
                target_words_per_phrase: 3.1,
                trunk_blocks: 8,
                n_heads: 16,
                head_dim: 64,
                wy_chunk_size: 32,
                gopa_k_hyp: 4,
                n_shared_experts: 1,
                n_routed_experts: 12,
                top_k: 2,
                moe_inter_dim: 3072,
                router_cooldown_gamma: 0.35,
                router_history_decay: 0.5,
                zbt_slots: 1024,
                zbt_protected_rank: 128,
                min_arl_loops: 2,
                max_arl_loops_train: 4,
                max_arl_loops_eval: 8,
                target_arl_depth: 2.40,
                de_ice2_max_words: 5,
                de_ice1_max_bytes: 8,
                micro_refine_layers: 3,
                micro_refine_steps: 2,
                allow_fp8: false,
                global_kv_cache_bytes: 0,
            }),
            _ => None,
        }
    }

    pub fn whiteboard_state_bytes(&self) -> usize {
        self.n_heads * self.head_dim * self.head_dim * 2
    }

    pub fn validate_invariants(&self) -> Result<(), &'static str> {
        if self.allow_fp8 {
            return Err("FP8 quantization is strictly forbidden (BF16 + FP32 Master only)");
        }
        if self.min_arl_loops < 2 {
            return Err("ARL minimum loop depth must be >= 2 (0.000% R=1 enforced)");
        }
        if self.max_arl_loops_train < self.min_arl_loops
            || self.target_arl_depth < self.min_arl_loops as f32
        {
            return Err("ARL max_arl_loops_train and target_arl_depth must be >= min_arl_loops");
        }
        if self.global_kv_cache_bytes != 0 {
            return Err("O(L) Global KV cache is forbidden; state must remain O(1)");
        }
        if self.top_k > self.n_routed_experts || self.top_k == 0 {
            return Err("Invalid MES-MoE Top-K configuration");
        }
        if self.d3_phrase % 4 != 0 {
            return Err("d3_phrase must be divisible by 4 for GOPA Spin(4) S^3 blocks");
        }
        let est = self.estimate_params_and_vram();
        if est.micro_refine_weight_bytes >= RTX_5060_TI_L2_BYTES {
            return Err("Exit Micro-Refine weights must fit inside 32 MiB L2 cache");
        }
        if est.rc_muon_8b_model_optim_bytes >= RTX_5060_TI_VRAM_BYTES {
            return Err("8 B/param V-Free RC-Muon state exceeds 16 GiB RTX 5060 Ti VRAM");
        }
        Ok(())
    }

    pub fn estimate_params_and_vram(&self) -> ParamVramEstimate {
        let d1 = self.d1_byte;
        let d2 = self.d2_word;
        let d3 = self.d3_phrase;

        // Exact parameter match to live `Galois04Engine` trainable tensors:
        let ice1_per_lyr = d1 + 5 * d1 + d1 + 6 * d1 * d1;
        let ice2_per_lyr = d2 + 5 * d2 + d2 + 6 * d2 * d2;
        let entry_ice_params = 256 * d1
            + d1
            + self.ice1_layers * ice1_per_lyr
            + d2 * (2 * d1)
            + d2
            + self.ice2_layers * ice2_per_lyr
            + d3 * (self.de_ice2_max_words * d2);

        let attn_dim = self.n_heads * self.head_dim;
        let stage1_per_block = d3
            + self.gopa_k_hyp * (d3 / 4) * 4
            + self.gopa_k_hyp * d3
            + 6 * d3
            + 4 * (d3 * attn_dim)
            + 2 * (d3 * self.n_heads + self.n_heads)
            + 3 * self.n_heads;
        let trunk_stage1_gopa_delta_params = self.trunk_blocks * stage1_per_block;

        let expert_params = 3 * d3 * self.moe_inter_dim;
        let shared_and_gates_per_block = d3
            + d3 * self.n_routed_experts
            + self.n_shared_experts * expert_params
            + d3 * attn_dim
            + d3;
        let trunk_stage2_shared_params = self.trunk_blocks * shared_and_gates_per_block;
        let trunk_stage2_routed_active_params = self.trunk_blocks * self.top_k * expert_params;
        let trunk_stage2_routed_total_params =
            self.trunk_blocks * self.n_routed_experts * expert_params;

        let trunk_stage3_zbt_arl_params = d3 + d3 * d3 + d3;

        let w_hd = if d2 % 64 == 0 { 64 } else { 32 };
        let n_w_heads = d2 / w_hd;
        let de_ice2 = 2 * d3
            + self.de_ice2_max_words * d2 * d3
            + self.de_ice2_max_words * d3
            + (9 * d2 + 7 * d2 * d2)
            + 2 * attn_dim * d2
            + (d2 + 4 * d2 * d2 + 2 * n_w_heads);
        let de_ice1 =
            d2 + self.de_ice1_max_bytes * d1 * d2 + self.de_ice1_max_bytes * d2 + d1 + 256 * d1;
        let exit_de_ice_params = de_ice2 + de_ice1;
        let exit_micro_refine_params =
            272 * d1 + self.micro_refine_layers * (d1 + 17 * d1 + 6 * d1 * d1);

        let non_routed = entry_ice_params
            + trunk_stage1_gopa_delta_params
            + trunk_stage2_shared_params
            + trunk_stage3_zbt_arl_params
            + exit_de_ice_params
            + exit_micro_refine_params;
        let active_unique_params = non_routed + trunk_stage2_routed_active_params;
        let total_unique_params = non_routed + trunk_stage2_routed_total_params;

        let whiteboard_s_bytes = self.whiteboard_state_bytes();
        let total_whiteboard_s_bytes = whiteboard_s_bytes * self.trunk_blocks;
        let micro_refine_weight_bytes = exit_micro_refine_params * 2;
        let rc_muon_8b_model_optim_bytes = total_unique_params * 8;
        let adamw_16b_reference_bytes = total_unique_params * 16;

        ParamVramEstimate {
            entry_ice_params,
            trunk_stage1_gopa_delta_params,
            trunk_stage2_shared_params,
            trunk_stage2_routed_active_params,
            trunk_stage2_routed_total_params,
            trunk_stage3_zbt_arl_params,
            exit_de_ice_params,
            exit_micro_refine_params,
            active_unique_params,
            total_unique_params,
            whiteboard_s_bytes,
            total_whiteboard_s_bytes,
            micro_refine_weight_bytes,
            rc_muon_8b_model_optim_bytes,
            adamw_16b_reference_bytes,
        }
    }

    pub fn print_human_summary(&self, est: &ParamVramEstimate, cuda_abi: Option<i32>) {
        let m = 1_000_000.0_f64;
        let gib = (1024.0_f64).powi(3);
        let bytes_per_phrase = self.target_bytes_per_word * self.target_words_per_phrase;
        println!(
            "=== Galois-04 Preset '{}' (CUDA ABI: {:?}) ===",
            self.preset, cuda_abi
        );
        println!(
            "  Entry  (2-Stage ICENet) : UTF-8 (d1={}) -> ICE1 ~{:.1}B/w (d2={}) -> ICE2 ~{:.1}B/phrase (d3={})",
            self.d1_byte,
            self.target_bytes_per_word,
            self.d2_word,
            bytes_per_phrase,
            self.d3_phrase
        );
        println!(
            "  Trunk  (ARL R={}..{}/{}) : {} blocks | Whiteboard S: {} KiB/blk ({} KiB total O(1)) | WY W={}",
            self.min_arl_loops,
            self.max_arl_loops_train,
            self.max_arl_loops_eval,
            self.trunk_blocks,
            est.whiteboard_s_bytes / 1024,
            est.total_whiteboard_s_bytes / 1024,
            self.wy_chunk_size
        );
        println!(
            "  MES-MoE (Single Router) : {} Shared + Top-{} / {} Routed (inter={}, gamma={:.2}, No-FP8)",
            self.n_shared_experts,
            self.top_k,
            self.n_routed_experts,
            self.moe_inter_dim,
            self.router_cooldown_gamma
        );
        println!(
            "  Exit   (De-ICE + L2)    : 1->{} words -> 1->{} bytes + T={} Micro-Refine ({:.2} MiB < 32 MiB L2)",
            self.de_ice2_max_words,
            self.de_ice1_max_bytes,
            self.micro_refine_steps,
            est.micro_refine_weight_bytes as f64 / (1024.0 * 1024.0)
        );
        println!(
            "  Params & 8 B/p RC-Muon  : Active {:.2}M / Total {:.2}M | Model+Optim {:.2} GiB (vs AdamW {:.2} GiB)",
            est.active_unique_params as f64 / m,
            est.total_unique_params as f64 / m,
            est.rc_muon_8b_model_optim_bytes as f64 / gib,
            est.adamw_16b_reference_bytes as f64 / gib
        );
    }

    pub fn to_summary_json(&self, est: &ParamVramEstimate, cuda_abi: Option<i32>) -> String {
        let abi_val = cuda_abi.unwrap_or(0);
        format!(
            "{{\"preset\":\"{}\",\"cuda_abi\":{},\"d1\":{},\"d2\":{},\"d3\":{},\"trunk_blocks\":{},\"min_arl_loops\":{},\"allow_fp8\":{},\"whiteboard_s_bytes\":{},\"total_whiteboard_s_bytes\":{},\"micro_refine_weight_bytes\":{},\"active_unique_params\":{},\"total_unique_params\":{},\"rc_muon_8b_bytes\":{}}}",
            self.preset,
            abi_val,
            self.d1_byte,
            self.d2_word,
            self.d3_phrase,
            self.trunk_blocks,
            self.min_arl_loops,
            self.allow_fp8,
            est.whiteboard_s_bytes,
            est.total_whiteboard_s_bytes,
            est.micro_refine_weight_bytes,
            est.active_unique_params,
            est.total_unique_params,
            est.rc_muon_8b_model_optim_bytes
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_presets_satisfy_hard_invariants() {
        for name in ["mini", "base-200m", "base-145m", "gate", "base-1b"] {
            let cfg = Galois04Config::from_preset(name).expect("preset must exist");
            cfg.validate_invariants().expect("invariants must hold");
            let est = cfg.estimate_params_and_vram();
            assert!(!cfg.allow_fp8);
            assert!(cfg.min_arl_loops >= 2);
            assert_eq!(cfg.global_kv_cache_bytes, 0);
            assert!(est.micro_refine_weight_bytes < RTX_5060_TI_L2_BYTES);
            assert!(est.active_unique_params < est.total_unique_params);
        }
    }

    #[test]
    fn iso_03_base_200m_matches_galois_03_budget_and_128kb_whiteboard() {
        let cfg = Galois04Config::from_preset("base-200m").unwrap();
        let est = cfg.estimate_params_and_vram();
        assert_eq!(est.whiteboard_s_bytes, 128 * 1024);
        // Matches Galois-03 `base-145m` (~200.78M unique params) within tight iso-param band!
        assert!(est.total_unique_params >= 190_000_000);
        assert!(est.total_unique_params <= 215_000_000);
    }

    #[test]
    fn base_1b_fits_rtx_5060_ti_16gb_with_128kb_whiteboard() {
        let cfg = Galois04Config::from_preset("base-1b").unwrap();
        let est = cfg.estimate_params_and_vram();
        assert_eq!(est.whiteboard_s_bytes, 128 * 1024);
        assert!(est.total_unique_params >= 950_000_000);
        assert!(est.total_unique_params <= 1_350_000_000);
        assert!(est.rc_muon_8b_model_optim_bytes < 11 * 1024 * 1024 * 1024);
    }
}
