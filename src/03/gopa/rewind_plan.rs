//! GOPA Reversible Shared-Bank Orbit Planning (`Algorithm 1`):
//!   1. `O(1)` 0-Copy Bank Snapshot (`undo_ptr` & `virtual_pos` register record, `0 B` tensor copy).
//!   2. Multi-Branch Tier-3 Latent Speculative Rollout (`UTF-8 decode count = 0`, dynamic loop halt
//!      `p_halt > 0.5`, scoring `E(tau) = sum_h [-ln pi + alpha_halt (1 - p_halt) + alpha_ovw C_ovw]`).
//!   3. Sync-Free Reverse-Order Undo Rewind (`< 5 us`, IEEE-754 bit-exact restoration of
//!      `(B^K, B^V, mass, util, pos, act_count, B^TPR)`).
//!   4. Surface UTF-8 Clause Burst Rendering & Self-Synchronizing Fiber Re-Lock (`e_M = E_cl(bytes_M)`).

use crate::backend::Buf;

use super::ffi::{self, GopaDevI32};

pub const DEFAULT_MAX_UNDO_STEPS: usize = 512;

/// O(1) zero-copy register snapshot of `ReversibleSharedBank`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BankSnapshot {
    pub undo_ptr: usize,
    pub virtual_pos: i32,
}

/// Complete host readout of all Shared-Bank arrays for bit-exact auditing (`Gate G2`).
#[derive(Clone, Debug)]
pub struct BankHostDump {
    pub bk: Vec<f32>,
    pub bv: Vec<f32>,
    pub mass: Vec<f32>,
    pub util: Vec<f32>,
    pub pos: Vec<i32>,
    pub act_count: Vec<i32>,
    pub btpr: Vec<f32>,
}

impl BankHostDump {
    /// Returns `(max_u32_xor_bits, max_abs_float_diff, pos_or_act_mismatch_count)`.
    pub fn bit_exact_diff(&self, other: &Self) -> (u32, f32, usize) {
        let mut max_xor = 0u32;
        let mut max_abs = 0.0f32;
        for (a_slice, b_slice) in [
            (&self.bk, &other.bk),
            (&self.bv, &other.bv),
            (&self.mass, &other.mass),
            (&self.util, &other.util),
            (&self.btpr, &other.btpr),
        ] {
            assert_eq!(a_slice.len(), b_slice.len());
            for (&a, &b) in a_slice.iter().zip(b_slice.iter()) {
                let xr = a.to_bits() ^ b.to_bits();
                if xr > max_xor {
                    max_xor = xr;
                }
                let df = (a - b).abs();
                if df > max_abs {
                    max_abs = df;
                }
            }
        }
        let mut int_mismatch = 0usize;
        for (&a, &b) in self.pos.iter().zip(other.pos.iter()) {
            if a != b {
                int_mismatch += 1;
            }
        }
        for (&a, &b) in self.act_count.iter().zip(other.act_count.iter()) {
            if a != b {
                int_mismatch += 1;
            }
        }
        (max_xor, max_abs, int_mismatch)
    }
}

/// GPU-resident Unified Shared Bank (`[MES-KV x2, MES-TPR x2]`) with pre-allocated Undo Ring Buffer.
pub struct ReversibleSharedBank {
    pub n_heads: usize,
    pub max_undo: usize,
    pub undo_ptr: usize,
    pub virtual_pos: i32,

    // Active Shared Bank State
    pub bk: Buf,               // [n_heads, 2, 16, 16]
    pub bv: Buf,               // [n_heads, 2, 16, 16]
    pub mass: Buf,             // [n_heads, 2, 16]
    pub util: Buf,             // [n_heads, 2, 16]
    pub pos: GopaDevI32,       // [n_heads, 2, 16]
    pub act_count: GopaDevI32, // [n_heads, 2]
    pub btpr: Buf,             // [n_heads, 2, 256]

    // Pre-allocated Undo Transaction Log (0-malloc during speculative branching)
    pub undo_assign: GopaDevI32,  // [max_undo, n_heads, 2]
    pub undo_k_old: Buf,          // [max_undo, n_heads, 2, 16]
    pub undo_v_old: Buf,          // [max_undo, n_heads, 2, 16]
    pub undo_mass_old: Buf,       // [max_undo, n_heads, 2]
    pub undo_util_old: Buf,       // [max_undo, n_heads, 2, 16]
    pub undo_pos_old: GopaDevI32, // [max_undo, n_heads, 2]
    pub undo_btpr_old: Buf,       // [max_undo, n_heads, 2, 256]
}

impl ReversibleSharedBank {
    pub fn new(n_heads: usize, max_undo: usize) -> Self {
        let h = n_heads.max(1);
        let u = max_undo.max(16);
        Self {
            n_heads: h,
            max_undo: u,
            undo_ptr: 0,
            virtual_pos: 0,
            bk: Buf::zeros(h * 2 * 16 * 16),
            bv: Buf::zeros(h * 2 * 16 * 16),
            mass: Buf::zeros(h * 2 * 16),
            util: Buf::zeros(h * 2 * 16),
            pos: GopaDevI32::zeros(h * 2 * 16),
            act_count: GopaDevI32::zeros(h * 2),
            btpr: Buf::zeros(h * 2 * 256),
            undo_assign: GopaDevI32::zeros(u * h * 2),
            undo_k_old: Buf::zeros(u * h * 2 * 16),
            undo_v_old: Buf::zeros(u * h * 2 * 16),
            undo_mass_old: Buf::zeros(u * h * 2),
            undo_util_old: Buf::zeros(u * h * 2 * 16),
            undo_pos_old: GopaDevI32::zeros(u * h * 2),
            undo_btpr_old: Buf::zeros(u * h * 2 * 256),
        }
    }

    pub fn reset(&mut self) {
        self.bk.zero_fill();
        self.bv.zero_fill();
        self.mass.zero_fill();
        self.util.zero_fill();
        self.pos.zero_fill();
        self.act_count.zero_fill();
        self.btpr.zero_fill();
        self.undo_ptr = 0;
        self.virtual_pos = 0;
    }

    /// Step 1 of Algorithm 1: O(1) register snapshot (`0 B` memory copy).
    #[inline]
    pub fn snapshot(&self) -> BankSnapshot {
        BankSnapshot {
            undo_ptr: self.undo_ptr,
            virtual_pos: self.virtual_pos,
        }
    }

    /// Discards committed Undo records without touching the bank state (resets Undo ring head to 0).
    #[inline]
    pub fn commit_and_clear_undo(&mut self) {
        self.undo_ptr = 0;
    }

    /// Executes 1 causal 4-Expert Shared-Bank Read/Write step across all `n_heads`.
    /// When `record_undo = true`, logs exact pre-write slot states into `undo_ptr` and advances `undo_ptr`.
    pub fn step_read_write(
        &mut self,
        q_mem: &Buf,
        k_mem: &Buf,
        v_mem: &Buf,
        theta_qaks: &Buf,
        router_logits: &Buf,
        write_raw: &Buf,
        beta_write_loop: &Buf,
        record_undo: bool,
    ) -> (Buf, [f32; 4], f32) {
        let slot_idx = if record_undo {
            assert!(
                self.undo_ptr < self.max_undo,
                "Undo ring buffer capacity ({}) exceeded; call commit_and_clear_undo between clauses",
                self.max_undo
            );
            self.undo_ptr
        } else {
            0
        };
        let vpos = self.virtual_pos;
        let (y_mem, probs4, ovw_cost) = ffi::revbank_step_fwd(
            q_mem,
            k_mem,
            v_mem,
            theta_qaks,
            router_logits,
            write_raw,
            beta_write_loop,
            &mut self.bk,
            &mut self.bv,
            &mut self.mass,
            &mut self.util,
            &mut self.pos,
            &mut self.act_count,
            &mut self.btpr,
            slot_idx,
            record_undo,
            &mut self.undo_assign,
            &mut self.undo_k_old,
            &mut self.undo_v_old,
            &mut self.undo_mass_old,
            &mut self.undo_util_old,
            &mut self.undo_pos_old,
            &mut self.undo_btpr_old,
            vpos,
            self.n_heads,
        );
        self.virtual_pos += 1;
        if record_undo {
            self.undo_ptr += 1;
        }
        (y_mem, probs4, ovw_cost)
    }

    /// Step 3 of Algorithm 1: Sync-Free Reverse-Order Undo Rewind (`< 5 us`, bit-exact `0.0` error).
    pub fn rewind_to(&mut self, snap: BankSnapshot) {
        assert!(snap.undo_ptr <= self.undo_ptr);
        if self.undo_ptr > snap.undo_ptr {
            ffi::revbank_rewind(
                &mut self.bk,
                &mut self.bv,
                &mut self.mass,
                &mut self.util,
                &mut self.pos,
                &mut self.act_count,
                &mut self.btpr,
                &self.undo_assign,
                &self.undo_k_old,
                &self.undo_v_old,
                &self.undo_mass_old,
                &self.undo_util_old,
                &self.undo_pos_old,
                &self.undo_btpr_old,
                self.undo_ptr,
                snap.undo_ptr,
                self.n_heads,
            );
        }
        self.undo_ptr = snap.undo_ptr;
        self.virtual_pos = snap.virtual_pos;
    }

    pub fn dump_host(&self) -> BankHostDump {
        BankHostDump {
            bk: self.bk.to_vec(),
            bv: self.bv.to_vec(),
            mass: self.mass.to_vec(),
            util: self.util.to_vec(),
            pos: self.pos.to_vec(),
            act_count: self.act_count.to_vec(),
            btpr: self.btpr.to_vec(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct OrbitPlanConfig {
    pub b_beam: usize,
    pub h_plan: usize,
    pub max_loops: usize,
    pub halt_threshold: f32,
    pub alpha_halt: f32,
    pub alpha_ovw: f32,
}

impl Default for OrbitPlanConfig {
    fn default() -> Self {
        Self {
            b_beam: 4,
            h_plan: 3,
            max_loops: 3,
            halt_threshold: 0.5,
            alpha_halt: 0.20,
            alpha_ovw: 0.50,
        }
    }
}

#[derive(Clone, Debug)]
pub struct OrbitPlanDecision {
    pub chosen_mode: usize,
    pub chosen_fiber: Vec<f32>, // [d3] in (S^3_2)^B
    pub min_energy: f32,
    pub branch_energies: Vec<(usize, f32)>,
    pub rewinds_executed: usize,
    pub avg_loops_used: f32,
}
