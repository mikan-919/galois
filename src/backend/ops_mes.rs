use super::buf::Buf;
#[cfg(feature = "cuda")]
use super::ffi;

pub fn kvmerge_attn_fwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    chunk_sz: usize,
    tau: f32,
) -> (Buf, Buf, Buf, Buf, Buf, Buf, Buf) {
    let n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    let total_chunks = batch * n_heads * n_chunks;
    let m_slots = 64usize;
    let bank_bf16_f32s = (total_chunks * m_slots * head_dim + 1) / 2;
    let mut bank_k = Buf::uninit(bank_bf16_f32s);
    let mut bank_v = Buf::uninit(bank_bf16_f32s);
    let mut bank_s = Buf::uninit(total_chunks * m_slots);
    let mut bank_pos = Buf::uninit(total_chunks * m_slots);
    let mut assign = Buf::uninit(batch * n_heads * seq_len);
    let mut out = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut lse = Buf::uninit(batch * n_heads * seq_len);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_kvmerge_attn_fwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            bank_k.as_mut_ptr(),
            bank_v.as_mut_ptr(),
            bank_s.as_mut_ptr(),
            bank_pos.as_mut_ptr(),
            assign.as_mut_ptr(),
            out.as_mut_ptr(),
            lse.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
            chunk_sz as i32,
            tau,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, tau);
    }
    (bank_k, bank_v, bank_s, bank_pos, assign, out, lse)
}

pub fn kvmerge_attn_bwd(
    q: &Buf,
    bank_k: &Buf,
    bank_v: &Buf,
    bank_s: &Buf,
    bank_pos: &Buf,
    assign: &Buf,
    out: &Buf,
    dout: &Buf,
    lse: &Buf,
    dk_acc: &mut Buf,
    dv_acc: &mut Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    chunk_sz: usize,
) -> Buf {
    let mut dq = Buf::uninit(batch * seq_len * n_heads * head_dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_kvmerge_attn_bwd_f32(
            q.as_ptr(),
            bank_k.as_ptr(),
            bank_v.as_ptr(),
            bank_s.as_ptr(),
            bank_pos.as_ptr(),
            assign.as_ptr(),
            out.as_ptr(),
            dout.as_ptr(),
            lse.as_ptr(),
            dq.as_mut_ptr(),
            dk_acc.as_mut_ptr(),
            dv_acc.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
            chunk_sz as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q, bank_k, bank_v, bank_s, bank_pos, assign, out, dout, lse, dk_acc, dv_acc, chunk_sz,
        );
    }
    dq
}

pub fn kvmerge_unb_fwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    chunk_sz: usize,
    tau: f32,
) -> (Buf, Buf, Buf, Buf, Buf) {
    let n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    let bh = batch * n_heads;
    let mut assign = Buf::uninit(bh * seq_len);
    let mut hist_active = Buf::uninit(bh * n_chunks);
    let mut hist_bp = Buf::uninit((bh * n_chunks * seq_len + 1) / 2);
    let mut out = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut lse = Buf::uninit(bh * seq_len);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_kvmerge_unb_fwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            assign.as_mut_ptr(),
            hist_active.as_mut_ptr(),
            hist_bp.as_mut_ptr(),
            out.as_mut_ptr(),
            lse.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
            chunk_sz as i32,
            tau,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, tau);
    }
    (assign, hist_active, hist_bp, out, lse)
}

pub fn kvmerge_unb_bwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    assign: &Buf,
    hist_active: &Buf,
    hist_bp: &Buf,
    out: &Buf,
    dout: &Buf,
    lse: &Buf,
    dk_acc: &mut Buf,
    dv_acc: &mut Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    chunk_sz: usize,
) -> Buf {
    let mut dq = Buf::uninit(batch * seq_len * n_heads * head_dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_kvmerge_unb_bwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            assign.as_ptr(),
            hist_active.as_ptr(),
            hist_bp.as_ptr(),
            out.as_ptr(),
            dout.as_ptr(),
            lse.as_ptr(),
            dq.as_mut_ptr(),
            dk_acc.as_mut_ptr(),
            dv_acc.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
            chunk_sz as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q,
            k,
            v,
            assign,
            hist_active,
            hist_bp,
            out,
            dout,
            lse,
            dk_acc,
            dv_acc,
            chunk_sz,
        );
    }
    dq
}

pub fn probe_1m_step(
    k_in: &Buf,
    bank_sum: &mut Buf,
    bank_unit_bf16: &mut Buf,
    bank_s: &mut Buf,
    cur_active_dev: &mut Buf,
    overflow_dev: &mut Buf,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    max_cap: usize,
    tau: f32,
) -> Vec<i32> {
    let mut h_act = vec![0i32; n_heads];
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_probe_1m_step_f32(
            k_in.as_ptr(),
            bank_sum.as_mut_ptr(),
            bank_unit_bf16.as_mut_ptr(),
            bank_s.as_mut_ptr(),
            cur_active_dev.as_mut_ptr(),
            overflow_dev.as_mut_ptr(),
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
            max_cap as i32,
            tau,
            h_act.as_mut_ptr(),
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            k_in,
            bank_sum,
            bank_unit_bf16,
            bank_s,
            cur_active_dev,
            overflow_dev,
            seq_len,
            head_dim,
            max_cap,
            tau,
        );
    }
    h_act
}

/// Strictly causal non-adjacent FFN reuse router.
/// Returns (active_idx, row_to_act) where active_idx lists unique computed rows
/// and `row_to_act[row]` maps each row (0..B*L) to its compact index in 0..active_idx.len().
pub fn ffn_reuse_route(
    h2: &Buf,
    batch: usize,
    seq_len: usize,
    dim: usize,
    tau: f32,
) -> (Vec<i32>, Vec<i32>) {
    let rows = batch * seq_len;
    let mut parent = vec![0i32; rows];
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_ffn_reuse_route_f32(
            h2.as_ptr(),
            parent.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            dim as i32,
            tau,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (h2, dim, tau);
        for b in 0..batch {
            for t in 0..seq_len {
                parent[b * seq_len + t] = t as i32;
            }
        }
    }
    let mut active_idx = Vec::with_capacity(rows);
    let mut row_to_act = vec![0i32; rows];
    let mut rep_to_compact = vec![-1i32; rows];
    for b in 0..batch {
        let base = b * seq_len;
        for t in 0..seq_len {
            let mut p = parent[base + t] as usize;
            while p != parent[base + p] as usize {
                p = parent[base + p] as usize;
            }
            parent[base + t] = p as i32;
            let rep_row = base + p;
            let cid = if rep_to_compact[rep_row] >= 0 {
                rep_to_compact[rep_row]
            } else {
                let id = active_idx.len() as i32;
                active_idx.push(rep_row as i32);
                rep_to_compact[rep_row] = id;
                id
            };
            row_to_act[base + t] = cid;
        }
    }
    (active_idx, row_to_act)
}

pub fn kvmerge_stateful_fwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    bk: &mut Buf,
    bv: &mut Buf,
    bs: &mut Buf,
    bp: &mut Buf,
    cur_active_dev: &mut Buf,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    chunk_sz: usize,
    t_base: usize,
    max_cap: usize,
    tau: f32,
) -> Buf {
    let mut out = Buf::uninit(seq_len * n_heads * head_dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_kvmerge_stateful_fwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            bk.as_mut_ptr(),
            bv.as_mut_ptr(),
            bs.as_mut_ptr(),
            bp.as_mut_ptr(),
            cur_active_dev.as_mut_ptr(),
            out.as_mut_ptr(),
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
            chunk_sz as i32,
            t_base as i32,
            max_cap as i32,
            tau,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q,
            k,
            v,
            bk,
            bv,
            bs,
            bp,
            cur_active_dev,
            chunk_sz,
            t_base,
            max_cap,
            tau,
        );
    }
    out
}

pub fn kvmerge_unb_stateful_fwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    st_bk: &mut Buf,
    st_bv: &mut Buf,
    st_bs: &mut Buf,
    st_bp: &mut Buf,
    st_cur_active: &mut Buf,
    reset_lanes: &[i32],
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    chunk_sz: usize,
    bank_cap: usize,
    tau: f32,
) -> (Buf, Buf, Buf, Buf, Buf) {
    let n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    let bh = batch * n_heads;
    let mut assign = Buf::uninit(bh * seq_len);
    let mut hist_active = Buf::uninit(bh * n_chunks);
    let mut hist_bp = Buf::uninit(bh * n_chunks * bank_cap);
    let mut out = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut lse = Buf::uninit(bh * seq_len);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_kvmerge_unb_stateful_fwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            st_bk.as_mut_ptr(),
            st_bv.as_mut_ptr(),
            st_bs.as_mut_ptr(),
            st_bp.as_mut_ptr() as *mut i32,
            st_cur_active.as_mut_ptr() as *mut i32,
            reset_lanes.as_ptr(),
            assign.as_mut_ptr() as *mut i32,
            hist_active.as_mut_ptr() as *mut i32,
            hist_bp.as_mut_ptr() as *mut i32,
            out.as_mut_ptr(),
            lse.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
            chunk_sz as i32,
            bank_cap as i32,
            tau,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q,
            k,
            v,
            st_bk,
            st_bv,
            st_bs,
            st_bp,
            st_cur_active,
            reset_lanes,
            chunk_sz,
            bank_cap,
            tau,
        );
    }
    (assign, hist_active, hist_bp, out, lse)
}

pub fn kvmerge_unb_stateful_bwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    final_bk: &Buf,
    final_bv: &Buf,
    final_bs: &Buf,
    assign: &Buf,
    hist_active: &Buf,
    hist_bp: &Buf,
    out: &Buf,
    dout: &Buf,
    lse: &Buf,
    dk_acc: &mut Buf,
    dv_acc: &mut Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    chunk_sz: usize,
    bank_cap: usize,
) -> Buf {
    let mut dq = Buf::uninit(batch * seq_len * n_heads * head_dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_kvmerge_unb_stateful_bwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            final_bk.as_ptr(),
            final_bv.as_ptr(),
            final_bs.as_ptr(),
            assign.as_ptr() as *const i32,
            hist_active.as_ptr() as *const i32,
            hist_bp.as_ptr() as *const i32,
            out.as_ptr(),
            dout.as_ptr(),
            lse.as_ptr(),
            dq.as_mut_ptr(),
            dk_acc.as_mut_ptr(),
            dv_acc.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
            chunk_sz as i32,
            bank_cap as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q,
            k,
            v,
            final_bk,
            final_bv,
            final_bs,
            assign,
            hist_active,
            hist_bp,
            out,
            dout,
            lse,
            dk_acc,
            dv_acc,
            chunk_sz,
            bank_cap,
        );
    }
    dq
}

/// Tape buffers returned by `mes_kv_fwd` and consumed by `mes_kv_bwd`.
pub struct MesKvTape {
    pub assign: Buf,
    pub k_old: Buf,
    pub v_old: Buf,
    pub mass_old: Buf,
    pub hist_mass: Buf,
    pub hist_bp: Buf,
    pub hist_act: Buf,
    pub final_bk: Buf,
    pub final_bv: Buf,
    pub chunk_sz: usize,
    pub bank_cap: usize,
    pub tau: f32,
}

pub fn mes_kv_fwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    beta_logit: &Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    chunk_sz: usize,
    bank_cap: usize,
    tau: f32,
) -> (MesKvTape, Buf, Buf) {
    let bh = batch * n_heads;
    let n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    let assign = Buf::uninit(bh * seq_len);
    let k_old = Buf::uninit((bh * seq_len * head_dim + 1) / 2);
    let v_old = Buf::uninit((bh * seq_len * head_dim + 1) / 2);
    let mass_old = Buf::uninit(bh * seq_len);
    let hist_mass = Buf::uninit(bh * n_chunks * bank_cap);
    let hist_bp = Buf::uninit((bh * n_chunks * bank_cap + 1) / 2);
    let hist_act = Buf::uninit(bh * n_chunks);
    let final_bk = Buf::uninit(bh * bank_cap * head_dim);
    let final_bv = Buf::uninit(bh * bank_cap * head_dim);
    let mut out = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut lse = Buf::uninit(bh * seq_len);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mes_kv_fwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            beta_logit.as_ptr(),
            assign.as_ptr() as *mut i32,
            k_old.as_ptr() as *mut u16,
            v_old.as_ptr() as *mut u16,
            mass_old.as_ptr() as *mut f32,
            hist_mass.as_ptr() as *mut f32,
            hist_bp.as_ptr() as *mut u16,
            hist_act.as_ptr() as *mut i32,
            final_bk.as_ptr() as *mut f32,
            final_bv.as_ptr() as *mut f32,
            out.as_mut_ptr(),
            lse.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
            chunk_sz as i32,
            bank_cap as i32,
            tau,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, beta_logit, tau);
    }
    let tape = MesKvTape {
        assign,
        k_old,
        v_old,
        mass_old,
        hist_mass,
        hist_bp,
        hist_act,
        final_bk,
        final_bv,
        chunk_sz,
        bank_cap,
        tau,
    };
    (tape, out, lse)
}

pub fn mes_kv_bwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    beta_logit: &Buf,
    tape: &MesKvTape,
    out: &Buf,
    dout: &Buf,
    lse: &Buf,
    dk_acc: &mut Buf,
    dv_acc: &mut Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
) -> (Buf, Buf) {
    let mut dq = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut dbeta_logit = Buf::uninit(batch * seq_len * n_heads);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mes_kv_bwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            beta_logit.as_ptr(),
            tape.assign.as_ptr() as *const i32,
            tape.k_old.as_ptr() as *const u16,
            tape.v_old.as_ptr() as *const u16,
            tape.mass_old.as_ptr(),
            tape.hist_mass.as_ptr(),
            tape.hist_bp.as_ptr() as *const u16,
            tape.hist_act.as_ptr() as *const i32,
            tape.final_bk.as_ptr(),
            tape.final_bv.as_ptr(),
            out.as_ptr(),
            dout.as_ptr(),
            lse.as_ptr(),
            dq.as_mut_ptr(),
            dk_acc.as_mut_ptr(),
            dv_acc.as_mut_ptr(),
            dbeta_logit.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
            tape.chunk_sz as i32,
            tape.bank_cap as i32,
            tape.tau,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, beta_logit, tape, out, dout, lse, dk_acc, dv_acc);
    }
    (dq, dbeta_logit)
}

/// Tape buffers for Shared-Bank Looped MES-KV: holds Loop 0's write tape plus
/// per-chunk BF16 bank snapshots (`hist_bk16`, `hist_bv16`) for Read-Only Loops `1..K-1`.
pub struct MesKvSharedTape {
    pub tape: MesKvTape,
    pub hist_bk16: Buf,
    pub hist_bv16: Buf,
    pub n_chunks: usize,
}

pub fn mes_kv_fwd_shared(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    beta_logit: &Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    chunk_sz: usize,
    bank_cap: usize,
    tau: f32,
) -> (MesKvSharedTape, Buf, Buf) {
    let bh = batch * n_heads;
    let n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    let assign = Buf::uninit(bh * seq_len);
    let k_old = Buf::uninit((bh * seq_len * head_dim + 1) / 2);
    let v_old = Buf::uninit((bh * seq_len * head_dim + 1) / 2);
    let mass_old = Buf::uninit(bh * seq_len);
    let hist_mass = Buf::uninit(bh * n_chunks * bank_cap);
    let hist_bp = Buf::uninit((bh * n_chunks * bank_cap + 1) / 2);
    let hist_act = Buf::uninit(bh * n_chunks);
    let hist_bk16 = Buf::uninit((n_chunks * bh * bank_cap * head_dim + 1) / 2);
    let hist_bv16 = Buf::uninit((n_chunks * bh * bank_cap * head_dim + 1) / 2);
    let final_bk = Buf::uninit(bh * bank_cap * head_dim);
    let final_bv = Buf::uninit(bh * bank_cap * head_dim);
    let mut out = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut lse = Buf::uninit(bh * seq_len);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mes_kv_fwd_shared_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            beta_logit.as_ptr(),
            assign.as_ptr() as *mut i32,
            k_old.as_ptr() as *mut u16,
            v_old.as_ptr() as *mut u16,
            mass_old.as_ptr() as *mut f32,
            hist_mass.as_ptr() as *mut f32,
            hist_bp.as_ptr() as *mut u16,
            hist_act.as_ptr() as *mut i32,
            hist_bk16.as_ptr() as *mut u16,
            hist_bv16.as_ptr() as *mut u16,
            final_bk.as_ptr() as *mut f32,
            final_bv.as_ptr() as *mut f32,
            out.as_mut_ptr(),
            lse.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
            chunk_sz as i32,
            bank_cap as i32,
            tau,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, beta_logit, tau);
    }
    let tape = MesKvTape {
        assign,
        k_old,
        v_old,
        mass_old,
        hist_mass,
        hist_bp,
        hist_act,
        final_bk,
        final_bv,
        chunk_sz,
        bank_cap,
        tau,
    };
    (
        MesKvSharedTape {
            tape,
            hist_bk16,
            hist_bv16,
            n_chunks,
        },
        out,
        lse,
    )
}

pub fn mes_kv_bwd_shared(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    beta_logit: &Buf,
    shared: &MesKvSharedTape,
    ext_gk: Option<&Buf>,
    ext_gv: Option<&Buf>,
    out: &Buf,
    dout: &Buf,
    lse: &Buf,
    dk_acc: &mut Buf,
    dv_acc: &mut Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
) -> (Buf, Buf) {
    let mut dq = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut dbeta_logit = Buf::uninit(batch * seq_len * n_heads);
    #[cfg(feature = "cuda")]
    unsafe {
        let tape = &shared.tape;
        ffi::galois_cuda_mes_kv_bwd_shared_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            beta_logit.as_ptr(),
            tape.assign.as_ptr() as *const i32,
            tape.k_old.as_ptr() as *const u16,
            tape.v_old.as_ptr() as *const u16,
            tape.mass_old.as_ptr(),
            tape.hist_mass.as_ptr(),
            tape.hist_bp.as_ptr() as *const u16,
            tape.hist_act.as_ptr() as *const i32,
            tape.final_bk.as_ptr(),
            tape.final_bv.as_ptr(),
            ext_gk.map_or(std::ptr::null(), |b| b.as_ptr()),
            ext_gv.map_or(std::ptr::null(), |b| b.as_ptr()),
            out.as_ptr(),
            dout.as_ptr(),
            lse.as_ptr(),
            dq.as_mut_ptr(),
            dk_acc.as_mut_ptr(),
            dv_acc.as_mut_ptr(),
            dbeta_logit.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
            tape.chunk_sz as i32,
            tape.bank_cap as i32,
            tape.tau,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q, k, v, beta_logit, shared, ext_gk, ext_gv, out, dout, lse, dk_acc, dv_acc,
        );
    }
    (dq, dbeta_logit)
}

pub fn mes_kv_readonly_fwd(
    q: &Buf,
    shared: &MesKvSharedTape,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
) -> (Buf, Buf) {
    let bh = batch * n_heads;
    let mut out = Buf::uninit(batch * seq_len * n_heads * head_dim);
    let mut lse = Buf::uninit(bh * seq_len);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mes_kv_readonly_fwd_f32(
            q.as_ptr(),
            shared.hist_bk16.as_ptr() as *const u16,
            shared.hist_bv16.as_ptr() as *const u16,
            shared.tape.hist_mass.as_ptr(),
            shared.tape.hist_bp.as_ptr() as *const u16,
            out.as_mut_ptr(),
            lse.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
            shared.tape.chunk_sz as i32,
            shared.tape.bank_cap as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, shared);
    }
    (out, lse)
}

pub fn mes_kv_readonly_bwd(
    q: &Buf,
    shared: &MesKvSharedTape,
    out: &Buf,
    dout: &Buf,
    lse: &Buf,
    ext_gk_acc: Option<&mut Buf>,
    ext_gv_acc: Option<&mut Buf>,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
) -> Buf {
    let mut dq = Buf::uninit(batch * seq_len * n_heads * head_dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mes_kv_readonly_bwd_f32(
            q.as_ptr(),
            shared.hist_bk16.as_ptr() as *const u16,
            shared.hist_bv16.as_ptr() as *const u16,
            shared.tape.hist_mass.as_ptr(),
            shared.tape.hist_bp.as_ptr() as *const u16,
            out.as_ptr(),
            dout.as_ptr(),
            lse.as_ptr(),
            dq.as_mut_ptr(),
            ext_gk_acc.map_or(std::ptr::null_mut(), |b| b.as_mut_ptr()),
            ext_gv_acc.map_or(std::ptr::null_mut(), |b| b.as_mut_ptr()),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
            shared.tape.chunk_sz as i32,
            shared.tape.bank_cap as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, shared, out, dout, lse, ext_gk_acc, ext_gv_acc);
    }
    dq
}

pub fn mes_key_shift_fwd(
    k_in: &Buf,
    q_in: &Buf,
    shift_logit: &Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
) -> Buf {
    let mut k_out = Buf::uninit(k_in.len());
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mes_key_shift_fwd_f32(
            k_in.as_ptr(),
            q_in.as_ptr(),
            shift_logit.as_ptr(),
            k_out.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q_in, shift_logit, batch, seq_len, n_heads, head_dim);
        k_out.copy_range_from(0, k_in, 0, k_in.len());
    }
    k_out
}

pub fn mes_key_shift_bwd(
    k_in: &Buf,
    q_in: &Buf,
    shift_logit: &Buf,
    dk_out: &Buf,
    dk_in_acc: &mut Buf,
    dq_in_acc: &mut Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
) -> Buf {
    let mut dshift_logit = Buf::uninit(batch * seq_len * n_heads);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mes_key_shift_bwd_f32(
            k_in.as_ptr(),
            q_in.as_ptr(),
            shift_logit.as_ptr(),
            dk_out.as_ptr(),
            dk_in_acc.as_mut_ptr(),
            dq_in_acc.as_mut_ptr(),
            dshift_logit.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            k_in,
            q_in,
            shift_logit,
            dk_out,
            dk_in_acc,
            dq_in_acc,
            batch,
            seq_len,
            n_heads,
            head_dim,
        );
    }
    dshift_logit
}

pub fn mes_lse_merge_fwd(
    o_swa: &Buf,
    lse_swa: &Buf,
    o_lm: &Buf,
    lse_lm: &Buf,
    gloc: &Buf,
    gglb: &Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
) -> Buf {
    let mut out = Buf::uninit(batch * seq_len * n_heads * head_dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mes_lse_merge_fwd_f32(
            o_swa.as_ptr(),
            lse_swa.as_ptr(),
            o_lm.as_ptr(),
            lse_lm.as_ptr(),
            gloc.as_ptr(),
            gglb.as_ptr(),
            out.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            lse_swa, o_lm, lse_lm, gloc, gglb, batch, seq_len, n_heads, head_dim,
        );
        out.copy_range_from(0, o_swa, 0, o_swa.len());
    }
    out
}

pub fn mes_lse_merge_bwd(
    o_swa: &Buf,
    lse_swa: &Buf,
    o_lm: &Buf,
    lse_lm: &Buf,
    gloc: &Buf,
    gglb: &Buf,
    dout: &Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
) -> (Buf, Buf, Buf, Buf, Buf) {
    let n_elem = batch * seq_len * n_heads * head_dim;
    let n_gate = batch * seq_len * n_heads;
    let mut o_union = Buf::uninit(n_elem);
    let mut do_swa = Buf::uninit(n_elem);
    let mut do_lm = Buf::uninit(n_elem);
    let mut dgloc = Buf::uninit(n_gate);
    let mut dgglb = Buf::uninit(n_gate);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_mes_lse_merge_bwd_f32(
            o_swa.as_ptr(),
            lse_swa.as_ptr(),
            o_lm.as_ptr(),
            lse_lm.as_ptr(),
            gloc.as_ptr(),
            gglb.as_ptr(),
            dout.as_ptr(),
            o_union.as_mut_ptr(),
            do_swa.as_mut_ptr(),
            do_lm.as_mut_ptr(),
            dgloc.as_mut_ptr(),
            dgglb.as_mut_ptr(),
            batch as i32,
            seq_len as i32,
            n_heads as i32,
            head_dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            o_swa, lse_swa, o_lm, lse_lm, gloc, gglb, dout, batch, seq_len, n_heads, head_dim,
        );
    }
    (o_union, do_swa, do_lm, dgloc, dgglb)
}
