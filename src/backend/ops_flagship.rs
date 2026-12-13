use super::buf::Buf;
#[cfg(feature = "cuda")]
use super::ffi;

#[cfg(not(feature = "cuda"))]
#[inline]
fn bf16_round_cpu(v: f32) -> f32 {
    let bits = v.to_bits();
    let exp = bits & 0x7f80_0000;
    let b16 = if exp == 0x7f80_0000 && (bits & 0x007f_ffff) != 0 {
        ((bits >> 16) as u16) | 0x0040
    } else {
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
    };
    f32::from_bits((b16 as u32) << 16)
}

/// In-place linear combination: `dst[i] = alpha * dst[i] + beta * src[i]`.
pub fn flagship_axpby_inplace(dst: &mut Buf, src: &Buf, alpha: f32, beta: f32, n: usize) {
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_flagship_axpby_f32(dst.as_mut_ptr(), src.as_ptr(), alpha, beta, n as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        for i in 0..n {
            dst.data[i] = alpha * dst.data[i] + beta * src.data[i];
        }
    }
}

/// Fused 4-Slot Dechunk + ChunkPos + VecScaleAdd for `1..=16` rows.
#[allow(clippy::too_many_arguments)]
pub fn flagship_dechunk_pos_prep(
    x_enc: &Buf,
    dechunk_slots: &Buf,
    coarse_scale: &Buf,
    chunk_pos_emb: &Buf,
    chunk_positions: &[i32],
    rows: usize,
    dl: usize,
    ks: usize,
) -> Buf {
    let mut out = Buf::uninit(rows * dl);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_flagship_dechunk_pos_prep_f32(
            x_enc.as_ptr(),
            dechunk_slots.as_ptr(),
            coarse_scale.as_ptr(),
            chunk_pos_emb.as_ptr(),
            out.as_mut_ptr(),
            chunk_positions.as_ptr(),
            rows as i32,
            dl as i32,
            ks as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..rows {
            let cpos = chunk_positions[r] as usize;
            let sub_s = cpos.min(ks - 1);
            for i in 0..dl {
                out.data[r * dl + i] = x_enc.data[r * dl + i]
                    + coarse_scale.data[i] * dechunk_slots.data[sub_s * dl + i]
                    + chunk_pos_emb.data[cpos * dl + i];
            }
        }
    }
    out
}

/// Fused LocalBlock Canon-4 + Key-Shift + RoPE + Rollback-Safe Ring KV Write (`1..=16` rows).
#[allow(clippy::too_many_arguments)]
pub fn flagship_local_prep_ring(
    h1: &Buf,
    canon_w: &Buf,
    q_n: &Buf,
    k_n: &Buf,
    v_in: &Buf,
    ks_logit: &Buf,
    canon_ring: &mut Buf,
    prev_qn_ring: &mut Buf,
    k_ring: &mut Buf,
    v_ring: &mut Buf,
    start_pos: usize,
    rows: usize,
    dim: usize,
    n_heads: usize,
    head_dim: usize,
    ring_cap: usize,
) -> (Buf, Buf) {
    let mut c4_out = Buf::uninit(rows * dim);
    let mut q_rope_out = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_flagship_local_prep_ring_f32(
            h1.as_ptr(),
            canon_w.as_ptr(),
            q_n.as_ptr(),
            k_n.as_ptr(),
            v_in.as_ptr(),
            ks_logit.as_ptr(),
            canon_ring.as_mut_ptr(),
            prev_qn_ring.as_mut_ptr(),
            k_ring.as_mut_ptr(),
            v_ring.as_mut_ptr(),
            c4_out.as_mut_ptr(),
            q_rope_out.as_mut_ptr(),
            start_pos as i32,
            rows as i32,
            dim as i32,
            n_heads as i32,
            head_dim as i32,
            ring_cap as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let half_dim = dim / 2;
        let half_hd = head_dim / 2;
        for r in 0..rows {
            let p = start_pos + r;
            let row_off = r * dim;
            for i in 0..dim {
                let h0 = h1.data[row_off + i];
                let hm1 = if p >= 1 { canon_ring.data[((p - 1) & 15) * dim + i] } else { 0.0 };
                let hm2 = if p >= 2 { canon_ring.data[((p - 2) & 15) * dim + i] } else { 0.0 };
                let hm3 = if p >= 3 { canon_ring.data[((p - 3) & 15) * dim + i] } else { 0.0 };
                c4_out.data[row_off + i] = canon_w.data[i] * h0
                    + canon_w.data[dim + i] * hm1
                    + canon_w.data[2 * dim + i] * hm2
                    + canon_w.data[3 * dim + i] * hm3;
            }
            for i in 0..dim {
                canon_ring.data[(p & 15) * dim + i] = h1.data[row_off + i];
            }
            let rslot_base = (p % ring_cap) * dim;
            for pair_idx in 0..half_dim {
                let c0_idx = 2 * pair_idx;
                let h = c0_idx / head_dim;
                let pair_in_h = pair_idx % half_hd;
                let q0 = q_n.data[row_off + c0_idx];
                let q1 = q_n.data[row_off + c0_idx + 1];
                let mut k0 = k_n.data[row_off + c0_idx];
                let mut k1 = k_n.data[row_off + c0_idx + 1];
                if p > 0 {
                    let shift_bias = if h < (n_heads >> 1) { -4.0f32 } else { -0.5f32 };
                    let s = 1.0 / (1.0 + (-(ks_logit.data[r * n_heads + h] + shift_bias)).exp());
                    let theta = std::f32::consts::FRAC_PI_2 * s;
                    let (sn_k, cs_k) = theta.sin_cos();
                    let prev_base = ((p - 1) & 15) * dim + c0_idx;
                    k0 = cs_k * k0 + sn_k * prev_qn_ring.data[prev_base];
                    k1 = cs_k * k1 + sn_k * prev_qn_ring.data[prev_base + 1];
                }
                let inv_freq = 10000.0f32.powf(-2.0 * (pair_in_h as f32) / (head_dim as f32));
                let ang = (p as f32) * inv_freq;
                let (sn, cs) = ang.sin_cos();
                q_rope_out.data[row_off + c0_idx] = q0 * cs - q1 * sn;
                q_rope_out.data[row_off + c0_idx + 1] = q0 * sn + q1 * cs;
                k_ring.data[rslot_base + c0_idx] = k0 * cs - k1 * sn;
                k_ring.data[rslot_base + c0_idx + 1] = k0 * sn + k1 * cs;
                v_ring.data[rslot_base + c0_idx] = v_in.data[row_off + c0_idx];
                v_ring.data[rslot_base + c0_idx + 1] = v_in.data[row_off + c0_idx + 1];
            }
            for i in 0..dim {
                prev_qn_ring.data[(p & 15) * dim + i] = q_n.data[row_off + i];
            }
        }
    }
    (c4_out, q_rope_out)
}

/// Fused Trunk SWA RoPE (optional) + Ring KV Write (`1` row at `m_pos`).
#[allow(clippy::too_many_arguments)]
pub fn flagship_trunk_ring_write(
    q_in: &Buf,
    k_in: &Buf,
    v_in: &Buf,
    k_ring: &mut Buf,
    v_ring: &mut Buf,
    m_pos: usize,
    dim: usize,
    head_dim: usize,
    ring_cap: usize,
    use_rope: bool,
) -> Buf {
    let mut q_out = Buf::uninit(dim);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_flagship_trunk_ring_write_f32(
            q_in.as_ptr(),
            k_in.as_ptr(),
            v_in.as_ptr(),
            q_out.as_mut_ptr(),
            k_ring.as_mut_ptr(),
            v_ring.as_mut_ptr(),
            m_pos as i32,
            dim as i32,
            head_dim as i32,
            ring_cap as i32,
            if use_rope { 1 } else { 0 },
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let half_dim = dim / 2;
        let half_hd = head_dim / 2;
        let rslot = (m_pos % ring_cap) * dim;
        for pair_idx in 0..half_dim {
            let c0 = 2 * pair_idx;
            let q0 = q_in.data[c0];
            let q1 = q_in.data[c0 + 1];
            let k0 = k_in.data[c0];
            let k1 = k_in.data[c0 + 1];
            if use_rope {
                let pair_in_h = pair_idx % half_hd;
                let inv_freq = 10000.0f32.powf(-2.0 * (pair_in_h as f32) / (head_dim as f32));
                let ang = (m_pos as f32) * inv_freq;
                let (sn, cs) = ang.sin_cos();
                q_out.data[c0] = q0 * cs - q1 * sn;
                q_out.data[c0 + 1] = q0 * sn + q1 * cs;
                k_ring.data[rslot + c0] = k0 * cs - k1 * sn;
                k_ring.data[rslot + c0 + 1] = k0 * sn + k1 * cs;
            } else {
                q_out.data[c0] = q0;
                q_out.data[c0 + 1] = q1;
                k_ring.data[rslot + c0] = k0;
                k_ring.data[rslot + c0 + 1] = k1;
            }
            v_ring.data[rslot + c0] = v_in.data[c0];
            v_ring.data[rslot + c0 + 1] = v_in.data[c0 + 1];
        }
    }
    q_out
}

/// Causal Ring-Buffer SDPA (`1..=16` query rows), returning `(out, Option<lse>)`.
#[allow(clippy::too_many_arguments)]
pub fn flagship_ring_sdpa(
    q: &Buf,
    k_ring: &Buf,
    v_ring: &Buf,
    start_pos: usize,
    rows: usize,
    n_heads: usize,
    head_dim: usize,
    swa_win: usize,
    ring_cap: usize,
    need_lse: bool,
) -> (Buf, Option<Buf>) {
    let dim = n_heads * head_dim;
    let mut out = Buf::uninit(rows * dim);
    let mut lse = if need_lse { Some(Buf::uninit(rows * n_heads)) } else { None };
    #[cfg(feature = "cuda")]
    unsafe {
        let lse_ptr = lse.as_mut().map(|b| b.as_mut_ptr()).unwrap_or(std::ptr::null_mut());
        ffi::galois_cuda_flagship_ring_sdpa_f32(
            q.as_ptr(),
            k_ring.as_ptr(),
            v_ring.as_ptr(),
            out.as_mut_ptr(),
            lse_ptr,
            start_pos as i32,
            rows as i32,
            n_heads as i32,
            head_dim as i32,
            swa_win as i32,
            ring_cap as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let scale = 1.0 / (head_dim as f32).sqrt();
        for r in 0..rows {
            let p = start_pos + r;
            let act_len = (p + 1).min(swa_win);
            let oldest = p + 1 - act_len;
            for h in 0..n_heads {
                let qh = &q.data[(r * n_heads + h) * head_dim..(r * n_heads + h + 1) * head_dim];
                let mut mx = -1e30f32;
                let mut scores = vec![0.0f32; act_len];
                for s in 0..act_len {
                    let slot = (oldest + s) % ring_cap;
                    let kh = &k_ring.data[slot * dim + h * head_dim..slot * dim + (h + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for j in 0..head_dim {
                        dot += qh[j] * kh[j];
                    }
                    let sc = dot * scale;
                    scores[s] = sc;
                    if sc > mx {
                        mx = sc;
                    }
                }
                let mut sum_e = 0.0f32;
                let oh = &mut out.data[(r * n_heads + h) * head_dim..(r * n_heads + h + 1) * head_dim];
                for v in oh.iter_mut() {
                    *v = 0.0;
                }
                for s in 0..act_len {
                    let pr = (scores[s] - mx).exp();
                    sum_e += pr;
                    let slot = (oldest + s) % ring_cap;
                    let vh = &v_ring.data[slot * dim + h * head_dim..slot * dim + (h + 1) * head_dim];
                    for j in 0..head_dim {
                        oh[j] += pr * vh[j];
                    }
                }
                if sum_e > 0.0 {
                    let inv = 1.0 / sum_e;
                    for v in oh.iter_mut() {
                        *v *= inv;
                    }
                }
                if let Some(ref mut lb) = lse {
                    lb.data[r * n_heads + h] = mx + sum_e.max(1e-30).ln();
                }
            }
        }
    }
    (out, lse)
}

/// GPU-Resident MES-KV Bank Query + Pending Append + Every-`chunk_kv` Commit.
/// Note: `bpos_i32_bits` and `act_i32_bits` store raw `i32` bits inside `Buf` (4 bytes/elem).
#[allow(clippy::too_many_arguments)]
pub fn flagship_mes_bank_step(
    q_norm: &Buf,
    k_norm: &Buf,
    v_pre: &Buf,
    beta_routed: &Buf,
    bk: &mut Buf,
    bv: &mut Buf,
    bk16: &mut Buf,
    bv16: &mut Buf,
    bmass: &mut Buf,
    butil: &mut Buf,
    udelta: &mut Buf,
    bpos_i32_bits: &mut Buf,
    act_i32_bits: &mut Buf,
    pend_k: &mut Buf,
    pend_v: &mut Buf,
    pend_beta: &mut Buf,
    m_pos: usize,
    h_kv: usize,
    hd_kv: usize,
    chunk_kv: usize,
    cap_kv: usize,
    tau_kv: f32,
) -> (Buf, Buf) {
    let mut o_lm = Buf::uninit(h_kv * hd_kv);
    let mut lse_lm = Buf::uninit(h_kv);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_flagship_mes_bank_step_f32(
            q_norm.as_ptr(),
            k_norm.as_ptr(),
            v_pre.as_ptr(),
            beta_routed.as_ptr(),
            bk.as_mut_ptr(),
            bv.as_mut_ptr(),
            bk16.as_mut_ptr(),
            bv16.as_mut_ptr(),
            bmass.as_mut_ptr(),
            butil.as_mut_ptr(),
            udelta.as_mut_ptr(),
            bpos_i32_bits.as_mut_ptr() as *mut i32,
            act_i32_bits.as_mut_ptr() as *mut i32,
            pend_k.as_mut_ptr(),
            pend_v.as_mut_ptr(),
            pend_beta.as_mut_ptr(),
            o_lm.as_mut_ptr(),
            lse_lm.as_mut_ptr(),
            m_pos as i32,
            h_kv as i32,
            hd_kv as i32,
            chunk_kv as i32,
            cap_kv as i32,
            tau_kv,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let chunk_idx = m_pos / chunk_kv;
        let m_cap = (chunk_idx * chunk_kv).min(cap_kv);
        let scale = 1.0 / (hd_kv as f32).sqrt();
        for h in 0..h_kv {
            let mut act = act_i32_bits.data[h].to_bits() as i32 as usize;
            let rec_slope = if h < (h_kv >> 1) { 0.0 } else { 0.08 };
            let qh = &q_norm.data[h * hd_kv..(h + 1) * hd_kv];
            let kh = &k_norm.data[h * hd_kv..(h + 1) * hd_kv];
            let vh = &v_pre.data[h * hd_kv..(h + 1) * hd_kv];
            let out_h = &mut o_lm.data[h * hd_kv..(h + 1) * hd_kv];

            if chunk_idx == 0 || m_cap == 0 || act == 0 {
                out_h.fill(0.0);
                lse_lm.data[h] = -1e30;
            } else {
                let mut mx = -1e30f32;
                let mut vals = vec![-1e30f32; m_cap];
                for m in 0..m_cap {
                    if bmass.data[h * cap_kv + m] > 0.0 {
                        let bkm = &bk16.data[(h * cap_kv + m) * hd_kv..(h * cap_kv + m + 1) * hd_kv];
                        let mut dot = 0.0f32;
                        for j in 0..hd_kv {
                            dot += bf16_round_cpu(qh[j] * scale) * bkm[j];
                        }
                        let s_bf16 = bf16_round_cpu(dot);
                        let bp = bpos_i32_bits.data[h * cap_kv + m].to_bits() as i32 as usize;
                        let age = m_pos.saturating_sub(bp) as f32;
                        let v = s_bf16 - rec_slope * (1.0 + age).ln();
                        vals[m] = v;
                        if v > mx {
                            mx = v;
                        }
                    }
                }
                if mx < -1e20 {
                    out_h.fill(0.0);
                    lse_lm.data[h] = -1e30;
                } else {
                    let mut gsum = 0.0f32;
                    let mut exps = vec![0.0f32; m_cap];
                    for m in 0..m_cap {
                        if vals[m] > -1e20 {
                            let e = (vals[m] - mx).exp();
                            exps[m] = e;
                            gsum += e;
                        }
                    }
                    let inv = if gsum > 0.0 { 1.0 / gsum } else { 0.0 };
                    out_h.fill(0.0);
                    for m in 0..m_cap {
                        let p = exps[m] * inv;
                        if p > 1e-4 {
                            udelta.data[h * cap_kv + m] += p;
                        }
                        let p16 = bf16_round_cpu(p);
                        if p16 > 0.0 {
                            let bvm = &bv16.data[(h * cap_kv + m) * hd_kv..(h * cap_kv + m + 1) * hd_kv];
                            for j in 0..hd_kv {
                                out_h[j] += p16 * bvm[j];
                            }
                        }
                    }
                    lse_lm.data[h] = mx + gsum.max(1e-30).ln();
                }
            }

            let pslot = m_pos % chunk_kv;
            let pk_off = (h * chunk_kv + pslot) * hd_kv;
            pend_k.data[pk_off..pk_off + hd_kv].copy_from_slice(kh);
            pend_v.data[pk_off..pk_off + hd_kv].copy_from_slice(vh);
            pend_beta.data[h * chunk_kv + pslot] = beta_routed.data[h];

            if (m_pos + 1) % chunk_kv == 0 {
                let t_start = chunk_idx * chunk_kv;
                let inv_cs = 1.0 / (chunk_kv as f32);
                let mut s_bn = vec![0.0f32; cap_kv];
                for m in 0..act {
                    butil.data[h * cap_kv + m] = 0.92 * butil.data[h * cap_kv + m] + udelta.data[h * cap_kv + m] * inv_cs;
                    udelta.data[h * cap_kv + m] = 0.0;
                    let bkm = &bk.data[(h * cap_kv + m) * hd_kv..(h * cap_kv + m + 1) * hd_kv];
                    let n2: f32 = bkm.iter().map(|x| x * x).sum();
                    s_bn[m] = 1.0 / (n2 + 1e-12).sqrt();
                }
                for i in 0..chunk_kv {
                    let t_cur = t_start + i;
                    let kt_off = (h * chunk_kv + i) * hd_kv;
                    let kt = pend_k.data[kt_off..kt_off + hd_kv].to_vec();
                    let vt = pend_v.data[kt_off..kt_off + hd_kv].to_vec();
                    let kn2: f32 = kt.iter().map(|x| x * x).sum();
                    let inv_nk = 1.0 / (kn2 + 1e-12).sqrt();
                    let mut best_raw = -1e30f32;
                    let mut m_best = 0usize;
                    for m in 0..act {
                        let bkm = &bk.data[(h * cap_kv + m) * hd_kv..(h * cap_kv + m + 1) * hd_kv];
                        let mut dot = 0.0f32;
                        for j in 0..hd_kv {
                            dot += kt[j] * bkm[j];
                        }
                        let sc = dot * s_bn[m];
                        if sc > best_raw {
                            best_raw = sc;
                            m_best = m;
                        }
                    }
                    let sim_best = if act > 0 { best_raw * inv_nk } else { -2.0 };
                    let beta = 1.0 / (1.0 + (-pend_beta.data[h * chunk_kv + i]).exp());
                    let (chosen_m, is_new) = if act > 0 && sim_best >= tau_kv {
                        (Some(m_best), false)
                    } else if act < cap_kv {
                        let m = act;
                        act += 1;
                        (Some(m), true)
                    } else {
                        let mut ev = 0usize;
                        let mut min_u = butil.data[h * cap_kv];
                        let mut min_p = bpos_i32_bits.data[h * cap_kv].to_bits() as i32;
                        for m in 1..cap_kv {
                            let u = butil.data[h * cap_kv + m];
                            let bp = bpos_i32_bits.data[h * cap_kv + m].to_bits() as i32;
                            if u < min_u - 1e-6 || ((u - min_u).abs() <= 1e-6 && bp < min_p) {
                                min_u = u;
                                min_p = bp;
                                ev = m;
                            }
                        }
                        let new_u = 0.10 + 0.40 * beta;
                        if new_u >= min_u { (Some(ev), true) } else { (None, false) }
                    };
                    let Some(m) = chosen_m else { continue };
                    let alpha = if is_new {
                        beta
                    } else {
                        let tau_soft = tau_kv - 0.15;
                        let g_sim = 1.0 / (1.0 + (-8.0 * (sim_best - tau_soft)).exp());
                        beta * g_sim
                    };
                    for j in 0..hd_kv {
                        let off = (h * cap_kv + m) * hd_kv + j;
                        let (nk, nv) = if is_new {
                            (kt[j], (2.0 * beta) * vt[j])
                        } else {
                            let oma = 1.0 - alpha;
                            (oma * bk.data[off] + alpha * kt[j], oma * bv.data[off] + alpha * vt[j])
                        };
                        bk.data[off] = nk;
                        bv.data[off] = nv;
                        bk16.data[off] = bf16_round_cpu(nk);
                        bv16.data[off] = bf16_round_cpu(nv);
                    }
                    bpos_i32_bits.data[h * cap_kv + m] = f32::from_bits((t_cur as i32) as u32);
                    if is_new {
                        bmass.data[h * cap_kv + m] = beta;
                        butil.data[h * cap_kv + m] = 0.10 + 0.40 * beta;
                    } else {
                        bmass.data[h * cap_kv + m] = (1.0 - alpha) * bmass.data[h * cap_kv + m] + alpha * beta;
                        butil.data[h * cap_kv + m] += 0.10 * alpha;
                    }
                    let bkm = &bk.data[(h * cap_kv + m) * hd_kv..(h * cap_kv + m + 1) * hd_kv];
                    let nn2: f32 = bkm.iter().map(|x| x * x).sum();
                    s_bn[m] = 1.0 / (nn2 + 1e-12).sqrt();
                }
                act_i32_bits.data[h] = f32::from_bits((act as i32) as u32);
            }
        }
    }
    (o_lm, lse_lm)
}

/// Fused QAKS-R1Only Rotation + 16x16x16 Householder-Delta DTPR-H Single Step.
#[allow(clippy::too_many_arguments)]
pub fn flagship_qaks_tpr_step(
    r1_in: &Buf,
    r2_in: &Buf,
    q1_in: &Buf,
    q2_in: &Buf,
    f_in: &Buf,
    gam_in: &Buf,
    bet_in: &Buf,
    gv_qaks: &Buf,
    prev_q1: &mut Buf,
    tpr_s: &mut Buf,
    m_pos: usize,
    h_tpr: usize,
) -> Buf {
    let mut y_tpr = Buf::uninit(h_tpr * 16);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_flagship_qaks_tpr_step_f32(
            r1_in.as_ptr(),
            r2_in.as_ptr(),
            q1_in.as_ptr(),
            q2_in.as_ptr(),
            f_in.as_ptr(),
            gam_in.as_ptr(),
            bet_in.as_ptr(),
            gv_qaks.as_ptr(),
            prev_q1.as_mut_ptr(),
            tpr_s.as_mut_ptr(),
            y_tpr.as_mut_ptr(),
            m_pos as i32,
            h_tpr as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for h in 0..h_tpr {
            let mut r1h = [0.0f32; 16];
            if m_pos == 0 {
                r1h.copy_from_slice(&r1_in.data[h * 16..(h + 1) * 16]);
            } else {
                let g = gv_qaks.data[2 * h];
                let v = gv_qaks.data[2 * h + 1];
                let silu = g / (1.0 + (-g).exp());
                let theta = std::f32::consts::FRAC_PI_2 * (silu * (1.0 + v)).tanh();
                let (s, c) = theta.sin_cos();
                let mut n2 = 1e-12f32;
                for j in 0..16 {
                    let u = c * r1_in.data[h * 16 + j] + s * prev_q1.data[h * 16 + j];
                    r1h[j] = u;
                    n2 += u * u;
                }
                let inv = 1.0 / n2.sqrt();
                for j in 0..16 {
                    r1h[j] *= inv;
                }
            }
            let r2h = &r2_in.data[h * 16..(h + 1) * 16];
            let q1h = &q1_in.data[h * 16..(h + 1) * 16];
            let q2h = &q2_in.data[h * 16..(h + 1) * 16];
            let fh = &f_in.data[h * 16..(h + 1) * 16];
            prev_q1.data[h * 16..(h + 1) * 16].copy_from_slice(q1h);

            let gam = gam_in.data[h];
            let bet = bet_in.data[h];
            let mut dot_r1q1 = 0.0f32;
            let mut dot_r2q2 = 0.0f32;
            for j in 0..16 {
                dot_r1q1 += r1h[j] * q1h[j];
                dot_r2q2 += r2h[j] * q2h[j];
            }
            let q_self = dot_r1q1 * dot_r2q2;

            let s_h = &mut tpr_s.data[h * 4096..(h + 1) * 4096];
            for fm in 0..16 {
                let m_base = fm * 256;
                let mut p_val = 0.0f32;
                let mut h_val = 0.0f32;
                for a in 0..16 {
                    let ma_base = m_base + a * 16;
                    let mut sr2 = 0.0f32;
                    let mut sq2 = 0.0f32;
                    for bb in 0..16 {
                        let sv = s_h[ma_base + bb];
                        sr2 += sv * r2h[bb];
                        sq2 += sv * q2h[bb];
                    }
                    p_val += sr2 * r1h[a];
                    h_val += sq2 * q1h[a];
                }
                let u_m = bet * (fh[fm] - gam * p_val);
                y_tpr.data[h * 16 + fm] = gam * h_val + q_self * u_m;
                for a in 0..16 {
                    let ma_base = m_base + a * 16;
                    let ur1 = u_m * r1h[a];
                    for bb in 0..16 {
                        s_h[ma_base + bb] = gam * s_h[ma_base + bb] + ur1 * r2h[bb];
                    }
                }
            }
        }
    }
    y_tpr
}
