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

// =============================================================================
// Flagship Fast Training Pipeline Wrappers (flagship_train_fast.cu)
// =============================================================================

pub fn ffn_relu2_nores_fwd_bf16(h2: &Buf, w1: &Buf, w2: &Buf, rows: usize, d: usize, w: usize) -> (Buf, Buf) {
    #[cfg(feature = "cuda")]
    {
        let (mut f2, mut u) = (Buf::uninit(rows * d), Buf::uninit((rows * w + 1) / 2));
        unsafe {
            ffi::galois_cuda_ffn_relu2_nores_fwd_bf16(
                h2.as_ptr(), w1.as_ptr(), w2.as_ptr(), f2.as_mut_ptr(),
                u.as_mut_ptr() as *mut _, rows as i32, d as i32, w as i32,
            );
        }
        (f2, u)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let f1 = super::linear(h2, w1, rows, d, w);
        let fa = super::relu2(&f1);
        let f2 = super::linear(&fa, w2, rows, w, d);
        (f2, f1)
    }
}

pub fn linear_backward_opt_bf16g(
    dy: &Buf, x: &Buf, w: &Buf, dw: &mut Buf, m: usize, k: usize, n: usize, dw_is_bf16: bool,
) -> Buf {
    #[cfg(feature = "cuda")]
    if dw_is_bf16 {
        let mut dx = Buf::uninit(m * k);
        unsafe {
            ffi::galois_cuda_linear_bwd_bf16g(
                dy.as_ptr(), x.as_ptr(), w.as_ptr(), dx.as_mut_ptr(),
                dw.as_mut_ptr() as *mut _, m as i32, k as i32, n as i32,
            );
        }
        return dx;
    }
    let _ = dw_is_bf16;
    super::linear_backward(dy, x, w, dw, m, k, n)
}

#[allow(clippy::too_many_arguments)]
pub fn ffn_relu2_nores_bwd_bf16_ex(
    df2: &Buf, h2: &Buf, u: &Buf, w1: &Buf, w2: &Buf,
    gw1: &mut Buf, gw2: &mut Buf, rows: usize, d: usize, w: usize, gw_is_bf16: bool,
) -> Buf {
    #[cfg(feature = "cuda")]
    {
        let mut dh2 = Buf::uninit(rows * d);
        unsafe {
            ffi::galois_cuda_ffn_relu2_nores_bwd_bf16_ex(
                df2.as_ptr(), h2.as_ptr(), u.as_ptr() as *const _, w1.as_ptr(), w2.as_ptr(),
                dh2.as_mut_ptr(), gw1.as_mut_ptr() as *mut _, gw2.as_mut_ptr() as *mut _,
                rows as i32, d as i32, w as i32, i32::from(gw_is_bf16),
            );
        }
        dh2
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = gw_is_bf16;
        let fa = super::relu2(u);
        let dfa = super::linear_backward(df2, &fa, w2, gw2, rows, w, d);
        let df1 = super::relu2_backward(u, &dfa);
        super::linear_backward(&df1, h2, w1, gw1, rows, d, w)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn ffn_relu2_nores_bwd_bf16(
    df2: &Buf, h2: &Buf, u: &Buf, w1: &Buf, w2: &Buf,
    gw1: &mut Buf, gw2: &mut Buf, rows: usize, d: usize, w: usize,
) -> Buf {
    ffn_relu2_nores_bwd_bf16_ex(df2, h2, u, w1, w2, gw1, gw2, rows, d, w, false)
}

pub fn rmsnorm_add(x: &Buf, w: &Buf, residual: &Buf, rows: usize, dim: usize, eps: f32) -> Buf {
    #[cfg(feature = "cuda")]
    {
        let mut out = Buf::uninit(rows * dim);
        unsafe {
            ffi::galois_cuda_rmsnorm_add_fwd_f32(
                x.as_ptr(), w.as_ptr(), residual.as_ptr(), out.as_mut_ptr(), rows as i32, dim as i32, eps,
            );
        }
        out
    }
    #[cfg(not(feature = "cuda"))]
    {
        let xn = super::rmsnorm(x, w, rows, dim, eps);
        super::axpy(residual, &xn, 1.0)
    }
}

pub fn multi_linear_fwd_bf16(x: &Buf, ws: &[(&Buf, usize)], os: &mut [(&mut Buf, usize)], rows: usize, in_d: usize) {
    #[cfg(feature = "cuda")]
    {
        let (mut wp, mut wd) = ([core::ptr::null(); 12], [0i32; 12]);
        let (mut op, mut od) = ([core::ptr::null_mut(); 12], [0i32; 12]);
        for (i, (w, d)) in ws.iter().enumerate() { wp[i] = w.as_ptr(); wd[i] = *d as i32; }
        for (j, (o, d)) in os.iter_mut().enumerate() { op[j] = o.as_mut_ptr(); od[j] = *d as i32; }
        unsafe {
            ffi::galois_cuda_multi_linear_fwd_bf16(
                x.as_ptr(), ws.len() as i32, wp.as_ptr(), wd.as_ptr(),
                os.len() as i32, op.as_ptr(), od.as_ptr(), rows as i32, in_d as i32,
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let tot: usize = ws.iter().map(|(_, d)| *d).sum();
        let mut cat = vec![0.0f32; rows * tot];
        let mut col_off = 0usize;
        for (w, d) in ws {
            let y = super::linear(x, w, rows, in_d, *d);
            for r in 0..rows {
                cat[r * tot + col_off..r * tot + col_off + *d].copy_from_slice(&y.data[r * *d..(r + 1) * *d]);
            }
            col_off += *d;
        }
        let mut out_off = 0usize;
        for (o, d) in os {
            for r in 0..rows {
                o.data[r * *d..(r + 1) * *d].copy_from_slice(&cat[r * tot + out_off..r * tot + out_off + *d]);
            }
            out_off += *d;
        }
    }
}

pub fn multi_linear_bwd_bf16(
    x: &Buf, wg: &mut [(&Buf, &mut Buf, usize)], douts: &[(&Buf, usize)],
    dx: &mut Buf, dx_beta: f32, rows: usize, in_d: usize,
) {
    multi_linear_bwd_bf16_ex(x, wg, douts, dx, dx_beta, rows, in_d, 0);
}

#[allow(clippy::too_many_arguments)]
pub fn multi_linear_bwd_bf16_ex(
    x: &Buf, wg: &mut [(&Buf, &mut Buf, usize)], douts: &[(&Buf, usize)],
    dx: &mut Buf, dx_beta: f32, rows: usize, in_d: usize, dw_bf16_mask: u32,
) {
    #[cfg(feature = "cuda")]
    {
        let (mut wp, mut dwp, mut wd) = ([core::ptr::null(); 12], [core::ptr::null_mut(); 12], [0i32; 12]);
        let (mut dop, mut dod) = ([core::ptr::null(); 12], [0i32; 12]);
        for (i, (w, dw, d)) in wg.iter_mut().enumerate() { wp[i] = w.as_ptr(); dwp[i] = dw.as_mut_ptr(); wd[i] = *d as i32; }
        for (j, (db, d)) in douts.iter().enumerate() { dop[j] = db.as_ptr(); dod[j] = *d as i32; }
        unsafe {
            ffi::galois_cuda_multi_linear_bwd_bf16_ex(
                x.as_ptr(), wg.len() as i32, wp.as_ptr(), dwp.as_ptr(), wd.as_ptr(),
                douts.len() as i32, dop.as_ptr(), dod.as_ptr(), dx.as_mut_ptr(), dx_beta,
                rows as i32, in_d as i32, dw_bf16_mask,
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = dw_bf16_mask;
        if dx_beta == 0.0 {
            dx.data[..rows * in_d].fill(0.0);
        } else if (dx_beta - 1.0).abs() > 1e-8 {
            for v in &mut dx.data[..rows * in_d] { *v *= dx_beta; }
        }
        let tot: usize = douts.iter().map(|(_, d)| *d).sum();
        let mut dy_cat = vec![0.0f32; rows * tot];
        let mut off = 0usize;
        for (db, d) in douts {
            for r in 0..rows {
                dy_cat[r * tot + off..r * tot + off + *d].copy_from_slice(&db.data[r * *d..(r + 1) * *d]);
            }
            off += *d;
        }
        let mut w_off = 0usize;
        for (w, dw, d) in wg {
            let mut dy_s = Buf::zeros(rows * *d);
            for r in 0..rows {
                dy_s.data[r * *d..(r + 1) * *d].copy_from_slice(&dy_cat[r * tot + w_off..r * tot + w_off + *d]);
            }
            super::linear_backward_accum(&dy_s, x, w, dx, dw, rows, in_d, *d, 1.0);
            w_off += *d;
        }
    }
}

pub fn stage_tokens_targets_reuse(
    tokens: &[usize], targets: &[usize], vocab_valid: usize,
    tok_s: &mut Vec<i32>, tgt_s: &mut Vec<i32>,
) -> usize {
    tok_s.clear();
    tgt_s.clear();
    let mut vm = 0usize;
    for (&tk, &tg) in tokens.iter().zip(targets.iter()) {
        tok_s.push(tk as i32);
        if tg < vocab_valid {
            vm += 1;
            tgt_s.push(tg as i32);
        } else {
            tgt_s.push(-1);
        }
    }
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_stage_tokens_targets(tok_s.as_ptr(), tgt_s.as_ptr(), tokens.len() as i32); }
    vm
}

pub fn embed_lookup_staged(tbl: &Buf, tokens: &[usize], rows: usize, dim: usize, vocab: usize) -> Buf {
    #[cfg(feature = "cuda")]
    {
        let _ = tokens;
        let mut out = Buf::uninit(rows * dim);
        unsafe { ffi::galois_cuda_embed_lookup_staged_f32(tbl.as_ptr(), out.as_mut_ptr(), rows as i32, dim as i32, vocab as i32); }
        out
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (rows, vocab);
        super::embed_lookup(tbl, tokens, dim)
    }
}

pub fn embed_bwd_staged(dout: &Buf, tokens: &[usize], dtbl: &mut Buf, rows: usize, dim: usize, vocab: usize) {
    #[cfg(feature = "cuda")]
    {
        let _ = tokens;
        unsafe { ffi::galois_cuda_embed_bwd_staged_f32(dout.as_ptr(), dtbl.as_mut_ptr(), rows as i32, dim as i32, vocab as i32); }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (rows, vocab);
        super::embed_backward(dout, tokens, dtbl, dim);
    }
}

pub fn engram4_build_and_gather_4tbl_staged(
    tables: &[Buf], tokens: &[usize], batch: usize, seq_len: usize, hd: usize, slots: usize,
) -> Buf {
    #[cfg(feature = "cuda")]
    {
        let _ = tokens;
        let mut out = Buf::uninit(batch * seq_len * 4 * hd);
        unsafe {
            ffi::galois_cuda_engram4_build_and_gather_4tbl_f32(
                tables[0].as_ptr(), tables[1].as_ptr(), tables[2].as_ptr(), tables[3].as_ptr(),
                out.as_mut_ptr(), batch as i32, seq_len as i32, hd as i32, slots as i32,
            );
        }
        out
    }
    #[cfg(not(feature = "cuda"))]
    {
        let rows = batch * seq_len;
        let mask = (slots - 1) as u64;
        let mut idx4 = vec![0i32; 4 * rows];
        for bi in 0..batch {
            let base = bi * seq_len;
            for t in 0..seq_len {
                let row = base + t;
                let b0 = tokens[row] as u64;
                let b1 = if t >= 1 { tokens[row - 1] as u64 } else { 256 };
                let b2 = if t >= 2 { tokens[row - 2] as u64 } else { 257 };
                let b3 = if t >= 3 { tokens[row - 3] as u64 } else { 258 };
                let b4 = if t >= 4 { tokens[row - 4] as u64 } else { 259 };
                let b5 = if t >= 5 { tokens[row - 5] as u64 } else { 260 };
                let v2 = ((b1 & 0xFF) << 8) | (b0 & 0xFF);
                let v3 = (b2.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ b1.wrapping_mul(0xBF58_476D_1CE4_E5B9)
                    ^ b0.wrapping_mul(0x94D0_49BB_1331_11EB))
                    .wrapping_mul(0xD6E8_FEB8_6659_FD93);
                let v4 = ((b3 << 24) | (b2 << 16) | (b1 << 8) | b0)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                let v6 = (((b5 << 40) | (b4 << 32) | (b3 << 24) | (b2 << 16) | (b1 << 8) | b0)
                    .wrapping_mul(0x94D0_49BB_1331_11EB)
                    ^ 0xA076_1D64_78BD_642F)
                    .wrapping_mul(0xE703_7ED1_A0B4_28DB);
                idx4[row] = (v2 & mask) as i32;
                idx4[rows + row] = ((v3 >> 16) & mask) as i32;
                idx4[2 * rows + row] = ((v4 >> 16) & mask) as i32;
                idx4[3 * rows + row] = ((v6 >> 16) & mask) as i32;
            }
        }
        super::engram4_gather(tables, &idx4, rows, hd)
    }
}

pub fn engram4_scatter_add_4tbl_staged(
    g_tables: &mut [Buf], tokens: &[usize], dout: &Buf, batch: usize, seq_len: usize, hd: usize, slots: usize,
) {
    #[cfg(feature = "cuda")]
    {
        let _ = (tokens, slots);
        let rows = batch * seq_len;
        let (g0, rest) = g_tables.split_at_mut(1);
        let (g1, rest) = rest.split_at_mut(1);
        let (g2, g3) = rest.split_at_mut(1);
        unsafe {
            ffi::galois_cuda_engram4_scatter_add_staged_4tbl_f32(
                dout.as_ptr(), g0[0].as_mut_ptr(), g1[0].as_mut_ptr(), g2[0].as_mut_ptr(), g3[0].as_mut_ptr(),
                rows as i32, hd as i32,
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let rows = batch * seq_len;
        let mask = (slots - 1) as u64;
        let mut idx4 = vec![0i32; 4 * rows];
        for bi in 0..batch {
            let base = bi * seq_len;
            for t in 0..seq_len {
                let row = base + t;
                let b0 = tokens[row] as u64;
                let b1 = if t >= 1 { tokens[row - 1] as u64 } else { 256 };
                let b2 = if t >= 2 { tokens[row - 2] as u64 } else { 257 };
                let b3 = if t >= 3 { tokens[row - 3] as u64 } else { 258 };
                let b4 = if t >= 4 { tokens[row - 4] as u64 } else { 259 };
                let b5 = if t >= 5 { tokens[row - 5] as u64 } else { 260 };
                let v2 = ((b1 & 0xFF) << 8) | (b0 & 0xFF);
                let v3 = (b2.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ b1.wrapping_mul(0xBF58_476D_1CE4_E5B9)
                    ^ b0.wrapping_mul(0x94D0_49BB_1331_11EB))
                    .wrapping_mul(0xD6E8_FEB8_6659_FD93);
                let v4 = ((b3 << 24) | (b2 << 16) | (b1 << 8) | b0)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                let v6 = (((b5 << 40) | (b4 << 32) | (b3 << 24) | (b2 << 16) | (b1 << 8) | b0)
                    .wrapping_mul(0x94D0_49BB_1331_11EB)
                    ^ 0xA076_1D64_78BD_642F)
                    .wrapping_mul(0xE703_7ED1_A0B4_28DB);
                idx4[row] = (v2 & mask) as i32;
                idx4[rows + row] = ((v3 >> 16) & mask) as i32;
                idx4[2 * rows + row] = ((v4 >> 16) & mask) as i32;
                idx4[3 * rows + row] = ((v6 >> 16) & mask) as i32;
            }
        }
        super::engram4_scatter_add(g_tables, &idx4, dout, rows, hd);
    }
}

pub fn router1_prep_into(
    h_aux: &Buf, w_aux: &Buf, w_r1: Option<&Buf>, tokens: &[usize],
    batch: usize, seq_len: usize, dl: usize, out: &mut Vec<f32>,
) {
    let rows = batch * seq_len;
    out.resize(if w_r1.is_some() { rows * 5 } else { rows }, 0.0);
    #[cfg(feature = "cuda")]
    {
        let _ = tokens;
        unsafe {
            ffi::galois_cuda_router1_prep_f32(
                h_aux.as_ptr(), w_aux.as_ptr(), w_r1.map_or(core::ptr::null(), |b| b.as_ptr()),
                out.as_mut_ptr(), batch as i32, seq_len as i32, dl as i32, w_r1.is_some() as i32,
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let aux_lg = super::linear(h_aux, w_aux, rows, dl, 256);
        let surp = super::byte_surprisal_causal(&aux_lg, tokens, batch, seq_len);
        out[..rows].copy_from_slice(&surp);
        if let Some(wr) = w_r1 {
            let p4 = super::linear(h_aux, wr, rows, dl, 4);
            out[rows..rows * 5].copy_from_slice(&p4.data[..rows * 4]);
        }
    }
}

pub fn aux_ce_bwd_from_cached(
    h_aux: &Buf, w_aux: &Buf, targets: &[usize], gw_aux: &mut Buf, rows: usize, dl: usize, grad_mult: f32,
) -> Buf {
    #[cfg(feature = "cuda")]
    {
        let _ = targets;
        let mut dh_aux = Buf::uninit(rows * dl);
        unsafe {
            ffi::galois_cuda_aux_ce_from_cached_logits(
                h_aux.as_ptr(), w_aux.as_ptr(), dh_aux.as_mut_ptr(), 0.0,
                gw_aux.as_mut_ptr(), rows as i32, dl as i32, grad_mult,
            );
        }
        dh_aux
    }
    #[cfg(not(feature = "cuda"))]
    {
        let aux_t: Vec<usize> = targets.iter().map(|&t| if t < 256 { t } else { b'\n' as usize }).collect();
        super::lm_head_cross_entropy_backward_weighted(h_aux, w_aux, &aux_t, gw_aux, rows, dl, 256, 0.0, grad_mult).1
    }
}

pub fn lm_logits_surp_into(
    h_f: &Buf, lm_head: &Buf, tokens: &[usize], batch: usize, seq_len: usize, dl: usize, vocab_pad: usize, out: &mut Vec<f32>,
) {
    let rows = batch * seq_len;
    out.resize(rows, 0.0);
    #[cfg(feature = "cuda")]
    {
        let _ = tokens;
        unsafe {
            ffi::galois_cuda_lm_logits_surp_f32(
                h_f.as_ptr(), lm_head.as_ptr(), out.as_mut_ptr(),
                batch as i32, seq_len as i32, dl as i32, vocab_pad as i32,
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let lg = super::linear(h_f, lm_head, rows, dl, vocab_pad);
        for bi in 0..batch {
            let base = bi * seq_len;
            out[base] = 0.0;
            for t in 1..seq_len {
                let r = base + t;
                let prev = &lg.data[(r - 1) * vocab_pad..(r - 1) * vocab_pad + 256];
                let mx = prev.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let se: f32 = prev.iter().map(|&v| (v - mx).exp()).sum();
                out[r] = (-(prev[tokens[r] & 0xFF] - mx - (se + 1e-12).ln())).clamp(0.0, 8.0);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn lm_ce_bwd_reuse(
    h_f: &Buf, lm_head: &Buf, targets: &[usize], g_lm: &mut Buf, rows: usize, dl: usize,
    vocab_valid: usize, vocab_pad: usize, loss_s: f32, grad_s: f32,
) -> (f32, Buf) {
    #[cfg(feature = "cuda")]
    {
        let _ = targets;
        let mut dh_f = Buf::uninit(rows * dl);
        unsafe {
            ffi::galois_cuda_lm_ce_bwd_reuse_f32(
                h_f.as_ptr(), lm_head.as_ptr(), dh_f.as_mut_ptr(), g_lm.as_mut_ptr(),
                rows as i32, dl as i32, vocab_valid as i32, vocab_pad as i32, loss_s, grad_s,
            );
        }
        (0.0, dh_f)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = vocab_valid;
        let r = rows as f32;
        super::lm_head_cross_entropy_backward_weighted(h_f, lm_head, targets, g_lm, rows, dl, vocab_pad, loss_s * r, grad_s * r)
    }
}

#[inline]
pub fn invalidate_multi_w_cache() {
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_invalidate_multi_w_cache(); }
}

#[inline]
pub fn fast_loss_reset() {
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_fast_loss_reset(); }
}

#[inline]
pub fn fast_loss_read() -> f32 {
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_fast_loss_read() }
    #[cfg(not(feature = "cuda"))]
    { 0.0 }
}

#[inline]
pub fn moe4_gates_reset() {
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_moe4_gates_reset(); }
}

#[inline]
pub fn moe4_gates_accum_async(g: &Buf, rows: usize, l: usize) {
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_moe4_gates_accum_async(g.as_ptr(), rows as i32, l as i32); }
    #[cfg(not(feature = "cuda"))]
    { let _ = (g, rows, l); }
}

pub fn moe4_gates_sync_read(n_layers: usize) -> (Vec<[f32; 4]>, Vec<i32>) {
    let (mut flat, mut cnts) = (vec![0.0f32; n_layers * 4], vec![0i32; n_layers]);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_moe4_gates_sync_read(flat.as_mut_ptr(), cnts.as_mut_ptr(), n_layers as i32); }
    let means = (0..n_layers).map(|l| [flat[l * 4], flat[l * 4 + 1], flat[l * 4 + 2], flat[l * 4 + 3]]).collect();
    (means, cnts)
}

// =============================================================================
// Parallel Batched Prefill & Fused Streaming Decode Wrappers (flagship_stream.cu)
// =============================================================================

pub fn flagship_c1_ema_scan(c_out: &Buf, p_eff: &Buf, c_bar_state: &mut Buf, m_fire: usize, dim: usize) -> Buf {
    let mut c_bar_all = Buf::uninit(m_fire * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_flagship_c1_ema_scan_f32(c_out.as_ptr(), p_eff.as_ptr(), c_bar_state.as_mut_ptr(), c_bar_all.as_mut_ptr(), m_fire as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    for col in 0..dim {
        let mut acc = c_bar_state.data[col];
        for m in 0..m_fire { let pm = p_eff.data[m]; acc = (1.0 - pm) * acc + pm * c_out.data[m * dim + col]; c_bar_all.data[m * dim + col] = acc; }
        c_bar_state.data[col] = acc;
    }
    c_bar_all
}

pub fn flagship_rmsnorm_add(x: &Buf, w: &Buf, res: &Buf, rows: usize, dim: usize, eps: f32) -> Buf {
    let mut out = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_flagship_rmsnorm_add_f32(x.as_ptr(), w.as_ptr(), res.as_ptr(), out.as_mut_ptr(), rows as i32, dim as i32, eps); }
    #[cfg(not(feature = "cuda"))]
    { let xn = super::rmsnorm(x, w, rows, dim, eps); out = super::axpy(res, &xn, 1.0); }
    out
}

pub fn flagship_rmsnorm_add_dual(x: &Buf, w1: &Buf, res: &Buf, w2: &Buf, rows: usize, dim: usize, eps: f32) -> (Buf, Buf) {
    let (mut xm, mut h2) = (Buf::uninit(rows * dim), Buf::uninit(rows * dim));
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_flagship_rmsnorm_add_dual_f32(x.as_ptr(), w1.as_ptr(), res.as_ptr(), w2.as_ptr(), xm.as_mut_ptr(), h2.as_mut_ptr(), rows as i32, dim as i32, eps); }
    #[cfg(not(feature = "cuda"))]
    { xm = flagship_rmsnorm_add(x, w1, res, rows, dim, eps); h2 = super::rmsnorm(&xm, w2, rows, dim, eps); }
    (xm, h2)
}

pub fn flagship_add3_rmsnorm(a: &Buf, b: &Buf, c: &Buf, w: &Buf, rows: usize, dim: usize, eps: f32) -> (Buf, Buf) {
    let (mut x1, mut h2) = (Buf::uninit(rows * dim), Buf::uninit(rows * dim));
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_flagship_add3_rmsnorm_f32(a.as_ptr(), b.as_ptr(), c.as_ptr(), w.as_ptr(), x1.as_mut_ptr(), h2.as_mut_ptr(), rows as i32, dim as i32, eps); }
    #[cfg(not(feature = "cuda"))]
    { x1 = super::axpy(&super::axpy(a, b, 1.0), c, 1.0); h2 = super::rmsnorm(&x1, w, rows, dim, eps); }
    (x1, h2)
}

#[allow(clippy::too_many_arguments)]
pub fn flagship_axpy_ctx_gate_add(x1: &Buf, ffn: &Buf, h2: &Buf, e: &Buf, sc: &Buf, rows: usize, dim: usize) -> Buf {
    let mut out = Buf::uninit(rows * dim);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_flagship_axpy_ctx_gate_add_f32(x1.as_ptr(), ffn.as_ptr(), h2.as_ptr(), e.as_ptr(), sc.as_ptr(), out.as_mut_ptr(), rows as i32, dim as i32); }
    #[cfg(not(feature = "cuda"))]
    {
        let inv_d = 1.0 / (dim as f32);
        for r in 0..rows {
            let b = r * dim;
            let (mut sh, mut se, mut dot) = (0.0f32, 0.0f32, 0.0f32);
            for c in 0..dim { let (hv, ev) = (h2.data[b + c], e.data[b + c]); sh += hv * hv; se += ev * ev; dot += hv * ev; }
            let z = dot / ((sh * inv_d + 1e-6).sqrt() * (se * inv_d + 1e-6).sqrt()) * inv_d.sqrt();
            let al = 1.0 / (1.0 + (-z).exp());
            for c in 0..dim { out.data[b + c] = (x1.data[b + c] + ffn.data[b + c]) + al * sc.data[c] * e.data[b + c]; }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn flagship_dechunk_pos_batched(x_enc: &Buf, dtab: &Buf, cs: &Buf, cpe: &Buf, srow: &[i32], cpos: &[i32], rows: usize, dl: usize, ks: usize) -> Buf {
    let mut out = Buf::uninit(rows * dl);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_flagship_dechunk_pos_batched_f32(x_enc.as_ptr(), dtab.as_ptr(), cs.as_ptr(), cpe.as_ptr(), srow.as_ptr(), cpos.as_ptr(), out.as_mut_ptr(), rows as i32, dl as i32, ks as i32); }
    #[cfg(not(feature = "cuda"))]
    for r in 0..rows {
        let (dr, cp) = (srow[r] as usize, cpos[r] as usize);
        let doff = (dr * ks + cp.min(ks - 1)) * dl;
        for i in 0..dl { out.data[r * dl + i] = x_enc.data[r * dl + i] + cs.data[i] * dtab.data[doff + i] + cpe.data[cp * dl + i]; }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn flagship_local_fused_prep_ring(
    h1: &Buf, pa: &Buf, qnw: &Buf, knw: &Buf, cw: &Buf, cr: &mut Buf, pqr: &mut Buf, kr: &mut Buf, vr: &mut Buf,
    sp: usize, rows: usize, dim: usize, nh: usize, hd: usize, pstr: usize, rcap: usize, eps: f32,
) -> (Buf, Buf, Buf) {
    #[cfg(feature = "cuda")]
    {
        let (mut c4, mut qr, mut gs) = (Buf::uninit(rows * dim), Buf::uninit(rows * dim), Buf::uninit(rows * nh));
        unsafe { ffi::galois_cuda_flagship_local_fused_prep_ring_f32(h1.as_ptr(), pa.as_ptr(), qnw.as_ptr(), knw.as_ptr(), cw.as_ptr(), cr.as_mut_ptr(), pqr.as_mut_ptr(), kr.as_mut_ptr(), vr.as_mut_ptr(), c4.as_mut_ptr(), qr.as_mut_ptr(), gs.as_mut_ptr(), sp as i32, rows as i32, dim as i32, nh as i32, hd as i32, pstr as i32, rcap as i32, eps); }
        (c4, qr, gs)
    }
    #[cfg(not(feature = "cuda"))]
    { let (c4, qr, _, _, gs) = flagship_local_prefill_ring(h1, pa, qnw, knw, cw, cr, pqr, kr, vr, sp, 0, rows, dim, nh, hd, pstr, rcap, eps); (c4, qr, gs) }
}

#[allow(clippy::too_many_arguments)]
pub fn flagship_local_prefill_ring(
    h1: &Buf, pa: &Buf, qnw: &Buf, knw: &Buf, cw: &Buf, cr: &mut Buf, pqr: &mut Buf, kr: &mut Buf, vr: &mut Buf,
    sp: usize, pcnt: usize, rows: usize, dim: usize, nh: usize, hd: usize, pstr: usize, rcap: usize, eps: f32,
) -> (Buf, Buf, Buf, Buf, Buf) {
    let (mut c4, mut qr) = (Buf::uninit(rows * dim), Buf::uninit(rows * dim));
    let (mut ke, mut ve, mut gs) = (Buf::uninit((pcnt + rows) * dim), Buf::uninit((pcnt + rows) * dim), Buf::uninit(rows * nh));
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_flagship_local_prefill_ring_f32(h1.as_ptr(), pa.as_ptr(), qnw.as_ptr(), knw.as_ptr(), cw.as_ptr(), cr.as_mut_ptr(), pqr.as_mut_ptr(), kr.as_mut_ptr(), vr.as_mut_ptr(), c4.as_mut_ptr(), qr.as_mut_ptr(), ke.as_mut_ptr(), ve.as_mut_ptr(), gs.as_mut_ptr(), sp as i32, pcnt as i32, rows as i32, dim as i32, nh as i32, hd as i32, pstr as i32, rcap as i32, eps); }
    #[cfg(not(feature = "cuda"))]
    {
        for s in 0..pcnt {
            let so = ((sp - pcnt + s) % rcap) * dim;
            ke.data[s * dim..(s + 1) * dim].copy_from_slice(&kr.data[so..so + dim]);
            ve.data[s * dim..(s + 1) * dim].copy_from_slice(&vr.data[so..so + dim]);
        }
        let (mut q1, mut k1, mut v1, mut ks1, mut h1r) = (Buf::uninit(dim), Buf::uninit(dim), Buf::uninit(dim), Buf::uninit(nh), Buf::uninit(dim));
        for r in 0..rows {
            let pr = &pa.data[r * pstr..(r + 1) * pstr];
            q1.data.copy_from_slice(&pr[..dim]); k1.data.copy_from_slice(&pr[dim..2 * dim]);
            v1.data.copy_from_slice(&pr[2 * dim..3 * dim]); ks1.data.copy_from_slice(&pr[3 * dim..3 * dim + nh]);
            gs.data[r * nh..(r + 1) * nh].copy_from_slice(&pr[3 * dim + nh..3 * dim + 2 * nh]);
            h1r.data.copy_from_slice(&h1.data[r * dim..(r + 1) * dim]);
            let (qn, kn) = (super::rmsnorm(&q1, qnw, nh, hd, eps), super::rmsnorm(&k1, knw, nh, hd, eps));
            let (c4r, qrr) = flagship_local_prep_ring(&h1r, cw, &qn, &kn, &v1, &ks1, cr, pqr, kr, vr, sp + r, 1, dim, nh, hd, rcap);
            c4.data[r * dim..(r + 1) * dim].copy_from_slice(&c4r.data);
            qr.data[r * dim..(r + 1) * dim].copy_from_slice(&qrr.data);
            let rs = ((sp + r) % rcap) * dim;
            ke.data[(pcnt + r) * dim..(pcnt + r + 1) * dim].copy_from_slice(&kr.data[rs..rs + dim]);
            ve.data[(pcnt + r) * dim..(pcnt + r + 1) * dim].copy_from_slice(&vr.data[rs..rs + dim]);
        }
    }
    (c4, qr, ke, ve, gs)
}

#[allow(clippy::too_many_arguments)]
pub fn flagship_trunk_swa_single_ring(qkv: &Buf, qnw: &Buf, knw: &Buf, kr: &mut Buf, vr: &mut Buf, mp: usize, dim: usize, nh: usize, hd: usize, rcap: usize, eps: f32) -> Buf {
    #[cfg(feature = "cuda")]
    { let mut qr = Buf::uninit(dim); unsafe { ffi::galois_cuda_flagship_trunk_swa_single_ring_f32(qkv.as_ptr(), qnw.as_ptr(), knw.as_ptr(), qr.as_mut_ptr(), kr.as_mut_ptr(), vr.as_mut_ptr(), mp as i32, dim as i32, nh as i32, hd as i32, rcap as i32, eps); } qr }
    #[cfg(not(feature = "cuda"))]
    { flagship_trunk_swa_prefill_ring(qkv, qnw, knw, kr, vr, mp, 0, 1, dim, nh, hd, rcap, eps).0 }
}

#[allow(clippy::too_many_arguments)]
pub fn flagship_trunk_swa_prefill_ring(qkv: &Buf, qnw: &Buf, knw: &Buf, kr: &mut Buf, vr: &mut Buf, ms: usize, pcnt: usize, rows: usize, dim: usize, nh: usize, hd: usize, rcap: usize, eps: f32) -> (Buf, Buf, Buf) {
    let (mut qr, mut ke, mut ve) = (Buf::uninit(rows * dim), Buf::uninit((pcnt + rows) * dim), Buf::uninit((pcnt + rows) * dim));
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_flagship_trunk_swa_prefill_ring_f32(qkv.as_ptr(), qnw.as_ptr(), knw.as_ptr(), qr.as_mut_ptr(), ke.as_mut_ptr(), ve.as_mut_ptr(), kr.as_mut_ptr(), vr.as_mut_ptr(), ms as i32, pcnt as i32, rows as i32, dim as i32, nh as i32, hd as i32, rcap as i32, eps); }
    #[cfg(not(feature = "cuda"))]
    {
        for s in 0..pcnt {
            let so = ((ms - pcnt + s) % rcap) * dim;
            ke.data[s * dim..(s + 1) * dim].copy_from_slice(&kr.data[so..so + dim]);
            ve.data[s * dim..(s + 1) * dim].copy_from_slice(&vr.data[so..so + dim]);
        }
        let (qp, kp, vp) = super::qkv_split(qkv, rows, dim);
        let (qn, kn) = (super::rmsnorm(&qp, qnw, rows * nh, hd, eps), super::rmsnorm(&kp, knw, rows * nh, hd, eps));
        let (mut q1, mut k1, mut v1) = (Buf::uninit(dim), Buf::uninit(dim), Buf::uninit(dim));
        for r in 0..rows {
            q1.data.copy_from_slice(&qn.data[r * dim..(r + 1) * dim]);
            k1.data.copy_from_slice(&kn.data[r * dim..(r + 1) * dim]);
            v1.data.copy_from_slice(&vp.data[r * dim..(r + 1) * dim]);
            let qrr = flagship_trunk_ring_write(&q1, &k1, &v1, kr, vr, ms + r, dim, hd, rcap, true);
            qr.data[r * dim..(r + 1) * dim].copy_from_slice(&qrr.data);
            let rs = ((ms + r) % rcap) * dim;
            ke.data[(pcnt + r) * dim..(pcnt + r + 1) * dim].copy_from_slice(&kr.data[rs..rs + dim]);
            ve.data[(pcnt + r) * dim..(pcnt + r + 1) * dim].copy_from_slice(&vr.data[rs..rs + dim]);
        }
    }
    (qr, ke, ve)
}

#[allow(clippy::too_many_arguments)]
pub fn flagship_ring_kv_prefill_prep(ki: &Buf, vi: &Buf, kr: &mut Buf, vr: &mut Buf, ms: usize, pcnt: usize, rows: usize, dim: usize, rcap: usize) -> Option<(Buf, Buf)> {
    let mut ext = if pcnt > 0 { Some((Buf::uninit((pcnt + rows) * dim), Buf::uninit((pcnt + rows) * dim))) } else { None };
    #[cfg(feature = "cuda")]
    unsafe {
        let (kp, vp) = ext.as_mut().map(|(a, b)| (a.as_mut_ptr(), b.as_mut_ptr())).unwrap_or((std::ptr::null_mut(), std::ptr::null_mut()));
        ffi::galois_cuda_flagship_ring_kv_prefill_prep_f32(ki.as_ptr(), vi.as_ptr(), kp, vp, kr.as_mut_ptr(), vr.as_mut_ptr(), ms as i32, pcnt as i32, rows as i32, dim as i32, rcap as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        if let Some((ref mut ke, ref mut ve)) = ext {
            for s in 0..pcnt {
                let so = ((ms - pcnt + s) % rcap) * dim;
                ke.data[s * dim..(s + 1) * dim].copy_from_slice(&kr.data[so..so + dim]);
                ve.data[s * dim..(s + 1) * dim].copy_from_slice(&vr.data[so..so + dim]);
            }
            ke.data[pcnt * dim..(pcnt + rows) * dim].copy_from_slice(&ki.data[..rows * dim]);
            ve.data[pcnt * dim..(pcnt + rows) * dim].copy_from_slice(&vi.data[..rows * dim]);
        }
        for r in (rows - rows.min(rcap))..rows {
            let dst = ((ms + r) % rcap) * dim;
            kr.data[dst..dst + dim].copy_from_slice(&ki.data[r * dim..(r + 1) * dim]);
            vr.data[dst..dst + dim].copy_from_slice(&vi.data[r * dim..(r + 1) * dim]);
        }
    }
    ext
}

#[allow(clippy::too_many_arguments)]
pub fn flagship_ring_sdpa_gated(q: &Buf, kr: &Buf, vr: &Buf, gl: Option<&Buf>, sp: usize, rows: usize, nh: usize, hd: usize, win: usize, rcap: usize, need_lse: bool) -> (Buf, Option<Buf>) {
    #[cfg(feature = "cuda")]
    {
        let (mut out, mut lse) = (Buf::uninit(rows * nh * hd), if need_lse { Some(Buf::uninit(rows * nh)) } else { None });
        unsafe { ffi::galois_cuda_flagship_ring_sdpa_gated_f32(q.as_ptr(), kr.as_ptr(), vr.as_ptr(), gl.map(|g| g.as_ptr()).unwrap_or(std::ptr::null()), out.as_mut_ptr(), lse.as_mut().map(|b| b.as_mut_ptr()).unwrap_or(std::ptr::null_mut()), sp as i32, rows as i32, nh as i32, hd as i32, win as i32, rcap as i32); }
        (out, lse)
    }
    #[cfg(not(feature = "cuda"))]
    { let (o, l) = flagship_ring_sdpa(q, kr, vr, sp, rows, nh, hd, win, rcap, need_lse); (gl.map(|g| super::head_gate_fwd(&o, g, rows, nh, hd)).unwrap_or(o), l) }
}

#[allow(clippy::too_many_arguments)]
pub fn flagship_ring_sdpa_prefill(q: &Buf, ke: &Buf, ve: &Buf, gl: Option<&Buf>, pcnt: usize, rows: usize, nh: usize, hd: usize, win: usize, need_lse: bool) -> (Buf, Option<Buf>) {
    #[cfg(feature = "cuda")]
    {
        let (mut out, mut lse) = (Buf::uninit(rows * nh * hd), if need_lse { Some(Buf::uninit(rows * nh)) } else { None });
        unsafe { ffi::galois_cuda_flagship_ring_sdpa_prefill_f32(q.as_ptr(), ke.as_ptr(), ve.as_ptr(), gl.map(|g| g.as_ptr()).unwrap_or(std::ptr::null()), out.as_mut_ptr(), lse.as_mut().map(|b| b.as_mut_ptr()).unwrap_or(std::ptr::null_mut()), pcnt as i32, rows as i32, nh as i32, hd as i32, win as i32); }
        (out, lse)
    }
    #[cfg(not(feature = "cuda"))]
    { let (o, l) = flagship_ring_sdpa(q, ke, ve, pcnt, rows, nh, hd, win, pcnt + rows + 1, need_lse); (gl.map(|g| super::head_gate_fwd(&o, g, rows, nh, hd)).unwrap_or(o), l) }
}

#[allow(clippy::too_many_arguments)]
pub fn flagship_moe_unpack_norm(pm: &Buf, qnw: &Buf, knw: &Buf, rows: usize, dkv: usize, hkv: usize, hdkv: usize, dtpr: usize, htpr: usize, pstr: usize, eps: f32) -> (Buf, Buf, Buf, Buf, Buf, Buf, Buf, Buf, Buf, Buf) {
    let (mut qn, mut kn, mut vp) = (Buf::uninit(rows * dkv), Buf::uninit(rows * dkv), Buf::uninit(rows * dkv));
    let (mut br, mut gl, mut gg) = (Buf::uninit(rows * hkv), Buf::uninit(rows * hkv), Buf::uninit(rows * hkv));
    let (mut pt, mut gt, mut gv, mut zf) = (Buf::uninit(rows * 5 * dtpr), Buf::uninit(rows * 2 * htpr), Buf::uninit(rows * 2 * htpr), Buf::uninit(rows));
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_flagship_moe_unpack_norm_f32(pm.as_ptr(), qnw.as_ptr(), knw.as_ptr(), qn.as_mut_ptr(), kn.as_mut_ptr(), vp.as_mut_ptr(), br.as_mut_ptr(), gl.as_mut_ptr(), gg.as_mut_ptr(), pt.as_mut_ptr(), gt.as_mut_ptr(), gv.as_mut_ptr(), zf.as_mut_ptr(), rows as i32, dkv as i32, hkv as i32, hdkv as i32, dtpr as i32, htpr as i32, pstr as i32, eps); }
    #[cfg(not(feature = "cuda"))]
    {
        let (mut qr, mut kr) = (Buf::uninit(rows * dkv), Buf::uninit(rows * dkv));
        let (ov, ob, ogl, ogg, otm) = (2 * dkv, 3 * dkv, 3 * dkv + hkv, 3 * dkv + 2 * hkv, 3 * dkv + 3 * hkv);
        let (otg, otq, ozf) = (otm + 5 * dtpr, otm + 5 * dtpr + 2 * htpr, otm + 5 * dtpr + 4 * htpr);
        for r in 0..rows {
            let s = &pm.data[r * pstr..(r + 1) * pstr];
            qr.data[r * dkv..(r + 1) * dkv].copy_from_slice(&s[..dkv]);
            kr.data[r * dkv..(r + 1) * dkv].copy_from_slice(&s[dkv..ov]);
            vp.data[r * dkv..(r + 1) * dkv].copy_from_slice(&s[ov..ob]);
            br.data[r * hkv..(r + 1) * hkv].copy_from_slice(&s[ob..ogl]);
            gl.data[r * hkv..(r + 1) * hkv].copy_from_slice(&s[ogl..ogg]);
            gg.data[r * hkv..(r + 1) * hkv].copy_from_slice(&s[ogg..otm]);
            pt.data[r * 5 * dtpr..(r + 1) * 5 * dtpr].copy_from_slice(&s[otm..otg]);
            gt.data[r * 2 * htpr..(r + 1) * 2 * htpr].copy_from_slice(&s[otg..otq]);
            gv.data[r * 2 * htpr..(r + 1) * 2 * htpr].copy_from_slice(&s[otq..ozf]);
            zf.data[r] = s[ozf];
        }
        qn = super::rmsnorm(&qr, qnw, rows * hkv, hdkv, eps);
        kn = super::rmsnorm(&kr, knw, rows * hkv, hdkv, eps);
    }
    (qn, kn, vp, br, gl, gg, pt, gt, gv, zf)
}

#[allow(clippy::too_many_arguments)]
pub fn flagship_mes_bank_steps(
    qn: &Buf, kn: &Buf, vp: &Buf, br: &Buf, bk: &mut Buf, bv: &mut Buf, bk16: &mut Buf, bv16: &mut Buf,
    bm: &mut Buf, bu: &mut Buf, ud: &mut Buf, bp: &mut Buf, act: &mut Buf, pk: &mut Buf, pv: &mut Buf, pb: &mut Buf,
    ms: usize, ns: usize, hkv: usize, hdkv: usize, ckv: usize, cap: usize, tau: f32,
) -> (Buf, Buf) {
    let dkv = hkv * hdkv;
    let (mut olm, mut lse) = (Buf::uninit(ns * dkv), Buf::uninit(hkv * ns));
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_flagship_mes_bank_steps_f32(qn.as_ptr(), kn.as_ptr(), vp.as_ptr(), br.as_ptr(), bk.as_mut_ptr(), bv.as_mut_ptr(), bk16.as_mut_ptr(), bv16.as_mut_ptr(), bm.as_mut_ptr(), bu.as_mut_ptr(), ud.as_mut_ptr(), bp.as_mut_ptr() as *mut i32, act.as_mut_ptr() as *mut i32, pk.as_mut_ptr(), pv.as_mut_ptr(), pb.as_mut_ptr(), olm.as_mut_ptr(), lse.as_mut_ptr(), ms as i32, ns as i32, hkv as i32, hdkv as i32, ckv as i32, cap as i32, tau); }
    #[cfg(not(feature = "cuda"))]
    {
        let (mut q1, mut k1, mut v1, mut b1) = (Buf::uninit(dkv), Buf::uninit(dkv), Buf::uninit(dkv), Buf::uninit(hkv));
        for s in 0..ns {
            q1.copy_range_from(0, qn, s * dkv, dkv); k1.copy_range_from(0, kn, s * dkv, dkv);
            v1.copy_range_from(0, vp, s * dkv, dkv); b1.copy_range_from(0, br, s * hkv, hkv);
            let (o1, l1) = flagship_mes_bank_step(&q1, &k1, &v1, &b1, bk, bv, bk16, bv16, bm, bu, ud, bp, act, pk, pv, pb, ms + s, hkv, hdkv, ckv, cap, tau);
            olm.copy_range_from(s * dkv, &o1, 0, dkv);
            for h in 0..hkv { lse.data[h * ns + s] = l1.data[h]; }
        }
    }
    (olm, lse)
}

#[allow(clippy::too_many_arguments)]
pub fn flagship_qaks_tpr_steps(r1: &Buf, r2: &Buf, q1: &Buf, q2: &Buf, f: &Buf, gam: &Buf, bet: &Buf, gv: &Buf, pq1: &mut Buf, ts: &mut Buf, ms: usize, ns: usize, htpr: usize) -> Buf {
    let dtpr = htpr * 16;
    let mut yo = Buf::uninit(ns * dtpr);
    #[cfg(feature = "cuda")]
    unsafe { ffi::galois_cuda_flagship_qaks_tpr_steps_f32(r1.as_ptr(), r2.as_ptr(), q1.as_ptr(), q2.as_ptr(), f.as_ptr(), gam.as_ptr(), bet.as_ptr(), gv.as_ptr(), pq1.as_mut_ptr(), ts.as_mut_ptr(), yo.as_mut_ptr(), ms as i32, ns as i32, htpr as i32); }
    #[cfg(not(feature = "cuda"))]
    {
        let (mut a, mut b, mut c, mut d, mut e) = (Buf::uninit(dtpr), Buf::uninit(dtpr), Buf::uninit(dtpr), Buf::uninit(dtpr), Buf::uninit(dtpr));
        let (mut g1, mut b1, mut gv1) = (Buf::uninit(htpr), Buf::uninit(htpr), Buf::uninit(2 * htpr));
        for s in 0..ns {
            a.copy_range_from(0, r1, s * dtpr, dtpr); b.copy_range_from(0, r2, s * dtpr, dtpr);
            c.copy_range_from(0, q1, s * dtpr, dtpr); d.copy_range_from(0, q2, s * dtpr, dtpr);
            e.copy_range_from(0, f, s * dtpr, dtpr); g1.copy_range_from(0, gam, s * htpr, htpr);
            b1.copy_range_from(0, bet, s * htpr, htpr); gv1.copy_range_from(0, gv, s * 2 * htpr, 2 * htpr);
            let y1 = flagship_qaks_tpr_step(&a, &b, &c, &d, &e, &g1, &b1, &gv1, pq1, ts, ms + s, htpr);
            yo.copy_range_from(s * dtpr, &y1, 0, dtpr);
        }
    }
    yo
}

pub fn flagship_prefill_pool_segs(
    xe: &Buf, carry0: &Buf, seg_st: &[i32], seg_en: &[i32], n_segs: usize, dl: usize, use_carry0: bool,
) -> Buf {
    let mut out = Buf::uninit(n_segs * dl);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_flagship_prefill_pool_segs_f32(
            xe.as_ptr(), carry0.as_ptr(), seg_st.as_ptr(), seg_en.as_ptr(),
            out.as_mut_ptr(), n_segs as i32, dl as i32, use_carry0 as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    for seg in 0..n_segs {
        let base = seg * dl;
        if seg == 0 && use_carry0 {
            out.data[base..base + dl].copy_from_slice(&carry0.data[..dl]);
        } else {
            out.data[base..base + dl].fill(0.0);
        }
        let r0 = seg_st[seg] as usize;
        let r1 = seg_en[seg] as usize;
        for r in r0..r1 {
            for c in 0..dl {
                out.data[base + c] += xe.data[r * dl + c];
            }
        }
    }
    out
}

// =============================================================================
// 100% GPU-Resident Router-1 / Router-2 / Tiled Stage-0 / Device Gather-Scatter
// =============================================================================

#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
pub struct GpuRoute1Dev {
    pub m1_step: usize,
    pub uncapped_fires: usize,
    pub d_sel_idx: *const i32,
    pub d_p_sel: *const f32,
    pub d_pool_dst: *const i32,
    pub d_span_h0: *const i32,
    pub d_span_h1: *const i32,
    pub d_chunk_pos: *const i32,
    pub d_subslot_idx: *const i32,
    pub d_seq_offs: *const i32,
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
pub struct GpuRoute2Dev {
    pub m2_step: usize,
    pub uncapped_fires2: usize,
    pub tot_act1: usize,
    pub d_sel2_idx: *const i32,
    pub d_p2_sel: *const f32,
    pub d_pool2_dst: *const i32,
    pub d_span2_h0: *const i32,
    pub d_span2_h1: *const i32,
    pub d_chunk2_pos: *const i32,
    pub d_subslot2_idx: *const i32,
    pub d_seq2_offs: *const i32,
}

#[cfg(feature = "cuda")]
pub fn stage_tiles_begin(n_tiles: usize, tile_rows: usize, b_tile: usize) {
    unsafe {
        ffi::galois_cuda_stage_tiles_begin(n_tiles as i32, tile_rows as i32, b_tile as i32);
    }
}

#[cfg(feature = "cuda")]
pub fn stage_tile_tokens_reuse(
    tile_idx: usize,
    tokens: &[usize],
    targets: &[usize],
    vocab_valid: usize,
    tok_s: &mut Vec<i32>,
    tgt_s: &mut Vec<i32>,
) {
    tok_s.clear();
    tgt_s.clear();
    tok_s.reserve(tokens.len());
    tgt_s.reserve(targets.len());
    for (&tk, &tg) in tokens.iter().zip(targets.iter()) {
        tok_s.push(tk as i32);
        tgt_s.push(if tg < vocab_valid { tg as i32 } else { -1 });
    }
    unsafe {
        ffi::galois_cuda_stage_tile_tokens(
            tile_idx as i32,
            tok_s.as_ptr(),
            tgt_s.as_ptr(),
            tokens.len() as i32,
        );
    }
}

#[cfg(feature = "cuda")]
pub fn bind_staged_tile(tile_idx: usize, tile_rows: usize) {
    unsafe {
        ffi::galois_cuda_bind_staged_tile(tile_idx as i32, tile_rows as i32);
    }
}

#[cfg(feature = "cuda")]
pub fn gather_rows_dev(src: &Buf, d_idx: *const i32, idx_offset: usize, n_idx: usize, dim: usize) -> Buf {
    let mut dst = Buf::uninit(n_idx * dim);
    unsafe {
        ffi::galois_cuda_gather_rows_dev_f32(
            src.as_ptr(),
            d_idx.add(idx_offset),
            dst.as_mut_ptr(),
            n_idx as i32,
            dim as i32,
        );
    }
    dst
}

#[cfg(feature = "cuda")]
pub fn scatter_add_rows_dev(src: &Buf, d_idx: *const i32, idx_offset: usize, dst: &mut Buf, n_idx: usize, dim: usize) {
    unsafe {
        ffi::galois_cuda_scatter_add_rows_dev_f32(
            src.as_ptr(),
            d_idx.add(idx_offset),
            dst.as_mut_ptr(),
            n_idx as i32,
            dim as i32,
        );
    }
}

#[cfg(feature = "cuda")]
pub fn embed_lookup_dev(tbl: &Buf, d_idx: *const i32, idx_offset: usize, rows: usize, dim: usize, vocab: usize) -> Buf {
    let mut out = Buf::uninit(rows * dim);
    unsafe {
        ffi::galois_cuda_embed_fwd_dev_f32(
            tbl.as_ptr(),
            d_idx.add(idx_offset),
            out.as_mut_ptr(),
            rows as i32,
            dim as i32,
            vocab as i32,
        );
    }
    out
}

#[cfg(feature = "cuda")]
pub fn embed_bwd_dev(dout: &Buf, d_idx: *const i32, idx_offset: usize, dtbl: &mut Buf, rows: usize, dim: usize, vocab: usize) {
    unsafe {
        ffi::galois_cuda_embed_bwd_dev_f32(
            dout.as_ptr(),
            d_idx.add(idx_offset),
            dtbl.as_mut_ptr(),
            rows as i32,
            dim as i32,
            vocab as i32,
        );
    }
}

#[cfg(feature = "cuda")]
pub fn hnet_ema_fwd_dev(c_in: &Buf, d_p_sel: *const f32, d_seq_offs: *const i32, batch: usize, total_m: usize, dim: usize) -> Buf {
    let mut c_bar = Buf::uninit(total_m * dim);
    unsafe {
        ffi::galois_cuda_hnet_ema_fwd_dev_f32(
            c_in.as_ptr(),
            d_p_sel,
            d_seq_offs,
            c_bar.as_mut_ptr(),
            batch as i32,
            dim as i32,
        );
    }
    c_bar
}

#[cfg(feature = "cuda")]
pub fn hnet_ema_bwd_dev_nodp(d_p_sel: *const f32, d_seq_offs: *const i32, d_cbar: &Buf, batch: usize, total_m: usize, dim: usize) -> Buf {
    let mut dc_in = Buf::uninit(total_m * dim);
    unsafe {
        ffi::galois_cuda_hnet_ema_bwd_dev_nodp_f32(
            d_p_sel,
            d_seq_offs,
            d_cbar.as_ptr(),
            dc_in.as_mut_ptr(),
            batch as i32,
            dim as i32,
        );
    }
    dc_in
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn gpu_router1_tile_prep_and_scan(
    tile_idx: usize,
    h_aux: &Buf,
    w_aux: &Buf,
    w_r1: Option<&Buf>,
    d_mlp1_state: &Buf,
    b_tile: usize,
    seq_len: usize,
    dl: usize,
    span_slots: usize,
    h1_bits: f32,
    use_toll: bool,
) {
    unsafe {
        ffi::galois_cuda_gpu_router1_tile_prep_and_scan(
            tile_idx as i32,
            h_aux.as_ptr(),
            w_aux.as_ptr(),
            w_r1.map_or(core::ptr::null(), |b| b.as_ptr()),
            d_mlp1_state.as_ptr(),
            b_tile as i32,
            seq_len as i32,
            dl as i32,
            span_slots as i32,
            h1_bits,
            (use_toll && w_r1.is_some()) as i32,
        );
    }
}

#[cfg(feature = "cuda")]
pub fn gpu_router1_finalize(b_super: usize, seq_len: usize, align1: usize, dechunk_slots: usize) -> GpuRoute1Dev {
    let mut raw = ffi::CudaRoute1Layout {
        m1_step: 0,
        uncapped_fires: 0,
        d_sel_idx: core::ptr::null(),
        d_p_sel: core::ptr::null(),
        d_pool_dst: core::ptr::null(),
        d_span_h0: core::ptr::null(),
        d_span_h1: core::ptr::null(),
        d_chunk_pos: core::ptr::null(),
        d_subslot_idx: core::ptr::null(),
        d_seq_offs: core::ptr::null(),
    };
    unsafe {
        ffi::galois_cuda_gpu_router1_finalize(
            b_super as i32,
            seq_len as i32,
            align1 as i32,
            dechunk_slots as i32,
            &mut raw,
        );
    }
    GpuRoute1Dev {
        m1_step: raw.m1_step as usize,
        uncapped_fires: raw.uncapped_fires as usize,
        d_sel_idx: raw.d_sel_idx,
        d_p_sel: raw.d_p_sel,
        d_pool_dst: raw.d_pool_dst,
        d_span_h0: raw.d_span_h0,
        d_span_h1: raw.d_span_h1,
        d_chunk_pos: raw.d_chunk_pos,
        d_subslot_idx: raw.d_subslot_idx,
        d_seq_offs: raw.d_seq_offs,
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn gpu_router2_run(
    r2_proj8: Option<&Buf>,
    d_mlp2_state: Option<&Buf>,
    b_super: usize,
    m1_step: usize,
    align2: usize,
    dechunk2_slots: usize,
    span_slots: usize,
    h1_bits: f32,
    h2_bits: f32,
    use_toll: bool,
) -> GpuRoute2Dev {
    let mut raw = ffi::CudaRoute2Layout {
        m2_step: 0,
        uncapped_fires2: 0,
        tot_act1: 0,
        d_sel2_idx: core::ptr::null(),
        d_p2_sel: core::ptr::null(),
        d_pool2_dst: core::ptr::null(),
        d_span2_h0: core::ptr::null(),
        d_span2_h1: core::ptr::null(),
        d_chunk2_pos: core::ptr::null(),
        d_subslot2_idx: core::ptr::null(),
        d_seq2_offs: core::ptr::null(),
    };
    unsafe {
        ffi::galois_cuda_gpu_router2_run(
            r2_proj8.map_or(core::ptr::null(), |b| b.as_ptr()),
            d_mlp2_state.map_or(core::ptr::null(), |b| b.as_ptr()),
            b_super as i32,
            m1_step as i32,
            align2 as i32,
            dechunk2_slots as i32,
            span_slots as i32,
            h1_bits,
            h2_bits,
            (use_toll && r2_proj8.is_some() && d_mlp2_state.is_some()) as i32,
            &mut raw,
        );
    }
    GpuRoute2Dev {
        m2_step: raw.m2_step as usize,
        uncapped_fires2: raw.uncapped_fires2 as usize,
        tot_act1: raw.tot_act1 as usize,
        d_sel2_idx: raw.d_sel2_idx,
        d_p2_sel: raw.d_p2_sel,
        d_pool2_dst: raw.d_pool2_dst,
        d_span2_h0: raw.d_span2_h0,
        d_span2_h1: raw.d_span2_h1,
        d_chunk2_pos: raw.d_chunk2_pos,
        d_subslot2_idx: raw.d_subslot2_idx,
        d_seq2_offs: raw.d_seq2_offs,
    }
}

#[cfg(feature = "cuda")]
pub fn gpu_route_sup_reset(total_rows: usize) {
    unsafe {
        ffi::galois_cuda_gpu_route_sup_reset(total_rows as i32);
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn gpu_route1_sup_tile(
    tile_idx: usize,
    h_f: &Buf,
    lm_head: &Buf,
    h_aux: &Buf,
    g_w_route1: &mut Buf,
    d_mlp1_state: &Buf,
    n_tiles: usize,
    b_tile: usize,
    seq_len: usize,
    dl: usize,
    vocab_pad: usize,
    eff_l1: f32,
) {
    unsafe {
        ffi::galois_cuda_gpu_route1_sup_tile(
            tile_idx as i32,
            h_f.as_ptr(),
            lm_head.as_ptr(),
            h_aux.as_ptr(),
            g_w_route1.as_mut_ptr(),
            d_mlp1_state.as_ptr(),
            n_tiles as i32,
            b_tile as i32,
            seq_len as i32,
            dl as i32,
            vocab_pad as i32,
            eff_l1,
        );
    }
}

#[cfg(feature = "cuda")]
pub fn gpu_route1_adam_step(d_mlp1_state: &mut Buf, b_super: usize, seq_len: usize, step: usize) {
    unsafe {
        ffi::galois_cuda_gpu_route1_adam_step(
            d_mlp1_state.as_mut_ptr(),
            b_super as i32,
            seq_len as i32,
            step as i32,
        );
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn gpu_route2_sup_and_adam(
    r2_proj8: &Buf,
    hr2: &Buf,
    w_route2: &Buf,
    g_w_route2: &mut Buf,
    d_mlp2_state: &mut Buf,
    b_super: usize,
    m1_step: usize,
    total_rows: usize,
    dm: usize,
    eff_l2: f32,
    step: usize,
) -> Buf {
    let mut dhr2 = Buf::uninit(b_super * m1_step * dm);
    unsafe {
        ffi::galois_cuda_gpu_route2_sup_and_adam(
            r2_proj8.as_ptr(),
            hr2.as_ptr(),
            w_route2.as_ptr(),
            dhr2.as_mut_ptr(),
            g_w_route2.as_mut_ptr(),
            d_mlp2_state.as_mut_ptr(),
            b_super as i32,
            m1_step as i32,
            total_rows as i32,
            dm as i32,
            eff_l2,
            step as i32,
        );
    }
    dhr2
}
