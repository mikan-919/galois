//! Atomic Binary Checkpointing (`GAL04CK1`, `.g04.ckpt`) for Galois-04 Models & V-Free RC-Muon State.

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::backend::Buf;

use super::engine::{Galois04Engine, ParamOptimSlot};
use super::types::ParamGradRef;

pub const G04_CKPT_MAGIC: &[u8; 8] = b"GAL04CK3";
pub const G04_CKPT_VERSION: u32 = 3;

#[derive(Clone, Debug)]
pub struct G04CkptMeta {
    pub preset: String,
    pub step: usize,
    pub bytes_seen: u64,
    pub best_val_bpb: f32,
}

fn write_u32(w: &mut impl Write, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_u64(w: &mut impl Write, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_f32(w: &mut impl Write, v: f32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32(r: &mut impl Read) -> io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn write_buf_f32(w: &mut impl Write, buf: &Buf) -> io::Result<()> {
    let vec = buf.to_vec();
    write_u64(w, vec.len() as u64)?;
    let byte_slice =
        unsafe { std::slice::from_raw_parts(vec.as_ptr() as *const u8, vec.len() * 4) };
    w.write_all(byte_slice)
}

fn read_buf_f32(r: &mut impl Read, expected_len: usize) -> io::Result<Buf> {
    let len = read_u64(r)? as usize;
    if len != expected_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("G04 checkpoint tensor length mismatch: file={len}, expected={expected_len}"),
        ));
    }
    let mut vec = vec![0.0f32; len];
    let byte_slice =
        unsafe { std::slice::from_raw_parts_mut(vec.as_mut_ptr() as *mut u8, len * 4) };
    r.read_exact(byte_slice)?;
    Ok(Buf::from_slice(&vec))
}

/// Saves complete `Galois04Engine` weights, `8 B/param` V-Free RC-Muon BF16 momentum, AdamW states,
/// MoE `dynamic_bias`, and `ZBT` `null(P^T)` state atomically via `<path>.tmp` rename.
pub fn save_g04_checkpoint(
    path: &Path,
    eng: &mut Galois04Engine,
    meta: &G04CkptMeta,
) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = path.with_extension("g04.ckpt.tmp");
    {
        let f = File::create(&tmp_path)?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, f);

        w.write_all(G04_CKPT_MAGIC)?;
        write_u32(&mut w, G04_CKPT_VERSION)?;
        let p_bytes = meta.preset.as_bytes();
        write_u32(&mut w, p_bytes.len() as u32)?;
        w.write_all(p_bytes)?;
        write_u64(&mut w, meta.step as u64)?;
        write_u64(&mut w, meta.bytes_seen)?;
        write_f32(&mut w, meta.best_val_bpb)?;

        let Galois04Engine {
            ice,
            blocks,
            stage3,
            de_ice,
            optim_slots,
            ..
        } = eng;

        // 1. All learnable parameter tensors + optimizer slots
        let mut params: Vec<ParamGradRef<'_>> = Vec::with_capacity(optim_slots.len());
        ice.collect_params(&mut params);
        for blk in blocks.iter_mut() {
            blk.collect_params(&mut params);
        }
        stage3.collect_params(&mut params);
        de_ice.collect_params(&mut params);

        write_u32(&mut w, params.len() as u32)?;
        for (p, slot) in params.iter().zip(optim_slots.iter()) {
            write_buf_f32(&mut w, p.w)?;
            match slot {
                ParamOptimSlot::VFreeRcMuon(muon) => {
                    write_u32(&mut w, 1)?;
                    write_buf_f32(&mut w, &muon.mom_bf16_packed)?;
                }
                ParamOptimSlot::VectorAdamW { m, v } => {
                    write_u32(&mut w, 2)?;
                    write_buf_f32(&mut w, m)?;
                    write_buf_f32(&mut w, v)?;
                }
            }
        }

        // 2. Per-block Single-Router Aux-Loss-Free `dynamic_bias`
        write_u32(&mut w, blocks.len() as u32)?;
        for blk in blocks.iter() {
            write_buf_f32(&mut w, &blk.stage2.dynamic_bias)?;
        }

        // 3. Stage 3 Sparse-Slot ZBT `p_basis` & `slot_vals_perp` + ICENet-Toll `toll_bias` + ARL `arl_bias`
        write_u64(&mut w, stage3.plastic_write_count as u64)?;
        write_buf_f32(&mut w, &stage3.p_basis)?;
        write_buf_f32(&mut w, &stage3.slot_vals_perp)?;
        write_f32(&mut w, ice.toll_bias)?;
        write_f32(&mut w, stage3.arl_bias)?;

        w.flush()?;
    }
    fs::rename(&tmp_path, path)?;
    Ok(())
}

/// Restores `Galois04Engine` weights, optimizer momentum, MoE biases, and ZBT slots from `.g04.ckpt`.
pub fn load_g04_checkpoint(path: &Path, eng: &mut Galois04Engine) -> io::Result<G04CkptMeta> {
    let f = File::open(path)?;
    let mut r = BufReader::with_capacity(4 * 1024 * 1024, f);

    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != G04_CKPT_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid G04 checkpoint magic (expected GAL04CK3)",
        ));
    }
    let ver = read_u32(&mut r)?;
    if ver != G04_CKPT_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Unsupported G04 checkpoint version {ver}"),
        ));
    }

    let p_len = read_u32(&mut r)? as usize;
    let mut p_buf = vec![0u8; p_len];
    r.read_exact(&mut p_buf)?;
    let preset = String::from_utf8_lossy(&p_buf).to_string();
    if preset != eng.cfg.preset {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Checkpoint preset '{}' does not match engine preset '{}'",
                preset, eng.cfg.preset
            ),
        ));
    }

    let step = read_u64(&mut r)? as usize;
    let bytes_seen = read_u64(&mut r)?;
    let best_val_bpb = read_f32(&mut r)?;
    eng.step_count = step;

    let Galois04Engine {
        ice,
        blocks,
        stage3,
        de_ice,
        optim_slots,
        ..
    } = eng;

    let mut params: Vec<ParamGradRef<'_>> = Vec::with_capacity(optim_slots.len());
    ice.collect_params(&mut params);
    for blk in blocks.iter_mut() {
        blk.collect_params(&mut params);
    }
    stage3.collect_params(&mut params);
    de_ice.collect_params(&mut params);

    let n_tensors = read_u32(&mut r)? as usize;
    if n_tensors != params.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Checkpoint tensor count {n_tensors} != engine tensor count {}",
                params.len()
            ),
        ));
    }

    for (p, slot) in params.iter_mut().zip(optim_slots.iter_mut()) {
        *p.w = read_buf_f32(&mut r, p.w.len())?;
        let tag = read_u32(&mut r)?;
        match (tag, slot) {
            (1, ParamOptimSlot::VFreeRcMuon(muon)) => {
                muon.mom_bf16_packed = read_buf_f32(&mut r, muon.mom_bf16_packed.len())?;
            }
            (2, ParamOptimSlot::VectorAdamW { m, v }) => {
                *m = read_buf_f32(&mut r, m.len())?;
                *v = read_buf_f32(&mut r, v.len())?;
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Optimizer slot kind mismatch in G04 checkpoint",
                ));
            }
        }
    }

    let n_blks = read_u32(&mut r)? as usize;
    if n_blks != blocks.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Trunk block count mismatch in G04 checkpoint",
        ));
    }
    for blk in blocks.iter_mut() {
        let len = blk.stage2.dynamic_bias.len();
        blk.stage2.dynamic_bias = read_buf_f32(&mut r, len)?;
    }

    stage3.plastic_write_count = read_u64(&mut r)? as usize;
    let p_len_b = stage3.p_basis.len();
    stage3.p_basis = read_buf_f32(&mut r, p_len_b)?;
    let s_len_b = stage3.slot_vals_perp.len();
    stage3.slot_vals_perp = read_buf_f32(&mut r, s_len_b)?;
    ice.toll_bias = read_f32(&mut r)?;
    if let Ok(arl_b) = read_f32(&mut r) {
        if arl_b.is_finite() {
            stage3.arl_bias = arl_b.clamp(-2.5, 2.5);
        }
    }

    // Ensure any cached BF16 weight views in common.cu are cleared after loading fresh weights
    crate::backend::clear_pool();

    Ok(G04CkptMeta {
        preset,
        step,
        bytes_seen,
        best_val_bpb,
    })
}
