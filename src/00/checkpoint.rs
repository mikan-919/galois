//! Atomic binary checkpoint (.ckpt) saver/loader for full model + AdamW optimizer state.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::backend::Buf;

const MAGIC: &[u8; 8] = b"GALOIS02";

pub fn save_checkpoint<P: AsRef<Path>>(
    path: P,
    step: usize,
    rng_state: u64,
    tensors: &[&Buf],
) -> std::io::Result<()> {
    let path = path.as_ref();
    let tmp_path = path.with_extension("ckpt.tmp");
    {
        let file = File::create(&tmp_path)?;
        let mut f = BufWriter::with_capacity(8 * 1024 * 1024, file);
        f.write_all(MAGIC)?;
        f.write_all(&(step as u64).to_le_bytes())?;
        f.write_all(&rng_state.to_le_bytes())?;
        f.write_all(&(tensors.len() as u32).to_le_bytes())?;
        for t in tensors {
            let host = t.to_vec();
            f.write_all(&(host.len() as u64).to_le_bytes())?;
            let bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(host.as_ptr() as *const u8, host.len() * 4) };
            f.write_all(bytes)?;
        }
        f.flush()?;
    }
    fs::rename(&tmp_path, path)?;
    Ok(())
}

pub fn load_checkpoint<P: AsRef<Path>>(
    path: P,
    tensors: &mut [&mut Buf],
) -> std::io::Result<(usize, u64)> {
    let file = File::open(path)?;
    let mut f = BufReader::with_capacity(8 * 1024 * 1024, file);
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    assert_eq!(&magic, MAGIC, "Invalid .ckpt magic header");

    let mut u64_b = [0u8; 8];
    f.read_exact(&mut u64_b)?;
    let step = u64::from_le_bytes(u64_b) as usize;
    f.read_exact(&mut u64_b)?;
    let rng_state = u64::from_le_bytes(u64_b);

    let mut cnt_b = [0u8; 4];
    f.read_exact(&mut cnt_b)?;
    let cnt = u32::from_le_bytes(cnt_b) as usize;
    assert_eq!(
        cnt,
        tensors.len(),
        "Tensor count mismatch in checkpoint ({} vs {})",
        cnt,
        tensors.len()
    );

    for t in tensors.iter_mut() {
        f.read_exact(&mut u64_b)?;
        let len = u64::from_le_bytes(u64_b) as usize;
        assert_eq!(
            len,
            t.len(),
            "Tensor length mismatch in checkpoint ({} vs {})",
            len,
            t.len()
        );
        let mut floats = vec![0.0f32; len];
        let raw: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(floats.as_mut_ptr() as *mut u8, len * 4) };
        f.read_exact(raw)?;
        **t = Buf::from_slice(&floats);
    }
    Ok((step, rng_state))
}
