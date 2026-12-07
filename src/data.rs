//! Zero-copy / streaming u16 token shard loader for Chinchilla-scale pretraining.
//! Format: raw little-endian u16 token IDs (GPT-2 BPE vocab 50,257 fits in u16;
//! 2.44B tokens = 4.88 GB on disk).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub struct TokenShard {
    file: File,
    pub num_tokens: u64,
    is_u8: bool,
}

impl TokenShard {
    pub fn open<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let len_bytes = file.metadata()?.len();
        assert!(len_bytes % 2 == 0, "u16 token shard size must be even");
        Ok(Self {
            file,
            num_tokens: len_bytes / 2,
            is_u8: false,
        })
    }

    pub fn open_u8<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let len_bytes = file.metadata()?.len();
        Ok(Self {
            file,
            num_tokens: len_bytes,
            is_u8: true,
        })
    }

    /// Reads `seq_len + 1` tokens starting at `start_tok`, returning `(inputs, targets)`.
    pub fn read_window(&mut self, start_tok: u64, seq_len: usize) -> std::io::Result<(Vec<usize>, Vec<usize>)> {
        let n = seq_len + 1;
        assert!(start_tok + (n as u64) <= self.num_tokens, "TokenShard read out of bounds");
        if self.is_u8 {
            self.file.seek(SeekFrom::Start(start_tok))?;
            let mut raw = vec![0u8; n];
            self.file.read_exact(&mut raw)?;
            let x: Vec<usize> = raw[..seq_len].iter().map(|&b| b as usize).collect();
            let y: Vec<usize> = raw[1..seq_len + 1].iter().map(|&b| b as usize).collect();
            return Ok((x, y));
        }
        self.file.seek(SeekFrom::Start(start_tok * 2))?;
        let mut raw = vec![0u8; n * 2];
        self.file.read_exact(&mut raw)?;
        let mut ids = Vec::with_capacity(n);
        for chunk in raw.chunks_exact(2) {
            ids.push(u16::from_le_bytes([chunk[0], chunk[1]]) as usize);
        }
        let x = ids[..seq_len].to_vec();
        let y = ids[1..seq_len + 1].to_vec();
        Ok((x, y))
    }
}
