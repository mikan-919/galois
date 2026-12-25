use super::buf::Buf;

/// Deterministic xorshift64* PRNG for reproducible weight initialization (zero external crates).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E3779B97F4A7C15))
    }

    pub fn state(&self) -> u64 {
        self.0
    }

    pub fn from_state(state: u64) -> Self {
        Self(state)
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    pub fn uniform_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    pub fn normal_buf(&mut self, len: usize, std: f32) -> Buf {
        let mut v = Vec::with_capacity(len);
        while v.len() < len {
            let u1 = self.uniform_f32().max(1e-7);
            let u2 = self.uniform_f32();
            let r = (-2.0 * u1.ln()).sqrt() * std;
            let theta = 2.0 * std::f32::consts::PI * u2;
            v.push(r * theta.cos());
            if v.len() < len {
                v.push(r * theta.sin());
            }
        }
        Buf::from_slice(&v)
    }
}
