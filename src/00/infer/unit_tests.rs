#[allow(unused_imports)]
use super::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bf16_roundtrip() {
        for &v in &[0.0f32, 1.0, -1.0, std::f32::consts::PI, -0.001234, 42.5] {
            let b = f32_to_bf16_bits(v);
            let r = bf16_bits_to_f32(b);
            let rel = (v - r).abs() / v.abs().max(1e-6);
            assert!(
                rel < 0.01,
                "bf16 roundtrip err too large for {}: got {}",
                v,
                r
            );
        }
    }

    #[test]
    fn test_quantize_per_row_i8() {
        let w = vec![0.0, 0.5, -1.0, 0.25, 10.0, -5.0, 2.5, 0.0];
        let (q, scales) = quantize_per_row_i8(&w, 2, 4);
        assert_eq!(q[2], -127);
        assert_eq!(q[4], 127);
        for r in 0..2 {
            for c in 0..4 {
                let recon = (q[r * 4 + c] as f32) * scales[r];
                let err = (recon - w[r * 4 + c]).abs();
                assert!(err <= scales[r] * 0.51, "row {} col {} err {}", r, c, err);
            }
        }
    }

    #[test]
    fn test_quantize_group64_i4() {
        let mut w = vec![0.0f32; 128];
        for i in 0..64 {
            w[i] = ((i as f32) - 32.0) / 32.0;
        }
        for i in 0..64 {
            w[64 + i] = ((i as f32) - 32.0) * 0.1;
        }
        let (packed, scales) = quantize_group64_i4(&w, 1, 128);
        assert_eq!(packed.len(), 64);
        assert_eq!(scales.len(), 2);
        for g in 0..2 {
            for i in 0..32 {
                let b = packed[g * 32 + i];
                let q0 = (b & 0x0f) as i32 - 8;
                let q1 = ((b >> 4) & 0x0f) as i32 - 8;
                let r0 = (q0 as f32) * scales[g];
                let r1 = (q1 as f32) * scales[g];
                assert!((r0 - w[g * 64 + 2 * i]).abs() <= scales[g] * 0.51);
                assert!((r1 - w[g * 64 + 2 * i + 1]).abs() <= scales[g] * 0.51);
            }
        }
    }
}
