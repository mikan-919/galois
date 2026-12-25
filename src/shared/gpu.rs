//! Zero-dependency GPU hardware telemetry via `nvidia-smi`.

use std::process::Command;

#[derive(Clone, Debug, Default)]
pub struct GpuHwStats {
    pub name: String,
    pub mem_used_mib: u64,
    pub mem_total_mib: u64,
    pub util_pct: u64,
    pub temp_c: u64,
    pub power_w: f64,
}

/// Poll live GPU utilization, VRAM, temperature, and power draw from `nvidia-smi`.
/// Returns a safe fallback (`"CUDA GPU"`, zeroed metrics) if `nvidia-smi` is unavailable.
pub fn query_nvidia_smi() -> GpuHwStats {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ])
        .output();
    let Ok(o) = out else {
        return GpuHwStats {
            name: "CUDA GPU".to_string(),
            ..Default::default()
        };
    };
    let line = String::from_utf8_lossy(&o.stdout);
    let first = line.lines().next().unwrap_or("");
    let parts: Vec<&str> = first.split(',').map(|s| s.trim()).collect();
    if parts.len() < 6 {
        return GpuHwStats {
            name: "CUDA GPU".to_string(),
            ..Default::default()
        };
    }
    GpuHwStats {
        name: parts[0].to_string(),
        mem_used_mib: parts[1].parse().unwrap_or(0),
        mem_total_mib: parts[2].parse().unwrap_or(0),
        util_pct: parts[3].parse().unwrap_or(0),
        temp_c: parts[4].parse().unwrap_or(0),
        power_w: parts[5].parse().unwrap_or(0.0),
    }
}
