use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

const PUBLIC_CUDA_SOURCES: &[&str] = &[
    // Galois-00 Foundation & Papers I–III
    "kernels/00/common.cu",
    "kernels/00/core_ops.cu",
    "kernels/00/flash_attn.cu",
    "kernels/00/gdn_dsca.cu",
    "kernels/00/experimental_ops.cu",
    "kernels/00/kv_merge.cu",
    "kernels/00/mes_kv.cu",
    "kernels/00/tpr_qaks.cu",
    "kernels/00/deltastream_v11.cu",
    "kernels/00/galois_00_stream.cu",
    "kernels/00/galois_00_train.cu",
    "kernels/00/infer_kernels.cu",
    "kernels/00/spin_rope.cu",
    "kernels/00/spin_baselines.cu",
    // Galois-01 Waterfall Swarm & Primitives
    "kernels/01/waterfall_primitives.cu",
    "kernels/01/waterfall_swarm.cu",
    // Galois-02 Public Engine (`src/02/galois_02`), RC-Muon (Paper IV) & Constant-Memory LFM3 (`galois lfm`)
    "kernels/02/rc_muon_fast.cu",
    "kernels/02/lfm_kernels.cu",
    "kernels/02/galois_02.cu",
    // Galois-03 Public Engine (`src/03/`: GOPA, Bi-UICE, ZBT, ARL, Galois-03, Galois-03a)
    "kernels/03/gopa.cu",
    "kernels/03/bi_uice.cu",
    "kernels/03/zbt.cu",
    "kernels/03/arl.cu",
    // Galois-04 Frozen Generation (`src/04/galois_04`: 2-Stage ICENet, Whiteboard/GOPA, MES-MoE/ZBT/ARL, De-ICE)
    "kernels/04/galois_04.cu",
    "kernels/04/g04_ice_deice.cu",
    "kernels/04/g04_whiteboard_gopa.cu",
    "kernels/04/g04_moe_zbt_arl.cu",
];

// Local-only `next/` CUDA sources (excluded from public Git commits; compiled when present locally).
const NEXT_CUDA_SOURCES: &[&str] = &[
    "kernels/next/mes_retrofit.cu",
    "kernels/next/galois_05.cu",
    "src/next/galois_04a/kernels/g04a_rnnt_dp.cu",
];

fn mtime(p: &Path) -> Option<SystemTime> {
    fs::metadata(p).ok()?.modified().ok()
}

fn collect_headers(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_headers(&p, out);
        } else if p.extension().and_then(|e| e.to_str()) == Some("cuh") {
            out.push(p);
        }
    }
}

fn sanitize_obj_name(src: &str) -> String {
    let rel = src.strip_prefix("kernels/").unwrap_or(src);
    let without_ext = rel.strip_suffix(".cu").unwrap_or(rel);
    format!("{}.o", without_ext.replace(['/', '\\'], "_"))
}

fn needs_rebuild(
    src: &Path,
    obj: &Path,
    max_header_mtime: Option<SystemTime>,
    arch_changed: bool,
) -> bool {
    if arch_changed {
        return true;
    }
    let Some(obj_t) = mtime(obj) else {
        return true;
    };
    if let Some(src_t) = mtime(src) {
        if src_t > obj_t {
            return true;
        }
    }
    if let Some(hdr_t) = max_header_mtime {
        if hdr_t > obj_t {
            return true;
        }
    }
    false
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(galois_has_next)");
    println!("cargo:rerun-if-changed=src/next/mod.rs");
    println!("cargo:rerun-if-env-changed=GALOIS_SKIP_NEXT");
    let skip_next = env::var("GALOIS_SKIP_NEXT")
        .map(|v| v == "1")
        .unwrap_or(false);
    let has_next = !skip_next && Path::new("src/next/mod.rs").exists();
    if has_next {
        println!("cargo:rustc-cfg=galois_has_next");
    }

    let mut active_cuda_sources: Vec<&'static str> = PUBLIC_CUDA_SOURCES.to_vec();
    if has_next {
        for &src in NEXT_CUDA_SOURCES {
            println!("cargo:rerun-if-changed={}", src);
            if Path::new(src).exists() {
                active_cuda_sources.push(src);
            }
        }
    }

    let mut headers = Vec::new();
    collect_headers(Path::new("kernels"), &mut headers);
    headers.sort();
    for hdr in &headers {
        println!("cargo:rerun-if-changed={}", hdr.display());
    }
    for &src in PUBLIC_CUDA_SOURCES {
        println!("cargo:rerun-if-changed={}", src);
    }
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");

    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let lib_path = out_dir.join("libgalois_cuda.a");

    let cuda_arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "native".to_string());
    let arch_flag = format!("-arch={}", cuda_arch);

    let arch_stamp = out_dir.join(".cuda_arch");
    let prev_arch = fs::read_to_string(&arch_stamp).unwrap_or_default();
    let arch_changed = prev_arch != cuda_arch;
    if arch_changed {
        let _ = fs::write(&arch_stamp, &cuda_arch);
    }

    let srcs_stamp = out_dir.join(".cuda_sources");
    let cur_srcs_list = active_cuda_sources.join("\n");
    let prev_srcs_list = fs::read_to_string(&srcs_stamp).unwrap_or_default();
    let srcs_changed = prev_srcs_list != cur_srcs_list;
    if srcs_changed {
        let _ = fs::write(&srcs_stamp, &cur_srcs_list);
    }

    let nvcc = env::var("CUDA_PATH")
        .map(|p| format!("{}/bin/nvcc", p))
        .unwrap_or_else(|_| "nvcc".to_string());

    let max_header_mtime = headers.iter().filter_map(|p| mtime(p)).max();

    let obj_paths: Vec<PathBuf> = active_cuda_sources
        .iter()
        .map(|src| out_dir.join(sanitize_obj_name(src)))
        .collect();

    let mut any_rebuilt = srcs_changed;
    let to_compile: Vec<(&str, &PathBuf)> = active_cuda_sources
        .iter()
        .zip(obj_paths.iter())
        .filter(|(src, obj)| needs_rebuild(Path::new(src), obj, max_header_mtime, arch_changed))
        .map(|(src, obj)| (*src, obj))
        .collect();

    if !to_compile.is_empty() {
        any_rebuilt = true;
        std::thread::scope(|s| {
            let handles: Vec<_> = to_compile
                .iter()
                .map(|(src, obj)| {
                    let nvcc = &nvcc;
                    let arch_flag = &arch_flag;
                    s.spawn(move || {
                        let status = Command::new(nvcc)
                            .args([
                                "-O3",
                                "--use_fast_math",
                                arch_flag,
                                "-Ikernels",
                                "-Xcompiler",
                                "-fPIC",
                                "-c",
                                src,
                                "-o",
                                obj.to_str().unwrap(),
                            ])
                            .status()
                            .unwrap_or_else(|e| panic!("Failed to invoke nvcc for {}: {}", src, e));
                        assert!(status.success(), "nvcc failed to compile {}", src);
                    })
                })
                .collect();
            for h in handles {
                h.join().expect("nvcc compilation thread panicked");
            }
        });
    }

    if any_rebuilt || !lib_path.exists() {
        let _ = fs::remove_file(&lib_path);
        let mut ar_cmd = Command::new("ar");
        ar_cmd.arg("rcs").arg(&lib_path);
        for obj in &obj_paths {
            ar_cmd.arg(obj);
        }
        let ar_status = ar_cmd.status().expect("Failed to invoke ar");
        assert!(ar_status.success(), "ar failed to archive libgalois_cuda.a");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=galois_cuda");

    if let Ok(cuda_path) = env::var("CUDA_PATH") {
        println!("cargo:rustc-link-search=native={}/lib64", cuda_path);
        println!("cargo:rustc-link-search=native={}/lib", cuda_path);
    }
    for dir in [
        "/usr/local/cuda/lib64",
        "/usr/lib/wsl/lib",
        "/run/opengl-driver/lib",
    ] {
        if PathBuf::from(dir).exists() {
            println!("cargo:rustc-link-search=native={}", dir);
        }
    }
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=cublas");
    println!("cargo:rustc-link-lib=stdc++");
}
