use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

const CUDA_SOURCES: &[&str] = &[
    "kernels/common.cu",
    "kernels/core_ops.cu",
    "kernels/flash_attn.cu",
    "kernels/gdn_dsca.cu",
    "kernels/experimental_ops.cu",
    "kernels/kv_merge.cu",
    "kernels/mes_kv.cu",
    "kernels/infer_kernels.cu",
    "kernels/gga.cu",
    "kernels/arch_arena.cu",
    "kernels/hnet_v10.cu",
    "kernels/deltastream_v11.cu",
    "kernels/flagship_stream.cu",
    "kernels/flagship_train_fast.cu",
    "kernels/spin_rope.cu",
];

fn mtime(p: &Path) -> Option<SystemTime> {
    fs::metadata(p).ok()?.modified().ok()
}

fn needs_rebuild(src: &Path, obj: &Path, header_mtime: Option<SystemTime>, arch_changed: bool) -> bool {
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
    if let Some(hdr_t) = header_mtime {
        if hdr_t > obj_t {
            return true;
        }
    }
    false
}

fn main() {
    println!("cargo:rerun-if-changed=kernels/common.cuh");
    for src in CUDA_SOURCES {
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

    let nvcc = env::var("CUDA_PATH")
        .map(|p| format!("{}/bin/nvcc", p))
        .unwrap_or_else(|_| "nvcc".to_string());

    let header_mtime = mtime(Path::new("kernels/common.cuh"));

    let obj_paths: Vec<PathBuf> = CUDA_SOURCES
        .iter()
        .map(|src| {
            let stem = Path::new(src).file_stem().unwrap().to_str().unwrap();
            out_dir.join(format!("{}.o", stem))
        })
        .collect();

    // Compile dirty translation units in parallel using std::thread::scope
    let mut any_rebuilt = false;
    let to_compile: Vec<(&str, &PathBuf)> = CUDA_SOURCES
        .iter()
        .zip(obj_paths.iter())
        .filter(|(src, obj)| needs_rebuild(Path::new(src), obj, header_mtime, arch_changed))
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
        // Remove stale archive first so removed .cu translation units don't linger inside libgalois_cuda.a
        let _ = std::fs::remove_file(&lib_path);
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

    // Standard CUDA & NixOS/WSL2 library search paths
    if let Ok(cuda_path) = env::var("CUDA_PATH") {
        println!("cargo:rustc-link-search=native={}/lib64", cuda_path);
        println!("cargo:rustc-link-search=native={}/lib", cuda_path);
    }
    for dir in ["/usr/local/cuda/lib64", "/usr/lib/wsl/lib", "/run/opengl-driver/lib"] {
        if PathBuf::from(dir).exists() {
            println!("cargo:rustc-link-search=native={}", dir);
        }
    }
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=cublas");
    println!("cargo:rustc-link-lib=stdc++");
}
