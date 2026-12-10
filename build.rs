use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=kernels/galois_kernels.cu");
    println!("cargo:rerun-if-changed=kernels/infer_kernels.cu");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");

    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let obj_path = out_dir.join("galois_kernels.o");
    let infer_obj_path = out_dir.join("infer_kernels.o");
    let lib_path = out_dir.join("libgalois_cuda.a");

    let cuda_arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "native".to_string());
    let arch_flag = format!("-arch={}", cuda_arch);

    let nvcc = env::var("CUDA_PATH")
        .map(|p| format!("{}/bin/nvcc", p))
        .unwrap_or_else(|_| "nvcc".to_string());

    let status = Command::new(&nvcc)
        .args([
            "-O3",
            "--use_fast_math",
            &arch_flag,
            "-Xcompiler",
            "-fPIC",
            "-c",
            "kernels/galois_kernels.cu",
            "-o",
            obj_path.to_str().unwrap(),
        ])
        .status()
        .expect("Failed to invoke nvcc. Ensure CUDA toolkit is installed or set CUDA_PATH.");
    assert!(status.success(), "nvcc failed to compile kernels/galois_kernels.cu");

    let infer_status = Command::new(&nvcc)
        .args([
            "-O3",
            "--use_fast_math",
            &arch_flag,
            "-Xcompiler",
            "-fPIC",
            "-c",
            "kernels/infer_kernels.cu",
            "-o",
            infer_obj_path.to_str().unwrap(),
        ])
        .status()
        .expect("Failed to invoke nvcc for infer_kernels.cu");
    assert!(infer_status.success(), "nvcc failed to compile kernels/infer_kernels.cu");

    let ar_status = Command::new("ar")
        .args(["rcs", lib_path.to_str().unwrap(), obj_path.to_str().unwrap(), infer_obj_path.to_str().unwrap()])
        .status()
        .expect("Failed to invoke ar");
    assert!(ar_status.success(), "ar failed to archive libgalois_cuda.a");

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
