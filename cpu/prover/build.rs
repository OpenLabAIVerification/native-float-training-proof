//! Compiles the device-side small-alphabet expansion kernel
//! (cuda/expand.cu) when the `cuda` feature is on. Runs nvcc, so like the
//! ICICLE deps this only builds on a machine with the CUDA toolkit (the
//! GPU VM); default local builds skip it entirely.

// The architecture-flag logic lives in the LIBRARY so its tests actually run:
// a build script's own `#[cfg(test)]` block is never executed by cargo, and
// "a test that only exists on the CUDA path is not a test" is a rule this
// project has paid for. `include!` is how a build script shares code with the
// crate it builds. See `src/nvcc_arch.rs` for the defect being encoded.
include!("src/nvcc_arch.rs");

fn main() {
    println!("cargo:rerun-if-changed=src/nvcc_arch.rs");
    println!("cargo:rerun-if-changed=cuda/expand.cu");
    println!("cargo:rerun-if-changed=cuda/keccak_merkle.cu");
    println!("cargo:rerun-if-changed=cuda/sha256_batched.cu");
    println!("cargo:rerun-if-changed=cuda/goldilocks_ntt.cu");
    println!("cargo:rerun-if-changed=cuda/gl2_restrict.cu");
    println!("cargo:rerun-if-changed=cuda/gl2_sumcheck.cu");
    println!("cargo:rerun-if-changed=cuda/gl2_sumcheck3.cu");
    println!("cargo:rerun-if-changed=cuda/gl2_native_sumcheck_verify.cu");
    println!("cargo:rerun-if-changed=cuda/gl2_native_sumcheck.cu");
    println!("cargo:rerun-if-changed=cuda/gl2_ftree_layer.cu");
    println!("cargo:rerun-if-changed=cuda/gl2_ext_ops.cu");
    println!("cargo:rerun-if-changed=cuda/ozaki_int8_gemm.cu");
    println!("cargo:rerun-if-changed=cuda/cast_quantize.cu");
    println!("cargo:rerun-if-changed=cuda/ozaki_recombine.cu");
    println!("cargo:rerun-if-changed=cuda/wide_exp.cu");
    println!("cargo:rerun-if-changed=cuda/wide_decompose.cu");
    println!("cargo:rerun-if-changed=cuda/rope_apply.cu");
    println!("cargo:rerun-if-changed=cuda/resident_mlp_ops.cu");
    println!("cargo:rerun-if-changed=cuda/resident_attn_ops.cu");
    println!("cargo:rerun-if-changed=cuda/resident_field_ops.cu");
    println!("cargo:rerun-if-changed=cuda/ozaki_operand_planes.cu");
    println!("cargo:rerun-if-changed=cuda/goldilocks.cuh");
    // Compile the in-repo CUDA kernels for EITHER the full `cuda` feature (with
    // ICICLE) or the lightweight `cuda_kernels` feature (our kernels only, no
    // ICICLE) -- the latter is the WS5 STARK-path build.
    // BUILD PROVENANCE, emitted on EVERY path (consumed by `src/gpu_dispatch.rs`).
    //
    // `env!` is a compile error when the variable is absent, so both must be
    // emitted before any early return -- including the two below, which are
    // exactly the states the runtime has to be able to NAME:
    //
    //   * feature off                     -> "none" / "0"
    //   * feature on but nvcc missing     -> the arch, still "0": this binary
    //     carries the cfg-gated Rust and NO KERNELS
    //
    // Without this, "`--features cuda_kernels` was passed" and "there are CUDA
    // kernels in this binary" read as the same sentence in a log, and they are
    // not the same fact. A 2026-08-05 B300 session lost a run to precisely that
    // ambiguity.
    let emit = |compiled: bool, arch: &str| {
        println!("cargo:rustc-env=ZKML_CUDA_KERNELS_BUILT={}", if compiled { "1" } else { "0" });
        println!("cargo:rustc-env=ZKML_CUDA_ARCH_BUILT={arch}");
    };
    println!("cargo:rerun-if-env-changed=ZKML_CUDA_ARCH");

    if std::env::var_os("CARGO_FEATURE_CUDA").is_none()
        && std::env::var_os("CARGO_FEATURE_CUDA_KERNELS").is_none()
    {
        emit(false, "none");
        return;
    }

    // The VM images keep nvcc out of PATH; build with
    //   PATH=/usr/local/cuda/bin:$PATH cargo build --features cuda
    // (an explicit .compiler(path) call would defeat cc-rs's nvcc flag
    // handling -- host-compiler flags then go to nvcc unwrapped).
    let cuda_root = std::env::var("CUDA_PATH").unwrap_or_else(|_| "/usr/local/cuda".into());

    // If nvcc is unavailable (e.g. type-checking the CUDA-gated Rust on a
    // machine without the toolkit via `cargo check`), skip the compile + link
    // directives. `cargo check` doesn't link, so the gated Rust still type-
    // checks; a real `cargo build --features ...` on a CUDA box finds nvcc and
    // compiles/links as normal.
    // Build for the GPU present at compile time (builds happen on the VM
    // that will run them). Override with ZKML_CUDA_ARCH=sm_XX if cross-
    // compiling for a different card.
    //
    // ONE `-arch=` AND NOTHING ELSE MEANS NO PTX. `-arch=sm_XX` embeds SASS for
    // exactly that architecture with no `compute_XX` PTX to JIT from, so the
    // binary runs on that compute capability and no other. On a device of a
    // different capability EVERY launch returns
    // `cudaErrorNoKernelImageForDevice` -- while `cudaMalloc` keeps working, so
    // buffers still report `on_device()` and the transfer ledger still fills up.
    // Every `.cu` wrapper here turns a CUDA error into a null return, and every
    // Rust caller reads null as "unavailable" and takes the CPU path. The
    // result is a whole run at 0% GPU that looks, from the outside, exactly like
    // a build with no CUDA in it. `gpu_dispatch::provenance_line` prints the
    // built arch beside the device's so the two can be compared in one look.
    // THE FIX FOR THE ABOVE, and it is PTX. The comment has diagnosed this since
    // the B300 session; the flag never changed. `arch_flags` below ALWAYS emits a
    // `code=compute_XX` gencode alongside the SASS one, so the binary carries PTX
    // the driver can JIT forward onto a capability the toolkit had never heard of.
    // That is precisely the B300 case: nvcc 12.4 does not know sm_103, but PTX
    // built for compute_90 JITs onto it. Without PTX the launch fails, the wrapper
    // nulls, the caller silently takes the CPU path, and the run reads 0% GPU.
    let arch = std::env::var("ZKML_CUDA_ARCH").unwrap_or_else(|_| "all-major".into());

    let have_nvcc = std::process::Command::new("nvcc").arg("--version").output().is_ok()
        || std::path::Path::new(&format!("{cuda_root}/bin/nvcc")).exists();
    if !have_nvcc {
        println!("cargo:warning=nvcc not found; skipping CUDA kernel compile (cargo check only)");
        emit(false, &arch);
        return;
    }
    emit(true, &arch);
    let mut build = cc::Build::new();
    build.cuda(true);
    let flags = arch_flags(&arch);
    if !carries_ptx(&flags) {
        println!(
            "cargo:warning=ZKML_CUDA_ARCH={arch} embeds NO PTX. This binary runs only on the \
             capability it was built for; on any other card every launch returns \
             cudaErrorNoKernelImageForDevice, the wrappers null out, and the run silently \
             reads 0% GPU. Use all-major (default) or sm_XX unless you built on the box."
        );
    }
    for f in flags {
        build.flag(f);
    }
    build
        .file("cuda/expand.cu")
        .file("cuda/keccak_merkle.cu")
        .file("cuda/sha256_batched.cu")
        .file("cuda/goldilocks_ntt.cu")
        .file("cuda/gl2_restrict.cu")
        .file("cuda/gl2_sumcheck.cu")
        .file("cuda/gl2_sumcheck3.cu")
        .file("cuda/gl2_native_sumcheck_verify.cu")
        .file("cuda/gl2_native_sumcheck.cu")
        .file("cuda/gl2_ftree_layer.cu")
        .file("cuda/gl2_ext_ops.cu")
        .file("cuda/ozaki_int8_gemm.cu")
        .file("cuda/cast_quantize.cu")
        .file("cuda/ozaki_recombine.cu")
        .file("cuda/wide_exp.cu")
        .file("cuda/wide_decompose.cu")
        .file("cuda/rope_apply.cu")
        .file("cuda/resident_mlp_ops.cu")
        .file("cuda/resident_attn_ops.cu")
        .file("cuda/resident_field_ops.cu")
        .file("cuda/ozaki_operand_planes.cu")
        .compile("zkml_cuda_expand");

    println!("cargo:rustc-link-search=native={cuda_root}/lib64");
    println!("cargo:rustc-link-lib=dylib=cudart");
    // cuBLAS is the int8 limb-pair GEMM backend (cuda/ozaki_int8_gemm.cu). It ships
    // with the same toolkit that provides nvcc and cudart, so this adds no install
    // step, and it is emitted only on the have-nvcc path — the nvcc-absent
    // `cargo check --features cuda_kernels` never reaches here.
    println!("cargo:rustc-link-lib=dylib=cublas");
}
