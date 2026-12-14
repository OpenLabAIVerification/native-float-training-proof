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
    println!("cargo:rerun-if-changed=cuda/nvtx_shim.c");
    println!("cargo::rustc-check-cfg=cfg(zkml_nvtx)");
    println!("cargo:rerun-if-changed=cuda/expand.cu");
    println!("cargo:rerun-if-changed=cuda/keccak_merkle.cu");
    println!("cargo:rerun-if-changed=cuda/sha256_batched.cu");
    println!("cargo:rerun-if-changed=cuda/goldilocks_ntt.cu");
    println!("cargo:rerun-if-changed=cuda/port_ntt16.cu");
    println!("cargo:rerun-if-changed=cuda/gl2_restrict.cu");
    println!("cargo:rerun-if-changed=cuda/gl2_sumcheck.cu");
    println!("cargo:rerun-if-changed=cuda/gl2_sumcheck3.cu");
    println!("cargo:rerun-if-changed=cuda/gl2_ftree_layer.cu");
    println!("cargo:rerun-if-changed=cuda/gl2_ext_ops.cu");
    println!("cargo:rerun-if-changed=cuda/ozaki_int8_gemm.cu");
    println!("cargo:rerun-if-changed=cuda/cast_quantize.cu");
    println!("cargo:rerun-if-changed=cuda/quantize_core.cuh");
    println!("cargo:rerun-if-changed=cuda/fwd3_silu.cu");
    println!("cargo:rerun-if-changed=cuda/ozaki_recombine.cu");
    println!("cargo:rerun-if-changed=cuda/wide_exp.cu");
    println!("cargo:rerun-if-changed=cuda/wide_decompose.cu");
    println!("cargo:rerun-if-changed=cuda/rope_apply.cu");
    println!("cargo:rerun-if-changed=cuda/resident_mlp_ops.cu");
    println!("cargo:rerun-if-changed=cuda/resident_attn_ops.cu");
    println!("cargo:rerun-if-changed=cuda/resident_field_ops.cu");
    println!("cargo:rerun-if-changed=cuda/ozaki_operand_planes.cu");
    println!("cargo:rerun-if-changed=cuda/host_xfer.cu");
    println!("cargo:rerun-if-changed=cuda/goldilocks.cuh");
    println!("cargo:rerun-if-changed=cuda/ext_field.cuh");
    println!("cargo:rerun-if-changed=cuda/fasr_gen");
    // The 1:1 port: every `cuda/1to1/*.cu`, picked up with no edit here. The
    // list is the directory, sorted.
    println!("cargo:rerun-if-changed=cuda/1to1");
    // The C2' prover (B1): 1 library unit; its headers sit beside it.
    println!("cargo:rerun-if-changed=cuda/c2p");
    println!("cargo:rerun-if-changed=cuda/wit");
    println!("cargo:rerun-if-changed=cuda/fasr");
    println!("cargo:rerun-if-changed=cuda/fasr_gen");
    println!("cargo:rerun-if-changed=cuda/tv");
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
    // Avoid nvcc -G device-debug hangs in ptxas during debug cargo check.
    build.debug(false).opt_level(3);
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
    // The device pool header is force-included in every lib .cu.
    let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
    build.flag(format!("--pre-include={manifest}/cuda/devpool.h"));
    println!("cargo:rerun-if-changed=cuda/devpool.h");
    let mut files: Vec<std::path::PathBuf> = [
        "cuda/expand.cu",
        "cuda/keccak_merkle.cu",
        "cuda/sha256_batched.cu",
        "cuda/goldilocks_ntt.cu",
        "cuda/port_ntt16.cu",
        "cuda/gl2_restrict.cu",
        "cuda/gl2_sumcheck.cu",
        "cuda/gl2_sumcheck3.cu",
        "cuda/gl2_ftree_layer.cu",
        "cuda/gl2_ext_ops.cu",
        "cuda/ozaki_int8_gemm.cu",
        "cuda/cast_quantize.cu",
        "cuda/ozaki_recombine.cu",
        "cuda/wide_exp.cu",
        "cuda/wide_decompose.cu",
        "cuda/rope_apply.cu",
        "cuda/resident_mlp_ops.cu",
        "cuda/fwd3_silu.cu",
        "cuda/resident_attn_ops.cu",
        "cuda/resident_field_ops.cu",
        "cuda/ozaki_operand_planes.cu",
        "cuda/host_xfer.cu",
        "cuda/c2p/c2p_api.cu",
        "cuda/wit/wx_exp.cu",
        "cuda/tv/bwd_dsilu.cu",
        "cuda/tv/rope_vjp.cu",
        "cuda/tv/ce_grad.cu",
        "cuda/tv/scatter_add.cu",
        "cuda/tv/fp32_rne.cu",
        "cuda/tv/scale_a17.cu",
        "cuda/tv/recast_a11.cu",
        "cuda/tv/opt_lean_pack.cu",
        "cuda/tv/deg5_zc.cu",
        "cuda/tv/rg_table.cu",
        "cuda/tv/bwd_otail_lin.cu",
        "cuda/tv/b3_bzc_gpu.cu",
        "cuda/tv/bwd_cast_b3.cu",
        "cuda/tv/bwd_norm_b3.cu",
        "cuda/tv/bwd_o2_cast_y.cu",
        "cuda/tv/b3_bwd_wit.cu",
    ]
    .iter()
    .map(std::path::PathBuf::from)
    .collect();
    // A directory entry reruns on an added or removed file, not on an edit.
    for src in files.iter().filter(|f| f.starts_with("cuda/tv")) {
        println!("cargo:rerun-if-changed={}", src.display());
    }
    for f in port_1to1_sources() {
        println!("cargo:rerun-if-changed={}", f.display());
        files.push(f);
    }
    build.include("cuda");
    // Test-only kernels sit inside `#ifdef ZKML_1TO1_TEST`. The macro is set
    // only for the device test build (`--features gk_test`), never in
    // production.
    if std::env::var_os("CARGO_FEATURE_GK_TEST").is_some() {
        build.flag("-DZKML_1TO1_TEST");
    }
    // Enable PTX carry chains for ext3 u192 arithmetic across all CUDA TUs (c2p, port, 1to1).
    build.flag("-DFASR_E3_PTX=1");
    // The port's extension kernels follow `goldilocks::Ext` (cuda/ext_field.cuh).
    if std::env::var_os("CARGO_FEATURE_FIELD_K3").is_some() {
        build.flag("-DZKML_EXT_DEGREE=3");
    }
    // The mu0 mutant switch exists only in an msc_test_hooks build (tests).
    if std::env::var_os("CARGO_FEATURE_MSC_TEST_HOOKS").is_some() {
        build.flag("-DMSC_TEST_HOOKS_ON");
    }
    // The C2' test-seed entries exist only in a c2p_test_seed build.
    if std::env::var_os("CARGO_FEATURE_C2P_TEST_SEED").is_some() {
        build.flag("-DC2P_TEST_SEED");
    }
    if std::env::var_os("CARGO_FEATURE_LEAK_GATE_SEED").is_some() {
        build.flag("-DC2P_LEAK_SEED");
    }
    // The e1ft unit joins the same pool; its cargo lines print after the main
    // archive, as before the pool.
    let e1 = e1ft_prepare(&arch);
    let mut jobs: Vec<(cc::Build, std::path::PathBuf)> = files
        .iter()
        .map(|f| {
            let mut b = build.clone();
            b.file(f);
            // One-compile cc adds --device-c when it has more than 1 .cu.
            b.flag("--device-c");
            (b, f.clone())
        })
        .collect();
    // The e1ft Build holds no .file: its object joins by .object() below, so
    // cc does not compile e1_ft.cu a second time inside compile().
    let e1_src = std::path::PathBuf::from("cuda/e1ft/e1_ft.cu");
    let mut e1j = e1.build.clone();
    e1j.file(&e1_src);
    jobs.push((e1j, e1_src));
    let mut objs = compile_pool(jobs);
    let e1_obj = objs.pop().expect("e1ft object");
    // Same object order as one compile() over `files`.
    build.objects(&objs);
    build.compile("zkml_cuda_expand");
    device_link(&build, "zkml_cuda_expand");
    let mut e1b = e1.build.clone();
    e1b.object(&e1_obj);
    e1b.compile("zkml_e1ft");
    device_link(&e1b, "zkml_e1ft");
    e1ft_emit(&e1);

    println!("cargo:rustc-link-search=native={cuda_root}/lib64");
    println!("cargo:rustc-link-lib=dylib=cudart");
    // cuBLAS is the int8 limb-pair GEMM backend (cuda/ozaki_int8_gemm.cu). It ships
    // with the same toolkit that provides nvcc and cudart, so this adds no install
    // step, and it is emitted only on the have-nvcc path — the nvcc-absent
    // `cargo check --features cuda_kernels` never reaches here.
    println!("cargo:rustc-link-lib=dylib=cublas");

    // NVTX3 ships header-only with the toolkit, so the shim is plain C.
    let nvtx_h = format!("{cuda_root}/include/nvtx3/nvToolsExt.h");
    if std::path::Path::new(&nvtx_h).exists() {
        cc::Build::new()
            .file("cuda/nvtx_shim.c")
            .include(format!("{cuda_root}/include"))
            .compile("zkml_nvtx_shim");
        println!("cargo:rustc-cfg=zkml_nvtx");
        if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
            println!("cargo:rustc-link-lib=dylib=dl");
        }
    } else {
        println!("cargo:warning=no {nvtx_h}: NVTX ranges compiled out");
    }
}

/// The 1:1 port's device sources: `cuda/1to1/*.cu`, sorted. Missing dir: none.
fn port_1to1_sources() -> Vec<std::path::PathBuf> {
    let mut v: Vec<std::path::PathBuf> = std::fs::read_dir("cuda/1to1")
        .map(|rd| {
            rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "cu")).collect()
        })
        .unwrap_or_default();
    v.sort();
    v
}

/// Lane E1 streamed fraction tree (`cuda/e1ft/`): its own build for its own
/// ptxas level. nvcc < 12.9 ptxas at -O2 and up miscompiles it for sm_120,
/// so there it builds at -O1 and refuses a higher `ZKML_E1FT_PTXAS_O`.
struct E1ft {
    build: cc::Build,
    ver: (u32, u32),
    nvcc: std::path::PathBuf,
    o: u32,
}

fn e1ft_prepare(arch: &str) -> E1ft {
    println!("cargo:rerun-if-changed=cuda/e1ft");
    println!("cargo:rerun-if-env-changed=ZKML_E1FT_PTXAS_O");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    let mut b = cc::Build::new();
    b.cuda(true);
    b.debug(false).opt_level(3);
    // The nvcc that cc runs ($NVCC, else PATH), so the version check is its.
    let nvcc = b.get_compiler().path().to_path_buf();
    let out = std::process::Command::new(&nvcc).arg("--version").output().expect("e1ft: nvcc --version");
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    let ver: (u32, u32) = text
        .split("release ")
        .nth(1)
        .and_then(|s| s.split(',').next())
        .and_then(|s| {
            let mut it = s.trim().split('.');
            Some((it.next()?.parse().ok()?, it.next()?.parse().ok()?))
        })
        .expect("e1ft: nvcc release version");
    let a = arch.trim();
    // A named capability other than 120 holds no sm_120 code; all-major,
    // native and passthroughs may.
    let named = a.starts_with("sm_") || a.starts_with("compute_");
    let sm120 = !named || a.contains("120");
    let want: Option<u32> = std::env::var("ZKML_E1FT_PTXAS_O").ok().and_then(|v| v.trim().parse().ok());
    let old = ver < (12, 9);
    let o = match (sm120 && old, want) {
        (true, Some(w)) if w >= 2 => panic!(
            "e1ft: ptxas -O{w} refused for {a} under nvcc {}.{}: nvcc < 12.9 miscompiles cuda/e1ft for sm_120 at -O2+",
            ver.0, ver.1
        ),
        (true, _) => 1,
        (false, Some(w)) => w.min(3),
        (false, None) => 3,
    };
    for f in arch_flags(arch) {
        b.flag(f);
    }
    // The device pool header (cuda/devpool.h) covers this build too.
    let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
    b.flag(format!("--pre-include={manifest}/cuda/devpool.h"));
    b.flag("-std=c++17")
        .flag("--default-stream=per-thread")
        .flag("-DFASR_E3_PTX")
        .flag("-DFT_ACC_S")
        .flag(format!("--ptxas-options=-O{o}"))
        .include("cuda/fasr_gen")
        .include("cuda/e1ft");
    E1ft { build: b, ver, nvcc, o }
}

fn e1ft_emit(e: &E1ft) {
    println!("cargo:rustc-env=ZKML_E1FT_NVCC={}.{}", e.ver.0, e.ver.1);
    println!("cargo:rustc-env=ZKML_E1FT_NVCC_BIN={}", e.nvcc.display());
    println!("cargo:rustc-env=ZKML_E1FT_PTXAS_O={}", e.o);
}

/// cc links device code into the archive only for builds that hold .cu files
/// (cc lib.rs, compile()); this repeats that step for pooled objects.
fn device_link(b: &cc::Build, lib: &str) {
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let a = out.join(format!("lib{lib}.a"));
    let dl = out.join(format!("{lib}_dlink.o"));
    let st = b.get_compiler().to_command().arg("--device-link").arg("-o").arg(&dl).arg(&a).status();
    assert!(st.map(|s| s.success()).unwrap_or(false), "device-link failed for {lib}");
    let st = std::process::Command::new("ar").arg("rs").arg(&a).arg(&dl).status();
    assert!(st.map(|s| s.success()).unwrap_or(false), "ar failed for {lib}");
}

/// Compiles each (build, file) to its object in a bounded thread pool and
/// returns the objects in job order. Any failure names its file and fails
/// the build after the pool drains. KBUILD_JOBS overrides NUM_JOBS.
fn compile_pool(jobs: Vec<(cc::Build, std::path::PathBuf)>) -> Vec<std::path::PathBuf> {
    println!("cargo:rerun-if-env-changed=KBUILD_JOBS");
    println!("cargo:rerun-if-env-changed=KBUILD_TIMING");
    let want = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<usize>().ok());
    let n = want("KBUILD_JOBS").or_else(|| want("NUM_JOBS")).unwrap_or(1).clamp(1, jobs.len().max(1));
    let timing = std::env::var_os("KBUILD_TIMING").is_some();
    // Start the slowest units first (e1ft, c2p); results stay in job order.
    let mut order: Vec<usize> = (0..jobs.len()).collect();
    let slow = |i: usize| {
        let f = jobs[i].1.to_string_lossy();
        f.contains("e1ft") || f.contains("c2p_api")
    };
    order.sort_by_key(|&i| !slow(i));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results: std::sync::Mutex<Vec<Option<Result<Vec<std::path::PathBuf>, String>>>> =
        std::sync::Mutex::new((0..jobs.len()).map(|_| None).collect());
    let t0 = std::time::Instant::now();
    std::thread::scope(|sc| {
        for _ in 0..n {
            sc.spawn(|| loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if k >= jobs.len() {
                    break;
                }
                let i = order[k];
                let (b, f) = &jobs[i];
                let s = std::time::Instant::now();
                let r = b.try_compile_intermediates().map_err(|e| format!("{e}"));
                if timing {
                    println!(
                        "cargo:warning=KBUILD_TIMING {} start={:.1} dur={:.1}",
                        f.display(),
                        (s - t0).as_secs_f64(),
                        s.elapsed().as_secs_f64()
                    );
                }
                results.lock().unwrap()[i] = Some(r);
            });
        }
    });
    let mut objs = Vec::new();
    let mut bad = Vec::new();
    for ((_, f), r) in jobs.iter().zip(results.into_inner().unwrap()) {
        match r.expect("job ran") {
            Ok(o) => objs.extend(o),
            Err(e) => bad.push(format!("{}: {e}", f.display())),
        }
    }
    if !bad.is_empty() {
        panic!("nvcc failed for {} object(s):\n{}", bad.len(), bad.join("\n"));
    }
    if timing {
        println!("cargo:warning=KBUILD_TIMING total={:.1} jobs={n} objects={}", t0.elapsed().as_secs_f64(), objs.len());
    }
    objs
}
