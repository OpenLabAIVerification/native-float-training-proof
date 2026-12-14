// How the CUDA kernels get told which GPU to target — and, more importantly,
// how they get told to carry PTX.
//
// This module exists as a SEPARATE FILE so that two things can share it:
// `build.rs` `include!`s it (a build script cannot depend on its own crate),
// and the library `mod`s it so the tests below actually RUN under
// `cargo test`. A build script's own `#[cfg(test)]` block is never executed
// by cargo, and a rule this project has paid for twice is that **a test which
// only exists on the CUDA path is not a test**. Everything here is pure string
// handling with no CUDA in sight, so the whole thing is checkable on a laptop
// with no toolkit installed.
//
// # The defect this encodes
//
// `-arch=sm_XX` embeds SASS for exactly one compute capability and **no PTX**.
// Run that binary on a device of any other capability and every launch returns
// `cudaErrorNoKernelImageForDevice` — while `cudaMalloc` keeps succeeding, so
// buffers still report `on_device()` and the transfer ledger still fills. Every
// `.cu` wrapper in this repo turns a CUDA error into a null return and every
// Rust caller reads null as "unavailable" and takes the CPU path. The result is
// a whole run at 0% GPU that is indistinguishable, from outside the process,
// from a build with no CUDA in it at all. A 2026-08-05 B300 session lost its
// measurements to exactly this: the box is sm_103, the build targeted sm_100
// (that is a B200), and nvcc 12.4 does not know sm_103 exists.
//
// PTX is what makes that survivable. A `code=compute_XX` gencode embeds
// forward-compatible PTX which the driver JITs onto a NEWER capability the
// toolkit was never taught about — so a compute_90 PTX image runs on sm_103.
// Every flag set this function returns therefore carries PTX unless the caller
// explicitly asked for something that cannot.

/// Build the nvcc architecture flags for `spec`, always including PTX where
/// the spec permits it.
///
/// Accepted forms:
/// - `all-major` (the default) — SASS for every major real architecture the
///   toolkit knows, plus PTX for the newest. Portable across boxes at the cost
///   of build time.
/// - `sm_XX` — SASS for that capability **plus** `compute_XX` PTX, so it still
///   runs on newer cards. Use this to keep iteration fast on a known box.
/// - `compute_XX` — PTX only; JITs everywhere at or above XX, slowest to start.
/// - `native` — whatever card is present at BUILD time. Carries no PTX; see
///   [`carries_ptx`].
/// - anything else is passed through untouched, so a future nvcc spelling does
///   not require a code change here.
pub fn arch_flags(spec: &str) -> Vec<String> {
    let spec = spec.trim();
    if let Some(cc) = spec.strip_prefix("sm_") {
        if is_capability(cc) {
            // SASS for the exact card, and PTX so a newer one still works.
            return vec![
                format!("-gencode=arch=compute_{cc},code=sm_{cc}"),
                format!("-gencode=arch=compute_{cc},code=compute_{cc}"),
            ];
        }
    }
    if let Some(cc) = spec.strip_prefix("compute_") {
        if is_capability(cc) {
            return vec![format!("-gencode=arch=compute_{cc},code=compute_{cc}")];
        }
    }
    vec![format!("-arch={spec}")]
}

/// Whether a flag set will put **forward-JITtable** PTX in the binary — i.e.
/// whether the build can survive meeting a card the toolkit has never heard of.
///
/// `native`, a bare `sm_XX` passthrough, and an ARCHITECTURE-CONDITIONAL target
/// are the three ways to end up without it, and all three deserve a build-time
/// warning rather than a silent 0% run.
///
/// # The conditional-target trap, measured
///
/// `compute_90a` **is** PTX and nvcc **does** emit it (`cuobjdump --list-ptx` on
/// a `-gencode=arch=compute_90a,code=compute_90a` object shows
/// `t.1.sm_90a.ptx`). It is nonetheless useless here: the `a` suffix means
/// architecture-CONDITIONAL, and such PTX JITs onto sm_90a and nothing else. It
/// does not carry forward the way `compute_90` does.
///
/// This is not a reading of the docs. On 2026-08-19, on an RTX PRO 6000
/// (sm_120, driver 580, CUDA 12.8), a `ZKML_CUDA_ARCH=sm_90a` build of
/// `stark_train_model_bench` reached `sub.ozaki.limb_gemm` and the launch
/// returned **FFI rc 500 = `cudaErrorSymbolNotFound`** — while this predicate
/// returned `true` and `arch_serves_device` therefore printed
/// `built sm_90a vs device sm_120 -> OK (no exact SASS; the driver JITs the
/// embedded PTX)`. The driver demonstrably did not. A provenance line that says
/// OK for a build that cannot launch is the exact failure this module exists to
/// prevent, surviving inside the module itself.
pub fn carries_ptx(flags: &[String]) -> bool {
    flags.iter().any(|f| {
        ptx_target(f).is_some_and(|cc| cc.chars().all(|c| c.is_ascii_digit()))
    }) || flags.iter().any(|f| f.contains("all-major") || f.contains("-arch=all"))
}

/// The virtual capability a `code=compute_XX` gencode embeds PTX for, if any.
fn ptx_target(flag: &str) -> Option<String> {
    let rest = flag.split("code=compute_").nth(1)?;
    let cc: String = rest.chars().take_while(|c| c.is_ascii_alphanumeric()).collect();
    (!cc.is_empty()).then_some(cc)
}

/// A compute capability is digits, optionally with a trailing letter suffix
/// (`90a`, `103a`). Anything else is not ours to rewrite.
fn is_capability(s: &str) -> bool {
    !s.is_empty()
        && s.chars().next().is_some_and(|c| c.is_ascii_digit())
        && s.chars().all(|c| c.is_ascii_alphanumeric())
}

/// The numeric part of a capability spec (`sm_103a` -> 103, `compute_90` -> 90).
/// `None` for a spelling this module does not parse — `all-major`, `native`, a
/// passthrough.
pub fn capability_number(spec: &str) -> Option<u32> {
    let s = spec.trim();
    let cc = s.strip_prefix("sm_").or_else(|| s.strip_prefix("compute_")).unwrap_or(s);
    if !is_capability(cc) {
        return None;
    }
    let digits: String = cc.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

/// **CAN THE BINARY THIS WAS BUILT AS RUN ON THAT DEVICE?** — the one-line
/// question the 2026-08-05 B300 session could not answer from its own log.
///
/// `built` is `ZKML_CUDA_ARCH_BUILT` (what `build.rs` passed); `device` is the
/// compute capability read back from the driver as `major*10 + minor`. The
/// verdict is deliberately a STRING and not a bool: "no" and "probably, by JIT"
/// are different findings and the session has to be able to tell them apart from
/// the log alone.
///
/// Pure string/int handling, so it is checkable on a laptop with no toolkit —
/// which is the point (`a cuda-gated test is not a test`). `build.rs`
/// `include!`s this file, so nothing here may reference the crate.
pub fn arch_serves_device(built: &str, device: u32) -> ArchVerdict {
    let flags = arch_flags(built);
    let exact = capability_number(built) == Some(device);
    let ptx = carries_ptx(&flags);
    match (exact, ptx) {
        (true, _) => ArchVerdict::ExactSass,
        // `all-major` / `-arch=all*` cover every real arch the toolkit knows AND
        // carry PTX for the newest, so a newer card JITs.
        (false, true) if capability_number(built).is_none() => ArchVerdict::PtxJit,
        // `sm_XX` for an XX below the device: the SASS image is wrong but the
        // `compute_XX` PTX JITs forward.
        (false, true) if capability_number(built).is_some_and(|b| b <= device) => ArchVerdict::PtxJit,
        // PTX built for a capability ABOVE the device does not JIT backwards.
        (false, true) => ArchVerdict::NoImage,
        (false, false) => ArchVerdict::NoImage,
    }
}

/// The answer [`arch_serves_device`] gives.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ArchVerdict {
    /// SASS for exactly this capability is in the binary.
    ExactSass,
    /// No exact SASS, but forward-JITable PTX is — the driver compiles at load.
    PtxJit,
    /// **Every launch on this device returns `cudaErrorNoKernelImageForDevice`**
    /// while `cudaMalloc` keeps succeeding. This is the B300 signature.
    NoImage,
}

impl ArchVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            ArchVerdict::ExactSass => "OK (exact SASS)",
            ArchVerdict::PtxJit => "OK (no exact SASS; the driver JITs the embedded PTX)",
            ArchVerdict::NoImage => {
                "NO KERNEL IMAGE — every launch fails (cudaErrorNoKernelImageForDevice 209, \
                 cudaErrorInvalidDeviceFunction 98, or cudaErrorSymbolNotFound 500 — MEASURED \
                 500 for sm_90a on sm_120) while cudaMalloc keeps succeeding. This is the \
                 2026-08-05 B300 signature: the run reads 0% GPU and looks exactly like a \
                 CPU-only build."
            }
        }
    }
    pub fn is_fatal(self) -> bool {
        self == ArchVerdict::NoImage
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// THE REGRESSION. This is the flag shape that produced a flat 0% GPU run
    /// on the B300 and cost a paid session: one `-arch=`, no PTX anywhere.
    #[test]
    fn a_bare_sm_target_still_carries_ptx() {
        let f = arch_flags("sm_90");
        assert_eq!(
            f,
            vec![
                "-gencode=arch=compute_90,code=sm_90".to_string(),
                "-gencode=arch=compute_90,code=compute_90".to_string(),
            ],
            "asking for one card must still embed PTX for newer ones"
        );
        assert!(carries_ptx(&f));
        assert!(
            !f.iter().any(|x| x == "-arch=sm_90"),
            "the single-arch form is the defect; it must not be emitted"
        );
    }

    /// The concrete case that was lost: a toolkit that has never heard of
    /// sm_103 must still produce something a B300 can run, and PTX is the only
    /// mechanism that does it.
    #[test]
    fn the_b300_case_is_covered_by_ptx_from_an_older_capability() {
        for spec in ["all-major", "sm_90", "compute_90"] {
            assert!(
                carries_ptx(&arch_flags(spec)),
                "{spec} must carry forward-JITable PTX, or sm_103 gets no kernel image"
            );
        }
    }

    #[test]
    fn the_default_is_portable() {
        assert!(carries_ptx(&arch_flags("all-major")));
    }

    /// `native` is legitimate for fast iteration when you build ON the box, but
    /// it is exactly the no-PTX trap, so the predicate must say so and let the
    /// build script warn.
    #[test]
    fn native_is_reported_as_carrying_no_ptx() {
        let f = arch_flags("native");
        assert_eq!(f, vec!["-arch=native".to_string()]);
        assert!(!carries_ptx(&f), "native embeds no PTX; the caller must warn");
    }

    #[test]
    fn ptx_only_targets_are_honoured() {
        assert_eq!(
            arch_flags("compute_80"),
            vec!["-gencode=arch=compute_80,code=compute_80".to_string()]
        );
    }

    /// Hopper/Blackwell architecture-specific suffixes must survive intact --
    /// `sm_90a` is a different target from `sm_90` and silently dropping the
    /// letter would build the wrong kernels.
    #[test]
    fn capability_suffixes_survive() {
        assert_eq!(
            arch_flags("sm_90a"),
            vec![
                "-gencode=arch=compute_90a,code=sm_90a".to_string(),
                "-gencode=arch=compute_90a,code=compute_90a".to_string(),
            ]
        );
        // …but a conditional target carries no PTX that helps ANOTHER card.
        // This assertion used to read `assert!(carries_ptx(..))`, and that belief
        // is what let the provenance line print OK for a build whose launch
        // returned rc 500 on the box. See `carries_ptx`.
        assert!(
            !carries_ptx(&arch_flags("sm_103a")),
            "`compute_103a` PTX JITs onto sm_103a and nothing else"
        );
        assert!(
            arch_serves_device("sm_90a", 120).is_fatal(),
            "MEASURED: this build reached the site and returned cudaErrorSymbolNotFound (500)"
        );
        // The unsuffixed twin still JITs forward — the fix must not condemn it.
        assert!(!arch_serves_device("sm_90", 120).is_fatal());
    }

    /// An unrecognised spelling is passed through rather than mangled, so a
    /// future nvcc keyword does not need a code change -- but it must not be
    /// silently claimed to carry PTX.
    #[test]
    fn unknown_specs_pass_through_without_claiming_ptx() {
        assert_eq!(arch_flags("sm_"), vec!["-arch=sm_".to_string()]);
        assert_eq!(arch_flags("weird"), vec!["-arch=weird".to_string()]);
        assert!(!carries_ptx(&arch_flags("weird")));
    }

    #[test]
    fn whitespace_from_an_env_var_does_not_leak_into_a_flag() {
        assert_eq!(arch_flags("  sm_90  "), arch_flags("sm_90"));
    }

    /// **THE LOST SESSION, AS AN ASSERTION.** `-arch=sm_100` on an sm_103 box:
    /// no exact SASS, no PTX, so no kernel image — and the verdict has to SAY
    /// that rather than leave it to be inferred from a 0% `nvidia-smi` trace.
    #[test]
    fn the_b300_mismatch_is_named_as_a_no_kernel_image_and_not_merely_a_difference() {
        // The flag shape that lost the session (before `arch_flags` gained PTX):
        // a passthrough spelling with no `code=compute_`.
        let v = arch_serves_device("native", 103);
        assert_eq!(v, ArchVerdict::NoImage);
        assert!(v.is_fatal());
        assert!(v.as_str().contains("cudaErrorNoKernelImageForDevice"));
    }

    /// …and the FIX, likewise asserted: today's `sm_100` carries `compute_100`
    /// PTX, which JITs forward onto sm_103.
    #[test]
    fn a_lower_capability_with_ptx_serves_a_newer_device_by_jit() {
        assert_eq!(arch_serves_device("sm_100", 103), ArchVerdict::PtxJit);
        assert_eq!(arch_serves_device("sm_90", 103), ArchVerdict::PtxJit);
        assert_eq!(arch_serves_device("all-major", 103), ArchVerdict::PtxJit);
        assert_eq!(arch_serves_device("sm_103", 103), ArchVerdict::ExactSass);
        assert_eq!(arch_serves_device("sm_103a", 103), ArchVerdict::ExactSass);
    }

    /// PTX does NOT JIT backwards: a compute_103 image on an sm_90 card is still
    /// no kernel image, and calling that "OK" would be the same defect pointing
    /// the other way.
    #[test]
    fn ptx_from_a_higher_capability_does_not_serve_an_older_device() {
        assert_eq!(arch_serves_device("sm_103", 90), ArchVerdict::NoImage);
        assert_eq!(arch_serves_device("compute_103", 90), ArchVerdict::NoImage);
    }

    #[test]
    fn capability_numbers_parse_every_spelling_this_module_rewrites() {
        assert_eq!(capability_number("sm_90"), Some(90));
        assert_eq!(capability_number("sm_103a"), Some(103));
        assert_eq!(capability_number("compute_80"), Some(80));
        assert_eq!(capability_number("all-major"), None);
        assert_eq!(capability_number("native"), None);
        assert_eq!(capability_number("none"), None);
    }
}
