//! The one exit the prover binary uses after a seed draw: wipe, then leave.

/// Leave the process after the attempt's seed wipe (RZK M3 L6).
#[cfg(all(feature = "skel", feature = "cuda_kernels"))]
pub fn exit_wiped(code: i32) -> ! {
    crate::skel::attempt::exit(code)
}

/// No device seed exists without the skel and device build.
#[cfg(not(all(feature = "skel", feature = "cuda_kernels")))]
pub fn exit_wiped(code: i32) -> ! {
    std::process::exit(code)
}
