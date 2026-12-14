//! CPU-only backward parity reference for the pinned Nano M1 recipe.

#[cfg(all(
    unix,
    feature = "field_k3",
    any(feature = "skel", feature = "test-support")
))]
fn main() -> std::process::ExitCode {
    use std::path::Path;
    use std::process::ExitCode;
    use zkml_proto::tv::nano_m1_capture::backward_reference_from_dirs;

    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [inputs, forward, output] = &args[..] else {
        eprintln!("usage: tv_nano_m1_backward_ref REGISTERED_INPUTS CPU_FORWARD NEW_CPU_BACKWARD");
        return ExitCode::FAILURE;
    };
    match backward_reference_from_dirs(Path::new(inputs), Path::new(forward), Path::new(output)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Nano M1 CPU backward reference: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(not(all(
    unix,
    feature = "field_k3",
    any(feature = "skel", feature = "test-support")
)))]
fn main() {
    eprintln!("tv_nano_m1_backward_ref requires Unix and the field_k3,test-support features");
    std::process::exit(1);
}
