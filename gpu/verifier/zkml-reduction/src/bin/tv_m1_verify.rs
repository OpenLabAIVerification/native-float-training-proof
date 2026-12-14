//! Standalone verifier of a TV M1-bwd proof file (DEV, not of record).
//! Author: Deepak Buddha.
//!
//! ```text
//! tv_m1_verify <proof.zkp> [--expect-model-root <64 hex>]
//!     [--expect-statement <64 hex>] [--waive-receivers]
//!     [--mutant skip_finals|skip_bind|wrong_ce_scale]
//! ```
//!
//! Exit 0: PASS (a `PARTIAL` list names what it leaves open); 1: REFUSED;
//! 2: usage. Links only `zkml-reduction` and `zkml-verifier`; `--mutant`
//! needs a test-support build.

use std::process::ExitCode;
use std::time::Instant;
use zkml_reduction::tv::m1_wire::{verify_m1_bwd_proof_with, M1BwdWireProof, Receivers, VerifyMutant, VerifyOpts};

const USAGE: &str = "usage: tv_m1_verify <proof.zkp> [--expect-model-root <64 hex>] \
                     [--expect-statement <64 hex>] [--waive-receivers] \
                     [--mutant skip_finals|skip_bind|wrong_ce_scale]";

fn hex32(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 || !s.is_ascii() {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

fn usage(why: &str) -> ExitCode {
    eprintln!("{why}\n{USAGE}");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut path: Option<String> = None;
    let mut o = VerifyOpts::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--expect-model-root" | "--expect-statement" => {
                let flag = args[i].clone();
                i += 1;
                let Some(v) = args.get(i).and_then(|s| hex32(s)) else {
                    return usage(&format!("{flag} needs 64 hex digits"));
                };
                if flag == "--expect-model-root" {
                    o.expect_model_root = Some(v);
                } else {
                    o.expect_statement = Some(v);
                }
            }
            "--waive-receivers" => o.receivers = Receivers::Waived,
            "--mutant" => {
                if !cfg!(feature = "test-support") {
                    println!("TV_M1_VERIFY REFUSED --mutant needs a test-support build");
                    return ExitCode::from(2);
                }
                i += 1;
                let Some(m) = args.get(i).and_then(|s| VerifyMutant::parse(s)) else {
                    return usage("--mutant takes skip_finals, skip_bind or wrong_ce_scale");
                };
                o.mutant = Some(m);
            }
            s if s.starts_with("--") => return usage(&format!("unknown option `{s}`")),
            s => {
                if path.is_some() {
                    return usage(&format!("unexpected argument `{s}`"));
                }
                path = Some(s.to_string());
            }
        }
        i += 1;
    }
    let Some(path) = path else {
        return usage("no proof file");
    };
    println!(
        "TV_M1_VERIFY BUILD stmt_dev={} test_support={}",
        zkml_verifier::fasr_next::DEV_BUILD,
        cfg!(feature = "test-support")
    );
    let t0 = Instant::now();
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) => {
            println!("TV_M1_VERIFY REFUSED read {path}: {e}");
            return ExitCode::from(1);
        }
    };
    let proof = match M1BwdWireProof::decode(&bytes) {
        Ok(p) => p,
        Err(e) => {
            println!("TV_M1_VERIFY REFUSED wire: {e}");
            return ExitCode::from(1);
        }
    };
    match verify_m1_bwd_proof_with(&proof, &o) {
        Ok(s) => {
            println!("{}", s.pass_line(t0.elapsed().as_secs_f64()));
            ExitCode::SUCCESS
        }
        Err(e) => {
            println!("TV_M1_VERIFY REFUSED {e}");
            ExitCode::from(1)
        }
    }
}
