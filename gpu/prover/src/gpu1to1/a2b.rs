//! A2b: the lean cast with 16 padded slots (hooks H22, H23). The hook sites
//! route by `committed_cast_lean::slots(p).0.len()`: 8 -> A2a, 16 -> A2b, any
//! other count -> host.

pub mod codes;
pub mod desc;
pub mod exc;
pub mod witness;
pub mod zc;

use crate::committed_cast_lean::{layout, slots, Alphabet, LeanParams, LeanWitness};
use crate::gpu1to1::core::{B, E, TwinProbe};
use crate::gpu1to1::{a2b_ffi, flags};
use crate::sumcheck_ext::Sumcheck3ExtProof;
use crate::transcript::Transcript;

pub const KEYS: &[&str] = &["sub.1to1.a2b.witness", "sub.1to1.a2b.zc0"];

/// The routing line, gate mode only. `p` must be supported.
fn route_line(n: usize, p: &LeanParams) {
    let alph = match p.alphabet {
        Alphabet::Fp8 => "fp8",
        Alphabet::Bf16 => "bf16",
    };
    let n_vars = if n.is_power_of_two() { n.trailing_zeros() as i64 } else { -1 };
    eprintln!(
        "[1TO1-A2B] alph={alph} frac={} n_vars={n_vars} cols={} slots={}",
        p.frac_bits,
        layout(p).n_cols,
        slots(p).0.len()
    );
}

/// H22 (`committed_cast_lean.rs`, first statement of `build_witness`). Outer
/// `None`: the pin body. `Some(None)`: the pin's own refusal.
pub fn hook_witness<T: crate::dyadic::Dyadic>(wide: &[B], out: &[T], p: &LeanParams) -> Option<Option<LeanWitness>> {
    let mut probe = TwinProbe::new("sub.1to1.a2b.witness");
    if flags::gate_mode() && p.supported() {
        route_line(wide.len(), p);
    }
    if !p.supported() || wide.len() != out.len() {
        return None;
    }
    let r = crate::profile::timed("sub.1to1.a2b.witness", || probe.try_dev(|| witness::run(wide, out, p)));
    if r.is_none() {
        a2b_ffi::clear_error();
    }
    r.map(Some)
}

/// H23 (`prove_from_witness`): `zc_rows` + `prove3_ext_stacked`.
#[allow(clippy::type_complexity)]
pub fn hook_zerocheck(
    wit: &LeanWitness,
    p: &LeanParams,
    n: usize,
    tau: &[E],
    t: &mut Transcript,
) -> Option<(E, Sumcheck3ExtProof, Vec<E>, E, E, E)> {
    let mut probe = TwinProbe::new("sub.1to1.a2b.zc0");
    let r = crate::profile::timed("sub.1to1.a2b.zc0", || probe.try_dev(|| zc::run(wit, p, n, tau, t)));
    // The opens after H23 read their own copies, not the mirror.
    for c in &wit.cols {
        crate::gpu1to1::mirror::forget(c);
    }
    if r.is_none() {
        a2b_ffi::clear_error();
    }
    r
}
