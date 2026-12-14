//! ZB-06 (DEV, not of record): the masked arm of the layer verifier. The
//! unit core is MV2's `resident::reduce::masked_arm` (no 2nd core); this file
//! only binds it to the statement's chain (D23 order, E-25 tags) and to the
//! door's refusal type. The verifier is not in PROVE: 0 host ranges.
use super::{no, Refused, V4Site};
use crate::fasr_next::fs::{absorb_ext, FsChain};
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND};
use crate::resident::reduce::masked_arm as core;
use crate::resident::reduce::masked_arm::block;

pub use core::{MaskRefusal, MaskedOut, MaskedUnit};
type E = crate::goldilocks::Ext;

pub mod kill {
    use std::cell::Cell;
    thread_local! {
        /// The masked-statement site gate off (kill tests only).
        pub static ARM_GATE_OFF: Cell<bool> = const { Cell::new(false) };
    }
}

fn gate_live() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        !kill::ARM_GATE_OFF.with(|c| c.get())
    }
    #[cfg(not(any(test, feature = "test-support")))]
    true
}

/// Test control value 7: not Boolean, so no round check refuses it as a unit.
#[cfg(test)]
fn g5_const() -> E {
    (0..7).fold(<E as ark_ff::Zero>::zero(), |a, _| a + <E as ark_ff::One>::one())
}

/// D23 (2) to (4) on the statement's own chain.
struct ChainFs<'a, F: FsChain>(&'a mut F);

impl<F: FsChain> core::MaskFs for ChainFs<'_, F> {
    fn absorb_mu_t(&mut self, mu_t: E) {
        absorb_ext(self.0, MSC_MU_T, &[mu_t]);
    }
    fn squeeze_eps(&mut self) -> E {
        let e = E::challenge(self.0, MSC_EPS);
        #[cfg(test)]
        if std::env::var("G5_FS_CONTROL").as_deref() == Ok("eps") {
            return g5_const();
        }
        e
    }
    fn absorb_round(&mut self, vals: &[E]) {
        absorb_ext(self.0, SC_ROUND, vals);
    }
    fn squeeze_round(&mut self) -> E {
        let r = E::challenge(self.0, SC_CH);
        #[cfg(test)]
        if std::env::var("G5_FS_CONTROL").as_deref() == Ok("r") {
            return g5_const();
        }
        r
    }
}

fn refused(r: MaskRefusal) -> Refused {
    let site = match r {
        MaskRefusal::NoMuT | MaskRefusal::Unmasked | MaskRefusal::ClearFinal => V4Site::Statement,
        _ => V4Site::Shape,
    };
    Refused { site, why: r.name().to_string() }
}

/// One masked layer unit. In a masked statement a unit with no `mu_t` is
/// refused; in an open statement a unit that has one is refused. No event
/// is made before the gate.
pub fn verify_unit<F: FsChain>(
    ch: &mut F,
    masked_statement: bool,
    claim: E,
    degs: &[usize],
    ts: &[usize],
    unit: &MaskedUnit,
    phi: impl Fn(&[E], &[E]) -> E,
) -> Result<MaskedOut, Refused> {
    if gate_live() {
        core::require_masked(masked_statement, unit.mu_t).map_err(refused)?;
    }
    core::verify_masked_unit(&mut ChainFs(ch), claim, degs, ts, unit, phi).map_err(refused)
}

/// The closing terms of one mask block at `g` (D13, spec 11.6 (c)).
pub fn check_block(g: E, dprime: usize, terms: &[block::Term]) -> Result<usize, Refused> {
    block::check_block_terms(g, dprime, terms).or_else(|w| no(V4Site::Input, w))
}

#[cfg(all(test, feature = "field_k3"))]
mod tests;
