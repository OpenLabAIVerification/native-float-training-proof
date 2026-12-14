//! DS rounds (spec v1.2.1 1.5.2). The degree comes from the caller, never
//! from the proof: each round message must carry exactly `degree + 1`
//! values.

use super::field::{ChallengeField, interp_at};
use super::fs::{FsChain, absorb_ext};
use super::site::{Site, check, reject};
use super::tags::{SC_CH, SC_ROUND};

/// Run `rounds.len()` = `n_vars` rounds from `claim`. Returns `(rho, claim_n)`;
/// the caller checks `F(rho) = claim_n` against the finals.
pub fn verify_rounds<C: ChallengeField, F: FsChain>(
    claim: C,
    n_vars: usize,
    degree: usize,
    rounds: &[Vec<C>],
    ch: &mut F,
) -> Option<(Vec<C>, C)> {
    if rounds.len() != n_vars || rounds.iter().any(|r| r.len() != degree + 1) {
        return reject(Site::ProofShape);
    }
    let mut expected = claim;
    let mut point = Vec::with_capacity(n_vars);
    for rp in rounds {
        absorb_ext(ch, SC_ROUND, rp);
        if rp[0] + rp[1] != expected { eprintln!("[SCFAIL] round {} of {} deg {}", point.len(), n_vars, degree); }
        check(Site::ScRoundSum, rp[0] + rp[1] == expected)?;
        let r = C::challenge(ch, SC_CH);
        expected = interp_at(rp, r)?;
        point.push(r);
    }
    Some((point, expected))
}
