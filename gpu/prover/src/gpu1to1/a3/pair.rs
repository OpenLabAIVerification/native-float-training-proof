//! A3 pair path: the twin of `ftree_gkr_spec` behind hook H6b. Both trees
//! are built and both roots checked before any transcript write; then the
//! witness side, then the table side, each with the side driver and its own
//! host resume.

use crate::gpu1to1::a3::{prepare, prove_side};
use crate::gpu1to1::core::{DevErr, E, TwinProbe};
use crate::gpu1to1::k4::LeafView;
use crate::logup_ftree::{self as lf, FTreeSideProof};
use crate::transcript::Transcript;

pub type Pair = (FTreeSideProof, Vec<E>, E, E, FTreeSideProof, Vec<E>, E, E);

/// Outer `None`: the pin body runs. `Some(None)`: a zero root on either tree.
pub fn prove_pair(w: &LeafView<'_>, tab: &LeafView<'_>, t: &mut Transcript, p: &mut TwinProbe) -> Option<Option<Pair>> {
    let preps = crate::profile::timed("arg.ftree.build", || {
        p.try_dev(|| {
            if w.num.is_some() || tab.num.is_none() {
                return Err(DevErr::Shape("a3::pair: witness num or table num"));
            }
            let a = prepare(w)?;
            let b = prepare(tab)?;
            Ok((a, b))
        })
    })?;
    let (Some(pw), Some(pt)) = preps else {
        return Some(None);
    };
    let (wit, zw, pw_, qw) = lf::gkr_side(true, || prove_side(pw, t, p));
    let (tb, zt, pt_, qt) = lf::gkr_side(false, || prove_side(pt, t, p));
    Some(Some((wit, zw, pw_, qw, tb, zt, pt_, qt)))
}
