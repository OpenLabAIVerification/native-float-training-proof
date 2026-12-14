//! Z2-B (D-27F, E-32): head form A at C1b DEV byte 0xF5. The logit-row batch (part 1) and the
//! row-scale batch (part 2) are masked port units of the head port space, closed at `O_end`.
//!
//! A masked head unit has no layer: its closing takes the schedule key `HEAD_PORT_LAYER` and is
//! never in a layer T2. At `O_end` the verifier turns each closing into 2 linear claims:
//!
//! 1. the sigma claim `v - eps phi` on the round-block cells of the unit (oracle 6, MSC slot,
//!    after the weight rounds, stride 16);
//! 2. the consumer claim: the joined claim of the head (5 logit columns, or the row scales)
//!    with the value `A(r)`, the masked final as sent, plus 1 scalar-group term
//!    `kappa(r_t) m (1 + X)(1 + X^2)` at the home scalar cell of the unit. `A(r) = V(r) + m kappa(r_t)`,
//!    so the claim holds exactly when the column terms hit `V(r)`.
//!
//! Every position (first round, scalar index) is derived from the verified closings in order,
//! never from the proof. The statement byte and `CLEAR_AT_C1B` decide which sites are masked.
use super::*;
use crate::fasr_next::field::ChallengeField;
use crate::goldilocks::Ext as E;
use crate::resident::reduce::masked_port::{self as mp, Closing};
use crate::skel::mask_slot::{HeadGeo, HEAD_PORT_LAYER, HEAD_Q0, HEAD_SITE_NAMES};
use ark_ff::{Field, One};
use std::cell::RefCell;

pub const NAME_HEAD_NO_CLOSING: &str = "head joined opening without its masked head unit";
pub const NAME_HEAD_FINAL: &str = "head joined value is not the masked final of its unit";
pub const NAME_HEAD_ORDER: &str = "head units out of order or repeated";
pub const NAME_HEAD_UNUSED: &str = "masked head unit with no joined opening";
pub const NAME_HEAD_MISSING: &str = "masked head unit missing";
pub const NAME_HEAD_SHAPE: &str = "masked head unit closing shape";

thread_local! {
    /// Head sites whose joined claim took its scalar term, in order (cleared at install/end).
    static USED: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
}

// Test seams: a toy head frame (test doors have no registered layout), and the planted
// verifier-skip mutants (a control must show the check is what refuses).
#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static GEO_TEST: std::cell::Cell<Option<HeadGeo>> = const { std::cell::Cell::new(None) };
    static SKIP_SIGMA: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SKIP_SCALAR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Start of a proof body: no head unit consumed yet.
pub fn reset() {
    USED.with(|u| u.borrow_mut().clear());
}

/// Test: the head frame of the test doors; `None` clears it.
#[cfg(any(test, feature = "test-support"))]
pub fn set_test_geo(g: Option<HeadGeo>) {
    GEO_TEST.with(|c| c.set(g));
}

/// Test mutant: the binder adds no sigma claim (`skip_sigma`) or the joined claim gets no scalar
/// term (`skip_scalar`). Each lives until the guard drops.
#[cfg(any(test, feature = "test-support"))]
pub struct SkipGuard;

#[cfg(any(test, feature = "test-support"))]
impl SkipGuard {
    pub fn on(skip_sigma: bool, skip_scalar: bool) -> Self {
        SKIP_SIGMA.with(|c| c.set(skip_sigma));
        SKIP_SCALAR.with(|c| c.set(skip_scalar));
        SkipGuard
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for SkipGuard {
    fn drop(&mut self) {
        SKIP_SIGMA.with(|c| c.set(false));
        SKIP_SCALAR.with(|c| c.set(false));
    }
}

fn skip_sigma() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    return SKIP_SIGMA.with(|c| c.get());
    #[cfg(not(any(test, feature = "test-support")))]
    false
}

fn skip_scalar() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    return SKIP_SCALAR.with(|c| c.get());
    #[cfg(not(any(test, feature = "test-support")))]
    false
}

fn st(why: impl Into<String>) -> Refused {
    Refused { site: V4Site::Statement, why: why.into() }
}

fn to_gf(x: E) -> Result<cv::gf::E, Refused> {
    let mut b = vec![0u8; 8 * E::DEGREE];
    x.write_le(&mut b);
    cv::gf::E::from_bytes(&b).ok_or_else(|| st("version 4 is GF(p^3)"))
}

fn from_gf(x: &cv::gf::E) -> Result<E, Refused> {
    E::read_le(&x.to_bytes()).ok_or_else(|| st("version 4 is GF(p^3)"))
}

/// The scalar-group term of a head closing at group `q` (weight 1): `kappa (1+X)(1+X^2)` on the
/// aligned 4-cell group at the point `(X/(1+X), X^2/(1+X^2))` (E-32 4.2, D14).
pub fn scalar_term(geo: &HeadGeo, head_end: u64, c: &Closing, q: u64) -> Result<crate::fasr_next::msc::LinTerm<E>, String> {
    if c.kappas.len() != 1 || c.finals.len() != 1 || c.point.is_empty() {
        return Err(format!("{NAME_HEAD_SHAPE}: {} kappas, {} finals, {} rounds", c.kappas.len(), c.finals.len(), c.point.len()));
    }
    let one = E::one();
    let x = E::basis(1);
    let x2 = x * x;
    let z1 = x * (one + x).inverse().ok_or("1 + X not invertible")?;
    let z2 = x2 * (one + x2).inverse().ok_or("1 + X^2 not invertible")?;
    let tail = (one + x) * (one + x2);
    Ok(crate::fasr_next::msc::LinTerm {
        oracle: ORACLE_BOUNDARY,
        offset: geo.scal_cell(head_end, q, 0)?,
        log_size: 2,
        point: vec![z1, z2],
        coef: c.kappas[0] * tail,
    })
}

/// The sigma claim of a head closing whose first head round is `first`: the block terms of its
/// rounds on oracle 6 at the head frame, value `sigma = v - eps phi` (as the layer closing).
pub fn sigma_claim(geo: &HeadGeo, c: &Closing, first: u64) -> Result<crate::fasr_next::msc::LinClaim<E>, String> {
    if c.degs.len() != c.point.len() || c.point.is_empty() {
        return Err(format!("{NAME_HEAD_SHAPE}: {} degrees, {} rounds", c.degs.len(), c.point.len()));
    }
    mp::check_mask_degrees(&c.degs)?;
    let mut kc = None;
    let mut terms = Vec::new();
    for (j, g) in c.point.iter().enumerate() {
        let at = geo.round_cell(first, j as u64);
        let mut t = mp::round_block_with(&mut kc, *g, c.degs[j], at)?;
        for x in t.iter_mut() {
            x.oracle = ORACLE_BOUNDARY;
        }
        terms.extend(t);
    }
    Ok(crate::fasr_next::msc::LinClaim { terms, value: c.sigma })
}

impl V4Verifier {
    /// The O_end frame of the head units: the statement layout's MSC slot, the weight rounds first.
    /// A test door may set a toy frame (`set_test_geo`, test seam only); with none set, every door
    /// reads the statement layout, so a real head proof is never refused for want of a test frame
    /// (an unregistered shape is still refused by `msc_layout`, by name).
    pub fn head_geo(&self) -> Result<HeadGeo, Refused> {
        #[cfg(any(test, feature = "test-support"))]
        if self.doors != Doors::Record {
            if let Some(g) = GEO_TEST.with(|c| c.get()) {
                return Ok(g);
            }
        }
        if self.st.bwd() {
            return self.ds_geo();
        }
        let lay = self.msc_layout()?;
        let round0: u64 = crate::skel::msc_prove::schedule_ks(self.st.shape.2).iter().map(|&k| k as u64).sum();
        Ok(HeadGeo { base: lay.base(), cells: lay.cells(), round0 })
    }

    fn stmt_byte(&self) -> u8 {
        self.st.sb14().get(SB14_STMT_AT).copied().unwrap_or(0)
    }

    /// The consumer claim of the head joined opening at `site` (`c` is the clear form, value
    /// `y`): when the site is a masked head unit at this statement, `y` must be the masked final of
    /// the unit's closing and the claim gets the scalar term of that closing. Otherwise `c` as is.
    pub fn head_final(&mut self, site: &'static str, mut c: cv::LinClaim, y: cv::gf::E) -> Result<cv::LinClaim, Refused> {
        if !mp::head_masked_at(self.stmt_byte(), site) {
            return Ok(c);
        }
        let cl = mp::layer_closings(HEAD_PORT_LAYER);
        let used = USED.with(|u| u.borrow().clone());
        if used.contains(&site) {
            return no(V4Site::Input, format!("{NAME_HEAD_ORDER}: {site} opened twice"));
        }
        let Some(idx) = cl.iter().position(|x| x.call == site) else {
            return no(V4Site::Input, format!("{NAME_HEAD_NO_CLOSING}: {site}"));
        };
        let closing = &cl[idx];
        if closing.finals.len() != 1 || closing.finals[0] != from_gf(&y)? {
            return no(V4Site::Input, format!("{NAME_HEAD_FINAL}: {site}"));
        }
        let end: u64 = cl[..=idx].iter().map(|x| x.point.len() as u64).sum();
        let geo = self.head_geo()?;
        let t = scalar_term(&geo, end, closing, HEAD_Q0 as u64 + idx as u64).map_err(|w| Refused { site: V4Site::Input, why: w })?;
        if !skip_scalar() {
            c.terms.push(cv::LinTerm {
                oracle: t.oracle,
                offset: t.offset,
                log_size: t.log_size,
                point: t.point.iter().map(|p| to_gf(*p)).collect::<Result<Vec<_>, _>>()?,
                coef: to_gf(t.coef)?,
            });
        }
        USED.with(|u| u.borrow_mut().push(site));
        Ok(c)
    }

    /// At `O_end`: the head closings (taken from the thread) against the consumed joined claims,
    /// then 1 sigma claim per closing into `Lambda`. Returns the number of sigma claims.
    /// Refused by name: a closing with no joined opening, a unit out of order or twice, a required
    /// unit absent, a frame that reaches the scalar region.
    pub fn bind_head(&mut self, cl: Vec<Closing>) -> Result<usize, Refused> {
        let used = USED.with(|u| std::mem::take(&mut *u.borrow_mut()));
        let b = self.stmt_byte();
        let sites: Vec<&str> = cl.iter().map(|c| c.call).collect();
        let mut at = 0usize;
        for s in &sites {
            match HEAD_SITE_NAMES[at..].iter().position(|n| n == s) {
                Some(p) => at += p + 1,
                None => return no(V4Site::Input, format!("{NAME_HEAD_ORDER}: {sites:?}")),
            }
        }
        if sites != used {
            return no(V4Site::Input, format!("{NAME_HEAD_UNUSED}: closings {sites:?}, joined {used:?}"));
        }
        let training_no_argmax = self.st.bwd() && crate::skel::v4drv::no_argmax();
        if training_no_argmax && sites.contains(&HEAD_SITE_NAMES[0]) {
            return no(
                V4Site::Input,
                format!("{NAME_HEAD_ORDER}: {} forbidden in training no-argmax", HEAD_SITE_NAMES[0]),
            );
        }
        // Private profile requires logit_row_batch except under training no-argmax.
        if !training_no_argmax
            && self.st.hiding.weights()
            && mp::head_masked_at(b, HEAD_SITE_NAMES[0])
            && !sites.contains(&HEAD_SITE_NAMES[0])
        {
            return no(V4Site::Input, format!("{NAME_HEAD_MISSING}: {}", HEAD_SITE_NAMES[0]));
        }
        if cl.is_empty() {
            return Ok(0);
        }
        let geo = self.head_geo()?;
        let end: u64 = cl.iter().map(|x| x.point.len() as u64).sum();
        if self.st.bwd() && end > crate::skel::mask_slot::NANO_HEAD_ROUNDS {
            return no(
                V4Site::Input,
                format!("head rounds {end} exceed NANO_HEAD_ROUNDS ({})", crate::skel::mask_slot::NANO_HEAD_ROUNDS),
            );
        }
        let mut first = 0u64;
        let mut n = 0;
        for (i, c) in cl.iter().enumerate() {
            geo.scal_cell(end, HEAD_Q0 as u64 + i as u64, 3).map_err(|w| Refused { site: V4Site::Input, why: w })?;
            let sigma = sigma_claim(&geo, c, first).map_err(|w| Refused { site: V4Site::Input, why: w })?;
            first += c.point.len() as u64;
            if skip_sigma() {
                continue;
            }
            self.msc_claim(&sigma)?;
            n += 1;
        }
        Ok(n)
    }
}
