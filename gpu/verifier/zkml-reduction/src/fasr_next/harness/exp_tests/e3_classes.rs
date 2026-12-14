//! E3 constraint and row-max forgeries (spec v1.2.5 1.8.1, 1.8.2 E3): each
//! forged witness breaks exactly the constraints its class names, so the
//! term of `nu_1`, `nu_2`, `nu_3` or `beta_att` that carries it is the only
//! defence. Per class: the site, a kill check, the honest twin and both
//! continuations (fasr-arith 3.1). The composed versions are in
//! `full_layer.rs`.

use super::*;
use crate::fasr_next::field::gl3::Gl3;

/// The cells of one block row the classes use: the attained column `star`
/// (`u = 0`, `att = 1`), a tie `tie` (`u = 0`, `att = 0`), a near tie
/// `near` (`u = 1`) and the first masked column `masked`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Row {
    pub h: usize,
    pub b: usize,
    pub r: usize,
    pub star: usize,
    pub tie: usize,
    pub near: usize,
    pub masked: usize,
}

impl Row {
    fn x(&self, nc: usize, c: usize) -> usize {
        (self.r << nc) + c
    }
}

/// How a class must be refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Want {
    /// E3 round 0 of the block (honest continuation), E4 (adaptive).
    E3,
    /// The `lo` LogUp* identity.
    Ls,
    /// The slice accepts: only the block's scores matmul can refuse.
    Binder,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Class {
    MaskedAtt,
    MaskedAttU0,
    TwoMinusOne,
    OneOne,
    NoAtt,
    SmaxUp,
    SmaxUpNoAtt,
    SmaxDownWrap,
    SmaxDownLie,
}

pub(super) const CLASSES: [Class; 9] = [
    Class::MaskedAtt,
    Class::MaskedAttU0,
    Class::TwoMinusOne,
    Class::OneOne,
    Class::NoAtt,
    Class::SmaxUp,
    Class::SmaxUpNoAtt,
    Class::SmaxDownWrap,
    Class::SmaxDownLie,
];

impl Class {
    /// The exact mutation, for the test line.
    pub fn name(self) -> &'static str {
        match self {
            Class::MaskedAtt => "att moved to the first masked cell, witness kept (att u, att mm)",
            Class::MaskedAttU0 => {
                "att moved to the first masked cell, its u set to 0 (att mm only)"
            }
            Class::TwoMinusOne => "att = 2 at the max and -1 at a tie (att(att - 1) only)",
            Class::OneOne => "att = 1 at the max and at a tie (sum att = 2 only)",
            Class::NoAtt => "att = 0 on the whole row (sum att = 0 only)",
            Class::SmaxUp => "smax + 1, every u + 1, att kept (att u = 1 only)",
            Class::SmaxUpNoAtt => "smax + 1, every u + 1, att removed (sum att = 0 only)",
            Class::SmaxDownWrap => {
                "smax - 1, every u - 1, att to the near tie, every u = 0 cell takes lo = p - 1"
            }
            Class::SmaxDownLie => {
                "smax - 1, every u - 1, att to the near tie, every u = 0 cell keeps u = 0"
            }
        }
    }
    pub fn want(self) -> Want {
        match self {
            Class::SmaxDownWrap => Want::Ls,
            Class::SmaxDownLie => Want::Binder,
            _ => Want::E3,
        }
    }
    /// Expected `[sum att != 1 rows, att u, att mm, att(att - 1), sum e != D]`.
    pub fn violations(self) -> [usize; 5] {
        match self {
            Class::MaskedAtt => [0, 1, 1, 0, 0],
            Class::MaskedAttU0 => [0, 0, 1, 0, 0],
            Class::TwoMinusOne => [0, 0, 0, 2, 0],
            Class::OneOne | Class::NoAtt | Class::SmaxUpNoAtt => [1, 0, 0, 0, 0],
            Class::SmaxUp => [0, 1, 0, 0, 0],
            Class::SmaxDownWrap | Class::SmaxDownLie => [0; 5],
        }
    }
}

fn u_of(ex: &ExpLayer, bw: &ExpBlockWit, x: usize) -> u64 {
    bw.lo[x] + (bw.hi[x] << ex.lb)
}

/// Set `u` at `x` with `A`, `Bz` refit (an in-range `u`).
pub(super) fn set_u(ex: &ExpLayer, bw: &mut ExpBlockWit, x: usize, u: u64) {
    assert!(u < 1u64 << (ex.lb + ex.hb), "u in range");
    let mask = (1u64 << ex.lb) - 1;
    bw.lo[x] = u & mask;
    bw.hi[x] = u >> ex.lb;
    bw.a[x] = ex.tab[(u & mask) as usize];
    bw.bz[x] = B::from((u >> ex.lb == 0) as u64);
}

/// The row the classes use: row 0 of the last block of head 0, which has
/// at least 3 unmasked and 1 masked column when `S >= 4`.
pub(super) fn pick_row(ex: &ExpLayer, ew: &ExpWitness) -> Row {
    let b = ex.blocks().len() - 1;
    let (_, nc, row_lo) = ex.blocks()[b];
    let bw = &ew.heads[0].blocks[b];
    let star = (0..1usize << nc)
        .find(|&c| bw.att[c] == 1)
        .expect("att in row 0");
    let mut others = (0..=row_lo).filter(|&c| c != star);
    let tie = others.next().expect("a second unmasked column");
    let near = others.next().expect("a third unmasked column");
    Row {
        h: 0,
        b,
        r: 0,
        star,
        tie,
        near,
        masked: row_lo + 1,
    }
}

/// The honest twin: a tie (`u = 0`) and a near tie (`u = 1`) planted in the
/// row. Callers restate `D` (and the claims) from the result.
pub(super) fn plant(ex: &ExpLayer, ew: &ExpWitness, row: Row) -> ExpWitness {
    let mut w = ew.clone();
    let nc = ex.blocks()[row.b].1;
    let bw = &mut w.heads[row.h].blocks[row.b];
    assert_eq!(bw.att[row.x(nc, row.star)], 1);
    set_u(ex, bw, row.x(nc, row.tie), 0);
    set_u(ex, bw, row.x(nc, row.near), 1);
    // Keep every masked u below the top, so u + 1 stays in range.
    let top = (1u64 << (ex.lb + ex.hb)) - 1;
    for c in row.masked..1usize << nc {
        if u_of(ex, bw, row.x(nc, c)) == top {
            set_u(ex, bw, row.x(nc, c), top - 1);
        }
    }
    w
}

/// The forged witness of `class` from the planted twin `pw`. Callers
/// restate `D` (and the dense claims) from it.
pub(super) fn forge_class(ex: &ExpLayer, pw: &ExpWitness, row: Row, class: Class) -> ExpWitness {
    let mut w = pw.clone();
    let (_, nc, row_lo) = ex.blocks()[row.b];
    let s_row = row_lo + row.r;
    let x = |c: usize| row.x(nc, c);
    let one = B::from(1u64);
    let hw = &mut w.heads[row.h];
    let shift = |hw: &mut ExpHeadWit, up: bool| {
        if up {
            hw.smax[s_row] += one;
        } else {
            hw.smax[s_row] -= one;
        }
        let bw = &mut hw.blocks[row.b];
        for c in 0..1usize << nc {
            let u = u_of(ex, bw, x(c));
            match (up, u) {
                (true, _) => set_u(ex, bw, x(c), u + 1),
                (false, 0) => {}
                (false, _) => set_u(ex, bw, x(c), u - 1),
            }
        }
    };
    match class {
        Class::MaskedAtt => {
            let bw = &mut hw.blocks[row.b];
            bw.att[x(row.star)] = 0;
            bw.att[x(row.masked)] = 1;
        }
        Class::MaskedAttU0 => {
            let bw = &mut hw.blocks[row.b];
            bw.att[x(row.star)] = 0;
            bw.att[x(row.masked)] = 1;
            set_u(ex, bw, x(row.masked), 0);
        }
        Class::TwoMinusOne => {
            let bw = &mut hw.blocks[row.b];
            bw.att[x(row.star)] = 2;
            bw.att[x(row.tie)] = crate::fasr_next::field::P - 1;
        }
        Class::OneOne => hw.blocks[row.b].att[x(row.tie)] = 1,
        Class::NoAtt => hw.blocks[row.b].att[x(row.star)] = 0,
        Class::SmaxUp => shift(hw, true),
        Class::SmaxUpNoAtt => {
            shift(hw, true);
            hw.blocks[row.b].att[x(row.star)] = 0;
        }
        Class::SmaxDownWrap | Class::SmaxDownLie => {
            // Every u = 0 cell of the row (the max, the tie, any other tie).
            let zeros: Vec<usize> = {
                let bw = &hw.blocks[row.b];
                (0..1usize << nc)
                    .filter(|&c| u_of(ex, bw, x(c)) == 0)
                    .collect()
            };
            shift(hw, false);
            let bw = &mut hw.blocks[row.b];
            bw.att[x(row.star)] = 0;
            bw.att[x(row.near)] = 1;
            if class == Class::SmaxDownWrap {
                let p1 = crate::fasr_next::field::P - 1;
                for c in zeros {
                    // u = -1: lo = p - 1, hi = 0; Y_lo files it at (p - 1) mod 2^LB.
                    bw.lo[x(c)] = p1;
                    bw.hi[x(c)] = 0;
                    bw.a[x(c)] = ex.tab[(p1 % (1u64 << ex.lb)) as usize];
                    bw.bz[x(c)] = one;
                }
            }
        }
    }
    w
}

/// Field-level violations of block `(h, b)`: `[rows with sum att != 1,
/// cells with att u != 0, att mm != 0, att(att - 1) != 0, rows with
/// sum e != D_b]`.
pub(super) fn e3_violations(ex: &ExpLayer, ew: &ExpWitness, h: usize, b: usize) -> [usize; 5] {
    let blk = ex.blocks()[b];
    let (nr, nc, _) = blk;
    let bw = &ew.heads[h].blocks[b];
    let mm = exp_prove::mask_col(blk);
    let (zero, one) = (B::from(0u64), B::from(1u64));
    let two_lb = B::from(1u64 << ex.lb);
    let mut v = [0usize; 5];
    for r in 0..1usize << nr {
        let (mut sa, mut se) = (zero, zero);
        for c in 0..1usize << nc {
            let x = (r << nc) + c;
            let att = B::from(bw.att[x]);
            let u = B::from(bw.lo[x]) + two_lb * B::from(bw.hi[x]);
            sa += att;
            se += (one - mm[x]) * bw.a[x] * bw.bz[x];
            v[1] += (att * u != zero) as usize;
            v[2] += (att * mm[x] != zero) as usize;
            v[3] += (att * att - att != zero) as usize;
        }
        v[0] += (sa != one) as usize;
        v[4] += (se != B::from(ex.d[h][b][r])) as usize;
    }
    v
}

/// The refusal place of a class at E3: round 0 (or E4) of block `flat`.
fn assert_e3(r: &Result<(), Option<Site>>, adaptive: bool, flat: usize, name: &str) {
    let (site, at) = if adaptive {
        (Site::ExpFinal, "last absorb sc/finals, last squeeze sc/ch")
    } else {
        (
            Site::ScRoundSum,
            "last absorb sc/round, last squeeze exp/batch",
        )
    };
    assert_eq!(*r, Err(Some(site)), "{name}");
    let got = WHERE.with(|w| w.borrow().clone());
    assert!(got.starts_with(at), "{name}: refused at {got}");
    let nb = N_BATCH.with(|c| c.get());
    assert_eq!(nb, 6 * (flat + 1), "{name}: refused in block {flat}");
}

/// Every class on the standard slice at field `C` (or class number `only`,
/// the honest twin with class 0); returns the lines run.
fn run_classes<C: ChallengeField>(k: usize, only: Option<usize>) -> usize {
    let (st, ew) = std_slice();
    let ex0 = st.exp.as_ref().unwrap().clone();
    let row = pick_row(&ex0, &ew);
    let pw = plant(&ex0, &ew, row);
    let pst = restate(&st, &pw);
    let ex = pst.exp.as_ref().unwrap();
    let flat = row.h * ex.blocks().len() + row.b;
    assert_eq!(e3_violations(ex, &pw, row.h, row.b), [0; 5], "planted twin");
    if only.map_or(true, |o| o == 0) {
        let r = run_e::<C>(&pst, &pw, Cheat::default(), None);
        println!("TWIN exp E3 planted row (k = {k}): {r:?}");
        assert_eq!(r, Ok(()), "honest twin with a tie and a near tie, k = {k}");
    }
    let mut n = 0;
    for (ci, class) in CLASSES.into_iter().enumerate() {
        if only.is_some_and(|o| o != ci) {
            continue;
        }
        let fw = forge_class(ex, &pw, row, class);
        let fst = restate(&pst, &fw);
        let fex = fst.exp.as_ref().unwrap();
        let viol = e3_violations(fex, &fw, row.h, row.b);
        assert_eq!(viol, class.violations(), "{}: violations", class.name());
        let name = format!("exp E3 {} (k = {k})", class.name());
        match class.want() {
            Want::E3 => {
                for adaptive in [false, true] {
                    let cheat = Cheat {
                        exp_fit: adaptive.then_some((row.h, row.b)),
                        ..Default::default()
                    };
                    let how = if adaptive { "adaptive" } else { "honest" };
                    let nm = format!("{name}, {how} continuation");
                    let r = run_e::<C>(&fst, &fw, cheat, None);
                    report(&nm, &r);
                    assert_e3(&r, adaptive, flat, &nm);
                    let site = if adaptive {
                        Site::ExpFinal
                    } else {
                        Site::ScRoundSum
                    };
                    let _g = mutate(site);
                    let r = run_e::<C>(&fst, &fw, cheat, None);
                    println!("KILL {nm}, {site:?} off: {r:?}");
                    assert_eq!(r, Ok(()), "{nm}: the site is load-bearing");
                    n += 1;
                }
            }
            Want::Ls => {
                let r = run_e::<C>(&fst, &fw, Cheat::default(), None);
                report(&name, &r);
                assert_eq!(r, Err(Some(Site::ExpLsIdentity)), "{name}");
                let _g = mutate(Site::ExpLsIdentity);
                let r = run_e::<C>(&fst, &fw, Cheat::default(), None);
                println!("KILL {name}, ExpLsIdentity off: {r:?}");
                assert_eq!(r, Ok(()), "{name}: the site is load-bearing");
                n += 1;
            }
            Want::Binder => {
                let r = run_e::<C>(&fst, &fw, Cheat::default(), None);
                println!("SLICE {name}: {r:?} (binder downstream, see full_layer)");
                assert_eq!(r, Ok(()), "{name}: only the scores matmul sees it");
                n += 1;
            }
        }
    }
    n
}

/// The runs of class `ci` in `run_classes`: 2 continuations of an E3 class, else 1.
fn class_runs(ci: usize) -> usize {
    match CLASSES[ci].want() {
        Want::E3 => 2,
        _ => 1,
    }
}

/// Class `ci` at field `C` (1 of the 18 tests below).
fn e3_class<C: ChallengeField>(k: usize, ci: usize) {
    assert_eq!(CLASSES.len(), E3_CLASS_KEYS.len(), "every E3 class has its tests");
    let n = run_classes::<C>(k, Some(ci));
    println!("E3 CLASS {} k = {k}: {n} runs", E3_CLASS_KEYS[ci]);
    assert_eq!(n, class_runs(ci));
}

/// The classes of `CLASSES` by their `{:?}` name, in order (the split tests
/// below take 1 each; `run_bound_classes_sel` checks the list).
const E3_CLASS_KEYS: [&str; 9] = [
    "MaskedAtt",
    "MaskedAttU0",
    "TwoMinusOne",
    "OneOne",
    "NoAtt",
    "SmaxUp",
    "SmaxUpNoAtt",
    "SmaxDownWrap",
    "SmaxDownLie",
];

#[test]
fn the_e3_class_tables_and_run_counts_equal_the_former_totals() {
    let all: Vec<String> = CLASSES.iter().map(|c| format!("{c:?}")).collect();
    assert_eq!(all, E3_CLASS_KEYS);
    let runs: usize = (0..CLASSES.len()).map(class_runs).sum();
    assert_eq!(runs, 16, "the former test's 16 runs per field");
}

#[test]
fn forgery_e3_class_masked_att_is_refused_k2() {
    e3_class::<E>(2, 0);
}

#[test]
fn forgery_e3_class_masked_att_u0_is_refused_k2() {
    e3_class::<E>(2, 1);
}

#[test]
fn forgery_e3_class_two_minus_one_is_refused_k2() {
    e3_class::<E>(2, 2);
}

#[test]
fn forgery_e3_class_one_one_is_refused_k2() {
    e3_class::<E>(2, 3);
}

#[test]
fn forgery_e3_class_no_att_is_refused_k2() {
    e3_class::<E>(2, 4);
}

#[test]
fn forgery_e3_class_smax_up_is_refused_k2() {
    e3_class::<E>(2, 5);
}

#[test]
fn forgery_e3_class_smax_up_no_att_is_refused_k2() {
    e3_class::<E>(2, 6);
}

#[test]
fn forgery_e3_class_smax_down_wrap_is_refused_k2() {
    e3_class::<E>(2, 7);
}

#[test]
fn forgery_e3_class_smax_down_lie_is_refused_k2() {
    e3_class::<E>(2, 8);
}

#[test]
fn forgery_e3_class_masked_att_is_refused_k3() {
    e3_class::<Gl3>(3, 0);
}

#[test]
fn forgery_e3_class_masked_att_u0_is_refused_k3() {
    e3_class::<Gl3>(3, 1);
}

#[test]
fn forgery_e3_class_two_minus_one_is_refused_k3() {
    e3_class::<Gl3>(3, 2);
}

#[test]
fn forgery_e3_class_one_one_is_refused_k3() {
    e3_class::<Gl3>(3, 3);
}

#[test]
fn forgery_e3_class_no_att_is_refused_k3() {
    e3_class::<Gl3>(3, 4);
}

#[test]
fn forgery_e3_class_smax_up_is_refused_k3() {
    e3_class::<Gl3>(3, 5);
}

#[test]
fn forgery_e3_class_smax_up_no_att_is_refused_k3() {
    e3_class::<Gl3>(3, 6);
}

#[test]
fn forgery_e3_class_smax_down_wrap_is_refused_k3() {
    e3_class::<Gl3>(3, 7);
}

#[test]
fn forgery_e3_class_smax_down_lie_is_refused_k3() {
    e3_class::<Gl3>(3, 8);
}

/// The masked scaled block `score 2^-f - 2^26 mm` of the honest witness `tw`
/// (spec 9.7 R-g): the truth a block's binder holds.
pub(in crate::fasr_next::harness) fn block_truth(ex: &ExpLayer, tw: &ExpWitness, h: usize, b: usize) -> Vec<B> {
    let blk = ex.blocks()[b];
    let (nr, nc, row_lo) = blk;
    let bw = &tw.heads[h].blocks[b];
    let mm = exp_prove::mask_col(blk);
    let inv2f = crate::wide::pow2::<B>(-(ex.frac as i32));
    let (off, m26) = (B::from(1u64 << ex.span), B::from(1u64 << 26));
    (0..1usize << (nr + nc))
        .map(|x| {
            let u = B::from(bw.lo[x]) + B::from(1u64 << ex.lb) * B::from(bw.hi[x]);
            let sm = tw.heads[h].smax[row_lo + (x >> nc)];
            (sm - u + off * mm[x]) * inv2f - m26 * mm[x]
        })
        .collect()
}

/// A slice whose E5 claims each meet a block binder on the chain (a
/// selector of the honest block, generic over `C`). `Err(None)` = the binder
/// refused; `Err(Some(site))` = the slice refused.
fn run_bound<C: ChallengeField>(
    st: &LayerStmt,
    fw: &ExpWitness,
    tw: &ExpWitness,
    cheat: Cheat,
    kill: Option<Site>,
) -> Result<(), Option<Site>> {
    run_bound_t::<C>(st, fw, tw, cheat, kill, false, None)
}

thread_local! {
    /// Why the last block binder refused (round sum or final product).
    pub(super) static BINDER_WHY: std::cell::RefCell<String> =
        const { std::cell::RefCell::new(String::new()) };
}

/// What the prover half of [`run_bound_t`] leaves for the verifier, so a
/// forgery, its kill, and any post-prove tamper share 1 proof.
pub(super) struct BoundProved<'a, C: ChallengeField> {
    st: &'a LayerStmt,
    fw: &'a ExpWitness,
    tw: &'a ExpWitness,
    cheat: Cheat,
    inner: Option<BoundInner<C>>,
    state: (u128, u8, u64),
    asked: u128,
}

struct BoundInner<C: ChallengeField> {
    prods: Vec<Vec<crate::fasr_next::harness::tests::composed::Prod<C>>>,
    ph: Phase1,
    ecl: Vec<CastClaim<C>>,
    proofs: Vec<crate::fasr_next::harness::tests::composed::ProdProof<C>>,
    pr: LayerProof<C>,
    mark: (usize, usize),
}

pub(super) fn run_bound_prove<'a, C: ChallengeField>(
    st: &'a LayerStmt,
    fw: &'a ExpWitness,
    tw: &'a ExpWitness,
    cheat: Cheat,
) -> BoundProved<'a, C> {
    let state = crate::fasr_next::site::mutation_state();
    crate::fasr_next::site::reset_on_asked();
    let inner = bound_prove_inner::<C>(st, fw, tw, cheat);
    let asked = crate::fasr_next::site::on_asked();
    BoundProved { st, fw, tw, cheat, inner: Some(inner), state, asked }
}

fn bound_prove_inner<C: ChallengeField>(
    st: &LayerStmt,
    fw: &ExpWitness,
    tw: &ExpWitness,
    cheat: Cheat,
) -> BoundInner<C> {
    use crate::fasr_next::cast_exact::BodyEvent;
    use crate::fasr_next::harness::prove_layer_hooked;
    use crate::fasr_next::harness::tests::composed::{Mm, prove_prod, selector};
    let ex = st.exp.as_ref().unwrap();
    let prods: Vec<Vec<_>> = (0..ex.heads())
        .map(|h| {
            (0..ex.blocks().len())
                .map(|b| {
                    let (nr, nc, _) = ex.blocks()[b];
                    selector::<C>(nr + nc, nr, &block_truth(ex, tw, h, b), C::one())
                })
                .collect()
        })
        .collect();
    let mut ph = phase1_c(st, &[], &[], Some(fw), &cheat);
    let mut ecl = exp_claims::<C>(ex, fw);
    if let Some((h, add)) = cheat.exp_claim_add {
        ecl[h].y += C::from(add);
    }
    let mut pch = chain_for(C::FIELD_ID, st.policy);
    if cheat.exp_order == ExpOrder::IndexRootLate {
        let ids = ph.exp_ids.clone();
        absorb_p2_skip(st, &ph, &ids, &mut pch);
    } else {
        absorb_p2(st, &ph, &mut pch);
    }
    let mut proofs = Vec::new();
    let mut phook = |ev: BodyEvent<'_, C>, ch: &mut dyn FsChain| {
        if let BodyEvent::ExpBlock(h, b, c) = ev {
            let mut ch = ch;
            proofs.push(prove_prod(&prods[h][b], c, Mm::Honest, &mut ch));
        }
    };
    let pr = prove_layer_hooked(
        st,
        &mut ph,
        &[],
        &[],
        Some(fw),
        &[],
        &[],
        &ecl,
        cheat,
        &mut pch,
        &mut phook,
    );
    let mark = (ph.oracle.log.len(), ph.oracle.claims.len());
    BoundInner { prods, ph, ecl, proofs, pr, mark }
}

impl<C: ChallengeField> BoundProved<'_, C> {
    pub(super) fn verify(
        &mut self,
        kill: Option<Site>,
        kill_binder: bool,
        tamper: Option<XTamper<C>>,
    ) -> Result<(), Option<Site>> {
        use crate::fasr_next::cast_exact::{BodyEvent, verify_layer_hooked};
        use crate::fasr_next::harness::tests::composed::verify_prod;
        let now = crate::fasr_next::site::mutation_state();
        let (t, a) = (self.state.1, self.state.2);
        let reuse = now.1 == t && now.2 == a && (now.0 ^ self.state.0) & self.asked == 0;
        if !reuse {
            self.inner = None;
            *self = run_bound_prove(self.st, self.fw, self.tw, self.cheat);
        }
        let st = self.st;
        let BoundInner { prods, ph, ecl, proofs, pr: pr0, mark } =
            self.inner.as_mut().expect("the prover half");
        ph.oracle.log.truncate(mark.0);
        ph.oracle.claims.truncate(mark.1);
        let mut pr = pr0.clone();
        let (mut vcl, mut vst) = (ecl.clone(), st.clone());
        if let Some(t) = tamper {
            t(&mut pr, &mut vcl, &mut vst);
        }
        let edit = ORACLE_EDIT.with(|e| e.get());
        if let Some((id, x)) = edit {
            ph.oracle.msgs.get_mut(&id).expect("an edited commitment exists").0[x] += B::from(1u64);
        }
        let mut vch = chain_for(C::FIELD_ID, st.policy);
        absorb_p2(st, ph, &mut vch);
        let (mut k, mut bound) = (0usize, false);
        let mut vhook = |ev: BodyEvent<'_, C>, ch: &mut dyn FsChain| -> Option<()> {
            let BodyEvent::ExpBlock(h, b, c) = ev else {
                return Some(());
            };
            let _keep = crate::fasr_next::site::suspend();
            let _off = kill_binder.then(|| mutate(Site::ScRoundSum));
            let mut ch = ch;
            let r = verify_prod(&prods[h][b], c, proofs.get(k)?, &mut ch);
            k += 1;
            bound |= r.is_err();
            if let Err(e) = &r {
                BINDER_WHY.with(|w| *w.borrow_mut() = e.clone());
            }
            r.ok()
        };
        let _off = kill.map(mutate);
        clear_reject();
        let r = verify_layer_hooked(
            &vst,
            &[],
            &[],
            &vcl,
            &pr,
            &mut vch,
            &mut ph.oracle,
            &mut vhook,
        );
        if let Some((id, x)) = edit {
            ph.oracle.msgs.get_mut(&id).expect("an edited commitment exists").0[x] -= B::from(1u64);
        }
        match r {
            Some(_) => Ok(()),
            None if bound => Err(None),
            None => Err(Some(last_reject().expect("a named slice refusal"))),
        }
    }
}

/// [`run_bound`] with a message tamper, the caller's claim cheat, the
/// prover's late index roots, and `kill_binder` (the binder's round sum off).
pub(super) fn run_bound_t<C: ChallengeField>(
    st: &LayerStmt,
    fw: &ExpWitness,
    tw: &ExpWitness,
    cheat: Cheat,
    kill: Option<Site>,
    kill_binder: bool,
    tamper: Option<XTamper<C>>,
) -> Result<(), Option<Site>> {
    run_bound_prove::<C>(st, fw, tw, cheat).verify(kill, kill_binder, tamper)
}

/// The 9 classes with block binders on a planted statement `pst`, `pw`.
pub(super) fn run_bound_classes_at<C: ChallengeField>(
    k: usize,
    shape: &str,
    pst: &LayerStmt,
    pw: &ExpWitness,
    row: Row,
) -> usize {
    run_bound_classes_sel::<C>(k, shape, pst, pw, row, None)
}

/// [`run_bound_classes_at`] for the 1 class whose `{:?}` name is `sel.0`,
/// after a check that the class list equals the table `sel.1` (no class
/// dropped or added by the split); the twin runs with the table's 1st class.
pub(super) fn run_bound_classes_sel<C: ChallengeField>(
    k: usize,
    shape: &str,
    pst: &LayerStmt,
    pw: &ExpWitness,
    row: Row,
    sel: Option<(&str, &[&str])>,
) -> usize {
    if let Some((key, keys)) = sel {
        let all: Vec<String> = CLASSES.iter().map(|c| format!("{c:?}")).collect();
        assert_eq!(all, keys, "the E3 case table equals the class list");
        assert!(keys.contains(&key), "class {key} exists");
    }
    let ex = pst.exp.as_ref().unwrap();
    if sel.map_or(true, |(key, keys)| key == keys[0]) {
        let r = run_bound::<C>(pst, pw, pw, Cheat::default(), None);
        println!("TWIN {shape}exp E3 planted row, block binders (k = {k}): {r:?}");
        assert_eq!(r, Ok(()));
    }
    let mut n = 0;
    for (ci, class) in CLASSES.into_iter().enumerate() {
        if !in_shard(ci) || sel.is_some_and(|(key, _)| format!("{class:?}") != key) {
            continue;
        }
        let fw = forge_class(ex, pw, row, class);
        let fst = restate(pst, &fw);
        let name = format!(
            "{shape}exp E3 composed with block binders {} (k = {k})",
            class.name()
        );
        let (want, kill): (Result<(), Option<Site>>, Option<Site>) = match class.want() {
            Want::E3 => (Err(Some(Site::ScRoundSum)), Some(Site::ScRoundSum)),
            Want::Ls => (Err(Some(Site::ExpLsIdentity)), Some(Site::ExpLsIdentity)),
            Want::Binder => (Err(None), None),
        };
        let mut bp = run_bound_prove::<C>(&fst, &fw, pw, Cheat::default());
        let r = bp.verify(None, false, None);
        let v = match &r {
            Ok(()) => "ACCEPTED".to_string(),
            Err(None) => "REJECTED at the block binder (slice ACCEPT)".to_string(),
            Err(Some(s)) => format!("REJECTED at {s:?} (slice)"),
        };
        println!("FORGERY {name}: {v}");
        assert_eq!(r, want, "{name}");
        if let Some(site) = kill {
            let r = bp.verify(Some(site), false, None);
            println!("KILL {name}, {site:?} off in the slice: {r:?}");
            if class != Class::MaskedAttU0 {
                assert_eq!(r, Ok(()), "{name}: the only defence");
            } else {
                assert_eq!(r, Err(None), "{name}: the binder is a 2nd defence");
            }
        }
        n += 1;
    }
    println!("E3 {shape}classes (k = {k}): {} classes, {n} run in this shard", CLASSES.len());
    n
}

/// Class `ci` composed with block binders at field `C` (1 of the 18 tests below).
fn e3_bound_class<C: ChallengeField>(k: usize, ci: usize) {
    let (st, ew) = std_slice();
    let ex0 = st.exp.as_ref().unwrap().clone();
    let row = pick_row(&ex0, &ew);
    let pw = plant(&ex0, &ew, row);
    let pst = restate(&st, &pw);
    let n = run_bound_classes_sel::<C>(k, "", &pst, &pw, row, Some((E3_CLASS_KEYS[ci], &E3_CLASS_KEYS[..])));
    assert_eq!(n, 1);
}

#[test]
fn forgery_e3_class_masked_att_composed_with_block_binders_k2() {
    e3_bound_class::<E>(2, 0);
}

#[test]
fn forgery_e3_class_masked_att_u0_composed_with_block_binders_k2() {
    e3_bound_class::<E>(2, 1);
}

#[test]
fn forgery_e3_class_two_minus_one_composed_with_block_binders_k2() {
    e3_bound_class::<E>(2, 2);
}

#[test]
fn forgery_e3_class_one_one_composed_with_block_binders_k2() {
    e3_bound_class::<E>(2, 3);
}

#[test]
fn forgery_e3_class_no_att_composed_with_block_binders_k2() {
    e3_bound_class::<E>(2, 4);
}

#[test]
fn forgery_e3_class_smax_up_composed_with_block_binders_k2() {
    e3_bound_class::<E>(2, 5);
}

#[test]
fn forgery_e3_class_smax_up_no_att_composed_with_block_binders_k2() {
    e3_bound_class::<E>(2, 6);
}

#[test]
fn forgery_e3_class_smax_down_wrap_composed_with_block_binders_k2() {
    e3_bound_class::<E>(2, 7);
}

#[test]
fn forgery_e3_class_smax_down_lie_composed_with_block_binders_k2() {
    e3_bound_class::<E>(2, 8);
}

#[test]
fn forgery_e3_class_masked_att_composed_with_block_binders_k3() {
    e3_bound_class::<Gl3>(3, 0);
}

#[test]
fn forgery_e3_class_masked_att_u0_composed_with_block_binders_k3() {
    e3_bound_class::<Gl3>(3, 1);
}

#[test]
fn forgery_e3_class_two_minus_one_composed_with_block_binders_k3() {
    e3_bound_class::<Gl3>(3, 2);
}

#[test]
fn forgery_e3_class_one_one_composed_with_block_binders_k3() {
    e3_bound_class::<Gl3>(3, 3);
}

#[test]
fn forgery_e3_class_no_att_composed_with_block_binders_k3() {
    e3_bound_class::<Gl3>(3, 4);
}

#[test]
fn forgery_e3_class_smax_up_composed_with_block_binders_k3() {
    e3_bound_class::<Gl3>(3, 5);
}

#[test]
fn forgery_e3_class_smax_up_no_att_composed_with_block_binders_k3() {
    e3_bound_class::<Gl3>(3, 6);
}

#[test]
fn forgery_e3_class_smax_down_wrap_composed_with_block_binders_k3() {
    e3_bound_class::<Gl3>(3, 7);
}

#[test]
fn forgery_e3_class_smax_down_lie_composed_with_block_binders_k3() {
    e3_bound_class::<Gl3>(3, 8);
}
