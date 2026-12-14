//! The staged prover and verifier (spec 1.2.1) in the proof's unit order
//! (spec 9.7 R-f (1)): per head the requant, then the exp head; the casts
//! after. The slice order (table order) is a different transcript.

use super::*;
use crate::fasr_next::cast_exact::{LayerV, Unit};
use crate::fasr_next::field::gl3::Gl3;
use crate::fasr_next::harness::LayerP;

/// How the verifier reads the proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Read {
    /// `LayerV` in the given order (P2 absorbed by the caller first).
    Staged,
    /// The one-shot verifier, table order.
    Table,
    /// `LayerV::begin_with_p2` (P2 through the O-14 guard); both sides
    /// leave out the P2 root of commitment position `.0` if set.
    P2(Option<usize>),
    /// The split API: `LayerV::p2` at `v_p2`, `LayerP2::begin` at the first
    /// unit. `Some(pos)`: both sides absorb the root of position `pos` late,
    /// after a challenge on the chain (a head that squeezes before P2 ends).
    Split(Option<usize>),
}

/// Harness-only tag of a challenge drawn between P2 and the first unit.
const D2_HEAD: crate::fasr_next::fs::Tag = crate::fasr_next::fs::Tag::new(b"d2/head");

fn run_order<C: ChallengeField>(order: &[Unit], read: Read) -> Option<()> {
    run_order_v::<C>(order, order, read)
}

/// A mixed slice: statement, cast and requant witnesses, exp witness.
pub(super) type Mixed = (LayerStmt, Vec<CastWitness>, Vec<ReqWitness>, ExpWitness);

thread_local! {
    /// The slice the staged runs use (none: [`mixed_slice`], toy exp heads).
    static MIXED: std::cell::RefCell<Option<std::rc::Rc<Mixed>>> = const { std::cell::RefCell::new(None) };
}

fn slice_now() -> std::rc::Rc<Mixed> {
    MIXED.with(|m| m.borrow().clone()).unwrap_or_else(|| {
        let (st, w, r, e, _, _) = mixed_slice();
        std::rc::Rc::new((st, w, r, e))
    })
}

/// The 2 casts and 1 requant head per exp head of [`mixed_slice`] around
/// the exp heads of `ex` (requant rows = the exp rows, 2 columns per row).
pub(super) fn mixed_around(ex: ExpLayer, ew: ExpWitness) -> Mixed {
    use crate::fasr_next::cast_exact::CastInst;
    let (st0, wits, _, _, _, _) = mixed_slice();
    let n = ex.log_s as u32 + 1;
    let reqs: Vec<ReqInst> = (0..ex.heads())
        .map(|h| ReqInst {
            p: ReqParams {
                head: h as u16,
                n_vars: n,
                ..st0.reqs[0].p
            },
            row_vars: ex.log_s as u32,
            d: ex.d_rows(h),
        })
        .collect();
    let rws: Vec<ReqWitness> = reqs
        .iter()
        .map(|ri| {
            let z: Vec<i128> = (0..1i128 << n).map(|x| x * 37 - 300).collect();
            req_witness(ri, rt_t(), &z, &ri.d, &|_, z, d| honest_sigma_m(z, d))
        })
        .collect();
    let casts: Vec<CastInst> = st0.casts.clone();
    let st = LayerStmt {
        reqs,
        exp: Some(ex),
        casts,
        ..st0
    };
    (st, wits, rws, ew)
}

/// The keys of the 6 cases of each field, in run order.
pub(super) const ORDER_CASE_KEYS: [&str; 6] =
    ["p2_root_first", "p2_root_last", "split_root_first", "split_root_last", "drop_exp_unit_0", "drop_exp_unit_1"];

/// The 3 order families (P2 without a root, a late P2 root through the
/// split API, an exp unit's opening frames dropped on both sides) on `m`
/// at each field of `ks`, each with its kill; lines named with `pre`. Runs
/// the cases whose keys are in `sel.0`, after a check
/// that the case keys equal the split's table `sel.1` (no case dropped or
/// added); the honest reads of a field run with the table's 1st case.
/// Returns the failures.
pub(super) fn order_families_sel(
    m: Mixed,
    pre: &str,
    ks: &[usize],
    sel: Option<(&[&str], &[&str])>,
) -> Vec<String> {
    use crate::fasr_next::site::{UnitKind, set_drop};
    let st = m.0.clone();
    MIXED.with(|c| *c.borrow_mut() = Some(std::rc::Rc::new(m)));
    let order = rf1_order(&st);
    let n = crate::fasr_next::cast_exact::commit_ids(&st).unwrap().len();
    let mut fails = Vec::new();
    for &k in ks {
        if sel.map_or(true, |(pick, keys)| pick.contains(&keys[0])) {
            let hon = match k {
                2 => {
                    let mut op = run_order_prove::<E>(&order, Read::Staged);
                    [Read::Staged, Read::P2(None), Read::Split(None)]
                        .map(|r| op.verify(&order, r) == Some(()))
                }
                _ => {
                    let mut op = run_order_prove::<Gl3>(&order, Read::Staged);
                    [Read::Staged, Read::P2(None), Read::Split(None)]
                        .map(|r| op.verify(&order, r) == Some(()))
                }
            };
            println!("HONEST {pre}staged, P2 through the guard, split API (k = {k}): {hon:?}");
            if hon.contains(&false) {
                fails.push(format!("honest k = {k}"));
            }
        }
        let mut cases: Vec<(String, Read, Option<(UnitKind, usize)>)> = Vec::new();
        for pos in [0, n - 1] {
            cases.push((format!("P2 without the root at position {pos} on both sides"), Read::P2(Some(pos)), None));
        }
        for pos in [0, n - 1] {
            cases.push((
                format!("P2 root at position {pos} absorbed after a challenge, split API"),
                Read::Split(Some(pos)),
                None,
            ));
        }
        for (kind, idx) in [(UnitKind::Exp, 0), (UnitKind::Exp, 1)] {
            let nm = format!("absorb dropped: the opening frames of {kind:?} unit {idx} on both sides");
            cases.push((nm, Read::Staged, Some((kind, idx))));
        }
        assert_eq!(cases.len(), ORDER_CASE_KEYS.len());
        if let Some((pick, keys)) = sel {
            assert_eq!(ORDER_CASE_KEYS, keys, "the order case table equals the case list");
            let mut i = 0;
            cases.retain(|_| {
                i += 1;
                pick.contains(&ORDER_CASE_KEYS[i - 1])
            });
            assert_eq!(cases.len(), pick.len(), "each selected key names 1 case");
        }
        for (nm, read, drop) in cases {
            let name = format!("{pre}{nm} (k = {k})");
            set_drop(drop);
            let (r, site, kv) = match k {
                2 => {
                    let mut op = run_order_prove::<E>(&order, read);
                    let r = op.verify(&order, read);
                    let site = last_reject();
                    let kv = {
                        let _g = mutate(Site::TranscriptOrder);
                        op.verify(&order, read)
                    };
                    (r, site, kv)
                }
                _ => {
                    let mut op = run_order_prove::<Gl3>(&order, read);
                    let r = op.verify(&order, read);
                    let site = last_reject();
                    let kv = {
                        let _g = mutate(Site::TranscriptOrder);
                        op.verify(&order, read)
                    };
                    (r, site, kv)
                }
            };
            set_drop(None);
            let ok = (r, site) == (None, Some(Site::TranscriptOrder));
            println!(
                "FORGERY {name}: refused at {site:?} (expected: TranscriptOrder){}",
                if ok { "" } else { " WRONG SITE" }
            );
            let okk = kv == Some(());
            println!(
                "KILL {name}, TranscriptOrder off: {} [{kv:?}]",
                if okk { "the layer accepts (the only defence)" } else { "UNEXPECTED" }
            );
            if !(ok && okk) {
                fails.push(name);
            }
        }
    }
    MIXED.with(|c| *c.borrow_mut() = None);
    fails
}

/// The toy slice through [`order_families_sel`] (the Mac twin of the box
/// run): case `sel` at field `k` (1 of the 12 tests below).
fn toy_order(k: usize, sel: &[&str]) {
    let (st, w, r, e, _, _) = mixed_slice();
    let fails = order_families_sel((st, w, r, e), "toy mixed slice: ", &[k], Some((sel, &ORDER_CASE_KEYS[..])));
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
fn the_order_family_p2_root_first_holds_on_the_toy_mixed_slice_k2() {
    toy_order(2, &["p2_root_first"]);
}

#[test]
fn the_order_family_p2_root_last_holds_on_the_toy_mixed_slice_k2() {
    toy_order(2, &["p2_root_last"]);
}

#[test]
fn the_order_family_split_root_first_holds_on_the_toy_mixed_slice_k2() {
    toy_order(2, &["split_root_first"]);
}

#[test]
fn the_order_family_split_root_last_holds_on_the_toy_mixed_slice_k2() {
    toy_order(2, &["split_root_last"]);
}

#[test]
fn the_order_family_drop_exp_unit_0_holds_on_the_toy_mixed_slice_k2() {
    toy_order(2, &["drop_exp_unit_0"]);
}

#[test]
fn the_order_family_drop_exp_unit_1_holds_on_the_toy_mixed_slice_k2() {
    toy_order(2, &["drop_exp_unit_1"]);
}

#[test]
fn the_order_family_p2_root_first_holds_on_the_toy_mixed_slice_k3() {
    toy_order(3, &["p2_root_first"]);
}

#[test]
fn the_order_family_p2_root_last_holds_on_the_toy_mixed_slice_k3() {
    toy_order(3, &["p2_root_last"]);
}

#[test]
fn the_order_family_split_root_first_holds_on_the_toy_mixed_slice_k3() {
    toy_order(3, &["split_root_first"]);
}

#[test]
fn the_order_family_split_root_last_holds_on_the_toy_mixed_slice_k3() {
    toy_order(3, &["split_root_last"]);
}

#[test]
fn the_order_family_drop_exp_unit_0_holds_on_the_toy_mixed_slice_k3() {
    toy_order(3, &["drop_exp_unit_0"]);
}

#[test]
fn the_order_family_drop_exp_unit_1_holds_on_the_toy_mixed_slice_k3() {
    toy_order(3, &["drop_exp_unit_1"]);
}

/// What the prover half of [`run_order_v`] leaves for the verifier, so honest
/// read variants (`Staged`/`P2(None)`/`Split(None)`), `TranscriptOrder` kills,
/// and same-prover-order checks share 1 proof.
struct OrderProved<C: ChallengeField> {
    order: Vec<Unit>,
    prove_read: Read,
    inner: Option<OrderInner<C>>,
    state: (u128, u8, u64),
    asked: u128,
}

struct OrderInner<C: ChallengeField> {
    st: LayerStmt,
    cl: Vec<CastClaim<C>>,
    rcl: Vec<CastClaim<C>>,
    ecl: Vec<CastClaim<C>>,
    ph: Phase1,
    skip: Vec<u32>,
    late: Option<(u32, crate::fasr_next::cast_exact::Root)>,
    pr: LayerProof<C>,
    p_digest: [u8; 32],
    mark: (usize, usize),
}

fn run_order_prove<C: ChallengeField>(order: &[Unit], read: Read) -> OrderProved<C> {
    let state = crate::fasr_next::site::mutation_state();
    crate::fasr_next::site::reset_on_asked();
    let inner = order_prove_inner::<C>(order, read);
    let asked = crate::fasr_next::site::on_asked();
    OrderProved {
        order: order.to_vec(),
        prove_read: read,
        inner: Some(inner),
        state,
        asked,
    }
}

fn order_prove_inner<C: ChallengeField>(order: &[Unit], read: Read) -> OrderInner<C> {
    let m = slice_now();
    let (st, wits, rws, ew) = (m.0.clone(), m.1.clone(), m.2.clone(), m.3.clone());
    let ex = st.exp.as_ref().unwrap();
    let cl: Vec<CastClaim<C>> = st
        .casts
        .iter()
        .zip(&wits)
        .enumerate()
        .map(|(i, (c, w))| {
            let r_out = pts(100 + i as u64, c.n());
            let val: Vec<C> = w
                .codes
                .iter()
                .map(|&k| C::from_base(embed_i128(c.table.rows[k].val as i128)))
                .collect();
            let inv = C::from_base(B::from(1u64 << c.p.q.f)).inverse().unwrap();
            CastClaim {
                y: inv * mle(&val, &r_out),
                r_out,
            }
        })
        .collect();
    let rcl: Vec<CastClaim<C>> = st
        .reqs
        .iter()
        .zip(&rws)
        .enumerate()
        .map(|(h, (ri, rw))| {
            let r_out = pts(200 + h as u64, ri.n());
            let two_s = pow2::<C>(rt_t() as i64);
            let q: Vec<C> = (0..1usize << ri.n())
                .map(|x| {
                    let c = |k: usize| C::from_base(rw.cols[k][x]);
                    (C::one() - c(0) - c(0)) * (c(1) + two_s * c(2))
                })
                .collect();
            CastClaim {
                y: pow2::<C>(-(ri.p.out_frac as i64)) * mle(&q, &r_out),
                r_out,
            }
        })
        .collect();
    let ecl = exp_claims::<C>(ex, &ew);
    let mut ph = phase1_x(&st, &wits, &rws, Some(&ew));
    let skip: Vec<u32> = match read {
        Read::P2(Some(pos)) | Read::Split(Some(pos)) => vec![ph.roots[pos].0],
        _ => Vec::new(),
    };
    let late = match read {
        Read::Split(Some(pos)) => Some(ph.roots[pos]),
        _ => None,
    };
    let mut pch = chain_for(C::FIELD_ID, 0);
    absorb_p2_skip(&st, &ph, &skip, &mut pch);
    if let Some((id, r)) = late {
        let _: C = C::challenge(&mut pch, D2_HEAD);
        absorb_root(id, &r, &mut pch);
    }
    let pr = {
        let mut lp = LayerP::begin(
            &st,
            &mut ph,
            &wits,
            &rws,
            Some(&ew),
            Cheat::default(),
            &mut pch,
        );
        for u in order {
            match *u {
                Unit::Cast(i) => {
                    lp.cast(i, &cl[i], &mut pch);
                }
                Unit::Req(h) => {
                    lp.req(h, &rcl[h], &mut pch);
                }
                Unit::Exp(h) => lp.exp_head(h, &ecl[h], &mut pch, &mut |_, _, _| {}),
            }
        }
        lp.finish(&mut pch)
    };
    let (p_digest, mark) = (pch.digest(), (ph.oracle.log.len(), ph.oracle.claims.len()));
    OrderInner {
        st,
        cl,
        rcl,
        ecl,
        ph,
        skip,
        late,
        pr,
        p_digest,
        mark,
    }
}

impl<C: ChallengeField> OrderProved<C> {
    fn verify(&mut self, vorder: &[Unit], read: Read) -> Option<()> {
        let now = crate::fasr_next::site::mutation_state();
        let (t, a) = (self.state.1, self.state.2);
        let reuse = now.1 == t && now.2 == a && (now.0 ^ self.state.0) & self.asked == 0;
        if !reuse {
            self.inner = None;
            *self = run_order_prove(&self.order, self.prove_read);
        }
        let OrderInner {
            st,
            cl,
            rcl,
            ecl,
            ph,
            skip,
            late,
            pr,
            p_digest,
            mark,
        } = self.inner.as_mut().expect("the prover half");
        ph.oracle.log.truncate(mark.0);
        ph.oracle.claims.truncate(mark.1);
        let mut vch = chain_for(C::FIELD_ID, 0);
        if !matches!(read, Read::P2(_) | Read::Split(_)) {
            absorb_p2(st, ph, &mut vch);
        }
        clear_reject();
        let p2f = Phase1Roots(ph.roots.clone(), ph.denom_at);
        let r = if read == Read::Table {
            verify_layer(st, cl, rcl, ecl, pr, &mut vch, &mut ph.oracle).map(|_| ())
        } else {
            (|| {
                let mut v = match read {
                    Read::P2(_) => {
                        let mut p2 = |ch: &mut dyn FsChain| p2f.absorb(st, skip, ch);
                        LayerV::begin_with_p2(st, pr, &mut vch, &mut p2)?
                    }
                    Read::Split(_) => {
                        let mut p2 = |ch: &mut dyn FsChain| p2f.absorb(st, skip, ch);
                        let mut lp2 = LayerV::<C, _>::p2(st, &mut vch, &mut p2)?;
                        if let Some((id, r)) = *late {
                            let mut ch = lp2.chain();
                            let _: C = C::challenge(&mut ch, D2_HEAD);
                            absorb_root(id, &r, &mut ch);
                        }
                        lp2.begin(pr)?
                    }
                    _ => LayerV::begin(st, pr, &mut vch)?,
                };
                for u in vorder {
                    match *u {
                        Unit::Cast(i) => {
                            v.cast(i, &cl[i], &mut ph.oracle)?;
                        }
                        Unit::Req(h) => {
                            v.req(h, &rcl[h], &mut ph.oracle)?;
                        }
                        Unit::Exp(h) => {
                            v.exp_head(h, &ecl[h], &mut ph.oracle, &mut |_, _, _| Some(()))?;
                        }
                    }
                }
                v.finish(&mut ph.oracle).map(|_| ())
            })()
        };
        if r.is_some() {
            assert_eq!(*p_digest, vch.digest(), "staged transcripts agree");
        }
        r
    }
}

/// The prover runs `order`; a staged verifier runs `vorder`.
fn run_order_v<C: ChallengeField>(order: &[Unit], vorder: &[Unit], read: Read) -> Option<()> {
    run_order_prove::<C>(order, read).verify(vorder, read)
}

/// P2 frames of a phase 1, for a caller that runs them through the guard.
struct Phase1Roots(Vec<(u32, crate::fasr_next::cast_exact::Root)>, Option<usize>);

impl Phase1Roots {
    fn absorb(&self, st: &LayerStmt, skip: &[u32], ch: &mut dyn FsChain) {
        for (k, (id, r)) in self.0.iter().enumerate() {
            if self.1 == Some(k) {
                ch.absorb(EXP_DENOM, &denom_payload(st));
            }
            if !skip.contains(id) {
                let mut c = &mut *ch;
                absorb_root(*id, r, &mut c);
            }
        }
        if self.1 == Some(self.0.len()) {
            ch.absorb(EXP_DENOM, &denom_payload(st));
        }
        let tabs: Vec<_> = st.casts.iter().map(|c| &c.table).collect();
        let t = crate::fasr_next::cast_table::code_tables_payload(&tabs);
        ch.absorb(GLOBAL_CODE_TABLES, &t);
    }
}

#[test]
fn the_staged_layer_runs_in_the_proofs_unit_order_at_k2_and_k3() {
    let (st, ..) = mixed_slice();
    let order = rf1_order(&st);
    assert_ne!(order, st.units(), "R-f (1) order differs from table order");
    println!(
        "STAGED R-f (1) unit order: {order:?}; table order: {:?}",
        st.units()
    );
    // Prover and verifier in R-f (1) order: accepted.
    assert_eq!(run_order::<E>(&order, Read::Staged), Some(()), "k = 2");
    assert_eq!(run_order::<Gl3>(&order, Read::Staged), Some(()), "k = 3");
    // The same proof read in table order: another transcript, refused.
    let r = run_order::<E>(&order, Read::Table);
    println!(
        "ORDER staged proof in R-f (1) order read in table order: refused at {:?}",
        last_reject()
    );
    assert_eq!(r, None);
    assert_eq!(last_reject(), Some(Site::ScRoundSum), "transcripts fork");
    // Table order through the stages equals the one-shot verifier.
    assert_eq!(run_order::<E>(&st.units(), Read::Staged), Some(()));
    assert_eq!(run_order::<E>(&st.units(), Read::Table), Some(()));
}

/// RT c1exit_code Y1, Y4: P2 through the guard at field `C`.
fn p2_order_guard<C: ChallengeField>(k: usize) {
    let (st, ..) = mixed_slice();
    let order = rf1_order(&st);
    assert_eq!(run_order::<C>(&order, Read::P2(None)), Some(()), "honest P2 through the guard, k = {k}");
    let n = crate::fasr_next::cast_exact::commit_ids(&st).unwrap().len();
    for pos in [0, n / 2, n - 1] {
        let mut op = run_order_prove::<C>(&order, Read::P2(Some(pos)));
        let r = op.verify(&order, Read::P2(Some(pos)));
        let name = format!("P2 without the root at position {pos} on both sides (k = {k})");
        println!("FORGERY {name}: refused at {:?}", last_reject());
        assert_eq!((r, last_reject()), (None, Some(Site::TranscriptOrder)), "{name}");
        let kv = {
            let _g = mutate(Site::TranscriptOrder);
            op.verify(&order, Read::P2(Some(pos)))
        };
        println!("KILL {name}, TranscriptOrder off: {kv:?}");
        assert_eq!(kv, Some(()), "kill {name}");
    }
}

#[test]
fn p2_runs_through_the_order_guard_and_a_missing_root_is_refused_k2() {
    p2_order_guard::<E>(2);
}

#[test]
fn p2_runs_through_the_order_guard_and_a_missing_root_is_refused_k3() {
    p2_order_guard::<Gl3>(3);
}

/// RT c1exit2_code Y2: the split API (P2 at `v_p2`, the prologue at the
/// first unit) accepts with the same transcript as P2 before `begin`.
fn split_p2_late_root<C: ChallengeField>(k: usize) {
    let (st, ..) = mixed_slice();
    let order = rf1_order(&st);
    assert_eq!(run_order::<C>(&order, Read::Split(None)), Some(()), "split P2, k = {k}");
    let n = crate::fasr_next::cast_exact::commit_ids(&st).unwrap().len();
    for pos in [0, n - 1] {
        let mut op = run_order_prove::<C>(&order, Read::Split(Some(pos)));
        let r = op.verify(&order, Read::Split(Some(pos)));
        let name = format!("P2 root at position {pos} absorbed after a challenge, split API (k = {k})");
        println!("FORGERY {name}: refused at {:?}", last_reject());
        assert_eq!((r, last_reject()), (None, Some(Site::TranscriptOrder)), "{name}");
        let kv = {
            let _g = mutate(Site::TranscriptOrder);
            op.verify(&order, Read::Split(Some(pos)))
        };
        println!("KILL {name}, TranscriptOrder off: {kv:?}");
        assert_eq!(kv, Some(()), "kill {name}");
    }
}

#[test]
fn split_p2_api_accepts_and_a_late_p2_root_is_refused_k2() {
    split_p2_late_root::<E>(2);
}

#[test]
fn split_p2_api_accepts_and_a_late_p2_root_is_refused_k3() {
    split_p2_late_root::<Gl3>(3);
}

/// RT c1exit2_code Y5, soundness Y6 ("absorb dropped"): both sides drop the
/// 2 opening frames of one unit (params and claim, or claim and split), so
/// the transcripts agree and only the O-14 guard can see it: refused at
/// `TranscriptOrder`; with that site off, accepted. Per kind, the first and
/// the second unit of that kind; k = 2 and 3.
fn a_dropped_unit_frame_pair(k: usize, unit: usize) {
    use crate::fasr_next::site::{UnitKind, set_drop};
    let (st, ..) = mixed_slice();
    let order = rf1_order(&st);
    let units = [
        (UnitKind::Cast, 0),
        (UnitKind::Cast, 1),
        (UnitKind::Req, 0),
        (UnitKind::Req, 1),
        (UnitKind::Exp, 0),
        (UnitKind::Exp, 1),
    ];
    assert_eq!(units.len(), 6, "every dropped unit has its test");
    let (kind, idx) = units[unit];
    set_drop(Some((kind, idx)));
    let (r, site, kv) = match k {
        2 => {
            let mut op = run_order_prove::<E>(&order, Read::Staged);
            let r = op.verify(&order, Read::Staged);
            let site = last_reject();
            let kv = {
                let _g = mutate(Site::TranscriptOrder);
                op.verify(&order, Read::Staged)
            };
            (r, site, kv)
        }
        _ => {
            let mut op = run_order_prove::<Gl3>(&order, Read::Staged);
            let r = op.verify(&order, Read::Staged);
            let site = last_reject();
            let kv = {
                let _g = mutate(Site::TranscriptOrder);
                op.verify(&order, Read::Staged)
            };
            (r, site, kv)
        }
    };
    set_drop(None);
    let name = format!("absorb dropped: the opening frames of {kind:?} unit {idx} on both sides (k = {k})");
    println!("FORGERY {name}: refused at {site:?}");
    println!("KILL {name}, TranscriptOrder off: {kv:?}");
    assert_eq!((r, site), (None, Some(Site::TranscriptOrder)), "{name}");
    assert_eq!(kv, Some(()), "kill {name}");
}

#[test]
fn a_dropped_cast_unit_0_frame_pair_is_refused_by_the_guard_k2() {
    a_dropped_unit_frame_pair(2, 0);
}

#[test]
fn a_dropped_cast_unit_1_frame_pair_is_refused_by_the_guard_k2() {
    a_dropped_unit_frame_pair(2, 1);
}

#[test]
fn a_dropped_req_unit_0_frame_pair_is_refused_by_the_guard_k2() {
    a_dropped_unit_frame_pair(2, 2);
}

#[test]
fn a_dropped_req_unit_1_frame_pair_is_refused_by_the_guard_k2() {
    a_dropped_unit_frame_pair(2, 3);
}

#[test]
fn a_dropped_exp_unit_0_frame_pair_is_refused_by_the_guard_k2() {
    a_dropped_unit_frame_pair(2, 4);
}

#[test]
fn a_dropped_exp_unit_1_frame_pair_is_refused_by_the_guard_k2() {
    a_dropped_unit_frame_pair(2, 5);
}

#[test]
fn a_dropped_cast_unit_0_frame_pair_is_refused_by_the_guard_k3() {
    a_dropped_unit_frame_pair(3, 0);
}

#[test]
fn a_dropped_cast_unit_1_frame_pair_is_refused_by_the_guard_k3() {
    a_dropped_unit_frame_pair(3, 1);
}

#[test]
fn a_dropped_req_unit_0_frame_pair_is_refused_by_the_guard_k3() {
    a_dropped_unit_frame_pair(3, 2);
}

#[test]
fn a_dropped_req_unit_1_frame_pair_is_refused_by_the_guard_k3() {
    a_dropped_unit_frame_pair(3, 3);
}

#[test]
fn a_dropped_exp_unit_0_frame_pair_is_refused_by_the_guard_k3() {
    a_dropped_unit_frame_pair(3, 4);
}

#[test]
fn a_dropped_exp_unit_1_frame_pair_is_refused_by_the_guard_k3() {
    a_dropped_unit_frame_pair(3, 5);
}

/// RT c1exit_code Y7: each unit kind run twice, and each kind missing, in a
/// slice with casts, requant heads and exp heads: refused at `Statement`.
#[test]
fn the_staged_verifier_refuses_a_repeated_or_missing_unit_of_each_kind() {
    let (st, ..) = mixed_slice();
    let order = rf1_order(&st);
    // Honest and all 4 "twice" checks share 1 prover proof of `&order`.
    let mut base = run_order_prove::<E>(&order, Read::Staged);
    assert_eq!(base.verify(&order, Read::Staged), Some(()));
    let mut n = 0;
    for u in [Unit::Cast(0), Unit::Req(1), Unit::Exp(0), Unit::Exp(1)] {
        let at = order.iter().position(|x| *x == u).unwrap();
        let mut twice = order.clone();
        twice.insert(at + 1, u);
        let r = base.verify(&twice, Read::Staged);
        println!("STAGED unit {u:?} twice: refused at {:?}", last_reject());
        assert_eq!((r, last_reject()), (None, Some(Site::Statement)), "{u:?} twice");
        n += 1;
        // Missing: the prover runs `u` last, the verifier stops before it,
        // so the 2 transcripts agree up to `finish`.
        let mut last = order.clone();
        last.remove(at);
        last.push(u);
        let missing = last[..last.len() - 1].to_vec();
        let r = run_order_v::<E>(&last, &missing, Read::Staged);
        println!("STAGED unit {u:?} missing: refused at {:?}", last_reject());
        assert_eq!((r, last_reject()), (None, Some(Site::Statement)), "{u:?} missing");
        n += 1;
    }
    assert_eq!(n, 8);
}
