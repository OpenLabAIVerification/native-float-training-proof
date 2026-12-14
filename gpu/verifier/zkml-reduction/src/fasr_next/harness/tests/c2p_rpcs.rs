//! C2' oracles 2 (cast `Y`) and 3 (exp `Y`) on the RPCS reference, checked
//! by RPCS-V's verify on the composed 1-layer path (C3, fresh check D2X Y1).
//! The layer verifier records the `Y` column claims (as C3's `RecPcs`); 1
//! RPCS-V verify of both commitments follows on the same chain. Each D2X
//! claim class and a root change per oracle must pass every layer check
//! (kill: the C2' opening off accepts) and be refused by RPCS-V at its site;
//! the honest twin accepts. The forger opens the true values of what it
//! committed (an honest continuation): the reference prover asserts its
//! claims in a debug build.

use super::c2p::full_layer;
use super::composed::{Binders, Mm, ProdProof, prove_prod, selector, verify_prod};
use super::*;
use crate::fasr_next::c2p::{params::Params, pcs};
use crate::fasr_next::c2p_verify::verify as rvv;
use crate::fasr_next::field::gl3::Gl3;
use crate::fasr_next::harness::exp_tests::e3_classes::block_truth;
use crate::fasr_next::harness::exp_tests::exp_claims;
use crate::skel::full::{c2p_commitments, c2p_roots, c2p_statement, rpcsv_claim_of};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

type C = Gl3;

/// Records the `Y` column claims; main stacks open on the harness oracle.
struct RecY<'a> {
    oracle: &'a mut Oracle,
    claims: Vec<(u8, ColSlot, Vec<C>, C)>,
}

impl Pcs<C> for RecY<'_> {
    fn open(&mut self, id: CommitId, hiding: bool, point: &[C], value: C) -> bool {
        Pcs::<C>::open(self.oracle, id, hiding, point, value)
    }
    fn claim(&mut self, oracle: u8, col: &ColSlot, point: &[C], value: C) -> bool {
        if !matches!(oracle, C2P_CAST_Y | C2P_EXP_Y) || point.len() != col.log_size as usize {
            return false;
        }
        self.claims.push((oracle, *col, point.to_vec(), value));
        true
    }
}

/// The forgery of 1 run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum F {
    Honest,
    /// (i) oracle 2 packed in statement order (a family moved).
    CastYMoved,
    /// (ii) oracle 3: `Y_hi[1]` and `Y_lo[1]` exchanged.
    ExpYSwap,
    /// (iv) a changed claim value: slot values `v_0 + X D`, `v_1 - D`.
    CastYValue,
    ExpYValue,
    /// The root of oracle 2 (3) changed, used on both sides of the layer.
    CastYRoot,
    ExpYRoot,
    /// The same root change, but the opening absorbs the changed root too:
    /// the transcripts agree and only the Merkle paths refuse it.
    CastYRootPath,
    ExpYRootPath,
}

/// `ceil(log2 n)` with a floor of 1.
fn lg(n: u64) -> u32 {
    n.max(2).next_power_of_two().trailing_zeros()
}

/// The test shape of `Y` commitment `o`: `(log_n, log_m)`.
fn shape(st: &LayerStmt, o: u8) -> (u32, u32) {
    let end = st.c2p_layout(o, 3).iter().map(|s| s.offset + (1u64 << s.log_size)).max().unwrap_or(0);
    let log_n = lg(end);
    (log_n, log_n.min(3))
}

/// Which root RPCS-V is given.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Given {
    /// The roots the layer proof carries (X1, X3): the verifier's wiring.
    Layer,
    /// Kill mutant: the roots the prover committed.
    Committed,
}

/// What 1 run gives: the layer verdict (C2' opening off) and RPCS-V's.
struct Run {
    layer: Result<(), Option<Site>>,
    c2p: Result<(), rvv::Site>,
    why: String,
}

fn run(fg: F, given: Given) -> Run {
    let mut f = full_layer();
    f.st.c2p = true;
    let (st, wits, rws, ew) = (&f.st, &f.wits[..], &f.rws[..], &f.ew);
    let ex = st.exp.as_ref().unwrap();
    let bind = Binders::<C>::of_witness(st, wits, rws);
    let prods: Vec<Vec<_>> = (0..ex.heads())
        .map(|h| {
            (0..ex.blocks().len())
                .map(|b| {
                    let (nr, nc, _) = ex.blocks()[b];
                    selector::<C>(nr + nc, nr, &block_truth(ex, ew, h, b), C::one())
                })
                .collect()
        })
        .collect();
    let (cl, rcl, ecl) = (claims_for::<C>(st, wits), req_claims_for::<C>(st, rws), exp_claims::<C>(ex, ew));
    let mut ph = phase1_x(st, wits, rws, Some(ew));
    ph.oracle.forge = match fg {
        F::CastYMoved => Some(C2pForge::Unsorted(C2P_CAST_Y)),
        F::ExpYSwap => Some(C2pForge::Swap((CommitId::YHi, 1), (CommitId::YLo, 1))),
        _ => None,
    };
    let cheat = Cheat {
        c2p_val_shift: match fg {
            F::CastYValue => Some(C2P_CAST_Y),
            F::ExpYValue => Some(C2P_EXP_Y),
            _ => None,
        },
        ..Cheat::default()
    };
    // The RPCS reference commits oracles 2 and 3 (zero cells above the used).
    type Coms = Rc<RefCell<HashMap<u8, (pcs::Committed, Vec<B>)>>>;
    let coms: Coms = Rc::new(RefCell::new(HashMap::new()));
    let shapes: Vec<(u8, u32, u32)> = [C2P_CAST_Y, C2P_EXP_Y].iter().map(|&o| (o, shape(st, o).0, shape(st, o).1)).collect();
    {
        let (coms, shapes, layer) = (coms.clone(), shapes.clone(), st.layer);
        set_c2p_hook(Some(Rc::new(move |o: u8, cells: &[B]| {
            let &(_, log_n, log_m) = shapes.iter().find(|x| x.0 == o).expect("a Y oracle");
            let mut v = vec![B::from(0u64); 1usize << log_n];
            v[..cells.len()].copy_from_slice(cells);
            let words: Vec<u64> = v.iter().map(|b| canon(*b)).collect();
            let cfg = pcs::CommitCfg { layer: u32::from(layer), oracle: u32::from(o), salted: false, zk: false, zk_e: false };
            let mut c = pcs::commit(&words, pcs::Shape { log_n, log_m }, cfg, &[0u8; 32], &Params::SETTLED).expect("commit");
            let mut root = c.root();
            let hit = |a: F, b: F| (fg == a && o == C2P_CAST_Y) || (fg == b && o == C2P_EXP_Y);
            if hit(F::CastYRoot, F::ExpYRoot) || hit(F::CastYRootPath, F::ExpYRootPath) {
                root[0] ^= 1;
            }
            // The path forger's opening absorbs the changed root.
            if hit(F::CastYRootPath, F::ExpYRootPath) {
                c = c.with_root(root);
            }
            coms.borrow_mut().insert(o, (c, v));
            root
        })));
    }
    let mut pch = chain_for(C::FIELD_ID, st.policy);
    absorb_p2(st, &ph, &mut pch);
    let mut proofs: Vec<ProdProof<C>> = Vec::new();
    let mut phook = |ev: BodyEvent<'_, C>, ch: &mut dyn FsChain| {
        let mut ch = ch;
        if let BodyEvent::ExpBlock(h, b, c) = ev {
            proofs.push(prove_prod(&prods[h][b], c, Mm::Honest, &mut ch));
        } else if let Some((p, c)) = bind.pick(&ev) {
            proofs.push(prove_prod(p, &c, Mm::Honest, &mut ch));
        }
    };
    let pr = prove_layer_hooked(st, &mut ph, wits, rws, Some(ew), &cl, &rcl, &ecl, cheat, &mut pch, &mut phook);
    set_c2p_hook(None);
    // Verifier: the composed layer with the Y claims recorded.
    let mut vch = chain_for(C::FIELD_ID, st.policy);
    absorb_p2(st, &ph, &mut vch);
    let mut k = 0usize;
    let mut vhook = |ev: BodyEvent<'_, C>, ch: &mut dyn FsChain| -> Option<()> {
        let _keep = crate::fasr_next::site::suspend();
        let mut ch = ch;
        let r = match ev {
            BodyEvent::ExpBlock(h, b, c) => verify_prod(&prods[h][b], c, proofs.get(k)?, &mut ch),
            _ => {
                let (p, c) = bind.pick(&ev)?;
                verify_prod(p, &c, proofs.get(k)?, &mut ch)
            }
        };
        k += 1;
        r.ok()
    };
    let mut rec = RecY { oracle: &mut ph.oracle, claims: Vec::new() };
    clear_reject();
    let out = verify_layer_hooked(st, &cl, &rcl, &ecl, &pr, &mut vch, &mut rec, &mut vhook);
    let layer = match out {
        Some(_) => Ok(()),
        None => Err(last_reject()),
    };
    if layer.is_err() {
        return Run { layer, c2p: Err(rvv::Site::Input), why: "layer refused".into() };
    }
    assert_eq!(pch.digest(), vch.digest(), "prover and verifier chains agree after the layer");
    // Prover: 1 opening of both commitments, true values of its cells.
    let coms = coms.borrow();
    let mut pcl: Vec<Vec<pcs::Claim<C>>> = Vec::new();
    let mut vcl: Vec<Vec<_>> = Vec::new();
    for &(o, _, _) in &shapes {
        let cells = &coms[&o].1;
        let mine: Vec<_> = rec.claims.iter().filter(|x| x.0 == o).collect();
        pcl.push(
            mine.iter()
                .map(|(_, s, p, _)| {
                    let n = 1usize << s.log_size;
                    let v = table_mle::<C>(&cells[s.offset as usize..s.offset as usize + n], p).expect("mle");
                    pcs::Claim { slot: pcs::Subcube { offset: s.offset, log_size: s.log_size }, point: p.clone(), value: v }
                })
                .collect(),
        );
        vcl.push(
            mine.iter()
                .map(|(_, s, p, v)| rpcsv_claim_of(s.offset, s.log_size, p, *v).expect("canonical"))
                .collect(),
        );
    }
    let refs: Vec<&pcs::Committed> = shapes.iter().map(|x| &coms[&x.0].0).collect();
    let bytes = pcs::open(&refs, &pcl, &Params::SETTLED, &mut pch).expect("open").to_bytes();
    // Verifier: roots from the proof (X1, X3), shapes from the statement; the
    // same functions as the full layer's verifier.
    let layer_roots = c2p_roots(&pr, &shapes, [0; 32]).expect("Y roots");
    let roots: Vec<[u8; 32]> = match given {
        Given::Layer => layer_roots,
        Given::Committed => shapes.iter().map(|x| coms[&x.0].0.root()).collect(),
    };
    let cms = c2p_commitments(st.layer, &shapes, &roots, rvv::MODE_OPEN);
    let vst = c2p_statement(st.layer, &shapes, rvv::MODE_OPEN).expect("statement");
    let r = rvv::verify_test(&mut vch, &vst, &rvv::SETTLED, &cms, &vcl, &bytes);
    let why = r.as_ref().err().map_or(String::new(), |x| x.why.clone());
    Run { layer, c2p: r.map_err(|x| x.site), why }
}

#[test]
fn c2p_rpcs_y_oracles_refuse_the_d2x_classes_at_rpcs_v() {
    if prod() {
        return;
    }
    let h = run(F::Honest, Given::Layer);
    println!("C2P_RPCS honest: layer {:?}, RPCS-V {:?} {}", h.layer, h.c2p, h.why);
    assert_eq!((h.layer, h.c2p), (Ok(()), Ok(())), "honest twin");
    let mut n = 0;
    for fg in [F::CastYMoved, F::ExpYSwap, F::CastYValue, F::ExpYValue, F::CastYRoot, F::ExpYRoot] {
        let r = run(fg, Given::Layer);
        println!("C2P_RPCS {fg:?}: layer (C2' opening off) {:?}, RPCS-V {:?} ({})", r.layer, r.c2p, r.why);
        assert_eq!(r.layer, Ok(()), "{fg:?}: kill, every layer check passes with the C2' opening off");
        assert_eq!(r.c2p, Err(rvv::Site::ScReduce), "{fg:?}: refused at RPCS-V's first claim check");
        n += 1;
    }
    // Root forgeries whose opening absorbs the changed root: the transcripts
    // agree, so only a Merkle path check can refuse (RPCS-V's base opening).
    for fg in [F::CastYRootPath, F::ExpYRootPath] {
        let r = run(fg, Given::Layer);
        println!("C2P_RPCS {fg:?}: layer (C2' opening off) {:?}, RPCS-V {:?} ({})", r.layer, r.c2p, r.why);
        assert_eq!(r.layer, Ok(()), "{fg:?}: every layer check passes with the C2' opening off");
        assert_eq!(r.c2p, Err(rvv::Site::BaseOpen), "{fg:?}: refused by a path check");
        n += 1;
    }
    // Kill mutants: RPCS-V given the committed roots, not the layer's. The
    // transcript-divergence forgeries then pass; the path forgeries still
    // fail (their tree is not under the committed root).
    let mut kills = 0;
    for fg in [F::CastYRoot, F::ExpYRoot] {
        let r = run(fg, Given::Committed);
        println!("C2P_RPCS mutant committed root, {fg:?}: RPCS-V {:?} ({})", r.c2p, r.why);
        assert_eq!(r.c2p, Ok(()), "{fg:?}: the mutant accepts, so the test sees the layer-root wiring");
        kills += 1;
    }
    println!("C2P_RPCS_PASS forgeries={n} kills={kills} honest=1");
}
