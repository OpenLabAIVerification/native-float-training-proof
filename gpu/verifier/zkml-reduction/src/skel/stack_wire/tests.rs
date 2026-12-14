//! The StackProof reader (11.9b (a)) against the prover's writer bytes
//! (`skel::put_stack`, `put_layer_v4`, `put_full_v4`) and E1's KAT.

use super::*;
use crate::fasr_next::cast_exact::LayerProof;
use crate::fasr_next::field::ChallengeField;
use crate::goldilocks::Goldilocks;
use crate::skel::full::{get_full_v4_body, put_full_v4, C2pPart, FullSection};
use zkml_verifier::wire::Reader;

fn e(i: u64) -> E {
    E::from_base(Goldilocks::from(i))
}

fn stack(seed: u64, t: u64, layers: u64) -> StackProof<E> {
    StackProof {
        roots: (0..t).map(|i| [e(seed + i), e(seed + 10 + i)]).collect(),
        layers: (0..layers)
            .map(|j| StackLayer {
                rounds: (0..j + 2).map(|r| vec![e(seed + 20 + r), e(seed + 30 + r)]).collect(),
                children: [e(seed + 40 + j), e(seed + 41), e(seed + 42), e(seed + 43)],
            })
            .collect(),
        unstack: (0..t).map(|i| e(seed + 50 + i)).collect(),
    }
}

fn same(a: &StackProof<E>, b: &StackProof<E>) -> bool {
    a.roots == b.roots
        && a.unstack == b.unstack
        && a.layers.len() == b.layers.len()
        && a.layers.iter().zip(&b.layers).all(|(x, y)| x.rounds == y.rounds && x.children == y.children)
}

fn empty_layer(stacks: Vec<StackProof<E>>) -> LayerProof<E> {
    LayerProof {
        prologue: vec![],
        casts: vec![],
        reqs: vec![],
        y_roots: vec![],
        epilogue: vec![],
        y_vals_zeta: vec![],
        ip: vec![],
        exp: None,
        stacks,
    }
}

#[test]
fn the_reader_and_the_prover_writer_agree_byte_for_byte() {
    let ss = vec![stack(1, 3, 2), stack(100, 1, 1), stack(300, 6, 4)];
    // spec-order writer vs the prover's writer: 1 stack, then the list
    let mut mine = Vec::new();
    put_stacks(&mut mine, &ss[..1]);
    let mut theirs = Vec::new();
    crate::skel::put_stack(&mut theirs, &ss[0]);
    assert_eq!(&mine[8..], &theirs[..], "put_stack == the spec order, after the list length");
    let mut l = Vec::new();
    crate::skel::put_layer_v4(&mut l, &empty_layer(ss.clone()));
    let mut r = Reader::new(&l);
    let back = get_layer_v4(&mut r).expect("decode the prover's layer");
    assert_eq!(r.remaining(), 0);
    assert_eq!(back.stacks.len(), 3);
    assert!(ss.iter().zip(&back.stacks).all(|(a, b)| same(a, b)));
    let mut w = Vec::new();
    put_stacks(&mut w, &ss);
    assert!(l.ends_with(&w), "the tail of the prover's layer is the spec-order list");
    println!("STACKWIRE the reader decodes the prover's put_layer_v4 bytes ({} B, 3 stacks), writers byte-equal", l.len());
}

#[test]
fn get_full_v4_body_reads_the_stacks_of_a_section_written_by_put_full_v4() {
    let ss = vec![stack(5, 2, 3), stack(9, 4, 2)];
    let s = FullSection {
        roots: vec![],
        denoms: vec![],
        hfracs: vec![],
        proof: empty_layer(ss.clone()),
        opens: vec![],
        c2p: Some(C2pPart { main_root: [3; 32], mask_root: None, vals: vec![vec![e(1)]], opening: vec![1, 2, 3] }),
    };
    let mut w = Vec::new();
    put_full_v4(&mut w, &s);
    let mut r = Reader::new(&w);
    assert_eq!(r.u32().unwrap(), 4);
    let d = get_full_v4_body(&mut r).expect("decode");
    assert_eq!(r.remaining(), 0);
    assert!(ss.iter().zip(&d.proof.stacks).all(|(a, b)| same(a, b)) && d.proof.stacks.len() == 2);
    assert_eq!(d.c2p.unwrap().opening, vec![1, 2, 3], "the part after the stacks is read at the right offset");
}

#[test]
fn a_cut_or_an_inflated_length_is_refused_by_the_reader() {
    let mut w = Vec::new();
    put_stacks(&mut w, &[stack(1, 3, 2)]);
    for cut in [1, 8, 9, 40, w.len() / 2, w.len() - 1] {
        assert!(get_stacks(&mut Reader::new(&w[..w.len() - cut])).is_err(), "cut {cut}");
    }
    let mut big = w.clone();
    big[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(get_stacks(&mut Reader::new(&big)).is_err(), "root count beyond the bytes");
}

/// E1's device KAT through the wire and the verifier of record (GF(p^3)).
#[cfg(feature = "field_k3")]
mod kat {
    use super::*;
    use crate::fasr_next::field::gl3::Gl3;
    use crate::fasr_next::ft_stack::tests_kat::{parse, run, Case, C};
    use crate::fasr_next::site::{clear_reject, last_reject, Site};
    use ark_ff::One;

    fn up(c: C) -> E {
        E::from_coords(&c.coords()).unwrap()
    }
    fn down(x: E) -> C {
        Gl3::from_coords(&x.coords()).unwrap()
    }
    fn to_wire(p: &StackProof<C>) -> StackProof<E> {
        StackProof {
            roots: p.roots.iter().map(|r| [up(r[0]), up(r[1])]).collect(),
            layers: p
                .layers
                .iter()
                .map(|l| StackLayer {
                    rounds: l.rounds.iter().map(|m| m.iter().map(|&x| up(x)).collect()).collect(),
                    children: l.children.map(up),
                })
                .collect(),
            unstack: p.unstack.iter().map(|&x| up(x)).collect(),
        }
    }
    fn from_wire(p: &StackProof<E>) -> StackProof<C> {
        StackProof {
            roots: p.roots.iter().map(|r| [down(r[0]), down(r[1])]).collect(),
            layers: p
                .layers
                .iter()
                .map(|l| StackLayer {
                    rounds: l.rounds.iter().map(|m| m.iter().map(|&x| down(x)).collect()).collect(),
                    children: l.children.map(down),
                })
                .collect(),
            unstack: p.unstack.iter().map(|&x| down(x)).collect(),
        }
    }
    fn through_wire(c: &Case, edit: &dyn Fn(&mut StackProof<E>)) -> Case {
        let mut p = to_wire(&c.pr);
        edit(&mut p);
        // the prover's writer makes the bytes, the reader of this lane reads them
        let mut w = Vec::new();
        crate::skel::put_layer_v4(&mut w, &empty_layer(vec![p]));
        let mut r = Reader::new(&w);
        let back = get_layer_v4(&mut r).expect("decode");
        assert_eq!(r.remaining(), 0);
        Case { n: c.n, tabs: c.tabs.clone(), pr: from_wire(&back.stacks[0]), zn: vec![], digest: String::new() }
    }

    #[test]
    fn e1_kat_stacks_survive_the_wire_and_verify_then_each_edit_is_refused_at_its_site() {
        for (name, c) in &parse() {
            let (_, dg0) = run(c);
            let rt = through_wire(c, &|_| {});
            clear_reject();
            let (out, dg) = run(&rt);
            assert!(out.is_some(), "{name}: refused at {:?}", last_reject());
            assert_eq!(dg, c.digest, "{name}: chain digest after the wire");
            assert_eq!(dg, dg0);
            println!("STACKWIRE KAT {name}: round trip through put_layer_v4 and the reader ACCEPT, digest {}", &dg[..8]);
            // a value of the un-stack list moved: FtUnstack
            let m = through_wire(c, &|p| p.unstack[0] += E::one());
            clear_reject();
            assert!(run(&m).0.is_none());
            assert_eq!(last_reject(), Some(Site::FtUnstack), "{name}");
            println!("STACKWIRE KAT {name}: un-stack value + 1 refused at {:?}", last_reject());
            // a dropped un-stack value decodes (the reader judges no shape) and is refused at ProofShape
            let m = through_wire(c, &|p| {
                p.unstack.pop();
            });
            clear_reject();
            assert!(run(&m).0.is_none());
            assert_eq!(last_reject(), Some(Site::ProofShape), "{name}");
            println!("STACKWIRE KAT {name}: dropped un-stack value refused at {:?}", last_reject());
            // a dropped round message (wrong layer shape): ProofShape
            let m = through_wire(c, &|p| {
                p.layers.last_mut().unwrap().rounds.pop();
            });
            clear_reject();
            assert!(run(&m).0.is_none());
            assert_eq!(last_reject(), Some(Site::ProofShape), "{name}");
        }
    }
}
