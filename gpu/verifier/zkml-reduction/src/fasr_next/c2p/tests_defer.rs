//! Self-checks of the deferred layer openings (lemma P-DEFER): `G` groups of
//! `16 / G` layers at toy shapes, per-layer T1-T6 on the layer's chain, the
//! group end on the chain of the group's last layer, a verifier that builds
//! its own defer list.

use super::defer::*;
use super::merkle::{self, Digest};
use super::params::{self, Params};
use super::pcs::*;
use super::tests::{cells, claims_for, e3, small};
use crate::fasr_next::field::gl3::Gl3;
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag};
use ark_ff::One;

type E = Gl3;
pub(super) const L: u32 = 16;
const SYNC: Tag = Tag::new(b"test/sync");

/// 1 layer: 3 commitments (main, cast Y, exp Y), plus the mask under H1-K3E.
pub(super) struct LayerData {
    pub layer: u32,
    pub coms: Vec<Committed>,
    pub claims: Vec<Vec<Claim<E>>>,
}

pub(super) fn layer_chain(l: u32) -> Blake3Chain {
    Blake3Chain::new_versioned(3, b"c2p-test", 1, E::FIELD_ID, &[l as u8; 32])
}

pub(super) fn seed_l(l: u32) -> [u8; 32] {
    [0x40 + l as u8; 32]
}

/// Toy shapes with pads room (rows >= 1,024): main `(14, 3)` ell 11, cast
/// `(12, 2)` ell 10, exp `(13, 3)` ell 10; every slot below the pad slot.
pub(super) fn build_layer(l: u32, hiding: bool, p: &Params) -> LayerData {
    build_layer_mode(l, if hiding { MODE_H1K3E } else { MODE_OPEN }, p)
}

/// Mode 0, 1 (salted), 3 (H1-K3, mask `(13, 2)`) or 7 (H1-K3E).
pub(super) fn build_layer_mode(l: u32, mode: u8, p: &Params) -> LayerData {
    let shapes: [(u32, u32, Vec<(u64, u32)>); 3] = if mode == MODE_H1K3E {
        [
            (16, 3, vec![(0, 15), (32768, 14)]),
            (14, 2, vec![(0, 12), (4096, 12)]),
            (15, 3, vec![(0, 13), (8192, 12)]),
        ]
    } else {
        [
            (14, 3, vec![(0, 13), (8192, 12)]),
            (12, 2, vec![(0, 10), (1024, 10)]),
            (13, 3, vec![(0, 11), (2048, 10)]),
        ]
    };
    let (salted, zk, zk_e) = (mode & 1 != 0, mode & 2 != 0, mode == MODE_H1K3E);
    let mut rng = 0xDEF0_0000u64 + l as u64;
    let seed = seed_l(l);
    let (mut coms, mut claims) = (Vec::new(), Vec::new());
    for (x, (log_n, log_m, slots)) in shapes.iter().enumerate() {
        let shape = Shape { log_n: *log_n, log_m: *log_m };
        let cfg = CommitCfg { layer: l, oracle: x as u32 + 1, salted, zk, zk_e };
        let mut c = cells(*log_n, 0xDEF1_0000 + 100 * l as u64 + x as u64);
        if zk {
            let s = pad_slot_start(shape, cfg) as usize;
            c.iter_mut().skip(s).for_each(|v| *v = 0);
        }
        claims.push(claims_for(&c, *log_n, slots, &mut rng, e3));
        coms.push(commit(&c, shape, cfg, &seed, p).unwrap());
    }
    if zk_e {
        coms.push(commit_zk_mask_e(13, l, &seed, p).unwrap());
        claims.push(vec![]);
    } else if zk {
        coms.push(commit_zk_mask(11, l, &seed, p).unwrap());
        claims.push(vec![]);
    }
    LayerData { layer: l, coms, claims }
}

pub(super) fn all_layers(hiding: bool, p: &Params) -> Vec<LayerData> {
    (0..L).map(|l| build_layer(l, hiding, p)).collect()
}

pub(super) enum End {
    Single(Rest<E>),
    Group(GroupEnd<E>),
}

pub(super) struct Run {
    pub pms: Vec<PrefixMsgs<E>>,
    pub ends: Vec<End>,
    /// Final chain digest of the last layer of each group.
    pub digests: Vec<[u8; 32]>,
}

fn refs_of(d: &LayerData) -> Vec<CommitmentRef> {
    d.coms.iter().map(|c| c.public()).collect()
}

pub(super) fn prove_run(data: &[LayerData], n_g: u32, p: &Params) -> Result<Run, C2pError> {
    let part = partition(L, n_g)?;
    let mut tp: Vec<Blake3Chain> = (0..L).map(layer_chain).collect();
    let mut pms: Vec<Option<PrefixMsgs<E>>> = (0..L).map(|_| None).collect();
    let mut sts: Vec<Option<PrefixState<E>>> = (0..L).map(|_| None).collect();
    let mut ends = Vec::new();
    let mut digests = Vec::new();
    for g in part.iter() {
        for &l in g {
            let d = &data[l as usize];
            let cs: Vec<&Committed> = d.coms.iter().collect();
            let (pm, st) = open_prefix(&cs, &d.claims, &[], p, &mut tp[l as usize])?;
            pms[l as usize] = Some(pm);
            sts[l as usize] = Some(st);
        }
        let lb = g[0] as usize;
        if g.len() == 1 {
            let d = &data[lb];
            let l = DeferLayer {
                layer: d.layer,
                coms: d.coms.iter().collect(),
                st: sts[lb].take().unwrap(),
                published: d.coms.iter().map(|c| c.root()).collect(),
            };
            ends.push(End::Single(open_single_end(l, p, &mut tp[lb])?));
        } else {
            for &l in &g[1..] {
                let dg = tp[l as usize].digest();
                tp[lb].absorb(SYNC, &dg);
            }
            let ls: Vec<DeferLayer<'_, E>> = g
                .iter()
                .map(|&l| {
                    let d = &data[l as usize];
                    DeferLayer {
                        layer: l,
                        coms: d.coms.iter().collect(),
                        st: sts[l as usize].take().unwrap(),
                        published: d.coms.iter().map(|c| c.root()).collect::<Vec<Digest>>(),
                    }
                })
                .collect();
            ends.push(End::Group(open_group_end(&ls, p, &mut tp[lb])?));
        }
        digests.push(tp[lb].digest());
    }
    Ok(Run { pms: pms.into_iter().map(|x| x.unwrap()).collect(), ends, digests })
}

pub(super) fn verify_run(data: &[LayerData], n_g: u32, p: &Params, run: &Run) -> Result<Vec<[u8; 32]>, C2pError> {
    verify_run_logs(data, n_g, p, run).map(|x| x.0)
}

pub(super) fn verify_run_logs(
    data: &[LayerData],
    n_g: u32,
    p: &Params,
    run: &Run,
) -> Result<(Vec<[u8; 32]>, Vec<QueryLog>), C2pError> {
    let part = partition(L, n_g)?;
    let mut tv: Vec<Blake3Chain> = (0..L).map(layer_chain).collect();
    let mut digests = Vec::new();
    let mut logs = Vec::new();
    for (gi, g) in part.iter().enumerate() {
        let mut log = QueryLog::default();
        let mut pvs = Vec::new();
        for &l in g {
            let d = &data[l as usize];
            pvs.push(verify_prefix(&refs_of(d), &d.claims, &[], p, &run.pms[l as usize], None, &mut tv[l as usize])?);
        }
        let lb = g[0] as usize;
        match &run.ends[gi] {
            End::Single(rest) => {
                if g.len() != 1 {
                    return Err(C2pError::BadInput("C2' schedule differs from the statement"));
                }
                let d = &data[lb];
                let pv = &pvs[0];
                verify_rest(&refs_of(d), &pv.sched, &pv.ap, pv.sigma, &pv.r, p, rest, d.coms[0].cfg.layer, &mut tv[lb], &mut log)?;
            }
            End::Group(ge) => {
                for &l in &g[1..] {
                    let dg = tv[l as usize].digest();
                    tv[lb].absorb(SYNC, &dg);
                }
                let entries: Vec<DeferEntry<E>> = g
                    .iter()
                    .zip(&pvs)
                    .map(|(&l, pv)| DeferEntry {
                        layer: l,
                        refs: refs_of(&data[l as usize]),
                        r: pv.r.clone(),
                        alpha: pv.alpha,
                        v: pv.sigma,
                        ap: pv.ap.clone(),
                    })
                    .collect();
                verify_group_end(g, &entries, p, ge, &mut tv[lb], &mut log)?;
            }
        }
        digests.push(tv[lb].digest());
        logs.push(log);
    }
    Ok((digests, logs))
}

fn grp(r: &mut Run, i: usize) -> &mut GroupEnd<E> {
    match &mut r.ends[i] {
        End::Group(g) => g,
        _ => unreachable!(),
    }
}

#[test]
fn the_partition_lists_consecutive_layers_in_p4_order_and_refuses_a_bad_n_g() {
    // n_g = layers per group (v1.4.3 11.7 (d) item 1)
    let p = partition(16, 8).unwrap();
    assert_eq!(p, vec![(8..16).collect::<Vec<u32>>(), (0..8).collect()], "group 0 holds layers 15..8, l_b = 8");
    assert_eq!(partition(16, 1).unwrap().len(), 16);
    assert_eq!(partition(16, 1).unwrap()[0], vec![15]);
    assert_eq!(partition(16, 2).unwrap()[0], vec![14, 15]);
    assert_eq!(partition(16, 2).unwrap()[7], vec![0, 1]);
    assert_eq!(partition(16, 16).unwrap(), vec![(0..16).collect::<Vec<u32>>()]);
    for g in [0, 3, 5, 32] {
        assert_eq!(partition(16, g), Err(C2pError::BadInput("C2' schedule differs from the statement")), "n_g {g}");
    }
}

#[test]
fn a_group_of_1_equals_the_reference_layer_opening_at_pcs_level_in_mode_0_and_mode_7() {
    let p = small();
    for hiding in [false, true] {
        let data: Vec<LayerData> = [0u32, 7, 15].iter().map(|&l| build_layer(l, hiding, &p)).collect();
        for d in &data {
            let cs: Vec<&Committed> = d.coms.iter().collect();
            let mut t0 = layer_chain(d.layer);
            let today = open(&cs, &d.claims, &p, &mut t0).unwrap();
            let mut t1 = layer_chain(d.layer);
            let (pm, st) = open_prefix(&cs, &d.claims, &[], &p, &mut t1).unwrap();
            let l = DeferLayer { layer: d.layer, coms: cs.clone(), st, published: d.coms.iter().map(|c| c.root()).collect() };
            let rest = open_single_end(l, &p, &mut t1).unwrap();
            assert_eq!(t0.digest(), t1.digest(), "hiding {hiding} layer {}: same transcript", d.layer);
            let joined = Opening {
                zk_vals: pm.zk_vals,
                sc_reduce: pm.sc_reduce,
                row_vals: pm.row_vals,
                tail_roots: rest.tail_roots,
                ood_ans: rest.ood_ans,
                final_msg: rest.final_msg,
                sc_tail: rest.sc_tail,
                base_open: rest.base_open,
                tail_open: rest.tail_open,
            };
            assert_eq!(joined.to_bytes(), today.to_bytes(), "hiding {hiding} layer {}: same bytes (PCS level only, not a whole proof)", d.layer);
        }
    }
}

#[test]
fn honest_deferred_runs_pass_at_every_group_count_in_mode_0() {
    let p = small();
    let data = all_layers(false, &p);
    let mut totals = Vec::new();
    for g in [1u32, 2, 4, 8, 16] {
        let run = prove_run(&data, g, &p).unwrap();
        let d = verify_run(&data, g, &p, &run).unwrap_or_else(|e| panic!("n_g {g}: {e:?}"));
        assert_eq!(d, run.digests, "n_g {g}: verifier chains end where the prover's do");
        let prefix: usize = run.pms.iter().map(|m| 24 * (m.sc_reduce.len() * 3 + m.row_vals.len())).sum();
        let ends: usize = run
            .ends
            .iter()
            .map(|e| match e {
                End::Single(r) => Opening::<E> {
                    zk_vals: vec![],
                    sc_reduce: vec![],
                    row_vals: vec![],
                    tail_roots: r.tail_roots.clone(),
                    ood_ans: r.ood_ans.clone(),
                    final_msg: r.final_msg.clone(),
                    sc_tail: r.sc_tail.clone(),
                    base_open: r.base_open.clone(),
                    tail_open: r.tail_open.clone(),
                }
                .pruned_bytes(),
                End::Group(ge) => ge.pruned_bytes(),
            })
            .sum();
        totals.push((g, prefix + ends));
    }
    // fewer round-0 openings with fewer groups: the pruned total falls with n_g
    assert!(totals.windows(2).all(|w| w[0].1 > w[1].1), "{totals:?}");
}

#[test]
fn groups_of_2_or_more_run_in_mode_7_and_refuse_modes_1_and_3_by_name() {
    let p = small();
    let data: Vec<LayerData> = (0..L).map(|l| build_layer(l, true, &p)).collect();
    for g in [1u32, 2, 8, 16] {
        let run = prove_run(&data, g, &p).unwrap();
        assert_eq!(verify_run(&data, g, &p, &run).unwrap(), run.digests, "mode 7, n_g {g}");
        if g == 8 {
            // the mask tree is among the base openings of a group end (K = 4 per layer)
            let ge = match &run.ends[0] {
                End::Group(ge) => ge,
                _ => unreachable!(),
            };
            assert_eq!(ge.rest.base_open.len(), 8 * 4);
            assert!(ge.rest.base_open[3].iter().all(|l| l.body.len() == 6 && l.salt.is_some()), "mask bodies, salted");
            let mut bad = Run { pms: run.pms.clone(), ends: vec![], digests: vec![] };
            for e in &run.ends {
                bad.ends.push(match e {
                    End::Group(g) => End::Group(g.clone()),
                    End::Single(s) => End::Single(s.clone()),
                });
            }
            grp(&mut bad, 1).dvals[1] += E::one();
            assert_eq!(verify_run(&data, g, &p, &bad).err(), Some(C2pError::Refused("dred_final")));
        }
    }
    for mode in [MODE_SALTED, MODE_H1K3] {
        let data: Vec<LayerData> = (0..L).map(|l| build_layer_mode(l, mode, &p)).collect();
        for g in [2u32, 8, 16] {
            assert_eq!(
                prove_run(&data, g, &p).err(),
                Some(C2pError::BadInput("C2' schedule not allowed in a hiding mode")),
                "mode {mode}, n_g {g}"
            );
        }
        // n_g = 1 runs in modes 1 and 3 (a layer opening as today)
        let run = prove_run(&data, 1, &p).unwrap();
        assert_eq!(verify_run(&data, 1, &p, &run).unwrap(), run.digests, "mode {mode}, n_g 1");
    }
}

#[test]
fn the_group_end_refuses_by_name_a_wrong_partition_a_regenerated_root_and_tampers() {
    let p = small();
    let data = all_layers(false, &p);
    let run = prove_run(&data, 8, &p).unwrap();
    // DF-1: the verifier's partition differs (n_g = 4) from the proof's (n_g = 8)
    assert_eq!(
        verify_run(&data, 4, &p, &run).err(),
        Some(C2pError::BadInput("C2' schedule differs from the statement"))
    );
    // C1: a rebuilt commitment that differs from its published root
    {
        let d = &data[3];
        let cs: Vec<&Committed> = d.coms.iter().collect();
        let mut tr = layer_chain(3);
        let (_, st) = open_prefix(&cs, &d.claims, &[], &p, &mut tr).unwrap();
        let mut pubd: Vec<Digest> = d.coms.iter().map(|c| c.root()).collect();
        pubd[1][0] ^= 1;
        let l = DeferLayer { layer: 3, coms: cs, st, published: pubd };
        assert_eq!(
            open_single_end(l, &p, &mut tr).err(),
            Some(C2pError::BadInput("regenerated commitment differs from its root"))
        );
    }
    let tamper = |f: &dyn Fn(&mut Run)| {
        let mut r = Run { pms: run.pms.clone(), ends: vec![], digests: vec![] };
        for e in &run.ends {
            r.ends.push(match e {
                End::Group(g) => End::Group(g.clone()),
                End::Single(s) => End::Single(s.clone()),
            });
        }
        f(&mut r);
        verify_run(&data, 8, &p, &r).err()
    };
    let rf = |s| Some(C2pError::Refused(s));
    assert_eq!(tamper(&|r| grp(r, 0).red[3][1] += E::one()), rf("dred_round"));
    assert_eq!(tamper(&|r| grp(r, 1).dvals[2] += E::one()), rf("dred_final"));
    assert_eq!(tamper(&|r| grp(r, 0).rest.base_open[5][0].body[0] ^= 1), rf("base_open"));
    assert_eq!(tamper(&|r| { grp(r, 1).rest.base_open.remove(0); }), rf("shape"));
    // a false row value in layer 9's prefix refuses at that layer's check
    assert_eq!(tamper(&|r| r.pms[9].row_vals[1] += E::one()), rf("row_vals"));
    // a false claim at layer 7: its value is wrong in the verifier's own list
    let mut bad = all_layers(false, &p);
    bad[7].claims[0][0].value += E::one();
    assert_eq!(verify_run(&bad, 8, &p, &run).err(), rf("sc_reduce"));
}

#[test]
fn a_far_committed_word_in_layer_0_is_refused_at_every_group_count() {
    let p = small();
    let mut data = all_layers(false, &p);
    let mut cw = data[0].coms[0].codeword().to_vec();
    for q in (0..cw[5].len()).step_by(2) {
        cw[5][q] = super::gl::add(cw[5][q], 1);
    }
    data[0].coms[0] = data[0].coms[0].with_codeword(cw);
    for g in [1u32, 8, 16] {
        let run = prove_run(&data, g, &p).unwrap();
        let e = verify_run(&data, g, &p, &run).err();
        assert!(matches!(e, Some(C2pError::Refused("sc_tail" | "final_check" | "final_sc" | "base_open"))), "n_g {g}: {e:?}");
    }
}

/// YELLOW-B3 (DF-9): the tail trees of a group end take the labels of `l_b`
/// at opening index 0; the tail labels of the whole proof are injective.
#[test]
fn group_end_tail_labels_are_those_of_the_last_layer_and_injective_in_the_proof() {
    use std::collections::HashSet;
    let p = small();
    let data: Vec<LayerData> = (0..L).map(|l| build_layer(l, true, &p)).collect();
    for g in [1u32, 2, 4, 8, 16] {
        let run = prove_run(&data, g, &p).unwrap();
        let part = partition(L, g).unwrap();
        let mut seen: HashSet<(u32, u32)> = HashSet::new();
        for (grp_layers, e) in part.iter().zip(&run.ends) {
            let lb = grp_layers[0];
            let rest = match e {
                End::Group(ge) => &ge.rest,
                End::Single(r) => r,
            };
            assert_eq!(opening_index(lb), 0, "opening index 0");
            for (i, leaves) in rest.tail_open.iter().enumerate() {
                let oracle = TAIL_ORACLE_BASE + i as u32 + 1;
                assert!(seen.insert((lb, oracle)), "n_g {g}: label (a = {lb}, oracle {oracle:#x}) repeats");
                for l in leaves {
                    let want = merkle::leaf_salt(&seed_l(lb), lb, oracle, l.index);
                    assert_eq!(l.salt, Some(want), "n_g {g} group of l_b {lb} tail {}: salt label (l_b, 0x100 + i, leaf)", i + 1);
                }
            }
            // no tail label meets a base-tree label: base oracles are below 0x100
            assert!(seen.iter().all(|&(_, o)| o >= TAIL_ORACLE_BASE));
        }
        assert_eq!(seen.len(), part.len() * run_tails(&run), "n_g {g}: 1 tail set per group");
        assert_eq!(tail_tree_domain_o(0, 1), 0xC201_0001);
    }
}

fn run_tails(run: &Run) -> usize {
    match &run.ends[0] {
        End::Group(ge) => ge.rest.tail_open.len(),
        End::Single(r) => r.tail_open.len(),
    }
}

#[test]
fn the_group_end_uses_the_schedule_of_the_largest_row_and_new_tags_only() {
    let p = small();
    let s = params::schedule(11, &p).unwrap();
    assert!(!s.tails.is_empty());
    let names: Vec<&[u8]> = DEFER_TAGS.iter().map(|t| t.bytes()).collect();
    assert_eq!(
        names,
        vec![&b"c2p/defer"[..], b"c2p/beta", b"c2p/dred_round", b"c2p/dred_ch", b"c2p/dvals", b"c2p/delta"]
    );
}

/// The `c2p/defer` payload built here from the spec 9.4 layout alone (u32
/// n_g, per layer u32 K, K T1 records of 49 B, pt(r_l), alpha_l, v_l), from
/// the verifier's own prefix values, compared with the bytes both the prover
/// and the verifier absorb: a wrong E1 dies here, not only on a KAT pin.
#[test]
fn the_e1_payload_is_the_spec_9_4_layout_in_both_modes() {
    use crate::fasr_next::fs::RecordingChain;
    let p = small();
    let le = |x: u32| x.to_le_bytes().to_vec();
    let e24 = |v: &[E]| -> Vec<u8> { v.iter().flat_map(|x| x.coords().iter().flat_map(|c| crate::fasr_next::field::canon(*c).to_le_bytes()).collect::<Vec<u8>>()).collect() };
    // the spec's own size line: 799 B per layer at K = 3, ell_max = 25
    assert_eq!(4 + 3 * 49 + 25 * 24 + 24 + 24, 799);
    for hiding in [false, true] {
        let layers = [0u32, 1];
        let data: Vec<LayerData> = layers.iter().map(|&l| build_layer(l, hiding, &p)).collect();
        // prover
        let mut tp: Vec<Blake3Chain> = layers.iter().map(|&l| layer_chain(l)).collect();
        let mut sts = Vec::new();
        for (i, d) in data.iter().enumerate() {
            let cs: Vec<&Committed> = d.coms.iter().collect();
            let (_, st) = open_prefix(&cs, &d.claims, &[], &p, &mut tp[i]).unwrap();
            sts.push(st);
        }
        let dg = tp[1].digest();
        tp[0].absorb(SYNC, &dg);
        let mut rec_p = RecordingChain::new(tp.remove(0));
        let ls: Vec<DeferLayer<'_, E>> = data
            .iter()
            .zip(sts)
            .map(|(d, st)| DeferLayer { layer: d.layer, coms: d.coms.iter().collect(), st, published: d.coms.iter().map(|c| c.root()).collect() })
            .collect();
        let ge = open_group_end(&ls, &p, &mut rec_p).unwrap();
        // verifier: its own prefix values
        let mut tv: Vec<Blake3Chain> = layers.iter().map(|&l| layer_chain(l)).collect();
        let mut pvs = Vec::new();
        for (i, d) in data.iter().enumerate() {
            let refs: Vec<CommitmentRef> = d.coms.iter().map(|c| c.public()).collect();
            let cs: Vec<&Committed> = d.coms.iter().collect();
            let mut tr = layer_chain(d.layer);
            let (pm, _) = open_prefix(&cs, &d.claims, &[], &p, &mut tr).unwrap();
            pvs.push((refs.clone(), verify_prefix(&refs, &d.claims, &[], &p, &pm, None, &mut tv[i]).unwrap()));
        }
        let dg = tv[1].digest();
        tv[0].absorb(SYNC, &dg);
        let mut rec_v = RecordingChain::new(tv.remove(0));
        let entries: Vec<DeferEntry<E>> = layers
            .iter()
            .zip(&pvs)
            .map(|(&l, (refs, pv))| DeferEntry { layer: l, refs: refs.clone(), r: pv.r.clone(), alpha: pv.alpha, v: pv.sigma, ap: pv.ap.clone() })
            .collect();
        verify_group_end(&layers, &entries, &p, &ge, &mut rec_v, &mut QueryLog::default()).unwrap();
        // expected bytes, from the layout only
        let mut want = le(2);
        let mut k_seen = 0;
        for (refs, pv) in &pvs {
            want.extend(le(refs.len() as u32));
            k_seen = refs.len();
            for r in refs {
                want.extend_from_slice(&r.root);
                for x in [r.shape.log_n, r.shape.log_m, r.cfg.layer, r.cfg.oracle] {
                    want.extend(le(x));
                }
                want.push(r.cfg.mode());
            }
            want.extend(e24(&pv.r));
            want.extend(e24(&[pv.alpha]));
            want.extend(e24(&[pv.sigma]));
        }
        assert_eq!(k_seen, if hiding { 4 } else { 3 });
        let ell = pvs[0].1.r.len();
        assert_eq!(want.len(), 4 + 2 * (4 + k_seen * 49 + ell * 24 + 48), "length from the layout");
        for (who, rec) in [("prover", &rec_p), ("verifier", &rec_v)] {
            let ev: Vec<&crate::fasr_next::fs::Event> = rec.events.iter().filter(|e| e.tag == b"c2p/defer").collect();
            assert_eq!(ev.len(), 1, "{who}: exactly 1 c2p/defer");
            assert_eq!(ev[0].bytes, want, "hiding {hiding} {who}: E1 bytes");
        }
    }
}

/// Spec 11.7 (d) / 9.4: "799 B per layer at `K = 3`, 6,396 B at `n_g = 8`".
#[test]
fn the_e1_payload_length_and_head_match_the_spec_literals() {
    use super::tests::e3;
    let mut rng = 0xE1E1u64;
    let ell = 25usize;
    for (n_g, want_len) in [(1usize, 4 + 799), (8, 6396)] {
        let items: Vec<(Vec<CommitmentRef>, Vec<E>, E, E)> = (0..n_g as u32)
            .map(|l| {
                let refs = (1..=3u32)
                    .map(|o| CommitmentRef {
                        root: [(l * 3 + o) as u8; 32],
                        shape: Shape { log_n: 20, log_m: 3 },
                        cfg: CommitCfg { layer: l, oracle: o, salted: false, zk: false, zk_e: false },
                    })
                    .collect();
                (refs, (0..ell).map(|_| e3(&mut rng)).collect(), e3(&mut rng), e3(&mut rng))
            })
            .collect();
        let view: Vec<(Vec<CommitmentRef>, &[E], E, E)> = items.iter().map(|(a, r, al, v)| (a.clone(), r.as_slice(), *al, *v)).collect();
        let buf = e1_payload(&view);
        assert_eq!(buf.len(), want_len, "n_g {n_g}");
        assert_eq!(buf.len(), 4 + n_g * (4 + 3 * 49 + 8 * 3 * ell + 48));
        assert_eq!(buf[..4], (n_g as u32).to_le_bytes(), "u32 LE n_g first");
    }
}
