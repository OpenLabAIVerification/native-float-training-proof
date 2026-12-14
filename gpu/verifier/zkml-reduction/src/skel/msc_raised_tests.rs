// Raised-degree MaskedSc: d=2 old-vs-new equality and refusals by name.
// The MREF2 KAT replay is the MSCKAT lane's tests/msc_kat.rs.
use super::*;
use crate::fasr_next::field::gl3::Gl3;
use ark_ff::One;

type C = Gl3;

fn ebase(x: u64) -> C {
    C::from_base(B::from(x))
}

#[test]
fn degree_two_raised_api_equals_the_legacy_round() {
    let seed = [9u8; 32];
    let dp = [2usize, 2, 2, 2];
    let words = |j: usize| -> Vec<u64> {
        (0..9).map(|i| mask_value_in(&seed, 0, 1, mask_counter(&dp, j, i / 3, i % 3).unwrap())).collect()
    };
    let eg: Vec<[C; 3]> = (0..4).map(|j| eff_from_words::<C>(&words(j))).collect();
    let ed: Vec<Vec<C>> = (0..4).map(|j| eff_from_words_d::<C>(2, &words(j)).unwrap()).collect();
    assert_eq!(eg.iter().map(|e| e.to_vec()).collect::<Vec<_>>(), ed);
    assert_eq!(MaskedSc::mu_t(&eg), MaskedSc::mu_t_d(&ed));
    let eps = ebase(77) + C::basis(1);
    let mut a = MaskedSc::new(eg, eps);
    let mut b = MaskedSc::new_d(&dp, ed, eps).unwrap();
    for j in 0..4u64 {
        let g = [ebase(3 + j), ebase(11 * j + 1), ebase(5 + 2 * j)];
        let ha = a.round(g);
        assert_eq!(ha.to_vec(), b.round_d(&g).unwrap());
        let r = ebase(100 + j) + C::basis(1);
        a.fold(r);
        b.fold(r);
    }
}

#[test]
fn refusals_by_name() {
    let e = |d: usize| vec![C::one(); d + 1];
    assert!(MaskedSc::<C>::new_d(&[2, 8], vec![e(2), e(8)], C::one()).err().unwrap().contains("outside 2..=7"));
    assert!(MaskedSc::<C>::new_d(&[2, 1], vec![e(2), e(1)], C::one()).err().unwrap().contains("outside 2..=7"));
    assert!(MaskedSc::<C>::new_d(&[], vec![], C::one()).err().unwrap().contains("0 rounds"));
    assert!(MaskedSc::<C>::new_d(&[3], vec![e(2)], C::one()).err().unwrap().contains("degree table wants 4"));
    let sc = MaskedSc::<C>::new_d(&[3, 4], vec![e(3), e(4)], C::one()).unwrap();
    assert!(sc.round_d(&[C::one(); 3]).err().unwrap().contains("wants 4"));
    assert_eq!(MaskedSc::form_b(&[C::one(); 2]).err().unwrap().contains("at least 3"), true);
    let w = |_: &[C]| vec![C::one()];
    let z = [C::one(), C::one()];
    let err = MaskedSc::<C>::closing_d(C::one(), &z, C::one(), C::one(), &[8, 2], &[0, 16], 0, 0, &w).err().unwrap();
    assert!(err.contains("outside 2..=7"), "{err}");
    assert!(eff_from_block_d::<C>(3, &[B::from(0u64); 15]).err().unwrap().contains("wants 16"));
    assert!(eff_from_words_d::<C>(3, &[0u64; 11]).err().unwrap().contains("wants 12"));
}

/// MSCDEG: closing_d writes a raised round at its own degree (core block terms, the cell
/// weights g^e X^t of the d' block); control: the form D terms do not expand to that block.
#[cfg(feature = "field_k3")]
#[test]
fn closing_d_raised_rounds_use_the_degree_aware_block() {
    use crate::fasr_next::msc::ORACLE_BOUNDARY;
    use crate::goldilocks::Ext;
    use crate::resident::reduce::masked_arm::block::check_block_terms;
    let back = |ts: &[LinTerm<C>]| -> Vec<(Vec<Ext>, Ext)> {
        let cv = |x: &C| Ext::from_coords(&x.coords()).unwrap();
        ts.iter().map(|t| (t.point.iter().map(cv).collect(), cv(&t.coef))).collect()
    };
    let g = ebase(29) + C::basis(1) * ebase(3) + C::basis(2) * ebase(8);
    let ge = Ext::from_coords(&g.coords()).unwrap();
    let mut checked = 0usize;
    for d in 3..=7usize {
        let ts = raised_block_terms(g, d, 64, ORACLE_BOUNDARY).unwrap();
        let ls = if d == 3 { 4 } else { 5 };
        assert!(ts.iter().all(|t| t.log_size == ls && t.offset == 64 && t.oracle == ORACLE_BOUNDARY), "d {d}");
        assert_eq!(check_block_terms(ge, d, &back(&ts)), Ok(1 << ls));
        checked += 1;
    }
    assert_eq!(checked, 5);
    // control: the form D (degree 2) terms are not the d'=3 block
    let fd = block_terms(g, 64).unwrap();
    assert!(check_block_terms(ge, 3, &back(&fd)).is_err());
    assert!(raised_block_terms(g, 2, 0, ORACLE_BOUNDARY).is_err());
    assert!(raised_block_terms(g, 8, 0, ORACLE_BOUNDARY).is_err());
    // closing_d: [3, 2, 4] closes with 1 model term plus the 3 blocks
    let w = |_: &[C]| vec![C::one()];
    let pts = [g, g + C::one(), g * g];
    let cl = MaskedSc::<C>::closing_d(C::one(), &pts, C::one(), C::one(), &[3, 2, 4], &[0, 32, 64], 0, 1, &w).unwrap();
    let raised: Vec<_> = cl.terms.iter().filter(|t| t.oracle == ORACLE_BOUNDARY && t.log_size == 5).collect();
    assert!(!raised.is_empty() && raised.iter().all(|t| t.offset == 64));
    assert!(cl.terms.iter().any(|t| t.oracle == ORACLE_BOUNDARY && t.offset == 0));
}

/// Stage B.2 P1-2: the frozen 211-entry execution order of the chained M1 step.
#[test]
fn m1_exec_schedule_is_the_frozen_211_list() {
    use crate::skel::mask_slot::{BWD_WDS_SPACE, NANO_HEAD_ROUND0_BWD};
    let d = SchedDims::nano();
    let ex = schedule_ks_m1_exec_dims(&d).unwrap();
    assert_eq!(ex.len(), 211);
    assert_eq!(ex.iter().filter(|e| !e.is_bwd).count(), fwd_instances(8, 4, 1));
    assert_eq!(ex.iter().filter(|e| e.is_bwd).count(), bwd_instances(8, 4, 1));
    let mut r = 0u64;
    for (i, e) in ex.iter().enumerate() {
        assert_eq!((e.inst_id as usize, e.first_round), (i, r), "contiguous at {i}");
        r += e.k as u64;
    }
    assert_eq!(r, NANO_HEAD_ROUND0_BWD);
    assert_eq!(r * block_cells(3).unwrap() as u64, 25_344);
    assert_eq!(block_cells(2).unwrap(), block_cells(3).unwrap());
    let fk: Vec<usize> = ex.iter().filter(|e| !e.is_bwd).map(|e| e.k).collect();
    assert_eq!(fk, schedule_ks_fwd_dims(&d).unwrap(), "the forward subsequence is the forward list");
    let bl = schedule_ks_bwd_dims(&d).unwrap();
    let per = (bl.len() - 1) / 8;
    let mut want = vec![*bl.last().unwrap()];
    for l in (0..8).rev() {
        want.extend(&bl[l * per..(l + 1) * per]);
    }
    let bk: Vec<usize> = ex.iter().filter(|e| e.is_bwd).map(|e| e.k).collect();
    assert_eq!(bk, want, "the backward subsequence is Stage A's per-layer list in P4 layer order");
    for (sp, n) in [(0u32, 106u32), (BWD_WDS_SPACE, 105)] {
        let ids: Vec<u32> = ex.iter().filter(|e| e.prf_space == sp).map(|e| e.prf_inst).collect();
        assert_eq!(ids, (0..n).collect::<Vec<_>>(), "space {sp}");
    }
    for e in &ex {
        assert_eq!(e.raised_round, e.is_bwd.then(|| e.k - 1), "{e:?}");
        let dg = e.degs();
        assert_eq!(dg.iter().filter(|&&x| x == 3).count(), e.is_bwd as usize);
        assert_eq!(e.is_bwd, e.site.ends_with("_t"));
    }
    assert_eq!((ex[0].site, ex[1].site, ex[210].site), ("unembed", "unembed_t", "embed"));
    assert_eq!((ex[0].first_round, ex[1].first_round, ex[2].first_round), (0, 8, 20));
    let mut at = 2usize;
    for l in (0..8u32).rev() {
        let block = &ex[at..at + 26];
        assert!(block.iter().all(|e| e.layer == Some(l)), "layer {l} is 1 contiguous run");
        assert!(block[..13].iter().all(|e| !e.is_bwd) && block[13..].iter().all(|e| e.is_bwd));
        assert_eq!((block[13].site, block[25].site), ("wq_t", "down_t"));
        at += 26;
    }
    assert_eq!(at, 210);
    let b = schedule_ks_m1_exec_dims(&SchedDims::one_b(16)).unwrap();
    assert_eq!(b.len(), fwd_instances(16, 32, 8) + bwd_instances(16, 32, 8));
    assert_eq!(b.iter().filter(|e| !e.is_bwd).map(|e| e.k).collect::<Vec<_>>(), schedule_ks(16));
    // control: the forward-only list and its instance positions are untouched
    assert_eq!(schedule_ks_dims(&d, false).unwrap(), fk);
    assert_ne!(ex.iter().filter(|e| !e.is_bwd).nth(2).unwrap().first_round, (fk[0] + fk[1]) as u64);
    assert!(schedule_ks_m1_exec_dims(&SchedDims { layers: 0, ..d }).is_err());
}
