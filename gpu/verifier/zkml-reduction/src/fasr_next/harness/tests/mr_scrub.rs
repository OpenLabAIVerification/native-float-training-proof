//! The M_R copies of `finish` (the field form of the range multiplicities and
//! its clone in each range-table leaf) read zero after the epilogue proof, on an
//! honest layer that verifies, at k = 2 and k = 3.

use super::*;
use crate::fasr_next::field::gl3::Gl3;

fn run_k(k: u32, st: &LayerStmt, w: &[CastWitness]) -> Result<(), Option<Site>> {
    if k == 2 {
        run_full::<E>(st, w, &[], Cheat::default(), None).0
    } else {
        run_full::<Gl3>(st, w, &[], Cheat::default(), None).0
    }
}

#[test]
fn the_m_r_copies_of_finish_are_zero_after_the_epilogue() {
    let a = sat22();
    let st = layer(vec![a.clone()]);
    let w = vec![wit(&a, &[5, -9], &[])];
    for k in [2u32, 3] {
        MR_SCRUB_READBACK.with(|c| c.borrow_mut().clear());
        assert_eq!(run_k(k, &st, &w), Ok(()), "k {k}: the honest layer is accepted");
        let seen = MR_SCRUB_READBACK.with(|c| std::mem::take(&mut *c.borrow_mut()));
        let n = |what: &str| seen.iter().filter(|s| s.0 == what).count();
        assert!(n("mr_c") >= 1, "k {k}: the field form is scrubbed: {seen:?}");
        assert!(n("range_tab") >= 1, "k {k}: every range-table leaf is scrubbed: {seen:?}");
        assert!(seen.iter().all(|s| s.1), "k {k}: control: each copy held nonzero words: {seen:?}");
        assert!(seen.iter().all(|s| s.2), "k {k}: each copy reads zero after its scrub: {seen:?}");
        println!("MR_SCRUB k {k}: copies {} (mr_c {}, range_tab {})", seen.len(), n("mr_c"), n("range_tab"));
    }
}

// DEC-53 G-1: the field copy of M_R is zero after a layer whose M_R holds a
// device part (`P1DevSpec.mr_part`). The spec is built on the host here: no
// cast is skipped, the part adds 3 at 1 range-table entry the host count
// leaves at 0. This is the `phase1_dev` body (`phase1_inner` with a spec,
// without its C2' assert) and the real `LayerP` epilogue. A device-held layer
// is the GPU step (P2B device tests). Credit: Deepak Buddha.

/// A holder with no columns (nothing is skipped, so no group reads it).
struct NoCols;

impl Phase1Cols for NoCols {
    fn limbs(&self) -> Vec<Vec<Vec<Vec<B>>>> {
        Vec::new()
    }
    fn range_limbs(&self) -> Vec<Vec<Vec<Vec<B>>>> {
        Vec::new()
    }
    fn atoms(&self) -> Vec<[Vec<B>; 5]> {
        Vec::new()
    }
    fn req_legs(&self) -> Vec<[Vec<B>; requant::N_LEGS]> {
        Vec::new()
    }
    fn scrub(&mut self) {}
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// Readback of every M_R copy scrubbed by the epilogue of a layer whose
/// `mr_part` is nonzero, and the part's index in the host-visible `M_R`.
fn g1_run<C: ChallengeField>(skip_scrub: bool) -> (Vec<(&'static str, bool, bool)>, usize, u64) {
    let a = sat22();
    let st = layer(vec![a.clone()]);
    let w = vec![wit(&a, &[5, -9], &[])];
    let mut host = phase1_c(&st, &w, &[], None, &Cheat::default());
    let base = host.host_cols().mr.to_vec();
    let at = base.iter().position(|&m| m == 0).expect("an entry the host count leaves at 0");
    let mut part = vec![0u64; base.len()];
    part[at] = 3;
    let spec = P1DevSpec { skip_cast: vec![false; st.casts.len()], mr_part: SecretVec::new(part), holder: Box::new(NoCols) };
    let mut ph = phase1_inner(&st, &w, &[], None, &Cheat::default(), Some(spec));
    let got = ph.host_cols().mr[at];
    let claims = claims_for::<C>(&st, &w);
    let mut ch = chain_for(C::FIELD_ID, st.policy);
    absorb_p2(&st, &ph, &mut ch);
    let mut lp = LayerP::<C>::begin(&st, &mut ph, &w, &[], None, Cheat::default(), &mut ch);
    for u in st.units() {
        match u {
            Unit::Cast(i) => {
                lp.cast(i, &claims[i], &mut ch);
            }
            _ => panic!("the layer has casts only"),
        }
    }
    MR_SCRUB_READBACK.with(|c| c.borrow_mut().clear());
    MR_SCRUB_SKIP.with(|c| c.set(skip_scrub));
    let _ = lp.finish(&mut ch);
    MR_SCRUB_SKIP.with(|c| c.set(false));
    (MR_SCRUB_READBACK.with(|c| std::mem::take(&mut *c.borrow_mut())), at, got)
}

#[test]
fn g1_m_r_with_a_device_part_is_zero_after_the_epilogue_and_the_control_fails() {
    for k in [2u32, 3] {
        let (seen, at, got) = if k == 2 { g1_run::<E>(false) } else { g1_run::<Gl3>(false) };
        assert_eq!(got, 3, "k {k}: the part reached M_R at entry {at}");
        assert!(seen.iter().any(|s| s.0 == "mr_c"), "k {k}: the field form was scrubbed: {seen:?}");
        assert!(seen.iter().any(|s| s.0 == "range_tab"), "k {k}: the leaves were scrubbed: {seen:?}");
        assert!(seen.iter().all(|s| s.1), "k {k}: control: each copy held nonzero words: {seen:?}");
        assert!(seen.iter().all(|s| s.2), "k {k}: each copy reads zero after its scrub: {seen:?}");
        // Failing positive control: with the scrub skipped the same readback must read nonzero.
        let (ctl, _, _) = if k == 2 { g1_run::<E>(true) } else { g1_run::<Gl3>(true) };
        assert!(ctl.iter().any(|s| s.0 == "mr_c" && s.1 && !s.2), "k {k}: control: a skipped scrub leaves mr_c nonzero: {ctl:?}");
        println!("G1_MR_SCRUB k {k}: copies {} control_nonzero {}", seen.len(), ctl.iter().filter(|s| s.1 && !s.2).count());
    }
}

/// Chain wrapper that panics on the `hit_at`-th absorb of `target`.
struct PanicOnTag<F> {
    inner: F,
    target: crate::fasr_next::fs::Tag,
    hit_at: usize,
    hits: usize,
}

impl<F: FsChain> FsChain for PanicOnTag<F> {
    fn absorb(&mut self, tag: crate::fasr_next::fs::Tag, payload: &[u8]) {
        if tag == self.target {
            self.hits += 1;
            if self.hits == self.hit_at {
                panic!("injected epilogue unwind");
            }
        }
        self.inner.absorb(tag, payload);
    }
    fn squeeze_coords(&mut self, tag: crate::fasr_next::fs::Tag, k: u32) -> Vec<B> {
        self.inner.squeeze_coords(tag, k)
    }
    fn index(&mut self, tag: crate::fasr_next::fs::Tag, n: u64) -> u64 {
        self.inner.index(tag, n)
    }
    fn digest(&self) -> [u8; 32] {
        self.inner.digest()
    }
    fn tx_state(&self) -> Option<([u8; 32], u64)> {
        self.inner.tx_state()
    }
}

/// Unwind `LayerP::finish` at `target` (early `LS_ROOT` or mid-epilogue `FT_ROOTS`).
fn g1_unwind_run<C: ChallengeField>(
    at_range_tab: bool,
    skip_scrub: bool,
) -> (bool, Vec<(&'static str, bool, bool)>, usize, u64) {
    let a = sat22();
    let st = layer(vec![a.clone()]);
    let w = vec![wit(&a, &[5, -9], &[])];
    let mut host = phase1_c(&st, &w, &[], None, &Cheat::default());
    let base = host.host_cols().mr.to_vec();
    let at = base.iter().position(|&m| m == 0).expect("an entry the host count leaves at 0");
    let mut part = vec![0u64; base.len()];
    part[at] = 3;
    let spec = P1DevSpec { skip_cast: vec![false; st.casts.len()], mr_part: SecretVec::new(part), holder: Box::new(NoCols) };
    let mut ph = phase1_inner(&st, &w, &[], None, &Cheat::default(), Some(spec));
    let got = ph.host_cols().mr[at];
    let claims = claims_for::<C>(&st, &w);
    let mut ch = chain_for(C::FIELD_ID, st.policy);
    absorb_p2(&st, &ph, &mut ch);
    let mut lp = LayerP::<C>::begin(&st, &mut ph, &w, &[], None, Cheat::default(), &mut ch);
    for u in st.units() {
        match u {
            Unit::Cast(i) => {
                lp.cast(i, &claims[i], &mut ch);
            }
            _ => panic!("the layer has casts only"),
        }
    }
    let reps = if C::DEGREE == 2 { 2 } else { 1 };
    let (target, hit_at) = if at_range_tab {
        let rt_batch = st
            .epilogue_trees(reps)
            .iter()
            .position(|(_, ts)| ts.iter().any(|t| matches!(t, Tree::RangeTab { .. })))
            .expect("epilogue RangeTab batch")
            + 1;
        (FT_ROOTS, rt_batch)
    } else {
        (LS_ROOT, 1)
    };
    let mut pch = PanicOnTag { inner: ch, target, hit_at, hits: 0 };
    MR_SCRUB_READBACK.with(|c| c.borrow_mut().clear());
    MR_SCRUB_SKIP.with(|c| c.set(skip_scrub));
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _ = lp.finish(&mut pch);
    }))
    .is_err();
    MR_SCRUB_SKIP.with(|c| c.set(false));
    (panicked, MR_SCRUB_READBACK.with(|c| std::mem::take(&mut *c.borrow_mut())), reps, got)
}

#[test]
fn g1_m_r_copies_are_zero_on_panic_unwind_and_the_control_fails() {
    for k in [2u32, 3] {
        for at_range_tab in [false, true] {
            let (panicked, seen, reps, got) = if k == 2 {
                g1_unwind_run::<E>(at_range_tab, false)
            } else {
                g1_unwind_run::<Gl3>(at_range_tab, false)
            };
            assert!(panicked, "k {k} rt={at_range_tab}: finish must unwind before completion");
            assert_eq!(got, 3, "k {k}: the device part reached M_R");
            assert!(seen.iter().any(|s| s.0 == "mr_c"), "k {k} rt={at_range_tab}: mr_c dropped and scrubbed: {seen:?}");
            let rt_n = seen.iter().filter(|s| s.0 == "range_tab").count();
            if at_range_tab {
                assert_eq!(rt_n, reps, "k {k}: every live range_tab clone scrubbed on unwind: {seen:?}");
            }
            assert!(seen.iter().all(|s| s.1), "k {k} rt={at_range_tab}: control: each copy held nonzero words: {seen:?}");
            assert!(seen.iter().all(|s| s.2), "k {k} rt={at_range_tab}: each copy reads zero after unwind drop: {seen:?}");

            // Failing positive control: with MR_SCRUB_SKIP on, unwind leaves copies nonzero.
            let (ctl_p, ctl, _, _) = if k == 2 {
                g1_unwind_run::<E>(at_range_tab, true)
            } else {
                g1_unwind_run::<Gl3>(at_range_tab, true)
            };
            assert!(ctl_p, "k {k} rt={at_range_tab}: control must unwind");
            assert!(ctl.iter().any(|s| s.0 == "mr_c" && s.1 && !s.2), "k {k} rt={at_range_tab}: control mr_c nonzero: {ctl:?}");
            if at_range_tab {
                assert!(
                    ctl.iter().filter(|s| s.0 == "range_tab" && s.1 && !s.2).count() == reps,
                    "k {k}: control range_tab clones nonzero: {ctl:?}"
                );
            }
            println!(
                "G1_MR_UNWIND k {k} rt={at_range_tab}: copies {} control_nonzero {}",
                seen.len(),
                ctl.iter().filter(|s| s.1 && !s.2).count()
            );
        }
    }
}
