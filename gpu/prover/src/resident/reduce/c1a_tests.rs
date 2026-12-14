//! C1a: the prover's transcript equals the verifier arm's after each masked
//! unit (the next challenge is the same), so SC_FINALS is absorbed on both
//! sides. The lib control (ABSORB_OFF in masked_port/tests.rs) is lib-only;
//! here the control is a changed final, which must move the verifier digest.
#![cfg(test)]
#![allow(unused_imports, dead_code)]
use super::*;
use crate::resident::reduce::TEST_FORCE_PART_F as TEST_FORCE;
use crate::sumcheck_ext::eval_base_at_ext;
use ark_ff::{One, UniformRand};
use ark_std::test_rng;

fn rand_vec(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<B> {
    (0..n).map(|_| B::rand(rng)).collect()
}
fn rand_point(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<E> {
    (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect()
}
fn words_m() -> E {
    zkml_reduction::skel::msc_prove::scalar_from_words::<E>(&[0x1234_5678_9abc, 0x0fed_cba9_8765, 0x1111_2222_3333])
}

/// Rowscale (site :632): prover digest equals verifier digest after the unit.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn transcript_equal_after_masked_rowscale_unit() {
    let _s = crate::skel::attempt::test_serial();
    let _ = crate::skel::attempt::wipe();
    crate::skel::attempt::new_attempt();
    use zkml_reduction::resident::reduce::masked_port as mp;
    let mut rng = test_rng();
    let (nr, nc) = (3usize, 2usize);
    let (rows, cols) = (1usize << nr, 1usize << nc);
    let x = rand_vec(rows * cols, &mut rng);
    let scale = rand_vec(rows, &mut rng);
    let n: Vec<B> = (0..rows * cols).map(|i| x[i] * scale[i / cols]).collect();
    let point = rand_point(nr + nc, &mut rng);
    let n_claim = EvalClaim { value: eval_base_at_ext(&n, &point), point };
    let effs: Vec<Vec<E>> = (0..nr).map(|j| (0..if j + 1 == nr { 4 } else { 3 }).map(|_| rand_point(1, &mut rng)[0]).collect()).collect();
    let mut p = GpuPipeline::new();
    let x_dev = p.upload_base(&x);
    let mut pt = Transcript::new(b"c1a-rs");
    let before = pt.digest();
    let (_c, proof, _r) = rowscale_masked_core(&mut p, &x_dev, &scale, nr, nc, &n_claim, &mut pt, effs, words_m()).expect("masked core");
    assert_ne!(pt.digest(), before, "the unit moved the prover chain");
    mp::set_statement(true);
    mp::take_closings();
    let mut vt = Transcript::new(b"c1a-rs");
    mp::rowscale(&scale, None, nr, nc, &n_claim, &mut vt, &proof).expect("arm accepts");
    assert_eq!(mp::take_closings().len(), 1, "one unit counted");
    assert_eq!(pt.digest(), vt.digest(), "prover and verifier chains equal after the unit");
    // control: a changed final moves the verifier chain (or is refused)
    let mut bad = RowscaleReduceProof { sumcheck: proof.sumcheck.clone(), u_final: proof.u_final, x_final: proof.x_final, masked: proof.masked.clone() };
    bad.masked.as_mut().unwrap().finals[0] += E::one();
    let mut vb = Transcript::new(b"c1a-rs");
    let r = mp::rowscale(&scale, None, nr, nc, &n_claim, &mut vb, &bad);
    assert!(r.is_err() || vb.digest() != pt.digest(), "a changed final must not leave the chains equal");
    mp::take_closings();
    mp::set_statement(false);
}

/// Batch (site :2258): prover digest equals verifier digest after the unit.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn transcript_equal_after_masked_batch_unit() {
    let _s = crate::skel::attempt::test_serial();
    let _ = crate::skel::attempt::wipe();
    crate::skel::attempt::new_attempt();
    use zkml_reduction::resident::reduce::masked_port as mp;
    let mut rng = test_rng();
    let n = 4usize;
    let buf = rand_vec(1 << n, &mut rng);
    let claims: Vec<EvalClaim<E>> = (0..3)
        .map(|_| {
            let point = rand_point(n, &mut rng);
            EvalClaim { value: eval_base_at_ext(&buf, &point), point }
        })
        .collect();
    let effs: Vec<Vec<E>> = (0..n).map(|j| (0..if j + 1 == n { 4 } else { 3 }).map(|_| rand_point(1, &mut rng)[0]).collect()).collect();
    let mut p = GpuPipeline::new();
    let dev = p.upload_base(&buf);
    let mut pt = Transcript::new(b"c1a-hb");
    let before = pt.digest();
    let (_o, proof, _r) = batch_claims_masked_with(&mut p, &dev, n, &claims, &mut pt, effs, words_m()).expect("masked round");
    assert_ne!(pt.digest(), before, "the unit moved the prover chain");
    mp::set_statement(true);
    mp::take_closings();
    let mut vt = Transcript::new(b"c1a-hb");
    mp::batch(n, &claims, &mut vt, &proof).expect("arm accepts");
    assert_eq!(mp::take_closings().len(), 1, "one unit counted");
    assert_eq!(pt.digest(), vt.digest(), "prover and verifier chains equal after the unit");
    let mut bad = BatchClaimsProof { sumcheck: proof.sumcheck.clone(), f_final: proof.f_final, masked: proof.masked.clone() };
    bad.masked.as_mut().unwrap().finals[0] += E::one();
    let mut vb = Transcript::new(b"c1a-hb");
    let r = mp::batch(n, &claims, &mut vb, &bad);
    assert!(r.is_err() || vb.digest() != pt.digest(), "a changed final must not leave the chains equal");
    mp::take_closings();
    mp::set_statement(false);
}

/// Hadamard (site :2328): prover digest equals verifier digest after the unit (2 finals).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn transcript_equal_after_masked_hadamard_unit() {
    let _s = crate::skel::attempt::test_serial();
    let _ = crate::skel::attempt::wipe();
    crate::skel::attempt::new_attempt();
    use zkml_reduction::resident::reduce::masked_port as mp;
    let mut rng = test_rng();
    let n = 4usize;
    let av = rand_vec(1 << n, &mut rng);
    let bv = rand_vec(1 << n, &mut rng);
    let h: Vec<B> = av.iter().zip(&bv).map(|(x, y)| *x * *y).collect();
    let point = rand_point(n, &mut rng);
    let h_claim = EvalClaim { value: eval_base_at_ext(&h, &point), point };
    let mut p = GpuPipeline::new();
    let (ad, bd) = (p.upload_base(&av), p.upload_base(&bv));
    let degs = hadamard_masked_degs(n).unwrap();
    let effs: Vec<Vec<E>> = degs.iter().map(|d| (0..d + 1).map(|_| rand_point(1, &mut rng)[0]).collect()).collect();
    let m1 = zkml_reduction::skel::msc_prove::scalar_from_words::<E>(&[0x2222_3333_4444, 0x6666_7777_8888, 0x0abc_def0_1234]);
    let mut pt = Transcript::new(b"c1a-had");
    let before = pt.digest();
    let (_ca, _cb, proof, _r) = hadamard_reduce_masked_with(&mut p, &ad, &bd, n, &h_claim, &mut pt, effs, words_m(), m1).expect("masked round");
    assert_ne!(pt.digest(), before, "the unit moved the prover chain");
    mp::set_statement(true);
    mp::take_closings();
    let mut vt = Transcript::new(b"c1a-had");
    mp::hadamard(n, &h_claim, &mut vt, &proof).expect("arm accepts");
    assert_eq!(mp::take_closings().len(), 1, "one unit counted");
    assert_eq!(pt.digest(), vt.digest(), "prover and verifier chains equal after the unit");
    // control 1: a changed first final; control 2: a changed second final
    for k in 0..2usize {
        let mut bad = HadamardReduceProof { sumcheck: proof.sumcheck.clone(), a_final: proof.a_final, b_final: proof.b_final, masked: proof.masked.clone() };
        bad.masked.as_mut().unwrap().finals[k] += E::one();
        let mut vb = Transcript::new(b"c1a-had");
        let r = mp::hadamard(n, &h_claim, &mut vb, &bad);
        assert!(r.is_err() || vb.digest() != pt.digest(), "a changed final {k} must not leave the chains equal");
        mp::take_closings();
    }
    mp::set_statement(false);
}

/// RSOFF composed gate (CC-47): at 0xF4 the GPU prover and the verifier push the SAME
/// derived claim scale~(z) into their sinks (same point, same value); one changed clear
/// scale at the verifier moves it or is refused; 0x07 and 0x00 refuse the linked arm.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn rowscale_derived_claim_prover_equals_verifier_and_tamper_is_refused() {
    let _s = crate::skel::attempt::test_serial();
    let _ = crate::skel::attempt::wipe();
    crate::skel::attempt::new_attempt();
    use zkml_reduction::committed_rowscale::RowScaleRef;
    use zkml_reduction::resident::reduce::masked_port as mp;
    let link = |nr: usize| -> RowScaleRef<'static> {
        let c: &'static zkml_reduction::hash_pcs::LigeroCommitment =
            Box::leak(Box::new(zkml_reduction::hash_pcs::LigeroCommitment::open([7u8; 32])));
        let fracs: &'static [u32] = Box::leak(vec![0u32; 3].into_boxed_slice());
        let sink: &'static std::cell::RefCell<Vec<EvalClaim<E>>> = Box::leak(Box::new(std::cell::RefCell::new(Vec::new())));
        RowScaleRef { c, fracs, n_row_vars: nr, n_slot_vars: 2, n_pad_vars: 0, slot: 0, sink }
    };
    let mut rng = test_rng();
    let (nr, nc) = (3usize, 2usize);
    let (rows, cols) = (1usize << nr, 1usize << nc);
    let x = rand_vec(rows * cols, &mut rng);
    let scale = rand_vec(rows, &mut rng);
    let n: Vec<B> = (0..rows * cols).map(|i| x[i] * scale[i / cols]).collect();
    let point = rand_point(nr + nc, &mut rng);
    let n_claim = EvalClaim { value: eval_base_at_ext(&n, &point), point };
    let effs: Vec<Vec<E>> = (0..nr).map(|j| (0..if j + 1 == nr { 4 } else { 3 }).map(|_| rand_point(1, &mut rng)[0]).collect()).collect();
    let mut p = GpuPipeline::new();
    let x_dev = p.upload_base(&x);
    let mut pt = Transcript::new(b"rsoff-c");
    let (_c, proof, run) = rowscale_masked_core(&mut p, &x_dev, &scale, nr, nc, &n_claim, &mut pt, effs, words_m()).expect("masked core");
    // prover side: the derived claim exactly as rowscale_port_arm pushes it
    let (_, r_r) = n_claim.point.split_at(nc);
    let u: Vec<E> = eq_weights_ext(r_r).iter().zip(&scale).map(|(&e, &s)| e * lift(s)).collect();
    let u_final = crate::sumcheck_ext::eval_ext_mle(&u, &run.point);
    let pl = link(nr);
    pl.push_u_final(r_r, &run.point, u_final).expect("prover push");
    // verifier side at 0xF4
    let f4 = zkml_verifier::fasr_next::STMT_DEV;
    mp::set_statement(true);
    mp::set_statement_byte(f4);
    mp::take_closings();
    let vl = link(nr);
    let mut vt = Transcript::new(b"rsoff-c");
    mp::rowscale(&scale, Some(vl), nr, nc, &n_claim, &mut vt, &proof).expect("honest linked arm accepted at 0xF4");
    assert_eq!(mp::take_closings().len(), 1, "one closing counted");
    assert_eq!(pt.digest(), vt.digest(), "chains equal");
    let (ps, vs) = (pl.sink.borrow(), vl.sink.borrow());
    assert_eq!((ps.len(), vs.len()), (1, 1), "one derived claim each side");
    assert_eq!((ps[0].point.clone(), ps[0].value), (vs[0].point.clone(), vs[0].value), "prover and verifier derived claims equal");
    // tamper one clear scale
    let mut bad = scale.clone();
    bad[1] += B::one();
    let bl = link(nr);
    let mut vb = Transcript::new(b"rsoff-c");
    let r = mp::rowscale(&bad, Some(bl), nr, nc, &n_claim, &mut vb, &proof);
    let moved = r.is_err()
        || vb.digest() != pt.digest()
        || bl.sink.borrow().first().map(|c| (c.point.clone(), c.value)) != Some((vs[0].point.clone(), vs[0].value));
    assert!(moved, "a changed clear scale must not reproduce the honest derived claim");
    mp::take_closings();
    // refused by name at 0x07 and 0x00
    // Byte alone: unmasked statement; masked switch on: the link is refused.
    let mut refused = 0;
    for byte in [0x07u8, 0x00] {
        mp::set_statement_byte(byte);
        let e = mp::rowscale(&scale, Some(link(nr)), nr, nc, &n_claim, &mut Transcript::new(b"rsoff-c"), &proof).err().expect("refused");
        assert_eq!(e.why, zkml_reduction::resident::reduce::masked_arm::NAME_UNMASKED, "byte {byte:#04x} alone: NAME_UNMASKED");
        mp::set_statement(true);
        let e = mp::rowscale(&scale, Some(link(nr)), nr, nc, &n_claim, &mut Transcript::new(b"rsoff-c"), &proof).err().expect("refused");
        assert_eq!(e.why, mp::NAME_RS_LINK, "byte {byte:#04x} refused by exactly NAME_RS_LINK");
        refused += 1;
    }
    assert_eq!(refused, 2);
    mp::set_statement_byte(0);
    mp::take_closings();
    mp::set_statement(false);
}

/// RSOFF close-out: off 0xF4 the linked arm is the version-4 arm (same proof and chain).
/// Control: a hook taking every byte as Part F breaks the 0x00 arm. The 0xF4 outcome (accepted
/// by the verifier, refused by name elsewhere, link-off line once) is the 2 tests below:
/// `rowscale_port_arm_0xf4_accepted_and_linked_refused_by_name_elsewhere` and
/// `rowscale_port_arm_link_off_line_once_per_0xf4_call`. Verifier side: v4v/tests.rs
/// t_rsoff_clear_row_scales_at_0xf4_only.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn rowscale_port_arm_off_0xf4_is_the_v4_arm() {
    let _s = crate::skel::attempt::test_serial();
    let _ = crate::skel::attempt::wipe();
    crate::skel::attempt::new_attempt();
    use std::sync::atomic::Ordering::SeqCst;
    use zkml_reduction::committed_rowscale::RowScaleRef;
    let mut rng = test_rng();
    let (nr, nc) = (3usize, 2usize);
    let (rows, cols) = (1usize << nr, 1usize << nc);
    let x = rand_vec(rows * cols, &mut rng);
    let scale = rand_vec(rows, &mut rng);
    let n: Vec<B> = (0..rows * cols).map(|i| x[i] * scale[i / cols]).collect();
    let point = rand_point(nr + nc, &mut rng);
    let n_claim = EvalClaim { value: eval_base_at_ext(&n, &point), point };
    let mut p = GpuPipeline::new();
    let x_dev = p.upload_base(&x);
    let mk_link = || {
        let c: &'static zkml_reduction::hash_pcs::LigeroCommitment =
            Box::leak(Box::new(zkml_reduction::hash_pcs::LigeroCommitment::open([7u8; 32])));
        let fracs: &'static [u32] = Box::leak(vec![0u32; 3].into_boxed_slice());
        let sink: &'static std::cell::RefCell<Vec<EvalClaim<E>>> = Box::leak(Box::new(std::cell::RefCell::new(Vec::new())));
        RowScaleRef { c, fracs, n_row_vars: nr, n_slot_vars: 2, n_pad_vars: 0, slot: 0, sink }
    };
    let same = |a: &RowscaleReduceProof, b: &RowscaleReduceProof| {
        a.sumcheck.round_polys == b.sumcheck.round_polys && a.u_final == b.u_final && a.x_final == b.x_final && a.masked.is_none() && b.masked.is_none()
    };
    let run = |p: &mut GpuPipeline, byte: u8| {
        let mut stmt = [0u8; 16];
        stmt[8] = byte;
        let mut t = Transcript::new(b"rsoff-f2-p");
        let r = crate::resident::reduce::rowscale_port_arm(p, &x_dev, &scale, Some(mk_link()), nr, nc, &n_claim, &mut t, &stmt, "mlp_norm", 0);
        (r, t.digest())
    };
    let v4 = |p: &mut GpuPipeline| {
        let mut t = Transcript::new(b"rsoff-f2-p");
        let (c, pr) = crate::resident::reduce::rowscale_reduce_arm(p, &x_dev, &scale, Some(mk_link()), nr, nc, &n_claim, &mut t);
        (c, pr, t.digest())
    };
    let mut equal = 0;
    for byte in [0x00u8, 0x04, 0x07] {
        let (rv, dv) = run(&mut p, byte);
        let (_, pr_ref, d_ref) = v4(&mut p);
        let (_, pr) = rv.unwrap_or_else(|e| panic!("byte {byte:#04x} must take the v4 arm: {e}"));
        assert!(same(&pr, &pr_ref) && dv == d_ref, "byte {byte:#04x}: v4 proof and chain equal");
        equal += 1;
    }
    assert_eq!(equal, 3);
    // control: every byte as Part F breaks the 0x00 arm
    TEST_FORCE.store(true, SeqCst);
    let broke = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (rv, dv) = run(&mut p, 0x00);
        let (_, pr_ref, d_ref) = v4(&mut p);
        match rv {
            Err(_) => true,
            Ok((_, pr)) => !(same(&pr, &pr_ref) && dv == d_ref),
        }
    }));
    TEST_FORCE.store(false, SeqCst);
    assert!(broke.unwrap_or(true), "control: forcing Part F must break the 0x00 arm");
}

const F4: u8 = zkml_verifier::fasr_next::STMT_DEV;

/// Fixture of the 0xF4 port-arm tests: a 3 x 2 rowscale site and a fresh linked ref.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
struct PortFx {
    x_dev: DeviceResident<B>,
    scale: Vec<B>,
    n_claim: EvalClaim<E>,
}
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
const NR: usize = 3;
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
const NC: usize = 2;

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
fn port_fx(p: &mut GpuPipeline) -> PortFx {
    let mut rng = test_rng();
    let (rows, cols) = (1usize << NR, 1usize << NC);
    let x = rand_vec(rows * cols, &mut rng);
    let scale = rand_vec(rows, &mut rng);
    let n: Vec<B> = (0..rows * cols).map(|i| x[i] * scale[i / cols]).collect();
    let point = rand_point(NR + NC, &mut rng);
    let n_claim = EvalClaim { value: eval_base_at_ext(&n, &point), point };
    PortFx { x_dev: p.upload_base(&x), scale, n_claim }
}

#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
fn port_link() -> zkml_reduction::committed_rowscale::RowScaleRef<'static> {
    let c: &'static zkml_reduction::hash_pcs::LigeroCommitment =
        Box::leak(Box::new(zkml_reduction::hash_pcs::LigeroCommitment::open([7u8; 32])));
    let fracs: &'static [u32] = Box::leak(vec![0u32; 3].into_boxed_slice());
    let sink: &'static std::cell::RefCell<Vec<EvalClaim<E>>> = Box::leak(Box::new(std::cell::RefCell::new(Vec::new())));
    zkml_reduction::committed_rowscale::RowScaleRef { c, fracs, n_row_vars: NR, n_slot_vars: 2, n_pad_vars: 0, slot: 0, sink }
}

/// One call of rowscale_port_arm at `byte`; at a Part F byte the schedule is first advanced
/// past `swiglu` and `normed_batch` so `mlp_norm` (1 atom, as the arm's 1 final) is the next unit.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
fn port_call(
    p: &mut GpuPipeline,
    fx: &PortFx,
    byte: u8,
    link: zkml_reduction::committed_rowscale::RowScaleRef<'static>,
    t: &mut Transcript,
) -> Result<(EvalClaim<E>, RowscaleReduceProof), String> {
    if byte == F4 {
        // an unscheduled layer: place the 2 required units before mlp_norm (k is free here)
        crate::skel::msc_route::port_place("swiglu", 0, NR)?;
        crate::skel::msc_route::port_place("normed_batch", 0, NR)?;
    }
    let mut stmt = [0u8; 16];
    stmt[8] = byte;
    crate::resident::reduce::rowscale_port_arm(p, &fx.x_dev, &fx.scale, Some(link), NR, NC, &fx.n_claim, t, &stmt, "mlp_norm", 0)
}

/// RSOFFT (M-X103 (1) at arm level): the port arm at 0xF4 is accepted by the verifier arm at
/// 0xF4 (chains and derived claim equal); the same proof with a linked ref is refused by exactly
/// NAME_RS_LINK at 0x07, 0x04 and 0x00. Control: the 0xF4 accept of that proof, so the
/// refusal is the only difference between the accept and the 3 refusals (byte flip).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn rowscale_port_arm_0xf4_accepted_and_linked_refused_by_name_elsewhere() {
    let _s = crate::skel::attempt::test_serial();
    let _ = crate::skel::attempt::wipe();
    crate::skel::attempt::new_attempt();
    use zkml_reduction::resident::reduce::masked_port as mp;
    let mut p = GpuPipeline::new();
    let fx = port_fx(&mut p);
    let pl = port_link();
    let mut pt = Transcript::new(b"rsoff-t");
    let (claim, proof) = port_call(&mut p, &fx, F4, pl, &mut pt).expect("0xF4 port arm runs");
    assert!(proof.masked.is_some(), "the 0xF4 arm is the masked form");
    mp::set_statement(true);
    mp::set_statement_byte(F4);
    mp::take_closings();
    let vl = port_link();
    let mut vt = Transcript::new(b"rsoff-t");
    let vx = mp::rowscale(&fx.scale, Some(vl), NR, NC, &fx.n_claim, &mut vt, &proof).expect("CONTROL: linked arm accepted at 0xF4");
    assert_eq!((vx.point.clone(), vx.value), (claim.point.clone(), claim.value), "claims equal");
    assert_eq!(mp::take_closings().len(), 1, "one closing counted");
    assert_eq!(pt.digest(), vt.digest(), "chains equal");
    let (ps, vs) = (pl.sink.borrow(), vl.sink.borrow());
    assert_eq!((ps.len(), vs.len()), (1, 1), "one derived claim each side");
    assert_eq!((ps[0].point.clone(), ps[0].value), (vs[0].point.clone(), vs[0].value), "derived claims equal");
    // Byte alone: unmasked statement; masked switch on: the link is refused.
    let mut refused = 0usize;
    for byte in [0x07u8, 0x04, 0x00] {
        mp::set_statement_byte(byte);
        let e = mp::rowscale(&fx.scale, Some(port_link()), NR, NC, &fx.n_claim, &mut Transcript::new(b"rsoff-t"), &proof)
            .err()
            .unwrap_or_else(|| panic!("byte {byte:#04x} alone: a linked proof must be refused"));
        assert_eq!(e.why, zkml_reduction::resident::reduce::masked_arm::NAME_UNMASKED, "byte {byte:#04x} alone: NAME_UNMASKED");
        mp::set_statement(true);
        let e = mp::rowscale(&fx.scale, Some(port_link()), NR, NC, &fx.n_claim, &mut Transcript::new(b"rsoff-t"), &proof)
            .err()
            .unwrap_or_else(|| panic!("byte {byte:#04x}: a linked proof must be refused"));
        assert_eq!(e.why, mp::NAME_RS_LINK, "byte {byte:#04x} refused by exactly NAME_RS_LINK");
        refused += 1;
    }
    assert_eq!(refused, 3);
    mp::set_statement_byte(F4);
    mp::take_closings();
    mp::rowscale(&fx.scale, Some(port_link()), NR, NC, &fx.n_claim, &mut Transcript::new(b"rsoff-t"), &proof)
        .expect("CONTROL (after): the same proof and link accepted again at 0xF4");
    mp::take_closings();
    mp::set_statement_byte(0);
    mp::set_statement(false);
}

/// Child of `rowscale_port_arm_link_off_line_once_per_0xf4_call` (own process: the line goes to
/// stderr). Marks each call; env RSOFFT_MODE=force takes every byte as Part F (control).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
#[ignore = "child of rowscale_port_arm_link_off_line_once_per_0xf4_call: run by it, stderr is parsed"]
fn rowscale_port_arm_child_marks() {
    let _s = crate::skel::attempt::test_serial();
    let _ = crate::skel::attempt::wipe();
    crate::skel::attempt::new_attempt();
    use std::sync::atomic::Ordering::SeqCst;
    let force = std::env::var("RSOFFT_MODE").is_ok_and(|m| m == "force");
    let mut p = GpuPipeline::new();
    let fx = port_fx(&mut p);
    let bytes: &[u8] = if force { &[0x00] } else { &[0x00, 0x04, 0x07, F4] };
    if force {
        TEST_FORCE.store(true, SeqCst);
    }
    for &byte in bytes {
        eprintln!("RSOFFT-MARK {byte}");
        let mut t = Transcript::new(b"rsoff-m");
        let r = port_call(&mut p, &fx, byte, port_link(), &mut t);
        if !force {
            r.unwrap_or_else(|e| panic!("byte {byte:#04x}: arm must run: {e}"));
        }
    }
    TEST_FORCE.store(false, SeqCst);
    eprintln!("RSOFFT-MARK end");
}

/// RSOFFT (M-X103 (1)(i) at arm level): RS_LINK_OFF_LINE is printed exactly once by the 0xF4
/// call and 0 times by the calls at 0x00, 0x04, 0x07. Control: the child with the Part F hook on
/// prints it at 0x00, so the counter can see a leak. Runs the child test in own process.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[test]
fn rowscale_port_arm_link_off_line_once_per_0xf4_call() {
    let _s = crate::skel::attempt::test_serial();
    let _ = crate::skel::attempt::wipe();
    crate::skel::attempt::new_attempt();
    let line = zkml_reduction::resident::reduce::masked_port::RS_LINK_OFF_LINE;
    let name = format!("{}::rowscale_port_arm_child_marks", module_path!().split_once("::").expect("crate prefix").1);
    let counts = |mode: &str| -> Vec<(String, usize)> {
        let out = std::process::Command::new(std::env::current_exe().expect("exe"))
            .args(["--ignored", "--exact", &name, "--nocapture", "--test-threads=1"])
            .env("RSOFFT_MODE", mode)
            .output()
            .expect("child spawn");
        let (so, se) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success(), "child {mode} failed:\n{so}\n{se}");
        assert!(so.contains("1 passed"), "child {mode} must run exactly 1 test:\n{so}");
        let mut rows: Vec<(String, usize)> = Vec::new();
        for l in se.lines() {
            if let Some(m) = l.strip_prefix("RSOFFT-MARK ") {
                rows.push((m.to_string(), 0));
            } else if l.trim_end() == line {
                rows.last_mut().expect("line after a mark").1 += 1;
            }
        }
        rows
    };
    let honest = counts("honest");
    let want: Vec<(String, usize)> =
        [("0", 0), ("4", 0), ("7", 0), ("244", 1), ("end", 0)].iter().map(|&(a, b)| (a.to_string(), b)).collect();
    assert_eq!(honest, want, "link-off line count per byte");
    let force = counts("force");
    assert_eq!(force, vec![("0".to_string(), 1), ("end".to_string(), 0)], "CONTROL: forced Part F prints the line at 0x00");
}
