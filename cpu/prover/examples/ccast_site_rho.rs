//! **ρ AT THE WIRED COMMITTED-CAST SITES** — `COMMITTED_CAST_BUILD.md` §6 step 3.
//!
//! Everything in §9 and §10 is *bench* ρ: `prove_lean_cast` / `verify_lean_cast`
//! driven naked, against `cast::prove_chained_multi_ext` driven naked. §11.6
//! records the debt: *"no ρ was measured at a wired site"*, and §7.3 names the
//! kill number — **a 1.8× integration miss at a 2^23 site**.
//!
//! This harness closes it. Both arms go through the PRODUCTION entries:
//!
//! * prover   `zkml_proto::resident::reduce::cast_reduce_scaled`
//! * verifier `zkml_reduction::resident::reduce::verify_cast_reduce_scaled`
//!
//! so every integration cost the bench omitted is inside the measurement:
//! `p.materialize`, the `2^s` pre-multiply, the `as_fp8` fan-out, the
//! `decompose_exact_dyadic` reveal build, `absorb_cast_frac`,
//! `absorb_claims_ext` / `post_reveal_point`, the resident `eval_claim`, the
//! dispatch and the unscale.
//!
//! # The arm switch is the PRODUCTION gate, not a fork in this file
//!
//! The committed arm installs `CommittedCastOverride::on(n_vars)` — version 1,
//! `min_vars` lowered to the size under test — and the reveal arm installs
//! nothing, so `committed_cast_version()` reads 0 and the same call takes the
//! reveal. There is no second code path here. **Every rep asserts which arm it
//! actually got** (`committed.is_some()` / `revealed.len() == N`): a silent
//! fallback to the reveal would make ρ = 1.0, which is a lie and not a result.
//!
//! ```text
//! CARGO_TARGET_DIR=... RAYON_NUM_THREADS=1 \
//!   cargo run --release --example ccast_site_rho -- <lo> <hi> <vreps> <preps> <site>
//! ```
//! `site` = `1` (`attn.n1_wide`, `wide_frac == target_frac == 22`),
//! `2` (`mlp.normed`, the operand edge, `22 -> 18`), or `both`.

use ark_ff::UniformRand;
use zkml_proto::dyadic::Dyadic;
use zkml_proto::fp8::Fp8;
use zkml_proto::goldilocks::{Goldilocks as B, Goldilocks2 as E};
use zkml_proto::gpu_pipeline::GpuPipeline;
use zkml_proto::matmul::EvalClaim;
use zkml_proto::resident::reduce::cast_reduce_scaled;
use zkml_proto::sumcheck_ext::eval_base_at_ext;
use zkml_proto::transcript::Transcript;
use zkml_proto::wide;
use zkml_reduction::cast::CommittedCastOverride;
use zkml_reduction::committed_cast_lean::{
    committed_columns, site_params, slots, CastFtreeOverride, CastLookup, LeanCastProof, Slot,
};
use zkml_reduction::proof_codec::ProofWire;
use zkml_reduction::resident::reduce::{verify_cast_reduce_scaled, CastSite};

/// The two shapes §11.2 tabulates, with the fracs §8 MEASURED off the real
/// checkpoint (`layer 0 normed: frac 22 -> op_frac 18`; `n1 22`).
#[derive(Clone, Copy)]
struct Site {
    name: &'static str,
    wide_frac: u32,
    target_frac: u32,
}
const SITE1: Site = Site { name: "attn.n1_wide", wide_frac: 22, target_frac: 22 };
const SITE2: Site = Site { name: "mlp.normed", wide_frac: 22, target_frac: 18 };

/// `ccast_scaling::buffer_at`'s generator, verbatim in shape: magnitudes over the
/// whole fp8 dynamic range, capped below the saturating threshold so the
/// exception list is EMPTY — which is the regime `FUSED_CAST_COSTING.md` §11.6
/// measures at real 1B dims (`CLAMPED = 0`), and the one data-dependent term in
/// Design L's cost.
///
/// The magnitudes are generated at `target_frac` (that is the scale the cap and
/// the rounding are stated at), and the wide buffer is written at `wide_frac`, so
/// the reveal arm's `decompose_exact_dyadic(v, wide_frac, ..)` recovers exactly
/// these integers — which is what makes the two arms commit the same `w`
/// (§11.4).
fn site_buffer(n: usize, seed: u64, s: Site) -> (Vec<B>, Vec<Fp8>) {
    let t: u128 = 15u128 << (s.target_frac + 5);
    let top = (128 - t.leading_zeros()) - 1;
    let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let mut wide_v = Vec::with_capacity(n);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let r = next();
        let bits = (r % (top as u64 + 1)) as u32;
        let mut mag = if bits == 0 { 0 } else { (r >> 8) % (1u64 << bits) };
        if (mag as u128) >= t {
            mag = (t - 1) as u64;
        }
        let sgn = (r >> 63) & 1 == 1;
        wide_v.push(wide::fixed_point_to_field::<B>(sgn, mag, s.wide_frac));
        out.push(<Fp8 as Dyadic>::quantize_dyadic(sgn, mag, -(s.target_frac as i32)));
    }
    (wide_v, out)
}

/// The committed payload's WIRE size, structurally — `COMMITTED_CAST_BUILD.md`
/// §7.2's "**Added: UNMEASURED**".
///
/// A STRUCTURAL walk, kept alongside the exact `ProofWire` encode below as a
/// cross-check: 8 B per base element, 16 B per extension element, 32 B per
/// Merkle root, and `LigeroProofExt::proof_bytes()` — the repo's own
/// node-deduplicated accounting — for every opening. §11.6 says the codec does
/// not exist and `put` panics; that is stale (`proof_wire.rs:546`), so the two
/// numbers should agree and a divergence is a codec-vs-accounting drift.
///
/// **The LOOKUP sub-term is reported separately** (`lookup_bytes`) because it is
/// the only part the fraction tree touches, and a whole-argument delta hides the
/// substitution inside a constant-system term both arms pay identically.
fn lookup_bytes(lk: &CastLookup) -> usize {
    let sc2 = |v: &Vec<[E; 3]>| v.len() * 3 * 16;
    let sc3 = |v: &Vec<[E; 4]>| v.len() * 4 * 16;
    match lk {
        CastLookup::Logup(lk) => {
            // the REVEALED multiplicity vector, two helper roots, two
            // sum-checks, four helper values and their four openings
            lk.multiplicities.len() * 8
                + 2 * 32
                + sc2(&lk.sc_a.round_polys)
                + sc3(&lk.sc_b.round_polys)
                + 4 * 16
                + lk.h0_a_proof.proof_bytes()
                + lk.h1_a_proof.proof_bytes()
                + lk.h0_b_proof.proof_bytes()
                + lk.h1_b_proof.proof_bytes()
        }
        // `FTreeVirtualProof::census` counts the same way — two root fractions,
        // one COMMITTED multiplicity root, the two sides' GKR rounds, one
        // opening.
        CastLookup::FTree(f) => {
            let (roots, rounds, opens) = f.census();
            roots + rounds + opens
        }
    }
}

fn lean_proof_bytes(p: &LeanCastProof) -> usize {
    let sc3 = |v: &Vec<[E; 4]>| v.len() * 4 * 16;
    p.col_comms.len() * 32
        + p.exceptions.len() * 4
        + p.exc_open.len() * 3 * 16
        + p.exc_proof.iter().flatten().map(|o| o.proof_bytes()).sum::<usize>()
        + lookup_bytes(&p.lookup)
        // the reduced-point openings, the zero-check, the claim tie
        + p.open_lk.len() * 16
        + p.open_lk_proof.iter().map(|o| o.proof_bytes()).sum::<usize>()
        + sc3(&p.zc.round_polys)
        + 2 * 16
        + p.open_zc.len() * 16
        + p.open_zc_proof.iter().map(|o| o.proof_bytes()).sum::<usize>()
        + p.a_at.len() * 16
        + p.a_at_proof.iter().map(|o| o.proof_bytes()).sum::<usize>()
        + 16
        + p.w_at_proof.proof_bytes()
}

fn loadavg() -> f64 {
    std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next().and_then(|x| x.parse().ok()))
        .unwrap_or(f64::NAN)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let lo: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(19);
    let hi: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(21);
    let vreps: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(9);
    let preps: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(3);
    let which = a.get(5).cloned().unwrap_or_else(|| "both".into());
    let sites: Vec<Site> = match which.as_str() {
        "1" => vec![SITE1],
        "2" => vec![SITE2],
        _ => vec![SITE1, SITE2],
    };

    let threads = rayon::current_num_threads();
    eprintln!(
        "ccast_site_rho: threads={threads} vreps={vreps} preps={preps} load0={:.2}",
        loadavg()
    );
    for s in &sites {
        let sp = site_params(s.target_frac);
        assert!(sp.supported(), "site_params({}) unsupported", s.target_frac);
        // The SLOT census. LogUp cost is per SLOT-element, not per column, so the
        // padded slot count is what the cost tracks; `pads` is the share of it
        // that is one repeated constant (`Slot::Pad` = `mu*tag`).
        let (sl, _) = slots(&sp);
        let pads = sl.iter().filter(|x| matches!(x, Slot::Pad(_))).count();
        eprintln!(
            "  site {} wide_frac={} target_frac={} regime={} cols/elem={:?} \
             slots_padded={} slots_raw={} pads={} u_limbs={:?} w_limbs={:?}",
            s.name,
            s.wide_frac,
            s.target_frac,
            if sp.direct() { "DIRECT" } else { "LIMBED" },
            committed_columns(&sp),
            sl.len(),
            sl.len() - pads,
            pads,
            sp.u_limbs(),
            sp.w_limbs(),
        );
        assert!(!sp.direct(), "§8: every production site must be LIMBED at SITE_RANGE_BITS");
    }
    println!("site,n_vars,N,threads,rep,arm,prove_ms,verify_ms,load");

    for s in sites {
        for nv in lo..=hi {
            let n = 1usize << nv;
            // Per-shape profile leaves (`ZKML_PROFILE=1`): `arg.ccast_lean` is the
            // committed arm's whole cost and is what the W_BITS lever moves.
            zkml_proto::profile::reset();
            let shape_t0 = std::time::Instant::now();
            // The real site's shape: `d_model = 2048` columns, sequence rows.
            let nc = nv.min(11);
            let nr = nv - nc;
            let (wide_v, out) = site_buffer(n, 999 + nv as u64, s);
            let mut rng = ark_std::test_rng();
            let point: Vec<E> = (0..nv).map(|_| E::rand(&mut rng)).collect();
            let out_field: Vec<B> = out.iter().map(|o| o.to_field::<B>()).collect();
            let out_claim =
                EvalClaim { value: eval_base_at_ext(&out_field, &point), point: point.clone() };
            drop(out_field);

            let mut p = GpuPipeline::new();
            let dev = p.upload_base(&wide_v);

            // One PROVE per arm, up front: the objects the verify reps consume,
            // and the arm CENSUS. `_o` is dropped between the two, so the reveal
            // arm sees the production default (version 0).
            let t0 = std::time::Instant::now();
            let mut tp = Transcript::new(b"ccast-site-rho");
            let (rev_claim, rev_proof) = cast_reduce_scaled::<Fp8>(
                CastSite::CommittedEligible,
                &mut p,
                &dev,
                &out,
                nr,
                nc,
                s.wide_frac,
                s.target_frac,
                &out_claim,
                &mut tp,
            );
            let mut rev_p = t0.elapsed().as_secs_f64() * 1e3;
            assert!(rev_proof.committed.is_none(), "REVEAL arm must not be committed");
            assert_eq!(rev_proof.cast.revealed.len(), n, "REVEAL arm must reveal every element");
            let reveal_bytes = rev_proof.reveal_bytes;

            let t0 = std::time::Instant::now();
            let _o = CommittedCastOverride::on(nv);
            let mut tp = Transcript::new(b"ccast-site-rho");
            let (cc_claim, cc_proof) = cast_reduce_scaled::<Fp8>(
                CastSite::CommittedEligible,
                &mut p,
                &dev,
                &out,
                nr,
                nc,
                s.wide_frac,
                s.target_frac,
                &out_claim,
                &mut tp,
            );
            let mut cc_p = t0.elapsed().as_secs_f64() * 1e3;
            let cc_payload = cc_proof.committed.as_ref().expect(
                "COMMITTED arm took the REVEAL: the gate did not engage and rho would be a LIE",
            );
            assert!(cc_proof.cast.revealed.is_empty(), "a committed site reveals nothing");
            assert_eq!(cc_proof.reveal_bytes, 0);
            let committed_bytes = lean_proof_bytes(&cc_payload.lean);
            let cc_lk_bytes = lookup_bytes(&cc_payload.lean.lookup);
            assert!(!cc_payload.lean.lookup.is_ftree(), "the LogUp arm must not be a tree");
            // The EXACT wire size of each arm. `COMMITTED_CAST_BUILD.md` §11.6
            // says there is no `LeanCastProof` codec and that `put` panics on a
            // committed payload; that is STALE at this base — the codec landed
            // (`zkml-reduction/src/proof_wire.rs:546`), so §7.2's "Added:
            // UNMEASURED" can be closed with the real encoder rather than a walk.
            let wire = |pr: &zkml_reduction::resident::reduce::CastReduceProof<Fp8>| {
                let mut w = Vec::new();
                pr.put(&mut w);
                w.len()
            };
            let (rev_wire, cc_wire) = (wire(&rev_proof), wire(&cc_proof));
            drop(_o);

            // ARM 3 — the committed cast with its ONE merged lookup discharged by
            // the LogUp-GKR FRACTION TREE. Same production entry, one more flag.
            // Since `wire::VERSION` 16 the tree arm HAS a codec, so its exact
            // wire size is reported next to the structural walk (`ftree_wire`
            // vs `ftree_walk_bytes` on the LKBYTES line).
            let t0 = std::time::Instant::now();
            let _o = CommittedCastOverride::on(nv);
            let _f = CastFtreeOverride::on(true);
            let mut tp = Transcript::new(b"ccast-site-rho");
            let (ft_claim, ft_proof) = cast_reduce_scaled::<Fp8>(
                CastSite::CommittedEligible,
                &mut p,
                &dev,
                &out,
                nr,
                nc,
                s.wide_frac,
                s.target_frac,
                &out_claim,
                &mut tp,
            );
            let mut ft_p = t0.elapsed().as_secs_f64() * 1e3;
            let ft_payload = ft_proof.committed.as_ref().expect(
                "FTREE arm took the REVEAL: the gate did not engage and the ratio would be a LIE",
            );
            assert!(
                ft_payload.lean.lookup.is_ftree(),
                "FTREE arm fell back to the LogUp helper — the flag did not reach the prover"
            );
            let ftree_bytes = lean_proof_bytes(&ft_payload.lean);
            let ft_lk_bytes = lookup_bytes(&ft_payload.lean.lookup);
            let ft_wire = wire(&ft_proof);
            drop(_f);
            drop(_o);
            assert_eq!(
                ft_claim.value,
                eval_base_at_ext(&wide_v, &ft_claim.point),
                "FTREE arm's in-claim is not the true wide MLE"
            );
            assert_ne!(cc_claim.point, ft_claim.point, "the two lookups must squeeze different rho");

            // Each arm must land on the TRUE wide MLE. The POINTS differ by
            // construction — the committed arm absorbs Design L's transcript in
            // place of the reveal, which is fingerprint break #3 — so the
            // cross-arm invariant is the claim's CORRECTNESS, not its equality.
            assert_eq!(
                rev_claim.value,
                eval_base_at_ext(&wide_v, &rev_claim.point),
                "REVEAL arm's in-claim is not the true wide MLE"
            );
            assert_eq!(
                cc_claim.value,
                eval_base_at_ext(&wide_v, &cc_claim.point),
                "COMMITTED arm's in-claim is not the true wide MLE"
            );
            assert_ne!(rev_claim.point, cc_claim.point, "the two arms must squeeze different rho");

            let verify_rev = || {
                let mut tv = Transcript::new(b"ccast-site-rho");
                let r = verify_cast_reduce_scaled::<Fp8>(
                    CastSite::CommittedEligible,
                    &out_claim,
                    nv,
                    s.wide_frac,
                    s.target_frac,
                    &mut tv,
                    &rev_proof,
                );
                assert!(r.is_some(), "the honest REVEAL must verify at n_vars={nv}");
            };
            let verify_cc = || {
                let _o = CommittedCastOverride::on(nv);
                let mut tv = Transcript::new(b"ccast-site-rho");
                let r = verify_cast_reduce_scaled::<Fp8>(
                    CastSite::CommittedEligible,
                    &out_claim,
                    nv,
                    s.wide_frac,
                    s.target_frac,
                    &mut tv,
                    &cc_proof,
                );
                assert!(r.is_some(), "the honest COMMITTED discharge must verify at n_vars={nv}");
            };
            let verify_ft = || {
                let _o = CommittedCastOverride::on(nv);
                let _f = CastFtreeOverride::on(true);
                let mut tv = Transcript::new(b"ccast-site-rho");
                let r = verify_cast_reduce_scaled::<Fp8>(
                    CastSite::CommittedEligible,
                    &out_claim,
                    nv,
                    s.wide_frac,
                    s.target_frac,
                    &mut tv,
                    &ft_proof,
                );
                assert!(r.is_some(), "the honest FTREE discharge must verify at n_vars={nv}");
            };
            // Warm all three, untimed.
            verify_rev();
            verify_cc();
            verify_ft();

            // ALTERNATING A/B inside the rep loop, both sides.
            for rep in 0..vreps.max(preps) {
                if rep < preps {
                    if rep > 0 {
                        // rep 0's prove is the one taken above.
                        let t0 = std::time::Instant::now();
                        let mut tp = Transcript::new(b"ccast-site-rho");
                        let r = cast_reduce_scaled::<Fp8>(
                            CastSite::CommittedEligible,
                            &mut p,
                            &dev,
                            &out,
                            nr,
                            nc,
                            s.wide_frac,
                            s.target_frac,
                            &out_claim,
                            &mut tp,
                        );
                        let ms = t0.elapsed().as_secs_f64() * 1e3;
                        assert!(r.1.committed.is_none());
                        rev_p = rev_p.min(ms);
                        println!(
                            "{},{nv},{n},{threads},{rep},reveal-prove,{ms:.3},,{:.2}",
                            s.name,
                            loadavg()
                        );

                        let t0 = std::time::Instant::now();
                        let _o = CommittedCastOverride::on(nv);
                        let mut tp = Transcript::new(b"ccast-site-rho");
                        let r = cast_reduce_scaled::<Fp8>(
                            CastSite::CommittedEligible,
                            &mut p,
                            &dev,
                            &out,
                            nr,
                            nc,
                            s.wide_frac,
                            s.target_frac,
                            &out_claim,
                            &mut tp,
                        );
                        let ms = t0.elapsed().as_secs_f64() * 1e3;
                        assert!(r.1.committed.is_some(), "COMMITTED prove rep fell back to reveal");
                        cc_p = cc_p.min(ms);
                        println!(
                            "{},{nv},{n},{threads},{rep},committed-prove,{ms:.3},,{:.2}",
                            s.name,
                            loadavg()
                        );
                        drop(_o);

                        let t0 = std::time::Instant::now();
                        let _o = CommittedCastOverride::on(nv);
                        let _f = CastFtreeOverride::on(true);
                        let mut tp = Transcript::new(b"ccast-site-rho");
                        let r = cast_reduce_scaled::<Fp8>(
                            CastSite::CommittedEligible,
                            &mut p,
                            &dev,
                            &out,
                            nr,
                            nc,
                            s.wide_frac,
                            s.target_frac,
                            &out_claim,
                            &mut tp,
                        );
                        let ms = t0.elapsed().as_secs_f64() * 1e3;
                        assert!(
                            r.1.committed.as_ref().is_some_and(|c| c.lean.lookup.is_ftree()),
                            "FTREE prove rep did not run the tree"
                        );
                        ft_p = ft_p.min(ms);
                        println!(
                            "{},{nv},{n},{threads},{rep},ftree-prove,{ms:.3},,{:.2}",
                            s.name,
                            loadavg()
                        );
                    } else {
                        println!(
                            "{},{nv},{n},{threads},0,reveal-prove,{rev_p:.3},,{:.2}",
                            s.name,
                            loadavg()
                        );
                        println!(
                            "{},{nv},{n},{threads},0,committed-prove,{cc_p:.3},,{:.2}",
                            s.name,
                            loadavg()
                        );
                        println!(
                            "{},{nv},{n},{threads},0,ftree-prove,{ft_p:.3},,{:.2}",
                            s.name,
                            loadavg()
                        );
                    }
                }
                if rep < vreps {
                    let t0 = std::time::Instant::now();
                    verify_rev();
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    println!(
                        "{},{nv},{n},{threads},{rep},reveal-verify,,{ms:.4},{:.2}",
                        s.name,
                        loadavg()
                    );
                    let t0 = std::time::Instant::now();
                    verify_cc();
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    println!(
                        "{},{nv},{n},{threads},{rep},committed-verify,,{ms:.4},{:.2}",
                        s.name,
                        loadavg()
                    );
                    let t0 = std::time::Instant::now();
                    verify_ft();
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    println!(
                        "{},{nv},{n},{threads},{rep},ftree-verify,,{ms:.4},{:.2}",
                        s.name,
                        loadavg()
                    );
                }
            }
            eprintln!(
                "BYTES,{},{nv},{n},reveal_fs_bytes,{reveal_bytes},committed_walk_bytes,\
                 {committed_bytes},reveal_wire,{rev_wire},committed_wire,{cc_wire},\
                 fs_delta,{},wire_delta,{},peak_rss_mib,{}",
                s.name,
                reveal_bytes as i64 - committed_bytes as i64,
                rev_wire as i64 - cc_wire as i64,
                zkml_proto::profile::peak_rss_bytes().unwrap_or(0) >> 20,
            );
            // The LOOKUP sub-term on its own, which is the only thing the tree
            // substitutes for. A whole-argument delta hides the swap inside a
            // constraint system both arms pay identically.
            eprintln!(
                "LKBYTES,{},{nv},{n},logup_lookup,{cc_lk_bytes},ftree_lookup,{ft_lk_bytes},\
                 ftree_walk_bytes,{ftree_bytes},ftree_wire,{ft_wire}",
                s.name,
            );
            let _ = shape_t0;
            // PROFILED PASSES, one per arm, each with its OWN `reset()`. A single
            // report over a window in which three arms ran is not a phase split
            // of any of them.
            if zkml_proto::profile::enabled() {
                for (name, ftree) in [("committed", false), ("ftree", true)] {
                    zkml_proto::profile::reset();
                    let t0 = std::time::Instant::now();
                    let _o = CommittedCastOverride::on(nv);
                    let _f = CastFtreeOverride::on(ftree);
                    let mut tp = Transcript::new(b"ccast-site-rho");
                    let r = cast_reduce_scaled::<Fp8>(
                        CastSite::CommittedEligible,
                        &mut p,
                        &dev,
                        &out,
                        nr,
                        nc,
                        s.wide_frac,
                        s.target_frac,
                        &out_claim,
                        &mut tp,
                    );
                    assert_eq!(
                        r.1.committed.as_ref().map(|c| c.lean.lookup.is_ftree()),
                        Some(ftree),
                        "the PROFILED pass must be the arm it is labelled"
                    );
                    zkml_proto::profile::print_report(
                        &format!("{} nv={nv} arm={name}", s.name),
                        t0.elapsed(),
                    );
                }
                zkml_proto::profile::reset();
                let t0 = std::time::Instant::now();
                let mut tp = Transcript::new(b"ccast-site-rho");
                let r = cast_reduce_scaled::<Fp8>(
                    CastSite::CommittedEligible,
                    &mut p,
                    &dev,
                    &out,
                    nr,
                    nc,
                    s.wide_frac,
                    s.target_frac,
                    &out_claim,
                    &mut tp,
                );
                assert!(r.1.committed.is_none(), "the PROFILED reveal pass must be the reveal");
                zkml_proto::profile::print_report(
                    &format!("{} nv={nv} arm=reveal", s.name),
                    t0.elapsed(),
                );
            }
        }
    }
}
