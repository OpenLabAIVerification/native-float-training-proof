//! **THE ROTATION LINK, PROVER SIDE.** Step 5 of
//! `docs/findings/model-pin-under-hiding.md` §E (Route 2).
//!
//! The argument, the wire format, the verifier and the chain walk are all in
//! `zkml_reduction::commitment_link` — read that module first; this file is the
//! six lines an owner runs to produce one. The split is the
//! `archive:verifier-boundary` / `TCB_SPLIT_MAP` rule: anything the AUDITOR executes
//! lives in the auditor's crate, and what stays here is the part that needs a
//! prover state, which is the one object the auditor's crate cannot name.
//!
//! # When an owner runs it
//!
//! A registered hiding commitment has a LIFETIME budget of
//! `K_MAX_OPENINGS` openings (`hide_seed::charge_persisted_open` counts them on
//! disk, across processes). When it runs out, the owner commits the same tensor
//! under a FRESH seed and publishes a link from the old root to the new one. An
//! auditor holding the original registration then walks the chain
//! (`zkml_verify_file --links`), and the registration keeps its meaning without
//! ever being re-issued.
//!
//! **A link spends one opening of EACH side**, charged like any other through
//! `charge_open`. So an interior commitment of a chain serves `K − 2` proofs, not
//! `K`: one opening as a successor, one as a predecessor. The registered root
//! `C_0` is opened exactly once, ever.

use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroPcs, LigeroProverState, MultilinearPcsProve};
use zkml_reduction::commitment_link::{link_point, CommitmentLink};
use zkml_reduction::hash_pcs::LigeroCommitment;

/// Open both commitments at one transcript-squeezed point and package the two
/// openings as a link.
///
/// # The value is the OLD side's, and there is no prover-side equality assert
///
/// An honest link is between two commitments of one tensor, so the two openings
/// produce the same value and which one is shipped does not matter. A prover that
/// hands two DIFFERENT tensors gets a link that does not verify — the single
/// `value` field is checked against both roots, so the second `verify_ext` fails.
/// That is deliberately left to the verifier rather than made a panic here: the
/// refusal is the property worth gating, and a prover that panicked first would
/// make the gate unwritable against the real prover
/// (`tests::a_link_between_two_different_tensors_is_refused`).
pub fn prove_link(
    pcs: &LigeroPcs,
    old: (&LigeroProverState<Goldilocks>, &LigeroCommitment),
    new: (&LigeroProverState<Goldilocks>, &LigeroCommitment),
    n_vars: usize,
) -> CommitmentLink {
    let (old_p, old_c) = old;
    let (new_p, new_c) = new;
    // THE POINT IS DERIVED, NOT CHOSEN: one definition, called by both sides, and
    // it absorbs BOTH roots before squeezing. See the module doc in
    // `zkml_reduction::commitment_link` for why `root_b` has to be in there.
    let (mut t, point) = link_point(&old_c.root, &new_c.root, n_vars);
    let (value, old_open) = pcs.open_ext(old_p, &point, &mut t);
    let (_v2, new_open) = pcs.open_ext(new_p, &point, &mut t);
    CommitmentLink {
        old_root: old_c.root,
        new_root: new_c.root,
        n_vars,
        value,
        old_open,
        new_open,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::goldilocks::Goldilocks as F;
    use crate::hash_pcs::MultilinearPcs;
    use ark_ff::UniformRand;
    use zkml_reduction::commitment_link::{verify_link, walk_chain};

    fn tensor(n: usize, tag: u64) -> Vec<F> {
        use ark_std::rand::SeedableRng;
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(tag);
        (0..1usize << n).map(|_| F::rand(&mut rng)).collect()
    }

    /// A HIDING commitment of `t`, at the shipped `T`. Fresh pad per call, which
    /// is what a rotation is.
    fn hidden(pcs: &LigeroPcs, t: &[F], n: usize) -> (LigeroProverState<F>, LigeroCommitment) {
        let pad = zkml_reduction::hash_pcs::pad_len(n, pcs.queries, true);
        assert_eq!(
            pad,
            zkml_reduction::hash_pcs::K_MAX_OPENINGS * pcs.queries,
            "n_vars={n} cannot carry the full pad; `hiding_is_a_promise_here` would refuse it"
        );
        MultilinearPcs::<F>::commit_with_pad(pcs, t, n, pad)
    }

    /// **THE LINK, BOTH ARMS.** An honest rotation of ONE tensor verifies; a
    /// "link" between commitments of two DIFFERENT tensors does not.
    ///
    /// The second arm is the whole point of the argument: the two multilinears
    /// disagree at all but `n/2^128` of the points in `GF(p²)^n`, and the point is
    /// squeezed from a transcript that has absorbed both roots, so the prover
    /// cannot have chosen it.
    #[test]
    fn a_link_between_two_different_tensors_is_refused() {
        let pcs = LigeroPcs::shipped();
        let n = 13;
        let w = tensor(n, 1);
        let (a, ac) = hidden(&pcs, &w, n);
        let (b, bc) = hidden(&pcs, &w, n);
        assert_ne!(ac.root, bc.root, "a rotation draws a fresh pad, so a fresh root");
        let good = prove_link(&pcs, (&a, &ac), (&b, &bc), n);
        assert!(verify_link(&pcs, &good), "an honest rotation must verify");

        // …and the same construction over a DIFFERENT tensor.
        let other = tensor(n, 2);
        let (c, cc) = hidden(&pcs, &other, n);
        let bad = prove_link(&pcs, (&a, &ac), (&c, &cc), n);
        assert!(!verify_link(&pcs, &bad), "a link between two tensors must NOT verify");
    }

    /// The codec, and the three files that must not be confused with each other.
    #[test]
    fn the_link_codec_round_trips_and_is_total() {
        let pcs = LigeroPcs::shipped();
        let n = 13;
        let w = tensor(n, 3);
        let (a, ac) = hidden(&pcs, &w, n);
        let (b, bc) = hidden(&pcs, &w, n);
        let l = prove_link(&pcs, (&a, &ac), (&b, &bc), n);
        let bytes = l.to_bytes();
        let back = CommitmentLink::from_bytes(&bytes).expect("round trip");
        assert!(verify_link(&pcs, &back), "a decoded link must verify like the original");
        assert_eq!(back.to_bytes(), bytes, "the codec must be canonical");

        // TOTALITY. Every truncation, garbage, trailing bytes, a stale version.
        // (Every 64th cut: 2^13 openings are ~0.6 MB and the decoder is the same
        // one `malformed_*` files exercise byte by byte elsewhere.)
        for cut in (0..bytes.len()).step_by(64) {
            assert!(CommitmentLink::from_bytes(&bytes[..cut]).is_err(), "truncation at {cut}");
        }
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(CommitmentLink::from_bytes(&trailing).is_err());
        assert!(CommitmentLink::from_bytes(b"not a link").is_err());
        let mut stale = bytes.clone();
        stale[8..12].copy_from_slice(&(zkml_reduction::commitment_link::LINK_VERSION + 1).to_le_bytes());
        assert!(CommitmentLink::from_bytes(&stale).is_err());
    }

    /// A link is bound to the DIRECTION and to the ROOTS it was squeezed from:
    /// swap them, or re-label either, and the point moves.
    #[test]
    fn a_relabelled_or_reversed_link_does_not_verify() {
        let pcs = LigeroPcs::shipped();
        let n = 13;
        let w = tensor(n, 4);
        let (a, ac) = hidden(&pcs, &w, n);
        let (b, bc) = hidden(&pcs, &w, n);
        let l = prove_link(&pcs, (&a, &ac), (&b, &bc), n);

        let mut reversed = CommitmentLink::from_bytes(&l.to_bytes()).unwrap();
        std::mem::swap(&mut reversed.old_root, &mut reversed.new_root);
        assert!(!verify_link(&pcs, &reversed), "the transcript absorbs the roots IN ORDER");

        let mut relabelled = CommitmentLink::from_bytes(&l.to_bytes()).unwrap();
        relabelled.new_root[0] ^= 1;
        assert!(!verify_link(&pcs, &relabelled), "a root the prover did not commit to");
    }

    /// **THE CHAIN**: two rotations of one tensor walk from the registered root to
    /// the statement's root; the same chain with a link REMOVED, or REORDERED,
    /// does not.
    #[test]
    fn a_chain_of_two_links_walks_and_a_broken_one_does_not() {
        let pcs = LigeroPcs::shipped();
        let n = 13;
        let w = tensor(n, 5);
        let (c0, r0) = hidden(&pcs, &w, n);
        let (c1, r1) = hidden(&pcs, &w, n);
        let (c2, r2) = hidden(&pcs, &w, n);
        let l1 = prove_link(&pcs, (&c0, &r0), (&c1, &r1), n);
        let l2 = prove_link(&pcs, (&c1, &r1), (&c2, &r2), n);
        let (reg, stmt) = (vec![r0.root], vec![r2.root]);

        assert_eq!(walk_chain(&pcs, &reg, &stmt, &[l1, l2]), Ok(()));

        // Rebuilt rather than cloned — `CommitmentLink` owns openings that are not
        // `Clone`, and a decode is what an auditor does anyway.
        let (l1, l2) = (prove_link(&pcs, (&c0, &r0), (&c1, &r1), n), prove_link(&pcs, (&c1, &r1), (&c2, &r2), n));
        let e = walk_chain(&pcs, &reg, &stmt, &[l2, l1]).expect_err("a REORDERED chain");
        assert!(e.starts_with("links[0]") && e.contains("OUT OF ORDER"), "{e}");

        let l1 = prove_link(&pcs, (&c0, &r0), (&c1, &r1), n);
        let e = walk_chain(&pcs, &reg, &stmt, &[l1]).expect_err("a chain with a link REMOVED");
        assert!(e.starts_with("chain: root 0") && e.contains("does not reach"), "{e}");

        // The empty chain is the steady state: no rotation, so the statement must
        // carry the registered roots exactly.
        assert_eq!(walk_chain(&pcs, &reg, &reg, &[]), Ok(()));
        assert!(walk_chain(&pcs, &reg, &stmt, &[]).is_err(), "…and nothing else");
    }

    /// **THE BYTE CENSUS.** What one link costs, per width, at the shipped
    /// `T = 342` with hiding and the mask row on.
    ///
    /// Denominators, all on the same line as the number: bytes are of ONE
    /// `CommitmentLink` file (framing + two `LigeroProofExt`s + one GF(p²) value),
    /// and the per-ROTATION figure multiplies by the number of committed weight
    /// tensors, which at L = 16 is `7·L + 2 = 114` (`w_unemb`, `w_embed`, and
    /// per layer the four fused attention projections and three MLP ones).
    ///
    /// 17, 20 and 22 are measured here. The two widths a REAL L=16 rotation is
    /// mostly made of — 24 (the MLP triples) and 28 (embedding/unembedding) — are
    /// in `a_link_at_the_reference_widths_is_measured`, `#[ignore]`d for its
    /// footprint and not for its interest: it is the test that produces the
    /// per-rotation figure for the reference shape.
    #[test]
    fn the_link_byte_census() {
        let pcs = LigeroPcs::shipped();
        for n in [17usize, 20, 22] {
            let w = tensor(n, 7);
            let t0 = std::time::Instant::now();
            let (a, ac) = hidden(&pcs, &w, n);
            let (b, bc) = hidden(&pcs, &w, n);
            let tc = t0.elapsed();
            let t1 = std::time::Instant::now();
            let l = prove_link(&pcs, (&a, &ac), (&b, &bc), n);
            let tp = t1.elapsed();
            let bytes = l.to_bytes();
            let t2 = std::time::Instant::now();
            assert!(verify_link(&pcs, &l), "n_vars={n}");
            let tv = t2.elapsed();
            println!(
                "LINK n_vars={n} T={} pad={} : {} B per link ({:.3} MB), {} B per 114-tensor \
                 rotation ({:.1} MB) | prove {:.3} s, verify {:.3} s, 2 commits {:.3} s",
                pcs.queries,
                zkml_reduction::hash_pcs::pad_len(n, pcs.queries, true),
                bytes.len(),
                bytes.len() as f64 / 1e6,
                114 * bytes.len(),
                114.0 * bytes.len() as f64 / 1e6,
                tp.as_secs_f64(),
                tv.as_secs_f64(),
                tc.as_secs_f64(),
            );
            // A link is TWO openings and change; if it ever stops being that, the
            // number above is measuring something else.
            assert!(bytes.len() > 2 * (16 * (1usize << n) / 64), "n_vars={n}: implausibly small");
        }
    }

    /// **THE REFERENCE-SHAPE ROTATION BILL.** The two widths the census above
    /// cannot afford — 24 (the MLP triples) and 28 (embedding/unembedding) — and
    /// the L=16 total they complete.
    ///
    /// `#[ignore]` for FOOTPRINT, not for interest: two 2^28 hiding commitments
    /// are ~20 GiB of resident prover state. Run it deliberately, or on the box,
    /// and put the numbers in `docs/findings/model-pin-under-hiding.md` §B.
    ///
    /// At real Llama-3.2-1B widths one ROTATION is `7·L + 2 = 114` links:
    /// `w_embed` + `w_unemb` at `n_vars = 28`, and per layer the fused Wq/Wo at
    /// 22, the fused Wk/Wv at 20, and gate/up/down at 24.
    #[test]
    #[ignore = "~20 GiB and minutes: two 2^28 hiding commitments. Run deliberately; the numbers go in model-pin-under-hiding.md §B"]
    fn a_link_at_the_reference_widths_is_measured() {
        let pcs = LigeroPcs::shipped();
        let mut by_width = std::collections::HashMap::new();
        for n in [24usize, 28] {
            let w = tensor(n, 8);
            let (a, ac) = hidden(&pcs, &w, n);
            let (b, bc) = hidden(&pcs, &w, n);
            let t1 = std::time::Instant::now();
            let l = prove_link(&pcs, (&a, &ac), (&b, &bc), n);
            let tp = t1.elapsed();
            let bytes = l.to_bytes().len();
            let t2 = std::time::Instant::now();
            assert!(verify_link(&pcs, &l));
            let tv = t2.elapsed();
            by_width.insert(n, bytes);
            println!(
                "LINK n_vars={n} T={} : {bytes} B per link ({:.3} MB) | prove {:.3} s, \
                 verify {:.3} s",
                pcs.queries,
                bytes as f64 / 1e6,
                tp.as_secs_f64(),
                tv.as_secs_f64()
            );
        }
        // …and the widths the cheap census already has, re-measured here so the
        // L=16 total below is one run's arithmetic and not two logs added up.
        for n in [20usize, 22] {
            let w = tensor(n, 9);
            let (a, ac) = hidden(&pcs, &w, n);
            let (b, bc) = hidden(&pcs, &w, n);
            let l = prove_link(&pcs, (&a, &ac), (&b, &bc), n);
            by_width.insert(n, l.to_bytes().len());
        }
        let per_layer = 2 * by_width[&22] + 2 * by_width[&20] + 3 * by_width[&24];
        let total = 2 * by_width[&28] + 16 * per_layer;
        println!(
            "ROTATION at L=16 (Llama-3.2-1B widths): 114 links = 2x n28 + 16x(2x n22 + 2x n20 \
             + 3x n24) = {total} B ({:.1} MB). Denominator: ONE `.zkp` at the reference shape \
             is 51 880 075 123 B, so one rotation is {:.3} % of one proof.",
            total as f64 / 1e6,
            100.0 * total as f64 / 51_880_075_123.0
        );
    }

    // ---------------------------------------------------------------------
    // RED TEAM 2026-09-16 (`redteam-route2-0916`).
    // ---------------------------------------------------------------------

    /// **COULD NOT BREAK — `n_vars` is a PROVER-CHOSEN field and it does not buy
    /// a downgrade.** Nothing an auditor holds says how wide a registered tensor
    /// is: `ModelRegistration` publishes roots, not shapes, and `CommitmentLink`
    /// carries its own `n_vars`. So the field is handed to the verifier rather
    /// than derived, which is the shape of the defect class this tree keeps
    /// hitting — but it is handed to BOTH `verify_ext` calls and to
    /// [`link_point`], so a wrong value moves the squeezed point AND the
    /// row/column split AND the expected pad width at once, and the Merkle paths
    /// no longer have the right depth for the claimed `n_enc`.
    ///
    /// Gated because the argument is "the shape is over-determined by the root",
    /// which is only true while `verify_ext` keeps checking it. Both directions,
    /// because only one of them is a width the honest commitment could even have
    /// been built at.
    #[test]
    fn a_link_that_lies_about_its_width_is_refused() {
        let pcs = LigeroPcs::shipped();
        let n = 13;
        let w = tensor(n, 21);
        let (a, ac) = hidden(&pcs, &w, n);
        let (b, bc) = hidden(&pcs, &w, n);
        let honest = prove_link(&pcs, (&a, &ac), (&b, &bc), n);
        assert!(verify_link(&pcs, &honest));
        for claimed in [n - 1, n + 1] {
            let mut lying = CommitmentLink::from_bytes(&honest.to_bytes()).unwrap();
            lying.n_vars = claimed;
            assert!(
                !verify_link(&pcs, &lying),
                "a link claiming n_vars={claimed} for a 2^{n} tensor must not verify"
            );
        }
    }

    /// **FINDING — THE CHAIN'S END IS HANDED TO THE AUDITOR, SO "THIS COMMITMENT
    /// STILL HAS OPENINGS LEFT" IS NOT CHECKED BY ANYTHING.** Not a forgery: the
    /// pin survives. A limitation, gated so it cannot be forgotten.
    ///
    /// [`walk_chain`] accepts any PREFIX of the true chain — the links it walks
    /// are the ones the owner chose to publish, and stopping early is
    /// indistinguishable from not having rotated. `C_1` below is superseded by
    /// `C_2`, and an auditor handed only `C_0 → C_1` accepts a statement at `C_1`
    /// exactly as it accepts one at `C_2`.
    ///
    /// Why that matters: rotation exists because a hiding commitment may be opened
    /// `K_MAX_OPENINGS` times before the queried-column channel re-opens
    /// (`zkml_reduction::hash_pcs::pad_len`). The budget is enforced ONLY on the
    /// prover's own disk (`zkml_proto::hide_seed::charge_persisted_open`, in the
    /// directory `ZKML_HIDE_LEDGER` names — one the auditor never sees and cannot
    /// check, and which two prover hosts must be configured to share:
    /// `hide_seed::tests::the_lifetime_ledger_must_not_move_with_the_seed_file`).
    /// So `VERIFIED … BOUND` establishes "the registered tensor ran"; it does not
    /// establish "and its pad still masks". Nothing in the .zkp, the registration
    /// or the chain could: the count is not a public quantity.
    ///
    /// The honest statement of what a chain buys is therefore *"the auditor's
    /// registration reaches this commitment"* and not *"this commitment is
    /// current"*. `docs/findings/model-pin-under-hiding.md` §B should say so.
    ///
    /// **Why the author's suite could not express this.**
    /// `a_chain_of_two_links_walks_and_a_broken_one_does_not` varies the LINKS
    /// against a fixed statement at the chain's end; a prefix is not a break of
    /// that chain, it is a different (shorter) chain reaching a different
    /// statement, so no assertion in it is about staleness.
    #[test]
    fn a_chain_may_stop_at_a_superseded_commitment_and_the_auditor_cannot_tell() {
        let pcs = LigeroPcs::shipped();
        let n = 13;
        let w = tensor(n, 22);
        let (c0, r0) = hidden(&pcs, &w, n);
        let (c1, r1) = hidden(&pcs, &w, n);
        let (c2, r2) = hidden(&pcs, &w, n);
        let l1 = prove_link(&pcs, (&c0, &r0), (&c1, &r1), n);
        let l2 = prove_link(&pcs, (&c1, &r1), (&c2, &r2), n);
        let reg = vec![r0.root];

        // The full chain, and the prefix. BOTH are accepted, and the auditor is
        // handed which one it sees.
        assert_eq!(walk_chain(&pcs, &reg, &vec![r2.root], &[l1, l2]), Ok(()));
        let l1 = prove_link(&pcs, (&c0, &r0), (&c1, &r1), n);
        assert_eq!(
            walk_chain(&pcs, &reg, &vec![r1.root], &[l1]),
            Ok(()),
            "a statement at a SUPERSEDED commitment is accepted — the chain says reachable, \
             never current"
        );

        // …and a SELF-link is accepted too, for the same reason: it is a true
        // statement ("the same tensor, still") about one commitment. It costs two
        // openings of the lifetime budget and buys the chain nothing, which is why
        // `zkml_expect_from_model --rotate` refuses to MAKE one — but a chain it
        // is handed may contain any number of them.
        let selfish = prove_link(&pcs, (&c0, &r0), (&c0, &r0), n);
        assert!(verify_link(&pcs, &selfish), "a link from a commitment to itself is true");
        assert_eq!(walk_chain(&pcs, &reg, &reg, &[selfish]), Ok(()));
    }
}
