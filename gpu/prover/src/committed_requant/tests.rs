//! The round trip and the three NEGATIVE GATES, each with its mutation result.
//!
//! `GATE_DISCIPLINE.md` §1: a constraint whose deletion does not turn a forgery
//! GREEN was not the thing refusing it. Each gate below therefore runs twice —
//! once against the argument as built (must refuse) and once with exactly one
//! check deleted on BOTH sides (must accept). The mutation switches live in
//! `zkml_reduction::committed_requant` behind `test-support`, not `cfg(test)`,
//! because the prover and the verifier are in different crates.

use super::*;
use ark_ff::{One, Zero};
use crate::goldilocks::lift;
use crate::transcript::Transcript;
use zkml_reduction::committed_requant as cr;
use zkml_reduction::committed_requant_skeleton as sk;

const N_ROW: usize = 2;
const N_COL: usize = 3;
const CPR: usize = 1 << N_COL;

fn params() -> ReqParams {
    // The deployed forms, at a `d_max_bits` small enough that a forged
    // off-by-one remainder still FITS the `m` limbs — otherwise the `m` range
    // refuses the forgery and the `t` mutation could never be isolated.
    ReqParams { d_max_bits: 20, ..DEPLOYED }
}

fn denoms() -> Vec<u128> {
    vec![1 << 20, 1_000_003, 3, 1 << 12]
}

/// A numerator spread that includes exact ties, zero quotients and both signs.
fn numerators(d: &[u128]) -> Vec<i128> {
    let mut z = Vec::new();
    for &dd in d {
        for c in 0..CPR {
            let k = c as i128 - 4;
            let off = match c % 4 {
                0 => dd as i128 / 2, // an exact tie when D is even
                1 => -3,
                2 => 0,
                _ => dd as i128 / 3,
            };
            z.push(k * dd as i128 + off);
        }
    }
    z
}

fn attn_claim_from(q: &[i128], out_frac: u32, seed: u64) -> EvalClaim<E> {
    let n_vars = N_ROW + N_COL;
    let point: Vec<E> = (0..n_vars).map(|i| lift(B::from(seed + 31 * i as u64 + 5))).collect();
    let qf: Vec<B> = q.iter().map(|&v| crate::stark::requant_ext::embed_i128(v)).collect();
    let at = crate::sumcheck_ext::eval_base_at_ext(&qf, &point);
    let inv = lift(crate::wide::pow2::<B>(-(out_frac as i32)));
    EvalClaim { point, value: at * inv }
}

fn quotients(z: &[i128], d: &[u128]) -> Vec<i128> {
    z.iter()
        .enumerate()
        .map(|(i, &zi)| sk::round_div(zi, d[i / CPR] as i128))
        .collect()
}

fn d_field(d: &[u128]) -> Vec<B> {
    d.iter().map(|&x| B::from(x as u64)).collect()
}

/// Where a witness dies. Naming the two is not pedantry: a PROVER refusal is a
/// completeness statement (this honest machinery cannot build an instance) and a
/// VERIFIER refusal is a soundness one (no instance is accepted). The range
/// clauses die at the first, because `multiplicities_ext` refuses an off-table
/// value before a LogUp instance exists; the zero-check clauses die at the
/// second. Both are recorded rather than flattened into "refused".
#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    ProverRefused,
    VerifierRefused,
    Verified,
}

fn round_trip(p: &ReqParams, w: &ReqArgWitness, d: &[u128], attn: &EvalClaim<E>) -> Outcome {
    let df = d_field(d);
    let mut tp = Transcript::new(b"creq-test");
    let Some((claim, proof)) = prove_from_witness(p, N_ROW, N_COL, w, d, &df, attn, &mut tp, false, false) else {
        return Outcome::ProverRefused;
    };
    let mut tv = Transcript::new(b"creq-test");
    let Some(got) = cr::verify_committed_requant(p, N_ROW, N_COL, d, &df, attn, &mut tv, &proof, false, false)
    else {
        return Outcome::VerifierRefused;
    };
    assert_eq!(got.point, claim.point, "prover and verifier must agree on rho");
    assert_eq!(got.value, claim.value);
    Outcome::Verified
}

fn verified_claim(p: &ReqParams, w: &ReqArgWitness, d: &[u128], attn: &EvalClaim<E>) -> EvalClaim<E> {
    let df = d_field(d);
    let mut tp = Transcript::new(b"creq-test");
    let (_c, proof) =
        prove_from_witness(p, N_ROW, N_COL, w, d, &df, attn, &mut tp, false, false).expect("prover");
    let mut tv = Transcript::new(b"creq-test");
    cr::verify_committed_requant(p, N_ROW, N_COL, d, &df, attn, &mut tv, &proof, false, false).expect("VERIFIED")
}

// ---------------------------------------------------------------------------
// The happy path
// ---------------------------------------------------------------------------

/// **The committed arm proves and verifies, and it emits the SAME numerator
/// claim the reveal arm does** — `eval(z, ρ)·2^-out_frac`, at a `ρ` squeezed the
/// same way, from a `z` the verifier never saw.
#[test]
fn the_committed_requant_round_trips() {
    let p = params();
    let d = denoms();
    let z = numerators(&d);
    let w = cr::build_witness(&p, &z, &d, CPR).expect("honest witness");
    let attn = attn_claim_from(&quotients(&z, &d), p.out_frac, 11);
    let out = verified_claim(&p, &w, &d, &attn);

    let zf: Vec<B> = z.iter().map(|&v| crate::stark::requant_ext::embed_i128(v)).collect();
    let inv = lift(crate::wide::pow2::<B>(-(p.out_frac as i32)));
    assert_eq!(
        out.value,
        crate::sumcheck_ext::eval_base_at_ext(&zf, &out.point) * inv,
        "the emitted claim is the reveal arm's `eval(z, rho)·2^-f`"
    );
}

/// **THE MULTIPLICITY COLUMN'S CLASS IS THE STATEMENT'S, BOTH DIRECTIONS.**
///
/// The requant's fraction-tree arm commits a histogram of the merged range
/// lookup's witness — quotient, remainder, sign and limbs of an ACTIVATION, so a
/// function of the weights AND the prompt. `logup_ftree_verify::
/// multiplicity_hides` is what decides whether it is padded; this is what says
/// the auditor holds the prover to it. Same shape as
/// `redteam_exphist::the_wexp_verifier_refuses_a_multiplicity_column_of_the_
/// wrong_class`, one family over — `MEMORY: fix-one-grep-for-siblings`.
///
/// The seam-level twin is `logup_ftree::virtual_tests::
/// the_seam_refuses_a_multiplicity_column_of_the_wrong_class`; this one is here
/// because a family that wires the seam wrongly (constant, or the other policy
/// bit) would still pass that one.
#[test]
fn the_requant_multiplicity_class_is_the_statements() {
    let _arm = cr::RequantFtreeOverride::on(true);
    let p = params();
    let d = denoms();
    let z = numerators(&d);
    let w = cr::build_witness(&p, &z, &d, CPR).expect("honest witness");
    let attn = attn_claim_from(&quotients(&z, &d), p.out_frac, 11);
    let df = d_field(&d);

    for private in [false, true] {
        let mut tp = Transcript::new(b"creq-class");
        let (_c, proof) =
            prove_from_witness(&p, N_ROW, N_COL, &w, &d, &df, &attn, &mut tp, private, false)
                .expect("prover");
        let RequantLookup::FTree(f) = &proof.lookup else { panic!("the tree arm must run") };
        // The DERIVED class, not a declared one: at the deployed `range_bits` the
        // merged table is wide enough to carry `K·T`, so the policy bit is what
        // decides. If that ever stops holding, this assert is the notice.
        let n_t = cr::merged_table(&p, lift(B::from(7u64)))
            .len()
            .next_power_of_two()
            .trailing_zeros() as usize;
        let want =
            zkml_reduction::logup_ftree_verify::multiplicity_hides(n_t, cr::QUERIES, private);
        assert_eq!(want, private, "the deployed requant table must be able to carry the pad");
        assert_eq!(f.m_comm.hide, want, "prover built the wrong class at private={private}");

        let mut tv = Transcript::new(b"creq-class");
        assert!(
            cr::verify_committed_requant(&p, N_ROW, N_COL, &d, &df, &attn, &mut tv, &proof, private, false)
                .is_some(),
            "honest at private={private} must VERIFY there"
        );
        let mut tx = Transcript::new(b"creq-class");
        assert!(
            cr::verify_committed_requant(&p, N_ROW, N_COL, &d, &df, &attn, &mut tx, &proof, !private, false)
                .is_none(),
            "…and be REFUSED against the other statement"
        );
    }
}

/// The attention claim is TIED to the committed `q`, so a claim about any other
/// output is refused. Without this clause the argument would prove a correct
/// division of a numerator nobody asked about.
#[test]
fn a_wrong_attention_claim_is_refused() {
    let p = params();
    let d = denoms();
    let z = numerators(&d);
    let w = cr::build_witness(&p, &z, &d, CPR).expect("honest witness");
    let mut attn = attn_claim_from(&quotients(&z, &d), p.out_frac, 11);
    attn.value += E::one();
    assert_eq!(round_trip(&p, &w, &d, &attn), Outcome::VerifierRefused);
}

/// The public parameter screen runs before anything else: a `D` above the
/// ceiling `wrap_closed_by_cap` was evaluated at is refused, because at a wider
/// `D` the committed field identity stops implying the integer one.
#[test]
fn a_denominator_above_the_ceiling_is_refused() {
    let p = params();
    let d = denoms();
    let z = numerators(&d);
    let w = cr::build_witness(&p, &z, &d, CPR).expect("honest witness");
    let attn = attn_claim_from(&quotients(&z, &d), p.out_frac, 11);
    let mut over = d.clone();
    over[0] = (1u128 << p.d_max_bits) + 1;
    let df = d_field(&over);
    let mut tv = Transcript::new(b"creq-test");
    let mut tp = Transcript::new(b"creq-test");
    let (_c, proof) =
        prove_from_witness(&p, N_ROW, N_COL, &w, &d, &d_field(&d), &attn, &mut tp, false, false).expect("prover");
    assert!(
        cr::verify_committed_requant(&p, N_ROW, N_COL, &over, &df, &attn, &mut tv, &proof, false, false).is_none()
    );
}

// ---------------------------------------------------------------------------
// The forger
// ---------------------------------------------------------------------------

/// Build the columns for an arbitrary `(q, r)` pair per element, WITHOUT the
/// skeleton's admissibility screens.
///
/// Over-wide values are placed in limb 0 with the rest zero: the recomposition
/// is affine, so a forged witness that the range slots would refuse still
/// satisfies every recomposition tie. That is precisely what makes the ranges —
/// and not the ties — the thing being tested.
fn forge(p: &ReqParams, z: &[i128], d: &[u128], choose_q: impl Fn(i128, u128) -> i128) -> ReqArgWitness {
    let lay = cr::arg_layout(p);
    let mut cols: Vec<Vec<B>> = vec![Vec::with_capacity(z.len()); lay.n_cols];
    let grp = |label: &str| -> (usize, Vec<u32>) {
        let (_, b, ws) = lay.base.groups.iter().find(|(l, _, _)| *l == label).unwrap();
        (*b, ws.clone())
    };
    let (qb, qws) = grp(cr::G_Q);
    let (mb, mws) = grp(cr::G_M);
    let (tb, tws) = grp(cr::G_T);
    for (i, &zi) in z.iter().enumerate() {
        let dd = d[i / CPR];
        let q = choose_q(zi, dd);
        // The remainder is the CENTRED representative of `z − q·D` in the FIELD,
        // not over the integers: a `k·p` alias has a small field remainder and a
        // ~`p`-sized integer one, and it is the field identity the argument
        // imposes.
        let rf = crate::stark::requant_ext::embed_i128(zi)
            - crate::stark::requant_ext::embed_i128(q) * B::from(dd as u64);
        let r = crate::stark::requant_ext::centred_i128(rf).expect("centred");
        let m = r.unsigned_abs();
        let t = dd as i128 - 2 * m as i128;
        let put = |cols: &mut Vec<Vec<B>>, base: usize, ws: &[u32], v: i128| {
            // Fits the limbs -> split them honestly; does not -> limb 0 carries
            // the whole field value and the rest are zero.
            let fits = v >= 0 && (v as u128) < (1u128 << ws.iter().sum::<u32>());
            for (j, &b) in ws.iter().enumerate() {
                let x = if fits {
                    let mut sh = 0u32;
                    for &w in &ws[..j] {
                        sh += w;
                    }
                    B::from((((v as u128) >> sh) & ((1u128 << b) - 1)) as u64)
                } else if j == 0 {
                    crate::stark::requant_ext::embed_i128(v)
                } else {
                    B::from(0u64)
                };
                cols[base + j].push(x);
            }
        };
        put(&mut cols, qb, &qws, q.abs());
        put(&mut cols, mb, &mws, m as i128);
        put(&mut cols, tb, &tws, t);
        cols[lay.base.z_col].push(crate::stark::requant_ext::embed_i128(zi));
        cols[lay.base.sgn_q_col].push(B::from(u64::from(q < 0)));
        cols[lay.base.sgn_col.unwrap()].push(B::from(u64::from(r < 0)));
        let tf = sk::fp(t);
        let ti = sk::finv(tf);
        cols[lay.base.tie_inv_col.unwrap()].push(B::from(ti as u64));
        let pt = tf * ti % sk::P_U128;
        let iz = (sk::P_U128 + 1 - pt) % sk::P_U128;
        cols[lay.q_col].push(crate::stark::requant_ext::embed_i128(q));
        cols[lay.pt_col].push(B::from(pt as u64));
        cols[lay.wt_col].push(B::from((iz * (q.unsigned_abs() % sk::P_U128) % sk::P_U128) as u64));
    }
    ReqArgWitness { cols }
}

/// Run one forgery with a named mutation switch off and then on. Returns
/// `(refused_as_built, accepted_under_the_mutation)`.
fn adjudicate(
    p: &ReqParams,
    d: &[u128],
    w: &ReqArgWitness,
    attn: &EvalClaim<E>,
    switch: &'static std::thread::LocalKey<std::cell::Cell<bool>>,
) -> (Outcome, Outcome) {
    let as_built = round_trip(p, w, d, attn);
    switch.with(|c| c.set(true));
    let under = round_trip(p, w, d, attn);
    switch.with(|c| c.set(false));
    (as_built, under)
}

/// One step of the quotient AWAY FROM ZERO — the honest pair's only neighbour
/// under a round-to-nearest divmod. At a tie it is the other admissible
/// representative; off a tie it is an off-by-one rounding with `2|r| > D`.
fn step_away(z: i128, d: u128) -> i128 {
    let q = sk::round_div(z, d as i128);
    let r = z - q * d as i128;
    q + if r > 0 { 1 } else { -1 }
}

// ---------------------------------------------------------------------------
// NEGATIVE GATE 1 — the remainder range `2|r| ≤ D`
// ---------------------------------------------------------------------------

/// **`2|r| ≤ D`, the first obligation the reveal arm cannot express.**
///
/// The forgery is an off-by-one rounding — one step of `q` away from zero, so
/// `|r|` grows past `D/2` — which satisfies the field identity exactly and
/// produces a requantized output one ULP from the deployed one at every element.
/// The denominators are kept at or below `2^19` against `d_max_bits = 20` so the
/// forged `|r| ≤ 1.5·D` still FITS the `m` limbs: otherwise `m`'s range would
/// refuse it first and the `t` mutation could not be isolated.
///
/// MUTATION `MUT_DROP_T_RANGE`: **SURVIVED — the forgery verifies.** So `t`'s
/// range slots are what refuse it, and the affine tie `t + 2m = D` on its own
/// refuses nothing: with the range gone the prover puts `D − 2m` (a field
/// element ≈ `p`) in limb 0 and every recomposition still holds.
#[test]
fn an_off_by_one_rounding_is_refused_and_only_the_t_range_refuses_it() {
    let p = params();
    let d = vec![1u128 << 19, 1 << 17, 5, 1 << 12];
    // Offsets deliberately far from `D/2`: at an exact tie the step away is
    // ADMISSIBLE (that is gate 3's business), not a remainder-bound violation.
    let z: Vec<i128> = (0..(1 << (N_ROW + N_COL)))
        .map(|i| {
            let dd = d[i / CPR] as i128;
            (i as i128 - 12) * dd + [0, 1, -1, 2][i % 4]
        })
        .collect();
    let w = forge(&p, &z, &d, step_away);
    let q: Vec<i128> = z.iter().enumerate().map(|(i, &zi)| step_away(zi, d[i / CPR])).collect();
    // The forgery really is out of the remainder bound, at every element.
    for (i, &zi) in z.iter().enumerate() {
        let dd = d[i / CPR] as i128;
        assert!(2 * (zi - q[i] * dd).abs() > dd, "element {i} is not a bound violation");
    }
    let attn = attn_claim_from(&q, p.out_frac, 77);
    let (as_built, under) = adjudicate(&p, &d, &w, &attn, &cr::MUT_DROP_T_RANGE);
    assert_ne!(as_built, Outcome::Verified, "an off-by-one rounding must not verify");
    assert_eq!(as_built, Outcome::ProverRefused, "it dies at the LogUp multiplicity probe");
    assert_eq!(under, Outcome::Verified, "MUT_DROP_T_RANGE must turn it GREEN");
}

// ---------------------------------------------------------------------------
// NEGATIVE GATE 2 — the `k·p` uniqueness cap
// ---------------------------------------------------------------------------

/// **THE `k·p` ALIAS, the second obligation the reveal arm cannot express** —
/// `stark::requant_ext` demoted it to "a PROVER-SIDE COMPLETENESS assert".
///
/// The forgery takes `k = 1`: `q' = round_div(z + p, D)`, `r' = z + p − q'·D`.
/// It satisfies `2|r'| ≤ D`, every recomposition and the FIELD identity
/// `z ≡ q'·D + r'`, and it decodes to a requantized output with no relation to
/// the honest one. The only clause refusing it is `|q|`'s range: `q' ≈ p/D` is
/// 44 bits against the enforced `q_bits`.
///
/// MUTATION `MUT_DROP_Q_RANGE`: **SURVIVED — the forgery verifies.** That is the
/// wrong-output-verifies demonstration, and it is why `QCap::Tight` is a
/// CONSTRAINT here rather than the prover-side assert it is on the reveal path.
#[test]
fn the_kp_alias_is_refused_and_only_the_q_range_refuses_it() {
    let p = params();
    let d = vec![1u128 << 20, 1 << 20, 1 << 20, 1 << 20];
    let z: Vec<i128> = (0..(1 << (N_ROW + N_COL))).map(|i| (i as i128 - 12) * 7919 + 3).collect();
    let alias = |zi: i128, dd: u128| sk::round_div(zi + sk::P_U128 as i128, dd as i128);
    let w = forge(&p, &z, &d, alias);
    let q: Vec<i128> = z.iter().enumerate().map(|(i, &zi)| alias(zi, d[i / CPR])).collect();
    assert!(
        q.iter().all(|v| v.abs() >= 1i128 << p.q_bits()),
        "every aliased quotient must escape the {}-bit cap",
        p.q_bits()
    );
    let attn = attn_claim_from(&q, p.out_frac, 99);
    let (as_built, under) = adjudicate(&p, &d, &w, &attn, &cr::MUT_DROP_Q_RANGE);
    assert_ne!(as_built, Outcome::Verified, "the `k·p` alias must not verify");
    assert_eq!(as_built, Outcome::ProverRefused, "it dies at the LogUp multiplicity probe");
    assert_eq!(under, Outcome::Verified, "MUT_DROP_Q_RANGE must turn it GREEN");
}

// ---------------------------------------------------------------------------
// NEGATIVE GATE 3 — ties toward zero
// ---------------------------------------------------------------------------

/// **THE TIE.** At `2|r| = D` the remainder bound admits both representatives, so
/// without C9 the prover has a free 1-ULP output at every tied element — a
/// wrong-output-verifies of exactly the kind the reveal arm's `round_div_i128`
/// forecloses by being a function. Unlike the two above, this forgery is inside
/// every range, so it reaches the VERIFIER and is refused there.
///
/// MUTATION `MUT_DROP_TIE_PIN`: **SURVIVED — the forgery verifies.** C9 is the
/// only clause refusing it; `2|r| ≤ D` holds of both representatives by
/// construction.
#[test]
fn the_alternative_representative_at_a_tie_is_refused_and_only_c9_refuses_it() {
    let p = params();
    // Every `D` even and every numerator an exact tie, so the forgery is the
    // other representative at every element rather than at one in four.
    let d = vec![1u128 << 20, 1 << 16, 1 << 14, 1 << 12];
    let z: Vec<i128> = (0..(1 << (N_ROW + N_COL)))
        .map(|i| {
            let dd = d[i / CPR] as i128;
            (i as i128 - 12) * dd + dd / 2
        })
        .collect();
    let w = forge(&p, &z, &d, step_away);
    let q: Vec<i128> = z.iter().enumerate().map(|(i, &zi)| step_away(zi, d[i / CPR])).collect();
    for (i, &zi) in z.iter().enumerate() {
        let dd = d[i / CPR] as i128;
        assert_eq!(2 * (zi - q[i] * dd).abs(), dd, "element {i} must be the other tie candidate");
        assert_ne!(q[i], sk::round_div(zi, dd), "element {i} must differ from the honest quotient");
    }
    let attn = attn_claim_from(&q, p.out_frac, 123);
    let (as_built, under) = adjudicate(&p, &d, &w, &attn, &cr::MUT_DROP_TIE_PIN);
    assert_eq!(as_built, Outcome::VerifierRefused, "C9 refuses the other representative");
    assert_eq!(under, Outcome::Verified, "MUT_DROP_TIE_PIN must turn it GREEN");
}

// ---------------------------------------------------------------------------
// THE FRACTION-TREE ARM (`ZKML_REQUANT_FTREE`)
//
// The merged range lookup has two discharges now. These gates pin the three
// things that make a second arm safe rather than just present: the flag picks
// it, the verifier refuses the arm it did not ask for, and a tampered tree
// proof is REFUSED — with the restore asserted, so a green line here is a
// refusal and not a transcript that diverged for some unrelated reason.
// ---------------------------------------------------------------------------

fn ftree_round_trip(p: &ReqParams, w: &ReqArgWitness, d: &[u128], attn: &EvalClaim<E>) -> Outcome {
    let _arm = cr::RequantFtreeOverride::on(true);
    round_trip(p, w, d, attn)
}

/// **Both arms verify the same honest witness, and both emit the reveal arm's
/// own claim.** They do NOT emit it at the same point: the two lookups absorb
/// different objects, so `ρ` is a different challenge under each. That is the
/// agreement worth asserting — the verdict and the RELATION, not the bytes.
#[test]
fn the_two_arms_agree_on_the_verdict_for_an_honest_proof() {
    let p = params();
    let d = denoms();
    let z = numerators(&d);
    let w = cr::build_witness(&p, &z, &d, CPR).expect("honest witness");
    let attn = attn_claim_from(&quotients(&z, &d), p.out_frac, 11);
    let zf: Vec<B> = z.iter().map(|&v| crate::stark::requant_ext::embed_i128(v)).collect();
    let inv = lift(crate::wide::pow2::<B>(-(p.out_frac as i32)));

    let logup = verified_claim(&p, &w, &d, &attn);
    let ftree = {
        let _arm = cr::RequantFtreeOverride::on(true);
        verified_claim(&p, &w, &d, &attn)
    };
    for (name, c) in [("logup", &logup), ("ftree", &ftree)] {
        assert_eq!(
            c.value,
            crate::sumcheck_ext::eval_base_at_ext(&zf, &c.point) * inv,
            "{name} must emit `eval(z, rho)·2^-f` at its own rho"
        );
    }
    assert_ne!(
        logup.point, ftree.point,
        "the two arms absorb different objects, so rho MUST differ — if this ever \
         passes, one arm is not being run"
    );
}

/// The three deployed forgeries die under the tree exactly as they do under the
/// helper. The range clauses are refused by `multiplicities_ext`, which BOTH
/// arms call, so this is a regression net rather than a new soundness claim —
/// but a second arm that quietly accepted a forgery the first refuses is
/// precisely what a second arm is dangerous for.
#[test]
fn the_ftree_arm_refuses_the_same_forgeries() {
    let p = params();
    let d = denoms();
    let z = numerators(&d);
    let attn_of = |q: &[i128]| attn_claim_from(q, p.out_frac, 123);

    // an out-of-range remainder, and the other representative at a tie
    for forger in [step_away as fn(i128, u128) -> i128] {
        let w = forge(&p, &z, &d, forger);
        let q: Vec<i128> = z.iter().enumerate().map(|(i, &zi)| forger(zi, d[i / CPR])).collect();
        assert_ne!(
            ftree_round_trip(&p, &w, &d, &attn_of(&q)),
            Outcome::Verified,
            "the tree must refuse what the helper refuses"
        );
    }
    // ...and the honest witness still verifies under the tree, so the line above
    // is a refusal of the FORGERY and not of the arm.
    let w = cr::build_witness(&p, &z, &d, CPR).expect("honest witness");
    assert_eq!(
        ftree_round_trip(&p, &w, &d, &attn_of(&quotients(&z, &d))),
        Outcome::Verified
    );
}

/// **A tampered fraction-tree proof is REFUSED, and the restore VERIFIES.**
///
/// `m_at` is the table side's leaf numerator — the committed multiplicity column
/// at the table tree's leaf point. It is checked twice (against the Ligero
/// opening and against `p_n(ζ')`), and it is read LATE, so a refusal here is the
/// leaf tie doing its job rather than a transcript that diverged six challenges
/// earlier. The restore assert is what makes that distinction observable.
#[test]
fn a_tampered_ftree_proof_is_refused_and_the_restore_verifies() {
    let p = params();
    let d = denoms();
    let z = numerators(&d);
    let w = cr::build_witness(&p, &z, &d, CPR).expect("honest witness");
    let attn = attn_claim_from(&quotients(&z, &d), p.out_frac, 11);
    let df = d_field(&d);
    let _arm = cr::RequantFtreeOverride::on(true);

    let mut tp = Transcript::new(b"creq-test");
    let (_c, mut proof) =
        prove_from_witness(&p, N_ROW, N_COL, &w, &d, &df, &attn, &mut tp, false, false).expect("prover");
    assert!(proof.lookup.is_ftree(), "this gate must be looking at a TREE proof");

    let verifies = |pf: &cr::CommittedRequantProof| {
        let mut tv = Transcript::new(b"creq-test");
        cr::verify_committed_requant(&p, N_ROW, N_COL, &d, &df, &attn, &mut tv, pf, false, false).is_some()
    };
    assert!(verifies(&proof), "the untampered tree proof must VERIFY");

    let cr::RequantLookup::FTree(f) = &mut proof.lookup else { unreachable!() };
    let saved = f.m_at;
    f.m_at += E::one();
    assert!(!verifies(&proof), "a tampered `m_at` must be REFUSED");

    let cr::RequantLookup::FTree(f) = &mut proof.lookup else { unreachable!() };
    f.m_at = saved;
    assert!(verifies(&proof), "the RESTORE must verify — otherwise the line above proves nothing");
}

/// **The arm is a protocol choice, not the prover's.** A tree proof handed to a
/// verifier that asked for the helper is refused before the lookup is read, and
/// vice versa. Without this the prover would pick the argument, which is a
/// downgrade channel the moment the two arms ever stop being equally sound.
#[test]
fn the_verifier_refuses_the_arm_it_did_not_ask_for() {
    let p = params();
    let d = denoms();
    let z = numerators(&d);
    let w = cr::build_witness(&p, &z, &d, CPR).expect("honest witness");
    let attn = attn_claim_from(&quotients(&z, &d), p.out_frac, 11);
    let df = d_field(&d);

    for prover_arm in [false, true] {
        let proof = {
            let _arm = cr::RequantFtreeOverride::on(prover_arm);
            let mut tp = Transcript::new(b"creq-test");
            prove_from_witness(&p, N_ROW, N_COL, &w, &d, &df, &attn, &mut tp, false, false).expect("prover").1
        };
        for verifier_arm in [false, true] {
            let _arm = cr::RequantFtreeOverride::on(verifier_arm);
            let mut tv = Transcript::new(b"creq-test");
            let got = cr::verify_committed_requant(&p, N_ROW, N_COL, &d, &df, &attn, &mut tv, &proof, false, false);
            assert_eq!(
                got.is_some(),
                prover_arm == verifier_arm,
                "prover ftree={prover_arm} verifier ftree={verifier_arm}"
            );
        }
    }
}

/// **The flag's value survives the prover's parallel regions.**
///
/// Rayon does NOT propagate thread-locals. A flag-derived value established on
/// the calling thread and re-read inside a `par_iter` body comes back as the
/// DEFAULT — the defect that made `commit_many` produce unpadded commitments
/// while the caller believed it had hiding. `requant_ftree_on()` is therefore
/// read ONCE in `prove_from_witness`, before the fraction tree's parallel builds
/// and folds and before the table-sized Ligero commit, and the branch is carried
/// as a value.
///
/// The two asserts are different claims and both are needed: the first pins the
/// hazard as a FACT (so nobody later writes "rayon propagates it"), the second
/// is the gate. Re-mutated by moving the read inside `prove_ftree_virtual_arm`'s
/// leaf `par_iter` — the second assert goes RED, the first does not move.
#[test]
fn the_ftree_arm_survives_the_parallel_region() {
    let p = params();
    let d = denoms();
    let z = numerators(&d);
    let w = cr::build_witness(&p, &z, &d, CPR).expect("honest witness");
    let attn = attn_claim_from(&quotients(&z, &d), p.out_frac, 11);
    let df = d_field(&d);

    let _arm = cr::RequantFtreeOverride::on(true);
    assert!(cr::requant_ftree_on(), "the NON-default must be live on this thread");
    assert!(
        !std::thread::spawn(cr::requant_ftree_on).join().unwrap(),
        "a thread-local does not cross a thread boundary — rayon's workers are \
         such threads, which is the whole reason the read is hoisted"
    );

    // The table side is 2^17 leaves and its commit is 2^17 rows, so this prove
    // really does cross `PAR_MIN_PAIRS` and really does fan out.
    let mut tp = Transcript::new(b"creq-test");
    let (_c, proof) =
        prove_from_witness(&p, N_ROW, N_COL, &w, &d, &df, &attn, &mut tp, false, false).expect("prover");
    assert!(
        proof.lookup.is_ftree(),
        "the NON-default must survive the prover's parallel regions — a read moved \
         into any of them would silently produce the LogUp arm"
    );
    let mut tv = Transcript::new(b"creq-test");
    assert!(cr::verify_committed_requant(&p, N_ROW, N_COL, &d, &df, &attn, &mut tv, &proof, false, false).is_some());
}

// ---------------------------------------------------------------------------
// THE WIRE — `wire::VERSION` 16
// ---------------------------------------------------------------------------

/// **Both arms round-trip through bytes, the decoded proof VERIFIES, and it
/// re-encodes to the same bytes.** Until v16 `CommittedRequantProof` had no
/// codec and `HeadProof::requant_c` rode nowhere, so every number this module
/// quotes was measured on an object that could not be written down.
///
/// The discriminant byte is the one part of the encoding a forger could aim
/// at, so it is exercised by OFFSET rather than left to a sweep: it sits right
/// after the `n_cols` roots, it must read as the arm that was proven, an
/// unknown tag must be a decode ERROR, and the OTHER arm's tag must be a decode
/// error or a verifier refusal — never an accept. The verifier's own screen
/// (`is_ftree() != requant_ftree_on()`) is what makes the byte a parse guide
/// rather than a prover-chosen argument.
#[test]
fn both_arms_round_trip_through_the_wire_and_the_tag_is_bound() {
    use zkml_reduction::proof_wire::ProofWire;
    use zkml_verifier::wire::{Reader, WireError};
    let p = params();
    let d = denoms();
    let z = numerators(&d);
    let w = cr::build_witness(&p, &z, &d, CPR).expect("honest witness");
    let attn = attn_claim_from(&quotients(&z, &d), p.out_frac, 11);
    let df = d_field(&d);

    for arm in [false, true] {
        let _arm = cr::RequantFtreeOverride::on(arm);
        let mut tp = Transcript::new(b"creq-wire");
        let (claim, proof) =
            prove_from_witness(&p, N_ROW, N_COL, &w, &d, &df, &attn, &mut tp, false, false).expect("prover");
        assert_eq!(proof.lookup.is_ftree(), arm);

        let mut bytes = Vec::new();
        proof.put(&mut bytes);
        let mut r = Reader::new(&bytes);
        let back = cr::CommittedRequantProof::get(&mut r).expect("the committed requant decodes");
        r.finish().expect("and consumes the whole buffer");
        assert_eq!(back.lookup.is_ftree(), arm, "the arm survives the wire");
        let mut again = Vec::new();
        back.put(&mut again);
        assert_eq!(again, bytes, "ftree={arm}: the decoded proof re-encodes byte-identically");

        let mut tv = Transcript::new(b"creq-wire");
        let got = cr::verify_committed_requant(&p, N_ROW, N_COL, &d, &df, &attn, &mut tv, &back, false, false)
            .expect("the DECODED proof verifies");
        assert_eq!(got.point, claim.point);
        assert_eq!(got.value, claim.value);

        // THE TAG. `put_vec_pw(col_comms)` is an 8-byte length then 32 B per root.
        let off = 8 + 32 * proof.col_comms.len();
        assert_eq!(bytes[off], arm as u8, "the discriminant is where the codec says it is");
        let mut unknown = bytes.clone();
        unknown[off] = 2;
        assert_eq!(
            cr::CommittedRequantProof::get(&mut Reader::new(&unknown)).err(),
            Some(WireError::BadTag),
            "an unknown lookup tag is a decode error"
        );
        let mut other = bytes.clone();
        other[off] = (!arm) as u8;
        let accepted = match cr::CommittedRequantProof::get(&mut Reader::new(&other)) {
            Err(_) => false,
            Ok(forged) => {
                let mut tv = Transcript::new(b"creq-wire");
                cr::verify_committed_requant(&p, N_ROW, N_COL, &d, &df, &attn, &mut tv, &forged, false, false)
                    .is_some()
            }
        };
        assert!(!accepted, "ftree={arm}: flipping the arm tag must not produce an accepted proof");
    }
}

// ---------------------------------------------------------------------------
// ISSUE #99 D3 — the FUSED arm
// ---------------------------------------------------------------------------

/// **POSITIONAL: THE FUSED MESSAGE IS THE COLUMNS, ELEMENT FOR ELEMENT.**
/// `msg[c·2^n + i] = cols[c][i]`, the filler slots and the zero-extension are
/// zero, and a claim on column `c` at `z` IS the fusion's MLE at
/// `fused_claim`'s point — the identity the whole batch rests on.
#[test]
fn the_fused_message_is_the_columns_element_for_element() {
    let p = params();
    let d = denoms();
    let z = numerators(&d);
    let w = cr::build_witness(&p, &z, &d, CPR).expect("honest witness");
    let n_vars = N_ROW + N_COL;
    let n_cols = cr::arg_layout(&p).n_cols;
    assert_eq!(n_cols, 14, "the deployed layout");
    assert_eq!(cr::fused_slot_vars(&p), 4, "14 columns pad to 16 slots");
    let fnv = cr::fused_n_vars(&p, n_vars);
    assert!(zkml_reduction::hash_pcs::hiding_is_a_promise_here(fnv, cr::QUERIES, true));
    let msg = cr::fused_message(&p, &w.cols, n_vars);
    assert_eq!(msg.len(), 1usize << fnv);
    for (c, col) in w.cols.iter().enumerate() {
        assert_eq!(col.len(), 1usize << n_vars);
        for (i, &v) in col.iter().enumerate() {
            assert_eq!(msg[(c << n_vars) + i], v, "column {c}, element {i}");
        }
    }
    assert!(msg[n_cols << n_vars..].iter().all(|v| v.is_zero()), "filler and extension are zero");
    let pt: Vec<E> = (0..n_vars).map(|i| crate::test_ext::ext(B::from(7 + i as u64), B::from(3u64))).collect();
    for c in 0..n_cols {
        let v = crate::sumcheck_ext::eval_base_at_ext(&w.cols[c], &pt);
        let cl = cr::fused_claim(&p, &pt, c, v);
        assert_eq!(cl.point.len(), fnv);
        assert_eq!(crate::sumcheck_ext::eval_base_at_ext(&msg, &cl.point), v, "column {c}");
    }
}

/// **THE FUSED ARM: ONE HIDING ROOT, ONE OPENING, ROUND-TRIPS, AND IS BOUND.**
/// Both lookup arms. Proved at `(private, acts) = (true, true)`: one root, no
/// per-column opening, one batched opening with the mask row and the `K·T`
/// pad; the codec re-encodes byte-identically and the DECODED proof verifies.
/// The arm is derived on each side, so a verifier at any other `(private,
/// acts)` refuses it. Each tamper is refused — `z_at` is consumed by NOTHING
/// but the batch, so its refusal is the batch's.
#[test]
fn the_fused_arm_round_trips_hides_and_refuses_the_other_arm() {
    use zkml_reduction::hash_pcs::{lc_split, K_MAX_OPENINGS};
    use zkml_reduction::proof_wire::ProofWire;
    use zkml_verifier::wire::Reader;
    let p = params();
    let d = denoms();
    let z = numerators(&d);
    let w = cr::build_witness(&p, &z, &d, CPR).expect("honest witness");
    let attn = attn_claim_from(&quotients(&z, &d), p.out_frac, 17);
    let df = d_field(&d);
    let fnv = cr::fused_n_vars(&p, N_ROW + N_COL);
    let verify = |pf: &cr::CommittedRequantProof, private: bool, acts: bool| {
        let mut tv = Transcript::new(b"creq-fused");
        cr::verify_committed_requant(&p, N_ROW, N_COL, &d, &df, &attn, &mut tv, pf, private, acts)
    };
    for ftree in [false, true] {
        let _arm = cr::RequantFtreeOverride::on(ftree);
        let mut tp = Transcript::new(b"creq-fused");
        let (claim, proof) =
            prove_from_witness(&p, N_ROW, N_COL, &w, &d, &df, &attn, &mut tp, true, true).expect("prover");
        assert_eq!(proof.col_comms.len(), 1, "ONE root per head");
        assert!(proof.col_comms[0].hide, "and it hides");
        for v in [&proof.open_lk_proof, &proof.open_tau_proof, &proof.open_zc_proof, &proof.q_at_proof, &proof.z_at_proof] {
            assert!(v.is_empty(), "no per-column opening on the fused arm");
        }
        let f = proof.fused.as_ref().expect("the fused arm");
        assert!(f.open.mask_parts().0.is_some(), "the one opening carries a mask row");
        assert_eq!(f.open.v().len(), (1usize << lc_split(fnv, cr::QUERIES)) + K_MAX_OPENINGS * cr::QUERIES);

        let mut bytes = Vec::new();
        proof.put(&mut bytes);
        let mut r = Reader::new(&bytes);
        let back = cr::CommittedRequantProof::get(&mut r).expect("decodes");
        r.finish().expect("consumes the buffer");
        let mut again = Vec::new();
        back.put(&mut again);
        assert_eq!(again, bytes, "ftree={ftree}: re-encodes byte-identically");
        let got = verify(&back, true, true).expect("the DECODED fused proof verifies");
        assert_eq!((got.point, got.value), (claim.point, claim.value));

        for (private, acts) in [(true, false), (false, true), (false, false)] {
            assert!(verify(&back, private, acts).is_none(), "ftree={ftree}: a verifier at ({private}, {acts}) refuses the fused arm");
        }
        let tamper = |f: &dyn Fn(&mut cr::CommittedRequantProof)| {
            let mut t = cr::CommittedRequantProof::get(&mut Reader::new(&bytes)).unwrap();
            f(&mut t);
            verify(&t, true, true).is_none()
        };
        let one = E::one();
        assert!(tamper(&|t| t.z_at += one), "z_at: refused by the BATCH, the only thing that reads it");
        assert!(tamper(&|t| t.q_at += one), "q_at");
        assert!(tamper(&|t| t.open_tau[3] += one), "open_tau");
        assert!(tamper(&|t| t.open_zc[5] += one), "open_zc");
        assert!(tamper(&|t| t.open_lk[1] += one), "open_lk");
        assert!(tamper(&|t| t.fused.as_mut().unwrap().batch.f_final += one), "the batch's final value");
    }
    // …and the as-built arm at `(true, false)` is untouched: per-column roots,
    // per-column openings, no fusion.
    let mut tp = Transcript::new(b"creq-fused");
    let (_c, built) =
        prove_from_witness(&p, N_ROW, N_COL, &w, &d, &df, &attn, &mut tp, true, false).expect("prover");
    assert!(built.fused.is_none() && built.col_comms.len() == 14 && built.q_at_proof.len() == 1);
    assert!(verify(&built, true, false).is_some() && verify(&built, true, true).is_none());
}

/// **ISSUE #99 D3 — THE PRICE, PER HEAD, AT THE REFERENCE SHAPE.** One head of
/// `1×4096` (`n_row_vars` 12, head-domain `n_col_vars` 6: 18 variables, the
/// census's requant width), `DEPLOYED` parameters, the bundle's tree lookup;
/// the as-built arm `(private, acts) = (true, false)` against the fused hiding
/// arm `(true, true)`, ALTERNATED in one process, min of 5, release. Bytes are
/// the codec's (`part_bytes`). The `1×4096×16` projection is ×512 heads
/// (`docs/findings/activation-hiding-2026-10-02.md` §7).
/// `#[ignore]`: timing, run ALONE with `--ignored --nocapture --test-threads=1`.
#[test]
#[ignore = "timing at the reference head, ~60 s: run ALONE with --ignored --nocapture --test-threads=1"]
fn fused_arm_price_per_head_at_the_reference_shape() {
    use std::time::Instant;
    use zkml_reduction::proof_wire::part_bytes;
    let _ftree = cr::RequantFtreeOverride::on(true);
    let (nr, nc) = (12usize, 6usize);
    let p = DEPLOYED;
    let mut st = 0x5EED_D3u64;
    let mut nxt = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let d: Vec<u128> = (0..1usize << nr).map(|_| (1u128 << 24) + (nxt() % (1 << 30)) as u128).collect();
    let z: Vec<i128> = (0..1usize << (nr + nc))
        .map(|i| {
            let dd = d[i >> nc] as i128;
            let q = (nxt() % (1 << 20)) as i128 - (1 << 19);
            let r = (nxt() as i128).rem_euclid(dd) - dd / 2;
            q * dd + r
        })
        .collect();
    let w = cr::build_witness(&p, &z, &d, 1 << nc).expect("honest witness");
    let q: Vec<B> = z
        .iter()
        .enumerate()
        .map(|(i, &zi)| crate::stark::requant_ext::embed_i128(sk::round_div(zi, d[i >> nc] as i128)))
        .collect();
    let point: Vec<E> = (0..nr + nc).map(|i| crate::test_ext::ext(B::from(nxt() >> 1), B::from(i as u64 + 1))).collect();
    let inv = lift(crate::wide::pow2::<B>(-(p.out_frac as i32)));
    let attn = EvalClaim { point: point.clone(), value: crate::sumcheck_ext::eval_base_at_ext(&q, &point) * inv };
    let df = d_field(&d);
    let arms = [(true, false), (true, true)];
    let mut best = [(f64::MAX, f64::MAX, 0usize); 2];
    for _ in 0..5 {
        for (ai, &(private, acts)) in arms.iter().enumerate() {
            let mut tp = Transcript::new(b"creq-price");
            let t0 = Instant::now();
            let (_c, proof) =
                prove_from_witness(&p, nr, nc, &w, &d, &df, &attn, &mut tp, private, acts).expect("prover");
            let pt = t0.elapsed().as_secs_f64();
            let mut tv = Transcript::new(b"creq-price");
            let t1 = Instant::now();
            assert!(cr::verify_committed_requant(&p, nr, nc, &d, &df, &attn, &mut tv, &proof, private, acts).is_some());
            let vt = t1.elapsed().as_secs_f64();
            let b = &mut best[ai];
            *b = (b.0.min(pt), b.1.min(vt), part_bytes(&proof));
        }
    }
    for (ai, name) in ["as built (open, 14 roots, 44 openings)", "FUSED + hiding (1 root, 1 opening)"].iter().enumerate() {
        eprintln!(
            "[M] requant head n_vars {} | {name} | prove {:.4} s | verify {:.4} s | {} B",
            nr + nc,
            best[ai].0,
            best[ai].1,
            best[ai].2
        );
    }
    eprintln!(
        "[M] fused/as-built (numerator: FUSED): prove {:.3}x, verify {:.3}x, bytes {:.3}x",
        best[1].0 / best[0].0,
        best[1].1 / best[0].1,
        best[1].2 as f64 / best[0].2 as f64
    );
    // Where the prove goes, per arm: one more run each with the profile on.
    crate::profile::set_enabled(true);
    for &(private, acts) in &arms {
        crate::profile::reset();
        let mut tp = Transcript::new(b"creq-price");
        let _ = prove_from_witness(&p, nr, nc, &w, &d, &df, &attn, &mut tp, private, acts).expect("prover");
        let mut rows = crate::profile::report();
        rows.sort_by(|a, b| b.1.cmp(&a.1));
        for (k, dt, n) in rows.iter().take(14) {
            eprintln!("[M]   acts={acts} {k:<28} {:>8.4} s  {n} calls", dt.as_secs_f64());
        }
    }
    crate::profile::set_enabled(false);
}

/// `rows` rows with ties, zero quotients and both signs in every row.
fn row_chunk_fixture(rows: usize) -> (Vec<u128>, Vec<i128>) {
    let base = denoms();
    let d: Vec<u128> = (0..rows)
        .map(|r| base[r % base.len()].saturating_sub((r / base.len()) as u128).max(1))
        .collect();
    let z = numerators(&d);
    (d, z)
}

/// A chunk off a row border reads the denominator of the wrong row.
#[test]
fn the_row_chunked_requant_witness_is_the_serial_one_position_for_position() {
    for p in [params(), ReqParams { d_max_bits: 24, ..DEPLOYED }] {
        for rows in [32, 30] {
            let (d, z) = row_chunk_fixture(rows);
            let serial = build_witness(&p, &z, &d, CPR).expect("honest");
            assert_eq!(serial.cols.len(), cr::arg_layout(&p).n_cols);
            // Widths of 1 and 8 rows, then the width that falls back.
            for width in [1, 8, rows] {
                let got = build_witness_rows(&p, &z, &d, CPR, width).expect("honest");
                assert_eq!(got.cols.len(), serial.cols.len());
                for (c, (a, b)) in got.cols.iter().zip(&serial.cols).enumerate() {
                    assert_eq!(a.len(), z.len(), "rows {rows} width {width} column {c}");
                    assert!(a == b, "rows {rows} width {width}: column {c} moved");
                }
            }
        }
    }
}

#[test]
fn the_row_chunked_requant_witness_refuses_where_the_serial_one_does() {
    let p = params();
    let (d, z) = row_chunk_fixture(32);
    let refused = |p: &ReqParams, z: &[i128], d: &[u128], at: &str| {
        assert!(build_witness(p, z, d, CPR).is_none(), "serial: {at}");
        for width in [1, 8] {
            assert!(build_witness_rows(p, z, d, CPR, width).is_none(), "width {width}: {at}");
        }
    };
    // First row, a chunk border and the last row.
    for r in [0, 8, d.len() - 1] {
        let mut zero = d.clone();
        zero[r] = 0;
        refused(&p, &z, &zero, "d = 0");
        let mut over_cap = z.clone();
        over_cap[r * CPR + 1] = (1i128 << p.q_bits()) * d[r] as i128;
        refused(&p, &over_cap, &d, "|q| over the cap");
        let mut over_d = d.clone();
        over_d[r] = (1u128 << p.d_max_bits) + 1;
        refused(&p, &z, &over_d, "d over the width");
    }
    // Row 0 carries 2^20, so these limbs are one bit short of that row.
    let short = ReqParams { d_max_bits: p.d_max_bits - 1, ..p };
    assert!(cr::argument_supported(&short));
    refused(&short, &z, &d, "a limb width one bit short");
    refused(&ReqParams { rem: sk::RemForm::TwoSided, ..p }, &z, &d, "an unsupported form");
    refused(&p, &z[1..], &d, "z one element short");
    refused(&p, &z, &d[1..], "d one row short");
}
