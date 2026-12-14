//! Second-author tests of the M_R scrub in `LayerP::finish` (PRIVFIX1, S14).
//! Deepak Buddha. The count is the thread-local `wipe::readback` counter.
//! The base numbers were measured on d940c100 with this same file.

use super::*;

/// Base scrubs of the final step and proof digest, d940c100 (k = 2, 3),
/// for both RT = 10 (default) and FASR_D2_PROD = 1 (RT = 28).
const BASE_K2: (u64, &str) = (0, "db6895c16666ec7d");
const BASE_K3: (u64, &str) = (0, "aed84f934fec71d4");
const BASE_K2_PROD: (u64, &str) = (0, "759b8bda2e343b40");
const BASE_K3_PROD: (u64, &str) = (0, "1ba8ae4d54f73190");

fn base_pair() -> ((u64, &'static str), (u64, &'static str)) {
    if std::env::var("FASR_D2_PROD").as_deref() == Ok("1") {
        (BASE_K2_PROD, BASE_K3_PROD)
    } else {
        (BASE_K2, BASE_K3)
    }
}

fn honest() -> (LayerStmt, Vec<CastWitness>) {
    let (a, b) = (sat22(), nonsat22());
    let st = layer(vec![a.clone(), b.clone()]);
    let wits = vec![wit(&a, &[0, -1, 4095, 4096, -4096], &[]), wit(&b, &[0, -1, -4095, 4095, 126_975], &[])];
    (st, wits)
}

fn digest(s: &str) -> String {
    blake3::hash(s.as_bytes()).to_hex()[..16].to_string()
}

/// New scrubs asked for: the M_R field copy and 1 per range-table leaf.
fn min_new<C: ChallengeField>() -> u64 {
    let (st, _) = honest();
    let reps = if C::DEGREE == 2 { 2 } else { 1 };
    let leaves: usize = st
        .epilogue_trees(reps)
        .iter()
        .map(|(_, ts)| ts.iter().filter(|t| matches!(t, Tree::RangeTab { .. })).count())
        .sum();
    assert!(leaves >= 1, "the epilogue has a range-table leaf");
    1 + leaves as u64
}

/// The scrubs made by `finish` alone, and the digest of the whole proof.
fn finish_scrubs<C: ChallengeField>() -> (u64, String) {
    let (st, wits) = honest();
    let mut ph = phase1_c(&st, &wits, &[], None, &Cheat::default());
    let claims = claims_for::<C>(&st, &wits);
    let mut ch = chain_for(C::FIELD_ID, st.policy);
    absorb_p2(&st, &ph, &mut ch);
    let mut lp = LayerP::<C>::begin(&st, &mut ph, &wits, &[], None, Cheat::default(), &mut ch);
    for u in st.units() {
        match u {
            Unit::Cast(i) => {
                lp.cast(i, &claims[i], &mut ch);
            }
            _ => panic!("the honest layer has casts only"),
        }
    }
    let before = crate::wipe::readback().0;
    let proof = lp.finish(&mut ch);
    let n = crate::wipe::readback().0 - before;
    (n, digest(&format!("{proof:?}")))
}

#[test]
fn sa_s14_an_honest_layer_is_accepted_at_k2_and_k3() {
    let (st, wits) = honest();
    assert_eq!(run_full::<E>(&st, &wits, &[], Cheat::default(), None).0, Ok(()), "SA_FAIL s14: k = 2");
    assert_eq!(run_full::<G3>(&st, &wits, &[], Cheat::default(), None).0, Ok(()), "SA_FAIL s14: k = 3");
}

#[test]
fn sa_s14_the_final_step_scrubs_the_m_r_copies_and_the_proof_is_unchanged() {
    let (base_k2, base_k3) = base_pair();
    let (n2, d2) = finish_scrubs::<E>();
    let (n3, d3) = finish_scrubs::<G3>();
    println!("SA_MR k=2 finish_scrubs={n2} digest={d2}");
    println!("SA_MR k=3 finish_scrubs={n3} digest={d3}");
    let (m2, m3) = (min_new::<E>(), min_new::<G3>());
    assert!(n2 >= base_k2.0 + m2, "SA_FAIL s14: k = 2: {n2} scrubs, base {}, want {m2} more", base_k2.0);
    assert!(n3 >= base_k3.0 + m3, "SA_FAIL s14: k = 3: {n3} scrubs, base {}, want {m3} more", base_k3.0);
    assert_eq!(d2, base_k2.1, "SA_FAIL s14: the k = 2 proof changed");
    assert_eq!(d3, base_k3.1, "SA_FAIL s14: the k = 3 proof changed");
}

#[test]
fn sa_s14_the_scrub_count_is_the_same_on_a_second_run() {
    let a = finish_scrubs::<G3>();
    let b = finish_scrubs::<G3>();
    assert_eq!(a, b, "SA_FAIL s14: the count or the proof moved between runs");
}
