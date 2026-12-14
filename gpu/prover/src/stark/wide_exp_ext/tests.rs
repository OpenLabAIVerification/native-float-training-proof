#![cfg(test)]
use super::*;
use ark_ff::{Field, UniformRand, Zero};
use ark_std::test_rng;
use crate::wide_exp::score_digits;

const CFG: WideExpConfig = WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: 16, out_frac_bits: 30 };

/// Verbatim copy of the pre-batching per-item absorb: one heap-allocated
/// `Vec<u8>` and one Sha256 `update` per record.
fn legacy_absorb_deltas(transcript: &mut Transcript, deltas: &[i64]) {
    transcript.absorb_bytes(&deltas.iter().flat_map(|d| d.to_le_bytes()).collect::<Vec<_>>());
}

/// `score_deltas` on a whole row, as the SIGNED residual the reveal now
/// carries. These fixtures are all unmasked, so `rho == delta`.
fn rho_of(scaled: &[B]) -> (B, Vec<i64>) {
    let (m, d) = score_deltas(scaled, &CFG);
    (m, d.iter().map(|&v| v as i64).collect())
}

fn delta_row(n: usize) -> Vec<i64> {
    (0..n)
        .map(|i| (((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 8) as i64)
        .collect()
}

/// The batched delta absorb must leave the transcript in the EXACT state the
/// hand-rolled little-endian concatenation does — otherwise the post-reveal
/// point `rho` moves and every wide-exp proof in the repo changes.
#[test]
fn delta_absorb_matches_the_hand_rolled_image() {
    for n in [0usize, 1, 2, 7, 64, 4095, 4096, 4099, 8192, 1 << 14, (1 << 16) + 5] {
        let deltas = delta_row(n);
        let s_max = B::from(12345u64);
        let mut t_new = Transcript::new(b"we-ab");
        let tables = WideExpTables::<B>::new(CFG);
        absorb(&mut t_new, &tables, s_max, &deltas);
        // The legacy side gets the same tables prefix: what this test pins is
        // the DELTA batching, not the tables binding (which has its own gates).
        let mut t_old = Transcript::new(b"we-ab");
        tables.absorb(&mut t_old);
        t_old.absorb_field_elements(&[s_max]);
        legacy_absorb_deltas(&mut t_old, &deltas);
        assert_eq!(
            post_reveal_point(&mut t_new, 6),
            post_reveal_point(&mut t_old, 6),
            "batched delta absorb changed the transcript at n={n}"
        );
    }
}

/// THE HEADLINE OF THE DELTA REVEAL, as a measurement rather than a claim:
/// the Fiat-Shamir image of the reveal is `num_digits` times smaller, and the
/// absorb is correspondingly cheaper.
/// `cargo test --release --lib wide_exp_absorb_bench -- --ignored --nocapture`.
#[test]
#[ignore = "bench"]
fn wide_exp_absorb_bench() {
    for log_n in [16usize, 20, 22] {
        let n = 1usize << log_n;
        let deltas = delta_row(n);
        let digits: Vec<Vec<u64>> = deltas
            .iter()
            .map(|&d| wide::decompose_digits(d as u64, (CFG.num_digits * CFG.digit_bits) as usize, CFG.digit_bits as usize))
            .collect();
        let best = |reps: usize, mut f: Box<dyn FnMut()>| {
            (0..reps)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed()
                })
                .min()
                .unwrap()
        };
        let reps = if log_n >= 22 { 3 } else { 10 };
        let old = best(
            reps,
            Box::new(|| {
                let mut t = Transcript::new(b"bench");
                for row in &digits {
                    t.absorb_bytes(&row.iter().flat_map(|d| d.to_le_bytes()).collect::<Vec<_>>());
                }
            }),
        );
        let new = best(
            reps,
            Box::new(|| {
                let mut t = Transcript::new(b"bench");
                absorb_rhos(&mut t, &deltas);
            }),
        );
        println!(
            "wide_exp absorb 2^{log_n} elems: DIGITS ({} MiB) {old:>9.3?}  \
             DELTAS ({} MiB) {new:>9.3?}  ({:.2}x)",
            (n * 8 * CFG.num_digits as usize) >> 20,
            (n * 8) >> 20,
            old.as_secs_f64() / new.as_secs_f64()
        );
    }
}

/// Build a masked-scaled score vector (exact dyadics at frac_bits), one entry
/// forced to the max (zero delta) and one "masked" far-negative slot.
fn fixture(n_vars: usize) -> (Vec<B>, WideExpTables<B>) {
    let n = 1usize << n_vars;
    let tables = WideExpTables::<B>::new(CFG);
    let raw: Vec<i64> = (0..n)
        .map(|i| match i {
            0 => 40_000,                       // the max
            1 => -(1i64 << (14 + CFG.frac_bits)), // "masked": exp underflows to 0
            _ => 40_000 - 3000 * i as i64,
        })
        .collect();
    let scaled: Vec<B> = raw
        .iter()
        .map(|m| if *m >= 0 {
            wide::fixed_point_to_field(false, *m as u64, CFG.frac_bits)
        } else {
            wide::fixed_point_to_field(true, (-*m) as u64, CFG.frac_bits)
        })
        .collect();
    (scaled, tables)
}

fn honest(n_vars: usize) -> (Vec<B>, WideExpTables<B>, EvalClaim<E>, WideExpChainedProofExt, EvalClaim<E>) {
    let (scaled, tables) = fixture(n_vars);
    let (_s_max, deltas) = rho_of(&scaled);
    let e_pub = exp_public(&deltas, &tables).expect("well-formed fixture tables");
    let mut rng = test_rng();
    let point: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let exp_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&e_pub, &point) };
    let mut pt = Transcript::new(b"wide-exp-ext");
    let (scaled_claim, proof) = prove_wide_exp_chained_ext(&scaled, n_vars, &tables, &exp_claim, &mut pt);
    (scaled, tables, exp_claim, proof, scaled_claim)
}

/// The reveal transports the DELTA and the verifier derives the digits: that
/// derivation must be bit-identical to the digit row the old reveal shipped,
/// or the exp numerators move and every proof in the tree with them.
#[test]
fn exp_fixed_from_delta_matches_the_digit_form() {
    for cfg in [
        CFG,
        WideExpConfig { digit_bits: 8, num_digits: 4, frac_bits: 16, out_frac_bits: 40 },
        WideExpConfig { digit_bits: 4, num_digits: 8, frac_bits: 12, out_frac_bits: 30 },
        // Widths above 64 are not comparable: `decompose_digits` cannot
        // build the digit form at all (it shifts a `u64` past its width).
        // `exp_fixed_from_delta` handles them — a position past bit 63 reads
        // table entry 0 — which is strictly more total than the form it
        // replaces, not less.
    ] {
        let tables = WideExpTables::<B>::new(cfg);
        let width = (cfg.num_digits * cfg.digit_bits) as usize;
        let cap = delta_budget_bits(&cfg);
        for &d in &[0u64, 1, 255, 256, 1 << 20, (1 << 35) + 12345, (1u64 << 61) - 1, u64::MAX] {
            // Only deltas the VERIFIER would accept: past the budget the
            // digit form cannot represent the value at all (`decompose_digits`
            // refuses), which is precisely why the budget exists.
            if d >= (1u64 << cap) {
                continue;
            }
            let digits = wide::decompose_digits(d, width, cfg.digit_bits as usize);
            assert_eq!(
                tables.exp_fixed_from_delta(d),
                tables.exp_fixed_from_digits(&digits),
                "derived digits diverge at delta={d}, cfg={cfg:?}"
            );
        }
    }
}

#[test]
fn honest_wide_exp_ext_reduces_exp_to_scaled() {
    let n_vars = 3;
    let (scaled, tables, exp_claim, proof, scaled_claim) = honest(n_vars);
    let mut vt = Transcript::new(b"wide-exp-ext");
    let out = verify_wide_exp_chained_ext(n_vars, &tables, &exp_claim, &mut vt, &proof)
        .expect("honest wide-exp reduces");
    // The emitted scaled claim equals the real (masked) scaled scores' MLE
    // (at the post-reveal point the reduction now emits at).
    assert_eq!(out.value, eval_base_at_ext(&scaled, &out.point), "scaled claim reconstructs the real scaled");
    assert_eq!(out.value, scaled_claim.value);
    // masked slot 1 underflows to exp exactly 0.
    assert_eq!(tables.exp_fixed_from_delta(proof.rho[1] as u64), 0, "masked key exp underflows to 0");
    // max slot 0 has zero delta.
    assert_eq!(proof.rho[0], 0, "max key has zero delta");
    // THE REVEAL IS ONE u64 PER ELEMENT.
    assert_eq!(proof.rho.len(), 1usize << n_vars, "one revealed delta per key, not one row per key");
}

#[test]
fn rejects_tampered_delta() {
    let n_vars = 3;
    let (_s, tables, exp_claim, mut proof, _sc) = honest(n_vars);
    // Tamper a non-max, in-budget delta: exp_public changes, so the exp-claim
    // binding (to the av/output side) must reject.
    proof.rho[2] ^= 1;
    let mut vt = Transcript::new(b"wide-exp-ext");
    assert!(verify_wide_exp_chained_ext(n_vars, &tables, &exp_claim, &mut vt, &proof).is_none());
}

/// The budget, directly: a delta at or above `2^MAX_DELTA_BITS` is refused
/// outright. This is the check the per-digit range test used to be — one
/// compare on a value the verifier is handed whole, instead of eight on a
/// row it had to recompose in `u128` to avoid wrapping.
#[test]
fn rejects_out_of_budget_delta() {
    let n_vars = 3;
    let (_s, tables, exp_claim, mut proof, _sc) = honest(n_vars);
    for bad in [1i64 << MAX_DELTA_BITS, (1i64 << MAX_DELTA_BITS) + 7, i64::MAX] {
        proof.rho[2] = bad;
        let mut vt = Transcript::new(b"wide-exp-ext");
        assert!(
            verify_wide_exp_chained_ext(n_vars, &tables, &exp_claim, &mut vt, &proof).is_none(),
            "delta {bad} is outside the budget and must be refused"
        );
    }
}

/// The three ways to forge digit-table CONTENTS under an honest `cfg`, as a
/// PRIMITIVE-level gate on BOTH `_ext` entry points (RT7, 2026-08-03).
///
/// `WideExpConfig::absorb` binds only the four cfg scalars, so all of these
/// leave the transcript byte-identical; before `matches_spec` they were
/// accepted, and the CE/LM-head caller turned that into an arbitrary proven
/// SGD gradient (see `stark::train::ext::tests::forged_ce_head_wide_exp_
/// tables_are_refused`).
fn table_forgeries(honest_tables: &WideExpTables<B>) -> Vec<(&'static str, WideExpTables<B>)> {
    let mut out = Vec::new();
    let sync = |t: &mut WideExpTables<B>| {
        t.tables = t.int_tables.iter().map(|r| r.iter().map(|&e| B::from(e)).collect()).collect();
    };
    // (a) the finest digit table reversed: exp INCREASES in the low delta bits.
    let mut anti = honest_tables.clone();
    anti.int_tables[0].reverse();
    sync(&mut anti);
    out.push(("digit0-reversed", anti));
    // (b) every entry = 1.0 at out_frac: exp ≡ 1, a UNIFORM softmax that
    //     ignores the scores entirely.
    let mut flat = honest_tables.clone();
    let one = 1u64 << honest_tables.cfg.out_frac_bits;
    let mut flat_int = flat.int_tables.clone();
    flat_int.iter_mut().for_each(|t| t.iter_mut().for_each(|e| *e = one));
    flat.int_tables = flat_int;
    sync(&mut flat);
    out.push(("uniform-exp1", flat));
    // (c) a SINGLE entry bumped by one ulp — the minimal content forgery.
    let mut nudge = honest_tables.clone();
    nudge.int_tables[0][1] += 1;
    sync(&mut nudge);
    out.push(("one-ulp", nudge));
    // (d) int_tables honest but the FIELD mirror desynced: `exp_from_digits`
    //     (curve family) reads `tables`, `exp_fixed_from_delta` reads
    //     `int_tables`, so both representations have to be checked.
    let mut desync = honest_tables.clone();
    desync.tables[0][1] += B::from(1u64);
    out.push(("field-mirror-desync", desync));
    out
}

#[test]
fn forged_digit_table_contents_are_refused_by_the_chained_verifier() {
    let n_vars = 3;
    let (_s, tables, exp_claim, proof, _sc) = honest(n_vars);
    assert!(tables.matches_spec(), "the honest tables ARE the cfg's spec");
    for (name, bad) in table_forgeries(&tables) {
        assert_eq!(bad.cfg, tables.cfg, "{name}: cfg untouched (transcript identical)");
        let mut vt = Transcript::new(b"wide-exp-ext");
        assert!(
            verify_wide_exp_chained_ext(n_vars, &bad, &exp_claim, &mut vt, &proof).is_none(),
            "{name}: forged digit-table CONTENTS were accepted under an honest cfg"
        );
    }
}

#[test]
fn forged_digit_table_contents_are_refused_by_the_matrix_verifier() {
    let (n_row_vars, n_col_vars) = (1usize, 2usize);
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    let (scaled, tables) = flat_matrix(&CFG, rows, cols);
    let mut deltas: Vec<i64> = Vec::new();
    for r in 0..rows {
        let (_m, d) = score_deltas(&scaled[r * cols..(r + 1) * cols], &CFG);
        deltas.extend(d.iter().map(|&v| v as i64));
    }
    let e_pub = exp_public(&deltas, &tables).expect("well-formed fixture tables");
    let mut rng = test_rng();
    let point: Vec<E> =
        (0..n_row_vars + n_col_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let exp_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&e_pub, &point) };
    let mut pt = Transcript::new(b"we-tab-forge");
    let (_c, proof) =
        prove_wide_exp_matrix_ext(&scaled, n_row_vars, n_col_vars, &tables, &exp_claim, &mut pt);
    let mut vt = Transcript::new(b"we-tab-forge");
    assert!(
        verify_wide_exp_matrix_ext(n_row_vars, n_col_vars, &tables, &exp_claim, &mut vt, &proof)
            .is_some(),
        "honest must verify"
    );
    for (name, bad) in table_forgeries(&tables) {
        assert_eq!(bad.cfg, tables.cfg, "{name}: cfg untouched");
        let mut vt = Transcript::new(b"we-tab-forge");
        assert!(
            verify_wide_exp_matrix_ext(n_row_vars, n_col_vars, &bad, &exp_claim, &mut vt, &proof)
                .is_none(),
            "{name}: forged digit-table CONTENTS were accepted under an honest cfg"
        );
    }
}

#[test]
fn rejects_max_not_attained() {
    let n_vars = 3;
    let (_s, tables, exp_claim, mut proof, _sc) = honest(n_vars);
    // Bump s_max by 1 ulp and shift every delta so the reconstruction stays
    // consistent — no delta is zero any more.
    proof.s_max += wide::fixed_point_to_field::<B>(false, 1, CFG.frac_bits);
    for d in proof.rho.iter_mut() {
        *d += 1;
    }
    let mut vt = Transcript::new(b"wide-exp-ext");
    assert!(verify_wide_exp_chained_ext(n_vars, &tables, &exp_claim, &mut vt, &proof).is_none());
}

#[test]
fn rejects_tampered_exp_claim() {
    let n_vars = 3;
    let (_s, tables, exp_claim, proof, _sc) = honest(n_vars);
    let bad = EvalClaim { point: exp_claim.point.clone(), value: exp_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt = Transcript::new(b"wide-exp-ext");
    assert!(verify_wide_exp_chained_ext(n_vars, &tables, &bad, &mut vt, &proof).is_none());
}

/// Multi-row (S-query) wide-exp: a matrix of query rows, each its own softmax.
#[test]
fn honest_wide_exp_matrix_reduces_and_rejects() {
    let (n_row_vars, n_col_vars) = (1usize, 2usize); // 2 query rows x 4 keys
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    let tables = WideExpTables::<B>::new(CFG);
    let mut rng = test_rng();
    // Each query row: distinct exact-dyadic scaled scores, one at the row max.
    let mut scaled = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for i in 0..cols {
            let m = if i == 0 { 30_000 + 1000 * r as i64 } else { 30_000 - 2000 * i as i64 };
            scaled.push(if m >= 0 {
                wide::fixed_point_to_field::<B>(false, m as u64, CFG.frac_bits)
            } else {
                wide::fixed_point_to_field::<B>(true, (-m) as u64, CFG.frac_bits)
            });
        }
    }
    let mut deltas: Vec<i64> = Vec::new();
    for r in 0..rows {
        let (_m, d) = score_deltas(&scaled[r * cols..(r + 1) * cols], &CFG);
        deltas.extend(d.iter().map(|&v| v as i64));
    }
    let e_pub = exp_public(&deltas, &tables).expect("well-formed fixture tables");
    let point: Vec<E> =
        (0..n_row_vars + n_col_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let exp_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&e_pub, &point) };

    let mut pt = Transcript::new(b"wide-exp-matrix");
    let (scaled_claim, proof) =
        prove_wide_exp_matrix_ext(&scaled, n_row_vars, n_col_vars, &tables, &exp_claim, &mut pt);
    let mut vt = Transcript::new(b"wide-exp-matrix");
    let (out, row_sums) = verify_wide_exp_matrix_ext(n_row_vars, n_col_vars, &tables, &exp_claim, &mut vt, &proof)
        .expect("honest matrix wide-exp reduces");
    assert_eq!(out.value, eval_base_at_ext(&scaled, &out.point), "scaled claim reconstructs the real matrix");
    assert_eq!(out.value, scaled_claim.value);
    // Row-sums equal Σⱼexp of the real matrix.
    for r in 0..rows {
        let want: B = e_pub[r * cols..(r + 1) * cols].iter().copied().sum();
        assert_eq!(row_sums[r], want, "row-sum matches Σexp");
    }

    // Tamper a delta in the SECOND query row: rejected.
    let mut bad = proof;
    bad.rho[cols + 1] ^= 1;
    let mut vt2 = Transcript::new(b"wide-exp-matrix");
    assert!(verify_wide_exp_matrix_ext(n_row_vars, n_col_vars, &tables, &exp_claim, &mut vt2, &bad).is_none());
}

/// Goldilocks-safe: the rescale-chain exp never overflows (the naive field
/// product would sit at ~2^240). Every exp value is ≤ 2^out_frac.
// ── red-team gates (executed attacks from the soundness sweep) ─────────

/// The Goldilocks modulus, as the integer the delta budget must stay below.
const P: u64 = 18_446_744_069_414_584_321; // 2^64 − 2^32 + 1

/// `eqᵢ(z)`: the Lagrange weight of index `i` at `z` (convention-agnostic).
fn eq_weight(i: usize, n: usize, z: &[E]) -> E {
    let mut e = vec![B::from(0u64); n];
    e[i] = B::from(1u64);
    eval_base_at_ext(&e, z)
}

/// **GAP 3 UNDER A COMMITMENT — and what closing it actually costs.**
///
/// The reveal form is safe because the delta is ONE `u64` and `B::from` is
/// injective below `p`, so `delta` and `delta + p` cannot both be encoded
/// (`wide_exp_rejects_plus_p_digit_alias`, below). A committed digit form —
/// digits committed, each digit column LogUp'd into its base-`2^digit_bits`
/// table, one degree-`num_digits` product tying the digits to `e` — makes
/// the alias representable AGAIN, because the recomposition it constrains is
/// a FIELD identity and `num_digits · digit_bits = 64 > log2 p`.
///
/// What is under test is the COST of the fix, not the attack: it is a
/// smaller top table, NOT an extra delta range-lookup slot family. The
/// per-digit lookup is already in the design; `MAX_DELTA_BITS` leaves
/// `62 − 7·8 = 6` bits for the most significant digit, so giving position 7
/// a `2^6`-row table makes the lookup ALREADY THERE enforce the whole
/// budget — same slot count, 1856 table entries instead of 2048, and
/// nothing is lost because that position is the indicator `1{d == 0}`
/// (WIDE_EXP_REDUCTION.md §2b).
#[test]
fn a_committed_digit_form_closes_the_plus_p_alias_by_shrinking_the_top_table() {
    // The production attention/LM-head shape: 8 × 8 = EXACTLY 64 bits, the
    // width at which the decomposition stops being injective over Goldilocks.
    let cfg = WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: 21, out_frac_bits: 20 };
    assert_eq!(cfg.num_digits * cfg.digit_bits, 64);
    assert_eq!(delta_budget_bits(&cfg), MAX_DELTA_BITS, "the cap, not the capacity, carries it");

    let delta = 12_345u64;
    let alias = P.checked_add(delta).expect("delta + p fits u64");
    assert_eq!(B::from(alias), B::from(delta), "one field element…");

    let width = (cfg.num_digits * cfg.digit_bits) as usize;
    let db = cfg.digit_bits as usize;
    let honest = wide::decompose_digits(delta, width, db);
    let forged = wide::decompose_digits(alias, width, db);
    assert_ne!(honest, forged, "…two digit rows");

    // (1) A PER-DIGIT RANGE LOOKUP CANNOT TELL THEM APART. Every digit of the
    //     forged row is a legal `digit_bits`-wide digit, so the LogUp accepts
    //     it exactly as it accepts the honest row, and the field-level
    //     recomposition is bit-identical. Only the VALUE-level cap refuses —
    //     and today that cap is free ONLY because the delta is revealed.
    assert!(forged.iter().all(|&d| d < (1u64 << cfg.digit_bits)), "alias digits all in range");
    assert!(deltas_in_budget(&[delta], &cfg));
    assert!(!deltas_in_budget(&[alias], &cfg), "the reveal-side cap is the only refusal");

    // (2) …and the payload is GAP 3 verbatim: the score side is untouched,
    //     the exp side collapses to zero, i.e. a key leaves the softmax.
    let tables = WideExpTables::<B>::new(cfg);
    assert!(tables.exp_fixed_from_digits(&honest) > 0);
    assert_eq!(tables.exp_fixed_from_digits(&forged), 0, "the key is dropped");

    // (3) THE FIX: truncate the top position's table to the bits the budget
    //     leaves it. The forged row is refused BY THE LOOKUP…
    let top_rows = 1u64 << (MAX_DELTA_BITS - (cfg.num_digits - 1) * cfg.digit_bits);
    assert_eq!(top_rows, 64);
    assert!(forged[7] >= top_rows, "alias top digit {} is off the truncated table", forged[7]);
    //     …every delta the budget admits still indexes it…
    for &d in &[0u64, 1, 1 << 35, (1u64 << MAX_DELTA_BITS) - 1] {
        let row = wide::decompose_digits(d, width, db);
        assert!(row[7] < top_rows, "delta {d} must stay inside the truncated table");
    }
    //     …and the 192 rows dropped are dead entries, so the exp function the
    //     honest prover computes does not move.
    assert!(
        tables.int_tables[7][1..].iter().all(|&e| e == 0),
        "position 7 must be the 1{{d==0}} indicator for truncation to be free"
    );

    // (4) The alternative, `num_digits = 7`, makes the alias UNREPRESENTABLE
    //     rather than refused — but it is a NEW public bound (`delta < 2^56`)
    //     and the LM-head sites size `num_digits` from the data
    //     (`resident::model::faithful::lm_head_wide_exp_cfg`, which admits up to
    //     8 under a `span_bits < 62` assert), so it needs a measurement the
    //     tree does not have. Truncation needs none: its accept set is
    //     EXACTLY today's.
    assert!(alias >= 1u64 << 56, "delta + p does not fit 7 digits");
}

/// GAP 3 (executed attack, the hard one), NOW ALSO UNREPRESENTABLE.
///
/// While the reveal carried DIGITS, `num_digits · digit_bits = 64` over
/// `p = 2^64 − 2^32 + 1` made the decomposition non-injective: for every
/// `delta < 2^32 − 1` the 8-digit form of `delta + p` was a DIFFERENT row
/// denoting the SAME field element. The score side (which chains down to the
/// committed Q·Kᵀ) was bit-identical while the exp side — a table product of
/// the digits themselves — collapsed to zero, silently dropping a key.
///
/// The reveal is now the `u64` delta, so there is no second encoding to
/// choose: this test asserts BOTH halves of that. The alias VALUE is still
/// submissible as an integer, and the budget still refuses it.
#[test]
fn wide_exp_rejects_plus_p_digit_alias() {
    let n_vars = 3;
    let (scaled, tables) = fixture(n_vars);
    let (s_max, deltas) = rho_of(&scaled);
    let true_exp = exp_public(&deltas, &tables).expect("well-formed fixture tables");

    let victim = 2usize;
    let delta = deltas[victim];
    assert!(delta > 0 && delta < (1i64 << 32) - 1, "alias needs delta < 2^32-1");
    let alias = P.checked_add(delta as u64).expect("delta + p fits u64");
    assert_eq!(B::from(alias), B::from(delta as u64), "the alias is the SAME field element");

    // (i) NOT EVEN WRITABLE. Since the mask factorisation the reveal is an
    //     `i64` (`WideExpMatrixProofExt::rho`) and `p + delta` is past
    //     `i64::MAX`, so the second spelling of this field element has no
    //     encoding at all. That is a strengthening of the `u64` reveal, which
    //     could carry the value and had to refuse it by budget.
    assert!(i64::try_from(alias).is_err(), "the +p alias is unrepresentable in the reveal type");

    // (ii) The two's-complement WRAP is writable — and it is refused twice
    //      over: it is negative at an UNMASKED position (the budget's sign
    //      clause), and unlike the old `u64` alias it denotes a DIFFERENT
    //      field element, so the score side is no longer bit-identical
    //      either.
    let mut forged = deltas.clone();
    forged[victim] = alias as i64;
    assert!(forged[victim] < 0);
    assert!(!rhos_in_budget(&forged, forged.len(), None, &CFG), "the wrap is out of budget");
    let forged_exp = exp_public(&forged, &tables).expect("well-formed fixture tables");
    assert_ne!(forged_exp[victim], true_exp[victim], "the alias changes that key's exp");
    assert_eq!(forged_exp[victim], B::from(0u64), "…to exactly zero: the key is dropped from the softmax");
    assert_ne!(
        scaled_from_deltas(s_max, &forged, CFG.frac_bits),
        scaled_from_deltas(s_max, &deltas, CFG.frac_bits),
        "the signed reveal makes the wrap a DIFFERENT score, not a silent alias"
    );

    // (iii) …and REFUSED end to end.
    let mut rng = test_rng();
    let point: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let exp_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&forged_exp, &point) };
    let proof = WideExpChainedProofExt { s_max, rho: forged };
    let mut vt = Transcript::new(b"wide-exp-alias");
    match verify_wide_exp_chained_ext(n_vars, &tables, &exp_claim, &mut vt, &proof) {
        None => {} // fixed: the delta budget is capped strictly below p
        Some(out) => panic!(
            "+p alias ACCEPTED: exp[{victim}] {:?} → 0 while the emitted scaled claim ({:?}) \
             still equals the true scores' MLE ({:?})",
            true_exp[victim],
            out.value,
            eval_base_at_ext(&scaled, &out.point)
        ),
    }
}

/// Same alias, matrix (S-query) verifier.
#[test]
fn wide_exp_matrix_rejects_plus_p_digit_alias() {
    let (n_row_vars, n_col_vars) = (1usize, 2usize);
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    let tables = WideExpTables::<B>::new(CFG);
    let mut scaled = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for i in 0..cols {
            let m = if i == 0 { 30_000 + 1000 * r as i64 } else { 30_000 - 2000 * i as i64 };
            scaled.push(wide::fixed_point_to_field::<B>(m < 0, m.unsigned_abs(), CFG.frac_bits));
        }
    }
    let (mut s_max, mut deltas) = (Vec::new(), Vec::<i64>::new());
    for r in 0..rows {
        let (m, d) = score_deltas(&scaled[r * cols..(r + 1) * cols], &CFG);
        s_max.push(m);
        deltas.extend(d.iter().map(|&v| v as i64));
    }
    let victim = cols + 1; // second row, second key
    // `P + delta` is past `i64::MAX`, so the alias reaches the reveal only as
    // its two's-complement wrap — a NEGATIVE residual at an unmasked position.
    deltas[victim] = (P.wrapping_add(deltas[victim] as u64)) as i64;
    assert!(deltas[victim] < 0, "the alias is only writable as a negative wrap");
    let e_pub = exp_public(&deltas, &tables).expect("well-formed fixture tables");
    assert_eq!(e_pub[victim], B::from(0u64), "aliased key's exp collapses to zero");

    let mut rng = test_rng();
    let point: Vec<E> =
        (0..n_row_vars + n_col_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let exp_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&e_pub, &point) };
    let proof = WideExpMatrixProofExt { s_max, rho: deltas };
    let mut vt = Transcript::new(b"wide-exp-alias-matrix");
    assert!(
        verify_wide_exp_matrix_ext(n_row_vars, n_col_vars, &tables, &exp_claim, &mut vt, &proof).is_none(),
        "+p alias must be rejected by the matrix verifier too"
    );
}

/// GAP 2 (executed attack). The per-row `s_max` enters the emitted scaled
/// claim additively with a nonzero coefficient and had NO range check, so the
/// prover can solve for it: forge a delta (changing that key's exp, i.e. the
/// attention weights) and then pick `s_max` so the emitted scaled claim lands
/// back EXACTLY on the true scores' MLE — the Q·Kᵀ chain below sees nothing.
/// K rows (K = EXT_DEGREE: 3 under field_k3) give the K base-field unknowns one
/// extension equation needs: the fixture has 4 rows, 3 of them carry unknowns.
/// A 2-unknown solve at k = 3 leaves c2 unmatched and shows nothing.
#[test]
fn wide_exp_rejects_free_smax_forgery() {
    const K: usize = crate::goldilocks::EXT_DEGREE;
    let (n_row_vars, n_col_vars) = (2usize, 2usize); // 4 query rows × 4 keys
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    let tables = WideExpTables::<B>::new(CFG);
    let mut scaled = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for i in 0..cols {
            let m = if i == 0 { 30_000 + 1000 * r as i64 } else { 30_000 - 2000 * i as i64 };
            scaled.push(wide::fixed_point_to_field::<B>(m < 0, m.unsigned_abs(), CFG.frac_bits));
        }
    }
    let (mut s_max, mut deltas) = (Vec::new(), Vec::<i64>::new());
    for r in 0..rows {
        let (m, d) = score_deltas(&scaled[r * cols..(r + 1) * cols], &CFG);
        s_max.push(m);
        deltas.extend(d.iter().map(|&v| v as i64));
    }
    let mut rng = test_rng();
    let point: Vec<E> =
        (0..n_row_vars + n_col_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let true_scaled_at = eval_base_at_ext(&scaled, &point);

    // Forge an in-budget delta on a non-max key: exp changes (the attack's
    // payload), and so does the reconstructed scaled score.
    let victim = cols + 2;
    let mut forged = deltas.clone();
    forged[victim] ^= 0b1010;
    let sc_bad: Vec<B> = (0..rows * cols)
        .map(|i| s_max[i / cols] - B::from(forged[i]) * pow2::<B>(-(CFG.frac_bits as i32)))
        .collect();
    let drift = eval_base_at_ext(&sc_bad, &point) - true_scaled_at;
    assert_ne!(drift, crate::goldilocks::lift(B::from(0u64)), "the forged delta does move the scaled claim");

    // Solve Σ_r t_r·c_r = −drift for base-field s_max shifts on rows 0..K
    // (c_r = the row's eq-weight sum). One extension equation = K base
    // equations in K unknowns: a K×K system over the base field.
    let c: Vec<E> = (0..rows)
        .map(|r| (0..cols).map(|i| eq_weight(r * cols + i, rows * cols, &point)).sum())
        .collect();
    let drift_c = crate::goldilocks::ext_coords(&drift);
    let mut m: Vec<Vec<B>> = (0..K)
        .map(|co| (0..K).map(|r| crate::goldilocks::ext_coords(&c[r])[co]).collect())
        .collect();
    let mut rhs: Vec<B> = drift_c.iter().map(|&d| -d).collect();
    let (m0, rhs0) = (m.clone(), rhs.clone());
    for col in 0..K {
        let piv = (col..K).find(|&r| !m[r][col].is_zero()).expect("generic point ⇒ solvable");
        m.swap(col, piv);
        rhs.swap(col, piv);
        let inv = m[col][col].inverse().unwrap();
        for cc in col..K {
            m[col][cc] *= inv;
        }
        rhs[col] *= inv;
        for r in 0..K {
            if r != col && !m[r][col].is_zero() {
                let f = m[r][col];
                for cc in col..K {
                    let d = m[col][cc] * f;
                    m[r][cc] -= d;
                }
                let d = rhs[col] * f;
                rhs[r] -= d;
            }
        }
    }
    for r in 0..K {
        let lhs: B = (0..K).map(|j| m0[r][j] * rhs[j]).sum();
        assert_eq!(lhs, rhs0[r], "base equation {r} of {K} must hold exactly (c2 included at k = 3)");
    }
    let mut forged_smax = s_max.clone();
    for r in 0..K {
        forged_smax[r] += rhs[r];
    }
    // FIT: the forged proof's scaled claim equals the true scores' MLE at the
    // fitted point, in every coordinate.
    let sc_fit: Vec<B> = (0..rows * cols)
        .map(|i| forged_smax[i / cols] - B::from(forged[i]) * pow2::<B>(-(CFG.frac_bits as i32)))
        .collect();
    assert_eq!(eval_base_at_ext(&sc_fit, &point), true_scaled_at, "the forged s_max restores the scaled claim exactly");

    let e_pub = exp_public(&forged, &tables).expect("well-formed fixture tables");
    let exp_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&e_pub, &point) };
    let proof = WideExpMatrixProofExt { s_max: forged_smax, rho: forged };
    // The bound-off CONTROL sits in zkml-reduction (wide_exp_ext::smax_control):
    // the switch is #[cfg(test)] of that crate only.
    let mut vt = Transcript::new(b"wide-exp-smax");
    match verify_wide_exp_matrix_ext(n_row_vars, n_col_vars, &tables, &exp_claim, &mut vt, &proof) {
        None => {} // fixed: s_max must be a bounded exact dyadic
        Some((out, _sums)) => panic!(
            "free s_max ACCEPTED: solved for s_max so the emitted scaled claim ({:?}) matches the true \
             scores ({:?}) while the exp vector is forged",
            out.value,
            eval_base_at_ext(&scaled, &out.point)
        ),
    }
}

/// GAP 3, the other half: a bare CANONICITY check (`delta < p`, which is what
/// "rule out the `+p` alias" would buy on its own) is NOT enough — the same
/// void lets a prover UNDERSTATE `s_max`. Claim the second-largest score as
/// the max: the largest key's delta is negative, embeds as the canonical
/// `p − d`, its exp underflows to 0, and the key is dropped from the softmax
/// while `scaled` still reconstructs the true scores exactly. Only a budget
/// strictly below the field (⇒ deltas are non-negative INTEGERS) rejects it.
#[test]
fn wide_exp_rejects_understated_smax_dropping_the_max_key() {
    let n_vars = 3;
    let (scaled, tables) = fixture(n_vars); // index 0 is the max, index 2 the runner-up
    let (true_max, _d) = score_deltas(&scaled, &CFG);
    let understated = scaled[2]; // the runner-up score: a real, in-range dyadic
    assert_ne!(understated, true_max);

    let n = 1usize << n_vars;
    let inv = pow2::<B>(-(CFG.frac_bits as i32));
    let deltas: Vec<i64> = (0..n)
        .map(|i| {
            // delta = (s_max' − scaled_i)·2^frac as a SIGNED integer. For the
            // true max (i=0) it is NEGATIVE — that is the whole forgery, and
            // since the mask factorisation the reveal can write it down.
            let d: B = (understated - scaled[i]) * pow2::<B>(CFG.frac_bits as i32);
            let (neg, mag) = crate::wide::decompose_exact_dyadic::<B>(d, 0, 62)
                .expect("the difference of two dyadics at frac 0");
            if neg { -(mag as i64) } else { mag as i64 }
        })
        .collect();
    assert!(deltas[0] < 0, "the true max's residual under an understated s_max is negative");
    // Reconstruction is EXACT (this is why the score side notices nothing)…
    let sc: Vec<B> = deltas.iter().map(|&d| understated - signed_field(d) * inv).collect();
    assert_eq!(sc, scaled, "understated s_max still reconstructs the true scores");
    // …and the true max key is dropped from the softmax.
    let e_pub = exp_public(&deltas, &tables).expect("well-formed fixture tables");
    assert_eq!(e_pub[0], B::from(0u64), "the LARGEST-scoring key gets exp 0");
    assert_eq!(deltas[2], 0, "the runner-up is now the attained 'max'");

    let mut rng = test_rng();
    let point: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let exp_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&e_pub, &point) };
    let proof = WideExpChainedProofExt { s_max: understated, rho: deltas };
    let mut vt = Transcript::new(b"wide-exp-understate");
    assert!(
        verify_wide_exp_chained_ext(n_vars, &tables, &exp_claim, &mut vt, &proof).is_none(),
        "an understated s_max (a NEGATIVE residual at an unmasked position) must be rejected by \n             the budget's sign clause"
    );
}

/// The caller precondition the budget makes VISIBLE: `cfg.frac_bits` must be
/// the fractional scale the scores actually live at. If it is too coarse,
/// `score_deltas` reinterprets them and produces pseudo-random ~2^63 deltas —
/// and over Goldilocks its own guard (`decompose_exact_dyadic(.., 64)`) is
/// vacuous, so nothing used to notice. The budget check does.
#[test]
fn wide_exp_config_frac_must_match_the_scores_scale() {
    let n = 8usize;
    let true_frac = 30u32; // scores are exact dyadics at 2^-30
    let scores: Vec<B> =
        (0..n).map(|i| wide::fixed_point_to_field::<B>(false, 900_000_000 - 7_000_000 * i as u64, true_frac)).collect();

    let ok = WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: true_frac, out_frac_bits: 30 };
    let (m_ok, d_ok) = score_deltas(&scores, &ok);
    assert!(deltas_in_budget(&d_ok, &ok), "correctly-sized frac ⇒ small non-negative deltas");
    assert!(smax_ok(m_ok, &ok), "…and an in-range s_max");

    // A coarser declared frac (e.g. an attention `exp_cfg` reused for logits)
    // scrambles the scores into pseudo-random ~2^60+ field elements. Which of
    // the two guards fires depends on where they land; before this pass NEITHER
    // did, and the argument silently proved a degenerate softmax.
    let coarse = WideExpConfig { frac_bits: 19, ..ok };
    let (m_bad, d_bad) = score_deltas(&scores, &coarse);
    assert!(
        !deltas_in_budget(&d_bad, &coarse) || !smax_ok(m_bad, &coarse),
        "a mis-declared frac must be caught by the delta budget and/or the s_max bound"
    );
}

/// A per-row `s_max` that is not a bounded exact dyadic at `frac_bits` is
/// rejected outright (the cheap half of the GAP-2 fix).
#[test]
fn wide_exp_rejects_out_of_range_smax() {
    let n_vars = 3;
    let (_s, tables, exp_claim, mut proof, _sc) = honest(n_vars);
    proof.s_max = B::from(u64::MAX / 3); // not a small dyadic at frac_bits
    let mut vt = Transcript::new(b"wide-exp-ext");
    assert!(verify_wide_exp_chained_ext(n_vars, &tables, &exp_claim, &mut vt, &proof).is_none());
}

/// The emitted scaled claim must live at a Fiat–Shamir point squeezed AFTER
/// the deltas/`s_max` are absorbed — otherwise the reveal is chosen with the
/// evaluation point already in hand and the reconstruction is only pinned at
/// that one point.
#[test]
fn wide_exp_scaled_claim_uses_a_post_reveal_point() {
    let n_vars = 3;
    let (scaled, tables, exp_claim, proof, scaled_claim) = honest(n_vars);
    assert_ne!(scaled_claim.point, exp_claim.point, "scaled claim must NOT reuse the incoming exp point");
    let mut vt = Transcript::new(b"wide-exp-ext");
    let out = verify_wide_exp_chained_ext(n_vars, &tables, &exp_claim, &mut vt, &proof).expect("honest verifies");
    assert_eq!(out.point, scaled_claim.point, "prover and verifier derive the SAME post-reveal point");
    assert_eq!(out.value, eval_base_at_ext(&scaled, &out.point), "…and it is the true scaled MLE there");
}

// ── GAP 4: the WideExpConfig was never absorbed (M0_REVIEW claim 6) ──────
//
// `cfg` IS the statement: it says what real number each committed score
// denotes and what exp function the deltas are evaluated against. Both
// verifiers read it out of a CALLER-SUPPLIED `WideExpTables` (in the benches,
// the prover's own object) and the LM-head callers now SIZE IT FROM THE DATA,
// so with private logits a verifier cannot re-derive it. Unabsorbed it moved
// no challenge whatsoever: two different configs produced bit-identical
// transcripts. The gates below are in two layers, because the two layers fail
// for different reasons:
//   (a) `..._binds_every_post_reveal_challenge` — the direct statement of the
//       fix, one mutation per field. Without the absorb these are IDENTICAL.
//   (b) `..._swapped_cfg_cannot_pass_unnoticed` — the end-to-end consequence
//       on a witness whose reveal is config-INVARIANT (all scores equal ⇒ all
//       deltas zero). There `frac_bits` and `digit_bits` are invisible to
//       every other check in the verifier, so before the absorb a swap was
//       accepted with a bit-identical transcript and a bit-identical emitted
//       claim. `out_frac_bits` is additionally caught by the exp-claim check,
//       so that arm is a regression guard rather than a mutation-sensitive one.
//
//   NOTE, delta reveal: `num_digits` no longer changes the reveal's SHAPE (it
//   is one u64 per element whatever the digit layout), so the config absorb is
//   now the ONLY thing standing behind that field on a zero-delta witness.
//   That is a reason the (a) layer matters more, not less.

/// The four single-field mutations of the config, with a name for the message.
fn cfg_mutations(base: &WideExpConfig) -> Vec<(&'static str, WideExpConfig)> {
    vec![
        ("digit_bits", WideExpConfig { digit_bits: base.digit_bits - 4, ..*base }),
        ("num_digits", WideExpConfig { num_digits: base.num_digits - 1, ..*base }),
        ("frac_bits", WideExpConfig { frac_bits: base.frac_bits + 4, ..*base }),
        ("out_frac_bits", WideExpConfig { out_frac_bits: base.out_frac_bits - 1, ..*base }),
    ]
}

/// (a) Every field of the config must move the post-reveal challenge, on BOTH
/// the vector and the matrix absorb. This is the fix stated directly: with
/// `WideExpConfig::absorb` removed, all eight assertions fail.
#[test]
fn wide_exp_cfg_binds_every_post_reveal_challenge() {
    let deltas = delta_row(9);
    let s_max = B::from(7u64);
    let s_max_rows = vec![B::from(7u64), B::from(11u64)];
    let rho = |f: &dyn Fn(&mut Transcript)| {
        let mut t = Transcript::new(b"we-cfg");
        f(&mut t);
        post_reveal_point(&mut t, 4)
    };
    let base = WideExpTables::<B>::new(CFG);
    let base_vec = rho(&|t: &mut Transcript| absorb(t, &base, s_max, &deltas));
    let base_mat = rho(&|t: &mut Transcript| absorb_matrix(t, &base, &s_max_rows, &deltas));
    for (name, bad_cfg) in cfg_mutations(&CFG) {
        let bad = WideExpTables::<B>::new(bad_cfg);
        assert_ne!(
            base_vec,
            rho(&|t: &mut Transcript| absorb(t, &bad, s_max, &deltas)),
            "the vector absorb does not bind cfg.{name}: the same reveal under a different \
             config leaves the transcript bit-identical"
        );
        assert_ne!(
            base_mat,
            rho(&|t: &mut Transcript| absorb_matrix(t, &bad, &s_max_rows, &deltas)),
            "the matrix absorb does not bind cfg.{name}"
        );
    }
}

/// A witness whose reveal is config-INVARIANT: every score equal, so every
/// delta is zero. `exp` (a product of `T_j[0]`) and `scaled` (`s_max - 0`) are
/// then the same under configs that differ in `frac_bits` or `digit_bits` —
/// the transcript is the ONLY thing that can notice. Built at 2 query rows x
/// 4 keys so both verifier shapes are covered.
fn flat_matrix(cfg: &WideExpConfig, rows: usize, cols: usize) -> (Vec<B>, WideExpTables<B>) {
    // 3·2^-16 is an exact dyadic at frac 16 AND at frac 20 (= 48·2^-20), so the
    // `s_max` bound cannot be what rejects the swapped config.
    let v = wide::fixed_point_to_field::<B>(false, 3, 16);
    (vec![v; rows * cols], WideExpTables::<B>::new(*cfg))
}

/// (b) The end-to-end consequence: a verifier handed a config the prover did
/// not use must never produce the SAME accepted output. Pre-fix, the
/// `frac_bits` and `digit_bits` arms both returned `Some` with a bit-identical
/// post-reveal point and a bit-identical emitted claim.
#[test]
fn wide_exp_matrix_swapped_cfg_cannot_pass_unnoticed() {
    let (n_row_vars, n_col_vars) = (1usize, 2usize);
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    let (scaled, tables) = flat_matrix(&CFG, rows, cols);
    let mut deltas: Vec<i64> = Vec::new();
    for r in 0..rows {
        let (_m, d) = score_deltas(&scaled[r * cols..(r + 1) * cols], &CFG);
        deltas.extend(d.iter().map(|&v| v as i64));
    }
    assert!(deltas.iter().all(|&d| d == 0), "the flat witness must be all-zero deltas");
    let e_pub = exp_public(&deltas, &tables).expect("well-formed fixture tables");
    let mut rng = test_rng();
    let point: Vec<E> =
        (0..n_row_vars + n_col_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let exp_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&e_pub, &point) };

    let mut pt = Transcript::new(b"we-cfg-swap");
    let (honest_claim, proof) =
        prove_wide_exp_matrix_ext(&scaled, n_row_vars, n_col_vars, &tables, &exp_claim, &mut pt);
    let mut vt = Transcript::new(b"we-cfg-swap");
    let (ok, _sums) =
        verify_wide_exp_matrix_ext(n_row_vars, n_col_vars, &tables, &exp_claim, &mut vt, &proof)
            .expect("the honest config verifies");
    assert_eq!(ok.point, honest_claim.point);

    for (name, bad) in cfg_mutations(&CFG) {
        let bad_tables = WideExpTables::<B>::new(bad);
        let mut vt = Transcript::new(b"we-cfg-swap");
        match verify_wide_exp_matrix_ext(
            n_row_vars, n_col_vars, &bad_tables, &exp_claim, &mut vt, &proof,
        ) {
            None => {} // rejected outright
            Some((out, _)) => assert_ne!(
                out.point, honest_claim.point,
                "a verifier handed a config differing in {name} accepted the proof AND derived \
                 the prover's own post-reveal point: the config is not in the transcript"
            ),
        }
    }
}

/// Same gate for the vector (single-softmax) verifier.
#[test]
fn wide_exp_chained_swapped_cfg_cannot_pass_unnoticed() {
    let n_vars = 2;
    let n = 1usize << n_vars;
    let (scaled, tables) = flat_matrix(&CFG, 1, n);
    let (_m, deltas) = rho_of(&scaled);
    let e_pub = exp_public(&deltas, &tables).expect("well-formed fixture tables");
    let mut rng = test_rng();
    let point: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let exp_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&e_pub, &point) };

    let mut pt = Transcript::new(b"we-cfg-swap-vec");
    let (honest_claim, proof) =
        prove_wide_exp_chained_ext(&scaled, n_vars, &tables, &exp_claim, &mut pt);
    for (name, bad) in cfg_mutations(&CFG) {
        let bad_tables = WideExpTables::<B>::new(bad);
        let mut vt = Transcript::new(b"we-cfg-swap-vec");
        match verify_wide_exp_chained_ext(n_vars, &bad_tables, &exp_claim, &mut vt, &proof) {
            None => {}
            Some(out) => assert_ne!(
                out.point, honest_claim.point,
                "a verifier handed a config differing in {name} reproduced the prover's \
                 post-reveal point"
            ),
        }
    }
}

#[test]
fn exp_fixed_stays_in_range() {
    let (scaled, tables) = fixture(3);
    let (_, deltas) = score_deltas(&scaled, &CFG);
    for &d in &deltas {
        assert!(tables.exp_fixed_from_delta(d) <= 1u64 << CFG.out_frac_bits, "exp within [0, 2^out_frac]");
    }
    // `score_digits` is the witness-side twin and must agree element for
    // element — it is what the forward's exp precompute still calls.
    let (_, digits) = score_digits(&scaled, &CFG);
    for (row, &d) in digits.iter().zip(&deltas) {
        assert_eq!(tables.exp_fixed_from_digits(row), tables.exp_fixed_from_delta(d));
    }
}

// -----------------------------------------------------------------------
// RED TEAM (redteam-bab6aba), CHANGE A — the "one source" claim.
// -----------------------------------------------------------------------

/// RED TEAM A-1, NOW A GATE — **the crate boundary has no verifier that
/// takes an unchecked `e_pub`.**
///
/// Rider 2 split `verify_wide_exp_matrix_ext` (which recomputed
/// `exp_public(deltas)` itself) into a thin wrapper over
/// `verify_wide_exp_matrix_given_exp_ext`, which takes the exp matrix as a
/// caller argument so the `O(s²)` reconstruction is paid once. That function
/// checks `e_pub.len()`, `tables.matches_spec()`, the delta budget, `s_max`,
/// max-attained, and `MLE(e_pub)(exp_claim.point) == exp_claim.value` —
/// nothing that relates `e_pub` to `deltas` — so an `e_pub` that is NOT
/// `exp_public(deltas)`, with a matching `exp_claim`, verified. The identity
/// was a property of its TWO CALLERS, not of the function.
///
/// **Fixed by visibility, not by a check** (deriving-and-comparing would pay
/// the very `O(s²)` the split removed): the split verifier is now
/// `pub(crate)` in `zkml-reduction`, so this crate cannot name it —
///
/// ```compile_fail
/// # use zkml_proto::stark::wide_exp_ext::*;
/// let _ = verify_wide_exp_matrix_given_exp_ext;
/// ```
///
/// — and the only door out of the crate is the self-deriving
/// [`verify_wide_exp_matrix_ext`]. Executed below: the forged
/// `(proof, exp_claim)` pair that the split verifier used to accept is
/// REFUSED at that door.
///
/// TWIN, LEFT AS IS: `stark::requant_ext::verify_softmax_requant_matrix_ext`
/// is also handed its denominators (`d_int`/`d_field`). It stays `pub` — it
/// has cross-crate callers (`stark::attn::decode_ext`, `stark::attn::faithful_ext`)
/// and on the decode path the denominators come off the STATEMENT, not off a
/// derivable reveal, so there is nothing to derive them from inside.
#[test]
fn redteam_given_exp_verifier_is_not_reachable_from_outside_the_crate() {
    let (n_row_vars, n_col_vars) = (1usize, 2usize);
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    let (scaled, tables) = flat_matrix(&CFG, rows, cols);
    let mut deltas: Vec<i64> = Vec::new();
    for r in 0..rows {
        let (_m, d) = score_deltas(&scaled[r * cols..(r + 1) * cols], &CFG);
        deltas.extend(d.iter().map(|&v| v as i64));
    }
    let honest_e = exp_public(&deltas, &tables).expect("well-formed fixture tables");

    // The forgery: ONE entry of the exp matrix moved. Everything else — the
    // deltas, the s_max, the tables, hence every absorbed byte — is honest.
    let mut forged_e = honest_e.clone();
    forged_e[1] += B::from(123_456u64);
    assert_ne!(forged_e, honest_e);

    let mut rng = test_rng();
    let point: Vec<E> = (0..n_row_vars + n_col_vars)
        .map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng)))
        .collect();
    // The proof is the fully HONEST one — the prover asserts its own exp
    // claim, so the forgery has to live entirely on the verifier's side (which
    // is the point: this is about what the VERIFIER re-derives).
    let honest_claim =
        EvalClaim { point: point.clone(), value: eval_base_at_ext(&honest_e, &point) };
    let mut pt = Transcript::new(b"rt-given-exp");
    let (_c, proof) = prove_wide_exp_matrix_ext(
        &scaled, n_row_vars, n_col_vars, &tables, &honest_claim, &mut pt,
    );
    assert_eq!(proof.rho, deltas, "the proof carries the HONEST deltas");
    // An exp claim consistent with the FORGED matrix, as a caller that took
    // its exp matrix from anywhere but the deltas would hand over. Nothing in
    // the transcript depends on the claim, so the proof is reused verbatim.
    let exp_claim =
        EvalClaim { point: point.clone(), value: eval_base_at_ext(&forged_e, &point) };
    assert_ne!(exp_claim.value, honest_claim.value);

    // THE GATE: the only wide-exp matrix verifier this crate can reach
    // re-derives `e_pub` from `proof.rho`, so it refuses the forgery.
    let mut vt = Transcript::new(b"rt-given-exp");
    assert!(
        verify_wide_exp_matrix_ext(n_row_vars, n_col_vars, &tables, &exp_claim, &mut vt, &proof)
            .is_none(),
        "the public wide-exp verifier accepted an exp claim taken off a matrix that is not \
         `exp_public(proof.rho)`"
    );
    // NON-VACUITY: the same door accepts the honest claim on the same proof.
    let mut vt2 = Transcript::new(b"rt-given-exp");
    assert!(
        verify_wide_exp_matrix_ext(
            n_row_vars, n_col_vars, &tables, &honest_claim, &mut vt2, &proof
        )
        .is_some(),
        "the honest pair must verify, or the refusal above proves nothing"
    );

    // And the consequence for rider 2 specifically: the denominator a caller
    // reads off a hand-supplied exp matrix is NOT the deltas' row sum.
    let (e_deltas, d_deltas) =
        exp_denominators(n_row_vars, n_col_vars, &tables, &deltas).unwrap();
    assert_eq!(e_deltas, honest_e, "`exp_denominators` IS `exp_public` on the same deltas");
    let sum_row = |v: &[B], r: usize| -> B { v[r * cols..(r + 1) * cols].iter().copied().sum() };
    assert_ne!(
        sum_row(&forged_e, 0),
        B::from(d_deltas[0] as u64),
        "the denominator read off the handed matrix must differ from the deltas' row sum, \
         or the probe is vacuous"
    );
}

/// RED TEAM A-2 — **`exp_denominators` says "the caller has not validated the
/// proof yet" and then indexes an UNVALIDATED table.**
///
/// Its doc: *"`None` on an arity mismatch — the caller has not validated the
/// proof yet."* That reads as a total function safe to call before
/// validation, and rider 2 HOISTED it to the top of both per-head loops,
/// ahead of `verify_wide_exp_matrix_given_exp_ext`'s `tables.matches_spec()`.
/// But it calls `exp_fixed_from_delta`, which loops `j in 0..cfg.num_digits`
/// and indexes `int_tables[j]` — and every field of `WideExpTables` is `pub`,
/// so a `cfg` and an `int_tables` of different lengths is representable.
///
/// NOT reachable in production and NOT introduced by rider 2 — the same
/// indexing sat inside `exp_public` before, and both call sites validate the
/// tables further up (`public_params_match_specs` on the inference path,
/// `validate_train_exponents_parts` on the training one). Recorded because
/// the function is `pub` on the verifier boundary and its own contract
/// invites the unvalidated call.
///
/// **CLOSED 2026-08-21 (§5.6 row 8), and this gate flipped with it.** It was
/// `#[should_panic(expected = "index out of bounds")]` — a gate that PINNED
/// the abort as the contract. An auditor refuses; it does not abort. Both
/// doors now screen with [`WideExpTables::shape_ok`], the cheap structural
/// check (NOT `matches_spec`, whose `O(num_digits · 2^digit_bits)` recompute
/// these helpers exist to avoid), and both return `None`. Not
/// `#[cfg(debug_assertions)]`: an index-out-of-bounds panics in BOTH
/// profiles, so this verdict must hold in both.
#[test]
fn redteam_exp_denominators_refuses_a_table_it_was_told_not_to_trust() {
    let cfg = CFG; // num_digits = 8
    let honest = WideExpTables::<B>::new(cfg);
    assert!(honest.shape_ok(), "liveness: a table the tree builds is well-formed");
    assert!(
        exp_denominators(0, 1, &honest, &[0i64, 1 << 20]).is_some(),
        "liveness: the honest table still produces denominators"
    );

    let mut tables = WideExpTables::<B>::new(cfg);
    tables.int_tables.truncate(1); // cfg still says 8 positions
    assert!(!tables.matches_spec(), "the forged tables must fail the spec they skip");
    assert!(!tables.shape_ok(), "…and the cheap structural screen must catch it too");
    assert!(
        exp_denominators(0, 1, &tables, &[0i64, 1 << 20]).is_none(),
        "exp_denominators must REFUSE the table, not index past it"
    );
    assert!(
        exp_public(&[0i64, 1 << 20], &tables).is_none(),
        "exp_public is the same door and must refuse the same table"
    );

    // The other shape: the right NUMBER of tables, one of them short. The
    // index that panics then is the inner `[d]`, not the outer `[j]`.
    let mut short_row = WideExpTables::<B>::new(cfg);
    short_row.int_tables[3].truncate(1);
    assert!(!short_row.shape_ok(), "a short digit row is malformed too");
    assert!(exp_denominators(0, 1, &short_row, &[0i64, 1 << 20]).is_none(), "short row refused");
    assert!(exp_public(&[0i64, 1 << 20], &short_row).is_none(), "short row refused");

    // And the arities `exp_denominators` shifts, which nothing bounded.
    assert!(
        exp_denominators(64, 1, &honest, &[]).is_none(),
        "an arity at the shift width must be a refusal, not a debug panic"
    );
    assert!(exp_denominators(usize::MAX, 1, &honest, &[]).is_none(), "…and at the type's edge");
}

/// **THE PUBLIC DOOR IS TOTAL** (red team round 17 sweep, 2026-08-21).
///
/// A-2 above records the panic inside `exp_denominators`, a helper whose
/// callers validate further up. `verify_wide_exp_matrix_ext` is the other
/// thing: the PUBLIC entry point, the one
/// `verify_wide_exp_matrix_given_exp_ext`'s `pub(crate)` note designates as
/// the safe door, and its first statement used to be
/// `exp_public(&proof.rho, tables)` — the SAME unvalidated indexing —
/// with `matches_spec` not reached until several dozen lines later, inside
/// the delegate. `matches_spec` is now hoisted above it, so every hostile
/// `WideExpTables` a caller can construct is a `None`.
///
/// Both shapes: a length/cfg mismatch (the A-2 payload, an index-out-of-
/// bounds panic in BOTH profiles) and a `digit_bits` past the shift boundary
/// (exposure 1's payload — a debug panic, and in release a flat `exp = 1`
/// table that used to be evaluated in full before anything questioned it).
#[test]
fn the_public_wide_exp_door_refuses_a_hostile_table_instead_of_indexing_it() {
    let mut truncated = WideExpTables::<B>::new(CFG);
    truncated.int_tables.truncate(1); // cfg still says 8 positions

    let flat = {
        let cfg = crate::wide_exp::WideExpConfig { digit_bits: 64, ..CFG };
        let int_tables = vec![vec![1u64 << cfg.out_frac_bits]; cfg.num_digits as usize];
        let tables =
            int_tables.iter().map(|t| t.iter().map(|e| B::from(*e)).collect()).collect();
        WideExpTables::<B> { cfg, int_tables, tables }
    };

    for (what, tables) in [("truncated int_tables", truncated), ("digit_bits = 64", flat)] {
        assert!(!tables.matches_spec(), "{what}: fixture must be off-spec");
        let proof = WideExpMatrixProofExt { s_max: vec![B::from(0u64)], rho: vec![0i64, 7] };
        let claim = EvalClaim { point: vec![E::from(3u64)], value: E::from(0u64) };
        let mut t = Transcript::new(b"wide-exp-public-door");
        let verdict = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            verify_wide_exp_matrix_ext(0, 1, &tables, &claim, &mut t, &proof)
        }))
        .unwrap_or_else(|_| panic!("{what}: the public door PANICKED instead of refusing"));
        assert!(verdict.is_none(), "{what}: must be refused");
    }
}

// -----------------------------------------------------------------------
// THE BIT-EXACTNESS GATE for the 2026-08-24 wide-exp rework.
//
// Three things changed inside `prove_wide_exp_matrix_ext` and all three are
// required to move NOTHING the verifier can see:
//   1. the per-row `score_deltas` loop went rayon-parallel,
//   2. the `sc_pub` build went rayon-parallel,
//   3. the final MLE fold moved from `eval_base_at_ext` (no device arm) to
//      `sumcheck_ext::eval_base_at_ext_multi` (device arm above 2^20),
// plus the DEAD `exp_public` reconstruction is now `debug_assertions`-only.
//
// `reference_prove_wide_exp_matrix_ext` below is a VERBATIM transcription of
// the pre-change body — serial rows, serial `sc_pub`, single-point fold. The
// gate asserts the two agree on `s_max`, `deltas`, the claim point, the claim
// VALUE and the post-call transcript state, over shapes that are square,
// wide, tall and single-row.
//
// Scope, stated honestly: this runs on the laptop and therefore pins the CPU
// arm of `eval_base_at_ext_multi`. Its DEVICE arm is pinned separately and
// already, by `gpu_ntt::eval_base_at_ext_gpu_matches_cpu` — that is why this
// reroute needed no new kernel and no new gate family of its own.
// -----------------------------------------------------------------------

/// The pre-change body, kept as the reference the parallel/rerouted prover
/// must reproduce exactly. Deliberately a copy and not a shared helper: a
/// reference that calls the thing it is checking checks nothing.
fn reference_prove_wide_exp_matrix_ext(
    scaled: &[B],
    n_row_vars: usize,
    n_col_vars: usize,
    tables: &WideExpTables<B>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, WideExpMatrixProofExt) {
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    let cfg = tables.cfg;
    let mut s_max = Vec::with_capacity(rows);
    let mut deltas: Vec<i64> = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let (m, d) = score_deltas(&scaled[r * cols..(r + 1) * cols], &cfg);
        s_max.push(m);
        deltas.extend(d.iter().map(|&v| v as i64));
    }
    absorb_matrix(transcript, tables, &s_max, &deltas);
    let rho = post_reveal_point(transcript, n_row_vars + n_col_vars);
    let inv = pow2::<B>(-(cfg.frac_bits as i32));
    let sc_pub: Vec<B> =
        (0..rows * cols).map(|i| s_max[i / cols] - B::from(deltas[i]) * inv).collect();
    let scaled_claim = EvalClaim { value: eval_base_at_ext(&sc_pub, &rho), point: rho };
    (scaled_claim, WideExpMatrixProofExt { s_max, rho: deltas })
}

/// A matrix with a DISTINCT maximum in every row and a distinct delta in
/// every cell — `flat_matrix` is constant, so it would pass an
/// order-preservation test that a row permutation also passed.
fn varied_matrix(rows: usize, cols: usize) -> (Vec<B>, WideExpTables<B>) {
    let scaled: Vec<B> = (0..rows * cols)
        .map(|i| {
            let (r, c) = (i / cols, i % cols);
            // Per-row base 5000+37r, minus a per-cell step that is unique in
            // the row: the max lands on a different column in each row.
            let m = 5000i64 + 37 * r as i64 - 11 * ((c + 7 * r) % cols) as i64;
            if m >= 0 {
                wide::fixed_point_to_field::<B>(false, m as u64, CFG.frac_bits)
            } else {
                wide::fixed_point_to_field::<B>(true, (-m) as u64, CFG.frac_bits)
            }
        })
        .collect();
    (scaled, WideExpTables::<B>::new(CFG))
}

#[test]
fn the_parallel_wide_exp_matrix_prover_is_bit_identical_to_the_serial_one() {
    for (n_row_vars, n_col_vars) in [(0usize, 3usize), (1, 2), (2, 2), (3, 1), (2, 4), (4, 3)] {
        let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
        let (scaled, tables) = varied_matrix(rows, cols);

        // The reference first, so the two provers see identical transcripts.
        let mut t_ref = Transcript::new(b"wexp-parity");
        let (ref_claim, ref_proof) = reference_prove_wide_exp_matrix_ext(
            &scaled, n_row_vars, n_col_vars, &tables, &mut t_ref,
        );

        // The live prover needs an `exp_claim`; in a DEBUG build its
        // `debug_assert_eq!` is live, so it has to be the true one.
        let e_pub = exp_public(&ref_proof.rho, &tables).expect("well-formed fixture tables");
        let mut rng = test_rng();
        let point: Vec<E> = (0..n_row_vars + n_col_vars)
            .map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng)))
            .collect();
        let exp_claim =
            EvalClaim { point: point.clone(), value: eval_base_at_ext(&e_pub, &point) };

        let mut t_new = Transcript::new(b"wexp-parity");
        let (new_claim, new_proof) = prove_wide_exp_matrix_ext(
            &scaled, n_row_vars, n_col_vars, &tables, &exp_claim, &mut t_new,
        );

        let shape = format!("{rows}x{cols}");
        // The fixture must not be degenerate, or "identical" is free.
        assert!(
            new_proof.s_max.iter().collect::<std::collections::BTreeSet<_>>().len() > 1
                || rows == 1,
            "{shape}: fixture has a single row max — it cannot detect a row permutation"
        );
        assert_eq!(new_proof.s_max, ref_proof.s_max, "{shape}: s_max moved");
        assert_eq!(new_proof.rho, ref_proof.rho, "{shape}: deltas moved (REVEAL IMAGE)");
        assert_eq!(new_claim.point, ref_claim.point, "{shape}: post-reveal point moved");
        assert_eq!(new_claim.value, ref_claim.value, "{shape}: emitted claim VALUE moved");
        // The transcripts must be in the same state, not merely have emitted
        // the same point so far: everything downstream is squeezed from here.
        assert_eq!(
            post_reveal_point(&mut t_new, 4),
            post_reveal_point(&mut t_ref, 4),
            "{shape}: transcript STATE diverged after the argument"
        );
        // …and the honest proof still verifies.
        let mut vt = Transcript::new(b"wexp-parity");
        assert!(
            verify_wide_exp_matrix_ext(
                n_row_vars, n_col_vars, &tables, &exp_claim, &mut vt, &new_proof
            )
            .is_some(),
            "{shape}: honest proof must verify"
        );
    }
}

/// **Why deleting the release-side `exp_public` cannot cost soundness.**
///
/// The reconstruction's only reader was a `debug_assert_eq!` that the
/// prover's own `e_pub` matches the incoming `exp_claim`. The VERIFIER makes
/// that exact check — `verify_wide_exp_matrix_ext` reconstructs `e_pub` from
/// `proof.rho` itself and refuses on a mismatch — so the prover's copy was
/// a self-check a dishonest prover would simply have deleted, and it bought
/// the protocol nothing. This pins the verifier half: an `exp_claim` the
/// prover's assertion would have tripped on is REFUSED.
#[test]
fn the_verifier_makes_the_check_the_deleted_prover_assertion_made() {
    let (n_row_vars, n_col_vars) = (2usize, 3usize);
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    let (scaled, tables) = varied_matrix(rows, cols);
    let mut t = Transcript::new(b"wexp-dead");
    let (_c, proof) =
        reference_prove_wide_exp_matrix_ext(&scaled, n_row_vars, n_col_vars, &tables, &mut t);
    let e_pub = exp_public(&proof.rho, &tables).expect("well-formed fixture tables");
    let mut rng = test_rng();
    let point: Vec<E> = (0..n_row_vars + n_col_vars)
        .map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng)))
        .collect();
    let honest = EvalClaim { point: point.clone(), value: eval_base_at_ext(&e_pub, &point) };
    let mut vt = Transcript::new(b"wexp-dead");
    assert!(
        verify_wide_exp_matrix_ext(n_row_vars, n_col_vars, &tables, &honest, &mut vt, &proof)
            .is_some(),
        "honest exp_claim must verify"
    );
    let forged = EvalClaim { point, value: honest.value + E::from(1u64) };
    let mut vt = Transcript::new(b"wexp-dead");
    assert!(
        verify_wide_exp_matrix_ext(n_row_vars, n_col_vars, &tables, &forged, &mut vt, &proof)
            .is_none(),
        "an exp_claim the deleted prover-side debug_assert would have tripped on was ACCEPTED \
         — the reconstruction was load-bearing after all and the deletion is unsafe"
    );
}
