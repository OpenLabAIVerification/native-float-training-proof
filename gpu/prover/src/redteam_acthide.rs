//! **RED TEAM — how much of a committed ACTIVATION column does ONE honest
//! proof hand the verifier?**
//!
//! Every committed activation column in this tree is an OPEN (non-hiding)
//! Ligero commitment: the sound-inference path calls `MultilinearPcs::commit`
//! (`src/hash_pcs.rs:711`), which resolves `pad_override` to `0`
//! (`src/hash_pcs.rs:789`, "`None` means an OPEN commitment"). Two channels are
//! therefore live on every one of them.
//!
//! * **Channel B** — `MultilinearPcsProve::open_ext` (`src/hash_pcs.rs:1105`)
//!   ships `v[j] = Σ_i eq_row[i]·msg[i][j]`: `m_cols` GF(p²) elements that are
//!   ONE uniformly random linear combination of the committed matrix's `m_rows`
//!   rows, IN THE CLEAR. The mask row that would blind it is built only when
//!   `p.pad_cols > 0` (`src/hash_pcs.rs:1178`), i.e. only on a hiding
//!   commitment. [`one_honest_opening_hands_over_a_row_combination_in_the_clear`]
//!   asserts the identity bit-exactly and then SOLVES the system.
//! * **Channel C** — the `T` queried columns of `Enc(M)`. Each queried column
//!   `j` gives, for every row `i`, that row's degree-`(m_cols−1)` message
//!   polynomial evaluated at `g^j`: `T·m_rows` exact base-field linear
//!   constraints per opening.
//!
//! The arithmetic of the two together is [`the_constraint_count_per_commitment_at_the_reference_shape`]:
//! one opening is worth `2·m_cols + T·m_rows` base-field constraints against
//! `m_rows·m_cols` unknowns, and `k` openings in one honest proof multiply it.
//!
//! # The four findings
//!
//! 1. **Channel B alone recovers the whole matrix, and it needs no more than
//!    `⌈m_rows/2⌉` openings.** Each opening is `m_cols` GF(p²) elements =
//!    `2·m_cols` base constraints, and the unknowns split per column: column `j`
//!    has `m_rows` base unknowns and each opening contributes exactly 2
//!    constraints to it. [M] at `n_vars = 12`, `T = 40`: 8 openings recover
//!    262 144 of 262 144 bits = 100% of the committed matrix, bit-exact, with
//!    the `T` queried columns never read.
//! 2. **At the REFERENCE shape one honest proof is NOT enough for a large
//!    column — and IS enough for the `s_max` limbs.** An activation column is
//!    committed once (a second proof is a different prompt, hence a different
//!    matrix), so the attacker's budget is exactly the `k` openings that one
//!    proof performs. [M] over the 30-row census: 8 rows are over-determined,
//!    **all of them the committed wide-exp's `sm_comms` `s_max` limb columns**
//!    (`m_rows` is 2 or 4 there, so `⌈m_rows/2⌉ ≤ k` and channel B alone closes
//!    them at every block of the causal cover). Every other committed activation
//!    column leaks a strict fraction of its rows per proof: 0.39% (`mlp.h`) to
//!    31.25% (`wexp C_E` at the smallest causal block).
//! 3. **The budget WAS unmetered on exactly the commitments that need it, and
//!    is not any more.** `LigeroProverState::charge_open` returned before the
//!    counter when `pad_cols == 0`, so `K_MAX_OPENINGS = 6` bound the hiding
//!    commitments and NOTHING bound the open ones: [M] an open commitment served
//!    **12** openings unrefused. FIXED 2026-09-17 — the clause is gone and the
//!    7th opening of an OPEN commitment is refused by name,
//!    [`the_budget_is_enforced_on_an_open_commitment_too`].
//! 4. **The one site that is provably leaked is the one site the mechanism
//!    cannot cover.** `sm_comms` is `n_vars` 9–11, `lc_split` has no legal split
//!    below 13 at `T = 342`, the `m_cols/2` cap truncates the pad to 128–256
//!    against the `K·T = 2052` the promise needs, and `hiding_is_a_promise_here`
//!    REFUSES. Separately, the whole committed-CAST family runs at `T = 40`,
//!    where `pad_len` returns 0 outright — its hiding bill starts at **3.22×**
//!    the opening's structural bytes just to reach `T = 342`
//!    ([`the_price_of_turning_the_pad_on_at_the_reference_shape`]).
//!
//! Nothing here is production code and nothing here moves a transcript byte.

use crate::goldilocks::{eq_weights, ext_coords, ext_from_coords, lift, Goldilocks as B, Ext as E, EXT_DEGREE};
use crate::hash_pcs::{LigeroPcs, MultilinearPcs, MultilinearPcsProve};
use crate::transcript::Transcript;
use ark_ff::{Field, UniformRand, Zero};
use ark_std::rand::{rngs::StdRng, SeedableRng};
use zkml_reduction::hash_pcs::{lc_split, pad_len, K_MAX_OPENINGS};

/// The shipped soundness parameter, `T = 342`
/// (`zkml_verifier::sound_inference::MIN_PCS_QUERIES`, re-derived by
/// `zkml_reduction::hash_pcs::K_MAX_OPENINGS`'s table).
const T_SHIPPED: usize = zkml_verifier::sound_inference::MIN_PCS_QUERIES;

/// The two tests that CLEAR and arm the process-global opening-point recorder
/// (`hash_pcs::census::POINTS`) take this first: run in parallel, one cleared
/// the other's points mid-proof. Other tests only ADD entries, keyed by roots
/// these two never look up.
static POINTS_USERS: std::sync::Mutex<()> = std::sync::Mutex::new(());
/// The red team's own below-threshold `T`. `pad_len` returns 0
/// outright below `MIN_PCS_QUERIES` (`zkml-reduction/src/hash_pcs.rs:186-192`),
/// so the hiding pad is not merely unused there — it is unavailable.
const T_CAST: usize = 40;
/// The `T` of the live lean cast (241).
const LIVE_T_CAST: usize = zkml_reduction::committed_cast_lean::QUERIES;

// ---------------------------------------------------------------------------
// Linear algebra over the base field — the attacker's whole toolkit.
// ---------------------------------------------------------------------------

/// Gauss–Jordan on `a` (`n × m`, row-major) with `w` simultaneous right-hand
/// sides `b` (`n × w`, row-major). Returns the `m × w` solution, or `None` if
/// `rank(a) < m` (an underdetermined system — the attacker has learned less
/// than everything).
fn solve(mut a: Vec<B>, mut b: Vec<B>, n: usize, m: usize, w: usize) -> Option<Vec<B>> {
    let mut piv_of_col = vec![usize::MAX; m];
    let mut rank = 0usize;
    for col in 0..m {
        let Some(r) = (rank..n).find(|&r| !a[r * m + col].is_zero()) else { continue };
        for k in 0..m {
            a.swap(rank * m + k, r * m + k);
        }
        for k in 0..w {
            b.swap(rank * w + k, r * w + k);
        }
        let inv = a[rank * m + col].inverse().expect("nonzero pivot");
        for k in 0..m {
            a[rank * m + k] *= inv;
        }
        for k in 0..w {
            b[rank * w + k] *= inv;
        }
        for r2 in 0..n {
            if r2 == rank {
                continue;
            }
            let f = a[r2 * m + col];
            if f.is_zero() {
                continue;
            }
            for k in 0..m {
                let t = a[rank * m + k];
                a[r2 * m + k] -= f * t;
            }
            for k in 0..w {
                let t = b[rank * w + k];
                b[r2 * w + k] -= f * t;
            }
        }
        piv_of_col[col] = rank;
        rank += 1;
    }
    if rank < m {
        return None;
    }
    let mut x = vec![B::zero(); m * w];
    for col in 0..m {
        let r = piv_of_col[col];
        x[col * w..(col + 1) * w].copy_from_slice(&b[r * w..(r + 1) * w]);
    }
    Some(x)
}

// ---------------------------------------------------------------------------
// GATE 1 — Channel B at the PRIMITIVE.
// ---------------------------------------------------------------------------

/// **ONE HONEST OPENING OF AN OPEN COMMITMENT SHIPS `eq_rowᵀ·M` IN THE CLEAR,
/// AND `⌈m_rows/2⌉` OF THEM RECOVER `M` BIT-EXACTLY.**
///
/// Step 1 asserts the channel-B identity against an INDEPENDENTLY computed
/// `eq_rowᵀ·M` — `proof.v()` is not "a commitment to" the row combination, it
/// IS the row combination, and the verifier is handed it.
///
/// Step 2 is the attack. Each opening at a fresh GF(p²) point contributes, per
/// column `j`, the two base-field constraints `Re(v[j])` and `Im(v[j])` against
/// the `m_rows` base unknowns of that column, because `eq_row[i]·msg[i][j]` is
/// an EXTENSION scalar times a BASE unknown and therefore splits component-wise.
/// `⌈m_rows/2⌉` openings give `m_rows` constraints per column; the system is
/// square and generically invertible, and the same `m_rows × m_rows` matrix
/// serves all `m_cols` columns at once.
///
/// [M] at `n_vars = 12`, `T = 40`: `lc_split = 8`, so `m_cols = 256`,
/// `m_rows = 16`; 8 openings recover **262 144 of 262 144 bits = 100%** of the
/// committed matrix, where the denominator is `m_rows·m_cols·64` — every bit of
/// every committed field element. Nothing about this is specific to the shape:
/// it is `⌈m_rows/2⌉` openings, always.
#[test]
fn one_honest_opening_hands_over_a_row_combination_in_the_clear() {
    let n_vars = 12usize;
    let pcs = LigeroPcs { queries: T_CAST };
    let lc = lc_split(n_vars, pcs.queries);
    let (m_cols, m_rows) = (1usize << lc, 1usize << (n_vars - lc));
    assert_eq!(
        pad_len(n_vars, pcs.queries, true),
        0,
        "the cast families' `T` cannot even ASK for a pad — `pad_len` declines below \
         MIN_PCS_QUERIES ({T_SHIPPED})"
    );

    // Activation-shaped data: fp8-ish small integer codes, not uniform field
    // elements — the recovery is bit-exact either way, but the matrix should
    // look like what the prover actually commits.
    let mut st = 0x5EEDu64 | 1;
    let mut xs = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let msg: Vec<B> = (0..1usize << n_vars).map(|_| B::from(xs() % 256)).collect();

    // THE COMMITMENT EVERY ACTIVATION COLUMN GETS: `MultilinearPcs::commit`,
    // which is `pad_override = None`, which is `pad_cols = 0`.
    let (st_p, comm) = MultilinearPcs::<B>::commit(&pcs, &msg, n_vars);
    assert!(!comm.hide, "an activation column is an OPEN commitment");
    // The `k <= K` meter is armed on OPEN commitments as of
    // [`the_budget_is_enforced_on_an_open_commitment_too`], and this gate needs
    // `ceil(m_rows/2) = 8` of them. An ATTACKER's budget is not the prover's —
    // it collects what honest proofs hand it — so the harness opts out.
    st_p.exempt_from_k_rule();

    let mut rng = StdRng::seed_from_u64(7);
    let mut a: Vec<B> = Vec::new(); // (2k) × m_rows
    let mut b: Vec<B> = Vec::new(); // (2k) × m_cols
    let need = m_rows.div_ceil(2);
    for t in 0..need {
        let point: Vec<E> = (0..n_vars).map(|_| E::rand(&mut rng)).collect();
        let mut tr = Transcript::new(b"redteam-acthide");
        let (_value, proof) = pcs.open_ext(&st_p, &point, &mut tr);

        // The split is public: `lc_split` is a pure function of `(n_vars, T)`.
        let eq_row = eq_weights(&point[lc..]);
        assert_eq!(eq_row.len(), m_rows);

        if t == 0 {
            // ---- STEP 1: `v` IS the row combination, in the clear. ----
            assert_eq!(
                proof.v().len(),
                m_cols,
                "an OPEN opening ships exactly `m_cols` elements — no pad appended"
            );
            let truth: Vec<E> = (0..m_cols)
                .map(|j| {
                    (0..m_rows).fold(E::zero(), |s, i| s + eq_row[i] * lift(msg[i * m_cols + j]))
                })
                .collect();
            assert_eq!(
                proof.v(),
                &truth,
                "channel B: `open_ext` ships `eq_rowᵀ·M` verbatim. If this ever fails, the \
                 mask row has reached the open arm and the finding is dead"
            );
            assert!(
                proof.mask_parts().0.is_none(),
                "no mask row on an open commitment — `open_ext` gates it on `pad_cols > 0`"
            );
            eprintln!(
                "[M] n_vars {n_vars}, T {}: lc_split {lc} -> m_rows {m_rows} x m_cols {m_cols}; \
                 one opening = {} GF(p^2) elements = {} base constraints of the {} unknowns \
                 ({:.2}% of the column, per opening)",
                pcs.queries,
                m_cols,
                2 * m_cols,
                m_rows * m_cols,
                200.0 * m_cols as f64 / (m_rows * m_cols) as f64
            );
        }

        // ---- STEP 2: accumulate the base-field system. ----
        for part in 0..EXT_DEGREE {
            a.extend((0..m_rows).map(|i| ext_coords(&eq_row[i])[part]));
            b.extend((0..m_cols).map(|j| ext_coords(&proof.v()[j])[part]));
        }
    }

    let rec = solve(a, b, EXT_DEGREE * need, m_rows, m_cols).expect(
        "the channel-B system from ceil(m_rows/2) random points is square and invertible",
    );
    assert_eq!(rec, msg, "the committed matrix is recovered BIT-EXACTLY from honest openings");

    let bits = m_rows * m_cols * 64;
    eprintln!(
        "[M] {need} honest openings (= ceil(m_rows/2), m_rows = {m_rows}) recover {bits}/{bits} \
         bits = 100.0% of the committed matrix, where the denominator is m_rows*m_cols*64 = every \
         bit of every committed field element. CHANNEL B ALONE; the {} queried columns were not \
         read.",
        pcs.queries
    );
}

// ---------------------------------------------------------------------------
// GATE 4 — the budget, and the commitments it used to skip.
// ---------------------------------------------------------------------------

/// **THE 7th OPENING OF AN OPEN COMMITMENT IS REFUSED BY NAME.** This gate was
/// the finding and is now the fix.
///
/// As written in `docs/findings/activation-commitment-hiding.md` §3 it asserted
/// the opposite: `charge_open` returned before the counter when `pad_cols == 0`,
/// so `K_MAX_OPENINGS = 6` bound the hiding commitments and NOTHING bound the
/// open ones — and every committed ACTIVATION column in this tree is open.
/// **`[M]` an OPEN commitment served 12 openings with no refusal**, twice the
/// budget the hiding arm panics at, at a shape whose channel-B recovery
/// threshold is `⌈m_rows/2⌉ = 8`.
///
/// The early return read the budget backwards: `K` is the number of openings the
/// pad was SIZED for, and an unpadded commitment does not thereby acquire a
/// larger budget — it has none, which is worse and not exempt. The clause is
/// gone; the counter now runs on every commitment and the panic names the class.
#[test]
#[should_panic(expected = "pad 0, OPEN) WAS OPENED 7 TIMES")]
fn the_budget_is_enforced_on_an_open_commitment_too() {
    let n_vars = 12usize;
    let pcs = LigeroPcs { queries: T_CAST };
    let msg: Vec<B> = (0..1usize << n_vars).map(|i| B::from((i % 251) as u64)).collect();
    let (st_p, comm) = MultilinearPcs::<B>::commit(&pcs, &msg, n_vars);
    assert!(!comm.hide);

    let mut rng = StdRng::seed_from_u64(11);
    for _ in 0..K_MAX_OPENINGS {
        let point: Vec<E> = (0..n_vars).map(|_| E::rand(&mut rng)).collect();
        let mut tr = Transcript::new(b"redteam-acthide-metered-open");
        let _ = pcs.open_ext(&st_p, &point, &mut tr);
    }
    let point: Vec<E> = (0..n_vars).map(|_| E::rand(&mut rng)).collect();
    let mut tr = Transcript::new(b"redteam-acthide-metered-open");
    let _ = pcs.open_ext(&st_p, &point, &mut tr); // the one that has no pad to spend
}

/// The twin, so the gate above cannot pass for the wrong reason: the SAME
/// counter fires at `K_MAX_OPENINGS + 1` on a commitment that HAS a pad, and the
/// message distinguishes the two classes. `n_vars = 16` at `T = 342` is the
/// smallest shipped-parameter shape with a legal split (`lc_split`'s pad-room
/// filter).
#[test]
#[should_panic(expected = "pad 2052, HIDING) WAS OPENED 7 TIMES")]
fn the_same_budget_is_enforced_the_moment_the_pad_is_on() {
    let n_vars = 16usize;
    let pcs = LigeroPcs::shipped();
    assert_eq!(pcs.queries, T_SHIPPED);
    let pad = pad_len(n_vars, pcs.queries, true);
    assert_eq!(pad, K_MAX_OPENINGS * pcs.queries, "the fixture must get the FULL K*T pad");
    let mut rng = StdRng::seed_from_u64(13);
    let msg: Vec<B> = (0..1usize << n_vars).map(|_| B::rand(&mut rng)).collect();
    let (st_p, comm) = MultilinearPcs::<B>::commit_with_pad(&pcs, &msg, n_vars, pad);
    assert!(comm.hide);
    let point: Vec<E> = (0..n_vars).map(|_| E::rand(&mut rng)).collect();
    let mut tr = Transcript::new(b"redteam-acthide-metered");
    for _ in 0..K_MAX_OPENINGS {
        let _ = pcs.open_ext(&st_p, &point, &mut tr);
    }
    let _ = pcs.open_ext(&st_p, &point, &mut tr); // the one that leaks
}

// ---------------------------------------------------------------------------
// GATE 2 — the constraint arithmetic at the REFERENCE shape.
// ---------------------------------------------------------------------------

/// The reference configuration (`reference-configuration.md`): seq 4096,
/// d_model 2048, d_ff 8192, L = 16, 32 q-heads / 8 kv-heads, d_head 64.
const REF_NS: usize = 12; // seq 4096
const REF_NM: usize = 11; // d_model 2048
const REF_NF: usize = 13; // d_ff 8192
const REF_ND: usize = 6; // d_head 64

/// One committed-activation site: the column's `n_vars`, its `T`, and how many
/// times ONE honest proof opens that one commitment.
struct Site {
    name: &'static str,
    n_vars: usize,
    t: usize,
    k: usize,
    /// `file:line` for the opening count.
    ev: &'static str,
}

/// The census, CORRECTED against the code. Seven of the nine rows the spike
/// brief carried were wrong; the corrections are named in each `ev` string and
/// summarised in [`the_constraint_count_per_commitment_at_the_reference_shape`].
fn sites() -> Vec<Site> {
    // The wide-exp cover is DERIVED, not asserted: `causal_blocks` is the
    // production cover and the brief's "n_vars 17 / sm 12" was the §8.11
    // MEASUREMENT shape, not the reference one.
    let blocks = crate::resident::attn::sound::causal_blocks(REF_NS, REF_ND);
    let mut v = vec![
        // ---- committed cast, `T = 40` (`committed_cast_lean.rs:187`,
        // `pub const QUERIES: usize = 40`). k = 2 and NOT 4: the only two shared
        // points are the lookup's `lk_lo` and the zero-check's `zlo`.
        Site {
            name: "cast attn.x2 / layer.x3 / mlp.out (bf16), data col",
            n_vars: REF_NS + REF_NM,
            t: T_CAST,
            k: 2,
            ev: "src/committed_cast_lean.rs:289 (lk_lo), :342 (zlo)",
        },
        Site {
            name: "cast attn.x2, col L_W (+rho) / L_A (+out-claim)",
            n_vars: REF_NS + REF_NM,
            t: T_CAST,
            k: 3,
            ev: "src/committed_cast_lean.rs:289, :342, :362 (rho) / :356 (a_at)",
        },
        Site {
            name: "cast attn.q_roped / k_roped / v_pre, data col",
            n_vars: REF_NS + REF_ND,
            t: T_CAST,
            k: 2,
            ev: "src/committed_cast_lean.rs:289, :342",
        },
        Site {
            name: "cast attn.n1_wide, data col",
            n_vars: REF_NS + REF_NM,
            t: T_CAST,
            k: 2,
            ev: "src/committed_cast_lean.rs:289, :342",
        },
        // `mlp.h` is a REVEAL by default (`resident/reduce.rs:478-489` census,
        // "refused by VARIANT"); committed only under `ZKML_COMMITTED_MLP_H=1`.
        Site {
            name: "cast mlp.h, data col (opt-in, ZKML_COMMITTED_MLP_H)",
            n_vars: REF_NS + REF_NF,
            t: T_CAST,
            k: 2,
            ev: "src/resident/mlp/sound.rs:1873 -> committed_cast_lean.rs:289, :342",
        },
        // ---- committed requant, `T = 342`. n_vars 23 (model domain), NOT 22.
        Site {
            name: "requant column (model domain)",
            n_vars: REF_NS + REF_NM,
            t: T_SHIPPED,
            k: 3,
            ev: "src/committed_requant.rs:138 (lk), :145 (tau), :157 (zc); \
                 shape src/resident/attn/sound.rs:614-617",
        },
        Site {
            name: "requant q_col / z_col (model domain)",
            n_vars: REF_NS + REF_NM,
            t: T_SHIPPED,
            k: 4,
            ev: "src/committed_requant.rs:138, :145, :157, :160 (q_at) / :166 (z_at)",
        },
        Site {
            name: "requant column (head domain, the F1 lever)",
            n_vars: REF_NS + REF_ND,
            t: T_SHIPPED,
            k: 3,
            ev: "src/committed_requant.rs:138, :145, :157; shape src/resident/attn/sound.rs:607-610",
        },
        // ---- the two non-attention anchors.
        Site {
            name: "SiLU / MLP lookup anchor",
            n_vars: REF_NS + REF_NF,
            t: T_SHIPPED,
            k: 2,
            ev: "src/resident/mlp/sound.rs:1749 (silu_claim.point), :1764 (pt_b)",
        },
        Site {
            name: "row-scale mantissa column",
            n_vars: REF_NS + 6,
            t: T_SHIPPED,
            k: 1,
            ev: "src/resident/model/sound.rs:1607-1609 (one open_ext after batch_claims)",
        },
    ];
    // ---- committed wide-exp: per CAUSAL BLOCK, and the cover is the code's.
    for &(nrv, ncv, _lo) in &blocks {
        v.push(Site {
            name: "wexp col_comms C_E",
            n_vars: nrv + ncv,
            t: T_SHIPPED,
            k: 5,
            ev: "src/committed_wide_exp.rs:293, :315 (x2, D1_OPENS), :345, :352",
        });
        v.push(Site {
            name: "wexp col_comms C_ZM / C_ATT / C_LO / C_HI / C_MM",
            n_vars: nrv + ncv,
            t: T_SHIPPED,
            k: 3,
            ev: "src/committed_wide_exp.rs:293, :315|:345|:357",
        });
        v.push(Site {
            name: "wexp col_comms C_T0 / C_HINV",
            n_vars: nrv + ncv,
            t: T_SHIPPED,
            k: 2,
            ev: "src/committed_wide_exp.rs:293, :345 only",
        });
        v.push(Site {
            name: "wexp sm_comms SM_LO / SM_HI  (the s_max limbs)",
            n_vars: nrv,
            t: T_SHIPPED,
            k: 2,
            ev: "src/committed_wide_exp.rs:299, :366",
        });
        v.push(Site {
            name: "wexp sm_comms SM_T0",
            n_vars: nrv,
            t: T_SHIPPED,
            k: 1,
            ev: "src/committed_wide_exp.rs:299 only",
        });
    }
    v
}

/// **HOW MUCH OF ONE COMMITTED ACTIVATION COLUMN DOES ONE HONEST PROOF
/// DETERMINE?** Pure arithmetic over `lc_split` — no proving, no fixture.
///
/// Per opening a commitment hands over
///
/// * **channel B**: `m_cols` GF(p²) elements = `2·m_cols` base constraints,
///   which is `2` constraints against each column's `m_rows` unknowns; and
/// * **channel C**: `T` queried codeword columns × `m_rows` rows = `T·m_rows`
///   base constraints.
///
/// so one opening is `2·m_cols + T·m_rows` constraints against the
/// `m_rows·m_cols` unknowns, and `k` openings in one proof multiply it. The
/// ratio `k·(2·m_cols + T·m_rows) / (m_rows·m_cols)` is a COUNTING bound — it is
/// necessary for determination, not sufficient, because the channel-C rows mix
/// all `m_cols` unknowns of a row. The channel-B half IS constructive, and
/// [`one_honest_opening_hands_over_a_row_combination_in_the_clear`] executes it;
/// its own fraction is `min(1, 2k/m_rows)` of each column.
///
/// # [M] The finding, at the reference shape
///
/// **The only OVER-DETERMINED sites are the committed wide-exp's `s_max` limb
/// columns** (`sm_comms`), and they are over-determined by CHANNEL B ALONE:
/// `m_rows` is 2 or 4 there, `⌈m_rows/2⌉ ≤ 2 ≤ k`, so one honest proof recovers
/// `SM_LO` and `SM_HI` BIT-EXACTLY at every block of the causal cover. Every
/// other committed activation column leaks a strict fraction — 0.39% (`mlp.h`)
/// to 31.25% (`wexp C_E` at the smallest block) of its rows per proof.
///
/// That is the honest shape of the leak for ACTIVATIONS specifically: unlike a
/// weight column, an activation column is committed ONCE (a second proof is a
/// different prompt and therefore a different matrix), so the attacker's budget
/// is exactly `k`, not `k` × the number of proofs collected.
#[test]
fn the_constraint_count_per_commitment_at_the_reference_shape() {
    let mut over = Vec::new();
    let mut b_full = Vec::new();
    eprintln!(
        "[M] reference shape: seq 4096 / d_model 2048 / d_ff 8192 / d_head 64 / L=16, \
         32 q-heads / 8 kv. Denominator of `ratio` is m_rows*m_cols (the column's own \
         base-field unknowns); denominator of `B-frac` is m_rows (the column's rows)."
    );
    eprintln!(
        "{:<52} {:>3} {:>4} {:>2} {:>6} {:>6} {:>10} {:>8} {:>8}",
        "site", "n", "T", "k", "m_rows", "m_cols", "cons/open", "ratio", "B-frac"
    );
    for s in sites() {
        let lc = lc_split(s.n_vars, s.t);
        let (m_cols, m_rows) = (1usize << lc, 1usize << (s.n_vars - lc));
        let per = EXT_DEGREE * m_cols + s.t * m_rows;
        let ratio = (s.k * per) as f64 / (m_rows * m_cols) as f64;
        let bfrac = (EXT_DEGREE as f64 * s.k as f64 / m_rows as f64).min(1.0);
        eprintln!(
            "{:<52} {:>3} {:>4} {:>2} {:>6} {:>6} {:>10} {:>8.4} {:>7.2}%   [{}]",
            s.name,
            s.n_vars,
            s.t,
            s.k,
            m_rows,
            m_cols,
            per,
            ratio,
            100.0 * bfrac,
            s.ev
        );
        if ratio >= 1.0 {
            over.push((s.name, s.n_vars, ratio));
        }
        if bfrac >= 1.0 {
            b_full.push((s.name, s.n_vars, m_rows, s.k));
        }
        // The two channels, separately, so a change to either is visible.
        assert!(m_rows * m_cols == 1usize << s.n_vars);
    }

    // ---- THE ASSERTIONS ----------------------------------------------------
    // 1. Over-determination (the counting bound) happens ONLY on `sm_comms`.
    assert!(
        over.iter().all(|(n, _, _)| n.starts_with("wexp sm_comms")),
        "a NEW site became over-determined from one honest proof: {over:?}"
    );
    assert_eq!(over.len(), 8, "4 causal blocks x {{SM_LO/SM_HI, SM_T0}} = 8 over-determined rows");
    // 2. Channel B ALONE closes `SM_LO`/`SM_HI` at every block — `m_rows <= 2k`.
    let smlohi = b_full.iter().filter(|(n, _, _, _)| n.contains("SM_LO")).count();
    assert_eq!(
        smlohi, 4,
        "the s_max limb columns must be FULLY determined by channel B at all 4 causal blocks"
    );
    assert!(
        b_full.iter().all(|(n, _, _, _)| n.starts_with("wexp sm_comms")),
        "only the s_max columns are fully recovered by channel B from one proof: {b_full:?}"
    );
    // 3. …and every LARGE site is NOT — the leak there is a fraction, and the
    //    largest of those fractions is `wexp C_E` at the smallest causal block.
    let big: Vec<_> = sites()
        .into_iter()
        .filter(|s| s.n_vars >= 18)
        .map(|s| {
            let m_rows = 1usize << (s.n_vars - lc_split(s.n_vars, s.t));
            (s.name, 2.0 * s.k as f64 / m_rows as f64)
        })
        .collect();
    let worst = big.iter().cloned().fold(("", 0.0f64), |a, b| if b.1 > a.1 { b } else { a });
    assert!(worst.1 < 1.0, "a >= 2^18 column is fully determined by channel B: {worst:?}");
    assert_eq!(worst.0, "wexp col_comms C_E");
    assert!(
        (worst.1 - 0.3125).abs() < 1e-9,
        "[M] the worst large-column channel-B fraction is 10/32 = 31.25% (wexp C_E at the \
         (9,9) block); got {}",
        worst.1
    );
    eprintln!(
        "[M] OVER-DETERMINED from ONE honest proof: {} of {} census rows, ALL of them the \
         wide-exp `s_max` limb columns (m_rows 2 or 4, so ceil(m_rows/2) <= k). Worst LARGE \
         column: `{}` at {:.2}% of its rows per proof.",
        over.len(),
        sites().len(),
        worst.0,
        100.0 * worst.1
    );
}

// ---------------------------------------------------------------------------
// GATE 5 — the price of turning the pad on.
// ---------------------------------------------------------------------------

/// `LIGERO_HIDING_STATUS.md:716-720` — the MEASURED mask row, per ONE opening of
/// ONE commitment, bytes as the codec writes them, `T = 342`, release, min of 3,
/// with the pad's own `16·pad` taken out so the delta is the mask alone
/// (`LIGERO_HIDING_STATUS.md:722-726`). `(n_vars, open opening B, mask B)`.
const MASK_ROW_MEASURED: [(usize, u64, u64); 3] =
    [(17, 260_151, 90_210), (22, 984_238, 109_241), (28, 7_139_100, 145_481)];

/// `DISCHARGE_FLOOR.md:228` — *"Take 55 ns/column-element for any column of
/// `2^14`–`2^24`."* Denominator: prover COMMIT time per element of one committed
/// column; `T` is irrelevant (`DISCHARGE_FLOOR.md:238`, "commit does not query").
const COMMIT_NS_PER_ELEM: f64 = 55.0;

/// Structural bytes of ONE opening, the formula `src/hash_pcs.rs:3950` uses:
/// `16·(m_cols + pad)` for `v` + `T·(8·m_rows + 32·depth)` for the queried
/// columns and their Merkle paths. Undeduplicated — the wire shares path nodes,
/// so the measured delta is 0.57–0.68× this (`LIGERO_HIDING_STATUS.md:716-720`).
fn opening_bytes(n_vars: usize, t: usize, pad: usize) -> u64 {
    let lc = lc_split(n_vars, t);
    let (m_cols, m_rows) = (1usize << lc, 1usize << (n_vars - lc));
    let depth = (2 * m_cols).trailing_zeros() as usize;
    (8 * EXT_DEGREE * (m_cols + pad) + t * (8 * m_rows + 32 * depth)) as u64
}

/// **WHAT IT COSTS TO CLOSE THE CHANNEL, PER SITE — and the two sites where the
/// pad is not for sale at any price.**
///
/// Turning hiding on adds `m_rows · pad_len(n_vars, T)` committed elements, with
/// `pad_len = min(K·T, m_cols/2)`; it is `m_rows·pad` because the pad is `pad`
/// extra COLUMNS on every row. Priced at 55 ns/element of commit
/// (`DISCHARGE_FLOOR.md:228`), plus the mask row's per-opening bytes.
///
/// # [M] The two refusals
///
/// 1. **The committed-cast family cannot buy the pad at all.** It runs at
///    `T = 40` (`committed_cast_lean.rs:187`) and `pad_len` returns 0 outright
///    below `MIN_PCS_QUERIES = 342` (`zkml-reduction/src/hash_pcs.rs:187`). Its
///    bill is therefore not "a pad": it is moving `T` from 40 to 342 FIRST,
///    which this gate measures at **3.22×** (k=2) or **2.97×** (k=3) the opening's structural
///    bytes at `attn.x2` (k=3: 576 256 → 1 711 200 B; k=2: 445 184 → 1 432 640 B) before a single byte of mask row.
/// 2. **The wide-exp `s_max` columns cannot hide AT THEIR OWN WIDTH — so they
///    are no longer committed at it.** `n_vars` is 9–11 there, `lc_split` has no
///    legal split below 13 at `T = 342`, so the `m_cols/2` cap truncates the pad
///    to 128–256 against the `K·T = 2052` the promise needs and
///    `hiding_is_a_promise_here` REFUSES. Those are exactly the columns
///    [`the_constraint_count_per_commitment_at_the_reference_shape`] finds fully
///    recovered from one honest proof. **FIXED 2026-09-17**:
///    `committed_wide_exp::sm_n_vars` zero-extends them to 13 under a private
///    profile and the pad is then legal —
///    [`the_smax_width_fix_is_legal_and_priced_at_the_reference_shape`] prices
///    it, [`the_smax_limbs_fall_to_one_honest_proof_and_the_width_fix_stops_it`]
///    flips the attack. The rows below are still the NATURAL width, which is
///    what the census is about.
#[test]
fn the_price_of_turning_the_pad_on_at_the_reference_shape() {
    use zkml_reduction::hash_pcs::{hiding_is_a_promise_here, hiding_pad_len};

    eprintln!(
        "[M] price of hiding, per SITE at the reference shape. `extra` = m_rows*pad committed \
         elements (pad = min(K*T, m_cols/2)); `pad%` denominator is m_cols; commit at {} ns/elem \
         (DISCHARGE_FLOOR.md:228).",
        COMMIT_NS_PER_ELEM
    );
    eprintln!(
        "{:<52} {:>3} {:>4} {:>6} {:>6} {:>7} {:>12} {:>9} {:>9} {:>7}",
        "site", "n", "T", "m_rows", "pad", "pad%", "extra elems", "commit s", "mask B", "promise"
    );
    let (mut cast_refused, mut sm_refused, mut priced) = (0usize, 0usize, 0usize);
    for s in sites() {
        let lc = lc_split(s.n_vars, s.t);
        let (m_cols, m_rows) = (1usize << lc, 1usize << (s.n_vars - lc));
        let pad = pad_len(s.n_vars, s.t, true);
        let would = hiding_pad_len(s.n_vars, s.t); // what the shape WOULD give
        let extra = m_rows * pad;
        let promise = hiding_is_a_promise_here(s.n_vars, s.t, true);
        let depth = (2 * m_cols).trailing_zeros() as usize;
        let mask = 32 + s.t * (16 + 32 * depth);
        eprintln!(
            "{:<52} {:>3} {:>4} {:>6} {:>6} {:>6.2}% {:>12} {:>9.3} {:>9} {:>7}",
            s.name,
            s.n_vars,
            s.t,
            m_rows,
            pad,
            100.0 * pad as f64 / m_cols as f64,
            extra,
            extra as f64 * COMMIT_NS_PER_ELEM * 1e-9,
            mask,
            promise
        );
        if s.t == T_CAST {
            assert_eq!(pad, 0, "`pad_len` must decline below MIN_PCS_QUERIES");
            assert!(!promise, "a T=40 commitment cannot keep a hiding promise");
            cast_refused += 1;
        } else if !promise {
            assert!(
                would < K_MAX_OPENINGS * s.t,
                "a T=342 site refused for a reason OTHER than the truncated pad: {}",
                s.name
            );
            sm_refused += 1;
        } else {
            assert_eq!(pad, K_MAX_OPENINGS * s.t, "a kept promise is the FULL K*T pad");
            priced += 1;
        }
    }
    assert_eq!(cast_refused, 5, "the five committed-cast rows are all at T = 40");
    assert_eq!(
        sm_refused, 8,
        "the 8 `sm_comms` rows (4 causal blocks x 2 column kinds) are the T=342 sites too \
         SMALL to hide AT THEIR NATURAL WIDTH — and they are the same 8 rows that are \
         over-determined. `sm_n_vars` is what buys the width; see \
         `the_smax_width_fix_is_legal_and_priced_at_the_reference_shape`"
    );
    assert!(priced > 0);

    // ---- (a) the cast family's REAL bill: T = 40 -> 342, before any mask. ---
    let n = REF_NS + REF_NM;
    let at40 = opening_bytes(n, T_CAST, 0);
    let at342 = opening_bytes(n, T_SHIPPED, pad_len(n, T_SHIPPED, true));
    let ratio = at342 as f64 / at40 as f64;
    eprintln!(
        "[M] `attn.x2` (n_vars {n}) opening, STRUCTURAL bytes: T=40 open {at40} B -> T=342 padded \
         {at342} B = {ratio:.2}x, BEFORE the mask row. Denominator: one opening of one \
         commitment, undeduplicated (src/hash_pcs.rs:3950)."
    );
    // [D] n = 23. T=40: lc 14, m_cols 16384, m_rows 512, depth 15. T=342: lc 15,
    // m_cols 32768, m_rows 256, depth 16, pad 6*342 = 2052. Only the
    // 8*EXT_DEGREE*(m_cols+pad) term scales with the element size; the
    // T*(8*m_rows+32*depth) term does not: 40*4576 = 183 040, 342*2560 = 875 520.
    // k=2: 16*16384 + 183 040 = 445 184; 16*34820 + 875 520 = 1 432 640 (3.218x).
    // k=3: 24*16384 + 183 040 = 576 256; 24*34820 + 875 520 = 1 711 200 (2.970x).
    let (want40, want342) = if EXT_DEGREE == 3 {
        (576_256u64, 1_711_200u64)
    } else {
        (445_184u64, 1_432_640u64)
    };
    assert_eq!((at40, at342), (want40, want342), "[D] derived opening bytes");
    let want_ratio = want342 as f64 / want40 as f64;
    assert!(
        (ratio - want_ratio).abs() < 1e-9,
        "[D] hiding prerequisite is {want_ratio:.4}x the opening bytes; got {ratio}"
    );

    // ---- (b) the MEASURED mask row, quoted with its denominator. -----------
    let mut structural_pct = Vec::new();
    for (nv, open_b, mask_b) in MASK_ROW_MEASURED {
        let lc = lc_split(nv, T_SHIPPED);
        let depth = (2usize << lc).trailing_zeros() as usize;
        let mask = (32 + T_SHIPPED * (16 + 32 * depth)) as u64;
        // The STRUCTURAL denominator `src/hash_pcs.rs:3950` uses is the PADDED
        // opening — `16·(m_cols + pad) + T·(8·m_rows + 32·depth)` — not the open
        // one, which is why its percentage is not the measured one's.
        let struct_open = opening_bytes(nv, T_SHIPPED, pad_len(nv, T_SHIPPED, true));
        structural_pct.push(100.0 * mask as f64 / struct_open as f64);
        eprintln!(
            "[M] LIGERO_HIDING_STATUS.md:716-720 — n_vars {nv}: mask row +{mask_b} B on a \
             {open_b} B open opening (WIRE) = +{:.1}%. Structural: +{mask} B on {struct_open} B \
             = +{:.1}%; measured/structural = {:.2}x. Denominator both sides: ONE opening of ONE \
             commitment.",
            100.0 * mask_b as f64 / open_b as f64,
            structural_pct[structural_pct.len() - 1],
            mask_b as f64 / mask as f64
        );
    }
    let pct = |i: usize| {
        100.0 * MASK_ROW_MEASURED[i].2 as f64 / MASK_ROW_MEASURED[i].1 as f64
    };
    assert!((pct(0) - 34.7).abs() < 0.1, "n_vars 17 mask row is +34.7% of the opening");
    assert!((pct(2) - 2.0).abs() < 0.1, "n_vars 28 mask row is +2.0% of the opening");
    // The "+2.9% .. 44% per opening" range, re-derived so it cannot drift.
    // [D] k=3: 158720/442848 and 213440/9350304 (mask row 16 B per query kept).
    let (hi, lo) = if EXT_DEGREE == 3 { (35.8, 2.3) } else { (44.0, 2.9) };
    assert!(
        (structural_pct[0] - hi).abs() < 0.1 && (structural_pct[2] - lo).abs() < 0.1,
        "the structural per-opening range is +{lo}% .. +{hi}%; got {structural_pct:?}"
    );
    eprintln!(
        "[M] the mask row's MEASURED per-opening range is +{:.1}% .. +{:.1}% of the OPEN opening \
         on the wire (n_vars 28 .. 17). The often-quoted \"+2.9% .. 44% per opening\" is the \
         STRUCTURAL prediction `32 + T*(16 + 32*log2 n_enc)` over the PADDED opening, printed by \
         `hash_pcs::tests::channel_b_proofs_to_extraction_at_the_deployed_shapes` \
         (src/hash_pcs.rs:3950-3956) — re-derived here as +{:.1}% .. +{:.1}%. IT LIVES IN NO .md; \
         the wire deduplicates the Merkle path nodes, so the measured mask is 0.57-0.68x the \
         structural one.",
        pct(2),
        pct(0),
        structural_pct[2],
        structural_pct[0]
    );
}

// ---------------------------------------------------------------------------
// GATE 3 — the end-to-end version, at the gate fixture.
// ---------------------------------------------------------------------------

/// [`crate::activation_leak`]'s `prompt_dims`, replicated: S = 64, d_model = 128,
/// d_ff = 256, d_head = 64, L = 1, vocab = 128. Copied rather than called
/// because `activation_leak` is a PRIVATE module (`src/lib.rs:132`) and its
/// fixture helpers are private `fn`s inside its own `mod tests`, so no sibling
/// module can reach them. Everything below uses only `pub(crate)` API.
fn prompt_dims() -> crate::resident::model::faithful_inference::InferenceDims {
    crate::resident::model::faithful_inference::InferenceDims {
        n_layers: 1,
        n_s_vars: 6,
        n_model_vars: 7,
        n_ff_vars: 8,
        n_dim_vars: 6,
        n_q_heads: 2,
        n_kv_heads: 1,
        n_vocab_vars: 7,
    }
}

/// [`crate::activation_leak`]'s `prompt_fx`, replicated (same seeds, so the same
/// fixture): a pseudo-random embedding table over the whole vocabulary on the
/// `2^-5` grid, and a prompt drawn from it.
fn prompt_fx(seed: u64) -> crate::resident::model::sound::tests::SoundFxInputs {
    use crate::fp8::Fp8;
    let mut fx = crate::resident::model::sound::tests::sound_fx_inputs_at(prompt_dims())
        .with_random_weights(0xA57E_C0DE);
    let (s, dm, vocab) = (fx.dims.s(), fx.dims.dm(), fx.dims.vocab());
    let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut nxt = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let ulp = f64::exp2(-5.0);
    let e: Vec<Fp8> = (0..dm * vocab).map(|_| Fp8::quantize((nxt() % 16) as f64 * ulp)).collect();
    let ids: Vec<usize> = (0..s).map(|_| (nxt() % vocab as u64) as usize).collect();
    let ef: Vec<B> = e.iter().map(|q| q.to_field::<B>()).collect();
    fx.x0 = (0..s)
        .flat_map(|i| (0..dm).map(move |k| (i, k)))
        .map(|(i, k)| ef[k * vocab + ids[i]])
        .collect();
    fx.x0_frac = crate::scale::leaf_frac(&ef).expect("fp8 leaf").get();
    fx.w_embed = e;
    fx.token_ids = ids;
    fx
}

/// [`crate::activation_leak`]'s `prove_private`, replicated: `row_scale_bits`
/// derived by the forward and the hiding policy STATED rather than read off the
/// environment (this suite runs in parallel).
fn prove_private(
    fx: &crate::resident::model::sound::tests::SoundFxInputs,
    hide: (bool, bool),
) -> crate::resident::model::sound::ModelSoundOutcome {
    prove_private_acts(fx, hide, false)
}

/// [`prove_private`] with `HidingPolicy::ACTIVATIONS` stated too.
fn prove_private_acts(
    fx: &crate::resident::model::sound::tests::SoundFxInputs,
    hide: (bool, bool),
    acts: bool,
) -> crate::resident::model::sound::ModelSoundOutcome {
    use zkml_verifier::sound_inference::HidingPolicy;
    let weights = fx.weights();
    let mlp_rf = vec![fx.mlp_rf().to_vec(); fx.dims.n_layers];
    let seq = crate::resident::model::sound::SeqInput {
        x0: &fx.x0,
        weights: &weights,
        final_rf: fx.head_rf(),
        attn_r: &fx.attn_r,
        mlp_rf: &mlp_rf,
        ids: &fx.token_ids,
        prompt_len: fx.prompt_len,
        row_scale_bits: Some(crate::scale::ROW_SCALE_TARGET_BITS),
        eos_ids: &[],
        generate: None,
    };
    let (mut outs, committed) = crate::resident::model::sound::prove_model_sound_batch_spill(
        &fx.pcs,
        &[seq],
        fx.x0_frac,
        fx.field_weights(),
        fx.w_embed.iter().map(|q| q.to_field::<B>()).collect(),
        fx.w_unemb.iter().map(|q| q.to_field::<B>()).collect(),
        &fx.rope_cfg,
        fx.dims,
        fx.label,
        false,
        false,
        None,
        HidingPolicy::new(hide.0, hide.1).with_activations(acts),
    );
    let mut out = outs.pop().expect("one sequence in, one outcome out");
    out.committed = committed;
    assert!(out.verified, "the fixture must produce an HONEST, VERIFYING proof");
    out
}

/// **THE `attn.x2` COMMITTED CAST, FROM A REAL `private-prompt` PROOF.**
///
/// Proves the gate fixture, walks
/// `ModelSoundOutcome.proof.layers[0].attn.x2_cast.committed.lean`, and reads
/// every `LigeroProofExt` it contains. What the proof DOES expose, and it is
/// enough for the whole constraint count:
///
/// * `col_comms: Vec<LigeroCommitment>` — with `hide` per commitment, so the
///   "every activation column is OPEN" claim is asserted against a real proof
///   and not against the commit path;
/// * every opening's SHAPE — `v().len() = m_cols + pad` and
///   `cols()[q].1.len() = m_rows`, so `n_vars` is recovered exactly
///   (`pad = 0` here, `T = 40 < MIN_PCS_QUERIES`);
/// * `cols().len() = T` and `cols()[q].0` — the queried column INDICES, which is
///   the channel-C surface, in the clear;
/// * `mask_parts()`, asserted `(None, [])` on every opening.
///
/// # What it CANNOT do, precisely
///
/// **The recovery of [`one_honest_opening_hands_over_a_row_combination_in_the_clear`]
/// cannot be run end to end from the proof alone, because the OPENING POINTS are
/// not in it.** `LeanCastProof` has no point field: `open_lk_proof[c]`'s point is
/// `pt_b[..n_vars]`, the lookup's squeezed reduced point
/// (`src/committed_cast_lean.rs:283`); `open_zc_proof[c]`'s is the zero-check's
/// sum-check challenges (`:332-336`); `w_at_proof`'s is
/// `cast::post_reveal_point(transcript, n_vars)` (`:361-362`); `a_at_proof[j]`'s
/// comes from the PARENT reduction's claim (`:352-357`). All four are
/// transcript-derived, so a real attacker replays the verifier's transcript —
/// which it can, being the verifier — but a unit test cannot without
/// re-implementing the whole `verify_committed_cast` FS schedule. The one
/// exception is `exc_proof[i]`, whose point is `index_point(exceptions[i])`
/// (`:203-209`) and IS in the proof — but the bf16 arm has no exceptions
/// (`:205-207`), so there are none here.
///
/// So this gate reports the CONSTRAINT COUNT with the MEASURED opening count,
/// and [`one_honest_opening_hands_over_a_row_combination_in_the_clear`] is what
/// shows the count is achievable.
#[test]
fn attn_x2_is_recovered_from_one_honest_proof_at_the_gate_fixture() {
    use zkml_verifier::profile::Profile;
    let _p = zkml_reduction::privacy_profile::ProfileOverride::on(Profile::PrivatePrompt);
    // The SIZE gate only — the fixture's largest site is below
    // `COMMITTED_CAST_MIN_VARS`; the VERSION still comes from the profile.
    let _c = zkml_reduction::cast::CommittedCastOverride::size_gate(4);

    let fx = prompt_fx(23);
    let dims = fx.dims;
    let out = prove_private(&fx, Profile::PrivatePrompt.hiding());
    let lp = &out.proof.layers[dims.n_layers - 1];
    let lean = &lp
        .attn
        .x2_cast
        .committed
        .as_ref()
        .expect("`attn.x2` must take the COMMITTED discharge under `private-prompt`")
        .lean;

    // ---- 1. every committed activation column is an OPEN commitment. -------
    assert!(
        lean.col_comms.iter().all(|c| !c.hide),
        "a committed-cast column reported `hide` — the finding is dead and this gate should go"
    );

    // ---- 2. the openings, and the shape they reveal. -----------------------
    let all: Vec<&crate::hash_pcs::LigeroProofExt> = lean
        .exc_proof
        .iter()
        .flatten()
        .chain(&lean.open_lk_proof)
        .chain(&lean.open_zc_proof)
        .chain(&lean.a_at_proof)
        .chain(std::iter::once(&lean.w_at_proof))
        .collect();
    assert!(!all.is_empty());
    let (m_cols, m_rows) = (all[0].v().len(), all[0].cols()[0].1.len());
    let n_vars = m_cols.trailing_zeros() as usize + m_rows.trailing_zeros() as usize;
    for p in &all {
        assert_eq!(p.v().len(), m_cols, "every opening of this family is the same shape");
        assert_eq!(p.cols().len(), LIVE_T_CAST, "the committed cast's T (committed_cast_lean.rs:187)");
        assert!(p.cols().iter().all(|(_, c, _)| c.len() == m_rows));
        assert_eq!(
            p.mask_parts(),
            (None, &Vec::new()),
            "NO MASK ROW on an open commitment — `open_ext` gates it on `pad_cols > 0`"
        );
    }
    assert_eq!(
        n_vars,
        dims.n_s_vars + dims.n_model_vars,
        "`attn.x2` is S x d_model, so n_vars = n_s_vars + n_model_vars"
    );
    assert_eq!(m_cols, 1usize << lc_split(n_vars, LIVE_T_CAST), "the shape IS `lc_split`'s");

    // ---- 3. the per-column opening count, MEASURED. ------------------------
    let n_cols = lean.col_comms.len();
    let mut k_of_col = vec![0usize; n_cols];
    for c in 0..n_cols {
        k_of_col[c] += (c < lean.open_lk_proof.len()) as usize;
        k_of_col[c] += (c < lean.open_zc_proof.len()) as usize;
    }
    // `L_W` is column 0 and `L_A` column 1 (`committed_cast_lean.rs` layout);
    // the `w_at` open charges 0 and every `a_at` charges 1.
    k_of_col[0] += 1;
    k_of_col[1] += lean.a_at_proof.len();
    for c in 0..3 {
        k_of_col[c] += lean.exc_proof.len();
    }
    let total: usize = k_of_col.iter().sum();
    assert_eq!(
        total,
        all.len(),
        "the per-column attribution must account for every opening in the proof"
    );
    assert!(lean.exceptions.is_empty(), "the bf16 arm has no fp8 saturation exceptions");

    let per = EXT_DEGREE * m_cols + LIVE_T_CAST * m_rows;
    let unk = m_rows * m_cols;
    eprintln!(
        "[M] gate fixture (S 64, d_model 128, L 1), `attn.x2` committed cast: n_vars {n_vars}, \
         lc_split {} -> m_rows {m_rows} x m_cols {m_cols}; {} committed columns, {} Ligero \
         openings in ONE honest proof, T = {LIVE_T_CAST}. One opening = {per} base constraints of \
         {unk} unknowns.",
        lc_split(n_vars, LIVE_T_CAST),
        n_cols,
        all.len()
    );
    for (c, &k) in k_of_col.iter().enumerate() {
        eprintln!(
            "[M]   col {c:2}: k = {k}  ratio = {:.4} (denominator m_rows*m_cols = {unk})  \
             channel-B alone = {:.2}% of the column's {m_rows} rows",
            k as f64 * per as f64 / unk as f64,
            100.0 * (2.0 * k as f64 / m_rows as f64).min(1.0)
        );
    }
    let kmax = *k_of_col.iter().max().unwrap();
    assert_eq!(kmax, 3, "the most-opened column is L_W (lk + zc + rho) at k = 3");
    assert!(
        k_of_col.iter().filter(|&&k| k == 2).count() >= n_cols - 2,
        "every column but L_W and L_A is opened exactly twice: lk_lo and zlo"
    );
    eprintln!(
        "[M] the channel-B recovery threshold for this column is ceil(m_rows/2) = {} openings; \
         the most-opened column gets {kmax}. So ONE honest proof determines {:.1}% of \
         `attn.x2`'s rows and NOT the whole column — at THIS fixture. The gap is {} openings.",
        m_rows.div_ceil(2),
        100.0 * (2.0 * kmax as f64 / m_rows as f64).min(1.0),
        m_rows.div_ceil(2).saturating_sub(kmax)
    );
}

// ---------------------------------------------------------------------------
// GATE 7 — THE `s_max` LIMBS, AND THE WIDTH FIX, AGAINST A REAL PROOF.
// ---------------------------------------------------------------------------

/// Channel B at a STATED shape and hiding class: commit an activation-shaped
/// column at `n_vars`, open it `k` times at fresh points, assemble the base
/// system from `v` alone and report whether it recovers the message BIT-EXACTLY.
///
/// This is [`one_honest_opening_hands_over_a_row_combination_in_the_clear`]'s
/// body, parameterised, so that the shapes a REAL proof is measured at can be
/// attacked rather than merely counted.
fn channel_b_recovers(n_vars: usize, queries: usize, k: usize, hide: bool) -> bool {
    let pcs = LigeroPcs { queries };
    let lc = lc_split(n_vars, queries);
    let (m_cols, m_rows) = (1usize << lc, 1usize << (n_vars - lc));
    let mut s = 0x5EEDu64 | 1;
    let mut xs = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let msg: Vec<B> = (0..1usize << n_vars).map(|_| B::from(xs() % 256)).collect();
    let (st_p, comm) = MultilinearPcs::<B>::commit_with_pad(
        &pcs,
        &msg,
        n_vars,
        pad_len(n_vars, queries, hide),
    );
    assert_eq!(comm.hide, hide, "the commitment must be of the class asked for");
    // The `k <= K_MAX_OPENINGS` meter is armed on OPEN commitments as of this
    // branch, and an attacker's budget is not the prover's.
    st_p.exempt_from_k_rule();

    let mut rng = StdRng::seed_from_u64(11);
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for _ in 0..k {
        let point: Vec<E> = (0..n_vars).map(|_| E::rand(&mut rng)).collect();
        let mut tr = Transcript::new(b"redteam-acthide-smax");
        let (_v, proof) = pcs.open_ext(&st_p, &point, &mut tr);
        assert_eq!(
            proof.mask_parts().0.is_some(),
            hide,
            "the mask row is present exactly on a hiding opening"
        );
        let eq_row = eq_weights(&point[lc..]);
        for part in 0..EXT_DEGREE {
            a.extend((0..m_rows).map(|i| ext_coords(&eq_row[i])[part]));
            b.extend((0..m_cols).map(|j| ext_coords(&proof.v()[j])[part]));
        }
    }
    solve(a, b, EXT_DEGREE * k, m_rows, m_cols).is_some_and(|rec| rec == msg)
}

/// **THE `s_max` LIMB COLUMNS FALL TO ONE HONEST PROOF — AND THE ZERO-EXTENSION
/// PLUS THE MASK ROW STOP IT.** The attack of
/// [`one_honest_opening_hands_over_a_row_combination_in_the_clear`], run at the
/// shapes a REAL `ModelSoundProof` uses, on the one family
/// [`the_constraint_count_per_commitment_at_the_reference_shape`] found
/// over-determined.
///
/// Both arms are the SAME fixture under the SAME profile — `private-weights`,
/// so the committed wide-exp arm engages in both — and differ only in the
/// `HidingPolicy`, which is what `AttnPublic::private_run` and therefore
/// `committed_wide_exp::sm_n_vars` read.
///
/// # The control, `hiding = (false, false)` — the PRE-FIX arm, verbatim
///
/// `sm_n_vars` returns `n_row_vars` and `pad_len` returns 0, which is exactly
/// what `stage_wexp_block` did before this branch. Every `s_max` opening
/// reports `mask_parts() == (None, [])`, `m_rows` is 2–8, `SM_LO`/`SM_HI` are
/// each opened twice in one proof, and `⌈m_rows/2⌉ ≤ k`: the system is square
/// and the solver returns the committed column BIT-EXACTLY.
///
/// # The treatment, `hiding = (true, false)`
///
/// The limbs are committed at `n_row_vars.max(13)` — the first width
/// `hiding_is_a_promise_here` accepts at `T = 342` — so `lc_split` is 13,
/// `m_rows` is **1**, `pad_len` is the full `K·T = 2052`, and every opening
/// carries a mask row. `v' = ρ·v + r` with `r` uniform on `eq_col^⊥` is uniform
/// on an affine hyperplane fixed by PUBLIC data, so the same solver returns a
/// value that is not the message. The `m_rows = 1` is why the two halves of the
/// fix are one fix and not two: at that width an OPEN `v` would BE the message.
#[test]
fn the_smax_limbs_fall_to_one_honest_proof_and_the_width_fix_stops_it() {
    use zkml_verifier::profile::Profile;
    let _p = zkml_reduction::privacy_profile::ProfileOverride::on(Profile::PrivateWeights);
    // The SIZE gate only — the fixture's largest site is below
    // `COMMITTED_CAST_MIN_VARS` and `ZKML_COMMITTED_MLP_H` refuses to fall back.
    let _c = zkml_reduction::cast::CommittedCastOverride::size_gate(4);
    // The UNFUSED layout, pinned: this gate reads the three per-limb `s_max`
    // commitments and their per-limb openings, and `private-weights` has fused
    // them into one since 2026-09-23 (`ZKML_WEXP_FUSED` in the bundle). The
    // unfused arm is still what a flag-off run ships.
    let _u = zkml_reduction::committed_wide_exp::WexpFusedOverride::on(false);
    let fx = prompt_fx(23);
    let dims = fx.dims;
    let blocks = zkml_reduction::resident::attn::sound::causal_blocks(dims.n_s_vars, dims.n_dim_vars);

    for private in [false, true] {
        let out = prove_private(&fx, (private, false));
        let mut seen = 0usize;
        for l in 0..dims.n_layers {
            for h in 0..dims.n_q_heads {
                let hp = &out.proof.layers[l].attn.heads[h];
                assert_eq!(
                    hp.wide_exp_c.len(),
                    blocks.len(),
                    "the COMMITTED wide-exp arm must engage under `private-weights`"
                );
                for (b, &(nrv, _, _)) in blocks.iter().enumerate() {
                    let cp = &hp.wide_exp_c[b];
                    let sm_nv = zkml_reduction::committed_wide_exp::sm_n_vars(nrv, private);
                    let lc = lc_split(sm_nv, T_SHIPPED);
                    let (m_cols, m_rows) = (1usize << lc, 1usize << (sm_nv - lc));
                    let pad = pad_len(sm_nv, T_SHIPPED, private);

                    // Per-commitment opening counts, from the proof: `SM_LO` and
                    // `SM_HI` are opened at the lookup point AND at the emitted
                    // claim's row point; `SM_T0` only at the lookup point.
                    //
                    // **ONCE PER LOOKUP INSTANCE** since `wire::VERSION` 25: the
                    // shared-α arm runs `SHARED_ALPHA_INSTANCES` independent α's
                    // and each has its own `ζ_k`, so the row claim is a
                    // different one per instance and gets its own opening. `ni`
                    // is DERIVED from the proof's own element-arity opening
                    // count rather than named, so this gate reads the same on
                    // all three lookup arms. The metered totals — 3 for `SM_LO`
                    // and `SM_HI`, 2 for `SM_T0`, against `K_MAX_OPENINGS` = 6 —
                    // are gated in
                    // `redteam_sharedalpha::the_opening_meter_is_re_priced_for_two_alphas_at_both_privacy_classes`.
                    let ni = cp.open_lk_proof.len()
                        / zkml_reduction::committed_wide_exp::N_COLS;
                    assert!(ni >= 1, "at least one lookup instance");
                    assert_eq!(
                        cp.open_sm_lk_proof.len(),
                        zkml_reduction::committed_wide_exp::N_SM_COLS * ni,
                        "one `s_max` lookup-point opening set per lookup instance"
                    );
                    assert_eq!(cp.sm_at_proof.len(), 2);
                    for pf in cp.open_sm_lk_proof.iter().chain(&cp.sm_at_proof) {
                        assert_eq!(
                            pf.v().len(),
                            m_cols + pad,
                            "the `s_max` opening's width is `sm_n_vars`'s, not `n_row_vars`'s"
                        );
                        assert_eq!(pf.cols().len(), T_SHIPPED);
                        assert!(pf.cols().iter().all(|(_, c, _)| c.len() == m_rows));
                        assert_eq!(
                            pf.mask_parts().0.is_some(),
                            private,
                            "the mask row is on exactly when the run is private"
                        );
                    }
                    if private {
                        assert_eq!(m_rows, 1, "the fix drives `lc_split` to 13 and `m_rows` to 1");
                        assert_eq!(pad, zkml_reduction::hash_pcs::K_MAX_OPENINGS * T_SHIPPED);
                    } else {
                        assert!(
                            m_rows.div_ceil(2) <= 2,
                            "the PRE-FIX shape is over-determined by channel B at k = 2"
                        );
                    }
                    seen += 1;
                    if seen == 1 {
                        // THE ATTACK ITSELF, at this proof's own shape and its own
                        // opening count (`k = 2`, `SM_LO`/`SM_HI`).
                        let got = channel_b_recovers(sm_nv, T_SHIPPED, 2, private);
                        assert_eq!(
                            got, !private,
                            "channel B at the `s_max` shape (n_vars {sm_nv}, m_rows {m_rows}, \
                             m_cols {m_cols}, pad {pad}, k = 2): expected recovery = {}, got \
                             {got}",
                            !private
                        );
                        eprintln!(
                            "[M] `s_max` limbs, real ModelSoundProof, private={private}: \
                             sm_n_vars {sm_nv} (n_row_vars {nrv}), lc_split {lc} -> m_rows \
                             {m_rows} x m_cols {m_cols}, pad {pad}, mask row {}. Channel B at \
                             k = 2 recovers the column BIT-EXACTLY: {got}.",
                            if private { "PRESENT" } else { "absent" },
                            );
                    }
                }
            }
        }
        // …and the bytes the fix costs, on the wire, per proof.
        let sm_bytes: usize = out
            .proof
            .layers
            .iter()
            .flat_map(|l| l.attn.heads.iter())
            .flat_map(|h| h.wide_exp_c.iter())
            .flat_map(|cp| cp.open_sm_lk_proof.iter().chain(&cp.sm_at_proof))
            .map(|pf| pf.proof_bytes())
            .sum();
        eprintln!(
            "[M] gate fixture, private={private}: {seen} `s_max` commitments, \
             {} openings, {sm_bytes} B of `s_max` openings in the proof.",
            seen * 5
        );
    }
}

/// **THE WIDTH FIX IS LEGAL, AND WHAT IT COSTS AT THE REFERENCE SHAPE.**
///
/// [`the_price_of_turning_the_pad_on_at_the_reference_shape`]'s refusal #2 was
/// `hiding_is_a_promise_here(9..=11, 342, true) == false`. This gate asserts the
/// refusal at the NATURAL width and the acceptance at
/// `committed_wide_exp::sm_n_vars`'s, then prices the difference — `[D]` over
/// the shipped constants, and `[M]` for the commit wall, release, min of 3.
///
/// Denominators, named: `extra elements` is per PROOF over all
/// `N_SM_COLS · |causal_blocks| · n_q_heads · n_layers = 3·4·32·16 = 6144`
/// `s_max` commitments; the `%` beside it is of the 108 118 933 504-element
/// committed activation message (`the_price_of_turning_the_pad_on…`'s total);
/// `wire` is the STRUCTURAL [`opening_bytes`] over the 5 openings each block
/// serves (`SM_LO`/`SM_HI` twice, `SM_T0` once), undeduplicated, and the `%` is
/// of one 51 880 075 123 B reference `.zkp`.
#[test]
fn the_smax_width_fix_is_legal_and_priced_at_the_reference_shape() {
    use zkml_reduction::committed_wide_exp::sm_n_vars;
    use zkml_reduction::hash_pcs::hiding_is_a_promise_here;
    // The causal cover at seq 4096, d_head 64: `causal_blocks(12, 6)`.
    let blocks = zkml_reduction::resident::attn::sound::causal_blocks(REF_NS, REF_ND);
    let nrvs: Vec<usize> = blocks.iter().map(|&(nrv, _, _)| nrv).collect();
    assert_eq!(nrvs, vec![9, 9, 10, 11], "the reference causal cover's row arities");

    let per_hl = N_SM_COMMITMENTS_PER_BLOCK * blocks.len();
    let head_layers = 32 * 16; // 32 q-heads x L = 16
    assert_eq!(per_hl * head_layers, 6144, "the reference proof's `s_max` commitment count");

    let (mut extra, mut pre_b, mut post_b) = (0u64, 0u64, 0u64);
    eprintln!(
        "[D] the `s_max` width fix at the reference shape. `open` is UNCHANGED — `sm_n_vars` \
         returns `n_row_vars` when the run is not private, for the reason its doc gives."
    );
    for &nrv in &nrvs {
        assert!(
            !hiding_is_a_promise_here(nrv, T_SHIPPED, true),
            "n_row_vars {nrv} must still be REFUSED at its natural width"
        );
        let nv = sm_n_vars(nrv, true);
        assert_eq!(nv, 13, "the first width `hiding_is_a_promise_here` accepts at T = 342");
        assert!(hiding_is_a_promise_here(nv, T_SHIPPED, true), "…and it must be accepted there");
        assert_eq!(sm_n_vars(nrv, false), nrv, "an `open` run keeps the natural width");

        let pad = pad_len(nv, T_SHIPPED, true);
        assert_eq!(pad, K_MAX_OPENINGS * T_SHIPPED);
        let lc = lc_split(nv, T_SHIPPED);
        let m_rows = 1usize << (nv - lc);
        assert_eq!(m_rows, 1, "at n_vars 13 the matrix is ONE row — see `sm_n_vars`");
        // `2^nv` message + `m_rows·pad` pad, against `2^nrv` before.
        let per_col = ((1usize << nv) + m_rows * pad - (1usize << nrv)) as u64;
        let (o_pre, o_post) =
            (opening_bytes(nrv, T_SHIPPED, 0), opening_bytes(nv, T_SHIPPED, pad));
        extra += per_col * N_SM_COMMITMENTS_PER_BLOCK as u64;
        pre_b += o_pre * SM_OPENINGS_PER_BLOCK as u64;
        post_b += o_post * SM_OPENINGS_PER_BLOCK as u64;
        eprintln!(
            "[D]   block n_row_vars {nrv} -> {nv}: +{per_col} elements/column, opening \
             {o_pre} B -> {o_post} B ({:.2}x)",
            o_post as f64 / o_pre as f64
        );
    }
    let (extra, pre_b, post_b) =
        (extra * head_layers as u64, pre_b * head_layers as u64, post_b * head_layers as u64);
    let dwire = post_b - pre_b;
    eprintln!(
        "[D] PER PROOF at the reference shape: +{extra} committed elements = +{:.4}% of the \
         {COMMITTED_ACTIVATION_ELEMS}-element committed activation message; commit \
         +{:.2} s at {COMMIT_NS_PER_ELEM} ns/elem; `s_max` openings {pre_b} B -> {post_b} B, \
         STRUCTURAL delta +{dwire} B = +{:.2}% of a {REF_ZKP_BYTES} B `.zkp`. The wire \
         deduplicates Merkle path nodes at 0.57-0.68x (LIGERO_HIDING_STATUS.md:716-720), so the \
         wire delta is +{:.2} .. +{:.2} GB.",
        100.0 * extra as f64 / COMMITTED_ACTIVATION_ELEMS as f64,
        extra as f64 * COMMIT_NS_PER_ELEM * 1e-9,
        100.0 * dwire as f64 / REF_ZKP_BYTES as f64,
        0.57 * dwire as f64 * 1e-9,
        0.68 * dwire as f64 * 1e-9,
    );
    // The finding (§6.1) guessed "~63 M elements, ~3.5 s, ~0.6 GB of wire" off a
    // rougher count. Two of the three hold; the wire figure was 3.5x low.
    assert!(
        (5.0e7..7.0e7).contains(&(extra as f64)),
        "the element count moved off the finding's ~63 M: {extra}"
    );

    // ---- [M] the commit itself, release, min of 3, at each width. ----------
    let pcs = LigeroPcs::shipped();
    let mut total_ms = 0.0f64;
    for &nrv in &nrvs {
        let nv = sm_n_vars(nrv, true);
        let pad = pad_len(nv, T_SHIPPED, true);
        // Limb-shaped data: `SM_LO` is `live_bits` wide, the pad rows are zero.
        let mut msg: Vec<B> = (0..1usize << nrv).map(|i| B::from((i as u64 * 2_654_435_761) & 0xFF_FFFF)).collect();
        msg.resize(1usize << nv, B::from(0u64));
        let best = (0..3)
            .map(|_| {
                let t0 = std::time::Instant::now();
                let (st, _c) = MultilinearPcs::<B>::commit_with_pad(&pcs, &msg, nv, pad);
                let d = t0.elapsed().as_secs_f64();
                std::hint::black_box(&st);
                d
            })
            .fold(f64::INFINITY, f64::min);
        total_ms += best * 1e3 * N_SM_COMMITMENTS_PER_BLOCK as f64 * head_layers as f64;
        eprintln!(
            "[M] commit one padded `s_max` column, n_row_vars {nrv} -> n_vars {nv}, pad {pad}, \
             T = {T_SHIPPED}, release, min of 3: {:.3} ms",
            best * 1e3
        );
    }
    eprintln!(
        "[M] x {per_hl} columns per head-layer x {head_layers} head-layers = {:.2} s of commit \
         per reference proof, against the {:.2} s the 55 ns/elem model predicts. Denominator: \
         prover COMMIT wall, this laptop, ONE thread per call, no GPU.",
        total_ms * 1e-3,
        extra as f64 * COMMIT_NS_PER_ELEM * 1e-9
    );
}

/// `N_SM_COLS` — `SM_LO`, `SM_T0`, `SM_HI`, one commitment each per causal block.
const N_SM_COMMITMENTS_PER_BLOCK: usize = 3;
/// `SM_LO`/`SM_HI` are opened at the lookup point AND at the emitted claim's row
/// point; `SM_T0` only at the lookup point.
const SM_OPENINGS_PER_BLOCK: usize = 5;
/// The committed activation message the whole-class price in
/// `docs/findings/activation-commitment-hiding.md` §5 is a percentage of.
const COMMITTED_ACTIVATION_ELEMS: u64 = 108_118_933_504;
/// One reference `.zkp`, `docs/findings/activation-commitment-hiding.md` §5.
const REF_ZKP_BYTES: u64 = 51_880_075_123;

/// **THE CONSERVATION GATE, UNDER THE ACTIVATION HIDING CLASS**
/// (`ZKML_HIDE=activations`, `committed_wide_exp::wexp_activations_hide_on`).
///
/// `proof_wire`'s fused census gate runs the element fusion OPEN: its batched
/// opening ships a row of `m_cols` and no mask root. Under this class the same
/// opening grows by `pad` GF(p²) coefficients and gains a mask row and a mask
/// claim, so a census walk that measured a `LigeroProofExt` by its unpadded
/// shape would be green there and wrong on every byte of a private
/// activation-hiding proof.
///
/// It lives HERE and not beside its siblings because it needs a PRIVATE proof,
/// and `fx::serialization_fixture`'s hiding comes from the environment: the one
/// in-process door is [`prove_private`]'s explicit `HidingPolicy`, which is this
/// module's fixture and not `proof_wire`'s.
///
/// Asserts the class ENGAGED — the element fusion's commitment hiding and its
/// opening carrying a mask row — before it asserts the total, because a census
/// gate on a proof where the class silently fell back is the vacuous version of
/// itself.
#[test]
fn the_census_accounts_for_every_proof_byte_under_the_activation_hiding_class() {
    // Below the #123 startup floor ON PURPOSE: this gate measures what the
    // class does at `seq × d_head = 2^12`, where the product refuses to run.
    let _floor = zkml_reduction::resident::reduce::BelowFloorForRedTeam::on();
    use zkml_reduction::proof_wire::{census, proof_to_bytes};
    let _c = zkml_reduction::committed_wide_exp::CommittedWideExpOverride::on(true);
    let _t = zkml_reduction::committed_wide_exp::WexpFtreeOverride::on(true);
    let _s = zkml_reduction::committed_wide_exp::WexpSharedAlphaOverride::on(true);
    let _u = zkml_reduction::committed_wide_exp::WexpFusedOverride::on(true);
    // The class is the STATEMENT bit since issue #99 — stated, not overridden.
    // The SIZE gate only, for `the_smax_limbs_fall_to_one_honest_proof…`'s
    // reason: this fixture's largest cast site is below
    // `COMMITTED_CAST_MIN_VARS` and `ZKML_COMMITTED_MLP_H` refuses to fall back.
    let _g = zkml_reduction::cast::CommittedCastOverride::size_gate(4);
    let fx = prompt_fx(0xCE_5175);
    let out = prove_private_acts(&fx, (true, false), true);
    assert!(out.verified, "the census must start from an HONEST proof");

    let blocks: Vec<_> = out
        .proof
        .layers
        .iter()
        .flat_map(|l| l.attn.heads.iter())
        .flat_map(|h| &h.wide_exp_c)
        .collect();
    assert!(!blocks.is_empty(), "the committed wide-exp arm did not engage");
    assert!(
        blocks.iter().all(|b| b.fused.is_some() && b.col_comms.len() == 1),
        "the FUSED arm did not engage — the class is defined only on it"
    );
    for b in &blocks {
        let f = b.fused.as_ref().unwrap();
        assert!(
            f.col_open.mask_parts().0.is_some(),
            "THE ACTIVATION HIDING CLASS DID NOT ENGAGE — the element fusion's batched opening \
             carries no mask row, so this gate would be measuring the open arm"
        );
    }

    let c = census(&out.proof);
    assert_eq!(
        c.total,
        proof_to_bytes(&out.proof).len(),
        "the census must total the WIRE under the activation hiding class too: total {} vs \
         bucketed {}",
        c.total,
        c.bucketed()
    );
    assert_eq!(c.total, c.bucketed(), "every byte lands in exactly one bucket");
    eprintln!(
        "[M] PROOF SIZE CENSUS (activation hiding class, {} blocks): total {} B | ligero {} B \
         | wide_exp {} B",
        blocks.len(),
        c.total,
        c.ligero,
        c.wide_exp
    );
}

// ---------------------------------------------------------------------------
// CENSUS — every commit and every opening of ONE honest `private-weights` proof,
// by the code path that made it, with and without the activation class.
// ---------------------------------------------------------------------------

/// **WHICH FAMILY COMMITS AND OPENS WHAT, AND WHICH OF IT IS PADDED.** Arms the
/// test-only [`crate::hash_pcs::census`] recorder around one honest proof of the
/// gate fixture under `private-weights`, once with `ZKML_HIDE` = the bundle's
/// `weights` and once with `activations` added, and prints
/// `(commit|open, site, n_vars, pad) -> count`. `docs/findings/
/// activation-hiding-2026-10-02.md` §1 is this output, scaled to the reference
/// shape by the per-head / per-layer multiplicities it shows.
///
/// `#[ignore]` because the recorder is process-global: run it ALONE,
/// `cargo test --release --lib activation_opening_census -- --ignored --nocapture`.
#[test]
#[ignore = "census, process-global recorder: run ALONE with --ignored --nocapture"]
fn activation_opening_census() {
    use std::collections::BTreeMap;
    use zkml_verifier::profile::Profile;
    let _p = zkml_reduction::privacy_profile::ProfileOverride::on(Profile::PrivateWeights);
    let _g = zkml_reduction::cast::CommittedCastOverride::size_gate(4);
    let fx = prompt_fx(0xCE_5175);
    for acts in [false, true] {
        crate::hash_pcs::census::LOG.lock().unwrap().clear();
        crate::hash_pcs::census::arm(true);
        let out = prove_private_acts(&fx, Profile::PrivateWeights.hiding(), acts);
        crate::hash_pcs::census::arm(false);
        assert!(out.verified);
        let log = std::mem::take(&mut *crate::hash_pcs::census::LOG.lock().unwrap());
        let mut agg: BTreeMap<(bool, String, usize, usize), usize> = BTreeMap::new();
        for (commit, site, r, c, pad) in &log {
            let nv = (r * c).trailing_zeros() as usize;
            *agg.entry((*commit, site.clone(), nv, *pad)).or_default() += 1;
        }
        let (mut opens, mut masked, mut commits, mut padded) = (0, 0, 0, 0);
        eprintln!("[M] CENSUS, gate fixture, private-weights, activations = {acts}");
        for ((commit, site, nv, pad), n) in &agg {
            eprintln!(
                "  {} n_vars {nv:2} pad {pad:5} x{n:5}  {site}",
                if *commit { "COMMIT" } else { "OPEN  " }
            );
            if *commit {
                commits += n;
                padded += if *pad > 0 { *n } else { 0 };
            } else {
                opens += n;
                masked += if *pad > 0 { *n } else { 0 };
            }
        }
        eprintln!(
            "[M] TOTALS activations = {acts}: commits {commits} (padded {padded}) | opens {opens} \
             (padded = mask row {masked})"
        );
    }
}

/// **THE PER-OPENING PRICE OF THE PAD, MEASURED AT REFERENCE WIDTHS.** For each
/// committed-activation family's reference `(n_vars, T, k)` — `k` openings of one
/// commitment, as the census counts them — times `commit + k·open_ext` and
/// `k·verify_ext` on an OPEN and a HIDING commitment of the same shape,
/// in-process, arms ALTERNATED, min of 5, release, and reports the wire bytes
/// of one opening as the codec writes them (`proof_wire::proof_to_bytes_of`).
/// The cast rows add the `T = 40 → 342` move the family would have to make
/// before any pad exists. `docs/findings/activation-hiding-2026-10-02.md` §3
/// multiplies these by the reference counts.
///
/// `#[ignore]`: ~minutes of wall and a timing measurement, run ALONE with
/// `--ignored --nocapture --test-threads=1`.
#[test]
#[ignore = "timing at reference widths, ~100 s: run ALONE with --ignored --nocapture --test-threads=1"]
fn activation_pad_price_per_opening_at_reference_widths() {
    use crate::hash_pcs::MultilinearPcsExt;
    use std::time::Instant;
    // (family, n_vars, T, k)
    let rows: [(&str, usize, usize, usize); 10] = [
        ("wexp fused col, block (9,9)", 21, 342, 1),
        ("wexp fused col, block (9,10)", 22, 342, 1),
        ("wexp fused col, block (10,11)", 24, 342, 1),
        ("wexp fused col, block (11,12)", 26, 342, 1),
        ("requant col (F1 head domain)", 18, 342, 3),
        ("mlp gate logup silu/h0/h1", 25, 342, 2),
        ("x0 (private-weights)", 23, 342, 1),
        ("cast lean q/k/v @T=40", 18, 40, 2),
        ("cast lean attn.x2 @T=40", 23, 40, 2),
        ("cast lean mlp.h @T=40", 25, 40, 2),
    ];
    let mut rng = StdRng::seed_from_u64(0xAC7);
    eprintln!("[M] family | n_vars T k | arm | commit+k*open s (min5) | k*verify s (min5) | bytes/opening");
    for (fam, nv, t, k) in rows {
        let msg: Vec<B> = (0..1usize << nv).map(|i| B::from((i as u64 * 2654435761) % 251)).collect();
        let point: Vec<E> = (0..nv).map(|_| E::rand(&mut rng)).collect();
        // arms: open at T, hiding at T (if T admits a pad), and for the cast the T=342 pair
        let mut arms: Vec<(usize, bool)> = vec![(t, false)];
        if t >= T_SHIPPED {
            arms.push((t, true));
        } else {
            arms.push((T_SHIPPED, false));
            arms.push((T_SHIPPED, true));
        }
        let mut best = vec![(f64::MAX, f64::MAX, 0usize); arms.len()];
        for _rep in 0..5 {
            for (ai, &(tq, hide)) in arms.iter().enumerate() {
                let pcs = LigeroPcs { queries: tq };
                let t0 = Instant::now();
                let (st, c) = MultilinearPcs::<B>::commit_with_pad(&pcs, &msg, nv, pad_len(nv, tq, hide));
                let mut proofs = Vec::with_capacity(k);
                for j in 0..k {
                    let mut tr = Transcript::new(b"acthide-price");
                    tr.absorb_bytes(&[j as u8]);
                    proofs.push(pcs.open_ext(&st, &point, &mut tr));
                }
                let prove = t0.elapsed().as_secs_f64();
                let t1 = Instant::now();
                for (j, (v, pf)) in proofs.iter().enumerate() {
                    let mut tr = Transcript::new(b"acthide-price");
                    tr.absorb_bytes(&[j as u8]);
                    assert!(pcs.verify_ext(&c, &point, *v, pf, nv, &mut tr), "honest opening must verify");
                }
                let vfy = t1.elapsed().as_secs_f64();
                let bytes = zkml_reduction::proof_wire::proof_to_bytes_of(&proofs[0].1);
                let b = &mut best[ai];
                *b = (b.0.min(prove), b.1.min(vfy), bytes);
            }
        }
        for (ai, &(tq, hide)) in arms.iter().enumerate() {
            eprintln!(
                "[M] {fam} | {nv} {tq} {k} | {} | {:.4} | {:.4} | {}",
                if hide { "HIDE" } else { "open" },
                best[ai].0,
                best[ai].1,
                best[ai].2
            );
        }
    }
}

/// **UNDER `private-weights` THE `x0` COMMITMENT IS OPEN, AND IT IS A COPY OF
/// THE PRIVATE EMBEDDING TABLE AT PUBLIC TOKEN IDS.** `HidingPolicy::X0` is off
/// in that bundle as it shipped before issue #99 D1 (`(true, false)`, the CONTROL arm below), so
/// `x0`'s one opening (`ModelSoundProof::x0_open`, at `x0_claim.point`, both IN
/// the proof) ships `v = eq_rowᵀ·X0` with no mask row — channel B — while
/// `token_ids` is a plaintext statement field. `X0[i, k] = E[k, ids[i]]`, so
/// every `v[j]` is a known linear combination of PRIVATE embedding entries, and
/// unlike every other activation column these equations ACCUMULATE across
/// honest proofs, because `E` is the same polynomial in all of them.
///
/// At the gate fixture `x0` is `n_vars = 13`, `lc_split(13, 342) = 13`, so
/// `m_rows = 1`, `eq_row = [1]` and `v` IS `x0`: one honest proof hands over
/// every embedding row the prompt touches, bit-exactly. Asserted, not argued.
/// The reference shape is `n_vars 23`, `m_rows 256`: `[D]` 2·32 768 base
/// equations per proof, `docs/findings/activation-hiding-2026-10-02.md` §2.
///
/// **ISSUE #99 D1 GATE, MEASURED BOTH WAYS (2026-10-02, release, laptop).**
/// Shipped bundle (`weights,x0,activations`): CONTROL recovers 6 144 of the
/// 16 384 table entries (48 distinct tokens × d_model 128), TREATMENT recovers
/// 0 — GREEN. With `Profile::PrivateWeights` reverted to `weights,activations`
/// (and then restored): CONTROL still 6 144, TREATMENT panics at the
/// "THE `private-weights` BUNDLE NO LONGER HIDES x0" assert — RED.
///
/// Also counts the committed-cast EXCEPTION reveals in the same proof:
/// `LeanCastProof::{exceptions, exc_open}` publish the index AND the `(w, a, q)`
/// values at every fp8-saturating element — a plaintext value reveal no pad can
/// touch.
#[test]
fn x0_is_open_under_private_weights_and_one_proof_hands_over_the_embedding_rows() {
    use zkml_verifier::profile::Profile;
    let _p = zkml_reduction::privacy_profile::ProfileOverride::on(Profile::PrivateWeights);
    let _g = zkml_reduction::cast::CommittedCastOverride::size_gate(4);
    let fx = prompt_fx(0xE3B_ED);
    let dims = fx.dims;
    let (dm, vocab) = (dims.dm(), dims.vocab());
    let nv = dims.n_s_vars + dims.n_model_vars;
    let lc = lc_split(nv, T_SHIPPED);
    let distinct: std::collections::BTreeSet<_> = fx.token_ids.iter().collect();
    // The attacker, from public proof data only: `v` of the one `x0` opening,
    // `eq_row` from `x0_claim.point`, the ids from the statement. Returns how
    // many embedding entries it got RIGHT (compared against the truth, which
    // only the test holds), and asserts the shape it needs.
    let attack = |out: &crate::resident::model::sound::ModelSoundOutcome| -> usize {
        let op = &out.proof.x0_open;
        let m_cols = 1usize << lc;
        assert_eq!(1usize << (nv - lc), 1, "at the gate fixture the whole x0 is one Ligero row");
        let eq_row = eq_weights(&out.proof.x0_claim.point[lc..]);
        let inv = eq_row[0].inverse().unwrap();
        // DISTINCT table entries: a repeated token is one entry, not two.
        (0..m_cols)
            .filter_map(|j| {
                let x = op.v()[j] * inv;
                let (i, k) = (j / dm, j % dm);
                let idx = k * vocab + fx.token_ids[i];
                (x.c1.is_zero() && x.c0 == fx.w_embed[idx].to_field::<B>()).then_some(idx)
            })
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    };

    // ---- CONTROL: the bundle as it was before issue #99 D1, `weights` only.
    let open = prove_private(&fx, (true, false));
    assert!(open.proof.x0_open.mask_parts().0.is_none(), "control: x0 is OPEN");
    let got = attack(&open);
    assert_eq!(got, distinct.len() * dm, "control: every touched embedding entry, bit-exact");
    eprintln!(
        "[M] CONTROL (`weights` only): x0 n_vars {nv}, no mask row -> {got} PRIVATE embedding \
         entries recovered bit-exactly ({} distinct tokens x d_model {dm}) = {:.1}% of the \
         {}-entry table, from ONE proof",
        distinct.len(),
        100.0 * got as f64 / (dm * vocab) as f64,
        dm * vocab
    );

    // ---- TREATMENT: the SHIPPED `private-weights` bundle. Red if the bundle's
    // `x0` is ever dropped again: the mask assert below fires.
    let hiding = Profile::PrivateWeights.hiding();
    let out = prove_private(&fx, hiding);
    assert!(
        hiding.1 && out.proof.x0_open.mask_parts().0.is_some(),
        "THE `private-weights` BUNDLE NO LONGER HIDES x0 — its rows are rows of the PRIVATE \
         embedding table at public ids, and the control above recovers them from one proof"
    );
    assert_eq!(out.proof.x0_open.v().len(), (1usize << lc) + K_MAX_OPENINGS * T_SHIPPED);
    let got = attack(&out);
    assert_eq!(got, 0, "with the bit, the same attack must recover NOTHING");
    eprintln!("[M] TREATMENT (shipped private-weights bundle): x0 padded + masked -> {got} entries recovered");

    // ---- the committed-cast exception reveals in the same proof ------------
    let mut sites = 0usize;
    let mut exc = 0usize;
    let mut count = |c: Option<&zkml_reduction::cast::CommittedCastProof>| {
        if let Some(c) = c {
            sites += 1;
            exc += c.lean.exceptions.len();
            assert_eq!(c.lean.exc_open.len(), c.lean.exceptions.len());
        }
    };
    for l in &out.proof.layers {
        for h in &l.attn.heads {
            count(h.q_cast.committed.as_ref());
        }
        for g in &l.attn.kv {
            count(g.k_cast.committed.as_ref());
            count(g.v_cast.committed.as_ref());
        }
        count(l.attn.x2_cast.committed.as_ref());
        count(l.mlp.x3_cast.committed.as_ref());
        count(l.mlp.out_cast.committed.as_ref());
    }
    eprintln!(
        "[M] committed-cast exception reveals in the same proof: {exc} (index, w, a, q) tuples \
         in the clear over {sites} committed cast sites walked"
    );
}

/// **GATES (i) + (ii) OF ISSUE #99's BUILD: THE FUSED WIDE-EXP ACTIVATION
/// COLUMN FALLS TO ONE HONEST PROOF WITHOUT `HidingPolicy::ACTIVATIONS`, AND
/// DOES NOT WITH IT.** Same fixture, same `private-weights` profile, both arms
/// in one process; the arms differ ONLY in the statement bit.
///
/// * **Control (bit off) — the attack SUCCEEDS.** At the gate fixture every
///   block's fused element column is `n_vars` 9–14 at `T = 342`, below any
///   legal pad-reserving split, so `lc_split` puts it in ONE Ligero row
///   (`m_rows = 1`), `eq_row = [1]` and channel B's `v` IS the committed
///   message — the block's exponent, `rho` limbs, mask and multiplicity
///   columns. Recovery is proven bit-exact the strongest way available to an
///   outsider: re-committing the recovered `v` reproduces the commitment's
///   ROOT (an open commitment is deterministic).
/// * **Treatment (bit on) — the attack FAILS.** The column is zero-extended to
///   13 (`fused_col_n_vars_at`), carries the full `K·T = 2052` pad and a fresh
///   mask row, `v' = ρ·v + r`; the same read returns a vector that is neither
///   the message nor any scalar multiple of it.
/// * **(i) the pad is present on every activation commitment** — every block,
///   both lookup points — and `hiding_is_a_promise_here` holds at every
///   REFERENCE width the family commits at (`n_vars` 21/22/24/26, the four
///   causal blocks of `n_s_vars = 12` plus 3 slot bits).
#[test]
fn the_fused_activation_column_falls_without_the_bit_and_holds_with_it() {
    // Below the #123 startup floor ON PURPOSE: this gate measures what the
    // class does at `seq × d_head = 2^12`, where the product refuses to run.
    let _floor = zkml_reduction::resident::reduce::BelowFloorForRedTeam::on();
    use zkml_reduction::hash_pcs::hiding_is_a_promise_here;
    use zkml_verifier::profile::Profile;
    let _p = zkml_reduction::privacy_profile::ProfileOverride::on(Profile::PrivateWeights);
    let _g = zkml_reduction::cast::CommittedCastOverride::size_gate(4);
    assert!(Profile::PrivateWeights.hides_activations(), "the bundle carries the class");
    for nv in [21usize, 22, 24, 26] {
        assert!(hiding_is_a_promise_here(nv, T_SHIPPED, true), "reference width {nv}");
        assert_eq!(pad_len(nv, T_SHIPPED, true), K_MAX_OPENINGS * T_SHIPPED);
    }
    fn blocks_of(
        out: &crate::resident::model::sound::ModelSoundOutcome,
    ) -> Vec<(&crate::hash_pcs::LigeroCommitment, &crate::hash_pcs::LigeroProofExt)> {
        out.proof
            .layers
            .iter()
            .flat_map(|l| l.attn.heads.iter())
            .flat_map(|h| h.wide_exp_c.iter())
            .map(|b| (&b.col_comms[0], &b.fused.as_ref().expect("fused arm").col_open))
            .collect()
    }
    // The attacker: channel B from ONE opening — `v[j] = Σ_i eq_row[i]·M[i][j]`,
    // two base equations per GF(p²) value, solved per column. `None` when the
    // one opening does not determine the block (`m_rows > 2`).
    let attack = |v: &[E], m_rows: usize, point: &[E]| -> Option<Vec<B>> {
        let n_vars = point.len();
        let lc = n_vars - m_rows.trailing_zeros() as usize;
        let m_cols = 1usize << lc;
        let eq_row = eq_weights(&point[lc..]);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for part in 0..EXT_DEGREE {
            a.extend((0..m_rows).map(|i| ext_coords(&eq_row[i])[part]));
            b.extend((0..m_cols).map(|j| ext_coords(&v[j])[part]));
        }
        solve(a, b, EXT_DEGREE, m_rows, m_cols)
    };
    let _serial = POINTS_USERS.lock().unwrap_or_else(|e| e.into_inner());
    let points = |acts: bool| {
        crate::hash_pcs::census::POINTS.lock().unwrap().clear();
        crate::hash_pcs::census::arm_points(true);
        let out = prove_private_acts(&prompt_fx(0xF0_5ED), Profile::PrivateWeights.hiding(), acts);
        crate::hash_pcs::census::arm_points(false);
        let pts: std::collections::HashMap<[u8; 32], Vec<E>> =
            std::mem::take(&mut *crate::hash_pcs::census::POINTS.lock().unwrap()).into_iter().collect();
        (out, pts)
    };

    // ---- control: the bit OFF --------------------------------------------
    let (open, open_pts) = points(false);
    let open_blocks = blocks_of(&open);
    assert!(!open_blocks.is_empty());
    let mut recovered: Vec<Option<Vec<B>>> = Vec::new();
    for (c, op) in &open_blocks {
        assert!(!c.hide && op.mask_parts().0.is_none(), "control arm is OPEN");
        let point = &open_pts[&c.root];
        let rec = attack(op.v(), op.cols()[0].1.len(), point);
        if let Some(msg) = &rec {
            // Bit-exact, proven the strongest way an outsider can: an open
            // commitment is deterministic, so the recovered message must
            // re-commit to the SAME root.
            let (_st, rc) = MultilinearPcs::<B>::commit_with_pad(
                &LigeroPcs { queries: T_SHIPPED },
                msg,
                point.len(),
                0,
            );
            assert_eq!(rc.root, c.root, "RE-COMMITTING THE RECOVERED BLOCK REPRODUCES THE ROOT");
        }
        recovered.push(rec);
    }
    let direct = recovered.iter().filter(|r| r.is_some()).count();
    assert!(direct > 0, "one honest proof must determine at least one block outright");

    // ---- treatment: the bit ON -------------------------------------------
    let (hid, hid_pts) = points(true);
    assert_eq!(hid.out.response, open.out.response, "a commitment-layer change cannot move the answer");
    assert!(hid.hide_activations);
    let hid_blocks = blocks_of(&hid);
    assert_eq!(hid_blocks.len(), open_blocks.len());
    let mut refused = 0usize;
    for ((c, op), rec) in hid_blocks.iter().zip(&recovered) {
        assert!(c.hide, "(i) every fused activation commitment hides");
        assert!(op.mask_parts().0.is_some(), "(i) …and its opening carries a mask row");
        let point = &hid_pts[&c.root];
        let m_cols = op.v().len() - K_MAX_OPENINGS * T_SHIPPED;
        assert_eq!(m_cols, 1usize << lc_split(point.len(), T_SHIPPED), "(i) v = m_cols + K·T");
        let Some(msg) = rec else { continue };
        let mut want = msg.clone();
        want.resize(1usize << point.len(), B::zero());
        // The same attack, run on the message half of the padded `v`.
        let got = attack(&op.v()[..m_cols], op.cols()[0].1.len(), point);
        assert_ne!(got.as_ref(), Some(&want), "(ii) the padded arm must NOT hand over the block");
        refused += 1;
    }
    assert_eq!(refused, direct, "every block the control recovered, the treatment withholds");
    eprintln!(
        "[M] fused wide-exp activation column, gate fixture, private-weights: {} blocks. Bit OFF: \
         {direct} recovered BIT-EXACTLY from ONE honest proof (root re-derived from the recovered \
         message), the rest at m_rows > 2 = 2/m_rows of the block per opening. Bit ON: every block \
         padded (K·T = {}) with a mask row; the same attack recovers NONE of the {direct}.",
        open_blocks.len(),
        K_MAX_OPENINGS * T_SHIPPED
    );
}

/// **THE A/B OF `HidingPolicy::ACTIVATIONS`, IN PROCESS, ALTERNATING, MIN OF 5**
/// — the gate fixture under `private-weights`, the two arms differing only in
/// the statement bit. Reports PROVE, in-process verify and the proof's wire
/// bytes (`proof_wire::proof_to_bytes`). The fixture's blocks are zero-extended
/// to 13 to carry the pad, a cost the reference blocks (21–26) do not pay, so
/// these ratios are CEILINGS; the reference projection is
/// [`activation_pad_price_per_opening_at_reference_widths`] × the census.
/// `#[ignore]`: timing, run ALONE with `--ignored --nocapture --test-threads=1`.
#[test]
#[ignore = "alternating min-of-5 timing A/B, ~190 s: run ALONE with --ignored --nocapture --test-threads=1"]
fn activation_class_ab_at_the_gate_fixture_min_of_5() {
    use zkml_verifier::profile::Profile;
    let _p = zkml_reduction::privacy_profile::ProfileOverride::on(Profile::PrivateWeights);
    let _g = zkml_reduction::cast::CommittedCastOverride::size_gate(4);
    let h = Profile::PrivateWeights.hiding();
    ab_min_of_5(0xAB_5, [(h, false), (h, true)], "the ACTIVATIONS arm");
}

/// Alternating min-of-5 of two `(hiding, activations)` arms at the gate fixture
/// under `private-weights`; prints PROVE, verify and wire bytes, numerator = arm 1.
fn ab_min_of_5(seed: u64, arms: [((bool, bool), bool); 2], numerator: &str) {
    let fx = prompt_fx(seed);
    let mut best = [(f64::MAX, f64::MAX, 0usize); 2];
    for _rep in 0..5 {
        for (ai, (hide, acts)) in arms.into_iter().enumerate() {
            let out = prove_private_acts(&fx, hide, acts);
            let bytes = zkml_reduction::proof_wire::proof_to_bytes(&out.proof).len();
            let b = &mut best[ai];
            *b = (b.0.min(out.timings.prove), b.1.min(out.timings.verify), bytes);
        }
    }
    let [(p0, v0, b0), (p1, v1, b1)] = best;
    eprintln!(
        "[M] gate fixture (S 64, d_model 128, L 1), private-weights, alt min-of-5: PROVE {p0:.4} -> \
         {p1:.4} s ({:.3}x), verify {v0:.4} -> {v1:.4} s ({:.3}x), proof {b0} -> {b1} B ({:+} B, \
         {:.4}x LARGER). Numerator = {numerator}.",
        p1 / p0,
        v1 / v0,
        b1 as i64 - b0 as i64,
        b1 as f64 / b0 as f64
    );
}

/// **THE PRICE OF ISSUE #99 D1, IN PROCESS, ALTERNATING, MIN OF 5** — the gate
/// fixture under `private-weights`, the two arms differing only in
/// `HidingPolicy::X0` (pre-D1 `weights,activations` vs the shipped
/// `weights,x0,activations`). `x0`, the row-scale column and its range
/// multiplicity pad and gain a mask row. `#[ignore]`: timing, run ALONE.
#[test]
#[ignore = "alternating min-of-5 timing A/B: run ALONE with --ignored --nocapture --test-threads=1"]
fn x0_class_ab_at_the_gate_fixture_min_of_5() {
    use zkml_verifier::profile::Profile;
    let _p = zkml_reduction::privacy_profile::ProfileOverride::on(Profile::PrivateWeights);
    let _g = zkml_reduction::cast::CommittedCastOverride::size_gate(4);
    ab_min_of_5(0xD1_5, [((true, false), true), ((true, true), true)], "the x0-HIDING arm (shipped)");
}

/// **ISSUE #99 D4 — THE CAST-EXCEPTIONS CENSUS COUNTS WHAT A `.zkp` PUBLISHES.**
/// `LeanCastProof::{exceptions, exc_open, exc_proof}` put the index and the
/// `(w, a, q)` values of every fp8-SATURATING element in the clear, and each of
/// the three openings sits at a BOOLEAN point (`index_point`), so its `v` is one
/// whole Ligero ROW of that column — `row_len` contiguous elements of the
/// pre-cast tensor `w`, its fp8 image `a` and its scale code `q`. Nobody knew the
/// count at reference; `zkml_cast_census` walks a STREAMED `.zkp` for it.
///
/// The gate: one honest `private-weights` proof of the gate fixture, ONE cast
/// site replaced by an honest Design-L proof with `PLANT` saturating elements,
/// written to disk, opened with `open_proof_file` (the auditor's streamed path),
/// and walked. The census must find exactly the planted count at exactly that
/// site, the honest count everywhere else, and price their bytes and rows.
#[test]
fn the_cast_exception_census_counts_a_planted_saturating_element_in_a_streamed_zkp() {
    use crate::committed_cast::corpus::{honest, pad};
    use crate::committed_cast_lean::{build_witness, prove_from_witness, Alphabet, LeanParams};
    use crate::fp8::Fp8;
    use zkml_reduction::proof_wire::{cast_exception_census, open_proof_file, write_proof_file};
    use zkml_verifier::profile::Profile;
    let _p = zkml_reduction::privacy_profile::ProfileOverride::on(Profile::PrivateWeights);
    let _g = zkml_reduction::cast::CommittedCastOverride::size_gate(4);
    let fx = prompt_fx(0xD4_CA57);
    let mut out = prove_private(&fx, Profile::PrivateWeights.hiding());
    let honest_counts: Vec<usize> = out
        .proof
        .layers
        .iter()
        .map(|l| cast_exception_census(l).iter().map(|s| s.exceptions).sum())
        .collect();

    // An HONEST Design-L proof with `PLANT` saturating elements (`|w| > T`, `a`
    // the format's top), the shape `the_exemption_from_the_opening_meter_is_
    // load_bearing_and_named` proves and verifies.
    const PLANT: usize = 3;
    const F: u32 = 20;
    let p = LeanParams { frac_bits: F, range_bits: 16, bound_w: false, alphabet: Alphabet::Fp8 };
    let top = Fp8 { sign: false, exp: 15, mantissa: 7 };
    let mut rec: Vec<(bool, u64, Fp8)> =
        (0..PLANT).map(|i| (false, (p.t() + 1 + i as i128) as u64, top)).collect();
    rec.extend((0..4).map(|_| honest(0, F)));
    let rec = pad(rec, F);
    let n_vars = rec.len().trailing_zeros() as usize;
    let wide: Vec<B> =
        rec.iter().map(|&(s, m, _)| crate::wide::fixed_point_to_field::<B>(s, m, F)).collect();
    let fp8: Vec<Fp8> = rec.iter().map(|&(_, _, t)| t).collect();
    let wit = build_witness(&wide, &fp8, &p).expect("the saturating witness is honest");
    assert_eq!(wit.exceptions.len(), PLANT);
    let point: Vec<E> = (0..n_vars).map(|i| crate::test_ext::ext(B::from(3 + i as u64), B::from(7u64))).collect();
    let out_field: Vec<B> = fp8.iter().map(|t| t.to_field::<B>()).collect();
    let claim = crate::matmul::EvalClaim {
        point: point.clone(),
        value: crate::sumcheck_ext::eval_base_at_ext(&out_field, &point),
    };
    let (_ic, planted) =
        prove_from_witness(&wit, n_vars, &p, std::slice::from_ref(&claim), &mut Transcript::new(b"plant"))
            .expect("the planted cast proves");
    let site = &mut out.proof.layers[0].attn.heads[0].q_cast;
    assert!(site.committed.is_some(), "the gate fixture's q site is on the committed arm");
    site.committed = Some(zkml_reduction::cast::CommittedCastProof::new(planted));

    let f = std::env::temp_dir().join(format!("zkml_d4_census_{}.zkp", std::process::id()));
    write_proof_file(&f, &fx.statement(&out), &out.proof).expect("write the .zkp");
    let (_st, streamed) = open_proof_file(&f).expect("open the .zkp streamed");
    let _ = std::fs::remove_file(&f);
    assert_eq!(streamed.len(), honest_counts.len());
    for li in 0..streamed.len() {
        let rows = cast_exception_census(&streamed.layer(li).expect("layer decodes"));
        assert!(rows.iter().any(|s| s.site == "attn.q[0]"), "the census walks the q sites");
        for s in &rows {
            let planted_here = li == 0 && s.site == "attn.q[0]";
            if planted_here {
                assert_eq!(s.exceptions, PLANT, "THE PLANTED SATURATING ELEMENTS ARE COUNTED");
                assert_eq!(s.revealed_rows, 1, "n_vars {n_vars} at T = 40 is one Ligero row");
                assert_eq!(s.row_len, 1usize << n_vars);
                assert!(s.bytes > PLANT * (4 + 3 * 16), "indices, values AND the three openings");
            }
            eprintln!(
                "[M] layer {li} {:<12} exceptions {:>3} bytes {:>8} rows {} x {} elems",
                s.site, s.exceptions, s.bytes, s.revealed_rows, s.row_len
            );
        }
        let total: usize = rows.iter().map(|s| s.exceptions).sum();
        let want = honest_counts[li] + if li == 0 { PLANT } else { 0 };
        // The replaced site's honest count is subtracted back by construction:
        // the fixture's q[0] had to be 0 for `want` to hold, which is itself the
        // `[M]` "0 exceptions at the gate fixture" of the finding, §2.2.
        assert_eq!(total, want, "layer {li}: the planted count plus the honest rest");
    }
}

/// **ISSUE #99 D3 — THE REQUANT COLUMNS FALL TO ONE HONEST PROOF AS BUILT, AND
/// HOLD ONCE FUSED.** Same fixture, same `private-weights` profile, the two arms
/// differing only in `HidingPolicy::ACTIVATIONS`, which selects the fused arm
/// (`committed_requant::requant_fused`).
///
/// * **Control (bit off) — the as-built arm.** Every head commits its 14
///   requant columns OPEN, one root each, and opens every one at three points
///   (lookup, `τ`, zero-check; `q` and `z` once more). Channel B on those
///   three-to-four openings is `2·k ≥ m_rows` base equations per matrix column,
///   so they DETERMINE the column: the quotient `q`, its sign–magnitude limbs,
///   the REMAINDER limbs `m = |r|` and `t = D − 2|r|`, the tie gadget — the
///   softmax residues of every attention row. Recovery is proven bit-exact the
///   outsider's way: re-committing the recovered message reproduces the
///   column's ROOT.
/// * **Treatment (bit on) — the fused arm.** One hiding root per head, no
///   per-column opening, ONE batched opening with a mask row and the `K·T`
///   pad; no aligned window of its `v` is any column the control recovered.
///
/// **Red under revert** (`requant_fused` forced `false`, measured, restored):
/// the treatment's "one hiding root" assert fires with the control unchanged.
#[test]
fn the_requant_columns_fall_to_one_proof_as_built_and_hold_once_fused() {
    // Below the #123 startup floor ON PURPOSE: this gate measures what the
    // class does at `seq × d_head = 2^12`, where the product refuses to run.
    let _floor = zkml_reduction::resident::reduce::BelowFloorForRedTeam::on();
    use zkml_verifier::profile::Profile;
    let _p = zkml_reduction::privacy_profile::ProfileOverride::on(Profile::PrivateWeights);
    let _g = zkml_reduction::cast::CommittedCastOverride::size_gate(4);
    let fx = prompt_fx(0xD3_F05E);
    fn heads(
        out: &crate::resident::model::sound::ModelSoundOutcome,
    ) -> Vec<&zkml_reduction::committed_requant::CommittedRequantProof> {
        out.proof
            .layers
            .iter()
            .flat_map(|l| l.attn.heads.iter())
            .map(|h| h.requant_c.as_ref().expect("the committed requant runs under private-weights"))
            .collect()
    }

    // ---- control: the bit OFF, the as-built arm ------------------------------
    // The opening points are PUBLIC (the verifier replays them); read them off
    // the test-only recorder rather than re-implementing the FS schedule.
    let _serial = POINTS_USERS.lock().unwrap_or_else(|e| e.into_inner());
    crate::hash_pcs::census::POINTS.lock().unwrap().clear();
    crate::hash_pcs::census::arm_points(true);
    let open = prove_private_acts(&fx, Profile::PrivateWeights.hiding(), false);
    crate::hash_pcs::census::arm_points(false);
    let mut pts: std::collections::HashMap<[u8; 32], Vec<Vec<E>>> = Default::default();
    for (root, pt) in std::mem::take(&mut *crate::hash_pcs::census::POINTS.lock().unwrap()) {
        pts.entry(root).or_default().push(pt);
    }
    // Every requant opening of the proof, in PROVER order (heads in order; per
    // head: lookup, `τ`, zero-check for every column, then `q_at`, `z_at`),
    // grouped by root. Columns with identical content share a root (the zero
    // limb columns do), so the unit of recovery is the ROOT, and its openings
    // are matched to the recorder's points for that root in order.
    let lay = zkml_reduction::committed_requant::arg_layout(&zkml_reduction::committed_requant::DEPLOYED);
    let mut by_root: Vec<([u8; 32], Vec<&crate::hash_pcs::LigeroProofExt>)> = Vec::new();
    let mut n_cols_seen = 0usize;
    for cp in heads(&open) {
        assert!(cp.fused.is_none() && cp.col_comms.len() == 14, "control: as built");
        n_cols_seen += cp.col_comms.len();
        let mut push = |c: usize, op| {
            let root = cp.col_comms[c].root;
            assert!(!cp.col_comms[c].hide, "control: column {c} is OPEN");
            match by_root.iter_mut().find(|(r, _)| *r == root) {
                Some((_, v)) => v.push(op),
                None => by_root.push((root, vec![op])),
            }
        };
        for set in [&cp.open_lk_proof, &cp.open_tau_proof, &cp.open_zc_proof] {
            for (c, op) in set.iter().enumerate() {
                push(c, op);
            }
        }
        push(lay.q_col, &cp.q_at_proof[0]);
        push(lay.base.z_col, &cp.z_at_proof[0]);
    }
    let mut recovered: Vec<Vec<B>> = Vec::new();
    let mut shared_elsewhere = 0usize;
    for (root, ops) in &by_root {
        let points = &pts[root];
        if points.len() != ops.len() {
            // The same message committed by ANOTHER family too (an all-zero
            // column at the same width): the recorder cannot tell the two apart.
            shared_elsewhere += 1;
            continue;
        }
        assert!(ops.iter().all(|o| o.mask_parts().0.is_none()), "control: no mask row");
        // Channel B, the attacker's whole toolkit: per opening, two base
        // equations per matrix column against `m_rows` base unknowns.
        let m_rows = ops[0].cols()[0].1.len();
        let m_cols = ops[0].v().len();
        let lc = m_cols.trailing_zeros() as usize;
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for (op, pt) in ops.iter().zip(points) {
            let eq_row = eq_weights(&pt[lc..]);
            for part in 0..EXT_DEGREE {
                a.extend((0..m_rows).map(|i| ext_coords(&eq_row[i])[part]));
                b.extend(op.v().iter().map(|x| ext_coords(x)[part]));
            }
        }
        let msg = solve(a, b, EXT_DEGREE * ops.len(), m_rows, m_cols)
            .unwrap_or_else(|| panic!("{} openings must determine m_rows = {m_rows}", ops.len()));
        let (_st, rc) = MultilinearPcs::<B>::commit_with_pad(
            &LigeroPcs { queries: T_SHIPPED },
            &msg,
            points[0].len(),
            0,
        );
        assert_eq!(&rc.root, root, "RE-COMMITTING THE RECOVERED COLUMN REPRODUCES ITS ROOT");
        recovered.push(msg);
    }
    assert!(shared_elsewhere <= 1, "at most the all-zero column is shared with another family");
    let n_heads = heads(&open).len();
    assert_eq!(n_cols_seen, 14 * n_heads);
    assert_eq!(
        recovered.len() + shared_elsewhere,
        by_root.len(),
        "every DISTINCT requant column of every head, from ONE proof"
    );
    let nonzero = recovered.iter().filter(|c| c.iter().any(|v| !v.is_zero())).count();
    assert!(nonzero >= 6 * n_heads, "the recovered columns carry the residues, not filler");

    // ---- treatment: the bit ON, the fused arm --------------------------------
    let hid = prove_private_acts(&fx, Profile::PrivateWeights.hiding(), true);
    assert_eq!(hid.out.response, open.out.response, "a commitment-layer change cannot move the answer");
    // Leak count over ALL coordinates of an opening's `v` window.
    let leak_count = |v: &[E]| -> usize {
        let mut n = 0usize;
        for part in 0..EXT_DEGREE {
            let w: Vec<B> = v.iter().map(|x| ext_coords(x)[part]).collect();
            for col in &recovered {
                n += w.chunks_exact(col.len()).filter(|c| *c == col.as_slice()).count();
            }
        }
        n
    };
    // Positive control: a window carrying a recovered column in the LAST
    // coordinate only must be counted (a c0-only compare would miss it).
    {
        let col = recovered.iter().find(|c| c.iter().any(|v| !v.is_zero())).expect("a non-zero column");
        let mut parts = [B::zero(); EXT_DEGREE];
        let planted: Vec<E> = col
            .iter()
            .map(|x| {
                parts[EXT_DEGREE - 1] = *x;
                ext_from_coords(parts)
            })
            .collect();
        assert!(leak_count(&planted) >= 1, "control: the leak compare sees a leak in the last coordinate");
    }
    let mut leaked = 0usize;
    for cp in heads(&hid) {
        assert_eq!(cp.col_comms.len(), 1, "ONE root per head on the fused arm");
        assert!(cp.col_comms[0].hide, "…and it hides");
        assert!(cp.open_lk_proof.is_empty() && cp.open_tau_proof.is_empty() && cp.open_zc_proof.is_empty());
        let op = &cp.fused.as_ref().expect("fused arm").open;
        assert!(op.mask_parts().0.is_some(), "the one opening carries a mask row");
        let m_cols = op.v().len() - K_MAX_OPENINGS * T_SHIPPED;
        leaked += leak_count(&op.v()[..m_cols]);
    }
    assert_eq!(leaked, 0, "the fused, padded opening hands over NONE of the recovered columns");
    eprintln!(
        "[M] committed requant, gate fixture, private-weights, {n_heads} heads x 14 columns: bit OFF \
         (as built) -> {} DISTINCT columns ({nonzero} non-zero; {shared_elsewhere} root shared with \
         another family, skipped) recovered BIT-EXACTLY from ONE proof, roots re-derived; bit ON \
         (fused) -> 1 hiding root + 1 masked opening per head, {leaked} recovered.",
        recovered.len()
    );
}

/// **ISSUE #99 D2 — THE MLP GATE LOGUP FALLS TO ONE HONEST PROOF WITHOUT
/// `HidingPolicy::ACTIVATIONS`, AND DOES NOT WITH IT.** Same fixture, same
/// `private-weights` profile, both arms in one process, differing only in the
/// statement bit.
///
/// The family (`resident::mlp::sound::GateLogupProof`, `ZKML_COMMITTED_MLP_LOOKUP
/// =2`): per layer THREE commitments — the `silu` anchor and the LogUp's two
/// helper columns `h0`/`h1` (`h = 1/(α − w)` split into base coordinates) —
/// each opened TWICE (anchor: incoming point and `pt_b`; helpers: `pt_a` and
/// `pt_b`). 3 commits / 6 openings per layer = 48 / 96 at `L = 16`, `k = 2 ≤ K`.
///
/// * **Control (bit off) — the attack SUCCEEDS.** At the fixture each column
///   is `n_vars` 14 (`n_s 6 + n_ff 8`), `lc_split` gives `m_rows = 2`, so
///   channel B's `v` from ONE opening is two base equations per column in two
///   unknowns: the whole `silu` buffer (and `h0`, `h1`) falls. Bit-exactness is
///   proven by re-committing the recovered message and reproducing the ROOT.
/// * **Treatment (bit on) — the attack FAILS on every commitment**: each one
///   hides, each opening carries a mask row and a `v` of `m_cols + K·T`, and
///   the same solve over the message half of `v` recovers nothing.
/// * **The pad is a promise at the shipped width** (`n_vars` 25 at
///   `1×4096×16`: `n_s 12 + n_ff 13`) and at this fixture's 14.
#[test]
fn the_mlp_gate_logup_falls_without_the_bit_and_holds_with_it() {
    // Below the #123 startup floor ON PURPOSE: this gate measures what the
    // class does at `seq × d_head = 2^12`, where the product refuses to run.
    let _floor = zkml_reduction::resident::reduce::BelowFloorForRedTeam::on();
    use zkml_reduction::hash_pcs::hiding_is_a_promise_here;
    use zkml_verifier::profile::Profile;
    let _p = zkml_reduction::privacy_profile::ProfileOverride::on(Profile::PrivateWeights);
    let _g = zkml_reduction::cast::CommittedCastOverride::size_gate(4);
    for nv in [25usize, 18, 14] {
        assert!(hiding_is_a_promise_here(nv, T_SHIPPED, true), "(iv) width {nv}: the pad is a promise");
        assert_eq!(pad_len(nv, T_SHIPPED, true), K_MAX_OPENINGS * T_SHIPPED, "(iv) width {nv}: full K·T");
    }
    type Col<'a> = (&'a crate::hash_pcs::LigeroCommitment, [&'a crate::hash_pcs::LigeroProofExt; 2]);
    fn cols_of(out: &crate::resident::model::sound::ModelSoundOutcome) -> Vec<Col<'_>> {
        out.proof
            .layers
            .iter()
            .flat_map(|l| {
                let gl = l.mlp.mlp.gate_logup.as_ref().expect("the bundle runs the committed MLP lookup");
                let lk = &gl.logup;
                [
                    (&gl.silu_comm, [&gl.silu_at_in, &gl.silu_at_b_proof]),
                    (&lk.h0_comm, [&lk.h0_a_proof, &lk.h0_b_proof]),
                    (&lk.h1_comm, [&lk.h1_a_proof, &lk.h1_b_proof]),
                ]
            })
            .collect()
    }
    // Channel B from ONE opening: `v[j] = Σ_i eq_row[i]·M[i][j]`, two base
    // equations per GF(p²) value, solved per column.
    let attack = |v: &[E], m_rows: usize, point: &[E]| -> Option<Vec<B>> {
        let lc = point.len() - m_rows.trailing_zeros() as usize;
        let m_cols = 1usize << lc;
        let eq_row = eq_weights(&point[lc..]);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for part in 0..EXT_DEGREE {
            a.extend((0..m_rows).map(|i| ext_coords(&eq_row[i])[part]));
            b.extend((0..m_cols).map(|j| ext_coords(&v[j])[part]));
        }
        solve(a, b, EXT_DEGREE, m_rows, m_cols)
    };
    let _serial = POINTS_USERS.lock().unwrap_or_else(|e| e.into_inner());
    let run = |acts: bool| {
        crate::hash_pcs::census::POINTS.lock().unwrap().clear();
        crate::hash_pcs::census::arm_points(true);
        let out = prove_private_acts(&prompt_fx(0xD2_6A7E), Profile::PrivateWeights.hiding(), acts);
        crate::hash_pcs::census::arm_points(false);
        // root -> its opening points, in opening order.
        let mut pts: std::collections::HashMap<[u8; 32], Vec<Vec<E>>> = Default::default();
        for (r, p) in std::mem::take(&mut *crate::hash_pcs::census::POINTS.lock().unwrap()) {
            pts.entry(r).or_default().push(p);
        }
        (out, pts)
    };

    // ---- control: the bit OFF --------------------------------------------
    let (open, open_pts) = run(false);
    let open_cols = cols_of(&open);
    assert_eq!(open_cols.len(), 3 * open.proof.layers.len());
    let mut recovered: Vec<Option<Vec<B>>> = Vec::new();
    for (c, ops) in &open_cols {
        assert!(!c.hide && ops.iter().all(|o| o.mask_parts().0.is_none()), "control arm is OPEN");
        let pts = &open_pts[&c.root];
        assert_eq!(pts.len(), 2, "k = 2 openings per commitment");
        let rec = attack(ops[0].v(), ops[0].cols()[0].1.len(), &pts[0]);
        if let Some(msg) = &rec {
            let (_st, rc) =
                MultilinearPcs::<B>::commit_with_pad(&LigeroPcs { queries: T_SHIPPED }, msg, pts[0].len(), 0);
            assert_eq!(rc.root, c.root, "RE-COMMITTING THE RECOVERED COLUMN REPRODUCES THE ROOT");
        }
        recovered.push(rec);
    }
    let direct = recovered.iter().filter(|r| r.is_some()).count();
    assert!(direct > 0, "non-vacuity: one honest proof must hand over at least one column outright");

    // ---- treatment: the bit ON (the SHIPPED bundle) -------------------------
    // The SHIPPED bundle's bit, not a literal: reverting the bundle is a red.
    let (hid, hid_pts) = run(Profile::PrivateWeights.hides_activations());
    assert_eq!(hid.out.response, open.out.response, "a commitment-layer change cannot move the answer");
    let hid_cols = cols_of(&hid);
    assert_eq!(hid_cols.len(), open_cols.len());
    let (mut leaked, mut unpadded) = (0usize, 0usize);
    for (c, ops) in &hid_cols {
        let pts = &hid_pts[&c.root];
        let padded = c.hide && ops.iter().all(|o| o.mask_parts().0.is_some());
        let m_cols = 1usize << lc_split(pts[0].len(), T_SHIPPED);
        if !(padded && ops.iter().all(|o| o.v().len() == m_cols + K_MAX_OPENINGS * T_SHIPPED)) {
            unpadded += 1;
        }
        // The same attack, on the message half of `v`. `h0`/`h1` are functions
        // of `α`, which the other committed columns' pads move, so the
        // treatment's columns are checked against THEIR OWN roots rather than
        // the control's messages: an open root re-derived from the solve is a
        // recovery, and a hiding root cannot be re-derived without its pad.
        let Some(msg) = attack(&ops[0].v()[..m_cols], ops[0].cols()[0].1.len(), &pts[0]) else { continue };
        let (_st, rc) =
            MultilinearPcs::<B>::commit_with_pad(&LigeroPcs { queries: T_SHIPPED }, &msg, pts[0].len(), 0);
        if rc.root == c.root {
            leaked += 1;
        }
    }
    assert_eq!(
        leaked, 0,
        "THE MLP GATE LOGUP IS STILL OPEN UNDER `HidingPolicy::ACTIVATIONS`: {leaked} of {direct} columns \
         recovered bit-exactly from ONE honest proof"
    );
    assert_eq!(unpadded, 0, "(i) every commitment hides, every opening has a mask row and v = m_cols + K·T");
    eprintln!(
        "[M] MLP gate LogUp, gate fixture, private-weights: {} commitments (silu, h0, h1 per layer). Bit \
         OFF: {direct} recovered BIT-EXACTLY from ONE honest opening (root re-derived). Bit ON: every one \
         padded (K·T = {}) with a mask row; the same attack recovers 0.",
        open_cols.len(),
        K_MAX_OPENINGS * T_SHIPPED
    );
}

/// **THE PRICE OF ISSUE #99 D2, IN PROCESS, ALTERNATING, MIN OF 5** — the gate
/// fixture under the SHIPPED `private-weights` bundle (activation bit on), the
/// two arms differing ONLY in the MLP gate LogUp's class: arm 0 forces it OPEN
/// (`MLP_GATE_OPEN_FOR_AB`, the pre-D2 tree), arm 1 is D2. The fixture's
/// columns are `n_vars 14` — no zero-extension, so unlike the wide-exp A/B this
/// is not a ceiling from padding a toy width. `#[ignore]`: timing, run ALONE.
#[test]
#[ignore = "alternating min-of-5 timing A/B: run ALONE with --ignored --nocapture --test-threads=1"]
fn mlp_gate_class_ab_at_the_gate_fixture_min_of_5() {
    use zkml_reduction::resident::mlp::sound::MLP_GATE_OPEN_FOR_AB;
    use zkml_verifier::profile::Profile;
    let _p = zkml_reduction::privacy_profile::ProfileOverride::on(Profile::PrivateWeights);
    let _g = zkml_reduction::cast::CommittedCastOverride::size_gate(4);
    let fx = prompt_fx(0xD2_AB);
    let h = Profile::PrivateWeights.hiding();
    let mut best = [(f64::MAX, f64::MAX, 0usize); 2];
    // The ORDER flips every rep, so neither arm always runs second (warm caches,
    // allocator state, thermals).
    for rep in 0..5 {
        for ai in if rep % 2 == 0 { [0usize, 1] } else { [1, 0] } {
            let b = &mut best[ai];
            MLP_GATE_OPEN_FOR_AB.with(|c| c.set(ai == 0));
            let out = prove_private_acts(&fx, h, true);
            MLP_GATE_OPEN_FOR_AB.with(|c| c.set(false));
            let masked = out.proof.layers[0].mlp.mlp.gate_logup.as_ref().unwrap().silu_at_in.mask_parts().0.is_some();
            assert_eq!(masked, ai == 1, "the arms differ in the MLP gate LogUp's class");
            let bytes = zkml_reduction::proof_wire::proof_to_bytes(&out.proof).len();
            *b = (b.0.min(out.timings.prove), b.1.min(out.timings.verify), bytes);
        }
    }
    let [(p0, v0, b0), (p1, v1, b1)] = best;
    eprintln!(
        "[M] gate fixture (S 64, d_model 128, d_ff 256, L 1), private-weights, alt min-of-5, MLP gate LogUp \
         open -> hiding: PROVE {p0:.4} -> {p1:.4} s ({:.4}x), verify {v0:.4} -> {v1:.4} s ({:.4}x), proof \
         {b0} -> {b1} B ({:+} B, {:.4}x LARGER). Numerator = the D2 (hiding) arm.",
        p1 / p0,
        v1 / v0,
        b1 as i64 - b0 as i64,
        b1 as f64 / b0 as f64
    );
}
