//! **LogUp-GKR** — the lookup argument whose helper is NEVER COMMITTED.
//!
//! `src/logup.rs` is the COMMITTED-helper LogUp: it materialises
//! `h_i = 1/(α − w_i)`, Ligero-commits it as two base columns, and opens it at
//! two points. Every costing this repo has of a "committed argument" — the
//! ~6 µs/element figure, the 44-51× prover-time restatement, Design L's 24
//! columns/element — measures THAT architecture. This module measures a
//! different one, so those verdicts do not transfer.
//!
//! Construction (Haböck ePrint 2022/1530 §3 for the identity; Papini–Haböck
//! 2023/1284 for the GKR form). The identity is unchanged:
//!
//! ```text
//!   Σ_i 1/(α − w_i)  =  Σ_j m_j/(α − t_j)
//! ```
//!
//! but neither side's helper column exists. Each side is evaluated by a
//! **fraction-addition tree**: leaves are (numerator, denominator) pairs —
//! `(1, α − w_i)` on the witness side, `(m_j, α − t_j)` on the table side — and
//! each layer adds its children pairwise with the schoolbook rule
//!
//! ```text
//!   (a, b) + (c, d) = (a·d + c·b,  b·d)
//! ```
//!
//! The root is the exact fraction `(P, Q)` with `P/Q = Σ p_i/q_i`. The prover
//! sends only the two roots; the tree is proven by GKR, one sum-check per layer,
//! top-down. **No inverse is ever taken** (the tree only adds and multiplies),
//! so there is nothing to commit and nothing to open except the witness and the
//! (table-sized) multiplicity column.
//!
//! # The layer relation
//!
//! Index convention is the repo's: variable 0 is the LSB, `fold_ext` folds it
//! first, so the two children of node `x` in layer `k` are entries `2x` and
//! `2x+1` of layer `k+1`, i.e. `p_{k+1}(b, x)` with `b` in variable slot 0.
//!
//! ```text
//!   p_k(x) = p_{k+1}(0,x)·q_{k+1}(1,x) + p_{k+1}(1,x)·q_{k+1}(0,x)
//!   q_k(x) = q_{k+1}(0,x)·q_{k+1}(1,x)
//! ```
//!
//! A claim `(P_k, Q_k)` at `z ∈ E^k` is batched with a fresh `λ` and reduced by
//! ONE degree-3 sum-check over `k` variables:
//!
//! ```text
//!   P_k + λ·Q_k = Σ_x eq(z,x)·[ a0(x)·b1(x) + a1(x)·b0(x) + λ·b0(x)·b1(x) ]
//! ```
//!
//! with `a_b = p_{k+1}(b,·)`, `b_b = q_{k+1}(b,·)`. The prover sends the four
//! finals `a0*, b0*, a1*, b1*`; the verifier checks the sum-check's reduced
//! value against `eq(z,y)·[a0*b1* + a1*b0* + λ·b0*b1*]`, then draws `r` and
//! forms the next claim at `z' = (r, y)`:
//!
//! ```text
//!   P_{k+1} = (1−r)·a0* + r·a1*      Q_{k+1} = (1−r)·b0* + r·b1*
//! ```
//!
//! After `n` layers the claim lands on the LEAF layer, where it is discharged
//! against real data:
//!
//! * witness side: `p_n(ζ) == 1` (all-ones MLE, free) and `q_n(ζ) == α − w(ζ)`,
//!   with `w(ζ)` a Ligero opening of the committed witness column;
//! * table side: `p_n(ζ') == m(ζ')`, a Ligero opening of the committed
//!   multiplicity column, and `q_n(ζ') == α − t(ζ')` where the verifier
//!   evaluates the PUBLIC table's MLE itself (O(table), and the table is small).
//!
//! Finally `P_w·Q_t == P_t·Q_w` ties the two roots, and `Q_w, Q_t ≠ 0` is
//! checked explicitly — see the soundness notes below.
//!
//! # Soundness sketch
//!
//! 1. **Denominators.** `Q_w = Π_i (α − w_i)` and `Q_t = Π_j (α − t_j)` are
//!    exactly the leaf-denominator products, so `Q ≠ 0` ⟺ every leaf
//!    denominator is nonzero, i.e. `α ∉ {w_i} ∪ {t_j}`. The verifier rejects
//!    `Q = 0` on either side; the honest prover returns `None` rather than
//!    emitting a proof (probability ≤ (N+M)/p² ≈ 2^-103 at our sizes). Nothing
//!    in the tree divides, so a zero denominator can never panic or wrap
//!    silently — it can only fail this one check.
//! 2. **The identity.** With all denominators nonzero, `P_w/Q_w = Σ_i 1/(α−w_i)`
//!    and `P_t/Q_t = Σ_j m_j/(α−t_j)` as field elements, and the cross-multiply
//!    equates them. Both sides are rational functions of `α` of numerator degree
//!    < N+M; if the multiset `{w_i}` is not covered with multiplicity `m` by
//!    `{t_j}` the difference is a nonzero rational function, so a uniform
//!    `α ∈ GF(p²)` satisfies it with probability ≤ (N+M)/p².
//!    **This also bounds `m` for free**: equality of rational functions forces
//!    the residue at each pole `t_j` to match, so `m_j` (an arbitrary field
//!    element as far as the verifier knows) must equal the integer count. No
//!    range check on the multiplicity column is needed.
//! 3. **The layers.** Each layer reduction is a sum-check with a degree-3
//!    summand over `k` variables, soundness ≤ 3k/p² per layer, plus the
//!    multilinear-interpolation step `z' = (r, y)` which is exact (it is an
//!    evaluation, not a check). A forged intermediate layer must either break a
//!    sum-check or produce finals inconsistent with the parent claim, both of
//!    which the final tie catches.
//! 4. **Fiat–Shamir order.** Table, witness commitment and multiplicity
//!    commitment are absorbed BEFORE `α`; the roots are absorbed before the
//!    first `λ`; each layer's finals are absorbed before its `r`. Nothing the
//!    verifier is HANDED is used before it is bound — this repo's dominant
//!    defect class.
//!
//! # THE RATE, and the verdict it produces (2026-08-26 re-open)
//!
//! The v2 NO-GO rested on **211 ns/leaf**. Every handicap in that figure was
//! ours rather than LogUp-GKR's, so it was re-measured after fixing all of
//! them. This laptop, 22 threads, arms AND the bare `prove3_ext` floor
//! alternating in ONE process (loadavg moved 3.5 → 16.9 across the session,
//! which inflates absolutes by up to 1.6×; the floor is in the loop so the
//! RATIO survives), minima over reps, loadavg 3.5-4.0 for the quoted rows:
//!
//! ```text
//!                          2^22      2^24
//!   arkworks tree        196.98    205.75   ns/leaf   (the NO-GO's arm)
//!   SPECIALISED tree      85.04     88.02   ns/leaf   2.32× / 2.34×
//!   prove3_ext floor      21.00     21.31   ns/leaf
//!
//!   leaf split at 2^24            ark     spec
//!     arg.ftree.gkr            164.32    45.58   ns/leaf   (6.96× → 1.96× floor)
//!     arg.ftree.wcommit         20.72    19.71
//!     arg.ftree.mult            15.62    15.11
//!     arg.ftree.build           11.74     4.03
//!     arg.ftree.open             1.47     1.42
//! ```
//!
//! The GKR leaf's arc in FLOOR UNITS is **6.96× → 3.7× (specialised field
//! alone) → 1.96×**, against an op-count expectation of ~2.3×. The 6.1-6.5×
//! gap the first report named is closed and slightly overshot. Whole prove is
//! 2.48× better than the 211 ns/leaf the NO-GO used — and the target that
//! would have made the tree competitive was 20-40 ns/leaf, which is **2.1-4.3×
//! below where it landed**.
//!
//! ## wide_exp at L=16, seq 4096 — and a corrected denominator
//!
//! **The brief that re-opened this said "the reveal path's 32.5 ns/element",
//! which does not reconcile with the tree's own primary source.**
//! `RECURSION_SPIKE` §9.4 / `SUBLINEAR_REVEAL_SPIKE` §12 price `arg.wide_exp`
//! at **8.592 × 10⁹ elements** (`H_q·(S² + S)` = 512 instances of 2^24 — the
//! exact shape benched above) whose reveal prove is **929 s**, laptop 22
//! threads. That is **108 ns/element**, not 32.5; 32.5 would imply 2.86 × 10¹⁰
//! elements, 3.33× the element count three documents agree on and 3.33× what
//! `H_q·S²` arithmetically is. The 929 s figure is used here and the 32.5 is
//! not.
//!
//! At 3 leaves/element (the ExpTable spike's blended figure) the tree's
//! discharge is `25.78 × ns/leaf` seconds:
//!
//! ```text
//!   211 ns/leaf (the NO-GO)    5 439 s    5.86× the reveal's 929 s
//!    88 ns/leaf (measured)     2 269 s    2.44×
//!  (1 leaf/element, one-shot ExpTable, same rate:  756 s   0.81×)
//! ```
//!
//! ## The comparison that matters: the SWAP, not the two prove times
//!
//! The tree does not pay the FS absorb of the 64.02 GiB reveal image; the
//! reveal does. The in-tree ledger prices the absorb removed alongside
//! `arg.wide_exp` + `arg.requant` at ~200 s, of which wide_exp's element share
//! is ~133 s. So the swap is `+2 269 s` of tree against `−929 s` of reveal
//! prove and `−133 s` of absorb: **net +1 207 s**, against the L=16 seq 4096
//! denominators of **1 248 s prove-only / 6 753 s prove+witness**:
//!
//! ```text
//!                        prove-only        prove+witness
//!   211 ns/leaf          ×4.51             ×1.65
//!    88 ns/leaf          ×1.97             ×1.18   (+17.9%)
//!   the PCS/committed route  ×77            ×14.3   (SUBLINEAR_REVEAL_SPIKE §12)
//! ```
//!
//! The tree is **39× cheaper on prove-only and 12× cheaper on prove+witness
//! than the only other priced route to eliminating that reveal.**
//!
//! Sensitivity, because the brief's "the FS absorb is 30-41% of PROVE" does not
//! reconcile either — ~200 s on 1 248 s is 16%, and bucket shares are a
//! sequence-length artefact so a percentage with no sequence length cannot be
//! credited. Even at 41% (512 s of absorb credited entirely to wide_exp) the
//! net is +828 s: prove-only ×1.66, prove+witness ×1.12. **The absorb credit is
//! real and second-order; it does not change the sign.**
//!
//! ## The one-shot ExpTable: the cost objection did NOT go away, it MOVED
//!
//! The v2 report re-opened the single `ExpTable[delta]` lookup that
//! `WIDE_EXP_COSTING` §4 had ruled out, on the grounds that its objection — "the
//! table's multiplicity vector travels in the proof, so a 2^24 table = 134 MB
//! per instance" — is a fact about `logup.rs`, which REVEALS that vector, and
//! this module COMMITS it. That is true. It is also not the whole cost.
//!
//! Table sweep, witness 2^22, spec arm, floor in the loop (loadavg ~10, so read
//! the floor units):
//!
//! ```text
//!   log_table   ns/leaf   × floor
//!         12     174.21     4.12
//!         16     198.08     4.73
//!         20     339.74     7.69
//!         22     675.49    15.78     (table = witness size — the one-shot shape)
//! ```
//!
//! Per ELEMENT that is `3 × 3.86 = 11.6` floor-units for three small-table
//! leaves against `1 × 15.3` for one big-table leaf: **the one-shot is 1.3×
//! WORSE**, not 3× better. The leaf split says why — at `log_table = 22`
//! against `= 12`:
//!
//! ```text
//!   arg.ftree.mult      22.68 → 267.77 ns/leaf   (47% of prove)
//!   arg.ftree.gkr       75.10 → 179.23           the table side's OWN tree
//!   arg.ftree.mcommit    0.11 →  26.02           a witness-sized m column
//!   arg.ftree.build      8.89 →  30.88
//! ```
//!
//! A witness-sized table gives the TABLE side a fraction tree the same size as
//! the witness side's — the leaf count halved but the leaves doubled — plus a
//! multiplicity column that now costs a real Ligero commit. The 47% is
//! `logup::multiplicities`' serial HashMap over a 4 M-entry index map; even
//! granting that lever perfectly, the one-shot only reaches ~1.1× better, which
//! is inside the noise of the assumption. **3 leaves against a small table is
//! the right shape, and it is what the verdict above uses.**
//!
//! ## The verdict, in two halves
//!
//! **As pure overhead against the 500× kill line: still NO.** 2 269 s against a
//! 17.21 s whole-step budget is 132× over on wide_exp alone (was 316×). But
//! that line was already blown by 72× at this shape before any tree — prove-only
//! alone is 1 248 s against that same 17.21 s — so it is not the frame that
//! decides anything here.
//!
//! **As reveal elimination: GO — on PROVE TIME and on the extraction channel.
//! NOT on bytes. Read the next paragraph before quoting any ratio from this
//! module.**
//!
//! ## ⚠ THE 5 533× BELOW IS `core_bytes`, WHICH IS NOT THE PROOF (2026-08-28)
//!
//! `core_bytes` is defined at `src/bin/ftree_bench.rs:165-167` as the part that
//! scales with the argument *"**not with the Ligero query budget**"*. It counts
//! two tree roots plus the per-layer finals and round polynomials. **It excludes
//! the Ligero openings, and the openings are 99.05% of the wire.** MEASURED on
//! the live `commit_owned`/`open_ext` path, twice, by two independent agents
//! agreeing to 0.014%:
//!
//! | n_vars | `core_bytes` | `w_open` | `m_open` | TOTAL |
//! |---|---|---|---|---|
//! | 23 | 22 720 | 1 354 510 | 25 632 | **1 402 862** |
//! | 25 | 25 856 | 2 699 392 | 25 152 | **2 750 400** |
//!
//! So the honest per-instance figure is **2.73 MB, not 24 256 B** — the quoted
//! ratio is off by 104× per instance. Compounded with two further denominator
//! slips (per-instance quoted as aggregate, ×3.0; 3 leaves/element when the
//! sound skeleton needs 32, ×10.7) it reached **3 701× optimistic** and was
//! quoted externally as "the proof-size gap is not a research gap". It is one.
//!
//! `w_open` is `Θ(T·√N)` — `16·m_cols + T·8·m_rows + Merkle` at `T = 40`
//! (`zkml-reduction/src/hash_pcs.rs:193-196`), of which the queried columns are
//! 96.8%. No argument redesign escapes it; only a bigger instance (`1/√N`) or a
//! polylog-opening PCS does. `archive:forward-only:603` already stated the ceiling
//! this violates: *"Ligero's fixed T = 40 caps the byte win at ≈6.4× across the
//! four families."*
//!
//! **The honest reveal-elimination numbers**, post-cover (5.771×10⁹ elements —
//! `causal_blocks` is live, so the pre-cover 8.593×10⁹ is not the shape we run),
//! at the two-position table form (2 slots/element, see below) and the largest
//! instance a 175 GiB box fits, `N_inst = 2^27`:
//!
//! * **prove: +6.9% on prove-only** — `1248 − 929 + 1015 s`, i.e. REPLACING the
//!   reveal rather than adding to it. This is the win, and it is large: the
//!   3-leaf shape this module was written for is +97%.
//! * **wire: ~466 MB, 99× under the reveal's FS image and 56× under its wire.**
//!   Real, and not "closes the gap": it hands off to instance batching and a
//!   polylog PCS, both already on the lever table.
//! * **extraction channel: closed**, unchanged — the `s²` reveal is gone
//!   whatever the wire costs.
//!
//! Keep verify sequence-flat and close the Ligero column-extraction channel the
//! reveal image opens. The v2 report's "GO as privacy, reveal→tree ≈
//! cost-neutral" is measured rather than hoped: 1.65× prove+witness became
//! 1.18×.
//!
//! ## What did NOT move, and what is left
//!
//! The GKR leaf is now 1.96× the bare `prove3_ext` floor — an honest sum-check
//! of this shape cannot go much below ~2×, so the remaining levers are outside
//! it. A FREE sum-check would still leave 45.6 ns/leaf: `wcommit` 19.71 (the
//! Ligero commit of the witness column, which an integrated wiring shares with
//! a column the main proof already commits), `mult` 15.11 (a SERIAL HashMap
//! lookup per element in `logup::multiplicities` — production code this branch
//! deliberately does not touch), `build` 4.03, `open` 1.42. Taking the first
//! two would put the tree near 53 ns/leaf ⇒ 1 366 s ⇒ net +304 s ⇒ **×1.24
//! prove-only, ×1.05 prove+witness**.
//!
//! # IT IS WIRED — requant, 2026-09-14, and what that measured
//!
//! The paragraph that stood here said "a production wiring. It is default-off,
//! standalone, called only by its own gates and `src/bin/ftree_bench.rs`". The
//! first family is wired. [`prove_ftree_virtual`] / `verify_ftree_virtual` is
//! the drop-in twin of `committed_cast::prove_logup_virtual_ext` and
//! `committed_cast_logup::verify_logup_virtual_ext` — same inputs, same
//! transcript position, same returned `(ζ, w(ζ))` — and `committed_requant`
//! swaps arms with one `match` behind `ZKML_REQUANT_FTREE`. The cast and
//! `wide_exp` families inherit that seam unchanged; both already build a
//! `μ`-tagged GF(p²) merged table, which is exactly what it takes.
//!
//! **What the wiring measured, and it is NOT what `DISCHARGE_FLOOR.md` §8.6
//! predicted** (`75×` the reveal; that cell divided a whole-argument cost by a
//! lookup-only one, and §9.1 had already refuted the arithmetic). At `n = 2^17`,
//! arms ALTERNATING in one process, min-of-7, five runs
//! (`logs/discharge_floor/creq_ftree_2026-09-14.log`):
//!
//! * **the LOOKUP sub-term: 3.4–4.2× faster** than the committed-helper LogUp;
//! * **the CONSTRAINT SYSTEM: 0.98–1.08×** — a control, and it holds. This
//!   module commits no data column, imposes no constraint and runs no
//!   zero-check, so that half MUST not move, and it does not;
//! * **the family: 1.56–1.71× faster**, against a CEILING of `1.75–1.93×`,
//!   because the lookup is only **43–48 % of requant's committed prove wall**.
//!
//! That 43–48 % is the ceiling on what this module can ever buy that family, and
//! the same fraction is unmeasured for the other two. On BYTES the lookup
//! sub-term is `9.04×` smaller — the revealed multiplicity vector and the
//! helper's four openings, for two roots, one Merkle root and one opening — but
//! it is 18 % of the argument's wire, so the whole proof moves `1.19×`.
//!
//! # On the wire since `wire::VERSION` 16
//!
//! `FTreeVirtualProof` has a codec in `zkml_reduction::proof_wire`, and both
//! lookup-arm enums (`RequantLookup`, `CastLookup`) are written as one
//! discriminant byte then the arm — so a `ZKML_REQUANT_FTREE=1` or
//! `ZKML_CAST_FTREE=1` run verifies OUT of process. The byte is a parse guide,
//! not a policy input: both verifiers refuse the arm their own process did not
//! select. Before v16 an ON run verified in process only.

use crate::goldilocks::{challenge_goldilocks2, eq_weights, lift, Goldilocks as B, Ext as E};
use crate::hash_pcs::{
    LigeroCommitment, LigeroPcs, LigeroProofExt, LigeroProverState, MultilinearPcs,
    MultilinearPcsExt, MultilinearPcsProve,
};
use crate::sumcheck_ext::{
    absorb_ext4, eval_base_at_ext, eval_ext_mle, fold_ext, verify3_ext, Sumcheck3ExtProof,
};
use crate::transcript::Transcript;
use ark_ff::{Field, One, Zero};
use rayon::prelude::*;

/// **The verifier half lives in the boundary crate** — `archive:verifier-boundary`.
/// Re-exported so every call site spells one path, exactly as
/// `committed_requant` does. `FTreeVirtualProof` and [`verify_ftree_virtual`]
/// are the VIRTUAL-witness seam the reveal-elimination families wire through;
/// see that module's doc for what it drops relative to [`FTreeLookupProof`].
pub use zkml_reduction::logup_ftree_verify::{
    absorb_e, verify_ftree_virtual, verify_side, FTreeLayerProof, FTreeSideProof, FTreeVirtualProof,
};

/// Same Ligero query budget as [`crate::logup`]'s — and that is now the
/// protocol's `T`, not a local literal. "The two arms must be compared at the
/// same security" was the right instinct; both arms were being compared at
/// **2^-16.6**, because `0.75^40` is not `2^-40`. See
/// [`zkml_verifier::sound_inference::MIN_PCS_QUERIES`].
use zkml_verifier::sound_inference::MIN_PCS_QUERIES as FTREE_QUERIES;

/// Below this many pairs a round runs serially; rayon's fork overhead dominates
/// the tiny top layers (which is most of them — layer `k` has only 2^k pairs).
///
/// **SWEPT, and it stays at 2^12 — issue #98.** #87 found this constant was a
/// 7.7× pessimisation at its ONE priced site ([`unzip_half`], now on
/// [`PAR_MIN_UNZIP`]); the other five sites have now been priced too, and none
/// of them justifies its own constant. Serial ÷ parallel, laptop, 22 threads,
/// in-process alternating min-of-25, three runs (the spread is across runs):
///
/// ```text
///   site                        primitive                  2^10   2^11   2^12   2^13   2^14   cross
///   reduce3 (:1071)             par_iter.map.reduce  x3     1.23   1.98   2.63   3.50   4.24   2^9.5
///   round_poly_ftree (:603, E)  par_iter.map.reduce  x4     4.06   5.09   5.59   6.25   8.48   <2^10
///   build_tree (:577, E)        par_iter.map.unzip          0.33   0.76   1.34   2.08   2.74   2^11.5
///   Fold2::fold (:1014)         par_iter_mut.for_each       0.17   0.32   0.60   1.23   1.74   2^12.5
///   eq_suffixes (:970)          par_iter.map.collect        0.12   0.34   0.59   1.02   1.46   2^12.9
///   c0_fold (:1136)             par_iter.zip.map.collect    0.17   0.34   0.63   1.18   1.35   2^12.6
/// ```
///
/// **The fixed cost is rayon's; the crossover is the BODY's.** Every one of the
/// six pays the same 22–50 µs per dispatch at 22 threads (3–8 µs at 1), so where
/// a site crosses over is set entirely by how expensive its per-element work is.
/// `reduce3` does ~12 `s_mul`s per index and crosses at 2^9.5; the three
/// elementwise one-pass sites do ONE and cross at 2^12.5–2^12.9. That is also
/// why [`build_tree`]'s `unzip` crosses three octaves BELOW [`unzip_half`]'s
/// despite being the same primitive: arkworks `E` arithmetic is ~10× costlier
/// per element than [`crate::spec_gl`]'s `S`, so the useful work swamps the
/// concatenation sooner. One constant cannot be right for all of them — and it
/// is not — but here is what being wrong costs.
///
/// **THE RESIDUAL IS 0.04 % OF PROVE EITHER WAY, SO NOTHING MOVES.** The three
/// elementwise sites lose 1.25–1.7× at exactly ONE arity, `half = 2^12`, and win
/// from 2^13 up. That arity is hit once per layer (`fold` ×4 operands and
/// `eq_suffixes` for every layer `k ≥ 13`; `c0_fold` once per tree), i.e.
/// `(n−12)·87 µs + 26 µs` per tree — ~1.0 ms at the run's mean `n ≈ 23`. Over
/// the 5 475 `ftree.wit_side` calls of `L=16 × seq 4096` that is **~5.4 s of
/// 2 866.8 s (0.19 %)**, 0.04 % of prove. Symmetrically, `reduce3` crosses at
/// 2^9.5 and leaves 1.33×/1.98× on 2^10/2^11 — ~7.5 s, 0.26 %, the same size in
/// the other direction. Both are three orders of magnitude under the ~10 % an
/// end-to-end A/B on this prover can resolve.
///
/// **The two `E` sites are the ORACLE and are not production.**
/// [`FTreeGpu::DEFAULT`] is [`FTreeArm::Spec`]; [`FTreeArm::Cpu`] is reached only
/// by `ZKML_FTREE_GPU=0` and by the bit-identity gates. #97's rule applies —
/// an oracle that shares the suspect code tests nothing — so they stay put even
/// though `round_poly_ftree` would take a threshold three octaves lower.
///
/// 1-THREAD CONTROL, which is what makes the baseline honest: `reduce3` 0.93–0.98,
/// `build_tree` 0.96–1.01, `round_poly_ftree` 1.00–1.02 — the parallel body costs
/// nothing on one core. The three elementwise sites measure **0.75–0.89**: their
/// parallel bodies are intrinsically 1.1–1.3× slower per element, because rayon's
/// indexed producer does not give the serial slice iterator's bounds-check
/// elision. That penalty, not the fork, is why they cross three octaves late.
const PAR_MIN_PAIRS: usize = 1 << 12;

/// [`unzip_half`]'s own threshold, and it is NOT [`PAR_MIN_PAIRS`].
///
/// `unzip()` is not `collect()`. Rayon's indexed `collect` writes into one
/// preallocated buffer; `unzip` runs two `ParallelExtend`s that build per-thread
/// vectors and concatenate, and that fixed cost is ~35-75 µs regardless of size.
/// MEASURED on this laptop (22 threads), serial ÷ parallel for the strided split
/// a round does, min-of-25:
///
/// ```text
///   half   2^12  2^13  2^14  2^15  2^16  2^17  2^18  2^20  2^22  2^24
///   ratio  0.13  0.17  0.66  1.03  1.62  2.61  3.25  4.29  5.68  6.50
/// ```
///
/// So `PAR_MIN_PAIRS` was a **7.7× pessimisation** at 2^12 for this helper —
/// and it has been live in [`build_tree_spec`] and the leaf path all along. The
/// crossover is 2^15; 2^16 is the first size where the win is unambiguous.
/// `unzip_into_vecs` was tried and is WORSE below 2^22 (the zero-fill it needs
/// pays the first-touch faults the `unzip` path avoids).
///
/// Both branches are index-ordered, so this constant is a SPEED knob only —
/// `the_split_and_the_c0_fold_are_index_ordered` pins that on both sides of it.
const PAR_MIN_UNZIP: usize = 1 << 16;

// ---------------------------------------------------------------------------
// GPU dispatch — OFF by default
// ---------------------------------------------------------------------------

/// Which arm proves a layer's sum-check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FTreeArm {
    /// The host loop in [`prove_layer_cpu`]. The bit-exact oracle, always.
    Cpu,
    /// `gpu_ntt::ftree_layer_sumcheck_gpu` — two lock-step `gl2_sumcheck3.cu`
    /// contexts. Needs `--features cuda_kernels` AND a device.
    Device,
    /// `gpu_ref_models::ftree_layer_model` — the CPU replica of the DEVICE
    /// driver's loop, run through the same dispatch. This is the `absent`
    /// lazy-mirror idiom: it lets the GPU-free suite exercise the decomposition,
    /// the lock-step transcript order and the `a0 = c0 − λ·b0` recovery that the
    /// box exercises against silicon, so the box run's only new job is flipping
    /// [`FTreeArm::Device`] on and re-asserting the same digest.
    Model,
    /// **The whole tree in [`crate::spec_gl`]** — canonical `u64` limbs and a
    /// hand-written Karatsuba instead of arkworks' Montgomery backend, plus the
    /// three structural fixes named in the v2 report (`eq` never materialised as
    /// a folded operand, folds in place, the witness side's constant-1
    /// numerators never multiplied through).
    ///
    /// Unlike [`Device`](FTreeArm::Device) and [`Model`](FTreeArm::Model) this is
    /// NOT a per-layer arm: it owns the tree build and both sides, because the
    /// point is to never cross the representation boundary in a hot loop.
    /// [`FTreeGpu::min_width`] is therefore ignored for it.
    ///
    /// Bit-identical to [`Cpu`](FTreeArm::Cpu) — same round polys, same finals,
    /// same FS digest — and gated as such. Field arithmetic is exact, so this is
    /// a guarantee, not a hope: only the REPRESENTATION differs.
    Spec,
    /// [`Spec`](FTreeArm::Spec) with layers of width ≥ [`FTreeGpu::min_width`]
    /// on the FUSED kernel `cuda/gl2_ftree_layer.cu` — ONE context, ONE round
    /// launch, ONE fold launch, three evaluation points, `eq` as a per-round
    /// weight. Needs `--features cuda_kernels` AND a device.
    SpecDevice,
    /// [`SpecDevice`](FTreeArm::SpecDevice)'s ungated lazy mirror: the same
    /// driver loop against [`FtModel`], the host implementation of the kernel's
    /// contract. Runs on every build so the box only has to flip the arm.
    SpecModel,
}

/// The minimum LAYER WIDTH (`2^k` fractions) that goes to the arm.
///
/// `2^13`, matching the existing host-prover offload gate in
/// `sumcheck_ext::prove_batch_instances_ext` (`m·2^n >= 1<<13`) — the same
/// question (is this host-operand sum-check big enough to pay 6 H→D uploads and
/// 2 kernel launches + 2 syncs per round?) at the same scale. Below it the CPU
/// round is already fully parallel (`PAR_MIN_PAIRS = 2^12`), so the device is
/// racing rayon on a buffer that fits in L2.
///
/// The threshold costs almost nothing: layer `k` does `2^k − 1` pair-visits, so
/// the layers held back total `2^13` visits against the tree's `2^n`. At the
/// bench's sizes that is **99.22% (2^20) / 99.80% (2^22) / 99.95% (2^24)** of
/// all layer work on the device — pinned by
/// [`tests::the_gpu_arm_dispatches_only_the_bottom_layers`]. The TABLE side
/// (2^12 entries at the live wide-exp shape) never clears it at all, which is
/// correct: it is table-sized by construction.
pub const FTREE_GPU_MIN_WIDTH: usize = 1 << 13;

/// The layer dispatch decision: which arm, from what width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FTreeGpu {
    pub arm: FTreeArm,
    pub min_width: usize,
}

impl FTreeGpu {
    /// The arkworks-`E` tree — no device, and no specialised representation.
    /// **The bit-exact ORACLE, not the default**: every arm gate proves itself
    /// against this shape, and `ZKML_FTREE_GPU=0` selects it explicitly.
    pub const OFF: Self = Self { arm: FTreeArm::Cpu, min_width: usize::MAX };

    /// **THE PRODUCTION DEFAULT.** [`FTreeArm::Spec`] with `min_width` at
    /// `usize::MAX`, i.e. no per-layer dispatch — the host spec tree and
    /// nothing else. It is bit-identical to [`OFF`](Self::OFF) by gate
    /// ([`tests::the_spec_arm_is_bit_identical_to_the_cpu_arm`], and again above
    /// `PAR_MIN_PAIRS`), so this switches the REPRESENTATION and nothing the
    /// verifier can observe.
    ///
    /// It is the default because [`FTreeArm::Cpu`] pays 96 B/leaf resident
    /// against this arm's 64 — the arkworks arm stores the leaf layer plus an
    /// `N`-element all-ones numerator that `Leaf` never materialises — and the
    /// instance size the tree can fit is the only lever on aggregate wire with
    /// the right exponent (`Total_leaves·C/√N_inst`). MEASURED at `2^24`, table
    /// `2^12`, 6 threads: `logs/ftree_rss/ftree_rss_2026-08-31_laptop.tsv`.
    pub const DEFAULT: Self = Self { arm: FTreeArm::Spec, min_width: usize::MAX };

    /// `ZKML_FTREE_GPU` = `0` (the arkworks oracle) / `1` (device) / `2` (the
    /// CPU model of the device loop) / `3` `4` `5` (spec, fused device, fused
    /// model); anything else, including unset, is [`DEFAULT`](Self::DEFAULT).
    /// `ZKML_FTREE_GPU_MIN` overrides
    /// [`FTREE_GPU_MIN_WIDTH`] (the bench sweeps it; production does not set it).
    pub fn from_env() -> Self {
        Self::from_vars(
            std::env::var("ZKML_FTREE_GPU").ok().as_deref(),
            std::env::var("ZKML_FTREE_GPU_MIN").ok().as_deref(),
        )
    }

    /// The pure half of [`from_env`], so the gate for it does not have to mutate
    /// process-global state under a parallel test runner.
    pub fn from_vars(mode: Option<&str>, min: Option<&str>) -> Self {
        let arm = match mode {
            Some("0") => return Self::OFF,
            Some("1") => FTreeArm::Device,
            Some("2") => FTreeArm::Model,
            Some("3") => FTreeArm::Spec,
            Some("4") => FTreeArm::SpecDevice,
            Some("5") => FTreeArm::SpecModel,
            _ => return Self::DEFAULT,
        };
        let min_width = min.and_then(|s| s.parse().ok()).unwrap_or(FTREE_GPU_MIN_WIDTH);
        Self { arm, min_width }
    }

    /// Does this arm run the specialised (canonical-limb) tree at all?
    pub fn is_spec(&self) -> bool {
        matches!(self.arm, FTreeArm::Spec | FTreeArm::SpecDevice | FTreeArm::SpecModel)
    }

    /// Does layer `k` (width `2^k`) go to a PER-LAYER arm? False for
    /// [`FTreeArm::Spec`], whose whole point is that the host loop IS the arm.
    pub fn dispatches(&self, k: usize) -> bool {
        !matches!(self.arm, FTreeArm::Cpu | FTreeArm::Spec) && (1usize << k) >= self.min_width
    }
}

/// A self-contained LogUp-GKR lookup proof. Note what is ABSENT: no helper
/// commitment, no helper openings, no per-site padded slot table.
pub struct FTreeLookupProof {
    pub w_comm: LigeroCommitment,
    pub m_comm: LigeroCommitment,
    pub wit: FTreeSideProof,
    pub tab: FTreeSideProof,
    /// `w(ζ)` — the witness column at the witness tree's leaf point.
    pub w_at: E,
    pub w_at_proof: LigeroProofExt,
    /// `m(ζ')` — the multiplicity column at the table tree's leaf point.
    pub m_at: E,
    pub m_at_proof: LigeroProofExt,
}

// ---------------------------------------------------------------------------
// Table padding
// ---------------------------------------------------------------------------

/// Pad `(table, m)` to a power-of-two length. Padding entries carry
/// multiplicity **0**, so they contribute `0/(α − t_pad)` — nothing — while
/// keeping the denominator nonzero. Duplicating an existing table value is
/// sound: equality of the two rational functions constrains the TOTAL residue
/// at each distinct value, and the duplicates all have `m = 0`.
///
/// Padding with `B::zero()` would be equally sound; the first table entry is
/// used so a table that legitimately contains 0 needs no special case.
fn pad_table(table: &[B], m: &[u64]) -> (Vec<B>, Vec<B>) {
    debug_assert_eq!(table.len(), m.len());
    let padded = table.len().next_power_of_two();
    let filler = table[0];
    let mut t = Vec::with_capacity(padded);
    let mut mm = Vec::with_capacity(padded);
    t.extend_from_slice(table);
    mm.extend(m.iter().map(|&x| B::from(x)));
    t.resize(padded, filler);
    mm.resize(padded, B::zero());
    (t, mm)
}

// ---------------------------------------------------------------------------
// The fraction tree
// ---------------------------------------------------------------------------

/// Build the fraction-addition tree bottom-up. `out[k]` is layer `k`
/// (`2^k` fractions); `out[n]` is the leaf layer, `out[0]` the root.
///
/// **Memory law**: `Σ_k 2^k = 2N − 1` fractions, i.e. `~4N` extension elements,
/// `64·N` bytes. GKR runs top-down over layers the build produced bottom-up, so
/// every layer must be resident (or recomputed). See the tiled-S² note in the
/// report.
fn build_tree(p_leaf: Vec<E>, q_leaf: Vec<E>) -> Vec<(Vec<E>, Vec<E>)> {
    let n = p_leaf.len().trailing_zeros() as usize;
    let mut layers: Vec<(Vec<E>, Vec<E>)> = vec![(Vec::new(), Vec::new()); n + 1];
    layers[n] = (p_leaf, q_leaf);
    for k in (0..n).rev() {
        let (cp, cq) = &layers[k + 1];
        let half = 1usize << k;
        let body = |x: usize| {
            let (a, b) = (cp[2 * x], cq[2 * x]);
            let (c, d) = (cp[2 * x + 1], cq[2 * x + 1]);
            (a * d + c * b, b * d)
        };
        let (p, q): (Vec<E>, Vec<E>) = if half >= PAR_MIN_PAIRS {
            (0..half).into_par_iter().map(body).unzip()
        } else {
            (0..half).map(body).unzip()
        };
        layers[k] = (p, q);
    }
    layers
}

/// Round polynomial of `Σ_x eq(x)·[a0·b1 + a1·b0 + λ·b0·b1]`, evaluated at
/// X = 0,1,2,3. Degree 3: `eq` is multilinear, the bracket is degree 2.
fn round_poly_ftree(eq: &[E], a0: &[E], b0: &[E], a1: &[E], b1: &[E], lam: E) -> [E; 4] {
    let half = eq.len() / 2;
    let body = |j: usize| {
        // Linear extrapolation of each operand to X = 0,1,2,3.
        let ext = |v: &[E]| {
            let (v0, v1) = (v[2 * j], v[2 * j + 1]);
            let d = v1 - v0;
            let v2 = v1 + d;
            [v0, v1, v2, v2 + d]
        };
        let (e, x0, y0, x1, y1) = (ext(eq), ext(a0), ext(b0), ext(a1), ext(b1));
        let t = |i: usize| e[i] * (x0[i] * y1[i] + x1[i] * y0[i] + lam * (y0[i] * y1[i]));
        (t(0), t(1), t(2), t(3))
    };
    let (s0, s1, s2, s3) = if half >= PAR_MIN_PAIRS {
        (0..half).into_par_iter().map(body).reduce(
            || (E::zero(), E::zero(), E::zero(), E::zero()),
            |(a, b, c, d), (w, x, y, z)| (a + w, b + x, c + y, d + z),
        )
    } else {
        let (mut s0, mut s1, mut s2, mut s3) = (E::zero(), E::zero(), E::zero(), E::zero());
        for j in 0..half {
            let (p0, p1, p2, p3) = body(j);
            s0 += p0;
            s1 += p1;
            s2 += p2;
            s3 += p3;
        }
        (s0, s1, s2, s3)
    };
    [s0, s1, s2, s3]
}

/// De-interleave a layer of `2^(k+1)` values into its even (`b = 0`) and odd
/// (`b = 1`) halves — `f(0, ·)` and `f(1, ·)` under the LSB-first convention.
fn split_lsb(v: &[E]) -> (Vec<E>, Vec<E>) {
    let half = v.len() / 2;
    let mut a = Vec::with_capacity(half);
    let mut b = Vec::with_capacity(half);
    for x in 0..half {
        a.push(v[2 * x]);
        b.push(v[2 * x + 1]);
    }
    (a, b)
}

/// The host layer loop: `k` rounds of the degree-3 sum-check over
/// `eq·[a0·b1 + a1·b0 + λ·b0·b1]`. THE ORACLE — every other arm is asserted
/// bit-identical to this. Returns `(round_polys, y, a0(y), b0(y), a1(y), b1(y))`.
#[allow(clippy::too_many_arguments)]
fn prove_layer_cpu(
    k: usize,
    mut eq: Vec<E>,
    mut a0: Vec<E>,
    mut b0: Vec<E>,
    mut a1: Vec<E>,
    mut b1: Vec<E>,
    lam: E,
    claim_p: E,
    claim_q: E,
    transcript: &mut Transcript,
) -> (Vec<[E; 4]>, Vec<E>, E, E, E, E) {
    let mut round_polys = Vec::with_capacity(k);
    let mut y = Vec::with_capacity(k);
    for round in 0..k {
        let rp = round_poly_ftree(&eq, &a0, &b0, &a1, &b1, lam);
        // The sum-check's OWN claim check, mirrored prover-side: round 0's
        // p(0)+p(1) is the whole sum, which must be the parent's batched
        // claim. (Comparing the parent claim to the FINAL point evaluation
        // instead — the natural-looking assert — is wrong: a sum-check
        // reduces a sum to a point value, it does not preserve it.)
        debug_assert!(round != 0 || rp[0] + rp[1] == claim_p + lam * claim_q,
            "layer {k}: round-0 sum must equal the parent claim");
        zkml_reduction::sumcheck_form_b::absorb_round4(transcript, &rp);
        let r = challenge_goldilocks2(transcript);
        eq = fold_ext(&eq, r);
        a0 = fold_ext(&a0, r);
        b0 = fold_ext(&b0, r);
        a1 = fold_ext(&a1, r);
        b1 = fold_ext(&b1, r);
        round_polys.push(rp);
        y.push(r);
    }
    (round_polys, y, a0[0], b0[0], a1[0], b1[0])
}

/// The non-CPU arms. `None` — and the transcript UNTOUCHED — whenever the arm
/// cannot run, so the caller falls through to [`prove_layer_cpu`].
///
/// Both arms drive the same decomposition (`c0 = a0 + λ·b0`, two lock-step
/// degree-3 product sum-checks); see `gpu_ref_models::ftree_layer_model` for why
/// that needs no new CUDA.
#[allow(clippy::too_many_arguments)]
fn prove_layer_arm(
    arm: FTreeArm,
    eq: &[E],
    a0: &[E],
    b0: &[E],
    a1: &[E],
    b1: &[E],
    lam: E,
    transcript: &mut Transcript,
) -> Option<(Vec<[E; 4]>, Vec<E>, E, E, E, E)> {
    match arm {
        // The spec arms never reach here: `prove_ftree_lookup_arm` branches on
        // `is_spec()` first, and `dispatches` is false for `Spec`. The match
        // stays exhaustive rather than falling into a `_` that would silently
        // swallow a future arm.
        FTreeArm::Cpu | FTreeArm::Spec => None,
        FTreeArm::SpecDevice | FTreeArm::SpecModel => {
            unreachable!("spec arms are routed by prove_side_spec, not prove_layer_arm")
        }
        FTreeArm::Model => {
            Some(crate::gpu_ref_models::ftree_layer_model(eq, a0, b0, a1, b1, lam, transcript))
        }
        FTreeArm::Device => {
            #[cfg(feature = "cuda_kernels")]
            {
                let mut _dp = crate::gpu_dispatch::Probe::new("arg.ftree.gkr");
                return _dp.attempt(crate::gpu_ntt::ftree_layer_sumcheck_gpu(
                    eq, a0, b0, a1, b1, lam, transcript,
                ));
            }
            #[cfg(not(feature = "cuda_kernels"))]
            {
                // Asked for the device on a build that carries no kernel. Count
                // it — a run that silently fell through to the host must not be
                // indistinguishable from one that never asked.
                crate::gpu_dispatch::record_outcome(
                    "arg.ftree.gkr",
                    crate::gpu_dispatch::Outcome::KernelAbsent,
                );
                None
            }
        }
    }
}

/// Prove one side's whole tree, top-down. Returns the side proof and the leaf
/// claim `(ζ, p_n(ζ), q_n(ζ))` the caller must discharge against real data.
///
/// **Layer `k+1` is TAKEN, not borrowed.** GKR walks `k = 0..n`, so it reaches
/// the (dominant) leaf layer LAST and every layer above it is dead the moment
/// its sum-check ends. Borrowing the whole tree to the bottom put the peak at
/// the widest layer — `3N` of tree, plus the `N`-element de-interleaved copy of
/// the leaf layer, plus `N/2` of eq and `N/2` of fold scratch: `5N` extension
/// elements. Taking each layer and dropping it the instant it has been
/// de-interleaved moves the peak to the BUILD, whose peak is the tree alone.
///
/// Measured, both arms, `logs/ftree_rss/ftree_rss_2026-08-31_laptop.tsv`:
/// 112.19 → 80.19 B/leaf on the `S` twin and 147.45 → 96.16 here, at `2^24` —
/// exactly the `2N` elements the model predicts. Time is unchanged: the
/// floor-normalised rate moved 2.01 → 2.04, inside the noise of a laptop at
/// loadavg 21-33.
fn prove_side(
    layers: &mut [(Vec<E>, Vec<E>)],
    transcript: &mut Transcript,
    gpu: FTreeGpu,
) -> (FTreeSideProof, Vec<E>, E, E) {
    let n = layers.len() - 1;
    let (root_p, root_q) = (layers[0].0[0], layers[0].1[0]);
    absorb_e(transcript, &[root_p, root_q]);

    let mut z: Vec<E> = Vec::new();
    let (mut claim_p, mut claim_q) = (root_p, root_q);
    let mut out = Vec::with_capacity(n);

    for k in 0..n {
        let lam = challenge_goldilocks2(transcript);
        let (cp, cq) = std::mem::take(&mut layers[k + 1]);
        let (a0, a1) = split_lsb(&cp);
        drop(cp);
        let (b0, b1) = split_lsb(&cq);
        drop(cq);
        let eq = eq_weights(&z);
        debug_assert_eq!(eq.len(), 1usize << k);

        // The arm is tried BEFORE the first transcript write of the round loop
        // and returns `None` without touching it, so the fall-through is clean.
        let armed = if gpu.dispatches(k) {
            prove_layer_arm(gpu.arm, &eq, &a0, &b0, &a1, &b1, lam, transcript)
        } else {
            None
        };
        let (round_polys, y, fa0, fb0, fa1, fb1) = match armed {
            Some(v) => v,
            None => prove_layer_cpu(k, eq, a0, b0, a1, b1, lam, claim_p, claim_q, transcript),
        };
        debug_assert!(
            k != 0 || claim_p + lam * claim_q == fa0 * fb1 + fa1 * fb0 + lam * (fb0 * fb1),
            "layer 0 has no sum-check rounds, so the tie IS the whole reduction"
        );

        absorb_e(transcript, &[fa0, fb0, fa1, fb1]);
        let r = challenge_goldilocks2(transcript);
        claim_p = fa0 + r * (fa1 - fa0);
        claim_q = fb0 + r * (fb1 - fb0);
        // z' = (r, y): `r` is variable 0 of layer k+1, `y` are variables 1..k.
        let mut z_next = Vec::with_capacity(k + 1);
        z_next.push(r);
        z_next.extend_from_slice(&y);
        z = z_next;

        out.push(FTreeLayerProof {
            sc: Sumcheck3ExtProof { round_polys },
            a0: fa0,
            b0: fb0,
            a1: fa1,
            b1: fb1,
        });
    }

    (FTreeSideProof { root_p, root_q, layers: out }, z, claim_p, claim_q)
}

// ---------------------------------------------------------------------------
// THE SPECIALISED ARM — same algebra, different representation.
//
// Every function below is the twin of one above it with `E` replaced by
// `spec_gl::S`. Field arithmetic is exact, so "twin" means BIT-IDENTICAL, and
// `the_spec_arm_is_bit_identical_to_the_cpu_arm` pins it on every build.
//
// The only crossings of the representation boundary are O(rounds), not O(N):
// the four round-poly evaluations that get absorbed, the challenge that comes
// back, and the four finals.
// ---------------------------------------------------------------------------

use crate::spec_gl::{self as sg, S};

/// One layer's tree data, plus the one structural fact the generic code cannot
/// see: on the WITNESS side the leaf numerators are all 1.
///
/// When `ones_leaf` is set, `layers[n].0` is EMPTY — the all-ones vector is
/// never materialised, never split, never folded and never multiplied through.
/// That vector is `N` extension elements (67 MiB at 2^22) and the layer above it
/// is HALF the tree's total pair-visits, so this is not a micro-optimisation.
pub(crate) struct SpecTree<'a> {
    /// `layers[n]` is ALWAYS empty — see [`Leaf`].
    pub(crate) layers: Vec<(Vec<S>, Vec<S>)>,
    pub(crate) leaf: Leaf<'a>,
}

/// **The leaf layer is never stored.** `q_n[i] = α − base[i]` is one
/// subtraction and `p_n[i] = num[i]` one limb-widening, both from a BASE-field
/// column (8 B/element) the prover is holding anyway because the PCS committed
/// it. Materialising them costs `2^n` (witness) or `2·2^n` (table) extension
/// elements — 16 B/leaf — and [`prove_side_spec`] then reads them STRIDED at
/// `k = n−1`, so the de-interleaving copy disappears with them.
///
/// Measured on top of the take-and-drop above, spec arm at `2^24`:
/// 80.19 → 64.20 B/leaf, `logs/ftree_rss/ftree_rss_2026-08-31_laptop.tsv`.
/// That lands the tree side on its floor for this operand layout: the three
/// remaining high-water moments — build end (`2N` of stored tree), `k = n−2`
/// (source `N` + its split `N`) and `k = n−1` (operands `N` + eq `N/2` + fold
/// scratch `N/2`) — are all exactly `2N`, so no further layer of the tree can
/// be dropped for a win. What is left is the PCS: `w` + Ligero `msg` +
/// `encoded_col` are the other 32 B/leaf.
///
/// `num = None` is the WITNESS side's all-ones numerator: the bottom layer's
/// `p_{n−1}(x) = 1·q(1,x) + 1·q(0,x)` is two ADDS where the generic body does
/// two multiplies, and `round_h_ones` needs no `a` operand at all.
#[derive(Clone, Copy)]
pub(crate) struct Leaf<'a> {
    pub(crate) base: LeafBase<'a>,
    pub(crate) num: Option<&'a [B]>,
    pub(crate) alpha: S,
}

/// The looked-up column, BASE or GF(p²)-valued.
///
/// The base form is [`prove_ftree_lookup`]'s: 8 B/element, one subtraction and
/// one limb-widening to make a leaf denominator. The EXT form is the virtual
/// seam's — a merged range lookup's witness is `col[c] + μ·tag`, which is
/// GF(p²)-valued by construction (`committed_requant::merged_table` explains why
/// `μ` may not be base-field: over GF(p) the fold's collision term would be
/// `2^-47.4` and would bind the whole proof). It costs 16 B/element of leaf
/// source and one `to_s` per leaf; nothing above the leaf layer changes, because
/// every layer of the tree was already `S`.
#[derive(Clone, Copy)]
pub(crate) enum LeafBase<'a> {
    Base(&'a [B]),
    Ext(&'a [E]),
    /// **P5 (#109): the two-slot folded witness, never materialised.** Leaf `i`
    /// is `lo[i] + λ·t0[i]` for `i < n` and `hi[i−n] + μ` above — exactly
    /// `committed_wide_exp::lookup_witness_elem` (element side, columns
    /// `C_LO/C_T0/C_HI`) and `lookup_witness_row` (row side, `SM_LO/SM_T0/SM_HI`),
    /// which stay as the oracle
    /// (`the_virtual_leaf_layer_is_the_materialised_leaves_position_for_position`).
    /// Same leaf VALUES, same leaf COUNT `2n`; only the `2n × 16 B` vector is gone.
    Folded { lo: &'a [B], t0: &'a [B], hi: &'a [B], lambda: S, mu: S },
}

impl LeafBase<'_> {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            LeafBase::Base(v) => v.len(),
            LeafBase::Ext(v) => v.len(),
            LeafBase::Folded { lo, .. } => 2 * lo.len(),
        }
    }

    /// Leaf value `i`, canonical — so it is bit-equal to `to_s` of the
    /// arkworks value the oracle computes.
    #[inline]
    pub(crate) fn val(&self, i: usize) -> S {
        match *self {
            LeafBase::Base(b) => sg::base_s(sg::to_u64(b[i])),
            LeafBase::Ext(e) => sg::to_s(e[i]),
            LeafBase::Folded { lo, t0, hi, lambda, mu } => {
                let n = lo.len();
                if i < n {
                    let mut s = sg::s_scale(lambda, sg::to_u64(t0[i]));
                    s[0] = sg::add(sg::to_u64(lo[i]), s[0]);
                    s
                } else {
                    let mut s = mu;
                    s[0] = sg::add(sg::to_u64(hi[i - n]), mu[0]);
                    s
                }
            }
        }
    }
}

impl Leaf<'_> {
    #[inline]
    pub(crate) fn q(&self, i: usize) -> S {
        sg::s_sub(self.alpha, self.base.val(i))
    }
    #[inline]
    pub(crate) fn p(&self, i: usize) -> S {
        self.num.map_or(sg::ONE, |m| sg::base_s(sg::to_u64(m[i])))
    }
    pub(crate) fn ones(&self) -> bool {
        self.num.is_none()
    }
}

/// The public view of a [`LeafBase`] for the 1:1 port's K4 and A3 twins
/// (hooks H4, H6b), field by field.
#[cfg(feature = "cuda_kernels")]
fn leaf_src_view<'a>(b: &LeafBase<'a>) -> crate::gpu1to1::k4::LeafSrc<'a> {
    use crate::gpu1to1::k4::LeafSrc;
    match *b {
        LeafBase::Base(v) => LeafSrc::Base(v),
        LeafBase::Ext(v) => LeafSrc::Ext(v),
        LeafBase::Folded { lo, t0, hi, lambda, mu } => LeafSrc::Folded { lo, t0, hi, lambda, mu },
    }
}

/// The public view of a [`Leaf`] (hook H4).
#[cfg(feature = "cuda_kernels")]
fn leaf_view<'a>(l: &Leaf<'a>) -> crate::gpu1to1::k4::LeafView<'a> {
    crate::gpu1to1::k4::LeafView { src: leaf_src_view(&l.base), num: l.num, alpha: l.alpha }
}

/// Split a layer of `2^(k+1)` pairs into its even/odd halves in parallel.
#[inline]
pub(crate) fn unzip_half<F: Fn(usize) -> (S, S) + Sync + Send>(half: usize, body: F) -> (Vec<S>, Vec<S>) {
    if half >= PAR_MIN_UNZIP {
        (0..half).into_par_iter().map(body).unzip()
    } else {
        (0..half).map(body).unzip()
    }
}

/// [`build_tree`] over `S`, starting one level UP: layer `n−1` comes straight
/// from [`Leaf`] with a strided read, so the `2^n`-element leaf layer is never
/// allocated and `layers[n]` stays empty.
pub(crate) fn build_tree_spec(leaf: Leaf<'_>) -> SpecTree<'_> {
    if let Some(layers) =
        crate::gpu1to1_hook!(K4, "H4:k4.build", crate::gpu1to1::k4::hook_build(&leaf_view(&leaf)))
    {
        return SpecTree { layers, leaf };
    }
    let n = leaf.base.len().trailing_zeros() as usize;
    let ones = leaf.ones();
    let mut layers: Vec<(Vec<S>, Vec<S>)> = vec![(Vec::new(), Vec::new()); n + 1];
    for k in (0..n).rev() {
        let half = 1usize << k;
        let next = if k + 1 == n {
            unzip_half(half, |x| {
                let (b, d) = (leaf.q(2 * x), leaf.q(2 * x + 1));
                let p = if ones {
                    sg::s_add(d, b)
                } else {
                    sg::s_mul_add_mul(leaf.p(2 * x), d, leaf.p(2 * x + 1), b)
                };
                (p, sg::s_mul(b, d))
            })
        } else {
            let (cp, cq) = &layers[k + 1];
            unzip_half(half, |x| {
                let (b, d) = (cq[2 * x], cq[2 * x + 1]);
                (sg::s_mul_add_mul(cp[2 * x], d, cp[2 * x + 1], b), sg::s_mul(b, d))
            })
        };
        layers[k] = next;
    }
    SpecTree { layers, leaf }
}

/// **`eq` is not an operand.** `suf[s] = eq(z[k−s..k], ·)`, length `2^s`.
///
/// The folded eq array at round `j` is *exactly* `c_j · eq(z[j..k], ·)` for a
/// scalar `c_j` — a fold multiplies the whole tensor by one factor and drops one
/// coordinate, it does not mix entries. So eq never has to be a fifth folded,
/// extrapolated, multiplied-through array: the round polynomial factors as
///
/// ```text
///   p_j(X) = c_j · L_j(X) · H_j(X),   L_j(X) = (1−z_j)(1−X) + z_j·X
/// ```
///
/// with `H_j(X) = Σ_{x'} suf[k−1−j][x']·G(X, x')` of degree 2. Same transcript
/// — `p_j` is still emitted at X = 0,1,2,3 — for one fewer operand, one fewer
/// fold per round, and three point-evaluations of the bracket instead of four.
///
/// Total cost `Σ_s 2^s = 2^k − 1` multiplies and the same `2^k` elements of
/// storage the single `eq_weights` tensor it replaces used, but paid ONCE per
/// layer instead of re-folded every round.
pub(crate) fn eq_suffixes(z: &[S]) -> Vec<Vec<S>> {
    let k = z.len();
    let mut out: Vec<Vec<S>> = Vec::with_capacity(k.max(1));
    out.push(vec![sg::ONE]);
    for s in 1..k {
        let zi = z[k - s];
        let om = sg::s_sub(sg::ONE, zi);
        let prev = &out[s - 1];
        let len = 1usize << s;
        let body = |m: usize| sg::s_mul(if m & 1 == 1 { zi } else { om }, prev[m >> 1]);
        let cur: Vec<S> = if len >= PAR_MIN_PAIRS {
            (0..len).into_par_iter().map(body).collect()
        } else {
            (0..len).map(body).collect()
        };
        out.push(cur);
    }
    out
}

/// A multilinear operand plus the scratch it folds into, so no round allocates.
///
/// Round `j` of layer `k` used to `collect()` a fresh `2^(k−j−1)`-element `Vec`
/// per operand; summed over the tree that is `4·2^n` elements of fresh
/// allocation — first-touch page faults on ~500 MiB at 2^22, for buffers that
/// die one round later. Two buffers per operand, swapped, cost `1.5·2^k` once.
///
/// Not in place: the fold reads `2i, 2i+1` and writes `i`, so a parallel
/// in-place pass races (thread A writing `v[5]` against thread B reading it as
/// `v[2·2+1]`). Ping-pong is the lazy correct answer.
pub(crate) struct Fold2 {
    pub(crate) cur: Vec<S>,
    pub(crate) nxt: Vec<S>,
    pub(crate) len: usize,
}

impl Fold2 {
    pub(crate) fn new(v: Vec<S>) -> Self {
        let n = v.len();
        Self { nxt: vec![sg::ZERO; n / 2], cur: v, len: n }
    }

    #[inline]
    pub(crate) fn get(&self) -> &[S] {
        &self.cur[..self.len]
    }

    pub(crate) fn fold(&mut self, r: S) {
        let half = self.len / 2;
        let src = &self.cur[..self.len];
        let dst = &mut self.nxt[..half];
        let body = |(k, o): (usize, &mut S)| {
            *o = sg::s_add(src[2 * k], sg::s_mul(r, sg::s_sub(src[2 * k + 1], src[2 * k])));
        };
        if half >= PAR_MIN_PAIRS {
            dst.par_iter_mut().enumerate().for_each(body);
        } else {
            dst.iter_mut().enumerate().for_each(body);
        }
        std::mem::swap(&mut self.cur, &mut self.nxt);
        self.len = half;
    }
}

/// `H(X) = Σ_{x'} t[x']·(c0(X)·b1(X) + a1(X)·b0(X))` at X = 0,1,2.
///
/// `c0 = a0 + λ·b0` is formed ONCE per layer and folded like any other operand
/// (folding is linear, so `fold(c0) = fold(a0) + λ·fold(b0)`), which turns the
/// three-product bracket `a0·b1 + a1·b0 + λ·b0·b1` into a two-product one. Same
/// identity the device arm's two-context decomposition uses; `a0(y)` is
/// recovered as `c0(y) − λ·b0(y)` at the end.
pub(crate) fn round_h(t: &[S], c0: &[S], b0: &[S], a1: &[S], b1: &[S]) -> [S; 3] {
    let half = t.len();
    let body = |j: usize| {
        let ext = |v: &[S]| {
            let (v0, v1) = (v[2 * j], v[2 * j + 1]);
            [v0, v1, sg::s_add(v1, sg::s_sub(v1, v0))]
        };
        let (x0, y0, x1, y1) = (ext(c0), ext(b0), ext(a1), ext(b1));
        let w = t[j];
        let h = |i: usize| sg::s_mul(w, sg::s_mul_add_mul(x0[i], y1[i], x1[i], y0[i]));
        (h(0), h(1), h(2))
    };
    reduce3(half, body)
}

/// [`round_h`] for the WITNESS side's bottom layer, where `a0 ≡ a1 ≡ 1` (a fold
/// of a constant vector is that constant, so it stays true every round). The
/// bracket collapses to `b0 + b1 + λ·b0·b1` and the two `a` arrays do not exist.
pub(crate) fn round_h_ones(t: &[S], b0: &[S], b1: &[S], lam: S) -> [S; 3] {
    let half = t.len();
    let body = |j: usize| {
        let ext = |v: &[S]| {
            let (v0, v1) = (v[2 * j], v[2 * j + 1]);
            [v0, v1, sg::s_add(v1, sg::s_sub(v1, v0))]
        };
        let (y0, y1) = (ext(b0), ext(b1));
        let w = t[j];
        let h = |i: usize| {
            sg::s_mul(
                w,
                sg::s_add(sg::s_add(y0[i], y1[i]), sg::s_mul(lam, sg::s_mul(y0[i], y1[i]))),
            )
        };
        (h(0), h(1), h(2))
    };
    reduce3(half, body)
}

#[inline]
pub(crate) fn reduce3<F: Fn(usize) -> (S, S, S) + Sync + Send>(half: usize, body: F) -> [S; 3] {
    let (s0, s1, s2) = if half >= PAR_MIN_PAIRS {
        (0..half).into_par_iter().map(&body).reduce(
            || (sg::ZERO, sg::ZERO, sg::ZERO),
            |(a, b, c), (x, y, z)| (sg::s_add(a, x), sg::s_add(b, y), sg::s_add(c, z)),
        )
    } else {
        let (mut s0, mut s1, mut s2) = (sg::ZERO, sg::ZERO, sg::ZERO);
        for j in 0..half {
            let (p0, p1, p2) = body(j);
            s0 = sg::s_add(s0, p0);
            s1 = sg::s_add(s1, p1);
            s2 = sg::s_add(s2, p2);
        }
        (s0, s1, s2)
    };
    [s0, s1, s2]
}

/// `p(X) = c · L(X) · H(X)` at X = 0,1,2,3, from `H` at 0,1,2.
///
/// `H` is degree 2, so `H(3) = 3H(2) − 3H(1) + H(0)` (adds only) and `L` is
/// linear. This is where the emitted round polynomial regains the shape
/// `absorb_ext4` and `verify3_ext` already expect — the cheaper interior does
/// NOT change the proof.
#[inline]
pub(crate) fn assemble_round_poly(c: S, zj: S, h: [S; 3]) -> [S; 4] {
    let d1 = sg::s_sub(h[1], h[0]);
    let d2 = sg::s_sub(h[2], h[1]);
    let h3 = sg::s_add(h[2], sg::s_add(d2, sg::s_sub(d2, d1)));
    let l0 = sg::s_sub(sg::ONE, zj);
    let slope = sg::s_sub(zj, l0);
    let l1 = zj;
    let l2 = sg::s_add(l1, slope);
    let l3 = sg::s_add(l2, slope);
    let f = |l: S, hv: S| sg::s_mul(c, sg::s_mul(l, hv));
    [f(l0, h[0]), f(l1, h[1]), f(l2, h[2]), f(l3, h3)]
}

/// `eq(z, r) = z·r + (1−z)(1−r)` — the scalar a fold multiplies the eq tensor
/// by, accumulated into `c_j`.
#[inline]
pub(crate) fn eq_scalar(z: S, r: S) -> S {
    sg::s_add(sg::s_mul(z, r), sg::s_mul(sg::s_sub(sg::ONE, z), sg::s_sub(sg::ONE, r)))
}

/// De-interleave over `S` — [`unzip_half`]'s strided read, with the same
/// `(v[2x], v[2x+1])` body the serial loop had and that helper's threshold.
/// `into_par_iter().unzip()` is INDEXED, so output order is index order: the
/// only thing a parallel map could have broken here.
///
/// Its `E` twin [`split_lsb`] stays serial ON PURPOSE — that arm is the
/// bit-exact ORACLE `the_spec_arm_is_bit_identical_above_the_parallel_threshold`
/// compares this one against, and an oracle that shares the suspect code tests
/// nothing.
pub(crate) fn split_lsb_spec(v: &[S]) -> (Vec<S>, Vec<S>) {
    unzip_half(v.len() / 2, |x| (v[2 * x], v[2 * x + 1]))
}

/// `c0 = a0 + λ·b0`, once per layer over `half` elements — the round's other
/// elementwise array pass. `collect` is INDEXED on both arms, so both write in
/// index order; `PAR_MIN_PAIRS` (not [`PAR_MIN_UNZIP`]) is the right threshold
/// here because a single `collect` has none of `unzip`'s fixed cost.
///
/// **#97's "break-even at 2^12 and 2.5–8.5× above it" DOES NOT REPRODUCE** —
/// #98 re-measured this exact body with the same discipline and got
/// **0.63× at 2^12** (parallel 1.59× SLOWER), then 1.18 / 1.35 / 1.81 / 2.25 at
/// 2^13…2^16. It behaves like its two siblings [`Fold2::fold`] and
/// [`eq_suffixes`], not unlike them: crossover 2^12.6, one arity above the gate.
/// `half = 2^k` here, so the pessimised arity is hit ONCE per tree — ~26 µs,
/// which is why [`PAR_MIN_PAIRS`] still does not move. The number was wrong; the
/// decision it justified was not.
pub(crate) fn c0_fold(a0: &[S], b0: &[S], lam: S) -> Vec<S> {
    let body = |(&a, &b): (&S, &S)| sg::s_add(a, sg::s_mul(lam, b));
    if a0.len() >= PAR_MIN_PAIRS {
        a0.par_iter().zip(b0).map(body).collect()
    } else {
        a0.iter().zip(b0).map(body).collect()
    }
}

/// The contract `cuda/gl2_ftree_layer.cu` exposes, and the ONLY thing that
/// differs between the host, the ungated model and the device.
///
/// The driver loop ([`prove_layer_spec`]) is written once against this, so the
/// transcript order — absorb the assembled round poly, squeeze, fold — cannot
/// drift between arms. That is the failure mode the previous GPU arm's
/// bit-exactness gate existed to catch; here it is structural.
pub(crate) trait FtBackend {
    /// `H` at X = 0,1,2 for `half` pairs against the weight vector `t`.
    fn round(&mut self, half: usize, t: &[S]) -> [S; 3];
    fn fold(&mut self, half: usize, r: S);
    /// `(c0(y), b0(y), a1(y), b1(y))`. `c0`/`a1` are `ONE` on the `ones` path.
    fn finals(&self) -> (S, S, S, S);
}

/// The host backend — THE ORACLE. [`Fold2`] buffers, [`round_h`].
pub(crate) struct FtCpu {
    pub(crate) c0: Option<Fold2>,
    pub(crate) b0: Fold2,
    pub(crate) a1: Option<Fold2>,
    pub(crate) b1: Fold2,
    pub(crate) lam: S,
}

impl FtBackend for FtCpu {
    fn round(&mut self, _half: usize, t: &[S]) -> [S; 3] {
        match (&self.c0, &self.a1) {
            (Some(c0), Some(a1)) => round_h(t, c0.get(), self.b0.get(), a1.get(), self.b1.get()),
            _ => round_h_ones(t, self.b0.get(), self.b1.get(), self.lam),
        }
    }
    fn fold(&mut self, _half: usize, r: S) {
        if let Some(c) = self.c0.as_mut() {
            c.fold(r);
        }
        if let Some(a) = self.a1.as_mut() {
            a.fold(r);
        }
        self.b0.fold(r);
        self.b1.fold(r);
    }
    fn finals(&self) -> (S, S, S, S) {
        (
            self.c0.as_ref().map_or(sg::ONE, |c| c.get()[0]),
            self.b0.get()[0],
            self.a1.as_ref().map_or(sg::ONE, |a| a.get()[0]),
            self.b1.get()[0],
        )
    }
}

/// **The ungated CPU model of the DEVICE backend** — `cuda-gated test is not a
/// test`. It implements the kernel's contract from the kernel's formula, with a
/// plain serial summation and plain out-of-place folds, sharing NO code with
/// [`round_h`] / [`Fold2`]. Agreement with [`FtCpu`] is therefore evidence, and
/// the box's only new job is swapping this for the device and re-asserting the
/// same digest.
pub(crate) struct FtModel {
    pub(crate) c0: Vec<S>,
    pub(crate) b0: Vec<S>,
    pub(crate) a1: Vec<S>,
    pub(crate) b1: Vec<S>,
    pub(crate) ones: bool,
    pub(crate) lam: S,
}

impl FtBackend for FtModel {
    fn round(&mut self, half: usize, t: &[S]) -> [S; 3] {
        let (mut s0, mut s1, mut s2) = (sg::ZERO, sg::ZERO, sg::ZERO);
        for k in 0..half {
            let w = t[k];
            let (y00, y01) = (self.b0[2 * k], self.b0[2 * k + 1]);
            let y02 = sg::s_add(y01, sg::s_sub(y01, y00));
            let (y10, y11) = (self.b1[2 * k], self.b1[2 * k + 1]);
            let y12 = sg::s_add(y11, sg::s_sub(y11, y10));
            let (g0, g1, g2) = if self.ones {
                let f = |a: S, b: S| {
                    sg::s_add(sg::s_add(a, b), sg::s_mul(self.lam, sg::s_mul(a, b)))
                };
                (f(y00, y10), f(y01, y11), f(y02, y12))
            } else {
                let (x00, x01) = (self.c0[2 * k], self.c0[2 * k + 1]);
                let x02 = sg::s_add(x01, sg::s_sub(x01, x00));
                let (x10, x11) = (self.a1[2 * k], self.a1[2 * k + 1]);
                let x12 = sg::s_add(x11, sg::s_sub(x11, x10));
                let f = |x: S, y: S, xx: S, yy: S| {
                    sg::s_add(sg::s_mul(x, y), sg::s_mul(xx, yy))
                };
                (f(x00, y10, x10, y00), f(x01, y11, x11, y01), f(x02, y12, x12, y02))
            };
            s0 = sg::s_add(s0, sg::s_mul(w, g0));
            s1 = sg::s_add(s1, sg::s_mul(w, g1));
            s2 = sg::s_add(s2, sg::s_mul(w, g2));
        }
        [s0, s1, s2]
    }
    fn fold(&mut self, half: usize, r: S) {
        let f = |v: &mut Vec<S>| {
            let out: Vec<S> = (0..half)
                .map(|k| sg::s_add(v[2 * k], sg::s_mul(r, sg::s_sub(v[2 * k + 1], v[2 * k]))))
                .collect();
            *v = out;
        };
        f(&mut self.b0);
        f(&mut self.b1);
        if !self.ones {
            f(&mut self.c0);
            f(&mut self.a1);
        }
    }
    fn finals(&self) -> (S, S, S, S) {
        if self.ones {
            (sg::ONE, self.b0[0], sg::ONE, self.b1[0])
        } else {
            (self.c0[0], self.b0[0], self.a1[0], self.b1[0])
        }
    }
}

/// The device backend. A CUDA error inside a round PANICS — see
/// [`crate::gpu_ntt::FtLayerDev::round`].
#[cfg(feature = "cuda_kernels")]
pub(crate) struct FtDev {
    pub(crate) dev: crate::gpu_ntt::FtLayerDev,
}

#[cfg(feature = "cuda_kernels")]
impl FtBackend for FtDev {
    fn round(&mut self, half: usize, t: &[S]) -> [S; 3] {
        self.dev.round(half, t)
    }
    fn fold(&mut self, half: usize, r: S) {
        self.dev.fold(half, r);
    }
    fn finals(&self) -> (S, S, S, S) {
        self.dev.finals()
    }
}

pub(crate) type SpecLayerOut = (Vec<[E; 4]>, Vec<E>, S, S, S, S);

/// The non-host spec arms. `None` — and the transcript UNTOUCHED — whenever the
/// arm cannot run, so the caller falls through to [`FtCpu`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_layer_spec_arm(
    arm: FTreeArm,
    k: usize,
    lam: S,
    ones: bool,
    z: &[S],
    suf: &[Vec<S>],
    c0: &[S],
    b0: &[S],
    a1: &[S],
    b1: &[S],
    claim_p: S,
    claim_q: S,
    transcript: &mut Transcript,
) -> Option<SpecLayerOut> {
    match arm {
        FTreeArm::SpecModel => {
            let mut bk = FtModel {
                c0: c0.to_vec(),
                b0: b0.to_vec(),
                a1: a1.to_vec(),
                b1: b1.to_vec(),
                ones,
                lam,
            };
            Some(prove_layer_spec(&mut bk, k, lam, ones, z, suf, claim_p, claim_q, transcript))
        }
        FTreeArm::SpecDevice => {
            #[cfg(feature = "cuda_kernels")]
            {
                let mut _dp = crate::gpu_dispatch::Probe::new("arg.ftree.fused");
                let zerocopy = zkml_reduction::runtime::flag("ZKML_FTREE_ZEROCOPY");
                let dev = crate::profile::timed("arg.ftree.fused.init", || {
                    crate::gpu_ntt::FtLayerDev::init(c0, b0, a1, b1, ones, lam, zerocopy)
                });
                let mut bk = match _dp.attempt(dev.map(|dev| FtDev { dev })) {
                    Some(b) => b,
                    None => return None,
                };
                return Some(crate::profile::timed("arg.ftree.fused", || {
                    prove_layer_spec(&mut bk, k, lam, ones, z, suf, claim_p, claim_q, transcript)
                }));
            }
            #[cfg(not(feature = "cuda_kernels"))]
            {
                // Asked for the device on a build with no kernel. COUNT it: a
                // run that silently fell through to the host must not be
                // indistinguishable from one that never asked.
                crate::gpu_dispatch::record_outcome(
                    "arg.ftree.fused",
                    crate::gpu_dispatch::Outcome::KernelAbsent,
                );
                None
            }
        }
        _ => None,
    }
}

/// `k` rounds of the layer sum-check against any backend. THE ONE LOOP.
///
/// `suf[k−1−j]` is round `j`'s eq-suffix weight vector; `z[j]` is the claim
/// point's `j`-th coordinate, which is what makes `L_j` linear and lets the
/// running scalar `c` absorb every fold's contribution to eq.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_layer_spec<Bk: FtBackend>(
    bk: &mut Bk,
    k: usize,
    lam: S,
    ones: bool,
    z: &[S],
    suf: &[Vec<S>],
    claim_p: S,
    claim_q: S,
    transcript: &mut Transcript,
) -> SpecLayerOut {
    let mut c_scalar = sg::ONE;
    let mut round_polys: Vec<[E; 4]> = Vec::with_capacity(k);
    let mut y: Vec<E> = Vec::with_capacity(k);
    for j in 0..k {
        let t = &suf[k - 1 - j];
        let h = bk.round(t.len(), t);
        let rp = assemble_round_poly(c_scalar, z[j], h);
        debug_assert!(
            j != 0 || sg::s_add(rp[0], rp[1]) == sg::s_add(claim_p, sg::s_mul(lam, claim_q)),
            "layer {k}: round-0 sum must equal the parent claim"
        );
        let rp_e = [sg::from_s(rp[0]), sg::from_s(rp[1]), sg::from_s(rp[2]), sg::from_s(rp[3])];
        zkml_reduction::sumcheck_form_b::absorb_round4(transcript, &rp_e);
        let r_e = challenge_goldilocks2(transcript);
        let r = sg::to_s(r_e);
        c_scalar = sg::s_mul(c_scalar, eq_scalar(z[j], r));
        bk.fold(t.len(), r);
        round_polys.push(rp_e);
        y.push(r_e);
    }
    let (fc0, fb0, fa1, fb1) = bk.finals();
    // `a0(y) = c0(y) − λ·b0(y)`; on the `ones` path a0 ≡ a1 ≡ 1 all the way
    // down (a fold of a constant vector is that constant).
    let fa0 = if ones { sg::ONE } else { sg::s_sub(fc0, sg::s_mul(lam, fb0)) };
    let fa1 = if ones { sg::ONE } else { fa1 };
    (round_polys, y, fa0, fb0, fa1, fb1)
}

/// [`prove_side`] over `S`. Returns the side proof (already in `E`, because it
/// travels to the verifier) and the leaf claim.
pub(crate) fn prove_side_spec(
    tree: &mut SpecTree,
    transcript: &mut Transcript,
    gpu: FTreeGpu,
) -> (FTreeSideProof, Vec<E>, E, E) {
    let n = tree.layers.len() - 1;
    let (root_p, root_q) = (tree.layers[0].0[0], tree.layers[0].1[0]);
    let (root_p_e, root_q_e) = (sg::from_s(root_p), sg::from_s(root_q));
    absorb_e(transcript, &[root_p_e, root_q_e]);

    let mut z: Vec<S> = Vec::new();
    let mut z_e: Vec<E> = Vec::new();
    let (mut claim_p, mut claim_q) = (root_p, root_q);
    let mut out = Vec::with_capacity(n);

    for k in 0..n {
        let lam = sg::to_s(challenge_goldilocks2(transcript));
        // TAKEN, not borrowed — see [`prove_side`]. Each source layer is
        // dropped the instant it has been de-interleaved, so the widest layer
        // is never resident alongside the whole tree above it.
        let (cp, cq) = std::mem::take(&mut tree.layers[k + 1]);
        // `layers[n]` is empty by construction: the leaf layer is REGENERATED
        // strided out of the base column, which both skips the `2^n`-element
        // source and skips the de-interleaving copy of it — the two halves are
        // written straight from `base[2x]` / `base[2x+1]`.
        let leaf = (k + 1 == n).then_some(tree.leaf);
        let ones = leaf.is_some_and(|l| l.ones());
        let half = 1usize << k;

        let (b0v, b1v) = match leaf {
            Some(l) => unzip_half(half, |x| (l.q(2 * x), l.q(2 * x + 1))),
            None => split_lsb_spec(&cq),
        };
        drop(cq);
        // `c0 = a0 + λ·b0`, formed once and folded like any other operand
        // (folding is linear), so the bracket is `c0·b1 + a1·b0`.
        let (c0v, a1v) = if ones {
            (Vec::new(), Vec::new())
        } else {
            let (a0, a1) = match leaf {
                Some(l) => unzip_half(half, |x| (l.p(2 * x), l.p(2 * x + 1))),
                None => split_lsb_spec(&cp),
            };
            (c0_fold(&a0, &b0v, lam), a1)
        };
        drop(cp);
        let suf = eq_suffixes(&z);

        let armed: Option<SpecLayerOut> = if gpu.dispatches(k) {
            prove_layer_spec_arm(
                gpu.arm, k, lam, ones, &z, &suf, &c0v, &b0v, &a1v, &b1v, claim_p, claim_q,
                transcript,
            )
        } else {
            None
        };
        let (round_polys, y, fa0, fb0, fa1, fb1) = match armed {
            Some(v) => v,
            None => {
                let mut bk = FtCpu {
                    c0: (!ones).then(|| Fold2::new(c0v)),
                    b0: Fold2::new(b0v),
                    a1: (!ones).then(|| Fold2::new(a1v)),
                    b1: Fold2::new(b1v),
                    lam,
                };
                prove_layer_spec(&mut bk, k, lam, ones, &z, &suf, claim_p, claim_q, transcript)
            }
        };
        let f_e = [sg::from_s(fa0), sg::from_s(fb0), sg::from_s(fa1), sg::from_s(fb1)];
        absorb_e(transcript, &f_e);
        let r_e = challenge_goldilocks2(transcript);
        let r = sg::to_s(r_e);
        claim_p = sg::s_add(fa0, sg::s_mul(r, sg::s_sub(fa1, fa0)));
        claim_q = sg::s_add(fb0, sg::s_mul(r, sg::s_sub(fb1, fb0)));

        let mut z_next = Vec::with_capacity(k + 1);
        z_next.push(r);
        z_next.extend(y.iter().map(|&v| sg::to_s(v)));
        z = z_next;
        let mut z_next_e = Vec::with_capacity(k + 1);
        z_next_e.push(r_e);
        z_next_e.extend_from_slice(&y);
        z_e = z_next_e;

        out.push(FTreeLayerProof {
            sc: Sumcheck3ExtProof { round_polys },
            a0: f_e[0],
            b0: f_e[1],
            a1: f_e[2],
            b1: f_e[3],
        });
    }

    (
        FTreeSideProof { root_p: root_p_e, root_q: root_q_e, layers: out },
        z_e,
        sg::from_s(claim_p),
        sg::from_s(claim_q),
    )
}

/// **THE WITNESS/TABLE SPLIT INSIDE `arg.ftree.gkr`** — one wrapper, every site.
///
/// `arg.ftree.gkr` is a single key over BOTH sides of every fraction tree, and
/// the two sides scale differently: the table side is sized by the ALPHABET and
/// is flat in the sequence length (`cwexp.table_side` measured 5.9 s at
/// `1×4096×1`), the witness side is sized by the number of lookups, which at
/// attention is S². At `1×4096×1` that left ~160 s of a 165.5 s leaf with no
/// name — the first thing on the board that scales S² and the one part of it
/// nothing could see.
///
/// **`ftree.` is NOT in [`crate::profile::ALL_LEAF_PREFIXES`]**, so these two
/// keys are summed by nothing and nest inside the `arg.` leaf without
/// double-counting it — §0 of
/// `docs/findings/prove-leaf-profile-l16-2026-09-24.md`, the 179.5 % tell.
/// Every call site below holds a `&mut Transcript`, so no two sides are ever
/// proven concurrently: this is serial wall, not a thread sum.
#[inline]
pub(crate) fn gkr_side<T>(witness: bool, f: impl FnOnce() -> T) -> T {
    crate::profile::timed("arg.ftree.gkr", || {
        crate::profile::timed(if witness { "ftree.wit_side" } else { "ftree.tab_side" }, f)
    })
}

/// The spec arm's build + both sides, factored out of [`prove_ftree_lookup_arm`]
/// so the commit / multiplicity / opening half is shared verbatim between arms.
#[allow(clippy::type_complexity)]
pub(crate) fn ftree_gkr_spec(
    w: LeafBase<'_>,
    t_pad: LeafBase<'_>,
    m_pad: &[B],
    alpha: E,
    transcript: &mut Transcript,
    gpu: FTreeGpu,
) -> Option<(FTreeSideProof, Vec<E>, E, E, FTreeSideProof, Vec<E>, E, E)> {
    if let Some(r) = crate::gpu1to1_hook_t!(A3, "H6b:a3.virtual", transcript, {
        let a = sg::to_s(alpha);
        let lw = crate::gpu1to1::k4::LeafView { src: leaf_src_view(&w), num: None, alpha: a };
        let lt = crate::gpu1to1::k4::LeafView { src: leaf_src_view(&t_pad), num: Some(m_pad), alpha: a };
        crate::gpu1to1::a3::hook_gkr_pair(&lw, &lt, transcript)
    }) {
        return r;
    }
    let alpha_s = sg::to_s(alpha);
    // Witness numerators are all 1 — see [`Leaf`].
    let leaf_w = Leaf { base: w, num: None, alpha: alpha_s };
    let leaf_t = Leaf { base: t_pad, num: Some(m_pad), alpha: alpha_s };
    let (mut tree_w, mut tree_t) = crate::profile::timed("arg.ftree.build", || {
        (build_tree_spec(leaf_w), build_tree_spec(leaf_t))
    });
    if tree_w.layers[0].1[0] == sg::ZERO || tree_t.layers[0].1[0] == sg::ZERO {
        return None;
    }
    let (wit, zw, pw, qw) = gkr_side(true, || prove_side_spec(&mut tree_w, transcript, gpu));
    let (tab, zt, pt, qt) = gkr_side(false, || prove_side_spec(&mut tree_t, transcript, gpu));
    Some((wit, zw, pw, qw, tab, zt, pt, qt))
}

/// **ONE SIDE of a fraction-tree identity, at a CALLER-SUPPLIED α** — the seam
/// the SHARED-α arm needs, and the only new prover primitive it needs.
///
/// [`prove_ftree_virtual_with`] squeezes its own α and then runs exactly two
/// sides. A layer that shares ONE α across `B` causal blocks runs `B` witness
/// sides and ONE table side, so the squeeze has to leave the side and the sides
/// have to be callable one at a time. **No GKR code is duplicated:** this is the
/// same [`prove_side`] / [`prove_side_spec`] the two-side function calls, with
/// the leaf build hoisted out — which also means each tree is built, proven and
/// DROPPED before the next one is built, so `B` sides cost one tree of peak, not
/// `B`.
///
/// `num = None` is the witness side (numerators all 1); `Some(m)` is the table
/// side with the committed multiplicity column. `vals` is the leaf column —
/// the witness values, or the PADDED table. `None` is a refusal: α collided with
/// a leaf value, so some denominator is zero.
pub fn prove_ftree_side_at(
    vals: &[E],
    num: Option<&[B]>,
    alpha: E,
    transcript: &mut Transcript,
    gpu: FTreeGpu,
) -> Option<(FTreeSideProof, Vec<E>, E, E)> {
    if let Some(r) = crate::gpu1to1_hook_t!(
        A3,
        "H5:a3.side",
        transcript,
        crate::gpu1to1::a3::hook_side_at(vals, num, alpha, transcript)
    ) {
        return Some(r);
    }
    assert!(vals.len().is_power_of_two() && vals.len() >= 2, "a side needs 2^k ≥ 2 leaves");
    debug_assert!(num.map_or(true, |m| m.len() == vals.len()));
    if gpu.is_spec() {
        prove_leaf_spec(Leaf { base: LeafBase::Ext(vals), num, alpha: sg::to_s(alpha) }, transcript, gpu)
    } else {
        let mut tree = crate::profile::timed("arg.ftree.build", || {
            let p: Vec<E> = match num {
                None => vec![E::one(); vals.len()],
                Some(m) => m.iter().map(|&x| lift(x)).collect(),
            };
            let q: Vec<E> = vals.par_iter().map(|&v| alpha - v).collect();
            build_tree(p, q)
        });
        if tree[0].1[0].is_zero() {
            return None;
        }
        Some(gkr_side(num.is_none(), || prove_side(&mut tree, transcript, gpu)))
    }
}

/// [`prove_ftree_side_at`]'s spec body, over any [`Leaf`].
pub(crate) fn prove_leaf_spec(
    leaf: Leaf<'_>,
    transcript: &mut Transcript,
    gpu: FTreeGpu,
) -> Option<(FTreeSideProof, Vec<E>, E, E)> {
    let mut tree = crate::profile::timed("arg.ftree.build", || build_tree_spec(leaf));
    if tree.layers[0].1[0] == sg::ZERO {
        return None;
    }
    Some(gkr_side(leaf.num.is_none(), || prove_side_spec(&mut tree, transcript, gpu)))
}

/// Leaf `i` of [`prove_ftree_side_folded`]'s side, as `E` — the arkworks twin of
/// `LeafBase::Folded`, for the multiplicity pass (whose table key is the
/// Montgomery limb, so an `S` round trip would cost four conversions a leaf).
/// `λ·t0` is two base multiplies: `t0` is base-field. Pinned against
/// `lookup_witness_{elem,row}` by the same positional gate.
pub fn folded_leaf<'a>(
    lo: &'a [B],
    t0: &'a [B],
    hi: &'a [B],
    lambda: E,
    mu: E,
) -> impl Fn(usize) -> E + Sync + Send + 'a {
    let n = lo.len();
    move |i| {
        if i < n {
            lift(lo[i]) + lambda.mul_by_base_prime_field(&t0[i])
        } else {
            lift(hi[i - n]) + mu
        }
    }
}

/// **P5 (#109): a WITNESS side whose leaves are `[lo + λ·t0 ‖ hi + μ]`, read
/// straight from the committed columns.** Byte-identical transcript to
/// `prove_ftree_side_at(&lookup_witness_elem(..), None, ..)` (resp. `_row`): the
/// spec tree only ever reads a leaf through [`Leaf::q`], at its build
/// (layer `n−1`) and at its last round, so computing the value there instead of
/// loading it from a `2n`-element `Vec<E>` changes no value and no order. The
/// arkworks oracle arm ([`FTreeGpu::OFF`]) has no virtual leaf, so it
/// materialises — the same values.
#[allow(clippy::too_many_arguments)]
pub fn prove_ftree_side_folded(
    lo: &[B],
    t0: &[B],
    hi: &[B],
    lambda: E,
    mu: E,
    alpha: E,
    transcript: &mut Transcript,
    gpu: FTreeGpu,
) -> Option<(FTreeSideProof, Vec<E>, E, E)> {
    if let Some(r) = crate::gpu1to1_hook_t!(
        A3,
        "H6:a3.side",
        transcript,
        crate::gpu1to1::a3::hook_side_folded(lo, t0, hi, lambda, mu, alpha, transcript)
    ) {
        return Some(r);
    }
    assert!(lo.len() == t0.len() && lo.len() == hi.len(), "three columns, one length");
    let base = LeafBase::Folded { lo, t0, hi, lambda: sg::to_s(lambda), mu: sg::to_s(mu) };
    if !gpu.is_spec() {
        let leaf = folded_leaf(lo, t0, hi, lambda, mu);
        let vals: Vec<E> = (0..base.len()).into_par_iter().map(leaf).collect();
        return prove_ftree_side_at(&vals, None, alpha, transcript, gpu);
    }
    assert!(base.len().is_power_of_two(), "a side needs 2^k ≥ 2 leaves");
    prove_leaf_spec(Leaf { base, num: None, alpha: sg::to_s(alpha) }, transcript, gpu)
}

// ---------------------------------------------------------------------------
// The argument
// ---------------------------------------------------------------------------

/// Commit a column (GPU when built with CUDA, mirroring `logup::commit_col`).
fn commit_col(pcs: &LigeroPcs, evals: &[B], n_vars: usize) -> (LigeroProverState<B>, LigeroCommitment) {
    commit_col_hiding(pcs, evals, n_vars, false)
}

/// [`commit_col`] with the hiding pad the caller asks for. `hide = false` is
/// byte-identical to the old body — the `pad_cols` argument is 0 and both arms
/// ignore it.
pub fn commit_col_hiding(
    pcs: &LigeroPcs,
    evals: &[B],
    n_vars: usize,
    hide: bool,
) -> (LigeroProverState<B>, LigeroCommitment) {
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        pcs.commit_gpu(evals, n_vars, hide)
    }
    #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
    {
        MultilinearPcs::<B>::commit_with_pad(
            pcs,
            evals,
            n_vars,
            zkml_reduction::hash_pcs::pad_len(n_vars, pcs.queries, hide),
        )
    }
}

/// Prove `{w_i} ⊆ {table_j}` with a fraction-tree GKR discharge.
///
/// `w.len()` must be a power of two ≥ 2; the table is padded internally.
/// Returns `None` if any witness value is out of table (the honest prover
/// cannot build multiplicities) or if `α` collides with a witness/table value
/// (probability ~2^-103; the check is real, not decorative).
pub fn prove_ftree_lookup(
    w: &[B],
    table: &[B],
    transcript: &mut Transcript,
) -> Option<FTreeLookupProof> {
    prove_ftree_lookup_arm(w, table, transcript, FTreeGpu::from_env())
}

/// [`prove_ftree_lookup`] with the layer arm chosen explicitly rather than from
/// the environment. The bench sweeps it; the gates compare arms with it (env
/// vars are process-global and this suite runs in parallel).
pub fn prove_ftree_lookup_arm(
    w: &[B],
    table: &[B],
    transcript: &mut Transcript,
    gpu: FTreeGpu,
) -> Option<FTreeLookupProof> {
    let n_w = w.len().trailing_zeros() as usize;
    assert_eq!(1usize << n_w, w.len(), "witness length must be a power of two");
    assert!(n_w >= 1, "witness needs ≥ 2 elements");
    assert!(!table.is_empty(), "table must be non-empty");

    let m = crate::profile::timed("arg.ftree.mult", || crate::logup::multiplicities(w, table))?;
    let (t_pad, m_pad) = pad_table(table, &m);
    let n_t = t_pad.len().trailing_zeros() as usize;
    assert!(n_t >= 1, "table needs ≥ 2 entries");

    let pcs = LigeroPcs { queries: FTREE_QUERIES };
    let (w_prover, w_comm) =
        crate::profile::timed("arg.ftree.wcommit", || commit_col(&pcs, w, n_w));
    let (m_prover, m_comm) =
        crate::profile::timed("arg.ftree.mcommit", || commit_col(&pcs, &m_pad, n_t));

    // FS: the public table and BOTH commitments bind before α is squeezed.
    transcript.absorb_field_elements(table);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &w_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &m_comm, transcript);
    let alpha = challenge_goldilocks2(transcript);

    let (wit, zeta_w, pw, qw, tab, zeta_t, pt, qt) = if gpu.is_spec() {
        ftree_gkr_spec(
            LeafBase::Base(w),
            LeafBase::Base(&t_pad),
            &m_pad,
            alpha,
            transcript,
            gpu,
        )?
    } else {
        let (mut tree_w, mut tree_t) = crate::profile::timed("arg.ftree.build", || {
            let p_w = vec![E::one(); w.len()];
            let q_w: Vec<E> = w.par_iter().map(|&wi| alpha - lift(wi)).collect();
            let p_t: Vec<E> = m_pad.iter().map(|&x| lift(x)).collect();
            let q_t: Vec<E> = t_pad.iter().map(|&tj| alpha - lift(tj)).collect();
            (build_tree(p_w, q_w), build_tree(p_t, q_t))
        });

        // Zero denominators: `Q = Π(α − ·)`, so this is exactly "α hit a value".
        // Refuse — never panic, never emit a proof the verifier would have to
        // trust.
        if tree_w[0].1[0].is_zero() || tree_t[0].1[0].is_zero() {
            return None;
        }

        let (wit, zeta_w, pw, qw) = gkr_side(true, || prove_side(&mut tree_w, transcript, gpu));
        let (tab, zeta_t, pt, qt) = gkr_side(false, || prove_side(&mut tree_t, transcript, gpu));
        (wit, zeta_w, pw, qw, tab, zeta_t, pt, qt)
    };

    let ((w_at, w_at_proof), (m_at, m_at_proof)) = crate::profile::timed("arg.ftree.open", || {
        (pcs.open_ext(&w_prover, &zeta_w, transcript), pcs.open_ext(&m_prover, &zeta_t, transcript))
    });

    debug_assert_eq!(pw, E::one(), "witness numerator MLE is all-ones");
    debug_assert_eq!(qw, alpha - w_at, "witness denominator must be α − w(ζ)");
    debug_assert_eq!(pt, m_at, "table numerator must be the multiplicity column");
    debug_assert_eq!(qt, alpha - eval_base_at_ext(&t_pad, &zeta_t), "table denominator");
    debug_assert_eq!(
        wit.root_p * tab.root_q,
        tab.root_p * wit.root_q,
        "the two root fractions must be equal"
    );

    Some(FTreeLookupProof { w_comm, m_comm, wit, tab, w_at, w_at_proof, m_at, m_at_proof })
}

// ---------------------------------------------------------------------------
// THE VIRTUAL-WITNESS ARM — the seam the reveal-elimination families wire through
// ---------------------------------------------------------------------------

/// Pad a GF(p²) `(table, m)` to a power-of-two length. [`pad_table`]'s twin,
/// same rule and same reason: padding entries carry multiplicity **0**, so they
/// contribute nothing while keeping the denominator nonzero, and the filler is
/// the first table entry so a table that legitimately contains 0 needs no
/// special case.
pub fn pad_table_ext(table: &[E], m: &[u64]) -> (Vec<E>, Vec<B>) {
    debug_assert_eq!(table.len(), m.len());
    let padded = table.len().next_power_of_two();
    let filler = table[0];
    let mut t = Vec::with_capacity(padded);
    let mut mm = Vec::with_capacity(padded);
    t.extend_from_slice(table);
    mm.extend(m.iter().map(|&x| B::from(x)));
    t.resize(padded, filler);
    mm.resize(padded, B::zero());
    (t, mm)
}

/// Prove `{w_i} ⊆ {table_j}` over GF(p²) with a fraction-tree GKR discharge, for
/// a witness the caller has **not** committed as a column.
///
/// **The drop-in twin of `committed_cast::prove_logup_virtual_ext`.** Same
/// inputs, same transcript position, and the returned `zeta_w` is the point the
/// caller opens its own columns at — exactly what that function's `pt_b` is. A
/// family swaps arms with one `match`; see
/// [`zkml_reduction::logup_ftree_verify`] for what the virtual form drops (the
/// witness commitment and its opening) and why.
///
/// `w.len()` must be a power of two ≥ 2; the table is padded internally.
/// `None` is a REFUSAL: a witness value out of table (the honest prover cannot
/// build multiplicities), or `α` colliding with a witness/table value
/// (probability ~2^-103 — the check is real, not decorative).
pub fn prove_ftree_virtual(
    w: &[E],
    table: &[E],
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    // **DOES THE MULTIPLICITY COLUMN HIDE?** The caller's family evaluates
    // [`zkml_reduction::logup_ftree_verify::multiplicity_hides`]; the verifier
    // re-derives the same bit from the statement and REBUILDS the commitment at
    // that width, so a disagreement is a refusal and not a silent open column.
    hide_m: bool,
) -> Option<(FTreeVirtualProof, Vec<E>)> {
    prove_ftree_virtual_arm(w, table, pcs, transcript, FTreeGpu::from_env(), hide_m)
}

/// [`prove_ftree_virtual`] with the layer arm chosen explicitly rather than from
/// the environment — the gates compare arms with it, because env vars are
/// process-global and this suite runs in parallel.
pub fn prove_ftree_virtual_arm(
    w: &[E],
    table: &[E],
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    gpu: FTreeGpu,
    hide_m: bool,
) -> Option<(FTreeVirtualProof, Vec<E>)> {
    let (proof, zeta_w, ()) = prove_ftree_virtual_with(
        w,
        table,
        pcs,
        transcript,
        gpu,
        hide_m,
        absorb_e,
        |_zeta_t, _t| (),
    )?;
    Some((proof, zeta_w))
}

/// [`prove_ftree_virtual_arm`] with the TABLE SIDE abstracted — the prover twin
/// of [`zkml_reduction::logup_ftree_verify::verify_ftree_virtual_with`], and the
/// seam a **committed** table needs. Read that function's doc for the contract;
/// this one only has to run the same two hooks at the same two points.
///
/// `table_open` is whatever the verifier's `table_at` will consume — a
/// `LigeroProofExt` on the committed arm, `()` on the public one — and it is
/// returned to the caller rather than stored on `FTreeVirtualProof`, because the
/// tree's proof type is shared with the public arm and owes it nothing.
pub fn prove_ftree_virtual_with<O>(
    w: &[E],
    table: &[E],
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    gpu: FTreeGpu,
    // **DOES THE MULTIPLICITY COLUMN HIDE?**
    //
    // It USED TO SAY "`false` for every reveal family — their tables are public
    // and their multiplicities say nothing the reveal does not". That ground was
    // backwards for a COMMITTED family, which exists precisely because its reveal
    // was eliminated: `docs/findings/exp-histogram-channel.md` §1 measures the
    // wide exp's column to BE the eliminated reveal, `rho` as a multiset,
    // bit-exact. Every caller now derives the bit from the statement's
    // `HidingPolicy` and the public shape through
    // [`zkml_reduction::logup_ftree_verify::multiplicity_hides`], which also
    // records which policy bit governs which family and where the `T = 40` cast
    // ceiling bites. The verifier re-derives it and REBUILDS the commitment at
    // that width before `verify_ext`, so the two sides cannot drift.
    hide_m: bool,
    absorb_table: impl FnOnce(&mut Transcript, &[E]),
    table_open: impl FnOnce(&[E], &mut Transcript) -> O,
) -> Option<(FTreeVirtualProof, Vec<E>, O)> {
    prove_ftree_virtual_at(w, table, pcs, transcript, gpu, hide_m, None, absorb_table, table_open)
}

/// [`prove_ftree_virtual_with`] with the version-4 private route of E-18 (6): with `v4_slot`
/// (the oracle-6 slot of `m`, staged before BR14) `m` gets no commitment, no root absorb and no
/// opening; `m(zeta')` becomes 1 single claim on that slot and the wire fields are the stand-ins.
#[allow(clippy::too_many_arguments)]
pub fn prove_ftree_virtual_at<O>(
    w: &[E],
    table: &[E],
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    gpu: FTreeGpu,
    hide_m: bool,
    v4_slot: Option<&str>,
    absorb_table: impl FnOnce(&mut Transcript, &[E]),
    table_open: impl FnOnce(&[E], &mut Transcript) -> O,
) -> Option<(FTreeVirtualProof, Vec<E>, O)> {
    let n_w = w.len().trailing_zeros() as usize;
    assert_eq!(1usize << n_w, w.len(), "witness length must be a power of two");
    assert!(n_w >= 1, "witness needs ≥ 2 elements");
    assert!(!table.is_empty(), "table must be non-empty");

    // Y9: version 4 private stages the slot's multiplicities before BR14; the
    // lookup proves that same column (built once, not again here).
    let staged = match v4_slot {
        Some(name) if zkml_reduction::skel::private_v4() => Some(
            crate::v4_route::take_mult(name)
                .unwrap_or_else(|| panic!("STAGED: private version 4 reached the {name} lookup with no staged multiplicities")),
        ),
        _ => None,
    };
    let (t_pad, m_pad) = match staged {
        Some(m_pad) => {
            let padded = table.len().next_power_of_two();
            assert_eq!(m_pad.len(), padded, "STAGED: staged multiplicities are not the padded table length");
            let mut t_pad = table.to_vec();
            t_pad.resize(padded, table[0]);
            (t_pad, m_pad)
        }
        None => {
            let m = crate::profile::timed("arg.ftree.mult", || {
                match crate::gpu1to1_hook!(
                    A2c,
                    "H7:a2c.mult",
                    crate::gpu1to1::a2c::hook_multiplicities_ext(w, table)
                ) {
                    Some(r) => r,
                    None => zkml_reduction::committed_cast_logup::multiplicities_ext(w, table),
                }
            })?;
            pad_table_ext(table, &m)
        }
    };
    let n_t = t_pad.len().trailing_zeros() as usize;
    assert!(n_t >= 1, "table needs ≥ 2 entries");

    // NO witness commitment: the caller has already committed the columns the
    // virtual witness is a fold of, and `arg.ftree.wcommit` was 19.71 of the
    // tree's 88 ns/leaf.
    let committed = match v4_slot {
        None => Some(crate::profile::timed("arg.ftree.mcommit", || commit_col_hiding(pcs, &m_pad, n_t, hide_m))),
        Some(_) => None,
    };

    // FS: the table (whatever the caller says binds it) and the multiplicity
    // commitment bind before α (version 4 private: BR14 bound `m`, no root here).
    absorb_table(transcript, table);
    if let Some((_, m_comm)) = &committed {
        pcs.absorb_commitment_root(m_comm, transcript);
    }
    let alpha = challenge_goldilocks2(transcript);

    let (wit, zeta_w, pw, qw, tab, zeta_t, pt, qt) = if gpu.is_spec() {
        ftree_gkr_spec(
            LeafBase::Ext(w),
            LeafBase::Ext(&t_pad),
            &m_pad,
            alpha,
            transcript,
            gpu,
        )?
    } else {
        let (mut tree_w, mut tree_t) = crate::profile::timed("arg.ftree.build", || {
            let p_w = vec![E::one(); w.len()];
            let q_w: Vec<E> = w.par_iter().map(|&wi| alpha - wi).collect();
            let p_t: Vec<E> = m_pad.iter().map(|&x| lift(x)).collect();
            let q_t: Vec<E> = t_pad.iter().map(|&tj| alpha - tj).collect();
            (build_tree(p_w, q_w), build_tree(p_t, q_t))
        });
        if tree_w[0].1[0].is_zero() || tree_t[0].1[0].is_zero() {
            return None;
        }
        let (wit, zw, pw, qw) = gkr_side(true, || prove_side(&mut tree_w, transcript, gpu));
        let (tab, zt, pt, qt) = gkr_side(false, || prove_side(&mut tree_t, transcript, gpu));
        (wit, zw, pw, qw, tab, zt, pt, qt)
    };

    let (m_comm, m_at, m_at_proof) = match (committed, v4_slot) {
        (Some((m_prover, m_comm)), _) => {
            let (m_at, pf) = crate::profile::timed("arg.ftree.open", || pcs.open_ext(&m_prover, &zeta_t, transcript));
            (m_comm, m_at, pf)
        }
        (None, Some(slot)) => {
            crate::v4_route::claim6(slot, &zeta_t, pt);
            (crate::v4_route::c2_zero_commitment(hide_m), pt, LigeroProofExt::from_wire_parts(Vec::new(), Vec::new()))
        }
        (None, None) => unreachable!("the multiplicity column is committed unless it is routed"),
    };
    // The committed-table arm's opening, at the verifier's `table_at` position.
    let table_out = table_open(&zeta_t, transcript);

    debug_assert_eq!(pw, E::one(), "witness numerator MLE is all-ones");
    debug_assert_eq!(qw, alpha - eval_ext_mle(w, &zeta_w), "witness denominator must be α − w(ζ)");
    debug_assert_eq!(pt, m_at, "table numerator must be the multiplicity column");
    debug_assert_eq!(qt, alpha - eval_ext_mle(&t_pad, &zeta_t), "table denominator");
    debug_assert!(
        zkml_reduction::committed_cast_logup::forging()
            || wit.root_p * tab.root_q == tab.root_p * wit.root_q,
        "the two root fractions must be equal"
    );

    Some((FTreeVirtualProof { m_comm, wit, tab, m_at, m_at_proof }, zeta_w, table_out))
}

/// Verify a [`FTreeLookupProof`] against the public `table`. `n_w` is log2 of
/// the witness length.
pub fn verify_ftree_lookup(
    table: &[B],
    n_w: usize,
    transcript: &mut Transcript,
    proof: &FTreeLookupProof,
) -> bool {
    verify_ftree_lookup_inner(table, n_w, transcript, proof, &FTreeGates::ALL)
}

/// Which soundness gates are live. Production is [`FTreeGates::ALL`]; the
/// mutation tests flip one field off at a time and assert the forgery it was
/// meant to stop now PASSES — the `mlp_rf` standard (`GATE_DISCIPLINE.md`): a
/// gate nobody has watched fail is not a gate.
#[derive(Clone, Copy, Debug)]
pub struct FTreeGates {
    /// `Q_w ≠ 0` and `Q_t ≠ 0` — every leaf denominator is nonzero.
    pub nonzero_denominator: bool,
    /// `P_w·Q_t == P_t·Q_w` — the two root fractions are equal.
    pub root_equality: bool,
    /// Per-layer: the sum-check's reduced value equals the GKR layer relation
    /// at the four finals (this is inside [`verify_side`] and is not switchable
    /// here; see `layer_tie` below).
    pub layer_tie: bool,
    /// `q_n(ζ) == α − w(ζ)` against the opened witness commitment.
    pub witness_leaf_tie: bool,
    /// `p_n(ζ') == m(ζ')` against the opened multiplicity commitment.
    pub table_leaf_tie: bool,
    /// `q_n(ζ') == α − t(ζ')` against the verifier's own table MLE.
    pub table_denominator_tie: bool,
    /// `p_n(ζ) == 1` on the witness side.
    pub witness_numerator_tie: bool,
    /// The Ligero openings actually verify.
    pub pcs_openings: bool,
}

impl FTreeGates {
    pub const ALL: Self = Self {
        nonzero_denominator: true,
        root_equality: true,
        layer_tie: true,
        witness_leaf_tie: true,
        table_leaf_tie: true,
        table_denominator_tie: true,
        witness_numerator_tie: true,
        pcs_openings: true,
    };
}

/// `verify_ftree_lookup` with individually disableable gates. **Test-only in
/// spirit** — the production entry point above hard-wires [`FTreeGates::ALL`],
/// so no caller can weaken it.
pub fn verify_ftree_lookup_inner(
    table: &[B],
    n_w: usize,
    transcript: &mut Transcript,
    proof: &FTreeLookupProof,
    gates: &FTreeGates,
) -> bool {
    if table.is_empty() {
        return false;
    }
    let padded = table.len().next_power_of_two();
    let n_t = padded.trailing_zeros() as usize;
    if n_t < 1 || n_w < 1 {
        return false;
    }

    let pcs = LigeroPcs { queries: FTREE_QUERIES };
    transcript.absorb_field_elements(table);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.w_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.m_comm, transcript);
    let alpha = challenge_goldilocks2(transcript);

    if gates.nonzero_denominator && (proof.wit.root_q.is_zero() || proof.tab.root_q.is_zero()) {
        return false;
    }

    let (zeta_w, pw, qw) = match verify_side_gated(n_w, &proof.wit, transcript, gates.layer_tie) {
        Some(x) => x,
        None => return false,
    };
    let (zeta_t, pt, qt) = match verify_side_gated(n_t, &proof.tab, transcript, gates.layer_tie) {
        Some(x) => x,
        None => return false,
    };

    let w_ok = pcs.verify_ext(&proof.w_comm, &zeta_w, proof.w_at, &proof.w_at_proof, n_w, transcript);
    let m_ok = pcs.verify_ext(&proof.m_comm, &zeta_t, proof.m_at, &proof.m_at_proof, n_t, transcript);
    if gates.pcs_openings && (!w_ok || !m_ok) {
        return false;
    }

    // Leaf ties. The witness table's filler must match the prover's padding
    // rule exactly — the verifier RE-DERIVES it rather than being handed it.
    if gates.witness_numerator_tie && pw != E::one() {
        return false;
    }
    if gates.witness_leaf_tie && qw != alpha - proof.w_at {
        return false;
    }
    if gates.table_leaf_tie && pt != proof.m_at {
        return false;
    }
    if gates.table_denominator_tie {
        let mut t_pad = Vec::with_capacity(padded);
        t_pad.extend_from_slice(table);
        t_pad.resize(padded, table[0]);
        if qt != alpha - eval_base_at_ext(&t_pad, &zeta_t) {
            return false;
        }
    }

    // The identity itself.
    if gates.root_equality && proof.wit.root_p * proof.tab.root_q != proof.tab.root_p * proof.wit.root_q
    {
        return false;
    }
    true
}

/// [`verify_side`] with the per-layer relation check switchable, for the gate
/// mutation tests. `tie = true` is the only shape the production path uses.
fn verify_side_gated(
    n: usize,
    side: &FTreeSideProof,
    transcript: &mut Transcript,
    tie: bool,
) -> Option<(Vec<E>, E, E)> {
    if tie {
        return verify_side(n, side, transcript);
    }
    if side.layers.len() != n {
        return None;
    }
    absorb_e(transcript, &[side.root_p, side.root_q]);
    let mut z: Vec<E> = Vec::new();
    let (mut claim_p, mut claim_q) = (side.root_p, side.root_q);
    for (k, lp) in side.layers.iter().enumerate() {
        let lam = challenge_goldilocks2(transcript);
        let (y, _reduced) = verify3_ext(claim_p + lam * claim_q, k, &lp.sc, transcript)?;
        absorb_e(transcript, &[lp.a0, lp.b0, lp.a1, lp.b1]);
        let r = challenge_goldilocks2(transcript);
        claim_p = lp.a0 + r * (lp.a1 - lp.a0);
        claim_q = lp.b0 + r * (lp.b1 - lp.b0);
        let mut z_next = Vec::with_capacity(k + 1);
        z_next.push(r);
        z_next.extend_from_slice(&y);
        z = z_next;
    }
    Some((z, claim_p, claim_q))
}


#[cfg(test)]
mod tests {
    use super::*;
    use ark_std::{rand::Rng, test_rng};

    fn table_of(bits: u32) -> Vec<B> {
        let half = 1i64 << (bits - 1);
        (-half..half).map(|v| if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) }).collect()
    }

    fn witness(n: usize, table: &[B], rng: &mut impl Rng) -> Vec<B> {
        (0..1usize << n).map(|_| table[rng.gen_range(0..table.len())]).collect()
    }

    /// **P5 (#109) — the virtual leaf layer IS the materialised one, position
    /// for position.** `LeafBase::Folded` computes each leaf from the committed
    /// columns where `lookup_witness_elem` / `lookup_witness_row` (the ORACLE,
    /// kept) used to write a `2n`-element `Vec<E>`. Compared element by element:
    /// every built layer (layer `n−1` is the first fold of the leaves, the only
    /// layer the leaf feeds at build), every round message and final of every
    /// layer (the last round re-reads the leaves strided), the leaf point, the
    /// leaf claims and the FS digest — through the public seam
    /// `prove_ftree_side_folded` vs `prove_ftree_side_at`, on the spec default
    /// AND the arkworks oracle arm.
    ///
    /// Widths `2^12` (all serial), `2^13` (`PAR_MIN_PAIRS` fires in the top
    /// round), `2^17` (`PAR_MIN_UNZIP` fires on the strided leaf read); both
    /// sides (element over `C_LO/C_T0/C_HI`, row over `SM_LO/SM_T0/SM_HI`);
    /// λ/μ random in GF(p²) AND in the base field (`c1 = 0`); columns include
    /// `0` and `p−1`. The leaf COUNT is unchanged by construction (`len = 2n`,
    /// asserted) — only the materialisation goes.
    #[test]
    fn the_virtual_leaf_layer_is_the_materialised_leaves_position_for_position() {
        use crate::goldilocks::Ext as E2;
        use zkml_reduction::committed_wide_exp as cw;
        let mut rng = test_rng();
        fn rb(rng: &mut impl Rng) -> B {
            match rng.gen_range(0..8) {
                0 => B::zero(),
                1 => -B::one(),
                _ => B::from(rng.r#gen::<u64>()),
            }
        }
        fn re(rng: &mut impl Rng, base_field: bool) -> E2 {
            let c1 = if base_field { B::zero() } else { B::from(rng.r#gen::<u64>()) };
            let c0 = B::from(rng.r#gen::<u64>());
            let mut c2 = || if base_field { B::zero() } else { B::from(rng.r#gen::<u64>()) };
            crate::goldilocks::ext_from_coords(core::array::from_fn(|i| match i {
                0 => c0,
                1 => c1,
                _ => c2(),
            }))
        }
        for leaves in [1usize << 12, 1 << 13, 1 << 17] {
            let n = leaves / 2;
            for base_field in [false, true] {
                let (lambda, mu, alpha) =
                    (re(&mut rng, base_field), re(&mut rng, base_field), re(&mut rng, base_field));
                for row_side in [false, true] {
                    let tag = format!("leaves=2^{} base_field={base_field} row_side={row_side}", leaves.trailing_zeros());
                    let (oracle, cols): (Vec<E2>, Vec<Vec<B>>) = if row_side {
                        let sm: Vec<Vec<B>> =
                            (0..cw::N_SM_COLS).map(|_| (0..n).map(|_| rb(&mut rng)).collect()).collect();
                        (cw::lookup_witness_row(&sm, lambda, mu), vec![sm[cw::SM_LO].clone(), sm[cw::SM_T0].clone(), sm[cw::SM_HI].clone()])
                    } else {
                        let c: Vec<Vec<B>> =
                            (0..cw::N_COLS).map(|_| (0..n).map(|_| rb(&mut rng)).collect()).collect();
                        (cw::lookup_witness_elem(&c, lambda, mu), vec![c[cw::C_LO].clone(), c[cw::C_T0].clone(), c[cw::C_HI].clone()])
                    };
                    let virt = LeafBase::Folded {
                        lo: &cols[0],
                        t0: &cols[1],
                        hi: &cols[2],
                        lambda: sg::to_s(lambda),
                        mu: sg::to_s(mu),
                    };
                    // The COUNT does not change, only the materialisation.
                    assert_eq!(virt.len(), oracle.len(), "{tag}: leaf count");
                    let fl = folded_leaf(&cols[0], &cols[1], &cols[2], lambda, mu);
                    for i in 0..leaves {
                        assert_eq!(virt.val(i), sg::to_s(oracle[i]), "{tag}: leaf {i}");
                        assert_eq!(fl(i), oracle[i], "{tag}: folded_leaf {i}");
                    }
                    let a = sg::to_s(alpha);
                    let tm = build_tree_spec(Leaf { base: LeafBase::Ext(&oracle), num: None, alpha: a });
                    let tv = build_tree_spec(Leaf { base: virt, num: None, alpha: a });
                    for (k, (x, y)) in tm.layers.iter().zip(&tv.layers).enumerate() {
                        assert_eq!(x.0.len(), y.0.len(), "{tag}: layer {k} p length");
                        for j in 0..x.0.len() {
                            assert_eq!(x.0[j], y.0[j], "{tag}: layer {k} p[{j}]");
                            assert_eq!(x.1[j], y.1[j], "{tag}: layer {k} q[{j}]");
                        }
                    }
                    for gpu in [FTreeGpu::DEFAULT, FTreeGpu::OFF] {
                        let mut tm = Transcript::new(b"p5");
                        let mut tv = Transcript::new(b"p5");
                        let m = prove_ftree_side_at(&oracle, None, alpha, &mut tm, gpu).expect("oracle");
                        let v = prove_ftree_side_folded(&cols[0], &cols[1], &cols[2], lambda, mu, alpha, &mut tv, gpu)
                            .expect("virtual");
                        assert_eq!((m.0.root_p, m.0.root_q), (v.0.root_p, v.0.root_q), "{tag} {gpu:?}: root");
                        assert_eq!(m.0.layers.len(), v.0.layers.len(), "{tag} {gpu:?}: depth");
                        for (k, (x, y)) in m.0.layers.iter().zip(&v.0.layers).enumerate() {
                            assert_eq!(x.sc.round_polys, y.sc.round_polys, "{tag} {gpu:?}: layer {k} round message");
                            assert_eq!((x.a0, x.b0, x.a1, x.b1), (y.a0, y.b0, y.a1, y.b1), "{tag} {gpu:?}: layer {k} finals");
                        }
                        assert_eq!((m.1, m.2, m.3), (v.1, v.2, v.3), "{tag} {gpu:?}: leaf point + claims");
                        assert_eq!(tm.digest(), tv.digest(), "{tag} {gpu:?}: FS digest");
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // The FAITHFUL FORGER.
    //
    // Post-hoc mutation of a `FTreeLookupProof` is NOT a useful adversary here:
    // every value a gate checks is also absorbed into the transcript, so a
    // tampered field diverges Fiat–Shamir and the proof dies on a PCS opening
    // instead of on the gate under test. A "the gate fails without the fix"
    // demonstration therefore needs a prover that COMMITS TO THE LIE and keeps
    // the transcript self-consistent from there on. That is this.
    //
    // With `Forge::default()` it is bit-identical to `prove_ftree_lookup`, and
    // `forger_is_honest_by_default` pins that — otherwise every rejection test
    // below could be passing for the wrong reason.
    // -----------------------------------------------------------------------

    #[derive(Default, Clone)]
    struct Forge {
        /// Claim these multiplicities instead of the true ones.
        m: Option<Vec<u64>>,
        /// `(layer, which)` on the WITNESS side: add 1 to final `which`
        /// (0=a0, 1=b0, 2=a1, 3=b1) of that layer, absorb the LIE, and carry on.
        layer_final: Option<(usize, usize)>,
        /// Corrupt one entry of intermediate tree layer `j` before proving —
        /// "a forged intermediate tree layer".
        layer_data: Option<usize>,
    }

    /// Test twin of [`prove_side`] with a lie injected at one layer's finals.
    fn prove_side_forged(
        layers: &[(Vec<E>, Vec<E>)],
        transcript: &mut Transcript,
        lie: Option<(usize, usize)>,
    ) -> (FTreeSideProof, Vec<E>, E, E) {
        let n = layers.len() - 1;
        let (root_p, root_q) = (layers[0].0[0], layers[0].1[0]);
        absorb_e(transcript, &[root_p, root_q]);
        let mut z: Vec<E> = Vec::new();
        let (mut claim_p, mut claim_q) = (root_p, root_q);
        let mut out = Vec::with_capacity(n);
        for k in 0..n {
            let lam = challenge_goldilocks2(transcript);
            let (cp, cq) = &layers[k + 1];
            let (mut a0, mut a1) = split_lsb(cp);
            let (mut b0, mut b1) = split_lsb(cq);
            let mut eq = eq_weights(&z);
            let mut round_polys = Vec::with_capacity(k);
            let mut y = Vec::with_capacity(k);
            for _ in 0..k {
                let rp = round_poly_ftree(&eq, &a0, &b0, &a1, &b1, lam);
                zkml_reduction::sumcheck_form_b::absorb_round4(transcript, &rp);
                let r = challenge_goldilocks2(transcript);
                eq = fold_ext(&eq, r);
                a0 = fold_ext(&a0, r);
                b0 = fold_ext(&b0, r);
                a1 = fold_ext(&a1, r);
                b1 = fold_ext(&b1, r);
                round_polys.push(rp);
                y.push(r);
            }
            let mut f = [a0[0], b0[0], a1[0], b1[0]];
            if let Some((lk, which)) = lie {
                if lk == k {
                    f[which] += E::one();
                }
            }
            absorb_e(transcript, &f);
            let r = challenge_goldilocks2(transcript);
            claim_p = f[0] + r * (f[2] - f[0]);
            claim_q = f[1] + r * (f[3] - f[1]);
            let mut z_next = Vec::with_capacity(k + 1);
            z_next.push(r);
            z_next.extend_from_slice(&y);
            z = z_next;
            out.push(FTreeLayerProof {
                sc: Sumcheck3ExtProof { round_polys },
                a0: f[0],
                b0: f[1],
                a1: f[2],
                b1: f[3],
            });
        }
        (FTreeSideProof { root_p, root_q, layers: out }, z, claim_p, claim_q)
    }

    fn prove_forged(w: &[B], table: &[B], forge: &Forge) -> FTreeLookupProof {
        let transcript = &mut Transcript::new(b"ftree");
        let n_w = w.len().trailing_zeros() as usize;
        let m = forge.m.clone().unwrap_or_else(|| crate::logup::multiplicities(w, table).unwrap());
        let (t_pad, m_pad) = pad_table(table, &m);
        let n_t = t_pad.len().trailing_zeros() as usize;
        let pcs = LigeroPcs { queries: FTREE_QUERIES };
        let (w_prover, w_comm) = commit_col(&pcs, w, n_w);
        let (m_prover, m_comm) = commit_col(&pcs, &m_pad, n_t);
        transcript.absorb_field_elements(table);
        MultilinearPcs::<B>::absorb_commitment(&pcs, &w_comm, transcript);
        MultilinearPcs::<B>::absorb_commitment(&pcs, &m_comm, transcript);
        let alpha = challenge_goldilocks2(transcript);
        let mut tree_w =
            build_tree(vec![E::one(); w.len()], w.iter().map(|&wi| alpha - lift(wi)).collect());
        if let Some(j) = forge.layer_data {
            tree_w[j].1[0] += E::one();
        }
        let tree_t = build_tree(
            m_pad.iter().map(|&x| lift(x)).collect(),
            t_pad.iter().map(|&tj| alpha - lift(tj)).collect(),
        );
        let (wit, zeta_w, _, _) = prove_side_forged(&tree_w, transcript, forge.layer_final);
        let (tab, zeta_t, _, _) = prove_side_forged(&tree_t, transcript, None);
        let (w_at, w_at_proof) = pcs.open_ext(&w_prover, &zeta_w, transcript);
        let (m_at, m_at_proof) = pcs.open_ext(&m_prover, &zeta_t, transcript);
        FTreeLookupProof { w_comm, m_comm, wit, tab, w_at, w_at_proof, m_at, m_at_proof }
    }

    fn verify_with(table: &[B], n: usize, p: &FTreeLookupProof, g: &FTreeGates) -> bool {
        verify_ftree_lookup_inner(table, n, &mut Transcript::new(b"ftree"), p, g)
    }

    fn verify_ok(table: &[B], n: usize, p: &FTreeLookupProof) -> bool {
        verify_ftree_lookup(table, n, &mut Transcript::new(b"ftree"), p)
    }

    // --- honest ---

    #[test]
    fn honest_lookup_verifies() {
        let mut rng = test_rng();
        let table = table_of(4);
        let w = witness(8, &table, &mut rng);
        let p = prove_ftree_lookup(&w, &table, &mut Transcript::new(b"ftree")).expect("prove");
        assert!(verify_ok(&table, 8, &p));
    }

    #[test]
    fn honest_lookup_verifies_at_non_power_of_two_table() {
        // 12 entries → padded to 16 with (m = 0, t = table[0]) fillers.
        let mut rng = test_rng();
        let table: Vec<B> = (0..12u64).map(B::from).collect();
        let w = witness(7, &table, &mut rng);
        let p = prove_ftree_lookup(&w, &table, &mut Transcript::new(b"ftree")).expect("prove");
        assert!(verify_ok(&table, 7, &p));
    }

    #[test]
    fn honest_lookup_verifies_at_a_larger_shape() {
        let mut rng = test_rng();
        let table = table_of(8); // 256 entries
        let w = witness(12, &table, &mut rng);
        let p = prove_ftree_lookup(&w, &table, &mut Transcript::new(b"ftree")).expect("prove");
        assert!(verify_ok(&table, 12, &p));
    }

    #[test]
    fn forger_is_honest_by_default() {
        let mut rng = test_rng();
        let table = table_of(4);
        let w = witness(8, &table, &mut rng);
        let p = prove_forged(&w, &table, &Forge::default());
        assert!(verify_ok(&table, 8, &p), "the forger must be a faithful prover when told no lies");
    }

    #[test]
    fn no_helper_column_is_committed() {
        // The whole point of the architecture: exactly TWO commitments — the
        // witness and the TABLE-SIZED multiplicity column. No `h`, at any size.
        let mut rng = test_rng();
        let table = table_of(4);
        let w = witness(8, &table, &mut rng);
        let p = prove_ftree_lookup(&w, &table, &mut Transcript::new(b"ftree")).expect("prove");
        let _ = (&p.w_comm, &p.m_comm); // the only two, structurally
        assert_eq!(p.wit.layers.len(), 8);
        assert_eq!(p.tab.layers.len(), 4, "multiplicity side is table-sized, not witness-sized");
    }

    #[test]
    fn tree_root_is_the_fraction_sum() {
        // The arithmetic core against the naive reciprocal sum — the only
        // inverse anywhere in this file, and it is in a test.
        let mut rng = test_rng();
        let n = 6;
        let q: Vec<E> =
            (0..1usize << n).map(|_| lift(B::from(rng.gen_range(1u64..1 << 20)))).collect();
        let p: Vec<E> =
            (0..1usize << n).map(|_| lift(B::from(rng.gen_range(1u64..1 << 10)))).collect();
        let expect: E = p.iter().zip(&q).map(|(&a, &b)| a * b.inverse().unwrap()).sum();
        let tree = build_tree(p, q);
        assert_eq!(tree[0].0[0] * tree[0].1[0].inverse().unwrap(), expect);
    }

    // --- GATE 1: an element NOT in the table ---

    #[test]
    fn honest_prover_refuses_an_out_of_table_element() {
        let mut rng = test_rng();
        let table = table_of(4);
        let mut w = witness(8, &table, &mut rng);
        w[0] = B::from(1000u64);
        assert!(prove_ftree_lookup(&w, &table, &mut Transcript::new(b"ftree")).is_none());
    }

    /// An out-of-table witness proved with the multiplicities of the in-table
    /// original — the cheapest real forgery.
    fn out_of_table_forgery(rng: &mut impl Rng, table: &[B], n: usize) -> FTreeLookupProof {
        let mut w = witness(n, table, rng);
        let m = crate::logup::multiplicities(&w, table).unwrap();
        w[0] = B::from(1000u64);
        prove_forged(&w, table, &Forge { m: Some(m), ..Default::default() })
    }

    #[test]
    fn rejects_an_out_of_table_element() {
        let mut rng = test_rng();
        let table = table_of(4);
        let p = out_of_table_forgery(&mut rng, &table, 8);
        assert!(!verify_ok(&table, 8, &p), "an out-of-table element must be refused");
    }

    #[test]
    fn out_of_table_gate_fails_without_root_equality() {
        // mlp_rf standard: name the gate, then watch it fail when disabled.
        let mut rng = test_rng();
        let table = table_of(4);
        let p = out_of_table_forgery(&mut rng, &table, 8);
        let g = FTreeGates { root_equality: false, ..FTreeGates::ALL };
        assert!(
            verify_with(&table, 8, &p, &g),
            "with root_equality off the out-of-table forgery must PASS — else this \
             test is not watching the gate it names"
        );
    }

    // --- GATE 2: a wrong multiplicity ---

    fn wrong_multiplicity_forgery(rng: &mut impl Rng, table: &[B], n: usize) -> FTreeLookupProof {
        let w = witness(n, table, rng);
        let mut m = crate::logup::multiplicities(&w, table).unwrap();
        let src = m.iter().position(|&x| x > 0).unwrap();
        m[src] -= 1; // same TOTAL count, wrong distribution
        m[(src + 1) % table.len()] += 1;
        prove_forged(&w, table, &Forge { m: Some(m), ..Default::default() })
    }

    #[test]
    fn rejects_a_wrong_multiplicity() {
        let mut rng = test_rng();
        let table = table_of(4);
        let p = wrong_multiplicity_forgery(&mut rng, &table, 8);
        assert!(!verify_ok(&table, 8, &p), "a moved multiplicity must be refused");
    }

    #[test]
    fn wrong_multiplicity_gate_fails_without_root_equality() {
        let mut rng = test_rng();
        let table = table_of(4);
        let p = wrong_multiplicity_forgery(&mut rng, &table, 8);
        let g = FTreeGates { root_equality: false, ..FTreeGates::ALL };
        assert!(verify_with(&table, 8, &p, &g), "root_equality is the gate here");
    }

    #[test]
    fn rejects_an_unbounded_multiplicity() {
        // The multiplicity column is COMMITTED, not range-checked. The soundness
        // sketch claims none is needed: equality of the two rational functions
        // forces the residue at each pole to match, so `m_j` must equal the
        // integer count AS A FIELD ELEMENT. Here is the adversary that claim
        // owes — a multiplicity that is not a small count at all.
        let mut rng = test_rng();
        let table = table_of(4);
        let w = witness(8, &table, &mut rng);
        let true_m = crate::logup::multiplicities(&w, &table).unwrap();
        for bogus in [1u64 << 40, u64::MAX, u64::MAX - 1] {
            let mut m = true_m.clone();
            let j = m.iter().position(|&x| x > 0).unwrap();
            m[j] = bogus;
            let p = prove_forged(&w, &table, &Forge { m: Some(m), ..Default::default() });
            assert!(!verify_ok(&table, 8, &p), "multiplicity {bogus} must be refused");
        }
    }

    #[test]
    fn rejects_a_multiplicity_that_is_a_field_negation() {
        // `u64::MAX` above still reduces to a small field element mod the
        // Goldilocks prime. The sharper adversary sets one bucket to −1 and
        // another to +1 more, which sums correctly over the INTEGERS-mod-p while
        // describing a multiset with a negative count. Only the pole-residue
        // argument rules it out; there is no range check to lean on.
        let mut rng = test_rng();
        let table = table_of(4);
        let w = witness(8, &table, &mut rng);
        let true_m = crate::logup::multiplicities(&w, &table).unwrap();
        let j = true_m.iter().position(|&x| x > 0).unwrap();
        let k = (j + 1) % table.len();

        // Build the padded multiplicity column by hand so one entry is −1.
        let transcript = &mut Transcript::new(b"ftree");
        let n_w = 8;
        let (t_pad, mut m_pad) = pad_table(&table, &true_m);
        m_pad[j] = -B::one();
        m_pad[k] += B::from(true_m[j] + 1);
        let n_t = t_pad.len().trailing_zeros() as usize;
        let pcs = LigeroPcs { queries: FTREE_QUERIES };
        let (w_prover, w_comm) = commit_col(&pcs, &w, n_w);
        let (m_prover, m_comm) = commit_col(&pcs, &m_pad, n_t);
        transcript.absorb_field_elements(&table);
        MultilinearPcs::<B>::absorb_commitment(&pcs, &w_comm, transcript);
        MultilinearPcs::<B>::absorb_commitment(&pcs, &m_comm, transcript);
        let alpha = challenge_goldilocks2(transcript);
        let tree_w =
            build_tree(vec![E::one(); w.len()], w.iter().map(|&wi| alpha - lift(wi)).collect());
        let tree_t = build_tree(
            m_pad.iter().map(|&x| lift(x)).collect(),
            t_pad.iter().map(|&tj| alpha - lift(tj)).collect(),
        );
        let (wit, zeta_w, _, _) = prove_side_forged(&tree_w, transcript, None);
        let (tab, zeta_t, _, _) = prove_side_forged(&tree_t, transcript, None);
        let (w_at, w_at_proof) = pcs.open_ext(&w_prover, &zeta_w, transcript);
        let (m_at, m_at_proof) = pcs.open_ext(&m_prover, &zeta_t, transcript);
        let p =
            FTreeLookupProof { w_comm, m_comm, wit, tab, w_at, w_at_proof, m_at, m_at_proof };
        assert!(!verify_ok(&table, 8, &p), "a negative multiplicity must be refused");
    }

    #[test]
    fn rejects_an_edited_multiplicity_opening() {
        let mut rng = test_rng();
        let table = table_of(4);
        let w = witness(8, &table, &mut rng);
        let mut p = prove_ftree_lookup(&w, &table, &mut Transcript::new(b"ftree")).expect("prove");
        p.m_at += E::one();
        assert!(!verify_ok(&table, 8, &p));
        let g = FTreeGates { pcs_openings: false, table_leaf_tie: false, ..FTreeGates::ALL };
        assert!(verify_with(&table, 8, &p, &g), "pcs_openings + table_leaf_tie are the gates here");
    }

    // --- GATE 3: a forged intermediate tree layer ---

    #[test]
    fn rejects_a_forged_intermediate_layer_final() {
        let mut rng = test_rng();
        let table = table_of(4);
        let w = witness(8, &table, &mut rng);
        // Every layer, every one of the four finals.
        for layer in 0..8usize {
            for which in 0..4usize {
                let p = prove_forged(
                    &w,
                    &table,
                    &Forge { layer_final: Some((layer, which)), ..Default::default() },
                );
                assert!(
                    !verify_ok(&table, 8, &p),
                    "forged final {which} at layer {layer} must be refused"
                );
            }
        }
    }

    #[test]
    fn forged_layer_gate_fails_without_the_layer_tie() {
        // Lie about the LAST layer's `b1`. Two checks stand in the way: the
        // per-layer relation, and the witness leaf tie the corrupted claim then
        // violates. Disable exactly those two and the forgery lands.
        let mut rng = test_rng();
        let table = table_of(4);
        let w = witness(8, &table, &mut rng);
        let p = prove_forged(&w, &table, &Forge { layer_final: Some((7, 3)), ..Default::default() });
        assert!(!verify_ok(&table, 8, &p));
        let g = FTreeGates { layer_tie: false, witness_leaf_tie: false, ..FTreeGates::ALL };
        assert!(verify_with(&table, 8, &p, &g), "layer_tie + witness_leaf_tie are the gates here");
    }

    #[test]
    fn rejects_a_forged_intermediate_layer_value() {
        // A whole tree layer's data corrupted before proving: the layer above
        // it reduces to a sum the parent claim does not predict, so the LAYER
        // SUM-CHECK's own initial-claim check fires (verify3_ext), not the tie.
        let mut rng = test_rng();
        let table = table_of(4);
        let w = witness(8, &table, &mut rng);
        for j in [1usize, 5, 8] {
            let p = prove_forged(&w, &table, &Forge { layer_data: Some(j), ..Default::default() });
            assert!(!verify_ok(&table, 8, &p), "a forged layer {j} must be refused");
        }
    }

    #[test]
    fn rejects_a_forged_root() {
        let mut rng = test_rng();
        let table = table_of(4);
        let w = witness(8, &table, &mut rng);
        let mut p = prove_ftree_lookup(&w, &table, &mut Transcript::new(b"ftree")).expect("prove");
        p.wit.root_p += E::one();
        assert!(!verify_ok(&table, 8, &p));
    }

    // --- structural / transcript gates ---

    #[test]
    fn rejects_a_tampered_witness_opening() {
        let mut rng = test_rng();
        let table = table_of(4);
        let w = witness(8, &table, &mut rng);
        let mut p = prove_ftree_lookup(&w, &table, &mut Transcript::new(b"ftree")).expect("prove");
        p.w_at += E::one();
        assert!(!verify_ok(&table, 8, &p));
    }

    #[test]
    fn rejects_a_table_the_verifier_did_not_agree_to() {
        let mut rng = test_rng();
        let table = table_of(4);
        let w = witness(8, &table, &mut rng);
        let p = prove_ftree_lookup(&w, &table, &mut Transcript::new(b"ftree")).expect("prove");
        let mut other = table.clone();
        other[0] += B::one();
        assert!(!verify_ok(&other, 8, &p));
    }

    #[test]
    fn rejects_a_wrong_arity() {
        let mut rng = test_rng();
        let table = table_of(4);
        let w = witness(8, &table, &mut rng);
        let p = prove_ftree_lookup(&w, &table, &mut Transcript::new(b"ftree")).expect("prove");
        assert!(!verify_ok(&table, 7, &p));
        assert!(!verify_ok(&table, 9, &p));
    }

    #[test]
    fn rejects_a_zero_root_denominator() {
        // DEFENCE IN DEPTH, and honestly labelled as such: with the GKR chain
        // intact, `root_equality` already refuses a zeroed root (P = Σ_i Π_{j≠i}
        // q_j is nonzero when exactly one q vanishes). This gate covers the
        // degenerate 0/0 case the cross-multiply would wave through, and it runs
        // FIRST. There is no fail-without-fix twin for it — see the report.
        let mut rng = test_rng();
        let table = table_of(4);
        let w = witness(8, &table, &mut rng);
        let mut p = prove_ftree_lookup(&w, &table, &mut Transcript::new(b"ftree")).expect("prove");
        p.wit.root_p = E::zero();
        p.wit.root_q = E::zero();
        p.tab.root_p = E::zero();
        p.tab.root_q = E::zero();
        assert!(!verify_ok(&table, 8, &p));
    }

    // -----------------------------------------------------------------------
    // THE GPU ARM. Three things have to be true and only one of them needs a
    // GPU: the dispatch DECISION, the BIT-EXACTNESS of the arm's transcript,
    // and the kernel. The first two are pinned here on every build; the box
    // flips `FTreeArm::Model` to `FTreeArm::Device` in `arm_matches_cpu` and
    // re-asserts the same equalities.
    // -----------------------------------------------------------------------

    #[test]
    fn the_gpu_arm_dispatches_only_the_bottom_layers() {
        let g = FTreeGpu { arm: FTreeArm::Device, min_width: FTREE_GPU_MIN_WIDTH };
        for k in 0..13 {
            assert!(!g.dispatches(k), "layer {k} (width {}) is below 2^13", 1usize << k);
        }
        for k in 13..25 {
            assert!(g.dispatches(k), "layer {k} must go to the device");
        }
        // OFF is off at every width, which is the production shape.
        for k in 0..25 {
            assert!(!FTreeGpu::OFF.dispatches(k));
        }
        // …and `Cpu` stays off however low the threshold is set.
        assert!(!FTreeGpu { arm: FTreeArm::Cpu, min_width: 1 }.dispatches(20));

        // D, from the geometric series. Layer `k`'s sum-check visits
        // 2^(k-1) + … + 1 = 2^k − 1 pairs, so the held-back layers total 2^13
        // visits against the tree's ~2^n. THE NUMBER THE BOX TRIP IS BUYING:
        // whatever rate the device shows applies to essentially all of it.
        let work = |lo: usize, hi: usize| (lo..hi).map(|k| (1u64 << k) - 1).sum::<u64>() as f64;
        for (n, want) in [(20usize, 0.99220), (22, 0.99805), (24, 0.99951)] {
            let d = work(13, n) / work(0, n);
            assert!((d - want).abs() < 1e-5, "n={n}: D={d}, expected ~{want}");
        }
    }

    /// **NO DEVICE UNLESS THE ENV ASKS.** The default is now the host SPEC tree
    /// (`FTreeGpu::DEFAULT`, 64 B/leaf against the arkworks arm's 96), not
    /// `OFF` — but a default is only safe if it can reach no kernel, so the
    /// substantive assertion is the `dispatches` sweep at the end: the default
    /// is a pure host arm at every layer width. `0` still selects the arkworks
    /// oracle explicitly, so a bisect has somewhere to go.
    #[test]
    fn the_arm_is_off_unless_the_env_asks_for_it() {
        // Pure, so this does not have to mutate process-global state under a
        // parallel test runner.
        assert_eq!(FTreeGpu::from_vars(None, None), FTreeGpu::DEFAULT);
        assert_eq!(FTreeGpu::from_vars(Some(""), None), FTreeGpu::DEFAULT);
        assert_eq!(FTreeGpu::from_vars(Some("true"), None), FTreeGpu::DEFAULT);
        assert_eq!(FTreeGpu::DEFAULT.arm, FTreeArm::Spec);
        for k in 0..30 {
            assert!(!FTreeGpu::DEFAULT.dispatches(k), "the default reached a per-layer arm at {k}");
        }
        // `0` is the explicit escape hatch back to the arkworks oracle.
        assert_eq!(FTreeGpu::from_vars(Some("0"), None), FTreeGpu::OFF);
        assert_eq!(FTreeGpu::from_vars(Some("0"), Some("2")), FTreeGpu::OFF);
        // …and a threshold with no mode does NOT switch a device on.
        assert_eq!(FTreeGpu::from_vars(None, Some("2")), FTreeGpu::DEFAULT);
        assert_eq!(
            FTreeGpu::from_vars(Some("1"), None),
            FTreeGpu { arm: FTreeArm::Device, min_width: FTREE_GPU_MIN_WIDTH }
        );
        assert_eq!(
            FTreeGpu::from_vars(Some("2"), Some("512")),
            FTreeGpu { arm: FTreeArm::Model, min_width: 512 }
        );
        // A junk threshold falls back to the default rather than to 0 (which
        // would dispatch every 1-element layer).
        assert_eq!(FTreeGpu::from_vars(Some("1"), Some("banana")).min_width, FTREE_GPU_MIN_WIDTH);
    }

    /// **THE BIT-EXACTNESS GATE.** The arm must reproduce the CPU prover's
    /// transcript exactly — same round polys, same finals, same FS digest — or
    /// it is a self-consistent prover whose proofs `verify_ftree_lookup`
    /// rejects. Mirrors `prove_batch_instances_ext_gpu_matches_cpu_bitexact`.
    fn arm_matches_cpu(arm: FTreeArm) {
        let mut rng = test_rng();
        // (n_w, log_table, min_width). `min_width = 2` dispatches every layer on
        // BOTH sides; the wider pair leaves the top layers and the whole table
        // side on the CPU, which is the production shape in miniature.
        // Box builds only: 2^20 meets the round block cap, 2^21 passes it.
        let wide: &[(usize, u32, usize)] = if cfg!(feature = "cuda_kernels")
            && matches!(arm, FTreeArm::SpecDevice | FTreeArm::SpecModel)
        {
            &[
                (20, 8, 2),
                (20, 8, 1 << 13),
                (21, 8, 2),
                (21, 8, 1 << 13),
                (21, 8, 1 << 16),
                (21, 8, 1 << 18),
                (21, 8, 1 << 20),
            ]
        } else {
            &[]
        };
        let small = [(8usize, 4u32, 2usize), (12, 8, 1 << 9), (10, 6, 1 << 5)];
        for &(n_w, log_t, min_width) in small.iter().chain(wide) {
            let table = table_of(log_t);
            let w = witness(n_w, &table, &mut rng);
            let gpu = FTreeGpu { arm, min_width };
            // `Spec` replaces the whole tree rather than individual layers, so
            // it is never vacuous and never "dispatches"; every other arm must
            // actually reach some layer or the comparison below is CPU-vs-CPU.
            let dispatched = (0..n_w).filter(|&k| gpu.dispatches(k)).count();
            assert!(
                arm == FTreeArm::Spec || dispatched > 0,
                "vacuous: no layer reaches the arm at min_width={min_width}"
            );

            // `b"ftree"` so `verify_ok`'s fresh transcript closes the FS loop.
            let mut tc = Transcript::new(b"ftree");
            let pc = prove_ftree_lookup_arm(&w, &table, &mut tc, FTreeGpu::OFF).expect("cpu prove");
            let mut tg = Transcript::new(b"ftree");
            let pg = prove_ftree_lookup_arm(&w, &table, &mut tg, gpu).expect("arm prove");

            // The digest subsumes every value either side absorbed; the field
            // comparisons below say WHICH one drifted when it does.
            let side = |a: &FTreeSideProof, b: &FTreeSideProof, name: &str| {
                assert_eq!(a.root_p, b.root_p, "{name} root_p (n_w={n_w})");
                assert_eq!(a.root_q, b.root_q, "{name} root_q (n_w={n_w})");
                assert_eq!(a.layers.len(), b.layers.len(), "{name} layer count");
                for (k, (x, y)) in a.layers.iter().zip(&b.layers).enumerate() {
                    assert_eq!(x.sc.round_polys, y.sc.round_polys, "{name} layer {k} round polys");
                    assert_eq!(
                        (x.a0, x.b0, x.a1, x.b1),
                        (y.a0, y.b0, y.a1, y.b1),
                        "{name} layer {k} finals — the `a0 = c0 − λ·b0` recovery"
                    );
                }
            };
            side(&pc.wit, &pg.wit, "witness");
            side(&pc.tab, &pg.tab, "table");
            assert_eq!((pc.w_at, pc.m_at), (pg.w_at, pg.m_at), "leaf openings (n_w={n_w})");
            assert_eq!(tc.digest(), tg.digest(), "FS digest (n_w={n_w}, arm={arm:?})");

            // …and the production verifier accepts it, which closes the loop.
            assert!(verify_ok(&table, n_w, &pg), "the arm's proof must VERIFY (n_w={n_w})");
        }
    }

    #[test]
    fn the_model_arm_is_bit_identical_to_the_cpu_arm() {
        // A/B EQUALITY, SO THE PAD MUST BE OFF. The Ligero hiding pad is ON by
        // default and draws fresh OS entropy per commitment, so two runs of the
        // same computation legitimately differ: the pad enters `v`, `v` is absorbed
        // BEFORE the query squeeze, and every challenge downstream moves. The
        // property under test here is the ARITHMETIC, which the pad does not touch,
        // so it is measured in the deterministic arm. See
        // `zkml_reduction::hash_pcs::pad_len`.
        arm_matches_cpu(FTreeArm::Model);
    }

    /// The SPEC arm carries the whole tree in a second representation and a
    /// second set of round-poly / fold / eq bodies. `arm_matches_cpu` compares
    /// every round poly, all four finals per layer, both leaf openings and the
    /// FS digest against the arkworks oracle, which is exactly the surface a
    /// representation bug would show on.
    ///
    /// `min_width` is meaningless for this arm (it is not per-layer), so the
    /// three shapes reduce to three SIZES — including a witness whose bottom
    /// layers clear `PAR_MIN_PAIRS` in some rounds and not others, since the
    /// serial and rayon reduction orders are separate code paths.
    #[test]
    fn the_spec_arm_is_bit_identical_to_the_cpu_arm() {
        // A/B EQUALITY, SO THE PAD MUST BE OFF. The Ligero hiding pad is ON by
        // default and draws fresh OS entropy per commitment, so two runs of the
        // same computation legitimately differ: the pad enters `v`, `v` is absorbed
        // BEFORE the query squeeze, and every challenge downstream moves. The
        // property under test here is the ARITHMETIC, which the pad does not touch,
        // so it is measured in the deterministic arm. See
        // `zkml_reduction::hash_pcs::pad_len`.
        arm_matches_cpu(FTreeArm::Spec);
    }

    /// **The order gate for the two array sites, and an FS fingerprint is NOT
    /// one.** `split_lsb_spec` (via `unzip_half`) and the `c0 = a0 + λ·b0` fold
    /// are per-index independent and exactly associative, so a parallel map can
    /// only ever break one thing: OUTPUT ORDER. A digest or a sum passes on a
    /// permutation, and the `fs_transcript_fingerprint_golden*` fixtures are all
    /// smaller than one chunk — so this compares element by element, at a size
    /// ABOVE both thresholds (`PAR_MIN_UNZIP` and `PAR_MIN_PAIRS`) and at one
    /// BETWEEN them, against the serial bodies kept verbatim here.
    #[test]
    fn the_split_and_the_c0_fold_are_index_ordered() {
        let lam: S = core::array::from_fn(|k| [0x1234_5678_9abc_def0, 7, 91][k]);
        // 2^12: c0 parallel, split serial. 2^16: both parallel.
        for half in [1usize << 12, 1 << 16] {
            let v: Vec<S> = (0..2 * half)
                .map(|i| core::array::from_fn(|k| [(i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1, i as u64, 91][k]))
                .collect();
            let (mut a, mut b) = (Vec::with_capacity(half), Vec::with_capacity(half));
            for x in 0..half {
                a.push(v[2 * x]);
                b.push(v[2 * x + 1]);
            }
            let (pa, pb) = split_lsb_spec(&v);
            assert_eq!(pa.len(), a.len(), "split half={half}: even length");
            assert_eq!(pb.len(), b.len(), "split half={half}: odd length");
            for x in 0..half {
                assert_eq!(pa[x], a[x], "split half={half}: even[{x}]");
                assert_eq!(pb[x], b[x], "split half={half}: odd[{x}]");
            }
            let c_ser: Vec<S> =
                a.iter().zip(&b).map(|(&p, &q)| sg::s_add(p, sg::s_mul(lam, q))).collect();
            let c_par = c0_fold(&pa, &pb, lam);
            assert_eq!(c_par.len(), c_ser.len(), "c0 half={half}: length");
            for x in 0..half {
                assert_eq!(c_par[x], c_ser[x], "c0 half={half}: [{x}]");
            }
        }
    }

    /// …and at a size where the parallel round-poly reduction and the parallel
    /// fold both fire (`PAR_MIN_PAIRS = 2^12`), which the shapes above are all
    /// too small to reach.
    #[test]
    fn the_spec_arm_is_bit_identical_above_the_parallel_threshold() {
        // A/B EQUALITY, SO THE PAD MUST BE OFF. The Ligero hiding pad is ON by
        // default and draws fresh OS entropy per commitment, so two runs of the
        // same computation legitimately differ: the pad enters `v`, `v` is absorbed
        // BEFORE the query squeeze, and every challenge downstream moves. The
        // property under test here is the ARITHMETIC, which the pad does not touch,
        // so it is measured in the deterministic arm. See
        // `zkml_reduction::hash_pcs::pad_len`.
        let mut rng = test_rng();
        let table = table_of(8);
        let w = witness(14, &table, &mut rng);
        let mut tc = Transcript::new(b"ftree");
        let pc = prove_ftree_lookup_arm(&w, &table, &mut tc, FTreeGpu::OFF).expect("cpu");
        let mut ts = Transcript::new(b"ftree");
        let ps = prove_ftree_lookup_arm(
            &w,
            &table,
            &mut ts,
            FTreeGpu { arm: FTreeArm::Spec, min_width: usize::MAX },
        )
        .expect("spec");
        assert_eq!(tc.digest(), ts.digest(), "FS digest above PAR_MIN_PAIRS");
        for (k, (x, y)) in pc.wit.layers.iter().zip(&ps.wit.layers).enumerate() {
            assert_eq!(x.sc.round_polys, y.sc.round_polys, "witness layer {k} round polys");
            assert_eq!((x.a0, x.b0, x.a1, x.b1), (y.a0, y.b0, y.a1, y.b1), "layer {k} finals");
        }
        assert!(verify_ok(&table, 14, &ps));
    }

    /// **The ungated mirror of the FUSED kernel's driver.** `FtModel` is a
    /// second, independent implementation of the kernel's contract — a plain
    /// serial summation and plain out-of-place folds, sharing no code with
    /// `round_h` or `Fold2` — driven through the SAME `prove_layer_spec` loop
    /// the device uses. `min_width = 2` sends every layer to it on both sides.
    #[test]
    fn the_spec_model_arm_is_bit_identical_to_the_cpu_arm() {
        // A/B EQUALITY, SO THE PAD MUST BE OFF. The Ligero hiding pad is ON by
        // default and draws fresh OS entropy per commitment, so two runs of the
        // same computation legitimately differ: the pad enters `v`, `v` is absorbed
        // BEFORE the query squeeze, and every challenge downstream moves. The
        // property under test here is the ARITHMETIC, which the pad does not touch,
        // so it is measured in the deterministic arm. See
        // `zkml_reduction::hash_pcs::pad_len`.
        arm_matches_cpu(FTreeArm::SpecModel);
    }

    /// …including the `ones` path (the witness side's bottom layer, where
    /// `a0 ≡ a1 ≡ 1` and the two `a` arrays do not exist) at a size where the
    /// host backend's rayon reduction fires and the model's serial one does not.
    #[test]
    fn the_spec_model_arm_is_bit_identical_above_the_parallel_threshold() {
        // A/B EQUALITY, SO THE PAD MUST BE OFF. The Ligero hiding pad is ON by
        // default and draws fresh OS entropy per commitment, so two runs of the
        // same computation legitimately differ: the pad enters `v`, `v` is absorbed
        // BEFORE the query squeeze, and every challenge downstream moves. The
        // property under test here is the ARITHMETIC, which the pad does not touch,
        // so it is measured in the deterministic arm. See
        // `zkml_reduction::hash_pcs::pad_len`.
        let mut rng = test_rng();
        let table = table_of(8);
        let w = witness(14, &table, &mut rng);
        let mut tc = Transcript::new(b"ftree");
        let pc = prove_ftree_lookup_arm(
            &w,
            &table,
            &mut tc,
            FTreeGpu { arm: FTreeArm::Spec, min_width: usize::MAX },
        )
        .expect("spec cpu");
        let mut tm = Transcript::new(b"ftree");
        let pm = prove_ftree_lookup_arm(
            &w,
            &table,
            &mut tm,
            FTreeGpu { arm: FTreeArm::SpecModel, min_width: 2 },
        )
        .expect("spec model");
        assert_eq!(tc.digest(), tm.digest(), "FS digest, model vs host backend");
        for (k, (x, y)) in pc.wit.layers.iter().zip(&pm.wit.layers).enumerate() {
            assert_eq!(x.sc.round_polys, y.sc.round_polys, "witness layer {k} round polys");
            assert_eq!((x.a0, x.b0, x.a1, x.b1), (y.a0, y.b0, y.a1, y.b1), "layer {k} finals");
        }
        assert!(verify_ok(&table, 14, &pm));
    }

    /// The box twin of the fused kernel. Identical assertions, real silicon,
    /// plus the one thing a laptop cannot check: that the device ACTUALLY
    /// FIRED. A run that fell through to the host would pass this perfectly.
    ///
    /// ```text
    /// cargo test --release --features cuda_kernels --lib \
    ///     the_spec_device_arm_is_bit_identical_to_the_cpu_arm -- --ignored --test-threads=1 --nocapture
    /// ```
    #[cfg(feature = "cuda_kernels")]
    #[test]
    #[ignore = "needs a real device; the ungated twin is the_spec_model_arm_is_bit_identical_to_the_cpu_arm"]
    fn the_spec_device_arm_is_bit_identical_to_the_cpu_arm() {
        crate::gpu_dispatch::reset();
        arm_matches_cpu(FTreeArm::SpecDevice);
        let c = crate::gpu_dispatch::snapshot()
            .into_iter()
            .find(|(k, _)| *k == "arg.ftree.fused")
            .map(|(_, c)| c)
            .expect("the fused dispatch site must have been VISITED");
        assert!(c.device > 0, "the fused kernel never fired: {c:?} — this was a CPU-vs-CPU pass");
        assert_eq!(c.launch_failed, 0, "a launch failed: {c:?}");
    }

    #[test]
    fn the_spec_arm_is_never_a_per_layer_dispatch() {
        // If `dispatches` ever returned true for `Spec`, `prove_layer_arm`
        // would hand every layer back `None` and the tree would silently run
        // the arkworks path while the census claimed otherwise.
        let g = FTreeGpu { arm: FTreeArm::Spec, min_width: 1 };
        for k in 0..25 {
            assert!(!g.dispatches(k), "Spec must not dispatch layer {k}");
        }
        assert_eq!(
            FTreeGpu::from_vars(Some("3"), None),
            FTreeGpu { arm: FTreeArm::Spec, min_width: FTREE_GPU_MIN_WIDTH }
        );
        // …but the FUSED arms are per-layer and must dispatch.
        for (mode, arm) in [("4", FTreeArm::SpecDevice), ("5", FTreeArm::SpecModel)] {
            let g = FTreeGpu::from_vars(Some(mode), None);
            assert_eq!(g, FTreeGpu { arm, min_width: FTREE_GPU_MIN_WIDTH });
            assert!(g.is_spec(), "{arm:?} must run the specialised tree");
            assert!(g.dispatches(13) && !g.dispatches(12), "{arm:?} threshold");
        }
        assert!(FTreeGpu { arm: FTreeArm::Spec, min_width: 1 }.is_spec());
        assert!(!FTreeGpu::OFF.is_spec());
    }

    /// The box twin. Identical assertions, real silicon, plus the one thing the
    /// laptop cannot check: that the device arm ACTUALLY FIRED. A run that fell
    /// through to the host would otherwise pass this test perfectly.
    ///
    /// ```text
    /// cargo test --release --features cuda_kernels --lib \
    ///     the_device_arm_is_bit_identical_to_the_cpu_arm -- --ignored --test-threads=1 --nocapture
    /// ```
    #[cfg(feature = "cuda_kernels")]
    #[test]
    #[ignore = "needs a real device; the ungated twin is the_model_arm_is_bit_identical_to_the_cpu_arm"]
    fn the_device_arm_is_bit_identical_to_the_cpu_arm() {
        crate::gpu_dispatch::reset();
        arm_matches_cpu(FTreeArm::Device);
        let c = crate::gpu_dispatch::snapshot()
            .into_iter()
            .find(|(k, _)| *k == "arg.ftree.gkr")
            .map(|(_, c)| c)
            .expect("the ftree dispatch site must have been VISITED");
        assert!(c.device > 0, "the device arm never fired: {c:?} — this was a CPU-vs-CPU pass");
        assert_eq!(c.launch_failed, 0, "a launch failed: {c:?}");
    }

    #[test]
    fn alpha_is_squeezed_after_both_commitments() {
        // FS ORDERING — this repo's dominant defect class, pinned mechanically:
        // a transcript that has absorbed table + w_comm + m_comm must produce a
        // DIFFERENT α than one that has absorbed only the table, and than one
        // that absorbed the commitments in the other order.
        let mut rng = test_rng();
        let table = table_of(4);
        let w = witness(8, &table, &mut rng);
        let pcs = LigeroPcs { queries: FTREE_QUERIES };
        let (_, w_comm) = commit_col(&pcs, &w, 8);
        let m = crate::logup::multiplicities(&w, &table).unwrap();
        let (_, m_pad) = pad_table(&table, &m);
        let (_, m_comm) = commit_col(&pcs, &m_pad, 4);

        let mut t1 = Transcript::new(b"ftree");
        t1.absorb_field_elements(&table);
        let a_table_only = challenge_goldilocks2(&mut t1);

        let mut t2 = Transcript::new(b"ftree");
        t2.absorb_field_elements(&table);
        MultilinearPcs::<B>::absorb_commitment(&pcs, &w_comm, &mut t2);
        MultilinearPcs::<B>::absorb_commitment(&pcs, &m_comm, &mut t2);
        let a_bound = challenge_goldilocks2(&mut t2);

        let mut t3 = Transcript::new(b"ftree");
        t3.absorb_field_elements(&table);
        MultilinearPcs::<B>::absorb_commitment(&pcs, &m_comm, &mut t3);
        MultilinearPcs::<B>::absorb_commitment(&pcs, &w_comm, &mut t3);
        let a_swapped = challenge_goldilocks2(&mut t3);

        assert_ne!(a_bound, a_table_only, "α must bind the commitments");
        assert_ne!(a_bound, a_swapped, "α must bind their ORDER");
    }
}

// ---------------------------------------------------------------------------
// THE VIRTUAL-WITNESS SEAM — its own gates.
//
// `committed_requant`'s gates exercise this end to end, but the seam is what the
// cast and `wide_exp` families will wire through next and a seam nobody has
// watched refuse anything is not a seam. These three are deliberately at the
// PRIMITIVE, over a table with no requant in it.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod virtual_tests {
    use super::*;
    use ark_std::{rand::Rng, test_rng};

    /// A `μ`-tagged merged table, the shape every family builds: two sub-tables
    /// of different widths, each offset by its own tag, so no witness value of
    /// one width can be covered by a row of the other.
    fn merged(mu: E, widths: [u32; 2]) -> Vec<E> {
        let mut t = Vec::new();
        for (k, &b) in widths.iter().enumerate() {
            let tag = mu * lift(B::from(1 + k as u64));
            t.extend((0u64..1u64 << b).map(|v| lift(B::from(v)) + tag));
        }
        t
    }

    fn witness(n: usize, mu: E, widths: [u32; 2], rng: &mut impl Rng) -> Vec<E> {
        (0..n)
            .map(|i| {
                let k = (i * 2 / n).min(1);
                let v: u64 = rng.r#gen::<u64>() % (1u64 << widths[k]);
                lift(B::from(v)) + mu * lift(B::from(1 + k as u64))
            })
            .collect()
    }

    fn pcs() -> LigeroPcs {
        LigeroPcs { queries: FTREE_QUERIES }
    }

    /// **THE WITNESS/TABLE SPLIT FIRES, AND IT IS NOT A LEAF KEY.**
    ///
    /// The `ZKML_LAZY_MIRROR` failure is a key that is declared, documented,
    /// printed and read by nothing; the double-count failure is a key that is
    /// read by the leaf sum it was supposed to explain. This pins both for
    /// [`gkr_side`]: the two keys appear in the registry after a two-sided
    /// prove, and neither carries a [`crate::profile::ALL_LEAF_PREFIXES`]
    /// prefix, so neither is added to `LEAF Σ`.
    ///
    /// Presence, not a delta: the registry is process-global and this suite
    /// runs in parallel, so any arithmetic on it would be a race.
    #[test]
    fn the_gkr_sides_are_keyed_separately_and_neither_is_a_leaf() {
        for k in ["ftree.wit_side", "ftree.tab_side"] {
            assert!(
                !crate::profile::is_leaf_key(k),
                "{k} must NOT be a leaf prefix: it nests inside `arg.ftree.gkr`, and a leaf \
                 inside a leaf is double-counted (179.5 % with zero residue was the tell)"
            );
        }
        let mut rng = test_rng();
        let mu = lift(B::from(0x5EEDu64));
        let widths = [6u32, 5];
        let table = merged(mu, widths);
        let w = witness(1 << 8, mu, widths, &mut rng);
        let was = crate::profile::enabled();
        crate::profile::set_enabled(true);
        let mut tp = Transcript::new(b"ftree-virtual");
        let out = prove_ftree_virtual(&w, &table, &pcs(), &mut tp, false);
        crate::profile::set_enabled(was);
        out.expect("prover");
        let rows = crate::profile::report();
        for k in ["ftree.wit_side", "ftree.tab_side"] {
            let n = rows.iter().find(|(s, _, _)| *s == k).map(|(_, _, n)| *n).unwrap_or(0);
            assert!(n > 0, "the key `{k}` never fired — it is instrumentation that instruments nothing");
        }
    }

    /// The round trip, and the CONTRACT: the point the prover hands back is the
    /// point the verifier lands on, and `w(ζ)` is the MLE the caller will tie to
    /// its own column openings.
    #[test]
    fn the_virtual_arm_round_trips_and_the_two_sides_agree_on_the_point() {
        let mut rng = test_rng();
        let mu = lift(B::from(0x5EEDu64));
        let widths = [6u32, 5];
        let table = merged(mu, widths);
        let w = witness(1 << 10, mu, widths, &mut rng);

        let mut tp = Transcript::new(b"ftree-virtual");
        let (proof, zeta_p) = prove_ftree_virtual(&w, &table, &pcs(), &mut tp, false).expect("prover");
        let mut tv = Transcript::new(b"ftree-virtual");
        let (zeta_v, w_at) =
            verify_ftree_virtual(&table, 10, &pcs(), &mut tv, &proof, false).expect("VERIFIED");
        assert_eq!(zeta_p, zeta_v, "the prover's opening point IS the verifier's");
        assert_eq!(
            w_at,
            eval_ext_mle(&w, &zeta_v),
            "the returned value must be the virtual witness's MLE — this is the whole \
             contract the caller discharges against its own openings"
        );
    }

    /// An off-table element is refused by the PROVER, before an instance exists:
    /// `multiplicities_ext` cannot place it. Same refusal the committed-helper
    /// arm gives, which is why swapping arms is not a soundness change.
    #[test]
    fn the_virtual_arm_refuses_an_out_of_table_element() {
        let mut rng = test_rng();
        let mu = lift(B::from(0x5EEDu64));
        let widths = [6u32, 5];
        let table = merged(mu, widths);
        let mut w = witness(1 << 8, mu, widths, &mut rng);
        // In range for its VALUE but carrying the other sub-table's tag — the
        // exact confusion the `μ` tag exists to refuse.
        w[3] = lift(B::from(1u64)) + mu * lift(B::from(3u64));
        let mut tp = Transcript::new(b"ftree-virtual");
        assert!(prove_ftree_virtual(&w, &table, &pcs(), &mut tp, false).is_none());
    }

    /// A tampered root fraction is REFUSED and the restore VERIFIES, so the line
    /// above is the identity gate and not a transcript that diverged.
    #[test]
    fn a_tampered_root_is_refused_and_the_restore_verifies() {
        let mut rng = test_rng();
        let mu = lift(B::from(0x5EEDu64));
        let widths = [6u32, 5];
        let table = merged(mu, widths);
        let w = witness(1 << 8, mu, widths, &mut rng);
        let mut tp = Transcript::new(b"ftree-virtual");
        let (mut proof, _) = prove_ftree_virtual(&w, &table, &pcs(), &mut tp, false).expect("prover");

        let ok = |p: &FTreeVirtualProof| {
            let mut tv = Transcript::new(b"ftree-virtual");
            verify_ftree_virtual(&table, 8, &pcs(), &mut tv, p, false).is_some()
        };
        assert!(ok(&proof), "the untampered proof must VERIFY");
        let saved = proof.m_at;
        proof.m_at += E::one();
        assert!(!ok(&proof), "a tampered `m_at` must be REFUSED");
        proof.m_at = saved;
        assert!(ok(&proof), "the RESTORE must verify");
    }

    /// The specialised tree and the arkworks oracle produce the SAME proof over
    /// GF(p²) leaves — the `LeafBase::Ext` addition did not fork the algebra,
    /// only the representation. Same guarantee
    /// `the_spec_arm_is_bit_identical_to_the_cpu_arm` gives the base-field path.
    #[test]
    fn the_spec_arm_is_bit_identical_on_ext_leaves() {
        let mut rng = test_rng();
        let mu = lift(B::from(0x5EEDu64));
        let widths = [6u32, 5];
        let table = merged(mu, widths);
        let w = witness(1 << 9, mu, widths, &mut rng);
        // NO HIDING GUARD NEEDED, AND THAT IS THE POINT OF THE CHANGE THAT
        // DELETED IT. This used to hold `no_hiding_pad()`, because hiding was ON
        // by default from a process-wide `ZKML_PCS_HIDE` and drew fresh OS entropy
        // per commitment — so an equality across two proofs was non-deterministic
        // unless every test that wanted determinism remembered to say so.
        //
        // The bit now lives on the commitment (`LigeroCommitment { root, hide }`)
        // and the prover's policy comes from `ZKML_HIDE`, which is unset here, so
        // `HidingPolicy::OPEN` gives `hide: false` and this comparison is
        // deterministic by construction rather than by remembering. A test that
        // wants the padded arm now asks for it at the commit.
        let digest = |gpu: FTreeGpu| {
            let mut t = Transcript::new(b"ftree-virtual");
            let (p, z) = prove_ftree_virtual_arm(&w, &table, &pcs(), &mut t, gpu, false).expect("prover");
            (p.wit.root_p, p.wit.root_q, p.tab.root_p, p.tab.root_q, p.m_at, z)
        };
        assert_eq!(digest(FTreeGpu::OFF), digest(FTreeGpu::DEFAULT));
    }

    // -----------------------------------------------------------------------
    // THE MULTIPLICITY COLUMN'S CLASS — `logup_ftree_verify::multiplicity_hides`
    // -----------------------------------------------------------------------

    /// **THE POLICY HALF AND THE PROMISE HALF, separately.** `multiplicity_hides`
    /// is a conjunction and both conjuncts have to be load-bearing: an `open` run
    /// must not pay a pad (or `the_open_profile_is_byte_identical_to_a_flag_off_
    /// run` breaks), and a private run at a width that cannot carry `K·T` must
    /// not CLAIM one (or `verify_ext` refuses every opening).
    #[test]
    fn the_multiplicity_class_is_a_policy_and_a_promise() {
        use zkml_reduction::logup_ftree_verify::multiplicity_hides;
        let t = FTREE_QUERIES;
        // POLICY: never, at any width, under `open`.
        for nv in 1..=26 {
            assert!(!multiplicity_hides(nv, t, false), "open must not pad (n_t = {nv})");
        }
        // PROMISE: the shipped families' tables are wide enough…
        assert!(multiplicity_hides(26, t, true), "the wide-exp merged table (2^26)");
        assert!(
            multiplicity_hides(zkml_reduction::committed_rowscale::range_table_vars(), t, true),
            "the row-scale range table"
        );
        // …and a narrow one is refused rather than half-padded. `lc_split` has no
        // legal split below `lc = 13` at `T = 342`, so `hiding_pad_len` would cap
        // at `m_cols/2 < K·T` and the commitment would mask fewer openings than
        // it is allowed to serve.
        assert!(!multiplicity_hides(8, t, true), "a 2^8 table cannot carry K*T");
    }

    /// **THE CAST FAMILY CANNOT HIDE ITS MULTIPLICITIES AT `T = 40`** — the one
    /// hole `docs/findings/activation-commitment-hiding.md` leaves open, held
    /// here so it cannot be forgotten and cannot be silently fixed.
    ///
    /// `committed_cast_lean::QUERIES` is 40; `hash_pcs::pad_len` returns 0 below
    /// `MIN_PCS_QUERIES`; so `hiding_is_a_promise_here` refuses a hiding
    /// commitment at EVERY width this family can reach. Both cast call sites
    /// therefore pass `private = true` and receive `false`, which is honest
    /// rather than a policy read that does nothing.
    ///
    /// **When this goes red, the cast has started running at the shipped `T` and
    /// its two `multiplicity_hides` call sites must start reading
    /// `AttnPublic::private_run` instead of the literal `true`.**
    #[test]
    fn the_cast_family_cannot_hide_its_multiplicities_at_t_40() {
        use zkml_reduction::logup_ftree_verify::multiplicity_hides;
        let q = zkml_reduction::committed_cast_lean::QUERIES;
        assert!(
            q < zkml_verifier::sound_inference::MIN_PCS_QUERIES,
            "the premise: the cast runs BELOW the shipped query count"
        );
        for nv in 1..=26 {
            assert!(
                !multiplicity_hides(nv, q, true),
                "at T = {q} no width can carry a hiding pad — n_t = {nv}"
            );
        }
    }

    /// **THE SEAM'S SCREEN, BOTH DIRECTIONS, AT THE PRIMITIVE.** The wire carries
    /// no hiding bit (`proof_wire`'s `LigeroCommitment::get` decodes every
    /// intermediate root as `open`), so the auditor cannot COMPARE a declared
    /// class — it DERIVES one and rebuilds the commitment at that width. This is
    /// the gate that says the derivation binds: an honest proof verifies at its
    /// own class and is refused at the other one, whichever way round.
    ///
    /// Every family inherits it, which is why it lives here and not four times
    /// over — `MEMORY: fix-one-grep-for-siblings`.
    #[test]
    fn the_seam_refuses_a_multiplicity_column_of_the_wrong_class() {
        let mut rng = test_rng();
        let mu = lift(B::from(0x5EEDu64));
        // 2^13 rows: the narrowest table `lc_split` has a legal hiding split for
        // at `T = 342`, so the pad is a promise and both arms are reachable.
        let widths = [12u32, 12];
        let table = merged(mu, widths);
        assert_eq!(table.len(), 1 << 13);
        let w = witness(1 << 10, mu, widths, &mut rng);

        for hide in [false, true] {
            let mut tp = Transcript::new(b"ftree-class");
            let (proof, _) =
                prove_ftree_virtual(&w, &table, &pcs(), &mut tp, hide).expect("prover");
            assert_eq!(proof.m_comm.hide, hide, "the prover must build the class it was asked for");

            let mut tv = Transcript::new(b"ftree-class");
            assert!(
                verify_ftree_virtual(&table, 10, &pcs(), &mut tv, &proof, hide).is_some(),
                "honest at hide={hide} must VERIFY at hide={hide}"
            );
            let mut tx = Transcript::new(b"ftree-class");
            assert!(
                verify_ftree_virtual(&table, 10, &pcs(), &mut tx, &proof, !hide).is_none(),
                "a column of class {hide} must be REFUSED against a statement of class {}",
                !hide
            );
        }
    }
}
