//! **Design L** — the LEAN committed cast (`FUSED_CAST_COSTING.md` §3, §8
//! "NEEDS-PROTOTYPE"), built and measured against the standalone prototype in
//! [`crate::committed_cast`].
//!
//! The costing established the target: **F-lite at 7 committed columns per cast
//! element** (4 at `f ≤ 21`, 12 with a saturation branch) against the standalone
//! prototype's MEASURED 64, with the attribution
//! `−34 saturation, −15 shared direct range table, −5 virtualise, −2 one LogUp
//! instance, −1 w`. Every one of those levers except the last is available to a
//! STANDALONE cast; this module takes them.
//!
//! # The four levers, as implemented
//!
//! 1. **The lookup witness is VIRTUAL.** The standalone prototype commits a
//!    λ-folded alphabet column and, per range group, a *concatenation* of the
//!    limb columns it already committed — 1 + 12 columns of pure redundancy
//!    (`COMMITTED_CAST_DESIGN.md` §6.4). Here the LogUp's witness column is
//!    never committed: every entry is an AFFINE form in already-committed
//!    columns, so the verifier reconstructs `w(pt_b)` from openings of the
//!    constituents at `pt_b`'s low half. The fold tie and the recomposition ties
//!    stop being separate checks and become *the definition* of the witness.
//! 2. **ONE LogUp instance for the whole argument.** The alphabet lookup and
//!    every range lookup share one tagged table
//!    (`value + μ·tag`, `μ` squeezed after the commitments), one multiplicity
//!    vector, one helper pair and one pair of sum-checks. §6 of the costing:
//!    below ~4 columns the commit stops binding and INSTANCE COUNTS dominate.
//! 3. **A DIRECT range table when it fits.** `U ∈ [0, 2·HB]` needs `f + 6` bits.
//!    If the shared table is at least that wide, `U` and `V` are committed and
//!    looked up whole — **zero limb columns**. Otherwise both are limbed.
//!    `V` is a COLUMN in both regimes, and it has to be: see the table below.
//! 4. **No saturation branch — a PUBLIC SPARSE EXCEPTION LIST instead.**
//!    Backward saturation is MEASURED zero (`crate::cast_census`), forward is
//!    MEASURED zero, so the branch is dead weight in the common case. Design F's
//!    F-sat costs `+b, +sgn, +⌈62/W⌉` columns *on every element* to handle a set
//!    that is empty. Here a saturating element is named EXPLICITLY, by index, in
//!    the proof.
//!
//! ## Why the exception list is not a hole
//!
//! The list is PUBLIC, so `e(x)` — the indicator of the listed indices — is a
//! public sparse multilinear the verifier evaluates itself, in `O(#exceptions ·
//! n_vars)`. The main constraint is weighted by `eq(τ,x)·(1 − e(x))`, so listed
//! elements are excluded from it *without a committed selector*: the ±5 columns
//! F-sat spends on `b`/`sgn`/`Aov` limbs cost **zero** here, and the marginal
//! cost of the mechanism when the list is empty is **exactly zero** (one length
//! field in the transcript).
//!
//! Each listed element is then checked directly, against `rounding_ok`'s
//! saturation branch, from three openings at that element's own binary point:
//!
//! * `|w| ≥ T`  — blocks a FALSE saturation claim (AC-8). This is the check that
//!   makes the mechanism sound: without it, listing an index would be a free
//!   escape from the rounding constraint.
//! * `a = ±T` with the sign of `w`, and `q = 1` — the format's top row with a
//!   matching sign (AC-6), which is exactly what the reference demands.
//!
//! An element the prover *fails* to list stays under the main constraint, and a
//! saturating `|w|` has no alphabet row within a half-ulp, so `U` leaves its
//! range and the argument refuses (AC-7). Both directions are gated.
//!
//! **The privacy cost is proportional to the list**, and the list is measured
//! empty. An element on it is disclosed as completely as the reveal path
//! disclosed every element; nothing else is.
//!
//! # The construction
//!
//! Public constants, functions of `f` and the format alone: `K_MAX = 5`,
//! `MANT_MAX = 15`, `T = MANT_MAX·2^(f+K_MAX)`, `HB = 2^(f+K_MAX−1)`.
//! The chain carries `w·2^-f`; the committed column is the INTEGER `w`, and the
//! public `2^-f` is reapplied once at the claim boundary.
//!
//! | col | meaning | committed? |
//! |---|---|---|
//! | `w` | the wide value as a signed integer at frac `f` | YES (forwardable only under fusion) |
//! | `a` | the fp8 output at frac `f`: `± mant·2^(f+k)` | YES |
//! | `q` | `2^(K_MAX − k)` | YES |
//! | `U` | `HB − q·(w − a)` | YES if `f+6 ≤ W`, else its limbs |
//! | `V` | `2·HB − U` | YES if `f+6 ≤ W`, else its limbs |
//!
//! **`V` IS COMMITTED IN BOTH REGIMES, and the direct regime is where that was
//! learned.** It used to have no columns when `U` was direct, under the comment
//! "`U ≤ 2·HB` is what the table width gives when `2^W − 1 ≥ 2·HB`". That
//! implication runs BACKWARDS: `2^W − 1 ≥ 2·HB` says the table is WIDE ENOUGH to
//! hold `2·HB`, not that `U` is at most `2·HB`. A width bound can never give an
//! INCLUSIVE bound at `2·HB = 2^(f+5)`, because that value needs `f+6` bits and
//! `2^(f+6) − 1` is what the table admits — twice too much. With `U` free to
//! `2^W` the residual budget is ~3× the half-ulp, i.e. MORE THAN A FULL ULP:
//! red team round 15 cast 288.0 to fp8 320.0 at `site_params(10)` and
//! `verify_lean_cast` accepted
//! (`exposure_the_direct_regime_never_bounds_u_from_above`). The only thing that
//! bounds `U` from above is the tie against a SEPARATELY RANGE-CHECKED `V`, so
//! `V` costs one column at a direct site — see [`layout`] for the price.
//!
//! ```text
//! Z1   (1 − e(x)) · [ q·(w − a) + U − HB ] = 0            deg 2, ONE zero-check
//! L1   (a, q) ∈ the 256-row fp8 alphabet                  } ONE tagged
//! L2   U, V ∈ [0, 2^W)  (or their limbs)                  } LogUp instance
//! ```
//!
//! `U + V = 2·HB` is a CONSTRAINT on two separately range-checked columns, so
//! `U, V ≥ 0` forces
//! `|q·(w−a)| ≤ HB` **inclusive on both ends** — which is what `rounding_ok`'s
//! `≤` means, so ties are accepted on both sides with no extra work (AC-4).
//! Subnormals are the `k = −9` rows of the alphabet and need no branch (AC-5).
//!
//! # The claim interface is the REVEAL PATH's, unchanged
//!
//! `committed_cast` states its out-claim on the packed CODE column, so a caller
//! would need an extra lookup-derived column to wire it in. Here the committed
//! `a` IS the fp8 value scaled by the public `2^f`, so
//! `a~(pt) = 2^f · out_field~(pt)` and the incoming claim ties to it directly.
//! **Design L is claim-compatible with `cast::prove_chained_multi_ext`.**
//!
//! # What it does NOT close (stated, per the guardrail)
//!
//! * `frac_bits` is prover-supplied, exactly as in the reveal path
//!   (`COMMITTED_CAST_DESIGN.md` §3.6). Nothing here changes that.
//! * **`w` is NOT range-checked**, and that is a deliberate, measured
//!   divergence from the reveal path — see [`LeanParams::bound_w`] and
//!   `the_unbounded_w_gap_is_real`. The reveal path's `magnitude_in_budget`
//!   (`mag < 2^62`) has no analogue in a committed argument that never reads
//!   `w` as a record, and `FUSED_CAST_COSTING.md` §3.3 asserted the check
//!   "disappears". It does not disappear for free: over Goldilocks
//!   `q·(w − a) ≡ HB − U (mod p)` is satisfiable by a wrapped `w`, so the
//!   integer argument in §3.3 is a `MEMORY: u64-bounds-vacuous-over-Goldilocks`
//!   defect. `bound_w` adds the range check that closes it and the measurement
//!   reports both arms. **The width of that check is [`W_BITS`] = 48, NOT the
//!   reveal path's 63** — at 63 the wrap is still reachable through `q`, which
//!   reaches `2^14` on the subnormal rows. 50 is the widest that cannot wrap;
//!   48 is the widest that keeps the merged lookup at EIGHT slots, and that is
//!   why it is 48. Read [`W_BITS`] before touching it.
//! * Ligero is not hiding and the multiplicity vector is a revealed histogram —
//!   `COMMITTED_CAST_DESIGN.md` §4 carries over verbatim. **That second clause
//!   is arm-dependent since 2026-09-14**: under [`cast_ftree_on`] the
//!   multiplicity vector is COMMITTED, not revealed, and the histogram channel
//!   over the merged table closes. See below.
//!
//! # THE LOOKUP IS 70.1-72.1 % OF THIS ARGUMENT, AND THERE IS A SECOND ARM FOR IT
//!
//! [`cast_ftree_on`] discharges the ONE merged lookup through the LogUp-GKR
//! fraction tree instead of the committed helper: no inverse, no helper column,
//! and the multiplicity vector committed rather than revealed.
//! `DISCHARGE_FLOOR.md` §8.11.5, `examples/ccast_site_rho 18 21 5 5 both`,
//! `RAYON_NUM_THREADS=3`, all three arms alternating in one process, three runs,
//! both wired sites at `2^18`-`2^21`:
//!
//! | | LogUp arm | ftree arm | ratio |
//! |---|---:|---:|---|
//! | the LOOKUP | 70.1-72.1 % of the wall | 34.5-44.0 % of the wall | **3.1-4.5x faster** `[M]` |
//! | the CONSTRAINT SYSTEM (10 commits, the 2-slot zero-check, 2x10 openings) | — | — | **0.97-1.29 — a CONTROL** `[M]` |
//! | the family, min-of-15 | — | — | **2.25-2.43x faster** `[M]` |
//! | the VERIFIER, min-of-15 | — | — | **1.24-1.81x faster** `[M]` |
//!
//! **The `70.7 %` `DISCHARGE_FLOOR.md` §9.5 carried as `[D]` from §8.3's phase
//! split is now `[M]`, and it is scale-flat.** The ceiling on any lookup-side
//! route for this family is therefore `3.34-3.58x` — 1.5x requant's
//! `1.75-1.93x` (§8.11.4) — and the tree banks `2.25-2.43x` of it, i.e. 63-73 %
//! where requant banked ~89 %. What is left is `arg.ftree.gkr` itself (29.9 %
//! of the tree arm's wall at `2^21`) and the 10 committed data columns.
//!
//! On BYTES this is the family where committing WINS, and the tree moves the
//! crossover against the reveal a full octave, from `2^19`-`2^20` to
//! `2^18`-`2^19`. At the `2^21` site: reveal 11 777 495 B, committed LogUp
//! 7 969 891 B (1.48x smaller), committed ftree 5 081 335 B (**2.32x smaller**).
//! The lookup sub-term alone is **16.5x to 32.0x** smaller and the tree's is
//! FLAT in `N` (88.9 kB at `2^18`, 93.2 kB at `2^21`) — the multiplicity vector
//! is one Merkle root and one opening, and only the GKR round count grows.
//!
//! **ON THE WIRE since `wire::VERSION` 16.** [`crate::proof_wire`]'s
//! `LeanCastProof` codec writes `lookup` as one discriminant byte then the arm;
//! before v16 `put` PANICKED on the tree variant and an ON run verified IN
//! PROCESS ONLY. The verifier still refuses the arm its own process did not
//! ask for, so the byte is a parse guide and never the prover's choice.

pub use crate::committed_cast_logup::LogupInstVirtual;
#[cfg_attr(feature = "field_k3", allow(unused_imports))]
use crate::committed_cast_logup::verify_logup_virtual;
use crate::dyadic::Dyadic;
use crate::logup_ftree_verify::{verify_ftree_virtual, FTreeVirtualProof};
use crate::fp8::Fp8;
use crate::goldilocks::{challenge_goldilocks2, Goldilocks as B, Ext as E};
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt};
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::{verify3_ext, Sumcheck3ExtProof};
use crate::transcript::Transcript;
use ark_ff::{One, PrimeField, Zero};

/// 241 queries: 2^-100.02 per opening at rate 1/2 with no pad.
pub const QUERIES: usize = 241;
pub const K_MAX: i32 = 5;
/// The SMALLEST dyadic exponent in the fp8 alphabet — the subnormal shelf's
/// `-BIAS-2 = -9` (`fp8::Fp8::dyadic`). It is here because `q = 2^(K_MAX − k)`
/// is largest exactly there, and that maximum is what sizes [`W_BITS`].
pub const K_MIN: i32 = -9;
pub const MANT_MAX: u64 = 15;

/// The top mantissa of the `k = K_MAX` row on a grid (spec v1.3.2 10.15 (b)).
pub fn fp8_mant_max(g: crate::fp8::Fp8Grid) -> u64 {
    crate::fp8::Fp8::max_dyadic_on(g).0 as u64
}

/// Is the fp8 dyadic `(mant, k)` a value of grid `g`? Only OCP448 drops a row:
/// `0x7F`/`0xFF` (`(15, K_MAX)`) are NaN there.
pub fn fp8_on_grid(g: crate::fp8::Fp8Grid, mant: u32, k: i32) -> bool {
    k < K_MAX || mant as u64 <= fp8_mant_max(g)
}

/// `log2(max q)`. `q = 2^(K_MAX − k)` over the alphabet, so the largest `q` is
/// the `k = K_MIN` subnormal row's `2^14`.
pub const Q_MAX_BITS: u32 = (K_MAX - K_MIN) as u32;

/// **How many bits the `w` limbs bound, sign shift included — and WHY it is not
/// `MANTISSA_BITS + 1`, and why it is no longer the MAXIMAL 50 either.**
///
/// Z1 is `q·(w − a) + U − HB = 0` over Goldilocks, and that field equation only
/// implies the INTEGER equation the whole argument is stated over while the
/// integer value cannot reach `p`. With `w ∈ [−2^(W_BITS−1), 2^(W_BITS−1))`:
///
/// ```text
///   |q·w|      <= 2^Q_MAX_BITS · 2^(W_BITS−1)  =  2^61
///   |q·a|      <= MANT_MAX·2^(f+K_MAX) = T                 (q and a share a row)
///   |U − HB|   <= HB = 2^(f+K_MAX−1)
///   T + HB     =  31·2^(f+4)  <  2^47                       (f <= 38)
///   total      <  2^61 + 2^47  <  p = 2^64 − 2^32 + 1       ✔
/// ```
///
/// `64 − Q_MAX_BITS = 50` is the LARGEST width for which that holds — one bit
/// wider and `2^Q_MAX_BITS · 2^W_BITS = 2^64 > p`, and the wrap is back. **48 is
/// not the largest sound width, it is the largest USEFUL one**, and the two bits
/// are given up on purpose: see "why 48 and not 50" below.
///
/// The old width — `scale::MANTISSA_BITS + 1 = 63`, the reveal path's magnitude
/// budget — was 15 bits too wide, and the gap was an ACCEPTED FORGERY:
/// `q = 2^14, a = 0, U = 1, w = (p + HB − 1)/2^14 = 2^50 − 2^18 + 2^8` makes
/// `q·w = p + (HB − 1)`, so Z1 holds mod p with an in-range `U` while a value of
/// ~2^32 casts to fp8 ZERO. `cast::rounding_ok` refuses the same pair over
/// `i128` (`exposure_1_a_wrapped_product_casts_2_pow_32_to_zero_and_verifies`,
/// red team round 14). 48 is strictly inside 50, so that fix is not weakened —
/// the soundness margin GROWS by 4x.
///
/// # Why 48 and not 50 — the whole reason this constant is not just `64 − Q`
///
/// The cost of a committed argument is driven by LOGUP SLOTS, not by committed
/// columns: measured on the box at 2^24, LogUp is 76.7% of `arg.ccast_lean` at
/// 188.8 ns per slot-element against 23.4 ns per column-element for the base
/// commits. [`slots`] pads its count to a power of two, and the width feeds it
/// through `⌈W_BITS / range_bits⌉` `w`-limbs:
///
/// ```text
///   W_BITS = 50, SITE_RANGE_BITS = 16 -> w_limbs [16,16,16,2] -> 4
///     1 Fold + 2 U-limbs + 2 V-limbs + 4 w-limbs =  9 raw -> 16 padded (7 PAD)
///   W_BITS = 48, SITE_RANGE_BITS = 16 -> w_limbs [16,16,16]   -> 3
///     1 Fold + 2 U-limbs + 2 V-limbs + 3 w-limbs =  8 raw ->  8 padded (0 PAD)
/// ```
///
/// Two bits of `w` headroom nobody uses were costing HALF the LogUp witness,
/// and 7 of the 16 slots were `Slot::Pad` — one repeated constant `mu·tag`
/// carried through the full sumcheck at full price. Zero table growth, zero wire
/// growth, soundness strictly better. The width-2 sub-table goes away with them.
///
/// Note the 8 raw slots hold only for `u_limbs().len() == 2`, i.e. `f <= 26`
/// (`u_bits = f + 6 <= 32`). Above that `U`/`V` take a third limb each and the
/// count is 10, which pads back to 16 — so a site at `f >= 27` gets no win from
/// this constant. Every wired site is `f = 18` or `f = 22`.
///
/// # The COMPLETENESS side, stated
///
/// This is a real, narrower budget than the reveal path's `2^62`: a wide buffer
/// whose integer at `target_frac` reaches `2^47` cannot be witnessed on this arm
/// and `build_witness` returns `None` rather than truncating a limb. It is above
/// every honest value the argument needs, at every frac the gate admits:
/// the cast SATURATES at `T = MANT_MAX·2^(f+K_MAX)`, so the whole non-exception
/// band `[0, T + HB]` is `31·2^(f+4) = 2^(f+8.955)`, which is under `2^47`
/// exactly while `f <= 38` — which is why 38 is the largest frac THIS WIDTH
/// serves. [`crate::cast::COMMITTED_CAST_FRAC_MAX`] is 53; above frac 40 the
/// cap is [`W_BITS_ROW`]'s and not this constant's — see [`fp8_row_halfulp`]. The measured production sites (post-RMSNorm
/// activations, `target_frac` 18 and 22) sit at `2^26.95` / `2^30.95`, i.e.
/// 16.0 / 20.0 bits below the bound; the old 50/40 pairing left the WORST
/// admissible frac only `2^49 / 2^48.955` = 0.045 bits of room, so the honest
/// band is materially LESS tight now, not more.
///
/// # IT IS NO LONGER THE ONLY WIDTH — read [`fp8_w_bits`]
///
/// 48 is the width at every frac up to 38, which is every site that has ever
/// been wired, and nothing about those sites moves. Fracs 39 and 40 take
/// [`W_BITS_WIDE`], for the reason that constant gives.
pub const W_BITS: u32 = 48;

/// **THE WIDTH ABOVE FRAC 38** — the maximal sound one, and the whole of what
/// `docs/findings/private-weights-l16-ceiling.md` had to buy.
///
/// # Why a second width, instead of moving [`W_BITS`]
///
/// The 48 above is not a soundness choice: 50 is (`64 − Q_MAX_BITS`, and one
/// bit more puts `2^Q_MAX_BITS·2^W_BITS` over `p`). 48 is a SLOT choice — at the
/// wired sites, `f = 18` and `f = 22`, the `w` limbs are the difference between
/// 8 raw LogUp slots (a power of two, no padding) and 9 (padding to 16, i.e.
/// HALF the LogUp witness spent on a repeated constant). That win is real and
/// it is kept: those sites still read 48.
///
/// **Above `f = 26` the win does not exist.** `U`/`V` take a third limb each
/// (`u_bits = f + 6 > 32`), so the raw slot count is already 10 and pads to 16
/// either way. At `f = 40`: `1 Fold + 3 U + 3 V + 3 w = 10 -> 16 (6 PAD)` at
/// width 48, and `1 + 3 + 3 + 4 = 11 -> 16 (5 PAD)` at width 50. The fourth
/// `w` limb REPLACES A PAD. Zero LogUp slots, zero table rows, one more
/// committed column (measured 23.4 ns per column-element against 188.8 ns per
/// slot-element — `W_BITS`'s own numbers).
///
/// # The soundness arithmetic, recomputed at `f = 40`
///
/// ```text
///   |q·w|      <= 2^Q_MAX_BITS · 2^(W_BITS_WIDE−1) = 2^14 · 2^49 = 2^63
///   |q·a|      <= MANT_MAX·2^(f+K_MAX) = 15·2^45              =  2^48.907
///   |U − HB|   <= HB = 2^(f+K_MAX−1) = 2^44
///   total      <  2^63 + 2^48.907 + 2^44  =  2^63.000000…     <  p = 2^64 − 2^32 + 1   ✔
/// ```
///
/// i.e. exactly the bound [`W_BITS`]'s doc calls "the LARGEST width for which
/// that holds". Completeness: `T + HB = 31·2^44 = 2^48.955 < 2^49`, the 0.045
/// bits of room that doc already names. **This is not new arithmetic — it is the
/// pairing this crate shipped before `wbits-0822`**, restored at the two fracs
/// that need it and nowhere else.
///
/// # THE HEADROOM ABOVE 40 IS ZERO *WHILE `q` MULTIPLIES `w`*
///
/// `2^Q_MAX_BITS · 2^(W−1) < p` caps `W` at 50 and `31·2^(f+4) < 2^(W−1)` then
/// caps `f` at 40. No width buys frac 41 **at this parameterisation**. That is
/// what [`W_BITS_ROW`] changes: it drops the `q·` factor from Z1 rather than
/// widening around it, so the cap stops being a field fact about `q`. 39 and 40
/// STAY here, byte for byte — see [`fp8_row_halfulp`].
pub const W_BITS_WIDE: u32 = 50;

/// **THE WIDTH ABOVE FRAC 40 — and the end of the frac cap as a field fact.**
///
/// `W_BITS`/`W_BITS_WIDE` are both answers to `2^Q_MAX_BITS · 2^(W−1) < p`,
/// i.e. to the single product `q·w` in Z1. [`fp8_row_halfulp`] removes that
/// product instead of budgeting for it, and then the only thing `w`'s width has
/// to clear is
///
/// ```text
///   |w| + |a| + |U − hb|  <=  2^(W−1) + T + hb  <  p
/// ```
///
/// At `W = 63` and the top admissible frac 53: `2^62 + 15·2^58 + 2^57`
/// `= 2^62.978 < p = 2^64 − 2^32 + 1`, **1.02 bits of margin** — and the thing
/// that stops it at 53 is no longer soundness but COMPLETENESS, the same
/// `T + HB < 2^(W−1)` band condition, which at `W = 63` reads `f <= 53`.
///
/// 63 is the largest width there is: `|w| < 2^62` is exactly
/// [`crate::scale::MANTISSA_BITS`], the dyadic budget every buffer in this repo
/// already lives under, and one bit more would put a `w` past `p/2`, where a
/// field element no longer names one integer.
///
/// **So the committed cast is no longer the binding constraint.** `guard_budget`
/// refuses a buffer whose widest mantissa passes 62 bits; `operand_frac` maps a
/// 62-bit mantissa to `f_op <= 54`; Design L now serves `f_op <= 53`. The
/// residual gap is ONE value of `f_op`, reachable only from
/// `max_mag > 15·2^58 = 2^61.907`, i.e. within 0.09 bits of the repo's own
/// 62-bit wall. See `docs/findings/private-weights-l16-ceiling.md` §3b.
pub const W_BITS_ROW: u32 = 63;

/// **DOES THE fp8 ARM CARRY THE ROW'S OWN HALF-ULP IN `L_Q` INSTEAD OF `q`?**
///
/// Z1 is stated two ways, and they are algebraically the same statement:
///
/// ```text
///   SCALED   q·(w − a) + U − HB = 0,   q = 2^(K_MAX−k),  HB = 2^(f+K_MAX−1)
///   PER-ROW    (w − a) + U − hb = 0,                     hb = 2^(f+k−1)
/// ```
///
/// because `q · hb = HB` on every row of the alphabet —
/// `zkml_proto::committed_cast_lean::tests::the_half_ulp_scales_to_hb_on_every_row`
/// is the gate that says so, and it predates this function. The scaled form
/// shares ONE constant `HB` across the 256 rows at the price of a `q·w` product
/// that can wrap Goldilocks; the per-row form pays a column that was already
/// committed (`L_Q` holds `hb` instead of `q` — the same slot, the same lookup,
/// the same `U + V = 2·hb` tie) and has no product at all.
///
/// **This is not a new arm: it is the [`Alphabet::Bf16`] arm's parameterisation,
/// which has always carried the row's own half-ulp in `L_Q`.** The fp8 arm now
/// joins it above frac 40 and nowhere else.
///
/// `> 40`, not `> 38`, is deliberate: fracs 39 and 40 are what the real
/// Llama-3.2-1B's layer 1 measures under `private-weights` today, and
/// `docs/findings/private-weights-l16-ceiling.md` §5's `VERIFIED … BOUND` run
/// is AT frac 40. Moving them would invalidate a measured record for no
/// headroom. So the boundary sits one frac above the highest one anything has
/// ever proved, and every `f <= 40` transcript is byte-identical to what it was.
#[inline]
pub fn fp8_row_halfulp(frac_bits: u32) -> bool {
    frac_bits > 40
}

/// The `w` width for an fp8 site at `frac_bits` — [`W_BITS`] through 38,
/// [`W_BITS_WIDE`] at 39 and 40, [`W_BITS_ROW`] above. Prover and verifier both
/// reach it through [`LeanParams::w_bits`], so there is one rule and no dispatch.
#[inline]
pub fn fp8_w_bits(frac_bits: u32) -> u32 {
    if fp8_row_halfulp(frac_bits) {
        W_BITS_ROW
    } else if frac_bits > 38 {
        W_BITS_WIDE
    } else {
        W_BITS
    }
}

/// The value `L_Q` carries for the alphabet row with dyadic exponent `k` at
/// frac `f`: `q = 2^(K_MAX − k)` in the scaled regime, the row's own half-ulp
/// `hb = 2^(f + k − 1)` above frac 40 ([`fp8_row_halfulp`]).
///
/// ONE body, called by [`pair_of`] (the witness) and by [`alphabet_pairs`] (the
/// table). Two bodies for one rule is `MEMORY: fix-one-grep-for-siblings`, and
/// these two are the pair that must agree or no honest proof verifies.
#[inline]
pub fn fp8_row_second(frac_bits: u32, k: i32) -> Option<i128> {
    let sh = if fp8_row_halfulp(frac_bits) {
        // `f >= COMMITTED_CAST_FRAC_MIN = 10` and `k >= K_MIN = −9`, so this is
        // non-negative at every admissible site — which is the same fact
        // `COMMITTED_CAST_FRAC_MIN` exists for.
        frac_bits as i32 + k - 1
    } else {
        K_MAX - k
    };
    if !(0..100).contains(&sh) {
        return None;
    }
    Some(1i128 << sh as u32)
}

#[inline]
pub fn lift(b: B) -> E {
    crate::goldilocks::lift(b)
}

/// The field of the merged fold's `λ`, `μ`: base at k = 2 (the pin's `.c0`,
/// bytes unchanged), GF(p^3) at k = 3, where a base `λ` caps a term near `N/p`.
#[cfg(not(feature = "field_k3"))]
pub type FoldCh = B;
/// See the k = 2 alias.
#[cfg(feature = "field_k3")]
pub type FoldCh = E;

/// A base value in the fold's field.
#[inline]
pub fn fold_up(b: B) -> FoldCh {
    #[cfg(not(feature = "field_k3"))]
    return b;
    #[cfg(feature = "field_k3")]
    return lift(b);
}

/// A fold-field value in the extension.
#[inline]
pub fn fold_lift(x: FoldCh) -> E {
    #[cfg(not(feature = "field_k3"))]
    return lift(x);
    #[cfg(feature = "field_k3")]
    return x;
}

/// `λ` then `μ` of the merged lookup, both sides. k = 2: 2 squeezes, `.c0`
/// each (the pin). k = 3: 2 full GF(p^3) squeezes.
pub fn fold_challenges(transcript: &mut Transcript) -> (FoldCh, FoldCh) {
    let l = challenge_goldilocks2(transcript);
    let m = challenge_goldilocks2(transcript);
    #[cfg(any(test, feature = "test-support"))]
    let l = FoldGrind::apply(l);
    #[cfg(not(feature = "field_k3"))]
    return (l.c0, m.c0);
    #[cfg(feature = "field_k3")]
    {
        #[cfg(any(test, feature = "test-support"))]
        if FoldGrind::base() {
            return (lift(l.c0), lift(m.c0));
        }
        (l, m)
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static FOLD_GRIND: std::cell::Cell<Option<(B, bool)>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** forgery seam on [`fold_challenges`]. `c0`
/// replaces coordinate 0 of the `λ` squeeze (a forger that ground c0 to a bad
/// value); `base` makes this thread's draws base-field (a prover that keeps
/// `λ`, `μ` in GF(p), as the pin does). RAII.
#[cfg(any(test, feature = "test-support"))]
pub struct FoldGrind(Option<(B, bool)>);

#[cfg(any(test, feature = "test-support"))]
impl FoldGrind {
    pub fn set(c0: B, base: bool) -> Self {
        FoldGrind(FOLD_GRIND.with(|c| c.replace(Some((c0, base)))))
    }
    /// Keep the ground `c0`, change only the base switch.
    pub fn set_base(base: bool) {
        FOLD_GRIND.with(|c| c.set(c.get().map(|(v, _)| (v, base))));
    }
    fn apply(l: E) -> E {
        match FOLD_GRIND.with(|c| c.get()) {
            None => l,
            Some((c0, _)) => {
                let mut x = crate::goldilocks::ext_coords(&l);
                x[0] = c0;
                crate::goldilocks::ext_from_coords(x)
            }
        }
    }
    #[cfg_attr(not(feature = "field_k3"), allow(dead_code))]
    fn base() -> bool {
        FOLD_GRIND.with(|c| c.get()).is_some_and(|(_, b)| b)
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for FoldGrind {
    fn drop(&mut self) {
        FOLD_GRIND.with(|c| c.set(self.0));
    }
}

#[inline]
pub fn embed_i128(v: i128) -> B {
    if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) }
}

/// Refusal trace (`LEAN_TRACE=1`). A verifier with twenty `return None`s is a
/// verifier nobody can debug, and "which gate refused" is exactly the question a
/// mutation log asks. Test-only, and it changes nothing.
#[inline]
pub fn tr(#[allow(unused)] line: u32) {
    #[cfg(any(test, feature = "test-support"))]
    if std::env::var_os("LEAN_TRACE").is_some() {
        eprintln!("[LEAN] refused at line {line}");
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static LAST_REJECT: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

/// A NAMED refusal: records `site` for [`last_reject`] (tests), then traces.
#[inline]
fn rj(#[allow(unused)] site: &'static str, line: u32) {
    #[cfg(any(test, feature = "test-support"))]
    LAST_REJECT.with(|c| c.set(Some(site)));
    tr(line);
}

/// The named site of this thread's last [`verify_lean_cast`] refusal, if any.
#[cfg(any(test, feature = "test-support"))]
pub fn last_reject() -> Option<&'static str> {
    LAST_REJECT.with(|c| c.get())
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// TEST-ONLY: lift the version-3 top-row refusal to test the alphabet.
    pub static MUT_DROP_V3_TOP_GUARD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Spec v1.3.2 RED-P1: the top row admits `|w|` up to `T + HB`, so on the
/// version-3 grid (OCP448) an fp8 Design L proof is refused until a top-row
/// bound lands. Version 2 (PIERRE480) is unchanged.
pub fn top_row_unbounded_refused(p: &LeanParams) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if MUT_DROP_V3_TOP_GUARD.with(|c| c.get()) {
        return false;
    }
    p.alphabet == Alphabet::Fp8 && crate::fp8::grid() == crate::fp8::Fp8Grid::Ocp448
}

/// The centered integer representative of a field element, or `None` if it does
/// not fit an `i128` (impossible over Goldilocks, kept explicit).
fn centered(b: B) -> i128 {
    let m = B::MODULUS.0[0] as i128;
    let v = b.into_bigint().0[0] as i128;
    if v > m / 2 { v - m } else { v }
}

/// [`centered`], for the tests' wrap construction.
#[cfg(any(test, feature = "test-support"))]
pub fn centered_for_test(b: B) -> i128 {
    centered(b)
}

/// [`index_point`] / [`eq_index`], for the convention gate.
#[cfg(any(test, feature = "test-support"))]
pub fn index_point_for_test(i: usize, n_vars: usize) -> Vec<E> {
    index_point(i, n_vars)
}
#[cfg(any(test, feature = "test-support"))]
pub fn eq_index_for_test(i: usize, p: &[E]) -> E {
    eq_index(i, p)
}

/// **NOT big-endian, and now NOT a separate body (#109 P1).** TCB_SPLIT_MAP
/// §10.6.2 refused to merge this copy as "BIG-ENDIAN". It was not: iterating
/// `z.iter().rev()` while pushing `(1−zi, zi)` interleaved makes each newly
/// consumed coordinate the NEW LOW BIT, so after the last one (`z[0]`) index
/// bit `j` ↔ `z[j]` — little-endian, the same tensor as
/// [`crate::goldilocks::eq_weights`], element for element (the product order
/// differs, which in a field changes nothing).
/// `goldilocks::tests::the_parallel_eq_weights_is_the_serial_body_element_for_element`
/// compares this old body, verbatim, against the shared one positionally. It
/// was serial and sat inside `cwexp.zc_build` and `arg.ccast_lean`; delegating
/// gives it the parallel arm.
pub use crate::goldilocks::eq_weights as eq_weights_ext;

fn eq_point(tau: &[E], p: &[E]) -> E {
    tau.iter()
        .zip(p)
        .map(|(&t, &x)| t * x + (E::one() - t) * (E::one() - x))
        .fold(E::one(), |a, b| a * b)
}

/// `eq(bits(i), p)` — the public sparse exception indicator, one term.
///
/// **`point[j]` binds bit `j` of the index — LSB FIRST.** That is
/// `sumcheck_ext::fold_base_by_ext`'s convention (it pairs `2k` / `2k+1`, so the
/// FIRST coordinate is the low bit) and `eq_weights_ext`'s. Writing it MSB-first
/// is invisible at `n_vars = 1`, where the two coincide — which is exactly how it
/// survived the whole `pad`-to-length-2 corpus and only failed at `n_vars = 12`.
fn eq_index(i: usize, p: &[E]) -> E {
    let mut acc = E::one();
    for (j, &pj) in p.iter().enumerate() {
        let bit = (i >> j) & 1;
        acc *= if bit == 1 { pj } else { E::one() - pj };
    }
    acc
}

/// The binary point of index `i` as an extension point, same LSB-first
/// convention as [`eq_index`].
pub fn index_point(i: usize, n_vars: usize) -> Vec<E> {
    (0..n_vars)
        .map(|j| if (i >> j) & 1 == 1 { E::one() } else { E::zero() })
        .collect()
}

// ---------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------

/// **WHICH GRID the committed targets live on** — the one thing about a cast
/// site that its `Dyadic` type fixes and the argument has to be told
/// (`Dyadic::LEAN_ALPHABET`, read by [`site_params`]; both parties derive it
/// from the type in their own signature, so it never travels).
///
/// # `Bf16` — why it is NOT the impossibility `mlp-residual.md` §5 priced
///
/// §5 substituted bf16's FORMAT range into Design L's budget — `K_MAX = 120`,
/// `T = 255·2^(f+120)`, `Q_MAX_BITS = 253` — and concluded no `W_BITS` exists.
/// Both premises are about rows no wide integer can reach:
///
/// * **Saturation is unreachable.** The reveal path's own `cast::rounding_ok`
///   says so: bf16's `sat_shift = 120 + f >= 64`, so a `< 2^64` magnitude
///   "cannot saturate". The exception list is structurally EMPTY at a bf16 site
///   and the verifier refuses a non-empty one.
/// * **The grid is finite in both directions.** `bf16::FTZ_EXP = -14` flushes
///   every honest target below `2^-14`, so a nonzero target has
///   `k >= FTZ_EXP - 7 = -21`; and the wide integer is `< 2^62`
///   (`scale::MANTISSA_BITS`), so `|a| <= 255·2^54`. At frac `f` the alphabet
///   is the integers with at most 8 significant bits in `[2^(f-14), 2^62)`,
///   plus zero — `<= 14 335` rows, against the merged range table's `2^16`.
///
/// What does NOT fit is the `q`-scaling: `q = 2^(J_MAX − j)` spans ~54 binades
/// where fp8's spans 14, and `|q·w| < p` is what sized `W_BITS`. So this
/// alphabet does not scale the residual to a common unit at all. **Each row
/// carries its own half-ulp `hb`** and the constraint is
///
/// ```text
/// Z1   (1 − e(x)) · [ (w − a) + U − hb ] = 0     U + V = 2·hb
/// L1   (a, hb) ∈ the bf16 grid at frac f          } ONE tagged
/// L2   U, V ∈ [0, 2^55),  w + 2^62 ∈ [0, 2^63)   } LogUp instance
/// ```
///
/// with `hb = 2^(j−1)` for `a = mant·2^j`, `j >= 1`; `hb = 0` for `|a| <= 255`
/// (the bf16 ulp is below one integer step, so the cast is the identity there);
/// and `hb = 2^(f−14)` on the zero row (the FTZ window, exactly
/// `Bf16::dyadic`'s `k = FTZ_EXP + 1` half-ulp). Over Goldilocks:
/// `|w| < 2^62`, `|a| < 2^62`, `U <= 2^54`, `hb <= 2^53` sum to `< 2^63.2 < p`,
/// so the field equation implies the integer one — the same argument
/// [`W_BITS`]'s doc makes for fp8, with nothing to scale.
///
/// The column that holds `q` on the fp8 arm ([`L_Q`]) holds `hb` here; the
/// fold slot is `a + λ·hb`; the zero-check's first product slot is `1·(w − a)`
/// instead of `q·(w − a)`. Everything else — layout, limbs, the lookup arms,
/// the claim interface — is the fp8 argument verbatim.
///
/// **SINCE 2026-09-22 THE fp8 ARM BORROWS THIS, ABOVE FRAC 40**
/// ([`fp8_row_halfulp`]). Same reason, one step further along: `|q·w| < p` is
/// what capped the fp8 frac at 40, and a parameterisation with nothing to scale
/// has no such cap. The branch is [`LeanParams::row_halfulp`], not the alphabet,
/// which is why both parties read that predicate and not `Alphabet` directly.
///
/// **Acceptance is a strict SUBSET of the reveal arm's.** `rounding_ok` accepts
/// a target the quantizer would have flushed (a normal below `2^-14`, encodable
/// as a valid `Bf16` struct); this alphabet has no such row. That is what makes
/// [`bf16_alphabet_frac`] a THEOREM of the lookup rather than a declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alphabet {
    /// The 256-row e4m3 grid: `q`-scaled residual through frac 40, per-row
    /// half-ulp above it ([`fp8_row_halfulp`]). `COMMITTED_CAST_BUILD.md`.
    Fp8,
    /// The FTZ'd bf16 grid at the site's frac, per-row half-ulp. See above.
    Bf16,
}

/// The finest bf16 exponent an honest target can carry: `FTZ_EXP − 7 = −21`
/// (`bf16::FTZ_EXP`'s doc: "every nonzero stream value is a normal with
/// k >= FTZ_EXP − 7").
pub const BF16_K_MIN: i32 = crate::bf16::FTZ_EXP - 7;
/// The largest integer exponent an alphabet row needs: `255·2^54 < 2^62 =
/// 2^MANTISSA_BITS`, the reveal path's own magnitude budget, and one more binade
/// would not fit it.
pub const BF16_J_MAX: u32 = 54;
/// The `w` bound on the bf16 arm: `w + 2^62 ∈ [0, 2^63)`, i.e. exactly the
/// reveal path's `magnitude_in_budget` (`|w| < 2^62`). Unlike [`W_BITS`] there
/// is no `q` to leave room for, so the full budget is representable — a bf16
/// site's honest `w` runs to `2^52` at a real residual frac and 48 would not do.
pub const BF16_W_BITS: u32 = 63;
/// `U, V ∈ [0, 2·hb]` with `hb <= 2^(BF16_J_MAX − 1)`, so the INCLUSIVE upper
/// end `2^54` needs 55 bits.
pub const BF16_U_BITS: u32 = BF16_J_MAX + 1;

/// **THE ALPHABET FRAC OF A COMMITTED bf16 TARGET BUFFER** — what the exponent
/// ledger reads where the reveal is absent, the bf16 twin of
/// `resident::model::sound::committed_alphabet_frac`.
///
/// `scale::quantized_frac` of a bf16 buffer is `max_i(−k_i)`. Every row of the
/// [`Alphabet::Bf16`] table at frac `f` has `k >= BF16_K_MIN`, and a row with
/// `|a| <= 255` has `k = bitlen(a) − 8 − f >= −f − 7`; so the lookup itself
/// certifies `quantized_frac <= min(21, f + 7)`. An UPPER BOUND, tight at every
/// real residual site (`f >= 21` and some element on the finest grid), and taken
/// in the direction this dataflow already documents as safe
/// (`committed_alphabet_frac`'s doc: a wider mantissa for the same real value).
pub fn bf16_alphabet_frac(target_frac: u32) -> u32 {
    ((-BF16_K_MIN) as u32).min(target_frac.saturating_add(7))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeanParams {
    pub frac_bits: u32,
    /// Width of the SHARED step-wide range table (`FUSED_CAST_COSTING.md` §3.5,
    /// promoted there from "irrelevant" to load-bearing). `f + 6 ≤ range_bits`
    /// is the DIRECT regime: `U` is looked up whole and there are no limbs.
    pub range_bits: u32,
    /// Add the `w` range check that closes the Goldilocks wrap the costing's
    /// §3.3 missed. Costs `⌈W_BITS/range_bits⌉` limb columns.
    pub bound_w: bool,
    /// Which grid the targets live on. See [`Alphabet`].
    pub alphabet: Alphabet,
}

impl LeanParams {
    /// **Fp8:** `f ≥ 10` makes `e_min = −f` for every alphabet row; the upper end is
    /// [`crate::cast::COMMITTED_CAST_FRAC_MAX`] = 53. 38 is the largest frac
    /// [`W_BITS`] alone serves — exactly the largest whose non-exception band
    /// `T + HB = 31·2^(f+4)` fits under it; 39–40 take [`W_BITS_WIDE`] and
    /// 41–53 the per-row half-ulp regime ([`fp8_row_halfulp`]), so the cap no
    /// longer moves with `W_BITS`. Admitting a frac above it makes `build_witness` refuse a
    /// shape this predicate called supported.
    ///
    /// **Bf16:** any frac up to `MANTISSA_BITS`. The alphabet is stated at the
    /// site's frac and its bounds ([`BF16_W_BITS`], [`BF16_U_BITS`]) do not move
    /// with `f`; above 62 the FTZ floor `2^(f−14)` would leave rows the `w`
    /// budget cannot reach anyway.
    pub fn supported(&self) -> bool {
        // The frac bound lives in `zkml-reduction` so the site gate
        // (`cast::committed_cast_site`) and this predicate cannot drift apart.
        let frac_ok = match self.alphabet {
            Alphabet::Fp8 => (crate::cast::COMMITTED_CAST_FRAC_MIN..=crate::cast::COMMITTED_CAST_FRAC_MAX)
                .contains(&self.frac_bits),
            Alphabet::Bf16 => self.frac_bits <= crate::scale::MANTISSA_BITS,
        };
        frac_ok && (10..=20).contains(&self.range_bits)
    }
    /// Fp8's shared half-ulp at the top row. NOT a quantity of the bf16 arm,
    /// whose half-ulp is a per-row COLUMN.
    pub fn hb(&self) -> i128 {
        debug_assert_eq!(self.alphabet, Alphabet::Fp8, "hb() is the fp8 constant");
        1i128 << (self.frac_bits as i32 + K_MAX - 1)
    }
    /// Fp8's saturation threshold. Unreachable on the bf16 arm (see [`Alphabet`]).
    /// The grid's top mantissa: 15 (480) on PIERRE480, 14 (448) on OCP448.
    pub fn t(&self) -> i128 {
        debug_assert_eq!(self.alphabet, Alphabet::Fp8, "t() is the fp8 constant");
        (fp8_mant_max(crate::fp8::grid()) as i128) << (self.frac_bits as i32 + K_MAX)
    }
    /// The zero row's half-ulp on the bf16 arm: the FTZ window `2^(f−14)` at
    /// frac `f`, or 0 when that window is below one integer step (`f < 14`),
    /// where only `w = 0` rounds to zero.
    pub fn bf16_hb_zero(&self) -> i128 {
        let f = self.frac_bits as i32;
        if f >= -crate::bf16::FTZ_EXP { 1i128 << (f + crate::bf16::FTZ_EXP) } else { 0 }
    }
    /// **Fp8:** `U, V ∈ [0, 2·HB]` and `2·HB = 2^(f+K_MAX)`, so the INCLUSIVE upper end
    /// needs `f + K_MAX + 1` bits. Getting this off by one would exclude the
    /// tie at one end, which is exactly the `≤` AC-4 depends on.
    /// **Bf16:** [`BF16_U_BITS`], frac-independent.
    pub fn u_bits(&self) -> u32 {
        match self.alphabet {
            Alphabet::Fp8 => self.frac_bits + K_MAX as u32 + 1,
            Alphabet::Bf16 => BF16_U_BITS,
        }
    }
    /// **WHICH Z1 THIS SITE STATES** — `true` when `L_Q` carries the row's own
    /// half-ulp and Z1 has no `q·` factor. Always true on the bf16 arm (it has
    /// never had a `q`), and above frac 40 on the fp8 arm
    /// ([`fp8_row_halfulp`]). Prover and verifier both branch on THIS, so there
    /// is one rule and neither is handed the regime.
    pub fn row_halfulp(&self) -> bool {
        match self.alphabet {
            Alphabet::Fp8 => fp8_row_halfulp(self.frac_bits),
            Alphabet::Bf16 => true,
        }
    }
    /// The `w` limbs' total width: [`W_BITS`] or [`BF16_W_BITS`].
    pub fn w_bits(&self) -> u32 {
        match self.alphabet {
            Alphabet::Fp8 => fp8_w_bits(self.frac_bits),
            Alphabet::Bf16 => BF16_W_BITS,
        }
    }
    pub fn direct(&self) -> bool {
        self.u_bits() <= self.range_bits
    }
    /// Limb widths for `U`/`V` in the limbed regime (empty when direct).
    pub fn u_limbs(&self) -> Vec<u32> {
        if self.direct() {
            return Vec::new();
        }
        split_widths(self.u_bits(), self.range_bits)
    }
    /// Limb widths for the optional `w` bound. See [`W_BITS`] for the width.
    pub fn w_limbs(&self) -> Vec<u32> {
        if !self.bound_w {
            return Vec::new();
        }
        split_widths(self.w_bits(), self.range_bits)
    }
    /// `w + WOFF ∈ [0, 2^w_bits)` is the shifted form the limbs bound.
    pub fn woff(&self) -> i128 {
        1i128 << (self.w_bits() - 1)
    }
}

fn split_widths(total: u32, max: u32) -> Vec<u32> {
    let mut out = Vec::new();
    let mut left = total;
    while left > 0 {
        let w = left.min(max);
        out.push(w);
        left -= w;
    }
    out
}

// ---------------------------------------------------------------------------
// Column layout. `w`, `a`, `q` always; then U (direct) or U/V limbs; then the
// optional `w` limbs.
// ---------------------------------------------------------------------------

pub const L_W: usize = 0;
pub const L_A: usize = 1;
pub const L_Q: usize = 2;
const L_FIRST_EXTRA: usize = 3;

/// How many columns Design L commits per cast element, and where each lives.
///
/// **THE COST OF `v_col`.** The direct regime commits `V` as well as `U` — one
/// extra column, and the module doc says why nothing cheaper is sound. At the
/// production `site_params` (`bound_w: true`) the data columns go 8 → 9 and the
/// LogUp is UNCHANGED: its slot count goes 6 → 7 and both pad to 8, so the two
/// helper columns cover the same 8 slots. Without `bound_w` the slots go 2 → 3
/// and pad 2 → 4, which doubles the helpers — no production site runs that way.
#[derive(Clone, Debug)]
pub struct Layout {
    pub n_cols: usize,
    /// Index of the direct `U` column, if any.
    pub u_col: Option<usize>,
    /// Index of the direct `V` column, if any. Present exactly when `u_col` is.
    pub v_col: Option<usize>,
    /// `(base, widths)` of the `U` limbs, if limbed.
    pub u_limb: Option<(usize, Vec<u32>)>,
    pub v_limb: Option<(usize, Vec<u32>)>,
    pub w_limb: Option<(usize, Vec<u32>)>,
}

pub fn layout(p: &LeanParams) -> Layout {
    let mut n = L_FIRST_EXTRA;
    let (mut u_col, mut v_col, mut u_limb, mut v_limb, mut w_limb) =
        (None, None, None, None, None);
    if p.direct() {
        u_col = Some(n);
        n += 1;
        v_col = Some(n);
        n += 1;
    } else {
        let ul = p.u_limbs();
        u_limb = Some((n, ul.clone()));
        n += ul.len();
        v_limb = Some((n, ul.clone()));
        n += ul.len();
    }
    let wl = p.w_limbs();
    if !wl.is_empty() {
        w_limb = Some((n, wl.clone()));
        n += wl.len();
    }
    Layout { n_cols: n, u_col, v_col, u_limb, v_limb, w_limb }
}

// ---------------------------------------------------------------------------
// The alphabet, keyed on (a, q) rather than on the packed code.
// ---------------------------------------------------------------------------

/// `(a_j, q_j)` for every fp8 code: `a = ±mant·2^(f+k)` (the value AT frac `f`,
/// as an integer) and `q = 2^(K_MAX−k)` — or, above frac 40, the row's own
/// half-ulp `2^(f+k−1)` in `q`'s place ([`fp8_row_second`]). `k ↦ q` and
/// `k ↦ hb` are both injective, so the row SET is in bijection either way and
/// the dedup below behaves identically. DEDUPED — `+0` and `−0` are the same
/// pair — so the table is the set of legal `(a, q)`, which is what membership
/// means. Rebuilt by the verifier from `Fp8::from_bits`; nothing is read from
/// the proof.
pub fn alphabet_pairs(p: &LeanParams) -> Vec<(B, B)> {
    match p.alphabet {
        Alphabet::Fp8 => {
            let g = crate::fp8::grid();
            let mut seen = std::collections::HashSet::new();
            let mut out = Vec::with_capacity(256);
            for c in 0u32..256 {
                let v = <Fp8 as Dyadic>::from_bits(c);
                debug_assert!(v.is_canonical());
                let (s, mant, k) = v.dyadic();
                if !fp8_on_grid(g, mant, k) {
                    continue;
                }
                let a_int: i128 = {
                    let m = (mant as i128) << (p.frac_bits as i32 + k) as u32;
                    if s { -m } else { m }
                };
                // `q`, or the row's own half-ulp above frac 40 — the SAME body
                // `pair_of` reads, so the table and the witness cannot disagree.
                let q_int: i128 = match fp8_row_second(p.frac_bits, k) {
                    Some(v) => v,
                    None => continue,
                };
                let pair = (embed_i128(a_int), embed_i128(q_int));
                if seen.insert(pair) {
                    out.push(pair);
                }
            }
            out
        }
        Alphabet::Bf16 => bf16_alphabet_pairs(p),
    }
}

/// [`Alphabet::Bf16`]'s `(a, hb)` rows at frac `f`: zero with the FTZ window;
/// every integer `|a| <= 255` (half-ulp below one step, so `hb = 0`); and
/// `±mant·2^j`, `mant ∈ [128, 255]`, `j ∈ [1, BF16_J_MAX]`, with
/// `hb = 2^(j−1)` — all subject to the FTZ floor `|a| >= 2^(f−14)`, which is
/// the same condition as `k >= BF16_K_MIN` (`mant·2^j >= 2^(f−14)` iff
/// `j >= f − 21` for `mant < 256`). Disjoint by construction, so no dedup.
fn bf16_alphabet_pairs(p: &LeanParams) -> Vec<(B, B)> {
    let f = p.frac_bits as i32;
    let floor: i128 = if f >= -crate::bf16::FTZ_EXP { 1i128 << (f + crate::bf16::FTZ_EXP) } else { 1 };
    let mut out = Vec::with_capacity(2 * (255 + 128 * BF16_J_MAX as usize) + 1);
    out.push((B::zero(), embed_i128(p.bf16_hb_zero())));
    let mut push = |a: i128, hb: i128| {
        out.push((embed_i128(a), embed_i128(hb)));
        out.push((embed_i128(-a), embed_i128(hb)));
    };
    for m in 1..=255i128 {
        if m >= floor {
            push(m, 0);
        }
    }
    for j in 1..=BF16_J_MAX {
        let hb = 1i128 << (j - 1);
        for mant in 128..=255i128 {
            let a = mant << j;
            if a >= floor {
                push(a, hb);
            }
        }
    }
    out
}

/// The alphabet row of ONE target at frac `f` — `(a, q)` on the fp8 arm,
/// `(a, hb)` on the bf16 arm — or `None` if the target is not a row: not
/// canonical, or (bf16) below the FTZ floor, which no honest cast produces and
/// the reveal arm would have accepted.
pub fn pair_of<T: Dyadic>(t: T, p: &LeanParams) -> Option<(i128, i128)> {
    pair_of_on(t, p, crate::fp8::grid())
}

/// [`pair_of`] on an explicit fp8 grid (read it once, outside a rayon region).
pub fn pair_of_on<T: Dyadic>(t: T, p: &LeanParams, g: crate::fp8::Fp8Grid) -> Option<(i128, i128)> {
    if !t.is_canonical() {
        return None;
    }
    let (s, mant, k) = t.dyadic();
    match p.alphabet {
        Alphabet::Fp8 => {
            if !fp8_on_grid(g, mant, k) {
                return None;
            }
            let sh = p.frac_bits as i32 + k;
            if !(0..100).contains(&sh) {
                return None;
            }
            let m = (mant as i128) << sh as u32;
            let second = fp8_row_second(p.frac_bits, k)?;
            Some((if s { -m } else { m }, second))
        }
        Alphabet::Bf16 => {
            if mant == 0 {
                return Some((0, p.bf16_hb_zero()));
            }
            // Sub-FTZ (including bf16's own subnormal shelf, `k = −133`): not a row.
            if k < BF16_K_MIN || !(128..=255).contains(&mant) {
                return None;
            }
            let sh = p.frac_bits as i32 + k;
            let a_mag: i128 = if sh >= 0 {
                if sh > 100 {
                    return None;
                }
                (mant as i128) << sh as u32
            } else {
                // `mant·2^sh` with `sh < 0`: an integer only if the low bits are
                // clear; a non-integer target is within no half-ulp of any
                // integer `w`, so it has no row.
                let d = (-sh) as u32;
                if d >= 8 || (mant as i128) & ((1i128 << d) - 1) != 0 {
                    return None;
                }
                (mant as i128) >> d
            };
            let hb = if sh >= 1 { 1i128 << (sh - 1) as u32 } else { 0 };
            Some((if s { -a_mag } else { a_mag }, hb))
        }
    }
}

// ---------------------------------------------------------------------------
// The merged lookup: ONE tagged table, ONE instance.
//
// Every witness entry is an AFFINE form in the committed columns, so the column
// itself is never committed — the verifier rebuilds `w(pt_b)` from openings of
// the constituents. `Slot::Fold` is `a + λ·q` (tag 0); `Slot::Range(col, tag)`
// is `col + μ·tag`; `Slot::Pad(tag)` is the constant `μ·tag`, which is the
// table row `value = 0` of that range and keeps the slot count a power of two.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    Fold,
    Range(usize, u32),
    Pad(u32),
}

/// The slot list and the distinct range widths in use, in a canonical order both
/// sides derive from `params` alone.
pub fn slots(p: &LeanParams) -> (Vec<Slot>, Vec<u32>) {
    let lay = layout(p);
    let mut s = vec![Slot::Fold];
    let mut widths: Vec<u32> = Vec::new();
    let push_range = |col: usize, bits: u32, s: &mut Vec<Slot>, w: &mut Vec<u32>| {
        if !w.contains(&bits) {
            w.push(bits);
        }
        s.push(Slot::Range(col, bits));
    };
    // `V` is looked up in the SAME table as `U` and is what bounds `U` above.
    for c in [lay.u_col, lay.v_col].into_iter().flatten() {
        push_range(c, p.range_bits, &mut s, &mut widths);
    }
    for grp in [lay.u_limb.clone(), lay.v_limb.clone(), lay.w_limb.clone()].into_iter().flatten() {
        let (base, ws) = grp;
        for (j, &b) in ws.iter().enumerate() {
            push_range(base + j, b, &mut s, &mut widths);
        }
    }
    widths.sort_unstable();
    // Pad to a power of two with a legal constant row of the first width.
    let pad_bits = widths[0];
    while !s.len().is_power_of_two() {
        s.push(Slot::Pad(pad_bits));
    }
    (s, widths)
}

pub fn slot_tag(widths: &[u32], s: Slot) -> u64 {
    match s {
        Slot::Fold => 0,
        Slot::Range(_, b) | Slot::Pad(b) => {
            1 + widths.iter().position(|&x| x == b).expect("width registered") as u64
        }
    }
}

// ---------------------------------------------------------------------------
// The lookup arm
// ---------------------------------------------------------------------------

/// **Does the committed cast discharge its merged lookup through the FRACTION
/// TREE instead of the committed-helper LogUp?** `ZKML_CAST_FTREE`, **default
/// off = the LogUp arm**, i.e. exactly what `DISCHARGE_FLOOR.md` §8.3 measured
/// at 197–233× the reveal.
///
/// Class `S` in `FLAGS.md`, for the reason
/// [`crate::committed_requant::requant_ftree_on`] is: it changes the proof
/// SHAPE, so a prover and a verifier that disagree are running different
/// protocols. [`verify_lean_cast`] therefore REFUSES a proof whose arm is not
/// the one this flag selects, rather than accepting whichever arm the prover
/// shipped — a prover-chosen argument is a downgrade channel even when both
/// arms are sound. **Inert unless the committed cast is selected at all**
/// (`cast::committed_cast_version()`): the reveal arm has no lookup.
///
/// **VALUE-parsed, and it panics on anything else.** A presence-only read
/// (`var_os(..).is_some()`) would turn the tree ON at `ZKML_CAST_FTREE=0`,
/// which is incident 1 of `FLAGS.md`.
///
/// **Read ONCE, on the calling thread, before any parallel work.** Rayon does
/// not propagate thread-locals, so a read inside a `par_iter` body would see the
/// default and a run could believe it measured the tree while it measured the
/// helper. `committed_cast_lean::tests::the_cast_ftree_arm_survives_the_parallel_region`
/// is the gate.
pub fn cast_ftree_on() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(o) = CastFtreeOverride::get() {
        return o;
    }
    match crate::privacy_profile::var("ZKML_CAST_FTREE") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "" | "0" => false,
            "1" => true,
            other => {
                panic!("ZKML_CAST_FTREE={other:?} is not a known setting (expected 0 or 1)")
            }
        },
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static CAST_FTREE_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`cast_ftree_on`]. RAII, and
/// thread-local for the reason
/// [`crate::committed_requant::CommittedRequantOverride`] records: the suite
/// runs in parallel and an environment mutation is process-global.
#[cfg(any(test, feature = "test-support"))]
pub struct CastFtreeOverride(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl CastFtreeOverride {
    pub fn on(v: bool) -> Self {
        let prev = CAST_FTREE_OVERRIDE.with(|c| c.replace(Some(v)));
        CastFtreeOverride(prev)
    }
    pub(crate) fn get() -> Option<bool> {
        CAST_FTREE_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for CastFtreeOverride {
    fn drop(&mut self) {
        CAST_FTREE_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// Which lookup argument discharges the ONE merged lookup. The two arms prove
/// the SAME statement — the `slots · n` virtual witness is covered by the merged
/// table — and hand back the same `(ζ, w(ζ))`, so everything downstream of the
/// lookup is arm-independent. What differs is the bill: the LogUp arm
/// materialises, commits and four-times-opens the helper `h = 1/(α − w)` and
/// REVEALS the `|table|`-long multiplicity vector; the tree takes no inverse,
/// commits no helper and COMMITS the multiplicities.
///
/// Selected by [`cast_ftree_on`] on both sides. The twin of
/// [`crate::committed_requant::RequantLookup`].
///
/// # THE ONE THING THE SEAM DID NOT GIVE THE CAST FOR FREE
///
/// `prove_ftree_virtual` / [`verify_ftree_virtual`] are the drop-in twins of
/// `prove_logup_virtual_ext` / `verify_logup_virtual_ext` — the **GF(p²)**
/// forms. The cast does not use those. Its merged table and virtual witness are
/// **base-field** (`λ` and `μ` are `challenge_goldilocks2(..).c0`, so
/// `a + λ·q` and `col + μ·tag` are `B`), and it calls the base
/// `prove_logup_virtual` / [`verify_logup_virtual`].
///
/// So both sides LIFT `B → E` — the `slots·n` witness and the merged table —
/// then run the ext seam. The lift is the whole adaptation, no seam change, and
/// it is not free: the spec tree's leaf layer stores `LeafBase::Ext` (two
/// limbs/leaf) where `LeafBase::Base` would store one, and `absorb_e` binds the
/// table as two limbs per entry instead of one. Both are measured in
/// `DISCHARGE_FLOOR.md` §8.11.5 and neither is where the money is.
///
/// **The λ/μ fold challenges stay base and the soundness bound does not move.**
/// Lifting is an injection; it changes the field the *tree* computes in, not the
/// field the *fold* was sampled from. A caller who read this as "the cast now
/// gets `wide_exp`'s `2^-103` fold bound" would be wrong: that bound comes from
/// sampling `λ` in GF(p²), which this does not do.
///
/// That paragraph is k = 2. Under `field_k3`, [`fold_challenges`] draws `λ`, `μ`
/// in GF(p^3): table and witness are E (no lift) and the LogUp arm is the ext form.
pub enum CastLookup {
    Logup(LogupInstVirtual),
    FTree(FTreeVirtualProof),
}

impl CastLookup {
    pub fn is_ftree(&self) -> bool {
        matches!(self, CastLookup::FTree(_))
    }

    /// Every Ligero opening the lookup carries (for the column-count screen).
    fn openings(&self) -> Vec<&LigeroProofExt> {
        match self {
            CastLookup::Logup(i) => {
                let mut v = vec![&i.h0_a_proof, &i.h1_a_proof, &i.h0_b_proof, &i.h1_b_proof];
                #[cfg(feature = "field_k3")]
                v.extend([&i.h2.a_proof, &i.h2.b_proof]);
                v
            }
            CastLookup::FTree(f) => vec![&f.m_at_proof],
        }
    }
}

/// **THE ONE THING THE SEAM DID NOT GIVE THE CAST FOR FREE.**
///
/// `prove_ftree_virtual` / [`verify_ftree_virtual`] are the drop-in twins of
/// `prove_logup_virtual_ext` / `verify_logup_virtual_ext` — the **GF(p²)**
/// forms. The cast does not use those. Its merged table and virtual witness are
/// **base-field** (`λ` and `μ` are `challenge_goldilocks2(..).c0`, so
/// `a + λ·q` and `col + μ·tag` are `B`), and it calls the base
/// `prove_logup_virtual` / [`verify_logup_virtual`].
///
/// So both sides LIFT: `B → E` on the `slots·n` witness and on the merged
/// table, then run the ext seam. The lift is the whole adaptation — no seam
/// change — and it is not free: the leaf layer of the spec fraction tree stores
/// `LeafBase::Ext` (two limbs/leaf) where `LeafBase::Base` would store one, and
/// `absorb_e` binds the table as two limbs per entry instead of one. Both are
/// measured in `DISCHARGE_FLOOR.md` §8.11.5 and neither is where the money is.
///
// ---------------------------------------------------------------------------
// The proof
// ---------------------------------------------------------------------------

pub struct LeanCastProof {
    pub col_comms: Vec<LigeroCommitment>,
    /// The public sparse exception list (indices, ascending).
    pub exceptions: Vec<u32>,
    /// Openings of `w`, `a`, `q` at each exception's own binary point.
    pub exc_open: Vec<[E; 3]>,
    pub exc_proof: Vec<[LigeroProofExt; 3]>,
    pub lookup: CastLookup,
    /// Openings of every committed column at the lookup's reduced point (low
    /// half) — these ARE the lookup's witness, reconstructed.
    pub open_lk: Vec<E>,
    pub open_lk_proof: Vec<LigeroProofExt>,
    pub zc: Sumcheck3ExtProof,
    pub zc_f: E,
    pub zc_g: E,
    /// Openings of every committed column at the zero-check's reduced point.
    pub open_zc: Vec<E>,
    pub open_zc_proof: Vec<LigeroProofExt>,
    /// The out-claim tie: `a` opened at each incoming claim's point.
    pub a_at: Vec<E>,
    pub a_at_proof: Vec<LigeroProofExt>,
    /// The emitted in-claim: `w` at rho.
    pub w_at: E,
    pub w_at_proof: LigeroProofExt,
}

// MUTATION SWITCHES (tests only). Each disables ONE gate on BOTH sides so the
// transcript stays in sync. `GATE_DISCIPLINE.md` §1; GREEN results recorded.
//
// Behind `test-support` rather than `#[cfg(test)]` because the PROVER half now
// lives in another crate (`COMMITTED_CAST_BUILD.md` §11.1): with `cfg(test)`
// the prover's `mutf` would compile to `false` while the verifier's did not,
// and every mutation would come back GREEN for the worst possible reason.
#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Drop the whole range half of the merged lookup (`U`/`V`/`w` entries).
    pub static MUT_DROP_RANGE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Drop the alphabet half of the merged lookup.
    pub static MUT_DROP_ALPHABET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Drop the Z1 zero-check entirely.
    pub static MUT_DROP_Z1: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Drop the `V = 2HB − U` tie (the upper end of the residual bound).
    pub static MUT_DROP_UV: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Drop the exception list's `|w| ≥ T` check (AC-8: false saturation).
    pub static MUT_DROP_EXC_MAG: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Drop the exception list's `a = ±T`, `q = 1` check (AC-6).
    pub static MUT_DROP_EXC_CODE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Drop the out-claim tie.
    pub static MUT_DROP_CLAIM_TIE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[inline]
pub fn mutf(#[allow(unused)] which: u8) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        match which {
            0 => MUT_DROP_RANGE.with(|c| c.get()),
            1 => MUT_DROP_ALPHABET.with(|c| c.get()),
            2 => MUT_DROP_Z1.with(|c| c.get()),
            3 => MUT_DROP_UV.with(|c| c.get()),
            4 => MUT_DROP_EXC_MAG.with(|c| c.get()),
            5 => MUT_DROP_EXC_CODE.with(|c| c.get()),
            _ => MUT_DROP_CLAIM_TIE.with(|c| c.get()),
        }
    }
    #[cfg(not(any(test, feature = "test-support")))]
    { false }
}

/// The slot list with the mutation-disabled halves removed. Both sides call it,
/// so the arity (and hence the transcript) stays in sync.
pub fn active_slots(p: &LeanParams) -> (Vec<Slot>, Vec<u32>) {
    let (s, widths) = slots(p);
    if !mutf(0) && !mutf(1) {
        return (s, widths);
    }
    let mut out: Vec<Slot> = s
        .into_iter()
        .filter(|sl| match sl {
            Slot::Fold => !mutf(1),
            Slot::Range(..) | Slot::Pad(_) => !mutf(0),
        })
        .collect();
    if out.is_empty() {
        out.push(Slot::Pad(widths[0]));
    }
    while !out.len().is_power_of_two() {
        let f = out[0];
        out.push(f);
    }
    (out, widths)
}

fn u_open(opens: &[E], lay: &Layout) -> E {
    if let Some(c) = lay.u_col {
        return opens[c];
    }
    let (base, ws) = lay.u_limb.as_ref().expect("limbed layout");
    let mut acc = E::zero();
    let mut sh = 0u32;
    for (j, &w) in ws.iter().enumerate() {
        acc += lift(B::from(1u64 << sh)) * opens[base + j];
        sh += w;
    }
    acc
}

fn v_open(opens: &[E], lay: &Layout) -> Option<E> {
    if let Some(c) = lay.v_col {
        return Some(opens[c]);
    }
    let (base, ws) = lay.v_limb.as_ref()?;
    let mut acc = E::zero();
    let mut sh = 0u32;
    for (j, &w) in ws.iter().enumerate() {
        acc += lift(B::from(1u64 << sh)) * opens[base + j];
        sh += w;
    }
    Some(acc)
}

fn w_bound_open(opens: &[E], lay: &Layout) -> Option<E> {
    let (base, ws) = lay.w_limb.as_ref()?;
    let mut acc = E::zero();
    let mut sh = 0u32;
    for (j, &w) in ws.iter().enumerate() {
        acc += lift(B::from(1u64 << sh)) * opens[base + j];
        sh += w;
    }
    Some(acc)
}

pub fn merged_table_active(
    p: &LeanParams,
    lambda: FoldCh,
    mu: FoldCh,
    sl: &[Slot],
    widths: &[u32],
) -> Vec<FoldCh> {
    let mut tbl: Vec<FoldCh> = Vec::new();
    if sl.iter().any(|s| matches!(s, Slot::Fold)) {
        tbl.extend(alphabet_pairs(p).into_iter().map(|(a, q)| fold_up(a) + lambda * fold_up(q)));
    }
    let used: Vec<u32> = widths
        .iter()
        .copied()
        .filter(|&b| sl.iter().any(|s| matches!(s, Slot::Range(_, x) | Slot::Pad(x) if *x == b)))
        .collect();
    for &b in &used {
        let tag = mu * fold_up(B::from(slot_tag(widths, Slot::Pad(b))));
        tbl.extend((0u64..(1u64 << b)).map(|v| fold_up(B::from(v)) + tag));
    }
    tbl
}

/// The LogUp arm on the fold's field: base at k = 2, the ext form at k = 3.
fn verify_cast_logup(
    table: &[FoldCh],
    n_vars: usize,
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    inst: &LogupInstVirtual,
) -> Option<(Vec<E>, E)> {
    #[cfg(not(feature = "field_k3"))]
    return verify_logup_virtual(table, n_vars, pcs, transcript, inst);
    #[cfg(feature = "field_k3")]
    return crate::committed_cast_logup::verify_logup_virtual_ext(table, n_vars, pcs, transcript, inst);
}

// ---------------------------------------------------------------------------
// Verifier
// ---------------------------------------------------------------------------

pub fn verify_lean_cast(
    out_claims: &[EvalClaim<E>],
    n_vars: usize,
    p: &LeanParams,
    transcript: &mut Transcript,
    proof: &LeanCastProof,
) -> Option<Vec<EvalClaim<E>>> {
    #[cfg(any(test, feature = "test-support"))]
    LAST_REJECT.with(|c| c.set(None));
    if !p.supported() {
        { tr(line!()); return None; }
    }
    if top_row_unbounded_refused(p) {
        { rj("v3_top_row_unbounded", line!()); return None; }
    }
    let lay = layout(p);
    let n = 1usize << n_vars;
    if proof.col_comms.len() != lay.n_cols {
        { tr(line!()); return None; }
    }
    let pcs = LigeroPcs { queries: QUERIES };
    // Every cast opening must carry exactly QUERIES columns.
    if proof
        .exc_proof
        .iter()
        .flatten()
        .chain(&proof.open_lk_proof)
        .chain(&proof.open_zc_proof)
        .chain(&proof.a_at_proof)
        .chain(std::iter::once(&proof.w_at_proof))
        .any(|o| o.cols().len() != QUERIES)
    {
        { rj("cast_query_count", line!()); return None; }
    }
    if proof.lookup.openings().iter().any(|o| o.cols().len() != QUERIES) {
        { rj("cast_lookup_query_count", line!()); return None; }
    }

    transcript.absorb_bytes(domain_label(p));
    transcript.absorb_bytes(&p.frac_bits.to_le_bytes());
    transcript.absorb_bytes(&p.range_bits.to_le_bytes());
    transcript.absorb_bytes(&[p.bound_w as u8]);
    transcript.absorb_bytes(&(n_vars as u32).to_le_bytes());
    for cm in &proof.col_comms {
        pcs.absorb_commitment_root(cm, transcript);
    }
    transcript.absorb_bytes(&(proof.exceptions.len() as u32).to_le_bytes());
    for &i in &proof.exceptions {
        transcript.absorb_bytes(&i.to_le_bytes());
    }

    // The exception list. Ascending and in range, so the public indicator `e` is
    // well defined and cannot double-count.
    if proof.exc_open.len() != proof.exceptions.len()
        || proof.exc_proof.len() != proof.exceptions.len()
    {
        { tr(line!()); return None; }
    }
    // A bf16 site cannot saturate (`Alphabet::Bf16`), so a listed element is a
    // free escape from Z1 and nothing else: refused outright.
    if p.alphabet == Alphabet::Bf16 && !proof.exceptions.is_empty() {
        { tr(line!()); return None; }
    }
    let mut prev: i64 = -1;
    for (slot, &i) in proof.exceptions.iter().enumerate() {
        if (i as usize) >= n || (i as i64) <= prev {
            { tr(line!()); return None; }
        }
        prev = i as i64;
        let pt = index_point(i as usize, n_vars);
        let [wv, av, qv] = proof.exc_open[slot];
        for (k, (val, pf)) in [
            (wv, &proof.exc_proof[slot][0]),
            (av, &proof.exc_proof[slot][1]),
            (qv, &proof.exc_proof[slot][2]),
        ]
        .into_iter()
        .enumerate()
        {
            let col = [L_W, L_A, L_Q][k];
            if !pcs.verify_ext(&proof.col_comms[col], &pt, val, pf, n_vars, transcript) {
                { tr(line!()); return None; }
            }
        }
        // At a BINARY point an MLE equals the base value, so the extension part
        // must vanish — otherwise the "integer" below is not the witness's.
        use crate::goldilocks::ext_is_base;
        if !ext_is_base(&wv) || !ext_is_base(&av) || !ext_is_base(&qv) {
            { tr(line!()); return None; }
        }
        let w_int = centered(wv.c0);
        // AC-8: a NON-saturating element may not buy its way out of Z1.
        if !mutf(4) && w_int.abs() < p.t() {
            { rj("exc_magnitude", line!()); return None; }
        }
        // AC-6: `±max` with a matching sign, which is `a = ±T` on the `k = K_MAX`
        // row. That row's `L_Q` entry is `q = 1` in the scaled regime and its own
        // half-ulp `HB = 2^(f+K_MAX−1)` in the per-row one — the same row, named
        // in the same coordinates the rest of the argument uses.
        if !mutf(5) {
            let want = if w_int < 0 { -p.t() } else { p.t() };
            if av.c0 != embed_i128(want) || !crate::goldilocks::ext_is_base(&av) {
                { rj("exc_top_row", line!()); return None; }
            }
            let want_q = if p.row_halfulp() { embed_i128(p.hb()) } else { B::one() };
            if qv.c0 != want_q {
                { rj("exc_top_row", line!()); return None; }
            }
        }
    }

    // The merged lookup, with a VIRTUAL witness.
    let (lambda, mu) = fold_challenges(transcript);
    let (sl, widths) = active_slots(p);
    let table = merged_table_active(p, lambda, mu, &sl, &widths);
    let lk_vars = n_vars + sl.len().trailing_zeros() as usize;
    // The arm is a PROTOCOL choice, not the prover's: refuse the one this
    // process did not ask for. Both arms are sound, but accepting whichever
    // arrives makes the weaker of any future pair reachable for free.
    if proof.lookup.is_ftree() != cast_ftree_on() {
        { tr(line!()); return None; }
    }
    let lk = match &proof.lookup {
        CastLookup::Logup(inst) => verify_cast_logup(&table, lk_vars, &pcs, transcript, inst),
        // Table in the fold field (base at k = 2, GF(p^3) at k = 3), then in E.
        CastLookup::FTree(f) => {
            let table_e: Vec<E> = table.iter().map(|&x| fold_lift(x)).collect();
            // Derived at the family's own `T` (241). It
            // is below MIN_PCS_QUERIES = 342, so the answer is `false` at every
            // width and the auditor gets the same `false` the prover did. The
            // day `QUERIES` reaches 342, this call has to read
            // `AttnPublic::private_run` and the gate that says so goes red first.
            let n_t = table_e.len().next_power_of_two().trailing_zeros() as usize;
            let hide_m = crate::logup_ftree_verify::multiplicity_hides(n_t, pcs.queries, true);
            verify_ftree_virtual(&table_e, lk_vars, &pcs, transcript, f, hide_m)
        }
    };
    let Some((pt_b, want_w_b)) = lk else {
        rj("lookup", line!());
        return None;
    };
    let lk_lo = pt_b[..n_vars].to_vec();
    // TOTALITY: the value list and the PROOF list are two independent
    // length-prefixed fields on the wire (`proof_wire`), so both are checked —
    // checking one and indexing the other with the same `c` was a reachable
    // panic (`exposure_2_a_short_opening_list_panics_the_committed_verifier`).
    if proof.open_lk.len() != lay.n_cols || proof.open_lk_proof.len() != lay.n_cols {
        { tr(line!()); return None; }
    }
    for (c, cm) in proof.col_comms.iter().enumerate() {
        if !pcs.verify_ext(cm, &lk_lo, proof.open_lk[c], &proof.open_lk_proof[c], n_vars, transcript)
        {
            { tr(line!()); return None; }
        }
    }
    // Rebuild the lookup witness's MLE at `pt_b` from the constituents. THIS is
    // the fold tie and the recomposition tie, fused into the definition of the
    // witness — there is no separate column that could disagree with them.
    let eqhi = eq_weights_ext(&pt_b[n_vars..]);
    let mut got = E::zero();
    for (j, &s) in sl.iter().enumerate() {
        let tag = fold_lift(mu * fold_up(B::from(slot_tag(&widths, s))));
        let v = match s {
            Slot::Fold => proof.open_lk[L_A] + fold_lift(lambda) * proof.open_lk[L_Q],
            Slot::Range(c, _) => proof.open_lk[c] + tag,
            Slot::Pad(_) => tag,
        };
        got += eqhi[j] * v;
    }
    if got != want_w_b {
        { rj("lookup_witness", line!()); return None; }
    }

    // Z1.
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let Some((zpt, zprod)) = verify3_ext(E::zero(), n_vars + 1, &proof.zc, transcript) else {
        tr(line!());
        return None;
    };
    let zlo = zpt[..n_vars].to_vec();
    if proof.open_zc.len() != lay.n_cols || proof.open_zc_proof.len() != lay.n_cols {
        { tr(line!()); return None; }
    }
    for (c, cm) in proof.col_comms.iter().enumerate() {
        if !pcs.verify_ext(cm, &zlo, proof.open_zc[c], &proof.open_zc_proof[c], n_vars, transcript) {
            { tr(line!()); return None; }
        }
    }
    // The two things the REGIME decides about Z1 (`LeanParams::row_halfulp`):
    // what scales the residual (`q` column, or 1) and what bounds it (the
    // constant `HB`, or the row's own `hb` column, which rides in `L_Q`'s slot).
    // Always per-row on the bf16 arm; above frac 40 on the fp8 arm too, which is
    // what takes the `q·w` product — and with it the frac cap — out of Z1.
    let (q_term, hb) = if p.row_halfulp() {
        (E::one(), proof.open_zc[L_Q])
    } else {
        (proof.open_zc[L_Q], lift(embed_i128(p.hb())))
    };
    let uo = u_open(&proof.open_zc, &lay);
    let zeqhi = eq_weights_ext(&zpt[n_vars..]);
    let mut fv = zeqhi[0] * q_term + zeqhi[1] * (uo - hb);
    let gv = zeqhi[0] * (proof.open_zc[L_W] - proof.open_zc[L_A]) + zeqhi[1];
    if mutf(2) {
        fv = E::zero();
    }
    // The weight column is the POINTWISE product `eq(τ, i)·(1 − e_i)`, and the
    // MLE of a pointwise product is NOT the product of the MLEs — writing
    // `eq(τ, zlo)·(1 − ẽ(zlo))` here made every proof with a non-empty exception
    // list fail, and only those (the corpus's saturating cases in the
    // `[T, T+HB]` OVERLAP band need no exception, so they passed and hid it).
    // The correct value is
    //   Σ_i eq(zlo,i)·eq(τ,i)·(1 − e_i)  =  eq(τ, zlo) − Σ_{i∈exc} eq(zlo,i)·eq(τ,i),
    // which the verifier computes in `O(#exceptions · n_vars)` because `e` is
    // PUBLIC. That cost — and the fact that it is zero for an empty list — is the
    // whole reason the exception mechanism replaces F-sat's ±5 columns.
    let mut corr = E::zero();
    for &i in &proof.exceptions {
        corr += eq_index(i as usize, &zlo) * eq_index(i as usize, &tau);
    }
    let wv = eq_point(&tau, &zlo) - corr;
    if fv != proof.zc_f || gv != proof.zc_g {
        { tr(line!()); return None; }
    }
    if zprod != wv * fv * gv {
        { tr(line!()); return None; }
    }

    // `V = 2·HB − U`: the ONLY thing that bounds `U` from ABOVE, in EITHER
    // regime. Checked at `zlo`, a transcript-derived point.
    //
    // A range table can only ever say `U < 2^W`; the bound the argument needs is
    // the INCLUSIVE `U ≤ 2·HB = 2^(f+5)`, which no power-of-two width expresses.
    // The direct regime used to skip this and rely on the width — red team round
    // 15 cast 288.0 to fp8 320.0 through the gap. So there is no `else` here:
    // a layout with no `V` is refused, not assumed.
    if !mutf(3) {
        let Some(vo) = v_open(&proof.open_zc, &lay) else {
            tr(line!());
            return None;
        };
        if vo + uo != hb + hb {
            { tr(line!()); return None; }
        }
    }
    // The `w` bound (§ module doc): `w + 2^62` recomposed from limbs.
    //
    // **DECLARED MEANS CHECKED.** `p.bound_w` is absorbed (`:1270`) and the
    // layout is derived from `p` on both sides, so "the params say bound and the
    // layout has no limbs" is unreachable by construction — which is exactly
    // what the `V` check two blocks up was thought to be before red-team round
    // 15 cast 288.0 to fp8 320.0 through its `if let` with no `else`
    // (`redteam-eos-hcap-2026-09-23.md` B8: this was the one place left in this
    // verifier where a missing column was SKIPPED rather than REFUSED). A
    // missing limb list under `bound_w` is now a refusal. `bound_w: false` is
    // still a real configuration — it is the differential arm of
    // `bit_exact_against_reveal_path` — and there the bound is ABSENT by
    // declaration, not missing, so it is not checked and not refused.
    if p.bound_w {
        let Some(wb) = w_bound_open(&proof.open_zc, &lay) else {
            tr(line!());
            return None;
        };
        if wb != proof.open_zc[L_W] + lift(embed_i128(p.woff())) {
            { tr(line!()); return None; }
        }
    }

    // Claim interface.
    if proof.a_at.len() != out_claims.len() || proof.a_at_proof.len() != out_claims.len() {
        { tr(line!()); return None; }
    }
    let two_f = lift(crate::wide::pow2::<B>(p.frac_bits as i32));
    for (i, c) in out_claims.iter().enumerate() {
        if c.point.len() != n_vars {
            { tr(line!()); return None; }
        }
        if !pcs.verify_ext(
            &proof.col_comms[L_A],
            &c.point,
            proof.a_at[i],
            &proof.a_at_proof[i],
            n_vars,
            transcript,
        ) {
            { tr(line!()); return None; }
        }
        // `a = out_value · 2^f`, a PUBLIC power of two, so the reveal path's own
        // claim is usable unchanged.
        if !mutf(6) && proof.a_at[i] != c.value * two_f {
            { tr(line!()); return None; }
        }
    }
    crate::cast::absorb_claims_ext(transcript, out_claims);
    let rho = crate::cast::post_reveal_point(transcript, n_vars);
    if !pcs.verify_ext(&proof.col_comms[L_W], &rho, proof.w_at, &proof.w_at_proof, n_vars, transcript)
    {
        { tr(line!()); return None; }
    }
    let inv_frac = lift(crate::wide::pow2::<B>(-(p.frac_bits as i32)));
    Some(vec![EvalClaim { point: rho, value: proof.w_at * inv_frac }; out_claims.len()])
}

// ---------------------------------------------------------------------------
// The PRODUCTION site parameters. `COMMITTED_CAST_BUILD.md` §2.3.
// ---------------------------------------------------------------------------

/// The shared range table's width at every production cast site.
///
/// 16, and it is NOT a free choice. The direct regime needs
/// `frac + K_MAX + 1 <= range_bits` and [`LeanParams::supported`] caps
/// `range_bits` at 20, so direct requires `frac <= 14` — while the measured
/// production fracs are 18–27 (`COMMITTED_CAST_BUILD.md` §8), i.e. LIMBED. That
/// is a MEASUREMENT, not a guarantee: `n1_frac = rowscale(x0_frac,
/// leaf_frac(attn_r))` and `attn_r` is prover-declared payload since §2.7, so a
/// prover can steer a site to `frac = 10` and the direct regime
/// (`the_direct_regime_is_reachable_at_model_scope_by_prover_choice`). The
/// direct regime is therefore held to the same standard as the limbed one and
/// commits its own `V` ([`layout`]). 16 is the width §10's ρ was MEASURED at;
/// moving it invalidates that measurement and moves the fingerprint, so it is a
/// named constant.
pub const SITE_RANGE_BITS: u32 = 16;

/// The [`LeanParams`] a production cast site at `target_frac` runs, and the ONE
/// body both parties derive them from.
///
/// `target_frac` is absorbed under `cast::CAST_FRAC_TAG` before any challenge is
/// squeezed, and the other two fields are constants — so this is a pure function
/// of transcript-bound public data and neither side is handed a parameter.
///
/// `bound_w: true` is not optional. Without it `q·(w − a) ≡ HB − U (mod p)` is
/// satisfiable by a WRAPPED `w` over Goldilocks (the module doc's
/// `the_unbounded_w_gap_is_real`, and `MEMORY: u64-bounds-vacuous-over-goldilocks`),
/// and the reveal path's `magnitude_in_budget` has no analogue here.
pub fn site_params(target_frac: u32) -> LeanParams {
    site_params_of::<Fp8>(target_frac)
}

/// [`site_params`] for the alphabet `T`'s targets live on. The alphabet is a
/// property of the TYPE in both parties' signatures (`Dyadic::LEAN_ALPHABET`),
/// so, like the other two fields, it is derived and never handed over.
///
/// # Panics
///
/// On a `T` with no Design L alphabet. Unreachable through the dispatch: every
/// caller sits behind `committed_cast_discharge::<T>`, whose first clause is
/// `T::COMMITTED_CAST_CAPABLE == T::LEAN_ALPHABET.is_some()`. This is a
/// type-level invariant, not proof data, so the panic is the right shape.
pub fn site_params_of<T: Dyadic>(target_frac: u32) -> LeanParams {
    LeanParams {
        frac_bits: target_frac,
        range_bits: SITE_RANGE_BITS,
        bound_w: true,
        alphabet: T::LEAN_ALPHABET.expect("site_params_of on a type with no Design L alphabet"),
    }
}

/// The transcript's domain label for one alphabet. Distinct labels, so an fp8
/// and a bf16 argument at the same frac never share a Fiat–Shamir prefix — and
/// the fp8 label is byte-identical to what it was before the bf16 arm existed,
/// which is what keeps the `version_1` FS golden where it is.
pub fn domain_label(p: &LeanParams) -> &'static [u8] {
    match p.alphabet {
        Alphabet::Fp8 => b"zkml/committed-cast-lean/v1",
        Alphabet::Bf16 => b"zkml/committed-cast-lean/bf16/v1",
    }
}

/// The number of base-field elements Design L commits PER CAST ELEMENT, split
/// into data columns and LogUp helper columns. This is the currency
/// `COMMITTED_CAST_DESIGN.md` §6.2 counted the standalone prototype's 64 in, so
/// the two are directly comparable.
pub fn committed_columns(p: &LeanParams) -> (usize, usize) {
    let data = layout(p).n_cols;
    let (sl, _) = slots(p);
    // ONE LogUp instance: two base helper columns (`h0`, `h1`) over a witness of
    // `slots · N`, and NO committed witness column (it is virtual).
    let helpers = 2 * sl.len();
    (data, helpers)
}
