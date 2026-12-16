//! **`wide_exp`'s `S` set** (TCB_SPLIT_MAP.md §5.2 step 2b): the softmax
//! exponential's public SPECIFICATION — the config, its Fiat-Shamir absorb, the
//! deterministic digit tables, and the digit decomposition.
//!
//! None of this is a prover/verifier split; it is the definition of the function
//! being proven, and both parties must evaluate it identically.
//!
//! Two items carry the argument:
//!
//! * [`WideExpConfig::absorb`] — the config IS the specification (`frac_bits`
//!   says what real number a committed score denotes). Unabsorbed it was a free
//!   parameter that moved NO challenge, so two different configs produced
//!   bit-identical transcripts.
//! * [`WideExpTables::matches_spec`] — `absorb` binds the config and NOTHING
//!   ELSE, and every verifier recomputes the exp numerators out of the CALLER's
//!   `int_tables`. The executed attack set every digit table to
//!   `2^out_frac_bits`, making `exp ≡ 1` and the proven LM-head softmax exactly
//!   uniform regardless of the logits; the step verified. `new` is a pure
//!   function of `cfg`, so recomputing closes it with no new public parameter.
//!   That check is a verifier obligation, and it belongs on this side of the
//!   line.
//!
//! The BN254-era committed `prove`/`verify`, `WideExpProof`, `WideExpError` and
//! `delta_commitment` stayed in `zkml_proto::wide_exp` (they name
//! `MatrixCommitment`/`BindingBatch`), which re-exports this module.

use crate::transcript::Transcript;
use crate::dyadic::{exp_neg, pow2f};
use crate::wide;
use ark_ff::PrimeField;


#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WideExpConfig {
    /// Bits per digit (table has 2^digit_bits entries per position).
    pub digit_bits: u32,
    /// Number of digit positions; num_digits * digit_bits must cover the
    /// largest possible delta integer.
    pub num_digits: u32,
    /// The scores' fixed-point fractional bits (their exact dyadic
    /// denominator, known from the upstream matmul's FP8 scales).
    pub frac_bits: u32,
    /// Fixed-point fractional bits of the exp table outputs.
    pub out_frac_bits: u32,
}

/// Fiat-Shamir domain tag for the wide-exp configuration.
pub const WIDE_EXP_CFG_TAG: &[u8] = b"zkml/wide-exp-cfg/v1";

/// **The resource ceiling on a wide-exp table set**: `num_digits · 2^digit_bits`
/// entries, counted BEFORE anything is allocated.
///
/// # What an auditor is protected from
///
/// Not a slow proof — **a verifier whose memory footprint the proof chooses**.
/// [`WideExpTables::new`] materialises every entry twice (a `u64` and its field
/// mirror), so the config is an allocation instruction written by whoever
/// supplies it, and on the verifier's side that is the PROVER: a ~100-byte `cfg`
/// with `num_digits = 2^20, digit_bits = 8` asks for 4 GiB, and `digit_bits = 40`
/// asks for terabytes. Without a bound consulted BEFORE the allocation an
/// auditor's only two outcomes on a hostile `.zkp` are OOM-kill and thrash, and
/// neither is a verdict. With it the outcome is `false`. That is the whole job of
/// this constant: turn an unbounded allocation instruction into a refusal.
///
/// # RAISED 2^20 → 2^25, 2026-09-01 — the 2-position committed wide-exp
///
/// [`crate::committed_wide_exp`] replaces the softmax's rescale CHAIN with one
/// tabulation of that chain over its whole live range. That width is DERIVED
/// ([`crate::committed_wide_exp::live_delta_bits`]) and lands at exactly **2^25**
/// at the production attention config (`d_head = 64`, `frac_bits = 21`): at or
/// above `2^25` the chain underflows to zero for every input, below it values are
/// live. So 2^25 is not headroom, it is the requirement to the entry, and 2^24
/// would refuse the honest production prover with nothing to fall back to.
///
/// **Why 2^25 is still safe.** The ceiling a hostile `cfg` can command is `2^25`
/// `u64` = 256 MiB, plus [`WideExpTables::new`]'s field mirror = **512 MiB peak,
/// once**, on a path that then returns `false`. Bounded, survivable and
/// non-swapping on any machine that can hold the proof it arrived in (the
/// reference `.zkp` is 1.3 GB at `L = 4`, seq 512) — against the terabytes
/// `digit_bits = 40` used to ask for. The bound stays ARITHMETIC and stays FIRST:
/// [`WideExpConfig::is_admissible`] computes `num_digits << digit_bits` in `u128`
/// before anything is built, so raising the number widens the ceiling and not the
/// window.
///
/// It does spend 32× of the old margin over the DIGIT tables, whose production
/// shapes are `8·2^8 = 2048` entries and `8·2^4 = 128`. That margin was never the
/// argument — refusal-before-allocation is — and a tighter per-caller bound is a
/// pure function of `cfg` for any caller that wants one.
///
/// ONE constant, deliberately. The tabulated table and the digit tables are two
/// objects a prover-supplied `cfg` makes an auditor build; two constants for one
/// question is the sibling divergence `GATE_DISCIPLINE.md` §6 is about.
pub const WIDE_EXP_MAX_TABLE_ENTRIES: u64 = 1 << 25;

impl WideExpConfig {
    /// **Is this config one the protocol can actually evaluate?** Total: no
    /// panic, no allocation, and identical in both build profiles.
    ///
    /// # Why this exists (red team round 17, 2026-08-21)
    ///
    /// [`WideExpTables::matches_spec`] is the verifier's *validity* clause — the
    /// bit-for-bit recomputation that stands between a forged table and an
    /// accepted proof (see its doc, and RT7). That argument is only as strong as
    /// the recomputation being TOTAL over a prover-supplied `cfg`, and it was
    /// not: `new` guarded `out_frac_bits <= 62` and nothing else, and its next
    /// line was `1u64 << cfg.digit_bits`. At `digit_bits = 64` a release build
    /// masks that shift to `1u64 << 0`, so `new` built `num_digits` tables of ONE
    /// entry `2^out_frac_bits`, `matches_spec` recomputed the same degenerate
    /// object and returned TRUE, the digest matched — and
    /// [`WideExpTables::exp_fixed_from_delta`]'s mask `(1u64 << 64) - 1 == 0`
    /// made `exp ≡ 1` for every delta, i.e. an exactly uniform softmax
    /// regardless of the scores. That IS the RT7 forgery, arriving through the
    /// predicate that exists to refuse it. A debug build panicked on the same
    /// input, inside a predicate documented to fail closed.
    ///
    /// The deployed callers pin the cfg upstream (resident attention by equality
    /// against `resident::attn::sound::wide_exp_tables_spec(dims)`, the training
    /// head by `resident::model::sound::validate_exponent_rows`), so it was not a
    /// live end-to-end forgery. **That is exactly why it is fixed here**: a
    /// verifier helper that is total only because of how its callers happen to
    /// sequence things is one careless caller away from being unsafe — and
    /// `zkml_proto::train_boundary::verify_train_step_statement` already handed
    /// [`WideExpTables::new`] a wire-decoded cfg directly, ahead of the row
    /// validator that bounds it.
    ///
    /// # The admissible ranges, and where each comes from
    ///
    /// * `digit_bits ∈ 1..=63` — [`WideExpTables::new`] evaluates
    ///   `1u64 << digit_bits` and [`WideExpTables::exp_fixed_from_delta`] masks
    ///   with `(1u64 << digit_bits) - 1`; 64 and above is not a wider
    ///   decomposition, it is an overflowed shift. `0` is not a decomposition
    ///   either: the mask is `0`, every digit reads as `0`, and `exp ≡ 1`.
    /// * `num_digits ∈ 1..=64` — a delta is a `u64`, and
    ///   [`WideExpTables::exp_fixed_from_delta`] reads table entry `0` (a factor
    ///   of exactly `1`) for every position at or past bit 64, matching
    ///   `wide::decompose_digits`' zero padding. So no config with more than 64
    ///   positions computes a different function from its 64-position
    ///   truncation, and `digit_bits >= 1` makes 64 the widest useful count. It
    ///   also keeps `num_digits * digit_bits` — computed in `u32` by
    ///   [`score_deltas`] and [`score_digits`] — inside its type.
    /// * `frac_bits <= 62` — a score is an exact dyadic at `frac_bits` inside
    ///   Goldilocks (`wide::decompose_exact_dyadic(_, frac_bits, 64)`), and the
    ///   reveal path's own budgets are `MAX_DELTA_BITS = 62` / `MAX_SMAX_BITS =
    ///   60`; at `frac_bits >= 63` no magnitude bit is left, so there is no score
    ///   the config can describe. (Attention pins a tighter `ATTN_EXP_MAX_FRAC =
    ///   48`; the LM head derives `frac_bits` from the private logits and is
    ///   bounded only by those budgets, so 62 is the primitive's ceiling rather
    ///   than either caller's.)
    /// * `out_frac_bits ∈ 1..=62` — entries are `round(exp(-x)·2^out_frac_bits)`
    ///   and must fit `u64`; [`WideExpTables::exp_fixed_from_digits`] carries
    ///   `2^out_frac_bits · 2^out_frac_bits <= 2^124` in a `u128`. `0` rounds
    ///   every entry to `0` or `1`, which is a one-hot table, not an exponential.
    /// * `num_digits · 2^digit_bits <= `[`WIDE_EXP_MAX_TABLE_ENTRIES`] — the
    ///   allocation bound; see that constant.
    ///
    /// Every config the tree builds satisfies all five with room to spare, and
    /// `the_admissible_ranges_refuse_nothing_the_tree_builds` pins that.
    pub fn is_admissible(&self) -> bool {
        self.digit_bits >= 1
            && self.digit_bits <= 63
            && self.num_digits >= 1
            && self.num_digits <= 64
            && self.frac_bits <= 62
            && self.out_frac_bits >= 1
            && self.out_frac_bits <= 62
            // In `u128` so the size computation cannot itself overflow: by the
            // clauses above the shift is at most 63 and the count at most 64.
            && (self.num_digits as u128) << self.digit_bits
                <= WIDE_EXP_MAX_TABLE_ENTRIES as u128
    }

    /// Absorb the configuration into the Fiat-Shamir transcript.
    ///
    /// # Why this exists (M0_REVIEW claim 6, the "new binding gap")
    ///
    /// The config IS the specification of the softmax being proven: `frac_bits`
    /// says what real number each committed score denotes, `digit_bits` /
    /// `num_digits` fix the decomposition, and `out_frac_bits` fixes the exp
    /// table's quantization. Every verifier in this repo reads it out of a
    /// **caller-supplied** [`WideExpTables`] — in the benches, literally the
    /// prover's own object — and the recent LM-head fix sizes it FROM THE DATA
    /// (`resident::model::faithful::lm_head_wide_exp_cfg` and its twins), so with
    /// private logits the verifier cannot re-derive it. Unabsorbed, it was a free
    /// parameter of the statement that moved NO Fiat-Shamir challenge: two
    /// different configs produced bit-identical transcripts, so a swap was
    /// undetectable by the chain above and below whenever the reveal itself
    /// happened to be config-invariant.
    ///
    /// Absorbing it makes the config part of the transcript-committed statement:
    /// any deviation between the prover's and the verifier's config diverges
    /// every challenge squeezed afterwards (starting with the wide-exp argument's
    /// own post-reveal point), so the proof stops verifying against the caller's
    /// chain. This does NOT relieve a deployment of publishing the config
    /// out-of-band — it makes a mismatch detectable rather than silent.
    ///
    /// Position discipline (`absorb before squeeze`, as in the 315b4c7/0195ed5-era
    /// FS fixes): callers absorb the config as the FIRST transcript operation of
    /// the wide-exp argument — before the digit/`s_max` reveal, hence before the
    /// post-reveal challenge point and before every downstream challenge.
    pub fn absorb(&self, transcript: &mut Transcript) {
        transcript.absorb_bytes(WIDE_EXP_CFG_TAG);
        let mut buf = [0u8; 16];
        buf[0..4].copy_from_slice(&self.digit_bits.to_le_bytes());
        buf[4..8].copy_from_slice(&self.num_digits.to_le_bytes());
        buf[8..12].copy_from_slice(&self.frac_bits.to_le_bytes());
        buf[12..16].copy_from_slice(&self.out_frac_bits.to_le_bytes());
        transcript.absorb_bytes(&buf);
    }
}

#[derive(Clone)]
pub struct WideExpTables<F: PrimeField> {
    pub cfg: WideExpConfig,
    /// int_tables[j][d] = round(exp(-d * 2^(j*digit_bits - frac_bits)) * 2^out_frac_bits)
    /// (requires out_frac_bits <= 62 so entries fit u64; exp(-x) <= 1).
    pub int_tables: Vec<Vec<u64>>,
    /// Same entries embedded in the field.
    pub tables: Vec<Vec<F>>,
}

impl<F: PrimeField> WideExpTables<F> {
    /// Build the deterministic tables of `cfg`.
    ///
    /// **Refuses an inadmissible `cfg` in BOTH profiles** (see
    /// [`WideExpConfig::is_admissible`]) rather than computing a degenerate
    /// object in release and panicking on a shift in debug. Callers that hold a
    /// PROVER-supplied config must ask [`WideExpConfig::is_admissible`] first and
    /// return their own refusal — [`Self::matches_spec`] and
    /// `zkml_proto::train_boundary::verify_train_step_statement` both do.
    pub fn new(cfg: WideExpConfig) -> Self {
        assert!(
            cfg.is_admissible(),
            "inadmissible wide-exp config {cfg:?}: see `WideExpConfig::is_admissible` for the \
             ranges. A verifier holding a prover-supplied config must call that predicate and \
             refuse, not reach this constructor."
        );
        crate::profile::hist("f64.exp", 0, (cfg.num_digits as u128) << cfg.digit_bits);
        let out_scale = pow2f(cfg.out_frac_bits as i32);
        let int_tables: Vec<Vec<u64>> = (0..cfg.num_digits)
            .map(|j| {
                let position_scale = pow2f(j as i32 * cfg.digit_bits as i32 - cfg.frac_bits as i32);
                (0..(1u64 << cfg.digit_bits))
                    .map(|d| (exp_neg(d as f64 * position_scale) * out_scale).round() as u64)
                    .collect()
            })
            .collect();
        let tables = int_tables.iter().map(|t| t.iter().map(|e| F::from(*e)).collect()).collect();
        Self { cfg, int_tables, tables }
    }

    /// The blob the table digest is taken over: the CONFIG, then every entry of
    /// every digit table, little-endian, in table-then-index order.
    ///
    /// **What it must cover, and why each part is here.** `digit_bits` and
    /// `num_digits` fix the table SHAPE; `frac_bits` and `out_frac_bits` fix the
    /// VALUES; the entries are what the verifier actually evaluates
    /// `exp_fixed_from_delta` out of. Nothing else is an input to [`Self::new`],
    /// so this blob is a complete description of the tables — two table sets
    /// with the same digest are the same tables under the same config, and one
    /// entry apart is a different digest.
    ///
    /// The field mirror `tables` is deliberately NOT in the blob: it is
    /// `F::from` of `int_tables` entry for entry, and [`Self::matches_spec`]
    /// checks that identity directly.
    fn digest_bytes(&self) -> Vec<u8> {
        let entries: usize = self.int_tables.iter().map(|t| t.len()).sum();
        let mut buf = Vec::with_capacity(16 + 8 * entries);
        buf.extend_from_slice(&self.cfg.digit_bits.to_le_bytes());
        buf.extend_from_slice(&self.cfg.num_digits.to_le_bytes());
        buf.extend_from_slice(&self.cfg.frac_bits.to_le_bytes());
        buf.extend_from_slice(&self.cfg.out_frac_bits.to_le_bytes());
        for t in &self.int_tables {
            for e in t {
                buf.extend_from_slice(&e.to_le_bytes());
            }
        }
        buf
    }

    /// **Absorb the tables as COMMITTED PUBLIC INPUT**: the config, then a
    /// digest of the config-plus-entries blob.
    ///
    /// # Why the digest and not just the config (2026-08-21)
    ///
    /// [`WideExpConfig::absorb`] bound the config and nothing else, so the
    /// TABLE — the object both parties evaluate the softmax numerators out of —
    /// moved no Fiat-Shamir challenge. The only thing standing between a forged
    /// table and an accepted proof was [`Self::matches_spec`], a bit-for-bit
    /// recomputation *inside the accept/reject predicate*; and until this commit
    /// that recomputation ran `f64::exp`, i.e. a cross-platform libm, so a
    /// verifier whose libm rounded one entry differently would have REFUSED AN
    /// HONEST PROOF. Two changes, together:
    ///
    /// * [`Self::new`] no longer calls libm at all (see [`exp_neg`]), so the
    ///   tables are a deterministic function of `cfg` on every IEEE-754
    ///   platform and `matches_spec` is portable.
    /// * the digest makes the tables part of the transcript-committed
    ///   statement. A prover and a verifier holding different tables now
    ///   diverge at the very next challenge instead of silently computing
    ///   different exp numerators, and any future arithmetisation of this
    ///   argument takes the table as a committed public input rather than
    ///   having to arithmetise `exp` itself.
    ///
    /// Position discipline is unchanged and load-bearing: this is the FIRST
    /// transcript operation of the wide-exp argument, before the reveal and
    /// therefore before every challenge squeezed afterwards.
    pub fn absorb(&self, transcript: &mut Transcript) {
        self.cfg.absorb(transcript);
        transcript.absorb_bulk_digest(&self.digest_bytes());
    }

    /// Do these tables' CONTENTS equal the deterministic tables of their own
    /// `cfg`?
    ///
    /// # Why a verifier MUST call this (RT7, 2026-08-03)
    ///
    /// `WideExpConfig::absorb` binds `digit_bits/num_digits/frac_bits/
    /// out_frac_bits` and **nothing else**. Every wide-exp verifier recomputes
    /// the public exp numerators as `exp_fixed_from_digits`, i.e. out of
    /// `tables.int_tables` — the CALLER's object. A prover that ships forged
    /// table CONTENTS under an honest `cfg` therefore produces a byte-identical
    /// transcript and an internally consistent proof.
    ///
    /// Executed attack (`stark::train::ext::tests::rt7_ce_head_wide_exp_tables_*`):
    /// setting every digit table to the constant `2^out_frac_bits` makes
    /// `exp ≡ 1`, so the proven LM-head softmax is EXACTLY UNIFORM regardless of
    /// the logits; the resulting proven SGD step changed 32/32 entries of `W'`,
    /// verified, and both reduced claims re-opened against the same committed
    /// `x` and `W`. Strictly stronger than the `D = 2^61` normalizer attack
    /// documented in `stark::train::ext::verify_ce_grad_ext`, because the
    /// `row_sums == sum_exp_field` tie is computed from the forged tables on
    /// BOTH sides and so cannot see it.
    ///
    /// The attention path had this closed on 2026-07-29 by
    /// `resident::attn::sound::public_params_match_specs` comparing against
    /// `wide_exp_tables_spec(dims)`. The LM head CANNOT reuse that: its `cfg` is
    /// sized from the PRIVATE logits (`lm_head_wide_exp`), so there is no public
    /// dims-derived spec. `new` is a deterministic pure function of `cfg`, and
    /// `cfg` IS absorbed — so recomputing here closes the head with no new public
    /// parameter, at the primitive, for every family at once.
    /// # Totality (red team round 17, 2026-08-21)
    ///
    /// This runs on a PROVER-SUPPLIED object, so it must be a predicate and not
    /// a computation: for every `cfg` a prover can write it returns in bounded
    /// space, without panicking, and identically in debug and release.
    /// [`WideExpConfig::is_admissible`] is asked FIRST — before the
    /// recomputation allocates anything — because the config is itself an
    /// allocation instruction (`num_digits = 2^20` used to ask this predicate
    /// for 4 GiB) and because `digit_bits = 64` used to make the recomputation
    /// agree with a flat `exp ≡ 1` table. An inadmissible config is refused, not
    /// evaluated.
    /// **The CHEAP total screen: are the tables the SHAPE `cfg` describes?**
    ///
    /// `archive:verifier-boundary` §5.6 row 8. Every field of this struct is `pub`,
    /// so `cfg.num_digits = 8` against `int_tables.len() = 1` is an
    /// index-out-of-bounds in BOTH profiles inside [`Self::exp_fixed_from_delta`]
    /// and its three siblings — and the two `pub` doors that reach them
    /// (`stark::wide_exp_ext::exp_public` / `exp_denominators`) had no
    /// precondition in their signatures at all.
    ///
    /// This is NOT [`Self::matches_spec`]: it does not rebuild a single table
    /// entry, so it costs nothing and can screen a helper that exists precisely
    /// to avoid the `O(num_digits · 2^digit_bits)` recompute. It is exactly
    /// enough for the indices: `exp_fixed_from_delta` reads `int_tables[j]` for
    /// `j < num_digits` at offset `d = delta_bits & (2^digit_bits − 1)`, so
    /// `int_tables.len() == num_digits` and `int_tables[j].len() == 2^digit_bits`
    /// make every one of those reads in range. `cfg.is_admissible()` first,
    /// because `1usize << digit_bits` is itself a shift.
    ///
    /// A well-formed table is not a HONEST table — `matches_spec` is still what
    /// says the entries are `exp(-x)`, and every verifier still calls it. This
    /// is what stops a malformed one from aborting the auditor on the way there.
    pub fn shape_ok(&self) -> bool {
        self.cfg.is_admissible()
            && self.int_tables.len() == self.cfg.num_digits as usize
            && self.tables.len() == self.cfg.num_digits as usize
            && self.int_tables.iter().all(|t| t.len() == 1usize << self.cfg.digit_bits)
            && self.tables.iter().all(|t| t.len() == 1usize << self.cfg.digit_bits)
    }

    pub fn matches_spec(&self) -> bool {
        if !self.cfg.is_admissible() {
            return false; // `new` would refuse; a verifier must fail closed.
        }
        let spec = Self::new(self.cfg);
        // Both representations: `exp_fixed_from_digits` reads `int_tables`,
        // `exp_from_digits` (curve family) reads `tables`.
        self.int_tables == spec.int_tables && self.tables == spec.tables
    }

    /// exp(-delta) at fixed point, from a digit row. Deterministic and
    /// public: prover and verifier call this identically.
    pub fn exp_from_digits(&self, digits: &[u64]) -> F {
        digits.iter().enumerate().map(|(j, d)| self.tables[j][*d as usize]).product()
    }

    /// exp(-delta) as a fixed-point `u64` at `out_frac_bits`, computed by a
    /// **rescale chain**: multiply the per-digit table factors one at a time,
    /// dividing by `2^out_frac_bits` after each, so every intermediate stays
    /// ≈ `2^out_frac_bits` (≤ that, since exp ≤ 1). Unlike `exp_from_digits`
    /// (whose field product sits at scale `2^(num_digits·out_frac_bits)` ≈ 2^240
    /// and overflows a 64-bit field), this stays inside Goldilocks. Deterministic
    /// and public: prover and verifier call it identically, and it IS the deployed
    /// softmax's exp numerator (faithful == proven).
    pub fn exp_fixed_from_digits(&self, digits: &[u64]) -> u64 {
        let shift = self.cfg.out_frac_bits;
        let mut acc: u128 = 1u128 << shift; // 1.0 at out_frac
        for (j, d) in digits.iter().enumerate() {
            acc = (acc * self.int_tables[j][*d as usize] as u128) >> shift;
        }
        acc as u64
    }

    /// [`WideExpTables::exp_fixed_from_digits`] driven by the DELTA itself.
    ///
    /// The reveal transports `delta`, not its digits (WIDE_EXP_REDUCTION.md §3
    /// row A2), so the digits are DERIVED here — by prover and verifier alike —
    /// rather than read off a prover-supplied row. Bit-identical to
    /// `exp_fixed_from_digits(&wide::decompose_digits(delta, num_digits *
    /// digit_bits, digit_bits))`, and allocation-free; pinned by
    /// `exp_fixed_from_delta_matches_the_digit_form`.
    ///
    /// A digit position past bit 63 of the delta reads table entry 0, exactly as
    /// the decomposition's zero-padding does.
    pub fn exp_fixed_from_delta(&self, delta: u64) -> u64 {
        let shift = self.cfg.out_frac_bits;
        let (db, mask) = (self.cfg.digit_bits, (1u64 << self.cfg.digit_bits) - 1);
        let mut acc: u128 = 1u128 << shift; // 1.0 at out_frac
        for j in 0..self.cfg.num_digits as usize {
            let sh = (j as u32) * db;
            let d = if sh >= 64 { 0 } else { (delta >> sh) & mask };
            acc = (acc * self.int_tables[j][d as usize] as u128) >> shift;
        }
        acc as u64
    }

    /// The same exp value as an f64 (value scale, not fixed-point scale).
    /// Deterministic across platforms: u64->f64 conversion and f64
    /// multiplication are IEEE correctly-rounded operations (unlike libm
    /// exp, which only ever runs at table-construction time and is baked
    /// into the public tables).
    pub fn exp_f64_from_digits(&self, digits: &[u64]) -> f64 {
        let scale = 2f64.powi(-(self.cfg.out_frac_bits as i32));
        digits
            .iter()
            .enumerate()
            .map(|(j, d)| self.int_tables[j][*d as usize] as f64 * scale)
            .product()
    }
}


/// Witness-side decomposition of one score row: the row max (as a field
/// element) and each key's `delta = max − score` as a `u64` integer at
/// `frac_bits`.
///
/// **This is what the reveal transports** (WIDE_EXP_REDUCTION.md §3 row A2).
/// [`score_digits`] is the same function followed by a per-delta digit
/// decomposition, kept for the witness-side callers that feed
/// `exp_fixed_from_digits` directly.
pub fn score_deltas<F: PrimeField>(scores: &[F], cfg: &WideExpConfig) -> (F, Vec<u64>) {
    // Recover each score's signed integer form (exact dyadic at
    // frac_bits) to find the max and build delta integers.
    let ints: Vec<i128> = scores
        .iter()
        .map(|s| {
            let (sign, mag) = wide::decompose_exact_dyadic(*s, cfg.frac_bits, 64)
                .expect("score not an exact dyadic at the declared frac_bits");
            if sign { -(mag as i128) } else { mag as i128 }
        })
        .collect();
    let max_int = *ints.iter().max().expect("non-empty scores");
    let s_max: F = if max_int >= 0 {
        wide::fixed_point_to_field(false, max_int as u64, cfg.frac_bits)
    } else {
        wide::fixed_point_to_field(true, (-max_int) as u64, cfg.frac_bits)
    };

    let deltas: Vec<u64> = ints
        .iter()
        .map(|m| {
            let delta = (max_int - m) as u64; // >= 0 by construction
            assert!(
                cfg.num_digits * cfg.digit_bits >= 64 || delta < (1u64 << (cfg.num_digits * cfg.digit_bits)),
                "delta exceeds digit capacity; increase num_digits"
            );
            delta
        })
        .collect();
    (s_max, deltas)
}

/// [`score_deltas`] with each delta expanded into base-`2^digit_bits` digits —
/// the witness-side form the `exp_fixed_from_digits` callers still want.
pub fn score_digits<F: PrimeField>(scores: &[F], cfg: &WideExpConfig) -> (F, Vec<Vec<u64>>) {
    let (s_max, deltas) = score_deltas(scores, cfg);
    let width = (cfg.num_digits * cfg.digit_bits) as usize;
    let digits =
        deltas.iter().map(|&d| wide::decompose_digits(d, width, cfg.digit_bits as usize)).collect();
    (s_max, digits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::goldilocks::Goldilocks as B;

    /// Every config the tree actually builds tables at, plus the wide
    /// `out_frac_bits` arms the BN254 family's gates use.
    pub(super) const CONFIGS: [WideExpConfig; 6] = [
        // The production shape: `ATTN_EXP_OUT_FRAC_BITS` / `HEAD_WIDE_EXP_OUT_FRAC_BITS`.
        WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: 16, out_frac_bits: 30 },
        WideExpConfig { digit_bits: 8, num_digits: 4, frac_bits: 16, out_frac_bits: 30 },
        WideExpConfig { digit_bits: 4, num_digits: 8, frac_bits: 12, out_frac_bits: 30 },
        WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: 18, out_frac_bits: 20 },
        WideExpConfig { digit_bits: 8, num_digits: 4, frac_bits: 16, out_frac_bits: 40 },
        WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: 20, out_frac_bits: 48 },
    ];

    /// **The completeness fix, measured against the thing it replaces.**
    ///
    /// `exp_neg` is libm-free so that two verifiers on two platforms cannot
    /// disagree about a table entry. This gate says what that cost in VALUES:
    /// **zero — every entry of every config in this list is BIT-IDENTICAL to the
    /// `f64::exp` table.** So the switch moves the exp numerators nowhere and the
    /// only thing that moves the Fiat-Shamir image is the digest absorb.
    ///
    /// **Read the scope, not the six literals** (red team round 17,
    /// 2026-08-21). This list is six hand-written configs, and the claim it once
    /// carried — "out to `out_frac_bits = 48`" — is FALSE as a statement about
    /// the config space: at `frac_bits = 16, out_frac_bits = 48` one entry in
    /// 2048 differs, and libm is the correctly-rounded one. The list is green
    /// because its own 48-bit arm happens to use `frac_bits = 20`. The claim
    /// that holds is about the PRODUCTION-REACHABLE rectangle —
    /// `out_frac_bits` in {20, 30} (both constants) x `frac_bits` in 1..=62
    /// (both call sites derive it from data) x `num_digits` in 4..=8 — and it is
    /// swept entry by entry by `dyadic`'s
    /// `the_libm_free_tables_are_the_libm_tables_over_the_REACHABLE_config_space`.
    /// Six literals cannot cover a value the data picks; the rectangle can.
    ///
    /// What it does NOT prove is portability — it cannot, from one machine.
    /// Portability is an argument about the operations used (see [`exp_neg`]),
    /// and this gate is the measurement that argument costs nothing here.
    #[test]
    fn the_libm_free_tables_are_the_libm_tables_at_every_production_config() {
        for cfg in CONFIGS {
            let t = WideExpTables::<B>::new(cfg);
            let out_scale = 2f64.powi(cfg.out_frac_bits as i32);
            let tol: u64 = 0;
            for (j, tbl) in t.int_tables.iter().enumerate() {
                let position_scale =
                    2f64.powi(j as i32 * cfg.digit_bits as i32 - cfg.frac_bits as i32);
                for (d, &got) in tbl.iter().enumerate() {
                    let libm = ((-(d as f64) * position_scale).exp() * out_scale).round() as u64;
                    assert!(
                        got.abs_diff(libm) <= tol,
                        "cfg={cfg:?} j={j} d={d}: libm-free {got} vs libm {libm}"
                    );
                }
            }
        }
    }

    /// `exp(-0) = 1` exactly, and the table's own `d = 0` entry is exactly
    /// `2^out_frac_bits` — the identity `exp_fixed_from_delta` starts its
    /// rescale chain from.
    #[test]
    fn the_zero_entry_is_exactly_one() {
        assert_eq!(exp_neg(0.0), 1.0);
        for cfg in CONFIGS {
            let t = WideExpTables::<B>::new(cfg);
            for tbl in &t.int_tables {
                assert_eq!(tbl[0], 1u64 << cfg.out_frac_bits, "cfg={cfg:?}");
            }
        }
    }

    /// **The digest covers every parameter that changes the table, and every
    /// entry.** Without this the absorb would bind a name rather than a table.
    #[test]
    fn the_table_digest_separates_every_config_and_every_entry() {
        let base = CONFIGS[0];
        let mut seen = std::collections::HashSet::new();
        for cfg in [
            base,
            WideExpConfig { digit_bits: 4, ..base },
            WideExpConfig { num_digits: 4, ..base },
            WideExpConfig { frac_bits: 17, ..base },
            WideExpConfig { out_frac_bits: 29, ..base },
        ] {
            assert!(
                seen.insert(WideExpTables::<B>::new(cfg).digest_bytes()),
                "cfg={cfg:?} collides with an earlier config's digest blob"
            );
        }
        // …and a single forged ENTRY under an honest config, which is the RT7
        // attack: the config half of the blob is identical, so only the entries
        // can tell them apart.
        let honest = WideExpTables::<B>::new(base);
        let mut forged = honest.clone();
        forged.int_tables[1][7] += 1;
        assert_ne!(honest.digest_bytes(), forged.digest_bytes());
        assert!(!forged.matches_spec(), "and it is off-spec, not merely different");
    }

    /// The absorb is the config FOLLOWED BY the digest, and it moves when
    /// either moves — the transcript-level statement of the test above.
    #[test]
    fn absorbing_the_tables_binds_their_contents() {
        let honest = WideExpTables::<B>::new(CONFIGS[0]);
        let mut forged = honest.clone();
        forged.int_tables[0][3] = 1;
        let image = |t: &WideExpTables<B>| {
            let mut tr = Transcript::new(b"wide-exp-digest-gate");
            t.absorb(&mut tr);
            tr.digest()
        };
        assert_ne!(
            image(&honest),
            image(&forged),
            "a forged table must move every challenge squeezed after the absorb"
        );
    }
}

// ===========================================================================
// RED TEAM ROUND 17 (2026-08-21) — EXPOSURES against the f64-table digest
// ===========================================================================

/// **EXPOSURE 1 — `matches_spec` IS NOT TOTAL, AND ITS FAILURE MODE IS A FLAT
/// TABLE.**
///
/// The break batch's soundness argument for the table digest is stated in
/// [`WideExpTables::absorb`]: "the prover supplies the tables, so the digest
/// alone is NOT enough — a forger would ship a flat table and its matching
/// digest… `matches_spec` is VALIDITY: the tables must BE `new(cfg)`."
///
/// That argument is only as strong as `matches_spec` being TOTAL over the
/// prover-supplied `cfg`. It is not. `WideExpTables::new` guards
/// `out_frac_bits <= 62` and nothing else, and its very next line is
/// `1u64 << cfg.digit_bits` — an unguarded shift by a prover-chosen `u32`:
///
///   * **release** (`debug_assertions = off`, i.e. every shipped verifier and
///     every `--release` gate): `1u64 << 64` is masked to `1u64 << 0 == 1`, so
///     `new` builds `num_digits` tables of ONE entry, each `2^out_frac_bits`.
///     `matches_spec` recomputes the SAME degenerate object and returns TRUE.
///     `exp_fixed_from_delta`'s digit mask is `(1u64 << 64) - 1 == 0`, so every
///     digit reads as 0 and **`exp ≡ 1` for every delta** — bit for bit the RT7
///     forgery (`exp ≡ 1` ⇒ an exactly uniform softmax regardless of the
///     scores) that `matches_spec` exists to refuse, now with a digest that
///     matches and a `matches_spec` that says yes.
///   * **debug**: the same shift PANICS *inside the verifier's accept/reject
///     predicate*, which is a crash on a prover-supplied input in a function
///     documented to fail closed by returning `false`.
///
/// The author's forgery corpus cannot express this: every gate in
/// `mod tests` above mutates table ENTRIES under a fixed, sane `cfg`
/// (`forged.int_tables[1][7] += 1`), and `cfg_mutations` moves fields by ±1.
/// None of them puts `digit_bits` past a shift boundary, so the flat table this
/// produces is never built.
///
/// REACHABILITY, stated honestly: the two deployed consumers do bound the cfg
/// upstream of this call — resident attention by
/// `resident::attn::sound::public_params_match_specs` (equality against
/// `wide_exp_tables_spec(dims)`), the training LM head by
/// `resident::model::sound::validate_exponent_rows` (`digit_bits ==
/// HEAD_WIDE_EXP_DIGIT_BITS`, `num_digits` in `4..=8`). So this is not a live
/// end-to-end forgery TODAY. It is the primitive's own stated defence being
/// false, on the crate boundary, for any third caller — the same shape as
/// `verify_wide_exp_matrix_given_exp_ext`'s own `pub(crate)` note and as the
/// fused-opening fix in this very batch ("a verifier entry point that is safe
/// only because of how its callers happen to sequence things is one careless
/// caller away from being unsafe").
#[cfg(test)]
mod redteam17_table_digest {
    use super::*;
    use crate::goldilocks::Goldilocks as B;

    /// The forged object a prover ships: a `cfg` whose `digit_bits` is past the
    /// shift boundary, and the degenerate tables `new` used to build for it.
    fn flat_forgery(digit_bits: u32, out_frac_bits: u32) -> WideExpTables<B> {
        let cfg = WideExpConfig { digit_bits, num_digits: 8, frac_bits: 16, out_frac_bits };
        let int_tables = vec![vec![1u64 << out_frac_bits]; cfg.num_digits as usize];
        let tables = int_tables.iter().map(|t| t.iter().map(|e| B::from(*e)).collect()).collect();
        WideExpTables { cfg, int_tables, tables }
    }

    /// **THE FIX, as the exposure states it.** ONE test rather than a
    /// profile-gated pair, because the two arms are the same obligation seen
    /// from two build configurations — and because a `#[cfg]`-gated `#[test]`
    /// pair breaks
    /// `tcb_scan::tests::the_auditor_crates_declared_and_executed_test_counts_reconcile`,
    /// which counts DECLARED `#[test]` lines against the ones libtest lists.
    ///
    /// Before the fix this was GREEN AS AN ATTACK in release (`matches_spec`
    /// returned `true` on the flat forgery, the digest agreed, and
    /// `exp_fixed_from_delta` returned `1.0` for every delta) and a PANIC in
    /// debug. Now it is the same assertions with the verdicts inverted, and the
    /// verdict is the same in both profiles.
    #[test]
    fn matches_spec_is_total_over_a_prover_supplied_digit_bits() {
        let forged = flat_forgery(64, 30);

        // (1) The validity predicate REFUSES, by returning `false` — in every
        // profile. It must not panic: a crash is not a refusal, and a debug
        // build used to crash here on `1u64 << 64`.
        let verdict = std::panic::catch_unwind(|| forged.matches_spec())
            .expect("`matches_spec` must be a predicate, not a panic, on any prover cfg");
        assert!(!verdict, "a `digit_bits = 64` config must be refused, not recomputed");

        // (2) …and the refusal is the CONFIG's, so it fires before anything is
        // built. Every field is checked, both ends of every range.
        for bad in [
            WideExpConfig { digit_bits: 0, num_digits: 8, frac_bits: 16, out_frac_bits: 30 },
            WideExpConfig { digit_bits: 64, num_digits: 8, frac_bits: 16, out_frac_bits: 30 },
            WideExpConfig { digit_bits: u32::MAX, num_digits: 8, frac_bits: 16, out_frac_bits: 30 },
            WideExpConfig { digit_bits: 8, num_digits: 0, frac_bits: 16, out_frac_bits: 30 },
            WideExpConfig { digit_bits: 8, num_digits: 65, frac_bits: 16, out_frac_bits: 30 },
            WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: 63, out_frac_bits: 30 },
            WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: 16, out_frac_bits: 0 },
            WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: 16, out_frac_bits: 63 },
        ] {
            assert!(!bad.is_admissible(), "{bad:?} must be inadmissible");
            let t = WideExpTables::<B> { cfg: bad, int_tables: vec![], tables: vec![] };
            assert!(!t.matches_spec(), "{bad:?} must be refused by `matches_spec`");
        }

        // (3) …and the honest neighbours are NOT refused, so (2) is a range and
        // not a blanket `false`.
        let honest = WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: 16, out_frac_bits: 30 };
        assert!(honest.is_admissible());
        assert!(WideExpTables::<B>::new(honest).matches_spec());
        for edge in [
            WideExpConfig { digit_bits: 1, num_digits: 64, frac_bits: 0, out_frac_bits: 1 },
            WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: 62, out_frac_bits: 62 },
        ] {
            assert!(edge.is_admissible(), "{edge:?} is inside every derived range");
            assert!(WideExpTables::<B>::new(edge).matches_spec(), "{edge:?} must build and verify");
        }

        // (4) THE PAYLOAD THAT IS NOW UNREACHABLE: the flat table's `exp ≡ 1`.
        // It is still what those bytes MEAN — the point is that no verifier
        // will evaluate them, because `matches_spec` refused at (1).
        let one = 1u64 << 30;
        assert!(
            (0..8).all(|j| forged.int_tables[j] == vec![one]),
            "control: the forgery really is the flat `exp ≡ 1` table"
        );
    }

    /// **THE ALLOCATION BOUND.** `matches_spec` used to call `new(self.cfg)`,
    /// which allocates `num_digits · 2^digit_bits` `u64` PLUS the field mirror,
    /// before any bound on either field was consulted — a ~100-byte forged
    /// `cfg` asked the verifier for gigabytes to terabytes. The bound is now
    /// [`WIDE_EXP_MAX_TABLE_ENTRIES`] and it is consulted FIRST.
    ///
    /// Deliberately arithmetic rather than executed at a hostile size: the
    /// point is that the refusal happens without the allocation, so executing
    /// it would defeat the test.
    ///
    /// **The fixtures moved with the 2^20 → 2^25 raise** and that is the point of
    /// re-reading them: `(digit_bits 20, num_digits 2)` used to be an over-bound
    /// case and is now an ADMITTED one, so it would have asserted its own
    /// fixture rather than the predicate. `(24, 3)` replaces it, just over the
    /// new ceiling. Note what the raise now ADMITS and must:
    /// `(digit_bits 25, num_digits 1)` is exactly `2^25`, the tabulated exp
    /// table's shape.
    #[test]
    fn the_spec_recomputation_cannot_be_made_to_allocate() {
        for (digit_bits, num_digits) in [(8u32, 1u32 << 20), (32, 8), (40, 1), (24, 3), (63, 1)] {
            let cfg = WideExpConfig { digit_bits, num_digits, frac_bits: 16, out_frac_bits: 30 };
            let entries = (num_digits as u128) << digit_bits;
            assert!(
                entries > WIDE_EXP_MAX_TABLE_ENTRIES as u128,
                "fixture: cfg={cfg:?} must be over the bound to be worth testing"
            );
            assert!(!cfg.is_admissible(), "cfg={cfg:?} asks for {entries} entries and must be refused");
            let t = WideExpTables::<B> { cfg, int_tables: vec![], tables: vec![] };
            assert!(!t.matches_spec(), "cfg={cfg:?} must be refused before it allocates");
        }
        // The largest DIGIT table set the tree builds is 2048 entries. The
        // tabulated table (`committed_wide_exp`) is the shape that sizes the
        // bound, and it needs the ceiling EXACTLY: 2^25.
        assert!(8u128 << 8 <= WIDE_EXP_MAX_TABLE_ENTRIES as u128);
        assert_eq!(
            1u64 << crate::committed_wide_exp::live_delta_bits(
                &crate::stark::layer_ext::attn_exp_cfg(6)
            )
            .expect("the production attention config must be tabulable"),
            WIDE_EXP_MAX_TABLE_ENTRIES,
            "the bound is the production tabulation's requirement, to the entry"
        );
    }

    /// **The ranges refuse nothing the tree builds.** A bound derived from the
    /// protocol is only right if every honest config clears it, so this walks
    /// the config list the rest of this module gates plus both call sites'
    /// derived shapes.
    #[test]
    fn the_admissible_ranges_refuse_nothing_the_tree_builds() {
        for cfg in super::tests::CONFIGS {
            assert!(cfg.is_admissible(), "a config the tree builds is refused: {cfg:?}");
        }
        // `stark::layer_ext::attn_exp_cfg` over every head shape it admits.
        for n_dim_vars in (0..=12).step_by(2) {
            assert!(crate::stark::layer_ext::attn_exp_cfg(n_dim_vars).is_admissible());
        }
        // `resident::model::faithful::lm_head_wide_exp_cfg`'s reachable shape:
        // `digit_bits = 8`, `num_digits = ceil(span_bits/8).max(4)` with
        // `span_bits < 62`, `frac_bits = field_finest_frac(..).max(1) <= 62`.
        for num_digits in 4..=8u32 {
            for frac_bits in 1..=62u32 {
                let cfg = WideExpConfig { digit_bits: 8, num_digits, frac_bits, out_frac_bits: 30 };
                assert!(cfg.is_admissible(), "an LM-head config is refused: {cfg:?}");
            }
        }
    }
}
