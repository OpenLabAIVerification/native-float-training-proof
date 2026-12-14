//! **SKELETON — the committed (non-revealing) softmax requant, for its SLOT
//! COUNT and nothing else.** Ships nothing, is wired into no prover, and is
//! deliberately not a proof system: it is the encoding, the honest witness, and
//! a checker that the encoding actually admits that witness. Its whole purpose is
//! that [`slots`] is *computed* rather than typed, so `DISCHARGE_FLOOR.md` §8.9's
//! "8 is DERIVED, if it is 16 requant doubles" stops being a guess.
//!
//! It reuses [`crate::committed_cast_lean::Slot`] verbatim, because the cost model
//! it feeds is that module's: one LogUp slot = one `slots × N` sum-check pass at
//! ~411 ns per slot-element, padded to a power of two.
//!
//! # What the deployed REVEAL arm does, and why the committed arm is different
//!
//! [`crate::stark::requant_ext`] reveals `z` (one field element per element) and
//! the verifier *derives* `q = round_div(centre(z), D_row)`. Two obligations are
//! therefore UNREPRESENTABLE there and its own comments say so: the remainder
//! range `2|r| ≤ D`, and the `k·p` alias (`q_ok`'s uniqueness cap, demoted to a
//! prover-side completeness assert).
//!
//! **Committing `z` brings both back.** `q` becomes a committed column and
//! `z = q·D + r` an imposed field identity, so:
//!
//! * `2|r| ≤ D` must be proven — and `D` is row-varying, so it is a two-sided
//!   bound against a public row-constant, not a fixed-width range;
//! * the field identity only implies the INTEGER one while `|q|·D + |r| < p/2`.
//!   With the deployed cap `|q| < 2^(out_frac+24) = 2^42` and `D ≤ 2^32` the
//!   product reaches `2^74 ≫ p`, so **`DISCHARGE_FLOOR.md` §8.4's line "`|z|<p/2`
//!   … implied by the two above plus the identity" is FALSE as written.** That is
//!   the old R3 in its committed form, and it is the one thing that can force 16.
//!
//! [`QCap`] is the fork. [`QCap::Tight`] pins `|q| < 2^(62−d_max_bits)`, a fixed
//! width, which makes the wrap unreachable for free; it is a strict tightening of
//! the accepted set, and it is **no tighter than the deployed prover's own
//! completeness assert** `2|q|D + D < p`, so any shape the reveal prover can run
//! the committed arm can too. [`QCap::Loose`] keeps `out_frac + Q_INT_BITS` and
//! pays a row-varying slack column instead — 63 bits, 4 limbs, and that is what
//! doubles the family.
//!
//! Ties: `round_div_i128` rounds half TOWARD ZERO, and `2|r| ≤ D` alone admits
//! BOTH representatives at an exact tie (`2|r| = D`), i.e. a free 1-ulp output for
//! the prover. Pinning it is an is-zero gadget on the slack (`t_inv`): one extra
//! committed column, two extra zero-check terms, **zero LogUp slots**. See
//! [`ReqLayout::tie_inv_col`].
//!
//! # The tie pin needs the sign of `q`, and that changed `q`'s encoding
//!
//! "Ties toward zero" is **`2|r| = D ⟹ q·r ≥ 0`** — the honest representative is
//! the one with the smaller `|q|`, and at a tie the two candidates differ by one
//! in `q` with opposite remainder signs, so exactly one of them has
//! `sgn q = sgn r`. (Only AT a tie: off it the pair is unique and round-to-nearest
//! quite normally returns `q < 0` with `r > 0`.) An
//! is-zero gadget on `t` alone gives you `iz`, and `iz·sgn_r = 0` *does* pin the
//! tie — but it pins it to **half toward −∞**, a DIFFERENT rounding from the one
//! `stark::requant_ext` deploys. Matching the deployed rule needs `sgn q`, and the
//! OFFSET encoding of `q` this skeleton started with deliberately has none.
//!
//! So `q` is committed sign–magnitude here. That is **limb-neutral** at every
//! shape in the design table — `|q| < 2^q_bits` is `q_bits` bits where the offset
//! form needs `q_bits + 1` — and it pays for itself twice over, because the
//! `Loose` arm's `uniq_slack` column is `⌊(p−D)/(2D)⌋ − |q|` and `|q|` is likewise
//! unrepresentable in the offset form. The true price of the tie pin is therefore
//! **+2 columns (`sgn_q`, `t_inv`), 2 zero-check terms at degrees 3 and 4, and 0
//! slots** — not the +1 column the paragraph above estimated.
//!
//! [`RemForm::TwoSided`] has no `sgn_r` either, so it cannot host the deployed tie
//! rule without a second is-zero gadget on `u·v`. It is left UNPINNED and
//! [`check_witness`] says so; `SignMag` is what is deployed.
//!
//! # What [`check_witness`] may and may not do
//!
//! It imposes only what a VERIFIER can impose on committed columns: LogUp ranges,
//! affine recompositions, booleanity, and field identities mod `p`. It does NOT
//! re-run [`round_div`] and it does NOT check `|q·D| + |r| < p/2` numerically —
//! those two are exactly the obligations the reveal arm gets for free and the
//! committed arm has to buy, so a checker that helped itself to them would report
//! this encoding sound while both holes were open. It did, until 2026-09-01.

use crate::committed_cast_lean::Slot;

/// `Q_INT_BITS`, restated here so the skeleton has no prover-crate dependency.
/// Must equal [`crate::stark::requant_ext::Q_INT_BITS`]; asserted in the tests.
pub const Q_INT_BITS: u32 = 24;

/// The Goldilocks modulus as a `u128`.
pub const P_U128: u128 = 18_446_744_069_414_584_321u128;

/// How the remainder's two-sided bound `2|r| ≤ D` is encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RemForm {
    /// Sign–magnitude: commit `sgn_r` and `m = |r|`, range `m` and the slack
    /// `t = D − 2m ≥ 0`. Costs one boolean column and a degree-2 zero-check term
    /// (`r = (1−2·sgn)·m`), and NO slot for either.
    SignMag,
    /// Offset by the public row-constant: `u = 2r + D ≥ 0` and `v = D − 2r ≥ 0`,
    /// both affine in the committed `r`. No sign column, no degree-2 term — but
    /// both quantities reach `2D`, i.e. two bits wider than `SignMag`'s `m`.
    TwoSided,
}

/// How the quotient magnitude is capped — the fork that decides 8 vs 16.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QCap {
    /// `|q| < 2^(63 − d_max_bits)`, a FIXED width chosen so `|q|·D + |r| ≤ (p−1)/2`
    /// holds by construction and the committed identity is the integer one. It is
    /// **exactly** the deployed prover's own completeness assert `2|q|D + D < p`
    /// evaluated at the worst-case `D = 2^d_max_bits`, so it refuses no shape the
    /// reveal prover can run (`the_tight_cap_is_the_deployed_completeness_assert`).
    Tight,
    /// The deployed `|q| < 2^(out_frac + Q_INT_BITS)`, which does not close the
    /// wrap, plus a row-varying uniqueness slack `s = ⌊(p−D)/(2D)⌋ − |q| ≥ 0`.
    /// `s` is up to `(p−1)/2`, so it is a 63-bit range decomposition.
    Loose,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReqParams {
    /// The output's fractional scale. Deployed attention: `attn_frac = 18`.
    pub out_frac: u32,
    /// `D ≤ 2^d_max_bits`, from `stark::wide_exp_ext::denominator_ceiling` =
    /// `cols << out_frac_bits`. Reference shape (`cols = 2^12`, `out_frac_bits
    /// = 20`): **32**.
    pub d_max_bits: u32,
    /// Width of the shared step-wide range table. The cast's `SITE_RANGE_BITS`
    /// is 16 and `LeanParams::supported` admits 10..=20.
    pub range_bits: u32,
    pub rem: RemForm,
    pub qcap: QCap,
}

/// The deployed attention softmax requant, on the reference shape.
pub const DEPLOYED: ReqParams = ReqParams {
    out_frac: 18,
    d_max_bits: 32,
    range_bits: 16,
    rem: RemForm::SignMag,
    qcap: QCap::Tight,
};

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

/// Bits needed to hold every integer in `[0, hi]`.
fn bits_for(hi: u128) -> u32 {
    128 - hi.leading_zeros()
}

/// Does `|q| < 2^q_bits` together with `D ≤ 2^d_max_bits` keep the committed
/// field identity `z = q·D + r` an INTEGER identity?
///
/// `|z| ≤ (2^q_bits − 1)·2^d_max_bits + 2^(d_max_bits−1)`; two admissible integer
/// solutions differ by at most twice that, so `Δ ≡ 0 (mod p)` forces `Δ = 0`
/// exactly while the bound is `≤ (p−1)/2`.
fn wrap_closed(q_bits: u32, d_max_bits: u32) -> bool {
    if q_bits == 0 || q_bits + d_max_bits > 100 {
        return false;
    }
    let hi = ((1u128 << q_bits) - 1) * (1u128 << d_max_bits) + (1u128 << (d_max_bits - 1));
    hi <= (P_U128 - 1) / 2
}

impl ReqParams {
    /// `10..=20` matches the cast's shared table; `d_max_bits ≤ 61` keeps the
    /// `u128` products honest; `Tight` needs a cap wide enough to exist.
    pub fn supported(&self) -> bool {
        (10..=20).contains(&self.range_bits)
            && (1..=61).contains(&self.d_max_bits)
            && self.out_frac <= 37
            && self.q_bits() >= 1
            && self.q_bits() < 63
    }

    /// The magnitude cap actually enforced: `|q| < 2^q_bits`.
    ///
    /// `Tight` is the LARGEST width that closes the wrap, found by search rather
    /// than by the tempting closed form `63 − d_max_bits`. **That closed form is
    /// wrong**, and the skeleton's own gate caught it: Goldilocks is
    /// `2^64 − 2^32 + 1`, so `(p−1)/2 = 2^63 − 2^31`, and the missing `2^31`
    /// costs a bit at every `d_max_bits` where `2^(d_max_bits−1)` does not cover
    /// it — i.e. everywhere below 32. At the deployed `d_max_bits = 32` the two
    /// agree (31), which is exactly why a hand derivation would have shipped it.
    pub fn q_bits(&self) -> u32 {
        match self.qcap {
            QCap::Tight => (1..63).rev().find(|&qb| wrap_closed(qb, self.d_max_bits)).unwrap_or(0),
            QCap::Loose => self.out_frac + Q_INT_BITS,
        }
    }

    /// Does the enforced cap make the committed field identity the INTEGER one?
    ///
    /// `|z| = |q·D + r| ≤ (2^q_bits − 1)·2^d_max_bits + 2^(d_max_bits−1)`, and two
    /// admissible integer solutions differ by at most twice that, so `Δ = 0` is
    /// forced exactly while the bound is `≤ (p−1)/2`. Getting this `−1` wrong is
    /// worth a whole bit of `q`, which at `d_max_bits = 32` is the difference
    /// between matching the deployed prover's assert and being tighter than it.
    pub fn wrap_closed_by_cap(&self) -> bool {
        wrap_closed(self.q_bits(), self.d_max_bits)
    }

    /// `q` is committed SIGN–MAGNITUDE: these are `|q| ∈ [0, 2^q_bits)`'s limbs,
    /// and `sgn_q` is a boolean column ([`ReqLayout::sgn_q_col`]).
    ///
    /// It was an OFFSET form (`q + 2^q_bits`, `q_bits + 1` bits, no sign column)
    /// until the tie pin needed `sgn q` and the `Loose` slack needed `|q|`. The
    /// swap costs nothing in limbs — one bit narrower, one boolean column wider —
    /// and `the_sign_magnitude_q_is_limb_neutral` sweeps the design space to say so.
    pub fn q_limb_bits(&self) -> Vec<u32> {
        split_widths(self.q_bits(), self.range_bits)
    }

    /// `s = ⌊(p−D)/(2D)⌋ − |q| ≥ 0`, present only under [`QCap::Loose`]. `D = 1`
    /// makes it ~`p/2`, so it is a full 63-bit decomposition.
    pub fn uniq_slack_limb_bits(&self) -> Vec<u32> {
        match self.qcap {
            QCap::Tight => Vec::new(),
            QCap::Loose => split_widths(bits_for(P_U128 / 2), self.range_bits),
        }
    }

    /// The two range-decomposed quantities of the remainder bound, as
    /// `(name, bit width)`.
    pub fn rem_quantities(&self) -> Vec<(&'static str, u32)> {
        let db = self.d_max_bits;
        match self.rem {
            // m = |r| ≤ ⌊D/2⌋ ≤ 2^(db−1)  → db bits (the endpoint is inclusive).
            // t = D − 2m ∈ [0, D],  D ≤ 2^db → db+1 bits.
            RemForm::SignMag => vec![("m=|r|", db), ("t=D-2|r|", db + 1)],
            // u = 2r + D ∈ [0, 2D],  v = D − 2r ∈ [0, 2D],  2D ≤ 2^(db+1) → db+2.
            RemForm::TwoSided => vec![("u=2r+D", db + 2), ("v=D-2r", db + 2)],
        }
    }
}

/// Which committed column each range slot reads. Columns are laid out in this
/// order; `z` and `r`/`q` themselves are recomposed from limbs or are affine, so
/// only the limbs and the two gadget columns are committed data.
#[derive(Clone, Debug)]
pub struct ReqLayout {
    /// `(label, base column, limb widths)`, in slot order.
    pub groups: Vec<(&'static str, usize, Vec<u32>)>,
    /// The committed `z` column (the argument's whole point — it replaces the
    /// reveal). Not range-checked: its bound follows from the identity.
    pub z_col: usize,
    /// `sgn_r ∈ {0,1}`, present only for [`RemForm::SignMag`]. Booleanity is a
    /// zero-check term, not a slot.
    pub sgn_col: Option<usize>,
    /// `sgn_q ∈ {0,1}` — `q = (1 − 2·sgn_q)·|q|`. Needed by the tie pin and by
    /// the `Loose` arm's `uniq_slack` tie; see the module doc.
    pub sgn_q_col: usize,
    /// The is-zero witness `t^-1` (or 0) that pins `round_div`'s ties-toward-zero.
    /// Zero slots. `None` for [`RemForm::TwoSided`], which has no `sgn_r` to pin
    /// against — see the module doc.
    pub tie_inv_col: Option<usize>,
    pub n_cols: usize,
}

pub fn layout(p: &ReqParams) -> ReqLayout {
    let mut n = 0usize;
    let z_col = n;
    n += 1;
    let mut groups: Vec<(&'static str, usize, Vec<u32>)> = Vec::new();
    let mut push = |label: &'static str, ws: Vec<u32>, n: &mut usize| {
        if !ws.is_empty() {
            groups.push((label, *n, ws.clone()));
            *n += ws.len();
        }
    };
    push("q", p.q_limb_bits(), &mut n);
    push("uniq_slack", p.uniq_slack_limb_bits(), &mut n);
    for (label, bits) in p.rem_quantities() {
        push(label, split_widths(bits, p.range_bits), &mut n);
    }
    let sgn_q_col = n;
    n += 1;
    let sgn_col = (p.rem == RemForm::SignMag).then(|| {
        let c = n;
        n += 1;
        c
    });
    let tie_inv_col = (p.rem == RemForm::SignMag).then(|| {
        let c = n;
        n += 1;
        c
    });
    ReqLayout { groups, z_col, sgn_col, sgn_q_col, tie_inv_col, n_cols: n }
}

// ---------------------------------------------------------------------------
// Goldilocks arithmetic, in `u128`. The committed identity is a FIELD identity —
// checking it over `i128` is what hid R3 — so the checker needs mod-`p` mul/add
// and one inversion for the is-zero witness. Nine lines, and no prover-crate
// dependency: `stark::requant_ext`'s own `P_U128` is asserted equal in the tests.
// ---------------------------------------------------------------------------

#[inline]
pub fn fp(v: i128) -> u128 {
    v.rem_euclid(P_U128 as i128) as u128
}
#[inline]
fn fmul(a: u128, b: u128) -> u128 {
    (a % P_U128) * (b % P_U128) % P_U128
}
#[inline]
fn fsub(a: u128, b: u128) -> u128 {
    (a + P_U128 - b % P_U128) % P_U128
}

/// `a^-1 mod p`, by Fermat. `0` maps to `0` — the is-zero witness's convention.
pub fn finv(a: u128) -> u128 {
    let (mut b, mut e, mut acc) = (a % P_U128, P_U128 - 2, 1u128);
    if b == 0 {
        return 0;
    }
    while e > 0 {
        if e & 1 == 1 {
            acc = fmul(acc, b);
        }
        b = fmul(b, b);
        e >>= 1;
    }
    acc
}

/// **The number this module exists to print.** Same convention as
/// [`crate::committed_cast_lean::slots`]: one [`Slot::Range`] per limb, padded
/// with [`Slot::Pad`] to a power of two, and the distinct widths in use.
///
/// There is no [`Slot::Fold`] here: the requant has no alphabet, only ranges.
pub fn slots(p: &ReqParams) -> (Vec<Slot>, Vec<u32>) {
    let lay = layout(p);
    let mut s: Vec<Slot> = Vec::new();
    let mut widths: Vec<u32> = Vec::new();
    for (_, base, ws) in &lay.groups {
        for (j, &b) in ws.iter().enumerate() {
            if !widths.contains(&b) {
                widths.push(b);
            }
            s.push(Slot::Range(base + j, b));
        }
    }
    widths.sort_unstable();
    let pad_bits = widths[0];
    while !s.len().is_power_of_two() {
        s.push(Slot::Pad(pad_bits));
    }
    (s, widths)
}

/// Raw (pre-pad) and padded slot counts.
pub fn slot_counts(p: &ReqParams) -> (usize, usize) {
    let lay = layout(p);
    let raw: usize = lay.groups.iter().map(|(_, _, ws)| ws.len()).sum();
    (raw, raw.next_power_of_two())
}

// ---------------------------------------------------------------------------
// The honest witness, and the check that the encoding admits it.
//
// This is what makes the count above a measurement of an ENCODING rather than
// arithmetic on a napkin: if a width is one bit short, or the tie rule has no
// representation, `check_witness` says so.
// ---------------------------------------------------------------------------

/// `round_div_i128` — the deployed protocol division, ties toward zero. Copied
/// (7 lines) rather than imported so the skeleton does not pull the prover
/// crate; `tie_rule_matches_deployed` asserts they agree.
pub fn round_div(n: i128, d: i128) -> i128 {
    let q = n / d;
    let r = n - q * d;
    let two_r = 2 * r;
    if two_r > d {
        q + 1
    } else if two_r < -d {
        q - 1
    } else {
        q
    }
}

/// The honest committed witness for one instance: `cols[c][i]` as `i128`
/// (the field embedding is not what is under test here — the widths are).
pub struct ReqWitness {
    pub cols: Vec<Vec<i128>>,
}

/// Build the honest witness. `z[i]` is the scaled numerator (what the reveal arm
/// reveals); `d[row]` the public per-row denominator; `cols_per_row` the row
/// stride. `None` exactly where an honest prover cannot proceed — which is the
/// answer this module wants when a width is too small.
pub fn build_witness(
    p: &ReqParams,
    z: &[i128],
    d: &[u128],
    cols_per_row: usize,
) -> Option<ReqWitness> {
    if !p.supported() || cols_per_row == 0 || z.len() != d.len() * cols_per_row {
        return None;
    }
    let lay = layout(p);
    let mut cols = vec![Vec::with_capacity(z.len()); lay.n_cols];
    let qcap = 1i128 << p.q_bits();
    for (i, &zi) in z.iter().enumerate() {
        let dd = d[i / cols_per_row];
        if dd == 0 || dd > (1u128 << p.d_max_bits) {
            return None;
        }
        let di = dd as i128;
        let q = round_div(zi, di);
        let r = zi - q * di;
        if q.abs() >= qcap {
            return None; // the cap this encoding enforces
        }
        // The identity must be the INTEGER one: |z| ≤ (p−1)/2.
        if zi.unsigned_abs() > (P_U128 - 1) / 2 {
            return None;
        }
        cols[lay.z_col].push(zi);
        // `t = 0` is the tie; the is-zero witness is the FIELD element `t^-1`, or
        // 0 at the tie itself. `check_witness` imposes `t·(1 − t·ti) = 0`, which
        // is what forces `1 − t·ti` to be the is-zero INDICATOR rather than a
        // number the prover picks.
        let m = r.abs();
        let t = di - 2 * m;
        if let Some(c) = lay.tie_inv_col {
            cols[c].push(finv(fp(t)) as i128);
        }
        cols[lay.sgn_q_col].push(i128::from(q < 0));
        if let Some(c) = lay.sgn_col {
            cols[c].push(i128::from(r < 0));
        }
        for (label, base, ws) in &lay.groups {
            let v: u128 = match *label {
                "q" => q.unsigned_abs(),
                "uniq_slack" => {
                    let qmax = (P_U128 - dd) / (2 * dd);
                    let qm = q.unsigned_abs();
                    if qm > qmax {
                        return None; // the deployed prover's own completeness assert
                    }
                    qmax - qm
                }
                "m=|r|" => m as u128,
                "t=D-2|r|" => {
                    if t < 0 {
                        return None;
                    }
                    t as u128
                }
                "u=2r+D" => {
                    let u = 2 * r + di;
                    if u < 0 {
                        return None;
                    }
                    u as u128
                }
                "v=D-2r" => {
                    let v = di - 2 * r;
                    if v < 0 {
                        return None;
                    }
                    v as u128
                }
                _ => unreachable!("unknown group"),
            };
            let mut rest = v;
            for (j, &w) in ws.iter().enumerate() {
                cols[base + j].push((rest & ((1u128 << w) - 1)) as i128);
                rest >>= w;
            }
            if rest != 0 {
                return None; // THE point of the exercise: a width one bit short
            }
        }
    }
    Some(ReqWitness { cols })
}

/// The constraint set, as knobs — so an adversary can be run against the encoding
/// **as it stood** and against the encoding as it stands.
///
/// `q_bits` is the enforced magnitude cap; `uniq_slack` ties `s + |q| = ⌊(p−D)/2D⌋`;
/// `tie_pin` imposes `q·r ≥ 0`. Anything not listed here (the ranges, the
/// recompositions, `2|r| ≤ D`, and the mod-`p` identity) is always imposed.
#[derive(Clone, Copy, Debug)]
pub struct Imposed {
    pub q_bits: u32,
    pub uniq_slack: bool,
    pub tie_pin: bool,
}

impl Imposed {
    pub fn of(p: &ReqParams) -> Self {
        Imposed {
            q_bits: p.q_bits(),
            uniq_slack: p.qcap == QCap::Loose,
            tie_pin: p.rem == RemForm::SignMag,
        }
    }
}

/// **EVERY quotient the constraint set admits for one element.** The honest one is
/// `round_div(z, d)`; anything else in this list is a wrong output the prover may
/// choose for free.
///
/// This is the executed adversary's engine, and it is an ENUMERATION, not an
/// estimate: the field identity `z ≡ q·D + r (mod p)` means `q·D + r = z + k·p`
/// for some integer `k`, and `|q·D + r| ≤ 2^q_bits·D` bounds `|k|`, so the whole
/// solution set is a short sweep over `k`.
pub fn admissible_quotients(im: &Imposed, z: i128, d: u128) -> Vec<i128> {
    let di = d as i128;
    let cap = 1i128 << im.q_bits;
    let qmax = ((P_U128 - d) / (2 * d)) as i128;
    // |z + k·p| ≤ |q|·D + |r| ≤ 2^q_bits·D, so |k| ≤ (2^q_bits·D + |z|)/p + 1.
    // 2^42 · 2^32 = 2^74 — the widest product here, and why this is `i128`.
    let reach = cap.saturating_mul(di).saturating_add(z.abs());
    let kmax = reach / P_U128 as i128 + 1;
    let mut out = Vec::new();
    for k in -kmax..=kmax {
        let Some(n) = (P_U128 as i128).checked_mul(k).and_then(|kp| kp.checked_add(z)) else {
            continue;
        };
        // The two candidates straddling n/D; either may be the one with 2|r| ≤ D.
        let base = n.div_euclid(di);
        for q in [base, base + 1] {
            let r = n - q * di;
            if 2 * r.abs() > di || q.abs() >= cap {
                continue;
            }
            if im.uniq_slack && q.unsigned_abs() > qmax as u128 {
                continue;
            }
            // Ties toward zero, and ONLY at a tie: `2|r| = D ⟹ q·r ≥ 0`.
            // Off a tie the pair is already unique, and round-to-NEAREST there
            // legitimately gives `q` and `r` opposite signs (`z = −23·D + 18e6`
            // is the nearest multiple from below) — a blanket `q·r ≥ 0` would
            // reject honest witnesses. `check_witness` gates the same way, via
            // the is-zero indicator `iz`.
            if im.tie_pin && 2 * r.abs() == di && q * r < 0 {
                continue;
            }
            if !out.contains(&q) {
                out.push(q);
            }
        }
    }
    out.sort_unstable();
    out
}

/// Verify the ENCODING on the witness — only what a verifier could impose on
/// committed columns: LogUp ranges, affine recompositions, booleanity, and field
/// identities mod `p`.
///
/// It deliberately does NOT re-run [`round_div`] and does NOT check
/// `|q·D| + |r| < p/2` numerically. Both were here until 2026-09-01, and both are
/// obligations the REVEAL arm gets for free — helping itself to them is how a
/// checker reports an encoding sound while R3 and the tie are open.
pub fn check_witness(
    p: &ReqParams,
    w: &ReqWitness,
    z: &[i128],
    d: &[u128],
    cols_per_row: usize,
) -> Result<(), String> {
    let lay = layout(p);
    let (sl, _) = slots(p);
    for s in &sl {
        if let Slot::Range(c, bits) = *s {
            for (i, &v) in w.cols[c].iter().enumerate() {
                if v < 0 || (v as u128) >= (1u128 << bits) {
                    return Err(format!("col {c} elem {i} = {v} outside {bits} bits"));
                }
            }
        }
    }
    let recompose = |label: &str, i: usize| -> u128 {
        let (_, base, ws) = lay.groups.iter().find(|(l, _, _)| *l == label).expect("group");
        let (mut acc, mut sh) = (0u128, 0u32);
        for (j, &b) in ws.iter().enumerate() {
            acc |= (w.cols[base + j][i] as u128) << sh;
            sh += b;
        }
        acc
    };
    let qcap = 1i128 << p.q_bits();
    let boolean = |v: i128| v == 0 || v == 1;
    for i in 0..z.len() {
        let dd = d[i / cols_per_row];
        let di = dd as i128;
        // `q` is SIGN–MAGNITUDE: |q| from the limbs, sign from its own column.
        let mq = recompose("q", i) as i128;
        let sgn_q = w.cols[lay.sgn_q_col][i];
        if !boolean(sgn_q) {
            return Err(format!("elem {i}: sgn_q not boolean"));
        }
        let q = (1 - 2 * sgn_q) * mq;
        if mq >= qcap {
            return Err(format!("elem {i}: |q| escapes its own cap"));
        }
        // The upstream tie: the committed `z` column IS the claimed numerator.
        if w.cols[lay.z_col][i] != z[i] {
            return Err(format!("elem {i}: z column disagrees"));
        }
        // `r`, from the committed remainder columns — NOT from `z − q·D`, which
        // would make the identity below true by construction.
        let r: i128 = match p.rem {
            RemForm::SignMag => {
                let m = recompose("m=|r|", i) as i128;
                let t = recompose("t=D-2|r|", i) as i128;
                let sgn = w.cols[lay.sgn_col.expect("sgn")][i];
                if !boolean(sgn) {
                    return Err(format!("elem {i}: sgn not boolean"));
                }
                if t != di - 2 * m {
                    return Err(format!("elem {i}: slack identity broken"));
                }
                // THE TIE PIN. `iz = 1 − t·t_inv` is the is-zero indicator of `t`,
                // and `t·iz = 0` is what forces it to be one (it cannot be 1 while
                // `t ≠ 0`, and at `t = 0` it is 1 whatever `t_inv` says). Then
                // `iz·|q|·(sgn_q − sgn_r) = 0` is `q·r ≥ 0` restricted to ties,
                // which is exactly ties-toward-zero. Degrees 3 and 4.
                let ti = fp(w.cols[lay.tie_inv_col.expect("t_inv")][i]);
                let iz = fsub(1, fmul(fp(t), ti));
                if fmul(fp(t), iz) != 0 {
                    return Err(format!("elem {i}: is-zero gadget broken (t·iz ≠ 0)"));
                }
                if fmul(iz, fmul(fp(mq), fp(sgn_q - sgn))) != 0 {
                    return Err(format!("elem {i}: tie resolved away from zero"));
                }
                (1 - 2 * sgn) * m
            }
            RemForm::TwoSided => {
                // No `sgn_r`, so no tie pin — see the module doc. `u + v = 2D`
                // plus the two ranges is the whole remainder bound.
                let u = recompose("u=2r+D", i) as i128;
                let v = recompose("v=D-2r", i) as i128;
                if u + v != 2 * di {
                    return Err(format!("elem {i}: two-sided identities broken"));
                }
                if (u - di) % 2 != 0 {
                    return Err(format!("elem {i}: u is not 2r + D for any integer r"));
                }
                (u - di) / 2
            }
        };
        if 2 * r.abs() > di {
            return Err(format!("elem {i}: remainder bound violated"));
        }
        // **THE FIELD IDENTITY** — `z ≡ q·D + r (mod p)`, not over the integers.
        // Whether it *implies* the integer one is what the cap has to buy, and
        // `admissible_quotients` counts what it costs when it does not.
        if fp(z[i]) != fp(q * di + r) {
            return Err(format!("elem {i}: z ≢ q·D + r (mod p)"));
        }
        // `Loose`'s uniqueness slack, TIED — `s + |q| = ⌊(p−D)/2D⌋`. Unconstrained
        // it is a column that is paid for and proves nothing, which is what it was.
        if p.qcap == QCap::Loose {
            let s = recompose("uniq_slack", i);
            if s + mq as u128 != (P_U128 - dd) / (2 * dd) {
                return Err(format!("elem {i}: uniqueness slack does not tie to |q|"));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
