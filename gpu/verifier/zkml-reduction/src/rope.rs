//! **THE PUBLIC RoPE CONFIG** — the auditor's half of `zkml_proto::rope`.
//!
//! `RopeConfig` is a PUBLIC BLOCK CONSTANT: both sides derive the (cos, sin)
//! tables from it by one deterministic function, and
//! `resident::model::sound::validate_exponent_rows` recomputes the prover's
//! declared tables from it rather than accepting them. That makes it a statement
//! type, not a witness type — it names no prover handle and its whole impl is
//! `S` (shared spec), so the type and its methods cross whole and
//! `zkml_proto::rope` re-exports them under the old paths.
//!
//! What STAYED in `zkml-proto`: `swap_pairs` / `rope_apply` (witness builders)
//! and the BN254-era `prove` / `verify` pair.

use crate::fp8::Fp8;
use crate::matmul::Matrix;
use crate::scale::FP8_PRODUCT_FRAC_BITS;
use ark_ff::PrimeField;
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// **THE f64 CENSUS COUNTERS.** `PCS_POSEIDON_SPIKE` §1.4 costed the verifier's
/// soft-float work structurally; these MEASURE it, and they are what gates the
/// redundancy from coming back.
///
/// THREAD-LOCAL, not a global registry, for two reasons. It is free (a `Cell`
/// get/set next to a libm `cos`), and it is deterministic inside a parallel test
/// binary — a process-global counter reads whatever every other test thread is
/// also doing, which is exactly how the first version of this gate failed.
/// Everything the counters see runs synchronously on the caller's thread:
/// `tables_and_frac` has no `rayon` in it and `spec` calls it inline.
pub mod census {
    use std::cell::Cell;
    thread_local! {
        pub(super) static POWF: Cell<u64> = const { Cell::new(0) };
        pub(super) static COS: Cell<u64> = const { Cell::new(0) };
        pub(super) static SIN: Cell<u64> = const { Cell::new(0) };
        pub(super) static SWEEPS: Cell<u64> = const { Cell::new(0) };
    }
    /// `(powf, cos, sin, grid sweeps)` on THIS thread since the process started.
    pub fn snapshot() -> (u64, u64, u64, u64) {
        (
            POWF.with(Cell::get),
            COS.with(Cell::get),
            SIN.with(Cell::get),
            SWEEPS.with(Cell::get),
        )
    }
    /// `snapshot()` minus an earlier one, componentwise.
    pub fn since(a: (u64, u64, u64, u64)) -> (u64, u64, u64, u64) {
        let b = snapshot();
        (b.0 - a.0, b.1 - a.1, b.2 - a.2, b.3 - a.3)
    }
}

#[inline]
fn bump(c: &'static std::thread::LocalKey<Cell<u64>>, n: u64) {
    c.with(|v| v.set(v.get() + n));
}

/// The frac a quantized table entry carries, 0 for the entries the frac sweep
/// skips (zero mantissa, or a non-negative dyadic exponent — neither can raise
/// a max that starts at 0).
fn frac_of((_, m, k): (bool, u32, i32)) -> u32 {
    if m != 0 && k < 0 {
        (-k) as u32
    } else {
        0
    }
}

/// Quantization grid for the public cos/sin tables. `Fp8` matches the
/// legacy FP8-everywhere pipeline; `Bf16` is the mixed-precision stream
/// (8-bit mantissa rotations — the industry-faithful choice).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeTableFormat {
    Fp8,
    Bf16,
    /// Statement v1.3 only (spec 10.12): the same grids, each entry correctly
    /// rounded from libm-free kernels with a per-entry margin ([`cr`]).
    Fp8Cr,
    Bf16Cr,
}

impl RopeTableFormat {
    /// The grid the entries are rounded to.
    fn grid(self) -> RopeTableFormat {
        match self {
            RopeTableFormat::Fp8 | RopeTableFormat::Fp8Cr => RopeTableFormat::Fp8,
            RopeTableFormat::Bf16 | RopeTableFormat::Bf16Cr => RopeTableFormat::Bf16,
        }
    }
    fn is_cr(self) -> bool {
        matches!(self, RopeTableFormat::Fp8Cr | RopeTableFormat::Bf16Cr)
    }
}

/// **LIBM-FREE f64 KERNELS** for the correctly rounded RoPE tables (spec v1.3
/// 10.12). Only IEEE `+ - * /`, `round` and bit operations, so every platform
/// gets the same bits. Each entry is then CERTIFIED: the grid rounding of
/// `v - E` and of `v + E` must agree, with `E` = [`err_bound`] far above the
/// kernels' error, so the rounding of the exact real value is that code.
pub mod cr {
    const LN2_HI: f64 = 6.931_471_803_691_238_164_90e-1;
    const LN2_LO: f64 = 1.908_214_929_270_587_700_02e-10;
    const INV_LN2: f64 = 1.442_695_040_888_963_387_00;
    const PIO2_1: f64 = 1.570_796_326_734_125_614_17;
    const PIO2_2: f64 = 6.077_100_506_303_965_976_60e-11;
    const PIO2_3: f64 = 2.022_266_248_711_166_455_80e-21;
    const INV_PIO2: f64 = 6.366_197_723_675_813_824_33e-1;

    /// Natural log of a normal finite `x > 0`; atanh series on `[sqrt(1/2), sqrt(2))`.
    pub fn ln(x: f64) -> Option<f64> {
        if !(x.is_finite() && x >= f64::MIN_POSITIVE) {
            return None;
        }
        let bits = x.to_bits();
        let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023;
        let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
        if m > std::f64::consts::SQRT_2 {
            m *= 0.5;
            e += 1;
        }
        let s = (m - 1.0) / (m + 1.0);
        let s2 = s * s;
        let mut p = 0.0;
        for j in (0..24).rev() {
            p = p * s2 + 1.0 / (2 * j + 1) as f64;
        }
        let ef = e as f64;
        Some(ef * LN2_HI + (ef * LN2_LO + 2.0 * s * p))
    }

    /// `e^y` for `|y| < 700`; Cody-Waite by `ln 2`, Taylor to degree 27.
    pub fn exp(y: f64) -> Option<f64> {
        if !(y.is_finite() && y.abs() < 700.0) {
            return None;
        }
        let k = (y * INV_LN2).round();
        let r = (y - k * LN2_HI) - k * LN2_LO;
        let mut p = 1.0;
        for j in (1..=27).rev() {
            p = 1.0 + p * r / j as f64;
        }
        Some(p * f64::from_bits(((k as i64 + 1023) as u64) << 52))
    }

    /// `(sin x, cos x)` for `|x| < 2^20`; 3-part `pi/2` reduction (each part
    /// 33 bits, so `k * part` is exact), Taylor to degree 27 on `|r| <= pi/4`.
    pub fn sin_cos(x: f64) -> Option<(f64, f64)> {
        if !(x.is_finite() && x.abs() < 1_048_576.0) {
            return None;
        }
        let k = (x * INV_PIO2).round();
        let r = ((x - k * PIO2_1) - k * PIO2_2) - k * PIO2_3;
        let r2 = r * r;
        let (mut ps, mut pc) = (1.0, 1.0);
        for j in (1..=13).rev() {
            ps = 1.0 - ps * r2 / ((2 * j) * (2 * j + 1)) as f64;
            pc = 1.0 - pc * r2 / ((2 * j - 1) * (2 * j)) as f64;
        }
        let (sr, cr) = (r * ps, pc);
        Some(match (k as i64).rem_euclid(4) {
            0 => (sr, cr),
            1 => (cr, -sr),
            2 => (-sr, -cr),
            _ => (-cr, sr),
        })
    }

    /// Absolute error bound of a kernel `sin`/`cos` at this angle: 16x the
    /// analysis (inv_freq relative error <= 2^-47 from `ln`, angle rounding
    /// 2^-53, kernel <= 2^-52).
    pub fn err_bound(angle: f64) -> f64 {
        if angle == 0.0 {
            return 0.0;
        }
        angle.abs() * (1.0 / 17_592_186_044_416.0) + 1.0 / 281_474_976_710_656.0
    }
}

/// HF "llama3" rope_scaling: a PUBLIC remap of the inverse frequencies
/// (Llama-3.1/3.2 checkpoints ship theta=500000 plus this). Frequencies
/// with wavelength beyond `original_max_position/low_freq_factor` are
/// slowed by `factor`, short wavelengths are kept, the band between is
/// interpolated -- byte-matching transformers' _compute_llama3_parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Llama3RopeScaling {
    pub factor: f64,
    pub low_freq_factor: f64,
    pub high_freq_factor: f64,
    pub original_max_position: usize,
}

impl Llama3RopeScaling {
    fn apply(&self, inv_freq: f64) -> f64 {
        let wavelen = 2.0 * std::f64::consts::PI / inv_freq;
        let low_freq_wavelen = self.original_max_position as f64 / self.low_freq_factor;
        let high_freq_wavelen = self.original_max_position as f64 / self.high_freq_factor;
        if wavelen < high_freq_wavelen {
            inv_freq
        } else if wavelen > low_freq_wavelen {
            inv_freq / self.factor
        } else {
            let smooth = (self.original_max_position as f64 / wavelen - self.low_freq_factor)
                / (self.high_freq_factor - self.low_freq_factor);
            (1.0 - smooth) * inv_freq / self.factor + smooth * inv_freq
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RopeConfig {
    pub n_seq_vars: usize,
    /// Must be >= 1 (columns come in pairs).
    pub n_dim_vars: usize,
    /// Absolute position of row 0 (nonzero for KV-cached decode steps).
    pub q_base: usize,
    /// Frequency base, 10000.0 for Llama-family models.
    pub theta_base: f64,
    /// Llama-3.1/3.2 checkpoints remap the frequencies (see
    /// [`Llama3RopeScaling`]); `None` = plain RoPE.
    pub llama3_scaling: Option<Llama3RopeScaling>,
    pub table_format: RopeTableFormat,
}

impl RopeConfig {
    pub fn llama(n_seq_vars: usize, n_dim_vars: usize, q_base: usize) -> Self {
        assert!(n_dim_vars >= 1, "RoPE needs column pairs");
        Self {
            n_seq_vars,
            n_dim_vars,
            q_base,
            theta_base: 10000.0,
            llama3_scaling: None,
            table_format: RopeTableFormat::Fp8,
        }
    }

    /// Mixed-precision stream config: BF16 cos/sin.
    pub fn llama_bf16(n_seq_vars: usize, n_dim_vars: usize, q_base: usize) -> Self {
        Self { table_format: RopeTableFormat::Bf16, ..Self::llama(n_seq_vars, n_dim_vars, q_base) }
    }

    /// Inverse frequency of column pair `i` (PUBLIC; both sides derive
    /// the tables from it): theta^(-2i/d), then the optional Llama-3
    /// frequency remap.
    /// [`Self::inv_freq`] from the libm-free kernels (statement v1.3 only).
    pub fn inv_freq_cr(&self, i: usize, dim: usize) -> Option<f64> {
        let base = cr::exp(-((2 * i) as f64) / (dim as f64) * cr::ln(self.theta_base)?)?;
        Some(match &self.llama3_scaling {
            None => base,
            Some(s) => s.apply(base),
        })
    }

    pub fn inv_freq(&self, i: usize, dim: usize) -> f64 {
        bump(&census::POWF, 1);
        let base = self.theta_base.powf(-((2 * i) as f64) / (dim as f64));
        match &self.llama3_scaling {
            None => base,
            Some(s) => s.apply(base),
        }
    }

    /// One grid point, quantized once: its field embedding AND its dyadic. The
    /// two used to be two independent `quantize` calls in two independent
    /// sweeps ([`RopeConfig::tables`] and [`RopeConfig::table_frac_bits`]).
    fn quantize_pair<F: PrimeField>(&self, v: f64) -> (F, (bool, u32, i32)) {
        use crate::dyadic::Dyadic;
        match self.table_format.grid() {
            RopeTableFormat::Fp8 | RopeTableFormat::Fp8Cr => {
                let q = Fp8::quantize(v);
                (q.to_field::<F>(), q.dyadic())
            }
            RopeTableFormat::Bf16 | RopeTableFormat::Bf16Cr => {
                let q = crate::bf16::Bf16::quantize(v);
                (q.to_field::<F>(), q.dyadic())
            }
        }
    }

    /// The grid value of `v` in the field (`+0` and `-0` are 1 value).
    fn code_of(&self, v: f64) -> crate::goldilocks::Goldilocks {
        self.quantize_pair::<crate::goldilocks::Goldilocks>(v).0
    }

    /// One certified entry: `Some(v)` if `v - e` and `v + e` round to the same
    /// code (so the exact value does too), else `None`.
    fn certified(&self, v: f64, e: f64) -> Option<f64> {
        let lo = self.code_of(v - e);
        (lo == self.code_of(v + e)).then_some(v)
    }

    /// **THE ONE SWEEP.** The public (C, S) matrices AND the finest frac across
    /// their entries, from a single pass over the (position × column-pair) grid.
    /// [`RopeConfig::tables`] and [`RopeConfig::table_frac_bits`] are projections
    /// of it; they used to be two full sweeps of the same `powf`/`cos`/`sin`.
    ///
    /// # The two redundancies this closes (`PCS_POSEIDON_SPIKE` §1.4)
    ///
    /// * `inv_freq(i, dim)` never depended on `p`, and it sat INSIDE the position
    ///   loop — `S`× redundant, 4 096× at seq 4096. It is hoisted, and the value
    ///   is bit-identical because `inv_freq` is a pure function of `(i, dim)` and
    ///   the config.
    /// * `angle.sin()` was evaluated twice per grid point, once negated. `-x` is
    ///   exact in IEEE-754, so one call and a negation is the same bit pattern.
    ///
    /// Neither changes a table byte — see `rope::tests::the_hoist_is_bit_exact`
    /// and `resident::model::sound::tests::fs_transcript_fingerprint_golden`.
    ///
    /// # THE LAST libm INSIDE AN ACCEPT/REJECT PREDICATE (`archive:verifier-boundary` §5.5)
    ///
    /// `cos`, `sin` and [`Self::inv_freq`]'s `powf` are libm: not specified
    /// bit-for-bit by any standard. A VERIFIER recomputes these tables and
    /// compares them for EQUALITY — `resident::model::sound::validate_exponent_rows`
    /// does `ac.rope_c != rc_spec` → `Err(pp("rope_cos"))` — so a verifier on a
    /// different platform's libm can REFUSE AN HONEST PROOF. It is a
    /// completeness bug, not a soundness one, and it is invisible on any single
    /// machine.
    ///
    /// The wide-exp and SiLU families were closed on 2026-08-21 by
    /// [`crate::dyadic::exp_neg`], which is IEEE-only and MEASURED bit-identical
    /// to `f64::exp` on every argument those tables use. This family cannot be
    /// closed the same way: `angle = pos · inv_freq` runs to thousands of
    /// radians, where no two argument-reduction schemes agree in the last place,
    /// so a libm-free `sin`/`cos` MOVES this table — hence every activation below
    /// it, hence the HF-fidelity argmax. And [`Self::table_frac_bits`] is
    /// angle-dependent, so a one-ULP move can shift an EXPONENT, which
    /// `LayerLeafFracs` compares by equality. Fixing it is gated on a box run
    /// against the real checkpoint, not on the code.
    pub fn tables_and_frac<F: PrimeField>(&self) -> (Matrix<F>, Matrix<F>, u32) {
        let (c, s, f, _) = self.tables_frac_unproven::<F>();
        (c, s, f)
    }

    /// [`Self::tables_and_frac`] plus the count of entries the correctly
    /// rounded formats could not certify (always 0 for the libm formats). An
    /// uncertified entry is 0 in the table; a version-3 screen refuses any.
    pub fn tables_frac_unproven<F: PrimeField>(&self) -> (Matrix<F>, Matrix<F>, u32, u64) {
        if self.table_format.is_cr() {
            return self.tables_cr::<F>();
        }
        let rows = 1usize << self.n_seq_vars;
        let dim = 1usize << self.n_dim_vars;
        bump(&census::SWEEPS, 1);
        // HOISTED out of the `p` loop below.
        let inv: Vec<f64> = (0..dim / 2).map(|i| self.inv_freq(i, dim)).collect();
        let mut cos_evals = Vec::with_capacity(rows * dim);
        let mut sin_evals = Vec::with_capacity(rows * dim);
        let mut max_frac = 0u32;
        for p in 0..rows {
            let pos = (self.q_base + p) as f64;
            for &f in &inv {
                let angle = pos * f;
                bump(&census::COS, 1);
                bump(&census::SIN, 1);
                let (ca, sa) = (angle.cos(), angle.sin());
                let (cos_q, cd) = self.quantize_pair::<F>(ca);
                let (neg_q, nd) = self.quantize_pair::<F>(-sa);
                let (pos_q, pd) = self.quantize_pair::<F>(sa);
                cos_evals.push(cos_q);
                cos_evals.push(cos_q);
                sin_evals.push(neg_q);
                sin_evals.push(pos_q);
                max_frac = max_frac.max(frac_of(cd)).max(frac_of(pd)).max(frac_of(nd));
            }
        }
        (
            Matrix::new(cos_evals, self.n_seq_vars, self.n_dim_vars),
            Matrix::new(sin_evals, self.n_seq_vars, self.n_dim_vars),
            max_frac,
            0,
        )
    }

    /// The correctly rounded sweep (spec v1.3 10.12): same layout as the libm
    /// sweep, values from [`cr`], each certified by its margin.
    fn tables_cr<F: PrimeField>(&self) -> (Matrix<F>, Matrix<F>, u32, u64) {
        let rows = 1usize << self.n_seq_vars;
        let dim = 1usize << self.n_dim_vars;
        let inv: Vec<Option<f64>> = (0..dim / 2).map(|i| self.inv_freq_cr(i, dim)).collect();
        let mut cos_evals = Vec::with_capacity(rows * dim);
        let mut sin_evals = Vec::with_capacity(rows * dim);
        let (mut max_frac, mut unproven) = (0u32, 0u64);
        for p in 0..rows {
            let pos = self.q_base.checked_add(p).map(|x| x as f64);
            for f in &inv {
                let angle = pos.zip(*f).map(|(a, b)| a * b);
                let cs = angle.and_then(cr::sin_cos);
                let e = angle.map_or(0.0, cr::err_bound);
                let mut cert = |v: Option<f64>| match v.and_then(|v| self.certified(v, e)) {
                    Some(v) => v,
                    None => {
                        unproven += 1;
                        0.0
                    }
                };
                let ca = cert(cs.map(|x| x.1));
                let sa = cert(cs.map(|x| x.0));
                let na = cert(cs.map(|x| -x.0));
                let (cos_q, cd) = self.quantize_pair::<F>(ca);
                let (neg_q, nd) = self.quantize_pair::<F>(na);
                let (pos_q, pd) = self.quantize_pair::<F>(sa);
                cos_evals.push(cos_q);
                cos_evals.push(cos_q);
                sin_evals.push(neg_q);
                sin_evals.push(pos_q);
                max_frac = max_frac.max(frac_of(cd)).max(frac_of(pd)).max(frac_of(nd));
            }
        }
        (
            Matrix::new(cos_evals, self.n_seq_vars, self.n_dim_vars),
            Matrix::new(sin_evals, self.n_seq_vars, self.n_dim_vars),
            max_frac,
            unproven,
        )
    }

    /// The public (C, S) matrices as field embeddings on the configured
    /// grid. Both sides derive them from this one deterministic function.
    pub fn tables<F: PrimeField>(&self) -> (Matrix<F>, Matrix<F>) {
        let (c, s, _) = self.tables_and_frac::<F>();
        (c, s)
    }

    /// Finest frac bits across the public table entries (PUBLIC: the
    /// downstream wide->cast layer adds the input's frac to this to get
    /// the exact-dyadic frac of rope_apply's output).
    ///
    /// The frac is a property of the QUANTIZED GRID, not of the field it is
    /// embedded in, so the embedding type here is an implementation detail.
    pub fn table_frac_bits(&self) -> u32 {
        self.tables_and_frac::<crate::goldilocks::Goldilocks>().2
    }

    /// The bits of every field this config's tables depend on — the memo key for
    /// [`RopeConfig::spec`]. `f64` is not `Hash`/`Eq`, and the tables are a
    /// function of the BITS, so the bits are the key.
    fn memo_key(&self) -> RopeKey {
        (
            self.n_seq_vars,
            self.n_dim_vars,
            self.q_base,
            self.theta_base.to_bits(),
            self.llama3_scaling.map(|s| {
                (
                    s.factor.to_bits(),
                    s.low_freq_factor.to_bits(),
                    s.high_freq_factor.to_bits(),
                    s.original_max_position,
                )
            }),
            self.table_format as u8,
        )
    }

    /// **THE VERIFIER'S MEMOISED PUBLIC TABLES.** One sweep per distinct config
    /// per process, shared by every site that needs the spec.
    ///
    /// # Why a memo and not a parameter
    ///
    /// A whole-model verify derives these tables at least twice from the SAME
    /// `RopeConfig`: `verifier_boundary::verify_sound_inference` builds them to
    /// hand the reduction the public matrices, and
    /// `resident::model::sound::validate_exponent_rows` builds them again to hold
    /// the capture's declared copy to a spec. Threading the first one into the
    /// second would make the validator's spec something it is HANDED rather than
    /// something it DERIVES — the repo's oldest defect class, and the exact hole
    /// the `rope_cos`/`rope_sin` rows exist to close. A memo keeps the derivation
    /// and deletes only the recomputation: the value returned is bit-identical to
    /// [`RopeConfig::tables_and_frac`], asserted in
    /// `rope::tests::the_memo_is_bit_exact`.
    pub fn spec(&self) -> Arc<RopeSpec> {
        let cache = spec_memo();
        let k = self.memo_key();
        if let Some(hit) = cache.lock().unwrap().get(&k) {
            return Arc::clone(hit);
        }
        let (c, s, frac_bits, cr_unproven) =
            self.tables_frac_unproven::<crate::goldilocks::Goldilocks>();
        let built = Arc::new(RopeSpec { cos: c.evals, sin: s.evals, frac_bits, cr_unproven });
        let mut g = cache.lock().unwrap();
        // ponytail: a 4-slot flush, not an LRU. Incremental decode moves `q_base`
        // every step, so an unbounded map would retain one S×d_head table per
        // token. Upgrade to an LRU only if a workload is measured to thrash it.
        if g.len() >= 4 {
            g.clear();
        }
        g.insert(k, Arc::clone(&built));
        built
    }
}

/// [`RopeConfig::spec`]'s value: the public (cos, sin) evaluation vectors over
/// the verifier's field, plus their finest frac.
pub struct RopeSpec {
    pub cos: Vec<crate::goldilocks::Goldilocks>,
    pub sin: Vec<crate::goldilocks::Goldilocks>,
    pub frac_bits: u32,
    /// Entries a correctly rounded format could not certify (0 otherwise).
    pub cr_unproven: u64,
}

type RopeKey = (usize, usize, usize, u64, Option<(u64, u64, u64, usize)>, u8);

#[allow(clippy::type_complexity)]
fn spec_memo() -> &'static Mutex<HashMap<RopeKey, Arc<RopeSpec>>> {
    static CACHE: OnceLock<Mutex<HashMap<RopeKey, Arc<RopeSpec>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Empty the [`RopeConfig::spec`] memo, so the next call pays the sweep an
/// out-of-process auditor pays on ITS first verify. The f64 census
/// (`verifier_boundary::f64_census`) needs the COLD number: a prove+verify in
/// one process warms the cache from the prover side and would report zero.
pub fn clear_spec_memo_for_census() {
    spec_memo().lock().unwrap().clear();
}


/// The scale Y sits at (both FP8 factors contribute their frac bits).
pub const ROPE_OUT_FRAC_BITS: u32 = FP8_PRODUCT_FRAC_BITS;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dyadic::Dyadic;
    use crate::goldilocks::Goldilocks as G;

    /// **THE ORIGINAL SWEEPS, VERBATIM** (`763d161`, `rope.rs:111-157`) — the
    /// reference the hoist is held to. Kept as a literal copy rather than as a
    /// comment because "bit-identical" is the whole safety argument: `f64` is not
    /// associative, `powf`/`cos`/`sin` are libm calls, and a reordered
    /// accumulation that differed in the last ulp would silently change a table
    /// entry, a transcript, and therefore a verdict.
    fn reference(cfg: &RopeConfig) -> (Vec<G>, Vec<G>, u32) {
        let rows = 1usize << cfg.n_seq_vars;
        let dim = 1usize << cfg.n_dim_vars;
        let q = |v: f64| -> G {
            match cfg.table_format.grid() {
                RopeTableFormat::Bf16 => crate::bf16::Bf16::quantize(v).to_field::<G>(),
                _ => Fp8::quantize(v).to_field::<G>(),
            }
        };
        let mut cos_evals = Vec::with_capacity(rows * dim);
        let mut sin_evals = Vec::with_capacity(rows * dim);
        for p in 0..rows {
            let pos = (cfg.q_base + p) as f64;
            for i in 0..dim / 2 {
                // `inv_freq` INSIDE the `p` loop, and `sin` twice — the two
                // redundancies, exactly as they were.
                let angle = pos * cfg.inv_freq(i, dim);
                let cos_q = q(angle.cos());
                cos_evals.push(cos_q);
                cos_evals.push(cos_q);
                sin_evals.push(q(-angle.sin()));
                sin_evals.push(q(angle.sin()));
            }
        }
        let mut max_frac = 0u32;
        for p in 0..rows {
            let pos = (cfg.q_base + p) as f64;
            for i in 0..dim / 2 {
                let angle = pos * cfg.inv_freq(i, dim);
                for v in [angle.cos(), angle.sin(), -angle.sin()] {
                    let (_, m, k) = match cfg.table_format.grid() {
                        RopeTableFormat::Bf16 => crate::bf16::Bf16::quantize(v).dyadic(),
                        _ => Fp8::quantize(v).dyadic(),
                    };
                    if m != 0 && k < 0 {
                        max_frac = max_frac.max((-k) as u32);
                    }
                }
            }
        }
        (cos_evals, sin_evals, max_frac)
    }

    /// Every shape the hoist has to survive: both grids, both table formats, a
    /// KV-cached `q_base`, a non-default `theta`, and the Llama-3 frequency
    /// remap (whose `apply` is the one place `inv_freq` is not a bare `powf`).
    fn shapes() -> Vec<RopeConfig> {
        let scaling = Llama3RopeScaling {
            factor: 32.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_max_position: 8192,
        };
        let mut v = Vec::new();
        for (ns, nd) in [(2usize, 2usize), (3, 3), (5, 4), (4, 6)] {
            for q_base in [0usize, 37] {
                for fmt in [RopeTableFormat::Fp8, RopeTableFormat::Bf16] {
                    v.push(RopeConfig {
                        n_seq_vars: ns,
                        n_dim_vars: nd,
                        q_base,
                        theta_base: 10000.0,
                        llama3_scaling: None,
                        table_format: fmt,
                    });
                    v.push(RopeConfig {
                        n_seq_vars: ns,
                        n_dim_vars: nd,
                        q_base,
                        theta_base: 500000.0,
                        llama3_scaling: Some(scaling),
                        table_format: fmt,
                    });
                }
            }
        }
        v
    }

    /// **THE CENSUS GATE.** One sweep of the (S × d_head/2) grid costs
    /// `d_head/2` `powf`, `I` `cos` and `I` `sin` with `I = S·d_head/2`. It used
    /// to cost `I` `powf` (the call sat inside the position loop) and `2I` `sin`
    /// (evaluated twice per grid point, once negated) — and the verify path ran
    /// THREE such sweeps, for `12I` against today's `2I + d_head/2`.
    ///
    /// The counters are thread-local, so this is exact inside a parallel suite.
    #[test]
    fn one_sweep_costs_one_cos_and_one_sin_per_grid_point() {
        for (ns, nd) in [(2usize, 2usize), (5, 4), (6, 6)] {
            let cfg = RopeConfig::llama(ns, nd, 0);
            let (s, dh) = (1u64 << ns, 1u64 << nd);
            let before = census::snapshot();
            let _ = cfg.tables_and_frac::<G>();
            let (powf, cos, sin, sweeps) = census::since(before);
            assert_eq!(sweeps, 1, "S={s} d_head={dh}: not one sweep");
            assert_eq!(powf, dh / 2, "S={s} d_head={dh}: inv_freq is back inside the position loop");
            assert_eq!(cos, s * dh / 2, "S={s} d_head={dh}: cos count");
            assert_eq!(sin, s * dh / 2, "S={s} d_head={dh}: sin is evaluated twice per grid point");
        }
    }

    /// **THE MEMO GATE.** Repeated `spec()` on one config sweeps AT MOST once.
    /// `at most` and not `exactly`, because the memo is process-global and a
    /// sibling test thread may have already warmed this config — which is the
    /// only direction that cannot mask a regression, since a lost memo sweeps
    /// every time.
    #[test]
    fn the_memo_sweeps_at_most_once_per_config() {
        let cfg = RopeConfig::llama(4, 3, 11);
        let before = census::snapshot();
        for _ in 0..8 {
            let _ = cfg.spec();
        }
        let (_, _, _, sweeps) = census::since(before);
        assert!(sweeps <= 1, "eight `spec()` calls swept the grid {sweeps} times; the memo is gone");
    }

    /// **THE HARD REQUIREMENT.** Hoisting `inv_freq` out of the position loop and
    /// evaluating `sin` once instead of twice must move NO bit.
    #[test]
    fn the_hoist_is_bit_exact() {
        for cfg in shapes() {
            // (1) the hoisted `inv_freq` vector, bit pattern by bit pattern.
            let dim = 1usize << cfg.n_dim_vars;
            let hoisted: Vec<f64> = (0..dim / 2).map(|i| cfg.inv_freq(i, dim)).collect();
            for p in 0..(1usize << cfg.n_seq_vars) {
                for i in 0..dim / 2 {
                    assert_eq!(
                        hoisted[i].to_bits(),
                        cfg.inv_freq(i, dim).to_bits(),
                        "inv_freq drifted at p={p} i={i} for {cfg:?}"
                    );
                    // …and so does the ANGLE it feeds, which is what `cos`/`sin`
                    // actually see.
                    let pos = (cfg.q_base + p) as f64;
                    assert_eq!((pos * hoisted[i]).to_bits(), (pos * cfg.inv_freq(i, dim)).to_bits());
                }
            }
            // (2) the whole table, against the verbatim original.
            let (rc, rs, rf) = cfg.tables_and_frac::<G>();
            let (ec, es, ef) = reference(&cfg);
            assert_eq!(rc.evals, ec, "cos table moved for {cfg:?}");
            assert_eq!(rs.evals, es, "sin table moved for {cfg:?}");
            assert_eq!(rf, ef, "table_frac_bits moved for {cfg:?}");
            // (3) the two projections agree with the fused sweep.
            let (tc, ts) = cfg.tables::<G>();
            assert_eq!((tc.evals, ts.evals), (rc.evals, rs.evals));
            assert_eq!(cfg.table_frac_bits(), rf);
        }
    }

    /// The memo returns the sweep's own value, and returns it again after the
    /// 4-slot flush has evicted it.
    #[test]
    fn the_memo_is_bit_exact() {
        let cfgs = shapes();
        for cfg in &cfgs {
            let (c, s, f) = cfg.tables_and_frac::<G>();
            let sp = cfg.spec();
            assert_eq!(sp.cos, c.evals, "memo cos != sweep cos for {cfg:?}");
            assert_eq!(sp.sin, s.evals, "memo sin != sweep sin for {cfg:?}");
            assert_eq!(sp.frac_bits, f, "memo frac != sweep frac for {cfg:?}");
        }
        // A second pass over the SAME configs, after every one of them has gone
        // through the cache (and past its 4-slot flush): still the sweep's value.
        for cfg in &cfgs {
            let (c, s, f) = cfg.tables_and_frac::<G>();
            let sp = cfg.spec();
            assert_eq!((&sp.cos, &sp.sin, sp.frac_bits), (&c.evals, &s.evals, f));
        }
        // DISTINCT CONFIGS MUST NOT ALIAS. Asserted on the KEY, not on the table
        // values: at the 2/2 grid two different `theta_base` land on the same fp8
        // entries (MEASURED — every angle falls in one fp8 bin), so a value-level
        // arm is vacuous exactly where the aliasing hazard lives. Every field the
        // sweep reads must move the key.
        let a = RopeConfig::llama(2, 2, 0);
        for (what, b) in [
            ("theta_base", RopeConfig { theta_base: 500000.0, ..a }),
            ("table_format", RopeConfig::llama_bf16(2, 2, 0)),
            ("q_base", RopeConfig::llama(2, 2, 9)),
            ("n_seq_vars", RopeConfig::llama(3, 2, 0)),
            ("n_dim_vars", RopeConfig::llama(2, 3, 0)),
            (
                "llama3_scaling",
                RopeConfig {
                    llama3_scaling: Some(Llama3RopeScaling {
                        factor: 32.0,
                        low_freq_factor: 1.0,
                        high_freq_factor: 4.0,
                        original_max_position: 8192,
                    }),
                    ..a
                },
            ),
        ] {
            assert_ne!(a.memo_key(), b.memo_key(), "{what} is not in the memo key");
        }
    }

    /// **THE CORRECTLY ROUNDED TABLE EQUALS THE EXACT REFERENCE** (spec v1.3
    /// 10.12). Pins are from `wp/S2/ST/rope_cr_ref.py` (Python `decimal`, 60
    /// digits, no libm): sha256 of cos then sin as u64 LE field elements.
    fn cr_sha(cfg: &RopeConfig) -> (String, u64, u32) {
        use sha2::{Digest, Sha256};
        let (c, s, f, un) = cfg.tables_frac_unproven::<G>();
        let mut h = Sha256::new();
        for e in c.evals.iter().chain(&s.evals) {
            let b = ark_ff::BigInteger::to_bytes_le(&e.into_bigint());
            h.update(&b[..8]);
        }
        (h.finalize().iter().map(|b| format!("{b:02x}")).collect(), un, f)
    }

    fn llama32(ns: usize, format: RopeTableFormat) -> RopeConfig {
        RopeConfig {
            theta_base: 500_000.0,
            llama3_scaling: Some(Llama3RopeScaling {
                factor: 32.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max_position: 8192,
            }),
            table_format: format,
            ..RopeConfig::llama(ns, 6, 0)
        }
    }

    #[test]
    fn cr_tables_equal_the_exact_reference() {
        let pins: &[(RopeConfig, &str, u32)] = &[
            (llama32(7, RopeTableFormat::Fp8Cr),
             "fbc894fe46539e3bc436d1005c528021c249d7c2f6f5a8bf17567daf38b1fadd", 9),
            (llama32(7, RopeTableFormat::Bf16Cr),
             "d259379dff8b0f9958c74c047915d638f8307072c89f80cbc958b8d3539b5084", 21),
            (RopeConfig { table_format: RopeTableFormat::Fp8Cr, ..RopeConfig::llama(7, 6, 0) },
             "3114c7c7c4a41a6c89fdc829d70a8a0bb7d664bf816f73239807beb7600a2175", 9),
            (RopeConfig { table_format: RopeTableFormat::Bf16Cr, ..RopeConfig::llama(7, 6, 0) },
             "4c706f7eb02d54220deedb524e1e71ad6fa7b78280cb1f8e336352642e44fd7a", 21),
            // The production window, 4,096 positions (ST/rope_cr_ref_12.log).
            (llama32(12, RopeTableFormat::Fp8Cr),
             "a3fa80d9fed078a02f0ace38beee032040f155fce4a6ae75b268d7299404c2be", 9),
            (llama32(12, RopeTableFormat::Bf16Cr),
             "b2ef7c054b4a6a0afdeb4c078b2ce61545a079a1d1946f16ed71332b2d13f993", 21),
        ];
        for (cfg, want, frac) in pins {
            let (got, un, f) = cr_sha(cfg);
            assert_eq!(un, 0, "{cfg:?}: every entry certified");
            assert_eq!((got.as_str(), f), (*want, *frac), "{cfg:?}");
        }
    }

    #[test]
    fn cr_kernels_track_libm_and_refuse_out_of_domain() {
        for &x in &[0.0, 1e-9, 0.5, 1.0, 3.0, 100.0, 4095.0, 4095.0 * 0.999, 1e5] {
            let (s, c) = cr::sin_cos(x).unwrap();
            assert!((s - x.sin()).abs() < 1e-14 && (c - x.cos()).abs() < 1e-14, "{x}");
        }
        for &x in &[1e-3, 0.5, 2.0, 1e4, 5e5] {
            assert!((cr::ln(x).unwrap() - x.ln()).abs() < 1e-14 * x.ln().abs().max(1.0), "{x}");
        }
        for &y in &[-14.0, -1.0, 0.0, 0.3, 5.0] {
            assert!((cr::exp(y).unwrap() / y.exp() - 1.0).abs() < 1e-14, "{y}");
        }
        assert!(cr::sin_cos(f64::NAN).is_none() && cr::sin_cos(2e6).is_none());
        assert!(cr::ln(0.0).is_none() && cr::ln(-1.0).is_none() && cr::exp(800.0).is_none());
        // A hostile config leaves entries uncertified instead of panicking.
        let bad = RopeConfig { theta_base: -1.0, ..llama32(2, RopeTableFormat::Fp8Cr) };
        assert!(bad.tables_frac_unproven::<G>().3 > 0);
        let far = RopeConfig { q_base: 1 << 21, ..llama32(2, RopeTableFormat::Fp8Cr) };
        assert!(far.tables_frac_unproven::<G>().3 > 0);
        assert_eq!(llama32(7, RopeTableFormat::Fp8).spec().cr_unproven, 0);
    }
}
