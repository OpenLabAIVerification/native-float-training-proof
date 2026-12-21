//! The VIRTUAL-witness LogUp instance and its Montgomery batch inversion —
//! moved here from `zkml_proto::committed_cast` by `COMMITTED_CAST_BUILD.md`
//! §4.1, because `committed_cast_lean::verify_lean_cast` needs
//! [`verify_logup_virtual`] and the lean verifier now lives in this crate.
//!
//! `zkml_proto::committed_cast` re-exports every item here, so the prototype's
//! own `prove_logup` / `verify_logup` (the NON-virtual pair, which is not on any
//! production path) keeps one body for the shared helpers rather than a copy.
//! One body, not a sibling — `MEMORY: fix-one-grep-for-siblings`.

use crate::goldilocks::{challenge_goldilocks2, eq_eval as eq_point, lift, Goldilocks as B, Ext as E};
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt};
use crate::sumcheck_ext::{verify3_ext, verify_ext, Sumcheck3ExtProof, SumcheckExtProof};
use crate::transcript::Transcript;
use ark_ff::{Field, One, Zero};
use rayon::prelude::*;

/// Chunk size for [`batch_inverse`]. Large enough that the one inversion per
/// chunk is amortised to nothing, small enough that rayon has work to spread.
pub const INV_CHUNK: usize = 8192;

#[inline]
pub fn ext_unit() -> E {
    crate::goldilocks::ext_basis(1)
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

// ---------------------------------------------------------------------------
// `multiplicities` — THE ONE BODY. Every LogUp arm in the workspace counts table
// hits through here (`zkml_proto::logup`, `logup_ftree`, `committed_cast`, the
// lean cast, and — over GF(p²) — `logup_float_cast`).
//
// It used to be a `HashMap<Fp, usize>` probed once per witness element, SERIALLY
// — 17% of the fraction tree's prove at the live table size and 47% at a big one.
// Two causes, both removed here:
//
//   * SipHash on an 8-byte key. Field elements are already uniformly distributed
//     limbs; an open-addressed table with a multiply-shift hash is enough, and it
//     also kills the map-building cost, which is what makes a big table so much
//     worse than a small one.
//   * a serial scan. The probe is embarrassingly parallel.
//
// The accumulation has two shapes and the TABLE SIZE picks between them. Swept on
// the 22-vCPU laptop, witness 2^22 with Zipf hits, min of 3 in-process reps, load
// 3.4 (`mult_probe 22 <log_table> 3`), ns per witness element:
//
//   log|table|      10      12      14      16      18      20
//   HashMap      13.04   15.32   15.92   20.09   26.68   68.95
//   histogram     0.37    0.60    0.63    1.19    2.69   10.92
//   index vec     1.75    1.81    1.65    2.08    2.71    8.79
//
// End to end, this is `arg.ftree.mult` 11.60 -> 0.57 ns/leaf (**20.4x**) at the
// live 2^12 table and 72.12 -> 9.15 (7.9x) at 2^20, taking the whole fraction
// tree's prove from 208.68 to 184.74 ns/leaf at 2^22 (`ftree_bench ab 22 2`, the
// two binaries alternating, load 2.2-5.1, floor `sumcheck3_ext` stable at
// 22-27 ns/elem across all twelve runs). `arg.ftree.gkr` is now 79% of the tree.
//
// PER-THREAD HISTOGRAMS win everywhere the live sites are — the wide-exp digit
// tables total 4160 entries (`WIDE_EXP_COSTING` §4), the SiLU and cast alphabets
// are smaller still — but they cost `threads · |table| · 8` bytes, which is 176
// MiB at 2^20 and 2.9 GiB at the 2^24 one-shot ExpTable this argument exists to
// make affordable, and they LOSE above 2^18 once one histogram stops fitting in
// cache. Above [`HIST_MAX_ENTRIES`]: a parallel probe into an INDEX VECTOR then a
// serial count — O(witness) memory instead of O(threads · table), and faster.
//
// Both shapes are bit-identical to each other and to the old body. The counts are
// integers, so the per-chunk partial sums are associative and the answer does not
// depend on rayon's thread count or on how it splits — which is not a nicety: a
// thread-count-dependent multiplicity vector would be a nondeterministic
// transcript.
//
// SOUNDNESS. The multiplicity vector is absorbed into the transcript
// (`absorb_logup_public`), so a single differing count changes the proof. Two
// behaviours of the old `HashMap` body are therefore load-bearing and preserved
// exactly:
//   * DUPLICATE TABLE ENTRIES: LAST WINS, because `HashMap::from_iter` overwrites.
//   * an out-of-table witness value yields `None` — the honest prover cannot
//     build the argument at all.
// `multiplicities_is_bit_identical_to_the_hashmap_body` pins both against a
// literal transcription of the old code.
// ---------------------------------------------------------------------------

/// A field element viewed as a hash key: its raw limbs, which are a bijection
/// with the value (arkworks keeps `Fp` canonical in Montgomery form).
pub trait LimbKey: Copy + PartialEq {
    fn mix(self) -> u64;
}

impl LimbKey for u64 {
    #[inline]
    fn mix(self) -> u64 {
        self.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32
    }
}

impl LimbKey for u128 {
    #[inline]
    fn mix(self) -> u64 {
        ((self as u64) ^ ((self >> 64) as u64)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32
    }
}

#[cfg(feature = "field_k3")]
impl LimbKey for [u64; 3] {
    #[inline]
    fn mix(self) -> u64 {
        (self[0] ^ self[1].rotate_left(21) ^ self[2].rotate_left(42)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            >> 32
    }
}

/// `EMPTY` in the index half of a slot. Table lengths are asserted below it.
const IDX_EMPTY: u32 = u32::MAX;

/// Open-addressed value → index map, linear probing, load factor ≤ 1/2.
///
/// A slot is a POSITION INTO THE SOURCE SLICE and nothing else — 4 bytes, where
/// an inline `(K, u32)` pair costs 16 for a `u64` key and 32 for a `u128` one.
/// The key is re-read from `src` to compare, so equality stays EXACT: no
/// fingerprint, no false match, and the same LAST-WINS vector out.
///
/// The width is why a TABLE-side index is affordable at the wide-exp shape
/// (issue #68 step 2). `cap` is `2·|src|` rounded up, so both the live
/// `|table| = 2^25 + 2^19` and a `2^26` one land on `cap = 2^27`: **537 MB of
/// `u32` where `(u128, u32)` would have held 4.29 GB**. MEASURED, not derived —
/// a `VmRSS` delta of **0.524 GB** across the build at `|table| = 2^26` against
/// **4.194 GB** for the pair form, 3 runs, identical to the byte-count in all
/// three (`multagg-step2-pricing-0925.log`, off-repo).
///
/// And it is not a time-for-memory trade: the narrow slots also BUILD FASTER,
/// 2.77-2.91 s against 3.88-4.10 s at that size, because an array of probe
/// targets that fits in 537 MB misses cache and TLB less than a 4.29 GB one.
struct LimbIndex {
    mask: usize,
    slots: Vec<u32>,
}

impl LimbIndex {
    fn build<T: Copy, K: LimbKey>(src: &[T], key: &impl Fn(T) -> K) -> Self {
        let n = src.len();
        assert!(n < IDX_EMPTY as usize, "lookup table longer than u32::MAX-1 entries");
        let cap = (2 * n.max(1)).next_power_of_two();
        let mask = cap - 1;
        let mut slots = vec![IDX_EMPTY; cap];
        for (j, &v) in src.iter().enumerate() {
            let k = key(v);
            let mut p = (k.mix() as usize) & mask;
            // Last duplicate wins — `HashMap::from_iter`'s overwrite, kept
            // because the resulting counts are absorbed into the transcript.
            while slots[p] != IDX_EMPTY && key(src[slots[p] as usize]) != k {
                p = (p + 1) & mask;
            }
            slots[p] = j as u32;
        }
        Self { mask, slots }
    }

    #[inline]
    fn get<T: Copy, K: LimbKey>(&self, src: &[T], key: &impl Fn(T) -> K, k: K) -> Option<u32> {
        let mut p = (k.mix() as usize) & self.mask;
        loop {
            let s = self.slots[p];
            if s == IDX_EMPTY {
                return None;
            }
            if key(src[s as usize]) == k {
                return Some(s);
            }
            p = (p + 1) & self.mask;
        }
    }
}

/// Largest table for which per-thread histograms are used. 2^18 entries is 2 MiB
/// per thread; the sweep in the block comment above puts the crossover between
/// 2^18 and 2^20. Both branches produce the same vector — this only picks which
/// resource to spend.
const HIST_MAX_ENTRIES: usize = 1 << 18;

/// Count `table` hits among `w` by indexing the WITNESS and streaming the TABLE
/// — the shape for `|table| ≫ |w|`.
///
/// The other two branches index the table: they build a `2·|table|`-slot open
/// map SERIALLY and probe it once per witness element. At the live 2-position
/// wide-exp shape (`|table| = 2^25 + 2^19`) [`LimbIndex::build`] rounds that up
/// to `cap = 2^27` slots, filled one cache miss at a time for a witness of at
/// most 2^18 elements. MEASURED 1.75 s per block, 45 % of the whole committed
/// argument (`examples/cwexp_ab.rs` under `ZKML_PROFILE=1`), and it is
/// `O(|table|)` however small the block is.
///
/// **A CALLER THAT HOLDS ONE TABLE FOR MANY BLOCKS SHOULD NOT BE HERE.** The
/// reason this branch wins is that the table index is rebuilt per call; build it
/// once and the table-indexed shape is strictly better. That is
/// [`ExtTableIndex`], and `prove_wexp_shared_lookup` takes it. This branch stays
/// for the callers that genuinely see one table once.
///
/// Turned round, every `O(|table|)` step is a PARALLEL stream against an index
/// that fits in cache (`2·|w|` slots, 8 MiB at the live shape), and the only
/// serial work is `O(|w|)`.
///
/// Bit-identical to the table-indexed branches, including both behaviours the
/// transcript depends on:
///   * DUPLICATE TABLE ENTRIES, LAST WINS — `last[c]` is a `fetch_max` over the
///     table positions carrying that value, which is `HashMap::from_iter`'s
///     overwrite by another name, and `max` does not care what order the
///     threads ran in;
///   * an out-of-table witness value yields `None`, caught in the sweep at the
///     end rather than at the probe.
///
/// ACCUMULATES into `m` (`m.len() == table.len()`) rather than returning a fresh
/// vector: at the shared-α wide-exp shape the caller runs this once per BLOCK
/// against one layer-wide table, and a returning form spends a table-length
/// allocation, a table-length zero-fill and a SERIAL table-length add per block
/// — 537 MB of each at reference (issue #68). On `None` the contents of `m` are
/// unspecified; every caller aborts the proof.
fn count_by_witness_into<T: Copy + Send + Sync, K: LimbKey + Send + Sync>(
    w: &[T],
    table: &[T],
    key: &(impl Fn(T) -> K + Sync),
    m: &mut [u64],
) -> Option<()> {
    use std::sync::atomic::{AtomicU32, Ordering};
    assert!(table.len() < u32::MAX as usize, "table longer than u32::MAX-1 entries");
    assert_eq!(m.len(), table.len(), "accumulator must be table-length");
    // Canonical id of a value = the LAST position in `w` that carries it.
    let idx = LimbIndex::build(w, key);
    let mut cnt = vec![0u64; w.len()];
    for &v in w {
        cnt[idx.get(w, key, key(v)).expect("w is indexed by itself") as usize] += 1;
    }
    // `0` = not present; otherwise the table position PLUS ONE, so that
    // `fetch_max` can use zero as the sentinel.
    let last: Vec<AtomicU32> = (0..w.len()).map(|_| AtomicU32::new(0)).collect();
    table.par_iter().enumerate().for_each(|(j, &t)| {
        if let Some(c) = idx.get(w, key, key(t)) {
            last[c as usize].fetch_max(j as u32 + 1, Ordering::Relaxed);
        }
    });
    for (c, &n) in cnt.iter().enumerate() {
        if n == 0 {
            continue;
        }
        let j = last[c].load(Ordering::Relaxed);
        if j == 0 {
            return None; // a witness value that is in no table position
        }
        m[j as usize - 1] += n;
    }
    Some(())
}

/// Probe a TABLE-indexed `idx` once per witness element and add the hits into
/// `m`. `O(|w|)` — the table is never scanned.
///
/// The parallel part collects positions only; the accumulation is SERIAL and in
/// witness order, so the vector does not depend on rayon's split. It would not
/// anyway — the counts are integers — but the counts are absorbed into the
/// transcript and a thread-count-dependent `m` is not worth the argument.
/// `w` is read through `at(i)`, `i < n`, so a caller can hand a VIRTUAL witness
/// (#109 P5) — same values, same order, same counts as a slice.
fn probe_into<T: Copy + Send + Sync, K: LimbKey + Send + Sync>(
    idx: &LimbIndex,
    n: usize,
    at: impl Fn(usize) -> T + Sync,
    table: &[T],
    key: &(impl Fn(T) -> K + Sync),
    m: &mut [u64],
) -> Option<()> {
    let js: Vec<u32> =
        (0..n).into_par_iter().map(|i| idx.get(table, key, key(at(i)))).collect::<Option<_>>()?;
    for &j in &js {
        m[j as usize] += 1;
    }
    Some(())
}

/// [`count`], accumulating into a caller-supplied table-length `m`. Same branch
/// choice, same counts; `m` is unspecified when this returns `None`.
fn count_into<T: Copy + Send + Sync, K: LimbKey + Send + Sync>(
    w: &[T],
    table: &[T],
    key: impl Fn(T) -> K + Sync,
    m: &mut [u64],
) -> Option<()> {
    let _g = crate::profile::scope("ccl.logup.mult");
    assert_eq!(m.len(), table.len(), "accumulator must be table-length");
    if table.len() > HIST_MAX_ENTRIES && table.len() > w.len() {
        return count_by_witness_into(w, table, &key, m);
    }
    let idx = LimbIndex::build(table, &key);

    if table.len() > HIST_MAX_ENTRIES {
        return probe_into(&idx, w.len(), |i| w[i], table, &key, m);
    }

    let chunk = w.len().div_ceil(rayon::current_num_threads().max(1)).max(1);
    let parts: Vec<Vec<u64>> = w
        .par_chunks(chunk)
        .map(|c| {
            let mut part = vec![0u64; table.len()];
            for &v in c {
                part[idx.get(table, &key, key(v))? as usize] += 1;
            }
            Some(part)
        })
        .collect::<Option<_>>()?;
    for p in parts {
        for (a, b) in m.iter_mut().zip(&p) {
            *a += b;
        }
    }
    Some(())
}

/// Count `table` hits among `w`. `None` if any witness value is out of table.
fn count<T: Copy + Send + Sync, K: LimbKey + Send + Sync>(
    w: &[T],
    table: &[T],
    key: impl Fn(T) -> K + Sync,
) -> Option<Vec<u64>> {
    let mut m = vec![0u64; table.len()];
    count_into(w, table, key, &mut m)?;
    Some(m)
}

#[inline]
fn base_key(x: B) -> u64 {
    x.0 .0[0]
}

/// Multiplicity of each `table` entry among the witness values `w`, or `None` if
/// any witness value is out of table. See the block comment above.
pub fn multiplicities(w: &[B], table: &[B]) -> Option<Vec<u64>> {
    #[cfg(any(test, feature = "test-support"))]
    if forging() {
        return Some(count_skip_off_table(w, table, base_key));
    }
    count(w, table, base_key)
}

/// [`multiplicities`] over GF(p²) — `logup_float_cast`'s RLC'd valid-pair table.
pub fn multiplicities_ext(w: &[E], table: &[E]) -> Option<Vec<u64>> {
    #[cfg(any(test, feature = "test-support"))]
    if forging() {
        return Some(count_skip_off_table(w, table, ext_key));
    }
    count(w, table, ext_key)
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// TEST-ONLY cheating prover: drop out-of-table witness values from `m`.
    pub static FORGE_SKIP_OFF_TABLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// True while a test runs the cheating prover; always false in a release build.
#[inline]
pub fn forging() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        FORGE_SKIP_OFF_TABLE.with(|c| c.get())
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        false
    }
}

/// Serial count, last table position wins, out-of-table values skipped.
#[cfg(any(test, feature = "test-support"))]
fn count_skip_off_table<T: Copy, K: std::hash::Hash + Eq>(w: &[T], table: &[T], key: impl Fn(T) -> K) -> Vec<u64> {
    let pos: std::collections::HashMap<K, usize> = table.iter().enumerate().map(|(j, &t)| (key(t), j)).collect();
    let mut m = vec![0u64; table.len()];
    for &v in w {
        if let Some(&j) = pos.get(&key(v)) {
            m[j] += 1;
        }
    }
    m
}

/// [`multiplicities_ext`] ADDED INTO `m` — the shape for a caller that sums one
/// vector per block over a table it holds for the whole layer
/// (`committed_wide_exp::prove_wexp_shared_lookup`). Bit-identical to summing
/// the returned vectors; `m` is unspecified when this returns `None`.
pub fn multiplicities_ext_into(w: &[E], table: &[E], m: &mut [u64]) -> Option<()> {
    count_into(w, table, ext_key, m)
}

/// ONE LAYER'S TABLE, INDEXED ONCE (issue #68 step 2).
///
/// [`multiplicities_ext_into`] takes the witness-indexed branch at the wide-exp
/// shape, and that branch is `O(|table|)` HOWEVER SMALL THE BLOCK IS: it builds
/// an index over the block's witness and then streams the whole table past it.
/// `prove_wexp_shared_lookup` calls it once per BLOCK against a table that is
/// the same for all `n_blocks` of them (128 at the reference layer), so the
/// aggregation cost is `n_blocks · |table|` — 21.5 % of the wide-exp argument at
/// seq 1024 and 4.3x its own table tree at seq 2048.
///
/// Index the TABLE instead, outside the block loop, and each block scans only
/// its own `|w|` entries: `O(|table| + Σ|w|)`.
///
/// Bit-identical to [`multiplicities_ext_into`], including both behaviours the
/// transcript depends on. DUPLICATE TABLE ENTRIES, LAST WINS —
/// [`LimbIndex::build`] overwrites a repeated key with the later position, which
/// is the same rule the witness-indexed branch gets out of its `fetch_max` over
/// table positions. An out-of-table witness value yields `None`. Gated by
/// `the_accumulating_form_is_bit_identical_to_summing_the_returned_vectors`.
///
/// The cost taken is MEMORY, and it is why the index holds bare `u32` positions
/// rather than key/position pairs: see [`LimbIndex`].
pub struct ExtTableIndex<'a> {
    table: &'a [E],
    idx: LimbIndex,
}

impl<'a> ExtTableIndex<'a> {
    pub fn new(table: &'a [E]) -> Self {
        let _g = crate::profile::scope("ccl.logup.table_index");
        Self { table, idx: LimbIndex::build(table, &ext_key) }
    }

    /// Bytes the index holds for as long as it is alive — `2·|table|` rounded up
    /// to a power of two, four bytes a slot. Transient, and paid once per layer.
    pub fn index_bytes(&self) -> usize {
        std::mem::size_of_val(&self.idx.slots[..])
    }

    /// [`multiplicities_ext_into`] against the prebuilt index. `m` must be
    /// table-length and is unspecified when this returns `None`.
    pub fn multiplicities_into(&self, w: &[E], m: &mut [u64]) -> Option<()> {
        self.multiplicities_into_at(w.len(), |i| w[i], m)
    }

    /// [`Self::multiplicities_into`] over a witness read through `at(i)`,
    /// `i < n` — never materialised (#109 P5).
    pub fn multiplicities_into_at(
        &self,
        n: usize,
        at: impl Fn(usize) -> E + Sync,
        m: &mut [u64],
    ) -> Option<()> {
        let _g = crate::profile::scope("ccl.logup.mult");
        assert_eq!(m.len(), self.table.len(), "accumulator must be table-length");
        probe_into(&self.idx, n, at, self.table, &ext_key, m)
    }
}

#[cfg(not(feature = "field_k3"))]
#[inline]
fn ext_key(x: E) -> u128 {
    (base_key(x.c0) as u128) | ((base_key(x.c1) as u128) << 64)
}

/// All 3 limbs: a 2-limb key would equate elements that differ only in `c2`.
#[cfg(feature = "field_k3")]
#[inline]
fn ext_key(x: E) -> [u64; 3] {
    [base_key(x.c0), base_key(x.c1), base_key(x.c2)]
}

/// `Σ_j m_j / (α − t_j)` — the LogUp right-hand side, over the NONZERO `m_j`
/// only.
///
/// A term with `m_j = 0` contributes nothing, so gathering first is exact: the
/// value is bit-identical to the dense form
/// (`rhs_sum_skips_zeros_bit_identically`). It is not cosmetic. The live
/// 2-position wide-exp table is `2^25 + 2^19 = 34 078 720` entries against at
/// most `2^18` witness elements, so **at least 99.2 % of the terms were
/// `0 · anything`** — and the dense form paid a table-long `Vec<E>` (16 B per
/// `E`, so 545 MB at `2^25 + 2^19`; DERIVED, not measured) and a batch
/// inversion just as wide for them. MEASURED at that shape: 1.27 s/block → 4
/// ms/block, prover AND verifier (`cwexp_ab`, `ZKML_PROFILE=1`).
/// unsourced: the original benchmark is outside this release.
///
/// One behaviour narrows, in the completeness direction only: `None` used to
/// mean "α hit ANY table value", now it means "α hit a value some witness
/// element actually uses". A zero-multiplicity collision no longer refuses an
/// honest proof. Nothing a prover controls: `α` is squeezed after `m` is bound.
pub fn rhs_sum(alpha: E, table: &[B], m: &[u64]) -> Option<E> {
    let _g = crate::profile::scope("ccl.logup.rhs_sum");
    if m.len() != table.len() {
        return None;
    }
    let hits: Vec<usize> =
        m.par_iter().enumerate().filter_map(|(j, &mj)| (mj != 0).then_some(j)).collect();
    let dens: Vec<E> = hits.iter().map(|&j| alpha - lift(table[j])).collect();
    let invs = batch_inverse(&dens)?;
    let mut s = E::zero();
    for (&j, &iv) in hits.iter().zip(&invs) {
        s += lift(B::from(m[j])) * iv;
    }
    Some(s)
}

/// [`rhs_sum`] over a GF(p²)-valued table — the ext twin's RHS.
///
/// **Gathers the nonzero `m_j` first, exactly as [`rhs_sum`] does**, and for the
/// same reason: at the live 2-position wide-exp shape the table is
/// `2^25 + 2^19 = 34 078 720` entries against at most `2^18` witness elements, so
/// ≥ 99.2 % of the terms are `0 · anything` and the dense form paid a 34 M-wide
/// batch inversion for them. `rhs_sum_ext_skips_zeros_bit_identically` pins that
/// the value does not move.
///
/// **PRICED `[M]`, `DISCHARGE_FLOOR.md` §10:** this leaf was 40.2 ms/head on the
/// base twin against **8 648.7 ms/head** here while the ext twin was still dense
/// — 215×, and on its own 61 % of the whole committed argument at the deployed
/// shape. It was the single most expensive omission in this module. **Ported
/// 2026-09-03: 8 864.2 → 38.5 ms/head**, control and treatment back to back in
/// one window (`DISCHARGE_FLOOR.md` §10.4) — below the base twin, because this
/// one skips the `lift` as well as the table.
///
/// The same `None`-narrowing as [`rhs_sum`], and it is safe here for the same
/// reason: `None` used to mean "α hit ANY table value", it now means "α hit a
/// value some witness element actually uses". `α` is squeezed by
/// [`verify_logup_virtual_ext`] *after* [`absorb_logup_public_ext`] has bound
/// `m`, so no prover can steer which entries are gathered. Removing a
/// zero-multiplicity pole does not change the rational function being sampled
/// (it is a removable singularity) nor the size of the bad-α set, so the
/// soundness bound is untouched; only completeness improves. A duplicated table
/// value still refuses, because the duplicate the witness DOES use carries the
/// multiplicity and stays in `hits`.
pub fn rhs_sum_ext(alpha: E, table: &[E], m: &[u64]) -> Option<E> {
    let _g = crate::profile::scope("ccl.logup.rhs_sum");
    if m.len() != table.len() {
        return None;
    }
    let hits: Vec<usize> =
        m.par_iter().enumerate().filter_map(|(j, &mj)| (mj != 0).then_some(j)).collect();
    let dens: Vec<E> = hits.iter().map(|&j| alpha - table[j]).collect();
    let invs = batch_inverse(&dens)?;
    let mut s = E::zero();
    for (&j, &iv) in hits.iter().zip(&invs) {
        s += lift(B::from(m[j])) * iv;
    }
    Some(s)
}

/// Bind the LogUp instance's public data, before `α` is squeezed.
///
/// **The table's SHAPE is absorbed, not its contents, and the multiplicities go
/// in as their NONZERO `(index, count)` pairs.** At the live 2-position wide-exp
/// shape the dense form hashed `34 078 720` field elements plus the same number
/// of `u64` — 545 MB per block, MEASURED 0.35–0.47 s, and after the two
/// `O(|table|)` levers in `306384e` it was 41 % of the whole argument.
///
/// Why this is not a weakening, in the two halves it has:
///
/// * **The table.** Absorbing it never bound anything. It is not a prover
///   choice: `verify_logup_virtual` takes `table` as an argument that the
///   VERIFIER derives — for the wide-exp from `(tab, hi_bits, λ, μ)`, every one
///   of which is already in the transcript, and for the cast from public
///   config. What actually binds it is `rhs_sum`: the verifier computes
///   `s = Σ m_j/(α − t_j)` from ITS OWN table and checks sum-check A against
///   that `s`, so a prover who proved a different table fails there. That is a
///   check on the value, not on a hash of the operand, and it is the check that
///   was doing the work all along. `the_verifier_refuses_a_table_substituted_at_equal_length`
///   watches it fail.
/// * **The multiplicities.** `m` IS a prover choice and stays fully bound: the
///   nonzero pairs plus `m.len()` determine `m` exactly, and `m.len()` is
///   absorbed. `absorb_logup_public_is_injective_in_m` pins that.
///
/// The FS image of every committed-LogUp arm moves with this commit. None of
/// them is on the deployed `.zkp` path — `resident::attn::sound` and the shipped
/// cast both still run the reveal — so no fingerprint moves with it.
pub fn absorb_logup_public(transcript: &mut Transcript, table: &[B], m: &[u64]) {
    absorb_logup_shape(transcript, table.len(), m);
}

/// [`absorb_logup_public`] for a GF(p²) table — **the same bytes**, because
/// neither form absorbs the table's contents and the shape is a length either
/// way. One body, so the two cannot drift apart again; the divergence this
/// deletes cost 5 202.2 ms/head against the base twin's 89.8
/// (`[M]`, `DISCHARGE_FLOOR.md` §10); **ported 2026-09-03, 5 308.8 → 82.5
/// ms/head** in a same-window control (`DISCHARGE_FLOOR.md` §10.4).
///
/// Read [`absorb_logup_public`] for the soundness argument. Both halves transfer:
///
/// * **The table.** [`verify_logup_virtual_ext`] takes it as an argument the
///   VERIFIER derives, never one it is handed. For `committed_wide_exp` that is
///   `merged_table(tab, hi_bits(tab.live_bits, span), λ, μ)`, where `tab` comes
///   from the public config, `span` from the params, and `λ`/`μ` are
///   `challenge_goldilocks2` squeezes already in the transcript. What refuses a
///   substitution is [`rhs_sum_ext`] against the verifier's own table, and
///   `the_verifier_refuses_a_table_substituted_at_equal_length` executes it at a
///   LIVE row.
/// * **The multiplicities.** Bound exactly as in the base twin, by the identical
///   encoding — `absorb_logup_public_is_injective_in_m` covers both entry points.
///
/// **This moves the FS image of every ext arm, and NO golden moved with it.**
/// All six `fs_transcript_fingerprint_golden*` gates pass unre-pinned, which is
/// the expected result rather than a surprise: the only non-test caller of
/// [`verify_logup_virtual_ext`] is [`crate::committed_wide_exp`], whose own
/// module doc says NOT WIRED — `resident::attn::sound` still runs the reveal — and
/// the only binary that drives it is `examples/cwexp_ab.rs`. The base twin's
/// re-pin was needed because `committed_cast_lean` is reachable under
/// `ZKML_LOGUP_CAST`; nothing analogous exists here.
///
/// **No `wire::VERSION` bump is taken, and it is a judgement.** Same shape as
/// the base twin's (`resident::model::sound::FS_GOLDEN_V1`) but stronger: there is
/// not even a flag to turn this on, so no `.zkp` is produced or consumed over
/// these transcripts and a v9 file is unaffected. **What flips it:** wiring
/// `committed_wide_exp` into `resident::attn::sound` or any other default path, or
/// shipping any artefact produced by `cwexp_ab`. Either makes this a
/// v9-against-v9 incompatibility and it must take a version then.
pub fn absorb_logup_public_ext(transcript: &mut Transcript, table: &[E], m: &[u64]) {
    absorb_logup_shape(transcript, table.len(), m);
}

/// The shared body of [`absorb_logup_public`] and [`absorb_logup_public_ext`]:
/// the two lengths, the nonzero count, then the nonzero `(index, count)` pairs.
fn absorb_logup_shape(transcript: &mut Transcript, table_len: usize, m: &[u64]) {
    let hits: Vec<usize> =
        m.par_iter().enumerate().filter_map(|(j, &mj)| (mj != 0).then_some(j)).collect();
    transcript.absorb_u64s(&[table_len as u64, m.len() as u64, hits.len() as u64]);
    let mut pairs = Vec::with_capacity(hits.len() * 2);
    for &j in &hits {
        pairs.push(j as u64);
        pairs.push(m[j]);
    }
    transcript.absorb_u64s(&pairs);
}

/// A/B switch for [`batch_inverse`], for the same-session measurement only.
///
/// Both settings produce **the same bits**, so this cannot change a proof — it
/// exists because stored denominators in this repo have drifted 1.5× at one
/// nominal shape, so the naive and batched arms have to alternate in ONE
/// process to be comparable. Default ON.
static BATCH_INV_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// See [`BATCH_INV_ON`]. Measurement only; the output is bit-identical either
/// way (`batch_inverse_matches_the_naive_inversion`).
pub fn set_batch_inverse(on: bool) {
    BATCH_INV_ON.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn batch_inverse(v: &[E]) -> Option<Vec<E>> {
    if !BATCH_INV_ON.load(std::sync::atomic::Ordering::Relaxed) {
        return v.iter().map(|x| x.inverse()).collect();
    }
    let out: Option<Vec<Vec<E>>> = v
        .par_chunks(INV_CHUNK)
        .map(|chunk| {
            // prefix[i] = v[0]·…·v[i]
            let mut prefix = Vec::with_capacity(chunk.len());
            let mut acc = E::one();
            for &x in chunk {
                acc *= x;
                prefix.push(acc);
            }
            let mut inv = acc.inverse()?;
            let mut res = vec![E::zero(); chunk.len()];
            for i in (0..chunk.len()).rev() {
                let pre = if i == 0 { E::one() } else { prefix[i - 1] };
                res[i] = inv * pre;
                inv *= chunk[i];
            }
            Some(res)
        })
        .collect();
    Some(out?.concat())
}

// ---------------------------------------------------------------------------
// The VIRTUAL-witness LogUp — the lever `FUSED_CAST_COSTING.md` §4 prices at
// "−2 one LogUp instance", taken together with the "−12 doubly-committed limb
// concatenations" of `COMMITTED_CAST_DESIGN.md` §6.4.
//
// `prove_logup` above requires the looked-up column to be COMMITTED, because it
// opens it at `pt_b` to tie it back. That commitment is pure redundancy whenever
// the column is an AFFINE form in columns that are already committed — the
// λ-folded alphabet tuple and every limb concatenation in this file are exactly
// that. Here the witness is never committed: the verifier SOLVES the
// well-formedness identity for `w(pt_b)` and hands it back, and the caller
// checks it against its own reconstruction from the constituents' openings.
//
// That fusion is a soundness improvement as well as a cost one: there is no
// longer a separate folded column that could disagree with the columns it is
// supposed to be the fold of. `MUT_FOLD_OVERRIDE` exists in this file because
// that gap is real; in the virtual form it cannot be expressed.
// ---------------------------------------------------------------------------

/// A [`LogupInst`] with the witness column's commitment and opening removed.
pub struct LogupInstVirtual {
    pub multiplicities: Vec<u64>,
    pub h0_comm: LigeroCommitment,
    pub h1_comm: LigeroCommitment,
    pub sc_a: SumcheckExtProof,
    pub sc_b: Sumcheck3ExtProof,
    pub h0_a: E,
    pub h1_a: E,
    pub h0_a_proof: LigeroProofExt,
    pub h1_a_proof: LigeroProofExt,
    pub h0_b: E,
    pub h1_b: E,
    pub h0_b_proof: LigeroProofExt,
    pub h1_b_proof: LigeroProofExt,
    /// `field_k3`: the third base column of `h` (`h = h0 + X h1 + X^2 h2`).
    #[cfg(feature = "field_k3")]
    pub h2: HelperCol2,
}

/// The `c2` helper column of a `field_k3` [`LogupInstVirtual`].
#[cfg(feature = "field_k3")]
pub struct HelperCol2 {
    pub comm: LigeroCommitment,
    pub a: E,
    pub a_proof: LigeroProofExt,
    pub b: E,
    pub b_proof: LigeroProofExt,
}

/// `h(pt_a)` and `h(pt_b)` from the opened helper columns, `sum_i X^i h_i`.
fn helper_values(inst: &LogupInstVirtual) -> (E, E) {
    let a = inst.h0_a + ext_unit() * inst.h1_a;
    let b = inst.h0_b + ext_unit() * inst.h1_b;
    #[cfg(feature = "field_k3")]
    let (a, b) = {
        let x2 = crate::goldilocks::ext_basis(2);
        (a + x2 * inst.h2.a, b + x2 * inst.h2.b)
    };
    (a, b)
}

/// Verifier mirror for [`prove_logup_virtual`]. Returns `(pt_b, w(pt_b))` — the
/// value the witness MLE **must** take, solved from the well-formedness identity
/// `prod_b = eq(τ, pt_b)·h(pt_b)·(α − w(pt_b))`. The caller is what binds it: it
/// must equal the caller's own reconstruction from the committed constituents,
/// or the lookup was about a different column.
pub fn verify_logup_virtual(
    table: &[B],
    n_vars: usize,
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    inst: &LogupInstVirtual,
) -> Option<(Vec<E>, E)> {
    if inst.multiplicities.len() != table.len() {
        return None;
    }
    absorb_logup_public(transcript, table, &inst.multiplicities);
    let alpha = challenge_goldilocks2(transcript);
    let s = rhs_sum(alpha, table, &inst.multiplicities)?;
    pcs.absorb_commitment_root(&inst.h0_comm, transcript);
    pcs.absorb_commitment_root(&inst.h1_comm, transcript);
    #[cfg(feature = "field_k3")]
    pcs.absorb_commitment_root(&inst.h2.comm, transcript);

    let (pt_a, h_a) = verify_ext(s, n_vars, &inst.sc_a, transcript)?;
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let (pt_b, prod_b) = verify3_ext(E::one(), n_vars, &inst.sc_b, transcript)?;

    if !pcs.verify_ext(&inst.h0_comm, &pt_a, inst.h0_a, &inst.h0_a_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&inst.h1_comm, &pt_a, inst.h1_a, &inst.h1_a_proof, n_vars, transcript) {
        return None;
    }
    #[cfg(feature = "field_k3")]
    if !pcs.verify_ext(&inst.h2.comm, &pt_a, inst.h2.a, &inst.h2.a_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&inst.h0_comm, &pt_b, inst.h0_b, &inst.h0_b_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&inst.h1_comm, &pt_b, inst.h1_b, &inst.h1_b_proof, n_vars, transcript) {
        return None;
    }
    #[cfg(feature = "field_k3")]
    if !pcs.verify_ext(&inst.h2.comm, &pt_b, inst.h2.b, &inst.h2.b_proof, n_vars, transcript) {
        return None;
    }
    let (ha_open, h_b) = helper_values(inst);
    if ha_open != h_a {
        return None;
    }
    let denom = eq_point(&tau, &pt_b) * h_b;
    // `eq(τ, pt_b) = 0` or `h(pt_b) = 0` would leave `w(pt_b)` undetermined and
    // the lookup unbound. Both are negligible for an honest prover, and neither
    // is something to accept: refuse rather than guess.
    let inv = denom.inverse()?;
    let w_b = alpha - prod_b * inv;
    Some((pt_b, w_b))
}

// ---------------------------------------------------------------------------
// THE EXTENSION-VALUED TWIN — why it exists.
//
// Every caller of [`prove_logup_virtual`] looks up a TUPLE, not a scalar: the
// lean cast folds `(a, q)` as `a + λ·q`, `committed_wide_exp` folds `(lo, t0)` as
// `lo + λ·t0`. With λ drawn from the BASE field the fold is a Schwartz–Zippel
// argument over GF(p), and its error is
//
//     Pr_λ[ a forged pair lands on SOME folded table row ] ≤ |table| / p .
//
// (For a fixed wrong pair `(a*, b*)` and each row `j`, `a* + λb* = a_j + λb_j`
// has exactly one root in λ when `b* ≠ b_j` and none when `b* = b_j ∧ a* ≠ a_j`;
// so the bad set has at most |table| elements.
// `a_base_field_fold_accepts_a_pair_the_table_does_not_contain` EXHIBITS the whole
// set and counts it.)
//
// The lean cast is usually quoted at 2^-56 from its 256-row alphabet. That is not
// its figure: its LogUp instance is over the MERGED table — the alphabet AND every
// active range sub-table, μ-tagged — which
// `the_lean_casts_merged_table_is_2p16_rows_not_256` MEASURES at `2^16` rows at the
// live `frac_bits`, so the lean cast's fold is **2^-48**, per element and (by the
// paragraph below) argument-level alike. It is not on a shipping prover path. At
// `committed_wide_exp`'s `2^25`-row pair table it is **2^-39**, which is the
// binding soundness term of the whole proof (Ligero at T = 241 is 2^-100, FS is
// 2^-100). 2^-39 is a level a Fiat-Shamir grinder can reach.
//
// Drawing λ from GF(p²) fixes it with no change to the argument: the bad set is
// UNCHANGED — every root `(a_j − a*)/(b* − b_j)` is a quotient of base-field
// elements and therefore still lies in GF(p) ⊂ GF(p²) — but it is now a subset of
// a field that is `p` times larger, so the error is `|table| / p²` = **2^-103** at
// the same 2^25 rows. `an_extension_fold_refuses_the_same_forgery` executes both
// halves of that sentence.
//
// **THAT IS PER ELEMENT, AND IT IS ALSO THE WHOLE-ARGUMENT BOUND. The union does
// NOT run over positions.** Issue #20 read the per-element figure, unioned it over
// the `N = L·H·S² ≈ 2^33` covered positions of the reference shape (L = 16,
// H = 32 q-heads, S = 4096) and got `N·|table|/p² ≈ 2^-70`, 30 bits under the
// 2^-100 floor. That union is a valid upper bound but it is loose by the whole
// factor N, because a LogUp instance proves that EVERY element of the folded
// witness is a table value. A prover that plants K forged pairs needs all K folds
// to collide at the ONE squeezed λ, so its win set is the INTERSECTION of the K
// bad sets, not their union — and an intersection cannot exceed any one member:
//
//     Pr_λ[ the argument accepts a forged pair ] ≤ |table| / p²  for every N.
//
// The bound is attained (K identical forged pairs give an intersection equal to
// the single-pair bad set) and cannot be beaten, so `|table|/p²` is tight, not
// conservative. Three things make the conjunction real rather than an artefact of
// how the bound is written, each checked in code rather than asserted here:
//
//   * the forged positions are fixed BEFORE λ exists —
//     `committed_wide_exp::verify_committed_wide_exp` absorbs all eight column
//     commitment roots (`absorb_statement`) and only then squeezes λ;
//   * the looked-up value is rebuilt from openings of exactly those commitments
//     (`slot0 = open_lk[C_LO] + λ·open_lk[C_T0]`, tied to `want_w_b`), so no
//     column can be swapped in after λ;
//   * `multiplicities` / `multiplicities_ext` (above) refuse the moment ANY
//     element is off-table, and `rhs_sum_ext` is recomputed by the verifier from
//     its OWN `merged_table`, so a forged position cannot be quietly dropped.
//
// `many_forgeries_are_conjunctive_so_the_bound_does_not_scale_with_n` executes it:
// three forgeries with 1534 λ in the union, and the set the real `multiplicities`
// admits is exactly the 1-element intersection. #20 is retired by that test.
//
// The only cost is that the looked-up column is now GF(p²)-valued, which is what
// this twin is: `w` and `table` are `E`, the helper `h = 1/(α − w)` was ALREADY
// `E` in the base form, and both sum-checks are unchanged. See
// `prove_logup_virtual_ext` for the prover half and the measured delta.
// ---------------------------------------------------------------------------

/// Verifier mirror for `prove_logup_virtual_ext` — [`verify_logup_virtual`] over a
/// GF(p²)-valued table. Returns `(pt_b, w(pt_b))`; the caller must still tie
/// `w(pt_b)` to its own reconstruction from the committed constituents.
pub fn verify_logup_virtual_ext(
    table: &[E],
    n_vars: usize,
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    inst: &LogupInstVirtual,
) -> Option<(Vec<E>, E)> {
    verify_logup_virtual_ext_hiding(table, n_vars, pcs, transcript, inst, false)
}

/// The `h0`/`h1` helper columns are committed at `n_vars +` this many zero
/// coordinates, so a hiding pad is a promise even below `lc_split`'s floor
/// (`committed_rowscale::n_pad_vars`'s idiom). Zero when `hide` is false: the
/// open arm commits the unextended column, byte-identical to before.
pub fn helper_pad_vars(n_vars: usize, queries: usize, hide: bool) -> usize {
    crate::committed_rowscale::n_pad_vars(n_vars, queries, hide)
}

/// `p ‖ 0^e`: a claim on a column is the same claim on its zero-extension.
pub fn zero_extended(p: &[E], e: usize) -> Vec<E> {
    let mut q = p.to_vec();
    q.resize(p.len() + e, E::zero());
    q
}

/// [`verify_logup_virtual_ext`] with the helper columns' HIDING CLASS stated by
/// the caller (issue #99 D2: the MLP gate LogUp under
/// `HidingPolicy::ACTIVATIONS`). The class is DERIVED here, never read off the
/// proof: `inst.h0_comm`/`h1_comm` contribute their ROOTS only, so a prover
/// cannot declare one, and `verify_ext` refuses an opening that disagrees in
/// either direction (`v.len()`, the mask row).
pub fn verify_logup_virtual_ext_hiding(
    table: &[E],
    n_vars: usize,
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    inst: &LogupInstVirtual,
    hide: bool,
) -> Option<(Vec<E>, E)> {
    if inst.multiplicities.len() != table.len() {
        return None;
    }
    absorb_logup_public_ext(transcript, table, &inst.multiplicities);
    let alpha = challenge_goldilocks2(transcript);
    let s = rhs_sum_ext(alpha, table, &inst.multiplicities)?;
    pcs.absorb_commitment_root(&inst.h0_comm, transcript);
    pcs.absorb_commitment_root(&inst.h1_comm, transcript);
    #[cfg(feature = "field_k3")]
    pcs.absorb_commitment_root(&inst.h2.comm, transcript);

    let (pt_a, h_a) = verify_ext(s, n_vars, &inst.sc_a, transcript)?;
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let (pt_b, prod_b) = verify3_ext(E::one(), n_vars, &inst.sc_b, transcript)?;

    let e = helper_pad_vars(n_vars, pcs.queries, hide);
    let h0c = LigeroCommitment::with_hiding(inst.h0_comm.root, hide);
    let h1c = LigeroCommitment::with_hiding(inst.h1_comm.root, hide);
    #[cfg(feature = "field_k3")]
    let h2c = LigeroCommitment::with_hiding(inst.h2.comm.root, hide);
    let (xa, xb, nv) = (zero_extended(&pt_a, e), zero_extended(&pt_b, e), n_vars + e);
    if !pcs.verify_ext(&h0c, &xa, inst.h0_a, &inst.h0_a_proof, nv, transcript) {
        return None;
    }
    if !pcs.verify_ext(&h1c, &xa, inst.h1_a, &inst.h1_a_proof, nv, transcript) {
        return None;
    }
    #[cfg(feature = "field_k3")]
    if !pcs.verify_ext(&h2c, &xa, inst.h2.a, &inst.h2.a_proof, nv, transcript) {
        return None;
    }
    if !pcs.verify_ext(&h0c, &xb, inst.h0_b, &inst.h0_b_proof, nv, transcript) {
        return None;
    }
    if !pcs.verify_ext(&h1c, &xb, inst.h1_b, &inst.h1_b_proof, nv, transcript) {
        return None;
    }
    #[cfg(feature = "field_k3")]
    if !pcs.verify_ext(&h2c, &xb, inst.h2.b, &inst.h2.b_proof, nv, transcript) {
        return None;
    }
    let (ha_open, h_b) = helper_values(inst);
    if ha_open != h_a {
        return None;
    }
    let denom = eq_point(&tau, &pt_b) * h_b;
    let inv = denom.inverse()?;
    let w_b = alpha - prod_b * inv;
    Some((pt_b, w_b))
}


#[cfg(test)]
mod mult_tests {
    use super::*;
    use ark_ff::UniformRand;
    use std::collections::HashMap;

    /// The body `multiplicities` replaced, transcribed. The gate is that the fast
    /// one agrees with it ELEMENT FOR ELEMENT: the counts are absorbed into the
    /// transcript, so one differing entry is a moved FS golden.
    fn reference(w: &[B], table: &[B]) -> Option<Vec<u64>> {
        let idx: HashMap<B, usize> = table.iter().enumerate().map(|(j, &t)| (t, j)).collect();
        let mut m = vec![0u64; table.len()];
        for &v in w {
            m[*idx.get(&v)?] += 1;
        }
        Some(m)
    }

    fn reference_ext(w: &[E], table: &[E]) -> Option<Vec<u64>> {
        let idx: HashMap<E, usize> = table.iter().enumerate().map(|(j, &t)| (t, j)).collect();
        let mut m = vec![0u64; table.len()];
        for &v in w {
            m[*idx.get(&v)?] += 1;
        }
        Some(m)
    }

    fn xs(seed: u64) -> impl FnMut() -> u64 {
        let mut st = seed | 1;
        move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        }
    }

    /// A table with DUPLICATE entries and a witness with a SKEWED hit
    /// distribution. Both are deliberate: a uniform witness over a duplicate-free
    /// table would pass with any correct counting scheme, and would not catch the
    /// tie-break — `HashMap::from_iter` keeps the LAST index for a repeated key,
    /// so a first-wins index map produces a different (equally "valid-looking")
    /// multiplicity vector and a different transcript.
    fn fixture() -> (Vec<B>, Vec<B>) {
        let mut r = xs(0x243F_6A88_85A3_08D3);
        // 512 distinct values, then 64 of them repeated — so 576 entries with a
        // duplicated tail whose LAST occurrence must be the one that is counted.
        let mut table: Vec<B> = (0..512u64).map(|i| B::from(i.wrapping_mul(0x9E37_79B9_7F4A_7C15))).collect();
        for i in 0..64usize {
            table.push(table[i * 7 % 512]);
        }
        // 3/4 of the mass in the bottom eighth: a softmax digit column's shape.
        let w: Vec<B> = (0..1usize << 14)
            .map(|_| {
                let x = r();
                let i = if x & 3 == 0 { (x >> 8) as usize % table.len() } else { (x >> 8) as usize % 64 };
                table[i]
            })
            .collect();
        (w, table)
    }

    #[test]
    fn multiplicities_is_bit_identical_to_the_hashmap_body() {
        let (w, table) = fixture();
        let got = multiplicities(&w, &table).expect("in table");
        let want = reference(&w, &table).expect("in table");
        assert_eq!(got, want, "the multiplicity vector is absorbed — it may not move by one count");
        // Non-vacuity: the fixture must actually exercise duplicates and skew.
        assert!(table.len() > table.iter().collect::<std::collections::HashSet<_>>().len(), "no duplicates");
        assert!(want.iter().filter(|&&c| c == 0).count() > 0, "every entry hit — no skew");
        assert_eq!(want.iter().sum::<u64>(), w.len() as u64, "counts must total the witness length");
    }

    /// The tie-break, isolated and made to FAIL WITHOUT THE RULE. A duplicated
    /// table value must be counted at its LAST index, never its first.
    #[test]
    fn a_duplicated_table_entry_is_counted_at_its_last_index() {
        let table = vec![B::from(7u64), B::from(9u64), B::from(7u64)];
        let w = vec![B::from(7u64); 5];
        let got = multiplicities(&w, &table).expect("in table");
        assert_eq!(got, reference(&w, &table).unwrap());
        assert_eq!(got, vec![0, 0, 5], "last duplicate wins, as `HashMap::from_iter` overwrites");
        assert_ne!(got, vec![5, 0, 0], "first-wins would be a different transcript");
    }

    #[test]
    fn an_out_of_table_value_still_refuses() {
        let (mut w, table) = fixture();
        w[1234] = B::from(u64::MAX - 3); // not a table value
        assert!(multiplicities(&w, &table).is_none(), "an out-of-table witness must not count");
        assert!(reference(&w, &table).is_none());
    }

    #[test]
    fn multiplicities_ext_is_bit_identical_to_the_hashmap_body() {
        let mut rng = ark_std::test_rng();
        let table: Vec<E> = (0..300).map(|_| E::rand(&mut rng)).collect();
        let mut r = xs(0xDEAD_BEEF_CAFE_F00D);
        let w: Vec<E> = (0..1usize << 12)
            .map(|_| {
                let x = r();
                let i = if x & 3 == 0 { (x >> 8) as usize % table.len() } else { (x >> 8) as usize % 32 };
                table[i]
            })
            .collect();
        assert_eq!(multiplicities_ext(&w, &table).unwrap(), reference_ext(&w, &table).unwrap());
        let mut bad = w.clone();
        bad[7] = E::rand(&mut rng);
        assert!(multiplicities_ext(&bad, &table).is_none());
    }

    /// ISSUE #68, BOTH STEPS. `prove_wexp_shared_lookup` sums one multiplicity
    /// vector per BLOCK into the layer's single `m`; [`multiplicities_ext_into`]
    /// does that addition inside the count instead (step 1), and
    /// [`ExtTableIndex`] additionally hoists the index out of the block loop and
    /// turns the count round (step 2). All three must agree ENTRY FOR ENTRY —
    /// `m` is absorbed into the transcript, so one differing count is a moved
    /// FS golden. Step 2 is the one that can silently drift: it reaches the
    /// last-position rule through `LimbIndex`'s overwrite rather than through a
    /// `fetch_max` over table positions.
    ///
    /// Both table sizes, so the WITNESS-INDEXED branch (the live wide-exp shape,
    /// `|table| > HIST_MAX_ENTRIES` and `|table| > |w|`) and the histogram branch
    /// are both walked. The table has DUPLICATE values with 3/4 of the witness
    /// mass on them, so the last-position rule carries most of the counts rather
    /// than merely being present; and one block's witness is off-table, so the
    /// `None` path is exercised on the accumulating form too.
    #[test]
    fn the_accumulating_form_is_bit_identical_to_summing_the_returned_vectors() {
        let mut rng = ark_std::test_rng();
        for &n in &[300usize, HIST_MAX_ENTRIES + 1] {
            let mut table: Vec<E> = (0..n).map(|_| E::rand(&mut rng)).collect();
            // `7` is a unit mod 64, so EVERY one of the first 64 positions is
            // duplicated later: under first-wins they would carry the counts.
            for i in 0..64usize {
                table.push(table[i * 7 % 64]);
            }
            let mut r = xs(0x1234_5678_9ABC_DEF0 ^ n as u64);
            let blocks: Vec<Vec<E>> = (0..5)
                .map(|_| {
                    (0..1usize << 10)
                        .map(|_| {
                            let x = r();
                            let i = if x & 3 == 0 {
                                (x >> 8) as usize % table.len()
                            } else {
                                (x >> 8) as usize % 64
                            };
                            table[i]
                        })
                        .collect()
                })
                .collect();
            assert_eq!(
                table.len() > HIST_MAX_ENTRIES && table.len() > blocks[0].len(),
                n > HIST_MAX_ENTRIES,
                "one pass must take the witness-indexed branch and the other must not"
            );

            // The old path: a fresh vector per block, summed by the caller.
            let mut want = vec![0u64; table.len()];
            for b in &blocks {
                let mb = multiplicities_ext(b, &table).expect("in table");
                for (a, c) in want.iter_mut().zip(&mb) {
                    *a += c;
                }
            }
            // STEP 1: accumulated in place, index still rebuilt per block.
            let mut got = vec![0u64; table.len()];
            for b in &blocks {
                multiplicities_ext_into(b, &table, &mut got).expect("in table");
            }
            assert_eq!(got, want, "the aggregated multiplicities are absorbed — they may not move by one count");

            // STEP 2: one TABLE-side index for all the blocks. Same vector, and
            // for the same reason — `LimbIndex` keeps the LAST position holding
            // a value, which is what the witness-indexed branch's `fetch_max`
            // computes. The duplicated head below proves it is not first-wins.
            let mut got2 = vec![0u64; table.len()];
            {
                let idx = ExtTableIndex::new(&table);
                for b in &blocks {
                    idx.multiplicities_into(b, &mut got2).expect("in table");
                }
                assert_eq!(idx.index_bytes(), (2 * table.len()).next_power_of_two() * 4);
            }
            assert_eq!(got2, want, "the prebuilt table index must not move a single count");

            // Non-vacuity, and the tie-break made to bite: the duplicated head
            // positions must be EMPTY and their last copies must carry the mass.
            assert_eq!(want.iter().sum::<u64>(), (blocks.len() * (1 << 10)) as u64);
            assert!(want[..64].iter().all(|&c| c == 0), "first-wins would count here — last position must win");
            assert!(want[n..].iter().sum::<u64>() > (blocks.len() * (1 << 10) / 2) as u64, "the duplicated tail carries the mass");

            // The `None` path, on both forms.
            let mut bad = blocks[1].clone();
            bad[7] = E::rand(&mut rng);
            assert!(multiplicities_ext(&bad, &table).is_none(), "an out-of-table value must refuse");
            let mut acc = vec![0u64; table.len()];
            assert!(
                multiplicities_ext_into(&bad, &table, &mut acc).is_none(),
                "the accumulating form must refuse the same witness"
            );
            assert!(
                ExtTableIndex::new(&table).multiplicities_into(&bad, &mut acc).is_none(),
                "the prebuilt table index must refuse the same witness"
            );
        }
    }

    /// Bigger than one probe chunk and bigger than the index's load factor
    /// resize point, so the parallel split and the linear probing are both real.
    #[test]
    fn the_parallel_split_agrees_with_the_serial_reference_at_scale() {
        let mut r = xs(0x0BAD_C0DE_1234_5678);
        let table: Vec<B> = (0..4096u64).map(B::from).collect();
        let w: Vec<B> = (0..1usize << 18).map(|_| table[(r() >> 8) as usize % 4096]).collect();
        assert_eq!(multiplicities(&w, &table).unwrap(), reference(&w, &table).unwrap());
    }

    /// THE WITNESS-INDEXED BRANCH — `|table| > HIST_MAX_ENTRIES` and
    /// `|table| > |w|`, which is the live wide-exp shape. Duplicate table
    /// entries AND a value that appears at several positions, so the
    /// `fetch_max` tie-break is exercised and not merely present.
    #[test]
    fn the_witness_indexed_branch_agrees_with_the_serial_reference() {
        let n = HIST_MAX_ENTRIES + 1;
        // Distinct body, then a duplicated tail: every duplicated value now has
        // its LAST occurrence beyond the first, in a different rayon chunk.
        let mut table: Vec<B> =
            (0..n as u64).map(|i| B::from(i.wrapping_mul(0x9E37_79B9_7F4A_7C15))).collect();
        for i in 0..1024usize {
            table.push(table[i * 61 % 4096]);
        }
        let mut r = xs(0x5EED_1234_ABCD_4321);
        let w: Vec<B> = (0..1usize << 12)
            .map(|_| {
                let x = r();
                table[if x & 3 == 0 { (x >> 8) as usize % table.len() } else { (x >> 8) as usize % 4096 }]
            })
            .collect();
        assert!(table.len() > HIST_MAX_ENTRIES && table.len() > w.len(), "wrong branch");
        assert_eq!(multiplicities(&w, &table).unwrap(), reference(&w, &table).unwrap());
        let mut bad = w.clone();
        bad[7] = B::from(1u64);
        assert!(multiplicities(&bad, &table).is_none(), "out-of-table must refuse on this branch");
        // Empty witness: all-zero multiplicities, not a panic.
        assert_eq!(multiplicities(&[], &table).unwrap(), vec![0u64; table.len()]);
    }

    /// THE OTHER BRANCH. Every test above sits under [`HIST_MAX_ENTRIES`] and so
    /// exercises only the histogram shape; this one is one entry over the
    /// threshold and, with `|w| ≥ |table|`, takes the index-vector shape. Same
    /// answer, by construction — but "by construction" is what the census exists
    /// to distrust.
    #[test]
    fn the_index_vector_branch_agrees_with_the_serial_reference() {
        let n = HIST_MAX_ENTRIES + 1;
        let table: Vec<B> = (0..n as u64).map(|i| B::from(i.wrapping_mul(0x9E37_79B9_7F4A_7C15))).collect();
        let mut r = xs(0xFEED_FACE_DEAD_BEEF);
        // `|w| ≥ |table|` is what keeps this on the index-vector branch — the
        // witness-indexed one takes over the moment the table is the wider side.
        let w: Vec<B> = (0..n)
            .map(|_| {
                let x = r();
                table[if x & 3 == 0 { (x >> 8) as usize % n } else { (x >> 8) as usize % 97 }]
            })
            .collect();
        assert!(table.len() > HIST_MAX_ENTRIES && table.len() <= w.len(), "wrong branch");
        assert_eq!(multiplicities(&w, &table).unwrap(), reference(&w, &table).unwrap());
        let mut bad = w.clone();
        bad[3] = B::from(1u64);
        assert!(multiplicities(&bad, &table).is_none(), "out-of-table must refuse on this branch too");
    }

    /// `m` is the one thing here a prover CHOOSES, so the sparse absorb has to
    /// separate every pair of multiplicity vectors the dense one did. Six
    /// mutations that each keep the previous encoding's shape: move a count to a
    /// different index, split one count into two, change a count, add a hit,
    /// remove a hit, and pad the vector to a different length with zeros. Every
    /// one must move the squeezed challenge.
    #[test]
    fn absorb_logup_public_is_injective_in_m() {
        let table: Vec<B> = (0..16u64).map(B::from).collect();
        let squeeze = |m: &[u64], t: &[B]| {
            let mut tr = Transcript::new(b"absorb-injectivity");
            absorb_logup_public(&mut tr, t, m);
            challenge_goldilocks2(&mut tr)
        };
        let base = {
            let mut m = vec![0u64; 16];
            m[3] = 5;
            m[11] = 2;
            m
        };
        let want = squeeze(&base, &table);
        let fs: [&dyn Fn(&mut Vec<u64>); 5] = [
            &|m| {
                m[3] = 0; // the count MOVES to another index
                m[4] = 5;
            },
            &|m| {
                m[3] = 3; // the count SPLITS
                m[4] = 2;
            },
            &|m| m[3] = 6,  // a count changes
            &|m| m[7] = 1,  // a hit appears
            &|m| m[11] = 0, // a hit disappears
        ];
        let variants: Vec<Vec<u64>> = fs
            .iter()
            .map(|f| {
                let mut v = base.clone();
                f(&mut v);
                v
            })
            .collect();
        for (i, v) in variants.iter().enumerate() {
            assert_ne!(squeeze(v, &table), want, "mutation {i} did not move the challenge");
        }
        // A zero-padded vector is a DIFFERENT statement even though its nonzero
        // pairs are identical — `m.len()` is what says so.
        let mut padded = base.clone();
        padded.extend([0u64; 16]);
        let wide: Vec<B> = (0..32u64).map(B::from).collect();
        assert_ne!(squeeze(&padded, &wide), want, "the length is not bound");
        // The table's CONTENTS are deliberately not absorbed; its LENGTH is.
        let same_len: Vec<B> = (0..16u64).map(|i| B::from(i + 100)).collect();
        assert_eq!(squeeze(&base, &same_len), want, "table contents are bound by rhs_sum, not here");

        // THE EXT TWIN, through its own entry point: same shape must give the
        // same image (one shared body), so every mutation above is separated
        // there too, and the ext table's contents are just as unbound.
        let squeeze_ext = |m: &[u64], t: &[E]| {
            let mut tr = Transcript::new(b"absorb-injectivity");
            absorb_logup_public_ext(&mut tr, t, m);
            challenge_goldilocks2(&mut tr)
        };
        let etable: Vec<E> = (0..16u64).map(|i| crate::goldilocks::ext_from_coords(core::array::from_fn(|c| [B::from(i + 7), B::from(i + 13), B::from(91u64)][c]))).collect();
        assert_eq!(squeeze_ext(&base, &etable), want, "the ext twin must absorb the same shape");
        for (i, v) in variants.iter().enumerate() {
            assert_ne!(squeeze_ext(v, &etable), want, "ext mutation {i} did not move the challenge");
        }
        let ewide: Vec<E> = (0..32u64).map(|i| crate::goldilocks::lift(B::from(i))).collect();
        assert_ne!(squeeze_ext(&padded, &ewide), want, "the ext length is not bound");
    }

    /// The dense `rhs_sum` body, transcribed. The gate is EQUALITY OF THE FIELD
    /// ELEMENT, because `s` is what `sc_a`'s claimed sum is checked against: one
    /// differing bit is a verifier that refuses an honest proof.
    fn rhs_sum_dense(alpha: E, table: &[B], m: &[u64]) -> Option<E> {
        let dens: Vec<E> = table.iter().map(|&tj| alpha - lift(tj)).collect();
        let invs = batch_inverse(&dens)?;
        let mut s = E::zero();
        for (&mj, &iv) in m.iter().zip(&invs) {
            s += crate::goldilocks::lift(B::from(mj)) * iv;
        }
        Some(s)
    }

    /// The SPARSE case this exists for: a table two orders of magnitude wider
    /// than the witness, so >99 % of the terms are `0 · anything`. Plus the
    /// degenerate ends (all-zero `m`, fully dense `m`) and a duplicate-bearing
    /// table, where the two bodies must still agree element for element.
    #[test]
    fn rhs_sum_skips_zeros_bit_identically() {
        let alpha = crate::goldilocks::ext_from_coords(core::array::from_fn(|c| [B::from(0xDEAD_BEEF_u64), B::from(0x1234_5678_u64), B::from(91u64)][c]));
        let (w, dup_table) = fixture();
        let cases: Vec<(Vec<B>, Vec<u64>)> = vec![
            // wide table, sparse hits — the live shape in miniature
            {
                let t: Vec<B> = (0..1u64 << 14).map(|i| B::from(i.wrapping_mul(0x9E37_79B9_7F4A_7C15))).collect();
                let mut r = xs(0xC0FF_EE00_1234_5678);
                let ws: Vec<B> = (0..64).map(|_| t[(r() >> 8) as usize % t.len()]).collect();
                let m = multiplicities(&ws, &t).unwrap();
                (t, m)
            },
            // duplicate-bearing table, skewed witness
            (dup_table.clone(), multiplicities(&w, &dup_table).unwrap()),
            // all-zero multiplicities: the sum is 0 and nothing is inverted
            (dup_table.clone(), vec![0u64; dup_table.len()]),
            // fully dense: no term is skipped, so the two bodies do the same work
            (dup_table.clone(), (0..dup_table.len() as u64).map(|j| j + 1).collect()),
        ];
        for (i, (t, m)) in cases.iter().enumerate() {
            let want = rhs_sum_dense(alpha, t, m).expect("dense reference");
            let got = rhs_sum(alpha, t, m).expect("sparse body");
            assert_eq!(got, want, "case {i}: rhs_sum moved");
        }
        // A length mismatch is refused rather than indexed out of bounds.
        assert!(rhs_sum(alpha, &dup_table, &[1u64]).is_none());
    }

    /// The dense `rhs_sum_ext` body, transcribed — the form the ext twin carried
    /// until the gather was ported across.
    fn rhs_sum_ext_dense(alpha: E, table: &[E], m: &[u64]) -> Option<E> {
        let dens: Vec<E> = table.iter().map(|&tj| alpha - tj).collect();
        let invs = batch_inverse(&dens)?;
        let mut s = E::zero();
        for (&mj, &iv) in m.iter().zip(&invs) {
            s += crate::goldilocks::lift(B::from(mj)) * iv;
        }
        Some(s)
    }

    /// [`rhs_sum_skips_zeros_bit_identically`] for the GF(p²) table. Same four
    /// cases and the same gate — `s` is what `sc_a`'s claimed sum is checked
    /// against, so one differing bit is a verifier that refuses an honest proof.
    #[test]
    fn rhs_sum_ext_skips_zeros_bit_identically() {
        let alpha = crate::goldilocks::ext_from_coords(core::array::from_fn(|c| [B::from(0x0BAD_C0DE_u64), B::from(0xFEED_FACE_u64), B::from(91u64)][c]));
        let lift_all = |v: &[B]| -> Vec<E> {
            v.iter().map(|&x| crate::goldilocks::ext_from_coords(core::array::from_fn(|c| [x, x + B::from(1u64), B::from(91u64)][c]))).collect()
        };
        let (w, dup_base) = fixture();
        // Lifting is injective, so the duplicate structure and the skew survive.
        let dup_table = lift_all(&dup_base);
        let dup_m = multiplicities_ext(&lift_all(&w), &dup_table).unwrap();
        let cases: Vec<(Vec<E>, Vec<u64>)> = vec![
            // wide table, sparse hits — the live shape in miniature
            {
                let t: Vec<E> = (0..1u64 << 14)
                    .map(|i| crate::goldilocks::ext_from_coords(core::array::from_fn(|c| [B::from(i.wrapping_mul(0x9E37_79B9_7F4A_7C15)), B::from(i ^ 0x5A5A), B::from(91u64)][c])))
                    .collect();
                let mut r = xs(0xC0FF_EE00_1234_5678);
                let ws: Vec<E> = (0..64).map(|_| t[(r() >> 8) as usize % t.len()]).collect();
                let m = multiplicities_ext(&ws, &t).unwrap();
                (t, m)
            },
            // duplicate-bearing table, skewed witness
            (dup_table.clone(), dup_m.clone()),
            // all-zero multiplicities: the sum is 0 and nothing is inverted
            (dup_table.clone(), vec![0u64; dup_table.len()]),
            // fully dense: no term is skipped, so the two bodies do the same work
            (dup_table.clone(), (0..dup_table.len() as u64).map(|j| j + 1).collect()),
        ];
        // Non-vacuity: the sparse case must actually be sparse.
        assert!(cases[0].1.iter().filter(|&&c| c == 0).count() * 100 > 99 * cases[0].1.len());
        assert!(dup_m.iter().any(|&c| c == 0), "the duplicate case must skip something");
        for (i, (t, m)) in cases.iter().enumerate() {
            let want = rhs_sum_ext_dense(alpha, t, m).expect("dense reference");
            let got = rhs_sum_ext(alpha, t, m).expect("sparse body");
            assert_eq!(got, want, "case {i}: rhs_sum_ext moved");
        }
        // A length mismatch is refused rather than indexed out of bounds.
        assert!(rhs_sum_ext(alpha, &dup_table, &[1u64]).is_none());
        // The `None`-narrowing, EXHIBITED: α on a zero-multiplicity table entry
        // used to refuse an honest proof and now does not, while α on a HIT
        // still refuses — nothing a prover steers, since α is squeezed after `m`.
        let t = vec![crate::goldilocks::lift(B::from(3u64)), crate::goldilocks::lift(B::from(5u64))];
        let m = vec![0u64, 4];
        assert!(rhs_sum_ext_dense(t[0], &t, &m).is_none(), "the dense form refused this");
        assert!(rhs_sum_ext(t[0], &t, &m).is_some(), "a dead pole must no longer refuse");
        assert!(rhs_sum_ext(t[1], &t, &m).is_none(), "a LIVE pole must still refuse");
    }
}
