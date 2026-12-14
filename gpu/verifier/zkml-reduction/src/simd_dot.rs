//! Exact dot products of 64-bit words with small u32 words, in u128.
//!
//! This is the only file of the verifier crate with SIMD `unsafe`. A scalar
//! twin computes the same exact sums; the AVX2 path is used only when the CPU
//! reports AVX2 at run time and `set_scalar_only(false)` holds (default). The
//! AVX-512 path (8 lanes, same sums) is used when the CPU reports AVX-512F and
//! `set_avx512_off(false)` holds (default); it is a speed path only.

use std::sync::atomic::{AtomicBool, Ordering};

/// Every `y[i]` handed to `dot_u32` is below `2^Y_BITS`.
pub const Y_BITS: u32 = 25;

static SCALAR_ONLY: AtomicBool = AtomicBool::new(false);
static AVX512_OFF: AtomicBool = AtomicBool::new(false);

/// Keep the 8-lane path off (`--no-avx512` of `zkml_verify_file`, A/B timing,
/// differential tests). The AVX2 path stays on.
pub fn set_avx512_off(on: bool) {
    AVX512_OFF.store(on, Ordering::Relaxed);
}

/// Force the scalar path (`--no-simd` of `zkml_verify_file`, differential tests).
pub fn set_scalar_only(on: bool) {
    SCALAR_ONLY.store(on, Ordering::Relaxed);
}

#[cfg(target_arch = "x86_64")]
fn have_avx2() -> bool {
    std::is_x86_feature_detected!("avx2")
}

#[cfg(not(target_arch = "x86_64"))]
fn have_avx2() -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
fn have_avx512() -> bool {
    std::is_x86_feature_detected!("avx512f")
}

/// Whether `dot_u32` runs the 8-lane path now.
pub fn avx512_in_use() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        simd_in_use() && !AVX512_OFF.load(Ordering::Relaxed) && have_avx512()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether `dot_u32` runs a SIMD path now (AVX2 or AVX-512).
pub fn simd_in_use() -> bool {
    !SCALAR_ONLY.load(Ordering::Relaxed) && have_avx2()
}

/// A slice of words below `2^Y_BITS`: only [`Checked::new`] and [`SmallWords`]
/// make one, so `dot_u32` cannot see an unchecked word.
#[derive(Clone, Copy)]
pub struct Checked<'a>(&'a [u32]);

impl<'a> Checked<'a> {
    /// `None` if a word is not below `2^Y_BITS` (a release check).
    pub fn new(y: &'a [u32]) -> Option<Self> {
        y.iter().all(|&v| v < 1u32 << Y_BITS).then_some(Checked(y))
    }
    pub fn as_slice(&self) -> &'a [u32] {
        self.0
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    /// A sub-range keeps the bound.
    pub fn slice(&self, r: std::ops::Range<usize>) -> Checked<'a> {
        Checked(&self.0[r])
    }
}

/// An owned table of words below `2^Y_BITS`, checked once.
#[derive(Clone)]
pub struct SmallWords(std::sync::Arc<[u32]>);

impl SmallWords {
    pub fn new(w: std::sync::Arc<[u32]>) -> Option<Self> {
        const POOLED_MIN: usize = 1 << 20;
        let ok = if w.len() >= POOLED_MIN && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            w.par_iter().all(|&v| v < 1u32 << Y_BITS)
        } else {
            w.iter().all(|&v| v < 1u32 << Y_BITS)
        };
        ok.then_some(SmallWords(w))
    }
    pub fn all(&self) -> Checked<'_> {
        Checked(&self.0)
    }
}

/// `sum_i e[d][i] * y[i]` exactly, for each `d`. All slices have one length.
pub fn dot_u32<const D: usize>(e: [&[u64]; D], y: Checked<'_>) -> [u128; D] {
    let y = y.0;
    assert!(e.iter().all(|s| s.len() == y.len()), "dot_u32: unequal lengths");
    #[cfg(target_arch = "x86_64")]
    {
        if avx512_in_use() {
            // SAFETY: AVX-512F was detected at run time on this line's condition.
            return unsafe { x86::dot_u32_512(e, y) };
        }
        if simd_in_use() {
            // SAFETY: AVX2 was detected at run time on this very line's condition.
            return unsafe { x86::dot_u32(e, y) };
        }
    }
    dot_u32_scalar(e, y)
}

/// The scalar twin.
pub fn dot_u32_scalar<const D: usize>(e: [&[u64]; D], y: &[u32]) -> [u128; D] {
    let mut acc = [0u128; D];
    for (i, &yi) in y.iter().enumerate() {
        for d in 0..D {
            acc[d] += e[d][i] as u128 * yi as u128;
        }
    }
    acc
}

/// The AVX2 path (public for the differential tests).
#[cfg(target_arch = "x86_64")]
pub fn dot_u32_avx2<const D: usize>(e: [&[u64]; D], y: Checked<'_>) -> Option<[u128; D]> {
    let y = y.0;
    assert!(e.iter().all(|s| s.len() == y.len()), "dot_u32: unequal lengths");
    if !have_avx2() {
        return None;
    }
    // SAFETY: AVX2 was just detected.
    Some(unsafe { x86::dot_u32(e, y) })
}

/// The AVX-512 path (public for the differential tests).
#[cfg(target_arch = "x86_64")]
pub fn dot_u32_avx512<const D: usize>(e: [&[u64]; D], y: Checked<'_>) -> Option<[u128; D]> {
    let y = y.0;
    assert!(e.iter().all(|s| s.len() == y.len()), "dot_u32: unequal lengths");
    if !have_avx512() {
        return None;
    }
    // SAFETY: AVX-512F was just detected.
    Some(unsafe { x86::dot_u32_512(e, y) })
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use core::arch::x86_64::*;

    /// Chunks of 4 summed before the lanes are flushed to u128: a lane holds
    /// at most 64 products of `< 2^32 * 2^25`, below `2^63`.
    const BLOCK: usize = 64;

    #[target_feature(enable = "avx2")]
    fn load_e(s: &[u64]) -> __m256i {
        assert_eq!(s.len(), 4);
        // SAFETY: 4 u64 are 32 readable bytes; the load is unaligned.
        unsafe { _mm256_loadu_si256(s.as_ptr() as *const __m256i) }
    }

    #[target_feature(enable = "avx2")]
    fn load_y(s: &[u32]) -> __m256i {
        assert_eq!(s.len(), 4);
        // SAFETY: 4 u32 are 16 readable bytes; the load is unaligned.
        unsafe { _mm256_cvtepu32_epi64(_mm_loadu_si128(s.as_ptr() as *const __m128i)) }
    }

    #[target_feature(enable = "avx2")]
    fn sum4(v: __m256i) -> u128 {
        _mm256_extract_epi64::<0>(v) as u64 as u128
            + _mm256_extract_epi64::<1>(v) as u64 as u128
            + _mm256_extract_epi64::<2>(v) as u64 as u128
            + _mm256_extract_epi64::<3>(v) as u64 as u128
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn dot_u32<const D: usize>(e: [&[u64]; D], y: &[u32]) -> [u128; D] {
        let n = y.len();
        let mut total = [0u128; D];
        let mut i = 0;
        while i + 4 <= n {
            let blk = ((n - i) / 4).min(BLOCK);
            let mut lo = [_mm256_setzero_si256(); D];
            let mut hi = [_mm256_setzero_si256(); D];
            for c in 0..blk {
                let at = i + 4 * c;
                let yv = load_y(&y[at..at + 4]);
                for d in 0..D {
                    let ev = load_e(&e[d][at..at + 4]);
                    lo[d] = _mm256_add_epi64(lo[d], _mm256_mul_epu32(ev, yv));
                    hi[d] = _mm256_add_epi64(hi[d], _mm256_mul_epu32(_mm256_srli_epi64::<32>(ev), yv));
                }
            }
            for d in 0..D {
                total[d] += sum4(lo[d]) + (sum4(hi[d]) << 32);
            }
            i += 4 * blk;
        }
        for j in i..n {
            for d in 0..D {
                total[d] += e[d][j] as u128 * y[j] as u128;
            }
        }
        total
    }

    #[target_feature(enable = "avx512f")]
    fn load_e8(s: &[u64]) -> __m512i {
        assert_eq!(s.len(), 8);
        // SAFETY: 8 u64 are 64 readable bytes; the load is unaligned.
        unsafe { _mm512_loadu_si512(s.as_ptr() as *const _) }
    }

    #[target_feature(enable = "avx512f")]
    fn load_y8(s: &[u32]) -> __m512i {
        assert_eq!(s.len(), 8);
        // SAFETY: 8 u32 are 32 readable bytes; the load is unaligned.
        unsafe { _mm512_cvtepu32_epi64(_mm256_loadu_si256(s.as_ptr() as *const __m256i)) }
    }

    #[target_feature(enable = "avx512f")]
    fn sum8(v: __m512i) -> u128 {
        sum4(_mm512_extracti64x4_epi64::<0>(v)) + sum4(_mm512_extracti64x4_epi64::<1>(v))
    }

    /// The same sums as [`dot_u32`], 8 lanes wide. A lane holds at most `BLOCK`
    /// products of `< 2^32 * 2^25`, below `2^63`, so a lane never wraps.
    #[target_feature(enable = "avx512f")]
    pub(super) fn dot_u32_512<const D: usize>(e: [&[u64]; D], y: &[u32]) -> [u128; D] {
        let n = y.len();
        let mut total = [0u128; D];
        let mut i = 0;
        while i + 8 <= n {
            let blk = ((n - i) / 8).min(BLOCK);
            let mut lo = [_mm512_setzero_si512(); D];
            let mut hi = [_mm512_setzero_si512(); D];
            for c in 0..blk {
                let at = i + 8 * c;
                let yv = load_y8(&y[at..at + 8]);
                for d in 0..D {
                    let ev = load_e8(&e[d][at..at + 8]);
                    lo[d] = _mm512_add_epi64(lo[d], _mm512_mul_epu32(ev, yv));
                    hi[d] = _mm512_add_epi64(hi[d], _mm512_mul_epu32(_mm512_srli_epi64::<32>(ev), yv));
                }
            }
            for d in 0..D {
                total[d] += sum8(lo[d]) + (sum8(hi[d]) << 32);
            }
            i += 8 * blk;
        }
        for j in i..n {
            for d in 0..D {
                total[d] += e[d][j] as u128 * y[j] as u128;
            }
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xs(x: &mut u64) -> u64 {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        *x
    }

    fn both<const D: usize>(e: [&[u64]; D], y: &[u32], what: &str) {
        let want = dot_u32_scalar(e, y);
        let yc = Checked::new(y).expect("test words are below 2^Y_BITS");
        #[cfg(target_arch = "x86_64")]
        {
            if let Some(got) = dot_u32_avx2(e, yc) {
                assert_eq!(got, want, "avx2 vs scalar: {what}, len {}", y.len());
            }
            if let Some(got) = dot_u32_avx512(e, yc) {
                assert_eq!(got, want, "avx512 vs scalar: {what}, len {}", y.len());
            }
            set_avx512_off(true);
            assert_eq!(dot_u32(e, yc), want, "dispatch with avx512 off: {what}");
            set_avx512_off(false);
        }
        set_scalar_only(true);
        assert_eq!(dot_u32(e, yc), want, "forced scalar: {what}");
        set_scalar_only(false);
        assert_eq!(dot_u32(e, yc), want, "dispatch: {what}");
    }

    #[test]
    fn words_at_or_above_the_bound_are_refused() {
        assert!(Checked::new(&[0, 1, (1 << Y_BITS) - 1]).is_some());
        assert!(Checked::new(&[0, 1 << Y_BITS]).is_none());
        assert!(Checked::new(&[u32::MAX]).is_none());
        assert!(SmallWords::new(vec![1u32 << Y_BITS].into()).is_none());
        let w = SmallWords::new(vec![5u32, 6, 7].into()).unwrap();
        assert_eq!(w.all().slice(1..3).as_slice(), &[6, 7]);
    }

    /// Whether the AVX-512 arm runs: `Ok(true)` run, `Ok(false)` skip, `Err` fail. A CPU without avx512f skips, unless
    /// `ZKML_REQUIRE_AVX512` is on (the step of a box that has the silicon): then the missing CPU is a FAILURE, so a
    /// green run on that step always means the arm ran (`AVX512_PATH live: N`).
    fn avx512_arm_decision(have_avx512f: bool, required: bool) -> Result<bool, String> {
        match (have_avx512f, required) {
            (true, _) => Ok(true),
            (false, false) => Ok(false),
            (false, true) => Err("ZKML_REQUIRE_AVX512 is set but this CPU has no avx512f: the AVX-512 arm cannot run".to_string()),
        }
    }

    #[test]
    fn avx512_arm_cannot_skip_when_it_is_required() {
        assert_eq!(avx512_arm_decision(true, false), Ok(true));
        assert_eq!(avx512_arm_decision(true, true), Ok(true));
        assert_eq!(avx512_arm_decision(false, false), Ok(false), "control: a CPU without avx512f skips when not required");
        assert!(avx512_arm_decision(false, true).is_err(), "required and absent must FAIL, not skip");
    }

    /// On a CPU with AVX-512F the 8-lane path runs (not skipped), equals the scalar twin on every tail length around 8 and
    /// across the 64-chunk flush, and a changed word changes its sums (the comparator is live). With
    /// `ZKML_REQUIRE_AVX512=1` a CPU without avx512f fails this test (no skip).
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx512_path_runs_and_equals_the_twin_when_the_cpu_has_it() {
        match avx512_arm_decision(is_x86_feature_detected!("avx512f"), crate::runtime::flag("ZKML_REQUIRE_AVX512")) {
            Ok(true) => {}
            Ok(false) => {
                eprintln!("AVX512_PATH skipped: no avx512f on this CPU");
                return;
            }
            Err(m) => panic!("AVX512_PATH required: {m}"),
        }
        let ymax = (1u32 << Y_BITS) - 1;
        let mut x = 0xA5A5_5A5A_1357_9BDFu64;
        let mut checked = 0usize;
        for n in (0..=40usize).chain([63, 64, 65, 511, 512, 513, 515, 4097, 100_003]) {
            let e0: Vec<u64> = (0..n).map(|_| xs(&mut x)).collect();
            let e1: Vec<u64> = (0..n).map(|_| xs(&mut x)).collect();
            let e2 = vec![u64::MAX; n];
            let y: Vec<u32> = (0..n).map(|_| (xs(&mut x) as u32) & ymax).collect();
            let ymx = vec![ymax; n];
            for yy in [&y, &ymx] {
                let yc = Checked::new(yy).expect("below bound");
                let want = dot_u32_scalar([e0.as_slice(), e1.as_slice(), e2.as_slice()], yy);
                let got = dot_u32_avx512([e0.as_slice(), e1.as_slice(), e2.as_slice()], yc).expect("avx512f was detected");
                assert_eq!(got, want, "avx512 D=3 len {n}");
                let want1 = dot_u32_scalar([e2.as_slice()], yy);
                assert_eq!(dot_u32_avx512([e2.as_slice()], yc).unwrap(), want1, "avx512 D=1 max len {n}");
                checked += n;
            }
            if n > 0 {
                let mut bad = e0.clone();
                bad[n - 1] ^= 1;
                let yc = Checked::new(&ymx).unwrap();
                let a = dot_u32_avx512([e0.as_slice()], yc).unwrap();
                let b = dot_u32_avx512([bad.as_slice()], yc).unwrap();
                assert_ne!(a, b, "comparator control: a flipped bit in the last word must change the sum (len {n})");
            }
        }
        assert!(checked > 100_000);
        eprintln!("AVX512_PATH live: {checked} element products checked against the scalar twin");
    }

    #[test]
    fn edge_classes_agree() {
        let ymax = (1u32 << Y_BITS) - 1;
        for n in [0usize, 1, 2, 3, 4, 5, 7, 8, 255, 256, 257, 259, 4096, 4097, (1 << 21) + 3] {
            let mut x = 0xDEAD_BEEF_1234_5678u64 ^ n as u64;
            let rnd: Vec<u64> = (0..n).map(|_| xs(&mut x)).collect();
            let rnd2: Vec<u64> = (0..n).map(|_| xs(&mut x)).collect();
            let rnd3: Vec<u64> = (0..n).map(|_| xs(&mut x)).collect();
            let yr: Vec<u32> = (0..n).map(|_| (xs(&mut x) as u32) & ymax).collect();
            let all = vec![ymax; n];
            let zero_y = vec![0u32; n];
            let one_y = vec![1u32; n];
            let max_e = vec![u64::MAX; n];
            let p1 = vec![0xFFFF_FFFF_0000_0000u64; n]; // p - 1
            let zero_e = vec![0u64; n];
            for (e, y, w) in [
                (&rnd, &yr, "random"),
                (&max_e, &all, "max e, max y"),
                (&p1, &all, "p-1, max y"),
                (&zero_e, &yr, "zero e"),
                (&rnd, &zero_y, "zero y"),
                (&rnd, &one_y, "unit y"),
                (&max_e, &one_y, "max e, unit y"),
            ] {
                both([e.as_slice()], y, w);
            }
            both([rnd.as_slice(), rnd2.as_slice(), rnd3.as_slice()], &yr, "D=3 random");
            both([max_e.as_slice(), p1.as_slice()], &all, "D=2 max");
        }
    }

    /// At least 1e8 random element products in a release run.
    #[test]
    fn random_inputs_agree() {
        let total: usize = if cfg!(debug_assertions) { 2_000_000 } else { 120_000_000 };
        let mut x = 0x0123_4567_89AB_CDEFu64;
        let mut done = 0usize;
        while done < total {
            let n = (xs(&mut x) % 100_000) as usize + 1;
            let e: Vec<u64> = (0..n).map(|_| xs(&mut x)).collect();
            let y: Vec<u32> = (0..n).map(|_| (xs(&mut x) as u32) >> (32 - Y_BITS)).collect();
            both([e.as_slice()], &y, "random");
            done += n;
        }
        assert!(done >= total);
    }
}
