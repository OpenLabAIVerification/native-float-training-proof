//! Version-4 mlp.h form B1 on the device (spec 11.3 (e)): the witness
//! columns, the non-saturable cast legs, the POW column and the cast DS.
//! Not wired into a proof; the entries are for D2's composed tests (MT7).

use crate::gpu1to1::ak3::{Class, DevBuf, DevErr, E3, Eng, MONO_WORDS, ONE, P, Sc, ScrubBuf, ZERO};
use crate::gpu1to1::ak3_b1_ffi as ffi;
use std::ffi::c_void;

/// Prover and screen refusal names (spec 11.3 (e1)).
pub const NAME_LOW: &str = "mlp.h block frac below 10";
pub const NAME_HIGH: &str = "mlp.h frac F outside [10, 53]";
pub const NAME_ORDER: &str = "mlp.h frac range inverted";

const E_RANGE: u32 = 1;
const E_LEG: u32 = 2;
const E_FRAC: u32 = 4;
/// The widest cell block the scan kernel takes: `n_c <= 12`.
pub const CELL_LOG_MAX: u32 = 12;

#[derive(Debug)]
pub enum B1Err {
    /// A refusal of 11.3 (e1) by its name.
    Refused(&'static str),
    /// A cell with `abs(W) >= 2^62` or a column word not below `p`.
    Range,
    /// A cast leg outside its width, or a block frac outside `[F_lo, F]`.
    Leg(u32),
    Shape(&'static str),
    Dev(DevErr),
}

impl From<DevErr> for B1Err {
    fn from(e: DevErr) -> B1Err {
        B1Err::Dev(e)
    }
}

pub type B1Res<T> = Result<T, B1Err>;

fn rc_ok(rc: i32, at: &'static str) -> B1Res<()> {
    if rc != 0 { Err(B1Err::Dev(DevErr::Cuda { rc, at })) } else { Ok(()) }
}

/// Tests: a T-SC1 log window holds the write side; each B1 entry the read side.
#[cfg(test)]
pub(crate) mod log_iso {
    use std::cell::Cell;
    use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

    static RW: RwLock<()> = RwLock::new(());
    thread_local! {
        static HOLDER: Cell<bool> = const { Cell::new(false) };
        static DEPTH: Cell<u32> = const { Cell::new(0) };
        static BYPASS: Cell<bool> = const { Cell::new(false) };
    }

    /// The read side for 1 entry call; none for the holder, nested or bypassed.
    pub(crate) struct Entry(Option<RwLockReadGuard<'static, ()>>);
    pub(crate) fn entry() -> Entry {
        if HOLDER.with(|h| h.get()) || DEPTH.with(|d| d.get()) > 0 || BYPASS.with(|b| b.get()) {
            return Entry(None);
        }
        let g = RW.read().unwrap_or_else(|e| e.into_inner());
        DEPTH.with(|d| d.set(1));
        Entry(Some(g))
    }
    impl Drop for Entry {
        fn drop(&mut self) {
            if self.0.is_some() {
                DEPTH.with(|d| d.set(0));
            }
        }
    }

    /// The write side for a T-SC1 test's log window.
    pub(crate) struct Hold(#[allow(dead_code)] RwLockWriteGuard<'static, ()>);
    pub(crate) fn hold() -> Hold {
        let g = RW.write().unwrap_or_else(|e| e.into_inner());
        HOLDER.with(|h| h.set(true));
        Hold(g)
    }
    impl Drop for Hold {
        fn drop(&mut self) {
            HOLDER.with(|h| h.set(false));
        }
    }
    pub(crate) fn bypass(on: bool) {
        BYPASS.with(|b| b.set(on));
    }
}

/// Switches the launch log of the B1 kernels (T-SC1): 4 words per launch
/// (id, grid, block, dynamic smem). Turning it on clears the log.
pub fn launch_log(on: bool) -> B1Res<()> {
    // SAFETY: no pointers.
    rc_ok(unsafe { ffi::zkml_1to1_ak3b1_log(on as i32) }, "ak3b1::log")
}

pub fn launch_log_read() -> B1Res<Vec<u32>> {
    let mut n = 0u64;
    // SAFETY: a null buffer asks for the length only.
    rc_ok(unsafe { ffi::zkml_1to1_ak3b1_log_read(std::ptr::null_mut(), 0, &mut n) }, "ak3b1::log_read")?;
    let mut v = vec![0u32; n as usize];
    // SAFETY: `v` holds `n` words.
    rc_ok(unsafe { ffi::zkml_1to1_ak3b1_log_read(v.as_mut_ptr(), n, &mut n) }, "ak3b1::log_read")?;
    Ok(v)
}

/// The 3 screens of (e1) in their order: block frac, `F`, range order.
pub fn screen(f_lo: u32, f: u32) -> Result<(), &'static str> {
    if f_lo < 10 {
        return Err(NAME_LOW);
    }
    if !(10..=53).contains(&f) {
        return Err(NAME_HIGH);
    }
    if f_lo > f {
        return Err(NAME_ORDER);
    }
    Ok(())
}

/// Honest `f_b` of a block maximum `m`: the least `f` with `m <= 448 2^f`.
pub fn opf(m: u64) -> u32 {
    let q = m.div_ceil(448);
    if q <= 1 { 0 } else { 64 - (q - 1).leading_zeros() }
}

/// The B1 columns of one layer (committed in P2): canonical base words.
pub struct B1Cols {
    pub n_c: u32,
    pub n_b: u32,
    pub f_lo: u32,
    pub f: u32,
    /// `f_b` per block, `u32`, 2 per word.
    pub fb: ScrubBuf,
    /// First maximum of each block, `u32`, 2 per word (secret).
    pub xs: ScrubBuf,
    pub oh: ScrubBuf,
    pub sig: ScrubBuf,
    pub v: ScrubBuf,
    pub t: ScrubBuf,
    pub l0: ScrubBuf,
    pub l1: ScrubBuf,
    pub l2: ScrubBuf,
    pub phi: ScrubBuf,
    pub plo: ScrubBuf,
}

impl B1Cols {
    pub fn n_h(&self) -> u32 {
        self.n_c + self.n_b
    }
}

fn st(eng: &Eng) -> *mut c_void {
    eng.stream().raw()
}

fn u32_words(n: usize) -> usize {
    n.div_ceil(2).max(1)
}

/// Splits the `u32` view of downloaded words.
pub fn u32s(w: &[u64], n: usize) -> Vec<u32> {
    (0..n).map(|i| (w[i / 2] >> (32 * (i % 2))) as u32).collect()
}

fn err_word(eng: &Eng, e: &DevBuf<u32>) -> B1Res<u32> {
    Ok(e.download_on(eng.stream())?.first().copied().unwrap_or(E_RANGE))
}

fn err_new(eng: &Eng) -> B1Res<DevBuf<u32>> {
    Ok(DevBuf::<u32>::zeroed_on(1, Class::Work, eng.stream())?)
}

fn err_check(w: u32) -> B1Res<()> {
    if w & E_RANGE != 0 {
        return Err(B1Err::Range);
    }
    if w & (E_LEG | E_FRAC) != 0 {
        return Err(B1Err::Leg(w));
    }
    Ok(())
}

/// The witness of form B1 from the `h` cells `w` (signed words, cell `x` =
/// block `x >> n_c`, in-block cell `x & (2^n_c - 1)`). Refuses by name,
/// before any other work reads the result. `F` and `F_lo` are read back
/// (P1 ledger values, declared).
pub fn b1_witness(eng: &Eng, w: &DevBuf<u64>, n_c: u32, n_b: u32) -> B1Res<B1Cols> {
    #[cfg(test)]
    let _iso = log_iso::entry();
    if n_c > CELL_LOG_MAX || n_b > 31 || n_c + n_b > 40 {
        return Err(B1Err::Shape("b1_witness: n_c or n_b too large"));
    }
    let (n, nb) = (1usize << (n_c + n_b), 1usize << n_b);
    if w.len() != n {
        return Err(B1Err::Shape("b1_witness: the cell count differs from 2^(n_c + n_b)"));
    }
    let s = st(eng);
    let mut fb = eng.zeroed(u32_words(nb))?;
    let mut xs = eng.zeroed(u32_words(nb))?;
    let mut wv = eng.zeroed(nb)?;
    let mut summary = eng.zeroed(8)?;
    let err = err_new(eng)?;
    let ep = err.ptr() as *mut u32;
    // SAFETY: buffers sized for `nb` blocks; the stream is ours.
    rc_ok(
        unsafe { ffi::zkml_1to1_ak3b1_scan(w.ptr(), n_c, nb as u64, fb.ptr_mut() as *mut u32, xs.ptr_mut() as *mut u32, wv.ptr_mut(), ep, s) },
        "ak3b1::scan",
    )?;
    // SAFETY: `fb` holds `nb` u32; `summary` 8 words.
    rc_ok(unsafe { ffi::zkml_1to1_ak3b1_red(fb.ptr() as *const u32, nb as u64, summary.ptr_mut(), s) }, "ak3b1::red")?;
    let sm = summary.download_on(eng.stream())?;
    let e = err_word(eng, &err)?;
    if e & E_RANGE != 0 {
        return Err(B1Err::Range);
    }
    if sm[4] & 1 != 0 {
        return Err(B1Err::Refused(NAME_LOW));
    }
    if sm[4] & 2 != 0 {
        return Err(B1Err::Refused(NAME_HIGH));
    }
    let (f, f_lo) = (sm[0] as u32, sm[1] as u32);
    screen(f_lo, f).map_err(B1Err::Refused)?;
    let mut oh = eng.zeroed(n)?;
    // SAFETY: `oh` holds `n` words; `xs` holds `nb` u32.
    rc_ok(unsafe { ffi::zkml_1to1_ak3b1_oh(xs.ptr() as *const u32, n_c, n as u64, oh.ptr_mut(), s) }, "ak3b1::oh")?;
    let mut cols: Vec<ScrubBuf> = Vec::new();
    for _ in 0..8 {
        cols.push(eng.zeroed(nb)?);
    }
    let ptrs: Vec<*mut u64> = cols.iter_mut().map(|c| c.ptr_mut()).collect();
    // SAFETY: 8 columns of `nb` words each; `summary` holds the k_red output.
    rc_ok(
        unsafe { ffi::zkml_1to1_ak3b1_blk(fb.ptr() as *const u32, wv.ptr(), summary.ptr(), nb as u64, ptrs.as_ptr(), ep, s) },
        "ak3b1::blk",
    )?;
    err_check(err_word(eng, &err)?)?;
    let mut it = cols.into_iter();
    let mut take = || it.next().ok_or(B1Err::Shape("b1_witness: column"));
    Ok(B1Cols {
        n_c,
        n_b,
        f_lo,
        f,
        fb,
        xs,
        oh,
        sig: take()?,
        v: take()?,
        t: take()?,
        l0: take()?,
        l1: take()?,
        l2: take()?,
        phi: take()?,
        plo: take()?,
    })
}

/// `POW[i] = 2^(F_lo + (i >> 8)) mod p` on the 2^16 rows of the `mlp.h` table.
pub fn pow_col(eng: &Eng, f_lo: u32) -> B1Res<ScrubBuf> {
    #[cfg(test)]
    let _iso = log_iso::entry();
    let mut o = eng.zeroed(1 << 16)?;
    // SAFETY: `o` holds 2^16 words.
    rc_ok(unsafe { ffi::zkml_1to1_ak3b1_pow(f_lo, o.ptr_mut(), st(eng)) }, "ak3b1::pow")?;
    Ok(o)
}

/// The cast legs of the non-saturable table at each block frac (1.6.2, 1.6.3).
pub struct CastLegs {
    /// Limbs per leg: `ceil((F + 6) / 24)`.
    pub k: u32,
    /// Field images of `W`, `L`, `H` per cell.
    pub wf: ScrubBuf,
    pub lf: ScrubBuf,
    pub hf: ScrubBuf,
    /// Table row `256 (f_b - F_lo) + code`, `u32`, 2 per word.
    pub idx: ScrubBuf,
    /// Code, `u32`, 2 per word.
    pub code: ScrubBuf,
    /// `ell_t` at word `t 2^n_h`: the limbs of `g1`, then of `g2`; the last
    /// limb of a leg is the integer top limb. A 1-word stub when `ext` is set.
    pub ell: ScrubBuf,
    /// The caller's own `2 k` limb columns (device pointers, `2^n_h` words
    /// each): used instead of `ell` when not empty.
    pub ext: Vec<*const u64>,
}

impl CastLegs {
    /// Limb column `t` (`n` words).
    pub(crate) fn ell_col(&self, t: usize, n: usize) -> *const u64 {
        match self.ext.get(t) {
            Some(&p) => p,
            // SAFETY: column `t` of `ell` is `n` words at word `t n`.
            None => unsafe { self.ell.ptr().add(t * n) },
        }
    }
}

pub fn cast_legs(eng: &Eng, w: &DevBuf<u64>, c: &B1Cols) -> B1Res<CastLegs> {
    cast_legs_ext(eng, w, c, &[])
}

/// As [`cast_legs`] with the `2 k` limb columns taken from `ext` (device
/// pointers of `2^n_h` words, `g1` limbs then `g2` limbs): no `ell` copy.
pub fn cast_legs_ext(eng: &Eng, w: &DevBuf<u64>, c: &B1Cols, ext: &[*const u64]) -> B1Res<CastLegs> {
    #[cfg(test)]
    let _iso = log_iso::entry();
    let n = 1usize << c.n_h();
    let k = (c.f + 6).div_ceil(24);
    if !ext.is_empty() && ext.len() != 2 * k as usize {
        return Err(B1Err::Shape("cast_legs: limb column count"));
    }
    let mut wf = eng.zeroed(n)?;
    let mut lf = eng.zeroed(n)?;
    let mut hf = eng.zeroed(n)?;
    let mut idx = eng.zeroed(u32_words(n))?;
    let mut code = eng.zeroed(u32_words(n))?;
    let mut ell = eng.zeroed(if ext.is_empty() { 2 * k as usize * n } else { 1 })?;
    let err = err_new(eng)?;
    let ellp = if ext.is_empty() { ell.ptr_mut() } else { std::ptr::null_mut() };
    // SAFETY: every buffer is sized for `n` cells (`ell` for `2 k` columns).
    rc_ok(
        unsafe {
            ffi::zkml_1to1_ak3b1_cast(
                w.ptr(),
                c.fb.ptr() as *const u32,
                c.n_c,
                n as u64,
                c.f_lo,
                k,
                wf.ptr_mut(),
                lf.ptr_mut(),
                hf.ptr_mut(),
                idx.ptr_mut() as *mut u32,
                code.ptr_mut() as *mut u32,
                ellp,
                err.ptr() as *mut u32,
                st(eng),
            )
        },
        "ak3b1::cast",
    )?;
    err_check(err_word(eng, &err)?)?;
    Ok(CastLegs { k, wf, lf, hf, idx, code, ell, ext: ext.to_vec() })
}

// ---------------------------------------------------------------------------
// GF(p^3) on the host: the program coefficients of the DS.
// ---------------------------------------------------------------------------

fn bmul(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % P as u128) as u64
}

fn badd(a: u64, b: u64) -> u64 {
    ((a as u128 + b as u128) % P as u128) as u64
}

fn bneg(a: u64) -> u64 {
    if a == 0 { 0 } else { P - a }
}

fn bpow(mut a: u64, mut e: u64) -> u64 {
    let mut r = 1u64;
    while e > 0 {
        if e & 1 == 1 {
            r = bmul(r, a);
        }
        a = bmul(a, a);
        e >>= 1;
    }
    r
}

pub fn e_add(a: E3, b: E3) -> E3 {
    [badd(a[0], b[0]), badd(a[1], b[1]), badd(a[2], b[2])]
}

pub fn e_neg(a: E3) -> E3 {
    [bneg(a[0]), bneg(a[1]), bneg(a[2])]
}

pub fn e_sub(a: E3, b: E3) -> E3 {
    e_add(a, e_neg(b))
}

pub fn e_scale(a: E3, s: u64) -> E3 {
    [bmul(a[0], s), bmul(a[1], s), bmul(a[2], s)]
}

/// Product in `GF(p)[X] / (X^3 - 7)`.
pub fn e_mul(a: E3, b: E3) -> E3 {
    let m = |i: usize, j: usize| bmul(a[i], b[j]);
    let c0 = badd(m(0, 0), bmul(7, badd(m(1, 2), m(2, 1))));
    let c1 = badd(badd(m(0, 1), m(1, 0)), bmul(7, m(2, 2)));
    let c2 = badd(badd(m(0, 2), m(1, 1)), m(2, 0));
    [c0, c1, c2]
}

/// A base-field word as an `E` value.
pub fn e_of(b: u64) -> E3 {
    [b, 0, 0]
}

/// `s(rho)` from `s(0), s(1), s(2), s(3)` (degree 3, Lagrange on 0..3).
pub fn e_eval3(s: &[E3; 4], rho: E3) -> E3 {
    let inv2 = bpow(2, P - 2);
    let inv6 = bpow(6, P - 2);
    let (r1, r2, r3) = (e_sub(rho, e_of(1)), e_sub(rho, e_of(2)), e_sub(rho, e_of(3)));
    // L0 = -(r-1)(r-2)(r-3)/6, L1 = r(r-2)(r-3)/2, L2 = -r(r-1)(r-3)/2, L3 = r(r-1)(r-2)/6
    let l0 = e_scale(e_neg(e_mul(e_mul(r1, r2), r3)), inv6);
    let l1 = e_scale(e_mul(e_mul(rho, r2), r3), inv2);
    let l2 = e_scale(e_neg(e_mul(e_mul(rho, r1), r3)), inv2);
    let l3 = e_scale(e_mul(e_mul(rho, r1), r2), inv6);
    let mut acc = ZERO;
    for (l, v) in [l0, l1, l2, l3].iter().zip(s.iter()) {
        acc = e_add(acc, e_mul(*l, *v));
    }
    acc
}

/// `sum_m c_m prod_j tab[ids_j]`, over the program tables.
type Mono = (E3, Vec<u16>);

fn encode(prog: &[Mono]) -> B1Res<Vec<u64>> {
    let mut w = Vec::with_capacity(MONO_WORDS * prog.len());
    for (c, ids) in prog {
        if ids.is_empty() || ids.len() > 4 {
            return Err(B1Err::Shape("ak3b1: monomial degree"));
        }
        let mut pack = 0u64;
        for (j, &i) in ids.iter().enumerate() {
            pack |= u64::from(i) << (16 * j);
        }
        w.extend_from_slice(&[c[0], c[1], c[2], ids.len() as u64, pack]);
    }
    Ok(w)
}

/// What the DS needs besides the columns. `delta` has `2 k` entries for the
/// cast part (g1 limbs, then g2 limbs), or none for the B1 terms alone.
/// `f` and `f_lo` are the public values of the claim.
pub struct DsIn<'a> {
    pub zeta: &'a [E3],
    pub delta: &'a [E3],
    pub lambda: &'a [E3; 11],
    pub f: u32,
    pub f_lo: u32,
    pub wf: &'a ScrubBuf,
    pub cast: Option<&'a CastLegs>,
    /// Prover fault for forgery tests: cast term `t` moved by +1 at every cell.
    pub bump: Option<usize>,
}

pub struct DsOut {
    /// `sum_t delta_t lambda_t + l8 + l9 2^F + l10 + l11 2^F_lo`.
    pub claim: E3,
    /// The MLE of each cast term at `zeta`.
    pub lambda_t: Vec<E3>,
    /// `s(0) .. s(3)` per round.
    pub rounds: Vec<[E3; 4]>,
    /// Finals in the order of the atom table (errata 6, 7).
    pub finals: Vec<E3>,
}

/// Table ids: the full tables first (OH, W, L, H, g1, g2), then the 8 block
/// columns, then the 2 eq tables.
struct Ids {
    k: usize,
    oh: u16,
    w: u16,
    l: u16,
    h: u16,
    g1: Vec<u16>,
    g2: Vec<u16>,
    blk: [u16; 8],
    e0: u16,
    e1: u16,
    nfull: usize,
    ntab: usize,
}

impl Ids {
    fn new(k: usize) -> Ids {
        let idx = std::cell::Cell::new(0u16);
        let next = || {
            idx.set(idx.get() + 1);
            idx.get() - 1
        };
        let oh = next();
        let w = next();
        let (l, h) = if k > 0 { (next(), next()) } else { (0, 0) };
        let g1: Vec<u16> = (0..k.saturating_sub(1)).map(|_| next()).collect();
        let g2: Vec<u16> = (0..k.saturating_sub(1)).map(|_| next()).collect();
        let nfull = idx.get() as usize;
        let blk = [next(), next(), next(), next(), next(), next(), next(), next()];
        let e0 = next();
        let e1 = next();
        Ids { k, oh, w, l, h, g1, g2, blk, e0, e1, nfull, ntab: idx.get() as usize }
    }
}

/// The DS program and its claim (11.3 (e5)); `lambda_t` from the cast limbs.
fn ds_program(inp: &DsIn<'_>, ix: &Ids, n_c: usize, lambda_t: &[E3]) -> B1Res<(Vec<Mono>, E3)> {
    let k = ix.k;
    let (t_oh, t_w, t_l, t_h) = (ix.oh, ix.w, ix.l, ix.h);
    let (t_g1, t_g2) = (&ix.g1, &ix.g2);
    let [t_sig, t_v, t_t, t_l0, t_l1, t_l2, t_phi, t_plo] = ix.blk;
    let (t_e0, t_e1) = (ix.e0, ix.e1);
    let l = inp.lambda;
    let cc = bpow(bpow(2, P - 2), n_c as u64); // c = 2^-n_c
    let cl = |i: usize| e_scale(l[i - 1], cc); // c lambda_i
    let mut pr: Vec<Mono> = Vec::new();
    let (e0, e1) = (t_e0, t_e1);
    pr.push((l[0], vec![e0, t_oh, t_oh]));
    pr.push((e_neg(l[0]), vec![e0, t_oh]));
    pr.push((l[1], vec![e1, t_oh]));
    pr.push((e_neg(cl(2)), vec![e1]));
    pr.push((l[2], vec![e1, t_oh, t_w]));
    pr.push((e_neg(cl(3)), vec![e1, t_v]));
    pr.push((cl(4), vec![e1, t_sig, t_sig]));
    pr.push((e_neg(cl(4)), vec![e1, t_sig]));
    pr.push((cl(5), vec![e1, t_v]));
    pr.push((e_neg(e_scale(cl(5), 2)), vec![e1, t_sig, t_v]));
    pr.push((e_neg(e_scale(cl(5), 224)), vec![e1, t_t]));
    pr.push((e_neg(cl(5)), vec![e1]));
    pr.push((e_neg(cl(5)), vec![e1, t_l0]));
    pr.push((e_neg(e_scale(cl(5), 1 << 24)), vec![e1, t_l1]));
    pr.push((e_neg(e_scale(cl(5), 1u64 << 48)), vec![e1, t_l2]));
    pr.push((cl(6), vec![e1, t_phi, t_phi]));
    pr.push((e_neg(cl(6)), vec![e1, t_phi]));
    pr.push((cl(7), vec![e1, t_plo, t_plo]));
    pr.push((e_neg(cl(7)), vec![e1, t_plo]));
    pr.push((cl(8), vec![t_phi]));
    pr.push((cl(9), vec![t_phi, t_t]));
    pr.push((cl(10), vec![t_plo]));
    pr.push((cl(11), vec![t_plo, t_t]));
    let mut claim = [0u64; 3];
    for (j, lam) in [(8usize, 1u64), (9, bpow(2, inp.f as u64)), (10, 1), (11, bpow(2, inp.f_lo as u64))] {
        claim = e_add(claim, e_scale(l[j - 1], lam));
    }
    if k > 0 {
        let inv = bpow(bpow(2, P - 2), 24 * (k as u64 - 1));
        let d = inp.delta;
        let (d1_top, d2_top) = (e_scale(d[k - 1], inv), e_scale(d[2 * k - 1], inv));
        pr.push((e_sub(d1_top, d2_top), vec![e0, t_w]));
        pr.push((e_neg(d1_top), vec![e0, t_l]));
        pr.push((d2_top, vec![e0, t_h]));
        for i in 0..k - 1 {
            let p24 = bpow(2, 24 * i as u64);
            pr.push((e_sub(d[i], e_scale(d1_top, p24)), vec![e0, t_g1[i]]));
            pr.push((e_sub(d[k + i], e_scale(d2_top, p24)), vec![e0, t_g2[i]]));
        }
        for t in 0..2 * k {
            claim = e_add(claim, e_mul(d[t], lambda_t[t]));
        }
        if let Some(t) = inp.bump.filter(|&t| t < 2 * k) {
            pr.push((d[t], vec![e0]));
        }
    }
    Ok((pr, claim))
}

/// The reference form: every table at its full size `2^n_h`, the block
/// columns expanded to cells (used for the byte-equality gate of
/// [`mlph_ds`]).
pub fn mlph_ds_dense(
    eng: &Eng,
    c: &B1Cols,
    inp: &DsIn<'_>,
    rho: &mut dyn FnMut(usize, &[E3; 4]) -> E3,
) -> B1Res<DsOut> {
    #[cfg(test)]
    let _iso = log_iso::entry();
    let (n_c, n_b) = (c.n_c as usize, c.n_b as usize);
    let nh = n_c + n_b;
    let n = 1usize << nh;
    if inp.zeta.len() != nh || nh == 0 {
        return Err(B1Err::Shape("mlph_ds: zeta length"));
    }
    let k = inp.cast.map_or(0usize, |x| x.k as usize);
    if inp.cast.is_some() && inp.delta.len() != 2 * k {
        return Err(B1Err::Shape("mlph_ds: delta count"));
    }
    let ix = Ids::new(k);
    let eng_st = st(eng);
    let err = err_new(eng)?;
    let ep = err.ptr() as *mut u32;
    let eq0 = eng.eq(inp.zeta)?;
    let lambda_t = if let Some(cl) = inp.cast {
        let cols: Vec<*const u64> = (0..2 * k).map(|t| cl.ell_col(t, n)).collect();
        eng.dot_batch(&eq0, &cols, 1)?
    } else {
        Vec::new()
    };
    // Slot order = id order: every id gets a table of `n` entries.
    let mut sc = Sc::new(eng, ix.ntab, n)?;
    let lift = |sc: &mut Sc, slot: u16, src: *const u64| -> B1Res<()> {
        // SAFETY: `src` holds `n` canonical words; the slot holds `n` E values.
        rc_ok(unsafe { crate::gpu1to1::ak3_ffi::zkml_1to1_ak3_lift(src, n as u64, sc.slot(slot as usize), ep, eng_st) }, "ak3b1::lift")
    };
    let expand = |sc: &mut Sc, slot: u16, col: &ScrubBuf| -> B1Res<()> {
        // SAFETY: `col` holds `2^n_b` words; the slot holds `n` E values.
        rc_ok(unsafe { ffi::zkml_1to1_ak3b1_expand(col.ptr(), c.n_c, n as u64, sc.slot(slot as usize), ep, eng_st) }, "ak3b1::expand")
    };
    lift(&mut sc, ix.oh, c.oh.ptr())?;
    lift(&mut sc, ix.w, inp.wf.ptr())?;
    if let Some(cl) = inp.cast {
        lift(&mut sc, ix.l, cl.lf.ptr())?;
        lift(&mut sc, ix.h, cl.hf.ptr())?;
        for i in 0..k - 1 {
            lift(&mut sc, ix.g1[i], cl.ell_col(i, n))?;
            lift(&mut sc, ix.g2[i], cl.ell_col(k + i, n))?;
        }
    }
    for (slot, col) in ix.blk.iter().zip(block_cols(c)) {
        expand(&mut sc, *slot, col)?;
    }
    sc.set(eng, ix.e0 as usize, &eq0)?;
    drop(eq0);
    // SAFETY: the slot holds `n` E values; `zeta_hi` is the `n_b` high coordinates.
    eng.eq_skip_into(&inp.zeta[n_c..], n_c, sc.slot(ix.e1 as usize))?;
    err_check(err_word(eng, &err)?)?;
    let (pr, claim) = ds_program(inp, &ix, n_c, &lambda_t)?;
    let prog_host = encode(&pr)?;
    let prog = eng.upload(&prog_host)?;
    let mut rounds = Vec::new();
    if nh > 0 {
        let mut s = sc.round_host(eng, &prog, &prog_host, pr.len(), 3)?;
        for j in 0..nh {
            let s4: [E3; 4] = [s[0], s[1], s[2], s[3]];
            let r = rho(j, &s4);
            rounds.push(s4);
            if j + 1 < nh {
                s = sc.fold_and_round(eng, r, &prog, &prog_host, pr.len(), 3)?;
            } else {
                sc.fold(eng, r)?;
            }
        }
    }
    let fin = sc.finals(eng)?;
    Ok(DsOut { claim, lambda_t, rounds, finals: finals_of(&ix, &fin) })
}

fn block_cols(c: &B1Cols) -> [&ScrubBuf; 8] {
    [&c.sig, &c.v, &c.t, &c.l0, &c.l1, &c.l2, &c.phi, &c.plo]
}

/// Finals in the order of the atom table (errata 6, 7).
fn finals_of(ix: &Ids, fin: &[E3]) -> Vec<E3> {
    let k = ix.k;
    let mut finals = vec![fin[ix.oh as usize], fin[ix.w as usize]];
    if k > 0 {
        finals.push(fin[ix.l as usize]);
        finals.push(fin[ix.h as usize]);
        finals.extend(ix.g1.iter().map(|&i| fin[i as usize]));
        finals.extend(ix.g2.iter().map(|&i| fin[i as usize]));
    }
    finals.extend(ix.blk.iter().map(|&i| fin[i as usize]));
    finals
}

/// Device bytes of the DS tables at `n_h` for the dense and the folded form
/// (E values are 24 B): `(dense, folded)`, `k` limbs per leg, `cast` or not.
/// Transients are not in it: the `eq` table of the lambda dots (24 B x 2^n_h,
/// freed before the tables), the fold scratch (at most 1 GiB), the `eq` of
/// the dense form.
pub fn ds_table_bytes(n_h: u32, n_c: u32, k: u32, cast: bool) -> (u64, u64) {
    let n = 1u64 << n_h;
    let nb = 1u64 << (n_h - n_c);
    let full = if cast { 4 + 2 * (k as u64 - 1) } else { 2 };
    let dense = 24 * n * (full + 10);
    let folded = 24 * (n / 2) * full + 24 * nb * 9 + 24 * (1u64 << n_c);
    (dense, folded)
}

/// The mlp.h cast DS of 11.3 (e5) (the 11 B1 terms, and the cast terms when
/// `cast` is set) on the Sc engine. `rho(j, s)` gives the challenge of round
/// `j` from the sent values. Round `j` binds variable `j`, low first.
///
/// The block columns and `eq(zeta_hi)` stay at `2^n_b` entries: they are
/// constant over the pair in the `n_c` low rounds, and `eq(zeta)` is the
/// product of the folded low `eq` and `eq(zeta_hi)`. Round 0 reads the full
/// tables as base columns (no E copy of `2^n_h` entries exists); its fold
/// writes `2^(n_h - 1)` E values per table. After round `n_c` every table has
/// `2^n_b` entries and the Sc engine takes over.
pub fn mlph_ds(
    eng: &Eng,
    c: &B1Cols,
    inp: &DsIn<'_>,
    rho: &mut dyn FnMut(usize, &[E3; 4]) -> E3,
) -> B1Res<DsOut> {
    #[cfg(test)]
    let _iso = log_iso::entry();
    if c.n_c == 0 {
        return mlph_ds_dense(eng, c, inp, rho);
    }
    let (n_c, n_b) = (c.n_c as usize, c.n_b as usize);
    let nh = n_c + n_b;
    let (n, nb) = (1usize << nh, 1usize << n_b);
    if inp.zeta.len() != nh {
        return Err(B1Err::Shape("mlph_ds: zeta length"));
    }
    let k = inp.cast.map_or(0usize, |x| x.k as usize);
    if inp.cast.is_some() && inp.delta.len() != 2 * k {
        return Err(B1Err::Shape("mlph_ds: delta count"));
    }
    let ix = Ids::new(k);
    let eng_st = st(eng);
    let err = err_new(eng)?;
    let ep = err.ptr() as *mut u32;
    let lambda_t = if let Some(cl) = inp.cast {
        let eq0 = eng.eq(inp.zeta)?;
        let cols: Vec<*const u64> = (0..2 * k).map(|t| cl.ell_col(t, n)).collect();
        eng.dot_batch(&eq0, &cols, 1)?
    } else {
        Vec::new()
    };
    let (pr, claim) = ds_program(inp, &ix, n_c, &lambda_t)?;
    // Low rounds: `eq(zeta)` as the product of the folded low eq and `eq(zeta_hi)`.
    let pr1: Vec<Mono> = pr
        .iter()
        .map(|(cf, ids)| {
            if ids.contains(&ix.e0) {
                let mut v = vec![ix.e0, ix.e1];
                v.extend(ids.iter().copied().filter(|&i| i != ix.e0));
                (*cf, v)
            } else {
                (*cf, ids.clone())
            }
        })
        .collect();
    let mut blk = eng.zeroed(3 * nb * 9)?;
    let blk_slot = |b: &mut ScrubBuf, i: usize| -> *mut u64 {
        // SAFETY: 9 slots of `3 nb` words.
        unsafe { b.ptr_mut().add(3 * nb * i) }
    };
    for (i, col) in block_cols(c).into_iter().enumerate() {
        // SAFETY: `col` holds `2^n_b` words; the slot holds `nb` E values.
        rc_ok(unsafe { ffi::zkml_1to1_ak3b1_expand(col.ptr(), 0, nb as u64, blk_slot(&mut blk, i), ep, eng_st) }, "ak3b1::expand")?;
    }
    eng.eq_into(&inp.zeta[n_c..], blk_slot(&mut blk, 8))?;
    let mut lo = Sc::new(eng, 1, 1usize << n_c)?;
    eng.eq_into(&inp.zeta[..n_c], lo.slot(0))?;
    // The full tables as base columns: round 0 reads them, its fold writes the
    // first E copy (n / 2 entries per table).
    let mut base_cols: Vec<*const u64> = vec![std::ptr::null(); ix.nfull];
    base_cols[ix.oh as usize] = c.oh.ptr();
    base_cols[ix.w as usize] = inp.wf.ptr();
    if let Some(cl) = inp.cast {
        base_cols[ix.l as usize] = cl.lf.ptr();
        base_cols[ix.h as usize] = cl.hf.ptr();
        for i in 0..k - 1 {
            base_cols[ix.g1[i] as usize] = cl.ell_col(i, n);
            base_cols[ix.g2[i] as usize] = cl.ell_col(k + i, n);
        }
    }
    let prog1 = eng.upload(&encode(&pr1)?)?;
    let partials = eng.zeroed(3 * 1024 * 4)?;
    let outb = eng.zeroed(12)?;
    let mut rounds = Vec::new();
    let mut sc: Option<Sc> = None;
    for j in 0..n_c {
        let mut td = [ffi::Td { p: std::ptr::null(), kind: 0, slot: 0 }; ffi::TD_MAX];
        for (id, t) in td.iter_mut().enumerate().take(ix.nfull) {
            *t = if j == 0 {
                ffi::Td { p: base_cols[id], kind: 3, slot: 0 }
            } else {
                ffi::Td { p: std::ptr::null(), kind: 0, slot: id as u32 }
            };
        }
        for (i, &id) in ix.blk.iter().enumerate() {
            td[id as usize] = ffi::Td { p: blk_slot(&mut blk, i) as *const u64, kind: 1, slot: 0 };
        }
        td[ix.e1 as usize] = ffi::Td { p: blk_slot(&mut blk, 8) as *const u64, kind: 1, slot: 0 };
        td[ix.e0 as usize] = ffi::Td { p: lo.slot(0) as *const u64, kind: 2, slot: 0 };
        let (tabs, len) = match &sc {
            Some(sc) => (sc.base(), sc.len),
            None => (blk.ptr(), n),
        };
        // SAFETY: `td` has TD_MAX entries; the tables are sized above; scratch from `eng`.
        rc_ok(
            unsafe {
                ffi::zkml_1to1_ak3b1_round(
                    td.as_ptr(),
                    tabs,
                    len as u64,
                    (n_c - j) as u32,
                    prog1.ptr(),
                    pr1.len() as u32,
                    partials.ptr() as *mut u64,
                    outb.ptr() as *mut u64,
                    eng_st,
                )
            },
            "ak3b1::round",
        )?;
        let w = outb.download_on(eng.stream())?;
        let s4: [E3; 4] = [[w[0], w[1], w[2]], [w[3], w[4], w[5]], [w[6], w[7], w[8]], [w[9], w[10], w[11]]];
        let r = rho(j, &s4);
        match sc.as_mut() {
            Some(sc) => sc.fold(eng, r)?,
            None => {
                let mut f = Sc::new(eng, ix.nfull, n / 2)?;
                // SAFETY: `td` holds the base columns of `n` words; `f` holds `nfull` tables of `n / 2` E values.
                rc_ok(
                    unsafe { ffi::zkml_1to1_ak3b1_fold0(td.as_ptr(), ix.nfull as u32, n as u64, r.as_ptr(), f.buf.ptr_mut(), ep, eng_st) },
                    "ak3b1::fold0",
                )?;
                sc = Some(f);
            }
        }
        lo.fold(eng, r)?;
        rounds.push(s4);
    }
    err_check(err_word(eng, &err)?)?;
    let mut sc = sc.ok_or(B1Err::Shape("mlph_ds: low rounds"))?;
    // Every table has `nb` entries: build the engine's tables.
    if sc.len != nb {
        return Err(B1Err::Shape("mlph_ds: low rounds"));
    }
    let a = lo.finals(eng)?[0];
    let mut hi = Sc::new(eng, ix.ntab, nb)?;
    for id in 0..ix.nfull {
        let dst = hi.slot(id);
        eng.lincomb_into(&[(sc.slot(id) as *const u64, ONE)], nb, dst)?;
    }
    drop(sc);
    for (i, &id) in ix.blk.iter().enumerate() {
        let dst = hi.slot(id as usize);
        eng.lincomb_into(&[(blk_slot(&mut blk, i) as *const u64, ONE)], nb, dst)?;
    }
    let dst = hi.slot(ix.e1 as usize);
    eng.lincomb_into(&[(blk_slot(&mut blk, 8) as *const u64, ONE)], nb, dst)?;
    let dst = hi.slot(ix.e0 as usize);
    eng.lincomb_into(&[(blk_slot(&mut blk, 8) as *const u64, a)], nb, dst)?;
    drop(blk);
    let prog_host = encode(&pr)?;
    let prog = eng.upload(&prog_host)?;
    if n_c < nh {
        let mut s = hi.round_host(eng, &prog, &prog_host, pr.len(), 3)?;
        for j in n_c..nh {
            let s4: [E3; 4] = [s[0], s[1], s[2], s[3]];
            let r = rho(j, &s4);
            rounds.push(s4);
            if j + 1 < nh {
                s = hi.fold_and_round(eng, r, &prog, &prog_host, pr.len(), 3)?;
            } else {
                hi.fold(eng, r)?;
            }
        }
    }
    let fin = hi.finals(eng)?;
    Ok(DsOut { claim, lambda_t, rounds, finals: finals_of(&ix, &fin) })
}
