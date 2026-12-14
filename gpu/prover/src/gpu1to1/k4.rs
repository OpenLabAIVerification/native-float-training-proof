//! K4: tree engine.
//!
//! `build` is `build_tree_spec` on the device; `LayerDev` is the `FtBackend`
//! contract over device operands; `eq_suffixes` is the pin's suffix tensor.
//! All arithmetic is exact in the build extension on canonical limbs, so any order
//! gives the pin's bytes. Hook H4 downloads the tree for the host path.

use crate::gpu1to1::core::{B, DevErr, DevResult, E, EXT_D, S, TwinProbe};
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::k3::Mailbox;
use crate::gpu1to1::k4_ffi as ffi;
use crate::gpu1to1::mirror::{self, DevView};

pub const KEYS: &[&str] = &["sub.1to1.k4.build"];

/// == `LeafBase` (`src/logup_ftree.rs`).
#[derive(Clone, Copy)]
pub enum LeafSrc<'a> {
    Base(&'a [B]),
    Ext(&'a [E]),
    Folded { lo: &'a [B], t0: &'a [B], hi: &'a [B], lambda: S, mu: S },
}

/// == `Leaf`: the leaf source, the numerators (`None`: all ones) and alpha.
#[derive(Clone, Copy)]
pub struct LeafView<'a> {
    pub src: LeafSrc<'a>,
    pub num: Option<&'a [B]>,
    pub alpha: S,
}

impl LeafView<'_> {
    pub fn len(&self) -> usize {
        match self.src {
            LeafSrc::Base(v) => v.len(),
            LeafSrc::Ext(v) => v.len(),
            LeafSrc::Folded { lo, .. } => 2 * lo.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// log2 of the leaf count, or `DevErr::Shape` (the host path decides).
    pub fn log_len(&self) -> DevResult<usize> {
        let l = self.len();
        if l < 2 || !l.is_power_of_two() {
            return Err(DevErr::Shape("k4: leaf count is not a power of two >= 2"));
        }
        if let LeafSrc::Folded { lo, t0, hi, .. } = self.src {
            if t0.len() != lo.len() || hi.len() != lo.len() {
                return Err(DevErr::Shape("k4: folded columns differ in length"));
            }
        }
        if self.num.is_some_and(|m| m.len() != l) {
            return Err(DevErr::Shape("k4: num length differs from the leaf count"));
        }
        Ok(l.trailing_zeros() as usize)
    }
}

/// Test-only fault points (device fallback test). A fault makes a real CUDA
/// error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    None,
    Upload,
    Build,
    Download,
    Eq,
    Round,
    Fold,
    Finals,
}

#[cfg(test)]
thread_local! {
    static FAULT: std::cell::Cell<Fault> = const { std::cell::Cell::new(Fault::None) };
}

#[cfg(test)]
pub(crate) fn set_fault(f: Fault) {
    FAULT.with(|c| c.set(f));
}

/// Test only: leave a pending CUDA error (`gk_test` builds; else nothing).
#[cfg(test)]
pub(crate) fn fault_poison() {
    // SAFETY: no arguments; an invalid launch of an empty kernel.
    #[cfg(feature = "gk_test")]
    unsafe {
        ffi::zkml_1to1_k4_test_poison();
    }
}

/// In a test with fault `at` set: a pending CUDA error (`gk_test` builds),
/// then `Err`. Otherwise `Ok`.
#[inline]
pub(crate) fn fault(at: Fault) -> DevResult<()> {
    #[cfg(test)]
    if FAULT.with(|c| c.get()) == at {
        fault_poison();
        return Err(DevErr::Cuda { rc: -11, at: "k4: injected fault" });
    }
    let _ = at;
    Ok(())
}

enum Src {
    B(DevView<B>),
    E(DevView<E>),
}

impl Src {
    fn ptr(&self) -> *const u64 {
        match self {
            Src::B(v) => v.ptr(),
            Src::E(v) => v.ptr(),
        }
    }
}

/// The leaf sources on the device (mirror views or uploads) and the scalars.
pub struct DevLeaf {
    kind: u32,
    a: Src,
    b: Option<DevView<B>>,
    c: Option<DevView<B>>,
    n_lo: usize,
    lambda: S,
    mu: S,
    num: Option<DevView<B>>,
    alpha: S,
    n: usize,
}

/// The raw arguments of `k4::Leaf` (`cuda/1to1/k4_leaf.cuh`), for the FFIs.
#[derive(Clone, Copy)]
pub struct LeafRaw {
    pub kind: u32,
    pub a: *const u64,
    pub b: *const u64,
    pub c: *const u64,
    pub n_lo: usize,
    pub lambda: S,
    pub mu: S,
    pub num: *const u64,
    pub alpha: S,
}

impl DevLeaf {
    /// Resolve the sources through the mirror (upload on a miss).
    pub fn new(leaf: &LeafView<'_>) -> DevResult<Self> {
        let n = leaf.log_len()?;
        fault(Fault::Upload)?;
        let num = match leaf.num {
            Some(m) => Some(mirror::view_or_upload(m)?),
            None => None,
        };
        let z = [0u64; EXT_D];
        Ok(match leaf.src {
            LeafSrc::Base(v) => DevLeaf {
                kind: 0,
                a: Src::B(mirror::view_or_upload(v)?),
                b: None,
                c: None,
                n_lo: 0,
                lambda: z,
                mu: z,
                num,
                alpha: leaf.alpha,
                n,
            },
            LeafSrc::Ext(v) => DevLeaf {
                kind: 1,
                a: Src::E(mirror::view_or_upload(v)?),
                b: None,
                c: None,
                n_lo: 0,
                lambda: z,
                mu: z,
                num,
                alpha: leaf.alpha,
                n,
            },
            LeafSrc::Folded { lo, t0, hi, lambda, mu } => DevLeaf {
                kind: 2,
                a: Src::B(mirror::view_or_upload(lo)?),
                b: Some(mirror::view_or_upload(t0)?),
                c: Some(mirror::view_or_upload(hi)?),
                n_lo: lo.len(),
                lambda,
                mu,
                num,
                alpha: leaf.alpha,
                n,
            },
        })
    }

    /// log2 of the leaf count.
    pub fn n(&self) -> usize {
        self.n
    }
    pub fn ones(&self) -> bool {
        self.num.is_none()
    }
    pub fn raw(&self) -> LeafRaw {
        let p = |v: &Option<DevView<B>>| v.as_ref().map_or(std::ptr::null(), |v| v.ptr());
        LeafRaw {
            kind: self.kind,
            a: self.a.ptr(),
            b: p(&self.b),
            c: p(&self.c),
            n_lo: self.n_lo,
            lambda: self.lambda,
            mu: self.mu,
            num: p(&self.num),
            alpha: self.alpha,
        }
    }
}

/// Layers k = 0..n-1 as (p, q) device buffers; layer n is never stored.
pub struct DevTree {
    layers: Vec<Option<(DevBuf<S>, DevBuf<S>)>>,
    leaf: DevLeaf,
}

/// == `build_tree_spec`: p_k = p0 q1 + p1 q0, q_k = q0 q1 on (2x, 2x+1).
pub fn build(leaf: &LeafView<'_>, s: Stream) -> DevResult<DevTree> {
    build_from(DevLeaf::new(leaf)?, s)
}

/// `build` over sources already on the device.
pub fn build_from(leaf: DevLeaf, s: Stream) -> DevResult<DevTree> {
    let n = leaf.n;
    let mut layers = Vec::with_capacity(n);
    for k in 0..n {
        layers.push((DevBuf::<S>::alloc(1 << k, Class::Work)?, DevBuf::<S>::alloc(1 << k, Class::Work)?));
    }
    let mut pl: Vec<*mut u64> = layers.iter_mut().map(|l| l.0.ptr_mut()).collect();
    let mut ql: Vec<*mut u64> = layers.iter_mut().map(|l| l.1.ptr_mut()).collect();
    fault(Fault::Build)?;
    let r = leaf.raw();
    // SAFETY: layer k holds 2^k elements; the leaf views hold 2^n leaves.
    let rc = unsafe {
        ffi::zkml_1to1_k4_build(
            r.kind,
            r.a,
            r.b,
            r.c,
            r.n_lo,
            r.lambda.as_ptr(),
            r.mu.as_ptr(),
            r.num,
            r.alpha.as_ptr(),
            n as u32,
            pl.as_mut_ptr(),
            ql.as_mut_ptr(),
            s.raw(),
        )
    };
    ffi::rc(rc, "k4::build")?;
    Ok(DevTree { layers: layers.into_iter().map(Some).collect(), leaf })
}

/// Element 0 of a device buffer.
pub fn read0(b: &DevBuf<S>) -> DevResult<S> {
    if b.is_empty() {
        return Err(DevErr::Shape("k4: read of an empty buffer"));
    }
    let mut w = [0u64; EXT_D];
    crate::gpu1to1::ak3_mem::note_d2h(8 * EXT_D);
    // SAFETY: 8 * EXT_D bytes from element 0 of a live buffer into `w`.
    let rc = unsafe {
        crate::gpu1to1::k2_ffi::zkml_1to1_k2_d2h(
            w.as_mut_ptr() as *mut std::ffi::c_void,
            b.ptr() as *const std::ffi::c_void,
            8 * EXT_D,
            Stream::main().raw(),
        )
    };
    ffi::rc(rc, "k4::read0")?;
    Ok(w)
}

impl DevTree {
    pub fn n(&self) -> usize {
        self.layers.len()
    }
    pub fn leaf(&self) -> &DevLeaf {
        &self.leaf
    }
    pub fn root(&self) -> DevResult<(S, S)> {
        match self.layers.first() {
            Some(Some((p, q))) => Ok((read0(p)?, read0(q)?)),
            _ => Err(DevErr::Shape("k4: root layer taken")),
        }
    }
    /// Drop the layer after use.
    pub fn take_layer(&mut self, k: usize) -> DevResult<(DevBuf<S>, DevBuf<S>)> {
        self.layers.get_mut(k).and_then(Option::take).ok_or(DevErr::Shape("k4: layer taken or out of range"))
    }
    /// The host form of `build_tree_spec`: layers[0..n], layers[n] empty.
    #[allow(clippy::type_complexity)]
    pub fn download(self) -> DevResult<Vec<(Vec<S>, Vec<S>)>> {
        fault(Fault::Download)?;
        let mut out = Vec::with_capacity(self.layers.len() + 1);
        for l in &self.layers {
            match l {
                Some((p, q)) => out.push((p.download()?, q.download()?)),
                None => return Err(DevErr::Shape("k4: download of a taken layer")),
            }
        }
        out.push((Vec::new(), Vec::new()));
        Ok(out)
    }
}

thread_local! {
    static MB: std::cell::RefCell<Option<(Mailbox, u64)>> = const { std::cell::RefCell::new(None) };
}

/// Words a round posts: 3 elements.
const ROUND_WORDS: usize = 3 * EXT_D;

/// Launch a round that posts 3 elements with `seq` to the mailbox, then wait.
/// A failed round drops the mailbox, so a late post never reaches a reuse.
fn post_round(launch: impl FnOnce(*mut u64, u64) -> i32) -> DevResult<[u64; ROUND_WORDS]> {
    let (mb, last) = match MB.with(|c| c.borrow_mut().take()) {
        Some(x) => x,
        None => (Mailbox::new(ROUND_WORDS)?, 0),
    };
    let seq = last + 1;
    ffi::rc(launch(mb.dev_ptr(), seq), "k4::LayerDev::round")?;
    let mut h = [0u64; ROUND_WORDS];
    let got = mb.wait(seq)?;
    if got.len() < ROUND_WORDS {
        return Err(DevErr::Shape("k4::LayerDev::round: short mailbox"));
    }
    h.copy_from_slice(&got[..ROUND_WORDS]);
    MB.with(|c| *c.borrow_mut() = Some((mb, seq)));
    Ok(h)
}

/// Two buffers of one operand: `bufs[cur]` holds the live values.
struct Pp {
    bufs: [DevBuf<S>; 2],
}

impl Pp {
    fn new(v: DevBuf<S>) -> DevResult<Self> {
        let h = (v.len() / 2).max(1);
        Ok(Pp { bufs: [v, DevBuf::alloc(h, Class::Work)?] })
    }
}

/// One layer's sum-check over device operands (the `FtBackend` contract).
pub struct LayerDev {
    c0: Option<Pp>,
    b0: Pp,
    a1: Option<Pp>,
    b1: Pp,
    cur: usize,
    len: usize,
    lam: S,
    t: Option<Pp>,
    partials: DevBuf<u64>,
}

impl LayerDev {
    /// `c0` and `a1` both `None` is the `ones` path.
    pub fn init(c0: Option<DevBuf<S>>, b0: DevBuf<S>, a1: Option<DevBuf<S>>, b1: DevBuf<S>, lam: S) -> DevResult<Self> {
        let len = b0.len();
        if len == 0 || !len.is_power_of_two() || b1.len() != len {
            return Err(DevErr::Shape("k4::LayerDev: operand lengths"));
        }
        if c0.is_some() != a1.is_some()
            || c0.as_ref().is_some_and(|v| v.len() != len)
            || a1.as_ref().is_some_and(|v| v.len() != len)
        {
            return Err(DevErr::Shape("k4::LayerDev: c0/a1 operands"));
        }
        // SAFETY: a pure function of its argument.
        let nb = unsafe { ffi::zkml_1to1_k4_round_blocks((len / 2).max(1)) };
        Ok(LayerDev {
            c0: c0.map(Pp::new).transpose()?,
            b0: Pp::new(b0)?,
            a1: a1.map(Pp::new).transpose()?,
            b1: Pp::new(b1)?,
            cur: 0,
            len,
            lam,
            t: None,
            partials: DevBuf::alloc(3 * EXT_D * nb, Class::Work)?,
        })
    }

    pub fn ones(&self) -> bool {
        self.c0.is_none()
    }

    /// Live operand length.
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn src(&self, p: &Option<Pp>) -> *const u64 {
        p.as_ref().map_or(std::ptr::null(), |p| p.bufs[self.cur].ptr())
    }

    /// `H` at X = 0, 1, 2 for `half` pairs against the weights `t`.
    pub fn round(&mut self, half: usize, t: &DevBuf<S>) -> DevResult<[S; 3]> {
        if t.len() < half {
            return Err(DevErr::Shape("k4::LayerDev::round: t"));
        }
        self.round_at(half, t.ptr())
    }

    /// Own eq weights: `suf[k-1]` of `eq_suffixes(z)`, `k = z.len() >= 1`, on
    /// an unfolded layer of `2^k`; each fold derives the next suffix
    /// (`suf[s-1][x] = suf[s][2x] + suf[s][2x+1]`, exact as `(1-z) + z = 1`).
    pub fn set_eq(&mut self, z: &[S]) -> DevResult<()> {
        let k = z.len();
        if k == 0 || k > 40 || self.cur != 0 || self.len != 1usize << k {
            return Err(DevErr::Shape("k4::LayerDev::set_eq: z"));
        }
        fault(Fault::Eq)?;
        let mut top = DevBuf::<S>::alloc(1usize << (k - 1), Class::Work)?;
        let flat: Vec<u64> = z.iter().flat_map(|v| v.iter().copied()).collect();
        // SAFETY: flat holds k elements of EXT_D limbs; top holds 2^(k-1).
        let rc = unsafe { ffi::zkml_1to1_k4_eq_top(flat.as_ptr(), k as u32, top.ptr_mut(), Stream::main().raw()) };
        ffi::rc(rc, "k4::LayerDev::set_eq")?;
        self.t = Some(Pp::new(top)?);
        Ok(())
    }

    /// `round` against the weights of `set_eq`.
    pub fn round_eq(&mut self, half: usize) -> DevResult<[S; 3]> {
        let t = match self.t.as_ref() {
            Some(t) => t.bufs[self.cur].ptr(),
            None => return Err(DevErr::Shape("k4::LayerDev::round_eq: no set_eq")),
        };
        self.round_at(half, t)
    }

    fn round_at(&mut self, half: usize, t: *const u64) -> DevResult<[S; 3]> {
        if half == 0 || 2 * half != self.len {
            return Err(DevErr::Shape("k4::LayerDev::round: half"));
        }
        fault(Fault::Round)?;
        let c = self.cur;
        let (c0, a1) = (self.src(&self.c0), self.src(&self.a1));
        let (b0, b1) = (self.b0.bufs[c].ptr(), self.b1.bufs[c].ptr());
        let (ones, lam, part) = (i32::from(self.ones()), self.lam, self.partials.ptr_mut());
        let h = post_round(|mb, seq| {
            // SAFETY: operands hold 2*half live elements, t at least half;
            // lam holds EXT_D limbs.
            unsafe {
                ffi::zkml_1to1_k4_round(t, c0, b0, a1, b1, half, ones, lam.as_ptr(), part, mb, seq, Stream::main().raw())
            }
        })?;
        Ok(std::array::from_fn(|i| std::array::from_fn(|j| h[EXT_D * i + j])))
    }

    /// Fold every live operand by `r` (ping-pong).
    pub fn fold(&mut self, half: usize, r: S) -> DevResult<()> {
        if half == 0 || 2 * half != self.len {
            return Err(DevErr::Shape("k4::LayerDev::fold: half"));
        }
        fault(Fault::Fold)?;
        let (c, d) = (self.cur, 1 - self.cur);
        let sd = |p: &mut Option<Pp>| -> (*const u64, *mut u64) {
            p.as_mut().map_or((std::ptr::null(), std::ptr::null_mut()), |p| {
                let s = p.bufs[c].ptr();
                (s, p.bufs[d].ptr_mut())
            })
        };
        let (c0s, c0d) = sd(&mut self.c0);
        let (a1s, a1d) = sd(&mut self.a1);
        let (ts, td) = sd(&mut self.t);
        let (b0s, b1s) = (self.b0.bufs[c].ptr(), self.b1.bufs[c].ptr());
        let (b0d, b1d) = (self.b0.bufs[d].ptr_mut(), self.b1.bufs[d].ptr_mut());
        let ones = i32::from(self.ones());
        // SAFETY: sources hold 2*half live elements, destinations at least half.
        let rc = unsafe {
            ffi::zkml_1to1_k4_fold(c0s, c0d, b0s, b0d, a1s, a1d, b1s, b1d, ts, td, half, ones, r.as_ptr(), Stream::main().raw())
        };
        ffi::rc(rc, "k4::LayerDev::fold")?;
        self.cur = d;
        self.len = half;
        Ok(())
    }

    /// `(c0(y), b0(y), a1(y), b1(y))`; `c0`, `a1` are `ONE` on the `ones` path.
    pub fn finals(&self) -> DevResult<(S, S, S, S)> {
        if self.len != 1 {
            return Err(DevErr::Shape("k4::LayerDev::finals: not folded to 1"));
        }
        fault(Fault::Finals)?;
        let c = self.cur;
        let one = crate::spec_gl::ONE;
        let rd = |p: &Option<Pp>| p.as_ref().map_or(Ok(one), |p| read0(&p.bufs[c]));
        Ok((rd(&self.c0)?, read0(&self.b0.bufs[c])?, rd(&self.a1)?, read0(&self.b1.bufs[c])?))
    }
}

/// eq suffixes on the device; == `eq_suffixes`: `suf[0] = [1]`, then
/// `suf[s][m] = (m odd ? z[k-s] : 1 - z[k-s]) * suf[s-1][m >> 1]`, `s < k`.
pub fn eq_suffixes(z: &[S], s: Stream) -> DevResult<Vec<DevBuf<S>>> {
    let k = z.len();
    fault(Fault::Eq)?;
    let mut out = vec![DevBuf::upload(&[crate::spec_gl::ONE], Class::Work)?];
    for i in 1..k {
        let len = 1usize << i;
        let mut cur = DevBuf::<S>::alloc(len, Class::Work)?;
        let zi = z[k - i];
        // SAFETY: prev holds len/2 elements, cur holds len.
        let rc = unsafe { ffi::zkml_1to1_k4_eq_step(out[i - 1].ptr(), cur.ptr_mut(), len, zi.as_ptr(), s.raw()) };
        ffi::rc(rc, "k4::eq_suffixes")?;
        out.push(cur);
    }
    Ok(out)
}

/// H4 (`logup_ftree.rs`, first statement of `build_tree_spec`).
#[allow(clippy::type_complexity)]
pub fn hook_build(leaf: &LeafView<'_>) -> Option<Vec<(Vec<S>, Vec<S>)>> {
    let mut p = TwinProbe::new("sub.1to1.k4.build");
    let r = crate::profile::timed("sub.1to1.k4.build", || {
        p.try_dev(|| build(leaf, Stream::main())?.download())
    });
    if r.is_none() {
        ffi::clear_error();
    }
    r
}
