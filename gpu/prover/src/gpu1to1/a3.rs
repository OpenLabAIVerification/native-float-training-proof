//! A3: fraction-tree sides over K4.
//!
//! The side driver is `prove_side_spec` with the tree, the layer operands, the
//! eq suffixes and the layer sum-check on the device. The transcript stays on
//! the host: the pin's own `prove_layer_spec` loop runs every layer, over
//! a device `FtBackend`, so the absorb order is the pin's by construction.
//! Before the root absorb a failure returns `None`; after it, the side resumes
//! on the host from the host leaf.

use crate::gpu1to1::core::{B, DevErr, DevResult, E, S, TwinProbe};
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::k4::{self, DevTree, LayerDev, LeafSrc, LeafView};
use crate::gpu1to1::a3_ffi as ffi;
use crate::logup_ftree::{self as lf, FTreeLayerProof, FTreeSideProof, FtBackend};
use crate::spec_gl as sg;
use crate::sumcheck_ext::Sumcheck3ExtProof;
use crate::transcript::Transcript;
use zkml_reduction::goldilocks::challenge_goldilocks2;
use zkml_reduction::logup_ftree_verify::absorb_e;

pub mod pair;

pub const KEYS: &[&str] = &["sub.1to1.a3.side", "sub.1to1.a3.virtual"];

pub type Side = (FTreeSideProof, Vec<E>, E, E);

/// Test-only fault points: `Step` at its `i`-th call (fallback device test).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Root,
    Split,
    Eq,
    Round,
    Fold,
    Finals,
}

#[cfg(test)]
thread_local! {
    static FAULT: std::cell::Cell<Option<(Step, u32)>> = const { std::cell::Cell::new(None) };
    static SEEN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn set_fault(f: Option<(Step, u32)>) {
    FAULT.with(|c| c.set(f));
    SEEN.with(|c| c.set(0));
}

#[inline]
fn fault(at: Step) -> DevResult<()> {
    #[cfg(test)]
    if let Some((s, i)) = FAULT.with(|c| c.get()) {
        if s == at {
            let seen = SEEN.with(|c| c.get());
            SEEN.with(|c| c.set(seen + 1));
            if seen == i {
                k4::fault_poison();
                return Err(DevErr::Cuda { rc: -11, at: "a3: injected fault" });
            }
        }
    }
    let _ = at;
    Ok(())
}

/// The pin's `Leaf` of a view: the host resume source.
pub(crate) fn host_leaf<'a>(v: &LeafView<'a>) -> lf::Leaf<'a> {
    let base = match v.src {
        LeafSrc::Base(b) => lf::LeafBase::Base(b),
        LeafSrc::Ext(e) => lf::LeafBase::Ext(e),
        LeafSrc::Folded { lo, t0, hi, lambda, mu } => lf::LeafBase::Folded { lo, t0, hi, lambda, mu },
    };
    lf::Leaf { base, num: v.num, alpha: v.alpha }
}

/// One side before the first write: its device tree and root.
pub struct Prep<'a> {
    tree: DevTree,
    root: (S, S),
    host: lf::Leaf<'a>,
}

/// Build and read the root. `Ok(None)`: a zero root (the pin refuses).
pub fn prepare<'a>(leaf: &LeafView<'a>) -> DevResult<Option<Prep<'a>>> {
    let tree = k4::build(leaf, Stream::main())?;
    fault(Step::Root)?;
    let root = tree.root()?;
    if root.1 == sg::ZERO {
        return Ok(None);
    }
    Ok(Some(Prep { tree, root, host: host_leaf(leaf) }))
}

/// The host tree, built on the first failure, and the host layer operands.
struct Resume<'a> {
    leaf: lf::Leaf<'a>,
    tree: Option<Vec<(Vec<S>, Vec<S>)>>,
}

impl Resume<'_> {
    /// Layer `k` operands on the host, as `prove_side_spec` forms them.
    fn ops(&mut self, k: usize, lam: S) -> lf::FtCpu {
        let leaf = self.leaf;
        let tree = self.tree.get_or_insert_with(|| lf::build_tree_spec(leaf).layers);
        let n = tree.len() - 1;
        let at_leaf = (k + 1 == n).then_some(leaf);
        let ones = at_leaf.is_some_and(|l| l.ones());
        let half = 1usize << k;
        let (cp, cq) = std::mem::take(&mut tree[k + 1]);
        let (b0v, b1v) = match at_leaf {
            Some(l) => lf::unzip_half(half, |x| (l.q(2 * x), l.q(2 * x + 1))),
            None => lf::split_lsb_spec(&cq),
        };
        drop(cq);
        let (c0v, a1v) = if ones {
            (Vec::new(), Vec::new())
        } else {
            let (a0, a1) = match at_leaf {
                Some(l) => lf::unzip_half(half, |x| (l.p(2 * x), l.p(2 * x + 1))),
                None => lf::split_lsb_spec(&cp),
            };
            (lf::c0_fold(&a0, &b0v, lam), a1)
        };
        lf::FtCpu {
            c0: (!ones).then(|| lf::Fold2::new(c0v)),
            b0: lf::Fold2::new(b0v),
            a1: (!ones).then(|| lf::Fold2::new(a1v)),
            b1: lf::Fold2::new(b1v),
            lam,
        }
    }
}

/// Layer `k` operands on the device from layer `k+1` or the leaf.
fn split_dev(tree: &mut DevTree, k: usize, lam: S) -> DevResult<(Option<DevBuf<S>>, DevBuf<S>, Option<DevBuf<S>>, DevBuf<S>)> {
    fault(Step::Split)?;
    let n = tree.n();
    let half = 1usize << k;
    let ones = k + 1 == n && tree.leaf().ones();
    let mut b0 = DevBuf::<S>::alloc(half, Class::Work)?;
    let mut b1 = DevBuf::<S>::alloc(half, Class::Work)?;
    let (mut c0, mut a1) = if ones {
        (None, None)
    } else {
        (Some(DevBuf::<S>::alloc(half, Class::Work)?), Some(DevBuf::<S>::alloc(half, Class::Work)?))
    };
    let pm = |v: &mut Option<DevBuf<S>>| v.as_mut().map_or(std::ptr::null_mut(), |b| b.ptr_mut());
    let (c0p, a1p) = (pm(&mut c0), pm(&mut a1));
    let s = Stream::main().raw();
    let rc = if k + 1 == n {
        let r = tree.leaf().raw();
        // SAFETY: the leaf views hold 2^n leaves; each output holds half; the
        // ext arguments point at EXT_D limbs.
        unsafe {
            ffi::zkml_1to1_a3_split_leaf(
                r.kind,
                r.a,
                r.b,
                r.c,
                r.n_lo,
                r.lambda.as_ptr(),
                r.mu.as_ptr(),
                r.num,
                r.alpha.as_ptr(),
                lam.as_ptr(),
                c0p,
                b0.ptr_mut(),
                a1p,
                b1.ptr_mut(),
                half,
                s,
            )
        }
    } else {
        let (p, q) = tree.take_layer(k + 1)?;
        // SAFETY: p and q hold 2*half elements; each output holds half.
        unsafe { ffi::zkml_1to1_a3_split(p.ptr(), q.ptr(), lam.as_ptr(), c0p, b0.ptr_mut(), a1p, b1.ptr_mut(), half, s) }
    };
    if rc != 0 {
        return Err(DevErr::Cuda { rc, at: "a3::split" });
    }
    Ok((c0, b0, a1, b1))
}

/// The device backend of one layer, with the host resume inside it.
struct DevBk<'r, 'a> {
    dev: Option<LayerDev>,
    host: Option<lf::FtCpu>,
    hsuf: Vec<Vec<S>>,
    rs: Vec<S>,
    fin: Option<(S, S, S, S)>,
    k: usize,
    lam: S,
    z: &'r [S],
    res: &'r mut Resume<'a>,
    probe: &'r mut TwinProbe,
}

impl DevBk<'_, '_> {
    /// The rest of this layer on the host: operands refolded by the drawn `r`.
    fn to_host(&mut self) {
        ffi::clear_error();
        self.dev = None;
        self.hsuf = lf::eq_suffixes(self.z);
        let mut h = self.res.ops(self.k, self.lam);
        let mut len = 1usize << self.k;
        for &r in &self.rs {
            h.fold(len / 2, r);
            len /= 2;
        }
        self.host = Some(h);
    }

    /// Read the finals once the operands are length 1.
    fn take_finals(&mut self) {
        if let Some(d) = self.dev.as_ref() {
            let r = fault(Step::Finals).and_then(|_| d.finals());
            if let Some(f) = self.probe.step(|| r.map(Some), || None) {
                self.fin = Some(f);
                return;
            }
            self.to_host();
        }
        self.fin = self.host.as_ref().map(|h| h.finals());
    }
}

impl FtBackend for DevBk<'_, '_> {
    fn round(&mut self, half: usize, _t: &[S]) -> [S; 3] {
        let s = half.trailing_zeros() as usize;
        if let Some(d) = self.dev.as_mut() {
            let r = fault(Step::Round).and_then(|_| d.round_eq(half));
            if let Some(h) = self.probe.step(|| r.map(Some), || None) {
                return h;
            }
            self.to_host();
        }
        match self.host.as_mut() {
            Some(h) => h.round(half, &self.hsuf[s]),
            None => [sg::ZERO; 3],
        }
    }

    fn fold(&mut self, half: usize, r: S) {
        self.rs.push(r);
        if let Some(d) = self.dev.as_mut() {
            let x = fault(Step::Fold).and_then(|_| d.fold(half, r));
            if !self.probe.step(|| x.map(|_| true), || false) {
                self.to_host();
            }
        } else if let Some(h) = self.host.as_mut() {
            h.fold(half, r);
        }
        if half == 1 {
            self.take_finals();
        }
    }

    fn finals(&self) -> (S, S, S, S) {
        self.fin.unwrap_or((sg::ZERO, sg::ZERO, sg::ZERO, sg::ZERO))
    }
}

/// After `prepare`: the root absorb, then every layer as `prove_side_spec`.
pub fn prove_side(prep: Prep<'_>, t: &mut Transcript, probe: &mut TwinProbe) -> Side {
    let Prep { tree, root: (rp, rq), host } = prep;
    let mut tree = Some(tree);
    let n = host.base.len().trailing_zeros() as usize;
    let (rp_e, rq_e) = (sg::from_s(rp), sg::from_s(rq));
    absorb_e(t, &[rp_e, rq_e]);
    let mut res = Resume { leaf: host, tree: None };
    let (mut claim_p, mut claim_q) = (rp, rq);
    let mut z: Vec<S> = Vec::new();
    let mut z_e: Vec<E> = Vec::new();
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let lam = sg::to_s(challenge_goldilocks2(t));
        let ones = k + 1 == n && host.ones();
        let dev = tree.as_mut().and_then(|tr| {
            let r = split_dev(tr, k, lam).and_then(|(c0, b0, a1, b1)| {
                let mut ld = LayerDev::init(c0, b0, a1, b1, lam)?;
                fault(Step::Eq)?;
                if k > 0 {
                    ld.set_eq(&z)?;
                }
                Ok(ld)
            });
            probe.step(|| r.map(Some), || None)
        });
        if dev.is_none() && tree.take().is_some() {
            ffi::clear_error();
        }
        let (round_polys, y, fa0, fb0, fa1, fb1) = match dev {
            Some(ld) => {
                // The device backend reads its own eq suffixes; the pin loop
                // only needs `t.len()` from these (zero pages, never touched).
                let lens: Vec<Vec<S>> = (0..k).map(|s| vec![sg::ZERO; 1 << s]).collect();
                let mut bk = DevBk {
                    dev: Some(ld),
                    host: None,
                    hsuf: Vec::new(),
                    rs: Vec::new(),
                    fin: None,
                    k,
                    lam,
                    z: &z,
                    res: &mut res,
                    probe: &mut *probe,
                };
                if k == 0 {
                    bk.take_finals();
                }
                let o = lf::prove_layer_spec(&mut bk, k, lam, ones, &z, &lens, claim_p, claim_q, t);
                if bk.host.is_some() {
                    tree = None;
                }
                o
            }
            None => {
                let mut bk = res.ops(k, lam);
                let suf = lf::eq_suffixes(&z);
                lf::prove_layer_spec(&mut bk, k, lam, ones, &z, &suf, claim_p, claim_q, t)
            }
        };
        let f_e = [sg::from_s(fa0), sg::from_s(fb0), sg::from_s(fa1), sg::from_s(fb1)];
        absorb_e(t, &f_e);
        let r_e = challenge_goldilocks2(t);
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
        out.push(FTreeLayerProof { sc: Sumcheck3ExtProof { round_polys }, a0: f_e[0], b0: f_e[1], a1: f_e[2], b1: f_e[3] });
    }
    (FTreeSideProof { root_p: rp_e, root_q: rq_e, layers: out }, z_e, sg::from_s(claim_p), sg::from_s(claim_q))
}

/// One side behind H5 or H6: `None` before any write (the pin path runs).
fn side_hook(leaf: &LeafView<'_>, t: &mut Transcript, p: &mut TwinProbe) -> Option<Side> {
    let prep = crate::profile::timed("arg.ftree.build", || p.try_dev(|| prepare(leaf)))??;
    Some(lf::gkr_side(leaf.num.is_none(), || prove_side(prep, t, p)))
}

/// H5 (`logup_ftree.rs`, first statement of `prove_ftree_side_at`).
pub fn hook_side_at(vals: &[E], num: Option<&[B]>, alpha: E, t: &mut Transcript) -> Option<Side> {
    let mut p = TwinProbe::new("sub.1to1.a3.side");
    let leaf = LeafView { src: LeafSrc::Ext(vals), num, alpha: sg::to_s(alpha) };
    let r = crate::profile::timed("sub.1to1.a3.side", || side_hook(&leaf, t, &mut p));
    if r.is_none() {
        ffi::clear_error();
    }
    r
}

/// H6 (`logup_ftree.rs`, first statement of `prove_ftree_side_folded`).
#[allow(clippy::too_many_arguments)]
pub fn hook_side_folded(lo: &[B], t0: &[B], hi: &[B], lambda: E, mu: E, alpha: E, t: &mut Transcript) -> Option<Side> {
    let mut p = TwinProbe::new("sub.1to1.a3.side");
    let src = LeafSrc::Folded { lo, t0, hi, lambda: sg::to_s(lambda), mu: sg::to_s(mu) };
    let leaf = LeafView { src, num: None, alpha: sg::to_s(alpha) };
    let r = crate::profile::timed("sub.1to1.a3.side", || side_hook(&leaf, t, &mut p));
    if r.is_none() {
        ffi::clear_error();
    }
    r
}

/// H6b (`logup_ftree.rs`, first statement of `ftree_gkr_spec`): both sides of
/// the cast, requant and per-block wide-exp arms. Outer `None`: the pin body
/// runs. `Some(None)`: the pin's refusal, decided before any transcript write.
#[allow(clippy::type_complexity)]
pub fn hook_gkr_pair(
    w: &LeafView<'_>,
    tab: &LeafView<'_>,
    t: &mut Transcript,
) -> Option<Option<(FTreeSideProof, Vec<E>, E, E, FTreeSideProof, Vec<E>, E, E)>> {
    let mut p = TwinProbe::new("sub.1to1.a3.virtual");
    if crate::profile::enabled() {
        let lg = |v: &LeafView<'_>| v.len().trailing_zeros();
        eprintln!("[1TO1-A3PAIR] n_w={} n_t={}", lg(w), lg(tab));
    }
    let r = crate::profile::timed("sub.1to1.a3.virtual", || pair::prove_pair(w, tab, t, &mut p));
    if r.is_none() {
        ffi::clear_error();
    }
    r
}
