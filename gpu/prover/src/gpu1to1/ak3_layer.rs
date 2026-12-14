//! Staged k = 3 device prover of the new arguments on the AK3 engine.

use crate::gpu1to1::ak3::{Class, DevBuf, E3, Eng, MONO_WORDS, ONE, Sc, ScrubBuf, Tab, ZERO};
use crate::gpu1to1::ak3_b1 as b1d;
use zkml_reduction::fasr_next::b1 as b1r;
use std::collections::BTreeMap;
use zkml_reduction::fasr_next::cast_exact::*;
use zkml_reduction::fasr_next::cast_table::{CodeTable, code_bits_of};
use zkml_reduction::fasr_next::exp::{self as xp, ExpBlockProof, ExpEpiProof, ExpHeadProof, ExpLayer, ExpProof};
use zkml_reduction::fasr_next::field::{B, ChallengeField, canon, embed, embed_i128};
use zkml_reduction::fasr_next::fs::{FsChain, absorb_ext, challenges, ext_bytes};
use zkml_reduction::fasr_next::ft::{FtBatchProof, FtLayer};
use zkml_reduction::fasr_next::ft_stack::StackProof;
use zkml_reduction::fasr_next::harness::exp_prove;
use zkml_reduction::fasr_next::harness::{
    self as hz, CastWitness, Cheat, ExpHeadWit, ExpOrder, ExpWitness, Phase1, ReqWitness,
};
use zkml_reduction::fasr_next::range;
use zkml_reduction::fasr_next::requant::{self as rq, ReqInst};
use zkml_reduction::fasr_next::tags::*;
use zkml_reduction::matmul::EvalClaim;
use zkml_verifier::fasr_next::*;
/// A named refusal: the proof is not made.
pub(crate) type Res<T> = Result<T, String>;

/// A failed step becomes a named error for the caller.
pub(crate) trait Named<T> {
    fn named(self, what: &str) -> Res<T>;
}

impl<T, E: std::fmt::Debug> Named<T> for Result<T, E> {
    fn named(self, what: &str) -> Res<T> {
        self.map_err(|e| format!("ak3 layer: {what}: {e:?}"))
    }
}

impl<T> Named<T> for Option<T> {
    fn named(self, what: &str) -> Res<T> {
        self.ok_or_else(|| format!("ak3 layer: {what}: missing"))
    }
}

/// A checked index: a miss is a named error, not a panic.
fn chk_at<'a, T>(s: &'a [T], i: usize, what: &str) -> Res<&'a T> {
    s.get(i).ok_or_else(|| format!("e1 ft: {what} index {i} past {}", s.len()))
}

/// A leaf that does not fit falls back; a bad index is an error.
enum LeafErr {
    Fall(&'static str),
    Bad(String),
}
impl From<&'static str> for LeafErr {
    fn from(w: &'static str) -> Self {
        LeafErr::Fall(w)
    }
}
impl From<String> for LeafErr {
    fn from(e: String) -> Self {
        LeafErr::Bad(e)
    }
}

/// The engine is GF(p^3) only: `of_c` and `to_c` need it.
pub(crate) fn deg3<C: ChallengeField>() -> Res<()> {
    if C::DEGREE != 3 {
        return Err(format!("ak3 layer: the engine is GF(p^3) only, got degree {}", C::DEGREE));
    }
    Ok(())
}

/// Epilogue `M_R` host fallback must match the range table length `want`.
pub(crate) fn check_mr_len(len: usize, want: usize) -> Res<()> {
    if len != want {
        return Err(format!("ak3 layer: epilogue M_R length {len} != {want}"));
    }
    Ok(())
}

#[cfg(test)]
thread_local! {
    static EPI_DROP_DEV_MR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn set_epilogue_drop_dev_mr_for_test(drop_mr: bool) -> bool {
    EPI_DROP_DEV_MR.with(|c| c.replace(drop_mr))
}

pub(crate) fn to_c<C: ChallengeField>(e: E3) -> Res<C> {
    C::from_coords(&[B::from(e[0]), B::from(e[1]), B::from(e[2])]).named("3 coordinates")
}

pub(crate) fn of_c<C: ChallengeField>(c: C) -> E3 {
    let v = c.coords();
    [canon(v[0]), canon(v[1]), canon(v[2])]
}

/// `sum_m c_m prod_{k in S_m} v[k]`, table indices per monomial.
#[derive(Clone, Debug)]
pub(crate) struct Poly<C>(pub(crate) Vec<(Vec<u16>, C)>);

impl<C: ChallengeField> Poly<C> {
    pub(crate) fn k(c: C) -> Self {
        Poly(vec![(Vec::new(), c)])
    }
    pub(crate) fn v(i: usize) -> Self {
        Poly(vec![(vec![u16::try_from(i).unwrap_or(u16::MAX)], C::one())])
    }
    pub(crate) fn add(&self, o: &Poly<C>) -> Self {
        let mut t = self.0.clone();
        t.extend(o.0.iter().cloned());
        Poly(t).merged()
    }
    pub(crate) fn scale(&self, s: C) -> Self {
        Poly(self.0.iter().map(|(m, c)| (m.clone(), *c * s)).collect()).merged()
    }
    pub(crate) fn sub(&self, o: &Poly<C>) -> Self {
        self.add(&o.scale(-C::one()))
    }
    pub(crate) fn mul(&self, o: &Poly<C>) -> Self {
        let mut t = Vec::new();
        for (ma, ca) in &self.0 {
            for (mb, cb) in &o.0 {
                let mut m = ma.clone();
                m.extend_from_slice(mb);
                t.push((m, *ca * *cb));
            }
        }
        Poly(t).merged()
    }
    pub(crate) fn merged(self) -> Self {
        let mut acc: BTreeMap<Vec<u16>, C> = BTreeMap::new();
        for (mut m, c) in self.0 {
            m.sort_unstable();
            *acc.entry(m).or_insert(C::zero()) += c;
        }
        Poly(acc.into_iter().filter(|(_, c)| !c.is_zero()).collect())
    }
    /// An index of `u16::MAX` marks a table index that did not fit: refused.
    pub(crate) fn encode(&self) -> Res<Vec<u64>> {
        let mut w = Vec::with_capacity(MONO_WORDS * self.0.len());
        for (m, c) in &self.0 {
            if m.len() > 4 {
                return Err("ak3 layer: monomial degree above 4".to_string());
            }
            if m.contains(&u16::MAX) {
                return Err("ak3 layer: table index above u16".to_string());
            }
            let e = of_c(*c);
            let mut pack = 0u64;
            for (j, &i) in m.iter().enumerate() {
                pack |= u64::from(i) << (16 * j);
            }
            w.extend_from_slice(&[e[0], e[1], e[2], m.len() as u64, pack]);
        }
        Ok(w)
    }
}

// ---------------------------------------------------------------------------
// Device sum-check (spec 1.5.2) and fraction trees (1.5.3).
// ---------------------------------------------------------------------------

pub(crate) fn dev_rounds<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    mut sc: Sc,
    f: &Poly<C>,
    d: usize,
    ch: &mut F,
) -> Res<(Vec<Vec<C>>, Vec<C>, Vec<C>)> {
    deg3::<C>()?;
    let _r = crate::nvtx::range("ak3.rounds");
    let prog_host = f.encode()?;
    let prog = eng.upload(&prog_host).named("program upload")?;
    if crate::gpu1to1::ak3::tx::devtx_mode()? > 0 {
        return dev_rounds_tx(eng, sc, &prog, f.0.len(), d, ch);
    }
    let (mut rounds, mut point) = (Vec::new(), Vec::new());
    if sc.len > 1 {
        let mut s: Vec<C> = sc
            .round_host(eng, &prog, &prog_host, f.0.len(), d)
            .named("round")?
            .into_iter()
            .map(to_c)
            .collect::<Res<_>>()?;
        loop {
            absorb_ext(ch, SC_ROUND, &s);
            let r = C::challenge(ch, SC_CH);
            rounds.push(s);
            point.push(r);
            if sc.len > 2 {
                s = sc
                    .fold_and_round(eng, of_c(r), &prog, &prog_host, f.0.len(), d)
                    .named("fold_round")?
                    .into_iter()
                    .map(to_c)
                    .collect::<Res<_>>()?;
            } else {
                sc.fold(eng, of_c(r)).named("fold")?;
                break;
            }
        }
    }
    let finals = sc.finals(eng).named("finals")?.into_iter().map(to_c).collect::<Res<_>>()?;
    Ok((rounds, point, finals))
}

/// Which values of a round polynomial the frame carries: form (a) all `d + 1`
/// (every caller of this tree), form (b) 3 of 4 (the version-4 port FT).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum RoundForm {
    A,
    B,
}

/// [`dev_rounds`] for a stated frame form. Form (b) has no AK3 loop in this
/// tree; under `ZKML_AK3_DEVTX` it is refused by name, so a later change cannot
/// route one through the device loop (its frame would not be the verifier's).
#[allow(dead_code)]
pub(crate) fn dev_rounds_form<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    sc: Sc,
    f: &Poly<C>,
    d: usize,
    ch: &mut F,
    form: RoundForm,
) -> Res<(Vec<Vec<C>>, Vec<C>, Vec<C>)> {
    if form == RoundForm::B {
        return Err(if crate::gpu1to1::ak3::tx::devtx_mode()? > 0 {
            crate::gpu1to1::ak3::tx::FORM_B_REFUSED.to_string()
        } else {
            "ak3 layer: form (b) rounds have no AK3 loop in this tree".to_string()
        });
    }
    dev_rounds(eng, sc, f, d, ch)
}

/// [`dev_rounds`] with the device transcript twin (`ZKML_AK3_DEVTX` 1 or 2): the
/// device runs every round and its challenge; the host chain replays each round
/// from the downloaded polynomials (the reference) and refuses the proof if one
/// device challenge differs. Mode 2 also compares both chain states after every
/// round. A chain with no device state is refused, never run on the host.
fn dev_rounds_tx<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    sc: Sc,
    prog: &crate::gpu1to1::ak3::DevBuf<u64>,
    nmono: usize,
    d: usize,
    ch: &mut F,
) -> Res<(Vec<Vec<C>>, Vec<C>, Vec<C>)> {
    use crate::gpu1to1::ak3::tx;
    let mode = tx::devtx_mode()?;
    let prof = zkml_reduction::privacy_profile::active();
    if prof != zkml_verifier::profile::Profile::Open {
        return Err(format!("{} ({})", tx::PROFILE_REFUSED, prof.name()));
    }
    let st0 = ch.tx_state().ok_or_else(|| {
        tx::count_fallback();
        tx::NO_STATE.to_string()
    })?;
    let n = sc.len.trailing_zeros() as usize;
    let (mut rounds, mut point): (Vec<Vec<C>>, Vec<C>) = (Vec::new(), Vec::new());
    let mut replay = |ch: &mut F, k: usize, poly: &[u64], dev: E3| -> Res<()> {
        let s: Vec<C> = poly.chunks_exact(3).map(|c| to_c([c[0], c[1], c[2]])).collect::<Res<_>>()?;
        absorb_ext(ch, SC_ROUND, &s);
        let r = C::challenge(ch, SC_CH);
        if of_c(r) != dev {
            return Err(format!("{} at round {k} of {n}", tx::FS_DEVICE_MISMATCH));
        }
        rounds.push(s);
        point.push(r);
        Ok(())
    };
    let tags = (SC_ROUND.bytes(), SC_CH.bytes());
    let out = if mode == 2 {
        let mut step = |k: usize, poly: &[u64], dev: E3, dst: ([u8; 32], u64)| -> Res<()> {
            replay(&mut *ch, k, poly, dev)?;
            if ch.tx_state() != Some(dst) {
                return Err(format!("{} after round {k} of {n}: chain state", tx::FS_DEVICE_MISMATCH));
            }
            Ok(())
        };
        sc.rounds_dev(eng, prog, nmono, d, tags, st0, Some(&mut step))?
    } else {
        let o = sc.rounds_dev(eng, prog, nmono, d, tags, st0, None)?;
        for (k, (p, c)) in o.polys.iter().zip(&o.chals).enumerate() {
            replay(&mut *ch, k, p, *c)?;
        }
        o
    };
    let finals = out.finals.into_iter().map(to_c).collect::<Res<_>>()?;
    Ok((rounds, point, finals))
}

/// Word pointer of entry `e` of a table.
pub(crate) fn at(t: &mut Tab, e: usize) -> Res<*mut u64> {
    if e > t.n {
        return Err(format!("ak3 layer: table entry {e} above {}", t.n));
    }
    // SAFETY: inside the table's `3 n` words.
    Ok(unsafe { t.buf.ptr_mut().add(3 * e) })
}

/// FT batch from leaves `[t][p | q][2^depth]`; `lie` replaces a root.
pub(crate) fn dev_ft<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    leaves: Tab,
    nt: usize,
    depth: usize,
    lie: Option<(usize, [C; 2])>,
    ch: &mut F,
) -> Res<(FtBatchProof<C>, Vec<C>)> {
    deg3::<C>()?;
    // Each level is freed once its GKR layer has read it (peak about 2x the leaves).
    let levels = eng.ft_levels(leaves, nt, depth).named("ft levels")?;
    #[cfg(feature = "field_k3")]
    if depth >= 16 {
        crate::gpu1to1::ak3_mem::report(&format!("ft batch levels nt={nt} depth={depth}"));
    }
    let mut levels: Vec<Option<Tab>> = levels.into_iter().map(Some).collect();
    let top = eng.download(&levels[0].take().named("roots level")?).named("roots")?;
    let mut roots: Vec<[C; 2]> =
        (0..nt).map(|t| Ok([to_c(top[2 * t])?, to_c(top[2 * t + 1])?])).collect::<Res<_>>()?;
    if let Some((t, r)) = lie {
        roots[t] = r;
    }
    absorb_ext(ch, FT_ROOTS, &roots.iter().flat_map(|r| r.iter().copied()).collect::<Vec<_>>());
    let mut z: Vec<C> = Vec::new();
    let mut layers = Vec::new();
    for j in 0..depth {
        let eta: Vec<[C; 2]> = (0..nt).map(|_| [C::challenge(ch, FT_BATCH), C::challenge(ch, FT_BATCH)]).collect();
        let mut sc = Sc::new_uninit(eng, 1 + 4 * nt, 1 << j).named("sc")?;
        let ze: Vec<E3> = z.iter().map(|&c| of_c(c)).collect();
        let s0 = sc.slot(0);
        eng.eq_into(&ze, s0).named("eq")?;
        let lv = levels[j + 1].take().named("ft level")?;
        eng.ft_split(&lv, nt, j, &mut sc).named("split")?;
        drop(lv);
        // eq * sum_t [eta_t (p0 q1 + p1 q0) + eta'_t q0 q1]
        let mut f = Poly::k(C::zero());
        for (t, e) in eta.iter().enumerate() {
            let (p0, q0, p1, q1) = (Poly::v(1 + 4 * t), Poly::v(2 + 4 * t), Poly::v(3 + 4 * t), Poly::v(4 + 4 * t));
            let cross = p0.mul(&q1).add(&p1.mul(&q0)).scale(e[0]);
            f = f.add(&cross.add(&q0.mul(&q1).scale(e[1])));
        }
        let f = Poly::<C>::v(0).mul(&f);
        let (rounds, y, fin) = dev_rounds(eng, sc, &f, 3, ch)?;
        let children: Vec<[C; 4]> =
            (0..nt).map(|t| [fin[1 + 4 * t], fin[2 + 4 * t], fin[3 + 4 * t], fin[4 + 4 * t]]).collect();
        absorb_ext(ch, FT_CHILDREN, &children.iter().flat_map(|c| c.iter().copied()).collect::<Vec<_>>());
        let xi = C::challenge(ch, FT_LAYER);
        let mut zn = vec![xi];
        zn.extend_from_slice(&y);
        z = zn;
        layers.push(FtLayer { rounds, children });
    }
    Ok((FtBatchProof { roots, layers }, z))
}

/// Levels a lazy FT batch does not store: its lowest `LAZY_CUT` levels.
const LAZY_CUT: usize = 3;

/// The range table of a layer, built on first use. It is a pure function of
/// `rt` and the widths of the statement (public values), and only the
/// non-stacked epilogue reads it; the stacked path of statement version 4
/// does not.
struct LazyRangeTab<'a> {
    rt: u32,
    widths: &'a [u32],
    cell: std::sync::OnceLock<Vec<(u64, u32)>>,
}

impl<'a> LazyRangeTab<'a> {
    fn new(rt: u32, widths: &'a [u32]) -> Self {
        Self { rt, widths, cell: std::sync::OnceLock::new() }
    }
    fn get(&self) -> &[(u64, u32)] {
        self.cell.get_or_init(|| range::table_entries(self.rt, self.widths))
    }
}

/// Tree leaves of an FT batch: `fill(t, p, q)` writes tree `t`'s `p` and `q`
/// leaf tables (`2^depth` entries each) at the 2 device pointers.
pub(crate) type Fill<'f> = dyn FnMut(usize, *mut u64, *mut u64) -> Res<()> + 'f;

/// An FT batch from per-tree leaves. Leaves of at least `lazy_min` bytes go
/// to [`dev_ft_lazy`] (about 1x their bytes on the device), else [`dev_ft`].
pub(crate) fn dev_ft_by<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    nt: usize,
    depth: usize,
    fill: &mut Fill<'_>,
    lie: Option<(usize, [C; 2])>,
    ch: &mut F,
) -> Res<(FtBatchProof<C>, Vec<C>)> {
    let n = 1usize << depth;
    let _r = crate::nvtx::range("ak3.ft");
    if 48 * nt * n < crate::gpu1to1::ak3::lazy_min() || depth <= LAZY_CUT {
        let mut leaves = eng.tab(nt * 2 * n).named("leaves")?;
        let rl = crate::nvtx::range("ak3.ft.leaves");
        for t in 0..nt {
            let (pp, qp) = (at(&mut leaves, 2 * t * n)?, at(&mut leaves, (2 * t + 1) * n)?);
            fill(t, pp, qp)?;
        }
        drop(rl);
        return dev_ft(eng, leaves, nt, depth, lie, ch);
    }
    dev_ft_lazy(eng, nt, depth, fill, lie, ch)
}

/// 2 tables reused by every [`tree_level`] call of 1 lazy batch: `a` holds
/// the leaves (`2 n`), levels alternate between `b` (`n`) and `a`.
struct TreeScratch {
    a: Tab,
    b: Tab,
}

impl TreeScratch {
    fn new(eng: &Eng, depth: usize) -> Res<TreeScratch> {
        let n = 1usize << depth;
        Ok(TreeScratch { a: eng.tab(2 * n).named("tree leaves")?, b: eng.tab(n).named("tree level")? })
    }
}

/// Tree `t`'s level `j` (`[p | q][2^j]`): its leaves from `fill`, then up to
/// `j`; the last level goes to `out` if given, else stays in `scr` and its
/// pointer is returned (valid until the next call on `scr`).
fn tree_level(
    eng: &Eng,
    depth: usize,
    t: usize,
    j: usize,
    fill: &mut Fill<'_>,
    scr: &mut TreeScratch,
    out: Option<*mut u64>,
) -> Res<*const u64> {
    let n = 1usize << depth;
    let (pp, qp) = (at(&mut scr.a, 0)?, at(&mut scr.a, n)?);
    fill(t, pp, qp)?;
    let mut cur: *const u64 = scr.a.ptr();
    let mut in_a = true;
    for k in (j..depth).rev() {
        let hk = 1usize << k;
        let dst = match out {
            Some(o) if k == j => o,
            _ if in_a => at(&mut scr.b, 0)?,
            _ => at(&mut scr.a, 0)?,
        };
        eng.ft_up_raw(cur, 1, hk, dst).named("tree up")?;
        cur = dst;
        in_a = !in_a;
    }
    Ok(cur)
}

/// [`dev_ft`] with the same bytes and about 1x the leaf bytes on the device:
/// levels `0 ..= depth - LAZY_CUT` are stored (built tree by tree), each
/// lower level is rebuilt tree by tree from `fill` straight into its round's
/// slots, and large rounds fold in place ([`Sc::fold`]).
pub(crate) fn dev_ft_lazy<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    nt: usize,
    depth: usize,
    fill: &mut Fill<'_>,
    lie: Option<(usize, [C; 2])>,
    ch: &mut F,
) -> Res<(FtBatchProof<C>, Vec<C>)> {
    deg3::<C>()?;
    let js = depth - LAZY_CUT;
    let hs = 1usize << js;
    let mut low = eng.tab(nt * 2 * hs).named("stored level")?;
    let mut scr = TreeScratch::new(eng, depth)?;
    let rl = crate::nvtx::range("ak3.ft.leaves");
    for t in 0..nt {
        let o = at(&mut low, 2 * t * hs)?;
        tree_level(eng, depth, t, js, fill, &mut scr, Some(o))?;
    }
    drop(rl);
    let mut levels: Vec<Option<Tab>> = (0..=js).map(|_| None).collect();
    levels[js] = Some(low);
    for j in (0..js).rev() {
        let hj = 1usize << j;
        let mut t = eng.tab(nt * 2 * hj).named("ft level")?;
        let src = levels[j + 1].as_ref().named("level")?.ptr();
        eng.ft_up_raw(src, nt, hj, at(&mut t, 0)?).named("ft up")?;
        levels[j] = Some(t);
    }
    #[cfg(feature = "field_k3")]
    crate::gpu1to1::ak3_mem::report(&format!("ft lazy batch stored nt={nt} depth={depth}"));
    let top = eng.download(&levels[0].take().named("roots level")?).named("roots")?;
    let mut roots: Vec<[C; 2]> =
        (0..nt).map(|t| Ok([to_c(top[2 * t])?, to_c(top[2 * t + 1])?])).collect::<Res<_>>()?;
    if let Some((t, r)) = lie {
        roots[t] = r;
    }
    absorb_ext(ch, FT_ROOTS, &roots.iter().flat_map(|r| r.iter().copied()).collect::<Vec<_>>());
    let mut z: Vec<C> = Vec::new();
    let mut layers = Vec::new();
    for j in 0..depth {
        let eta: Vec<[C; 2]> = (0..nt).map(|_| [C::challenge(ch, FT_BATCH), C::challenge(ch, FT_BATCH)]).collect();
        let mut sc = Sc::new_uninit(eng, 1 + 4 * nt, 1 << j).named("sc")?;
        let ze: Vec<E3> = z.iter().map(|&c| of_c(c)).collect();
        let s0 = sc.slot(0);
        eng.eq_into(&ze, s0).named("eq")?;
        if j < js {
            let lv = levels[j + 1].take().named("ft level")?;
            eng.ft_split(&lv, nt, j, &mut sc).named("split")?;
        } else {
            let _rl = crate::nvtx::range("ak3.ft.leaves");
            for t in 0..nt {
                let tl = tree_level(eng, depth, t, j + 1, fill, &mut scr, None)?;
                eng.ft_split_tree(tl, t, &mut sc).named("split tree")?;
            }
        }
        if j + 1 == depth {
            #[cfg(feature = "field_k3")]
            crate::gpu1to1::ak3_mem::report(&format!("ft lazy batch last round nt={nt} depth={depth}"));
        }
        let mut f = Poly::k(C::zero());
        for (t, e) in eta.iter().enumerate() {
            let (p0, q0, p1, q1) = (Poly::v(1 + 4 * t), Poly::v(2 + 4 * t), Poly::v(3 + 4 * t), Poly::v(4 + 4 * t));
            let cross = p0.mul(&q1).add(&p1.mul(&q0)).scale(e[0]);
            f = f.add(&cross.add(&q0.mul(&q1).scale(e[1])));
        }
        let f = Poly::<C>::v(0).mul(&f);
        let (rounds, y, fin) = dev_rounds(eng, sc, &f, 3, ch)?;
        let children: Vec<[C; 4]> =
            (0..nt).map(|t| [fin[1 + 4 * t], fin[2 + 4 * t], fin[3 + 4 * t], fin[4 + 4 * t]]).collect();
        absorb_ext(ch, FT_CHILDREN, &children.iter().flat_map(|c| c.iter().copied()).collect::<Vec<_>>());
        let xi = C::challenge(ch, FT_LAYER);
        let mut zn = vec![xi];
        zn.extend_from_slice(&y);
        z = zn;
        layers.push(FtLayer { rounds, children });
    }
    Ok((FtBatchProof { roots, layers }, z))
}

// ---------------------------------------------------------------------------
// The k = 3 layer prover (spec 1.5.5, 1.6.3-1.6.4, 1.7.2, 1.8.2-1.8.3).
// ---------------------------------------------------------------------------

/// Staging of witness-derived words on the host: one buffer, never resized,
/// and the whole capacity is zeroed when the guard drops (also on an early
/// return or an unwind).
pub(crate) struct WipeGuard<'a>(&'a mut Vec<u64>);

impl<'a> WipeGuard<'a> {
    pub(crate) fn new(v: &'a mut Vec<u64>) -> Self {
        WipeGuard(v)
    }

    /// The canonical words of `v` in the first `v.len()` cells.
    pub(crate) fn canon_from(&mut self, v: &[B]) -> Res<&[u64]> {
        use rayon::prelude::*;
        if v.len() > self.0.len() {
            return Err("ak3 layer: a staged column is longer than its scratch".to_string());
        }
        let out = &mut self.0[..v.len()];
        out.par_chunks_mut(1 << 16).zip(v.par_chunks(1 << 16)).for_each(|(o, c)| {
            for (x, b) in o.iter_mut().zip(c) {
                *x = canon(*b);
            }
        });
        Ok(&self.0[..v.len()])
    }
}

impl Drop for WipeGuard<'_> {
    fn drop(&mut self) {
        let p = self.0.as_mut_ptr() as *mut u8;
        // SAFETY: `capacity() * 8` bytes inside the owned `Vec<u64>` allocation.
        unsafe { crate::gpu1to1::k2::scrub_raw_bytes(p, self.0.capacity() * 8) };
    }
}

pub(crate) fn inv_pow2(k: u32) -> Res<B> {
    use ark_ff::Field;
    B::from(2u64).pow([u64::from(k)]).inverse().named("2^k != 0")
}

pub(crate) trait PowU64 {
    fn pow_u64(self, e: u64) -> Self;
}
impl PowU64 for B {
    fn pow_u64(self, e: u64) -> Self {
        use ark_ff::Field;
        self.pow([e])
    }
}

/// MLEs at `z` of the `Y` slots `(instance, Y1 or Y2, coordinate)`.
pub(crate) fn y_mles<C: ChallengeField>(eng: &Eng, ys: &[(Tab, Tab)], slots: &[(usize, usize, usize)], z: &[C]) -> Res<Vec<C>> {
    deg3::<C>()?;
    let e = eng.eq(&z.iter().map(|&c| of_c(c)).collect::<Vec<_>>()).named("eq")?;
    let ptrs: Vec<*const u64> = slots
        .iter()
        .map(|&(i, q, k)| {
            let y = if q == 0 { &ys[i].0 } else { &ys[i].1 };
            // SAFETY: coordinate k of every entry of a 3-word table.
            unsafe { y.ptr().add(k) }
        })
        .collect();
    eng.dot_batch(&e, &ptrs, 3).named("dot")?.into_iter().map(to_c).collect()
}

// ---------------------------------------------------------------------------
// Exp at k = 3 (spec 1.8.2 E1-E4, 1.8.3 X0, X3, X5-X7).
// ---------------------------------------------------------------------------

pub(crate) fn base_words(v: &[B]) -> Vec<u64> {
    v.iter().map(|&b| canon(b)).collect()
}

pub(crate) fn e3s<C: ChallengeField>(v: &[C]) -> Vec<E3> {
    v.iter().map(|&c| of_c(c)).collect()
}

/// `base_words` in parallel.
fn par_words(v: &[B]) -> Vec<u64> {
    use rayon::prelude::*;
    v.par_iter().map(|&b| canon(b)).collect()
}

/// Public `TabExp` canonical words cache keyed by `Arc<[B]>` identity (0 secrets).
fn tab_exp_canon_cached(tab: &std::sync::Arc<[B]>) -> std::sync::Arc<Vec<u64>> {
    use std::sync::{Arc, Mutex, OnceLock, Weak};
    type Entry = (Weak<[B]>, Arc<Vec<u64>>);
    static CACHE: OnceLock<Mutex<Vec<Entry>>> = OnceLock::new();
    let m = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(g) = m.lock() {
        for (w, v) in g.iter() {
            if w.upgrade().is_some_and(|a| Arc::ptr_eq(&a, tab)) {
                return Arc::clone(v);
            }
        }
    }
    let built = Arc::new(par_words(tab));
    if let Ok(mut g) = m.lock() {
        g.retain(|(w, _)| w.strong_count() > 0);
        for (w, v) in g.iter() {
            if w.upgrade().is_some_and(|a| Arc::ptr_eq(&a, tab)) {
                return Arc::clone(v);
            }
        }
        g.push((Arc::downgrade(tab), Arc::clone(&built)));
    }
    built
}

/// Mask bit of entry `x` of a block, as `exp_prove::mask_col`.
#[inline]
fn mask_bit(blk: (usize, usize, usize), x: usize) -> u64 {
    let (_, nc, row_lo) = blk;
    ((x & ((1 << nc) - 1)) > row_lo + (x >> nc)) as u64
}

/// `base_words(&exp_prove::block_e(blk, bw))` in parallel (same values).
fn block_e_words(blk: (usize, usize, usize), bw: &exp_prove::ExpBlockWit) -> Vec<u64> {
    use rayon::prelude::*;
    let (nr, nc, _) = blk;
    let one = B::from(1u64);
    (0..1usize << (nr + nc))
        .into_par_iter()
        .map(|x| canon((one - B::from(mask_bit(blk, x))) * bw.a[x] * bw.bz[x]))
        .collect()
}

/// MLE at `z` of a base column on the device.
pub(crate) fn dev_mle_base<C: ChallengeField>(eng: &Eng, col: &[u64], z: &[C]) -> Res<C> {
    deg3::<C>()?;
    let e = eng.eq(&e3s(z)).named("eq")?;
    let d = eng.upload(col).named("col")?;
    to_c(eng.dot(&e, d.ptr(), 1).named("dot")?)
}

/// MLE at `z` of a base column already on the device.
pub(crate) fn dev_mle_ptr<C: ChallengeField>(eng: &Eng, col: *const u64, z: &[C]) -> Res<C> {
    deg3::<C>()?;
    let e = eng.eq(&e3s(z)).named("eq")?;
    to_c(eng.dot(&e, col, 1).named("dot")?)
}

/// The `DEGREE` coordinate MLEs of an E table at `z` (a stack's slot values).
pub(crate) fn dev_coord_mles<C: ChallengeField>(eng: &Eng, y: &Tab, z: &[C]) -> Res<Vec<C>> {
    deg3::<C>()?;
    let e = eng.eq(&e3s(z)).named("eq")?;
    // SAFETY: coordinates 0..3 of every entry of a 3-word table.
    let ptrs = [unsafe { y.ptr().add(0) }, unsafe { y.ptr().add(1) }, unsafe { y.ptr().add(2) }];
    eng.dot_batch(&e, &ptrs, 3).named("dot")?.into_iter().map(to_c).collect()
}

/// Pinned host staging buffer for tiny public exp-sumcheck downloads; scrubbed on every copy and on drop.
struct ExpPin {
    ptr: *mut u64,
    words: usize,
}

// SAFETY: `ExpPin` uniquely owns its cudaHostAlloc buffer and requires `&mut self` for access.
unsafe impl Send for ExpPin {}

impl ExpPin {
    fn new(words: usize) -> Res<Self> {
        let mut ptr: *mut u64 = std::ptr::null_mut();
        // SAFETY: allocates `words * 8` bytes of page-locked host memory.
        let rc = unsafe { crate::gpu1to1::ak3_ffi::zkml_1to1_expf_pin_alloc(words as u32, &mut ptr) };
        if rc != 0 || ptr.is_null() {
            return Err(format!("expf pin_alloc({words}): rc {rc}"));
        }
        Ok(ExpPin { ptr, words })
    }

    fn dl(&mut self, d_src: *const u64, words: usize, st: *mut std::ffi::c_void) -> Res<Vec<u64>> {
        if words > self.words {
            return Err(format!("expf pin dl: {words} > {}", self.words));
        }
        let mut out = vec![0u64; words];
        // SAFETY: `self.ptr` holds `>= words` u64s; `d_src` holds `>= words` u64s on `st`.
        let rc = unsafe {
            crate::gpu1to1::ak3_ffi::zkml_1to1_expf_d2h_sync(d_src, out.as_mut_ptr(), self.ptr, words as u32, st)
        };
        if rc != 0 {
            return Err(format!("expf pin d2h: rc {rc}"));
        }
        crate::gpu1to1::ak3_mem::note_d2h(words * 8);
        Ok(out)
    }
}

impl Drop for ExpPin {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: allocated by `zkml_1to1_expf_pin_alloc`.
            unsafe { crate::gpu1to1::ak3_ffi::zkml_1to1_expf_pin_free(self.ptr, self.words as u32) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Reusable per-layer device workspace for specialized constant-flow exp sumcheck.
/// Scrubbed and dropped at the start of `LayerPDev::finish_err` (before `c3.finish`).
pub(crate) struct ExpFastWs {
    max_r: usize,
    max_c: usize,
    max_len: usize,
    buf_a: ScrubBuf,
    buf_b: ScrubBuf,
    partials: ScrubBuf,
    d_out: DevBuf<u64>,
    pin: ExpPin,
    pub_buf: ScrubBuf,
    o_th_r: usize,
    o_tau_r: usize,
    o_sub_c0: usize,
    o_sub_c1: usize,
    o_tau_c0: usize,
    o_tau_c1: usize,
    o_mm0: usize,
    o_mm1: usize,
    o_row0: usize,
    o_row1: usize,
}

impl ExpFastWs {
    fn new(eng: &Eng, blocks: &[(usize, usize, usize)]) -> Res<Self> {
        let max_nr = blocks.iter().map(|b| b.0).max().unwrap_or(1);
        let max_nc = blocks.iter().map(|b| b.1).max().unwrap_or(2);
        let max_len = blocks.iter().map(|b| 1usize << (b.0 + b.1)).max().unwrap_or(4);
        let max_r = 1usize << max_nr;
        let max_c = 1usize << max_nc;
        let ch = (max_c / 2).max(1);
        let o_th_r = 3 * max_r;
        let o_tau_r = o_th_r + 3 * max_r;
        let o_sub_c0 = o_tau_r + 3 * max_r;
        let o_sub_c1 = o_sub_c0 + 3 * max_c;
        let o_tau_c0 = o_sub_c1 + 3 * ch;
        let o_tau_c1 = o_tau_c0 + 3 * ch;
        let o_mm0 = o_tau_c1 + 3 * ch;
        let o_mm1 = o_mm0 + 3 * max_c;
        let o_row0 = o_mm1 + 3 * max_c;
        let o_row1 = o_row0 + 12 * max_r;
        let pub_words = o_row1 + 12 * max_r;
        let out_slots = blocks.len().max(6);
        let buf_a = eng.uninit(5 * 3 * max_len).named("expf buf_a")?;
        let buf_b = eng.uninit(5 * 3 * (max_len / 2)).named("expf buf_b")?;
        let partials = eng.uninit(1024 * 5 * 3).named("expf partials")?;
        let d_out = DevBuf::<u64>::zeroed_on(3 * out_slots, Class::Work, eng.stream()).named("expf out")?;
        let pin = ExpPin::new((3 * out_slots).max(18))?;
        let pub_buf = eng.uninit(pub_words).named("expf pub")?;
        Ok(ExpFastWs {
            max_r,
            max_c,
            max_len,
            buf_a,
            buf_b,
            partials,
            d_out,
            pin,
            pub_buf,
            o_th_r,
            o_tau_r,
            o_sub_c0,
            o_sub_c1,
            o_tau_c0,
            o_tau_c1,
            o_mm0,
            o_mm1,
            o_row0,
            o_row1,
        })
    }

    fn dl_out(&mut self, words: usize, st: *mut std::ffi::c_void) -> Res<Vec<u64>> {
        self.pin.dl(self.d_out.ptr(), words, st)
    }

    fn ptr_sub_r(&mut self) -> *mut u64 { self.pub_buf.ptr_mut() }
    fn ptr_th_r(&mut self) -> *mut u64 { unsafe { self.pub_buf.ptr_mut().add(self.o_th_r) } }
    fn ptr_tau_r(&mut self) -> *mut u64 { unsafe { self.pub_buf.ptr_mut().add(self.o_tau_r) } }
    fn ptr_sub_c(&mut self, bank: usize) -> *mut u64 {
        unsafe { self.pub_buf.ptr_mut().add(if bank == 0 { self.o_sub_c0 } else { self.o_sub_c1 }) }
    }
    fn ptr_tau_c(&mut self, bank: usize) -> *mut u64 {
        unsafe { self.pub_buf.ptr_mut().add(if bank == 0 { self.o_tau_c0 } else { self.o_tau_c1 }) }
    }
    fn ptr_mm(&mut self, bank: usize) -> *mut u64 {
        unsafe { self.pub_buf.ptr_mut().add(if bank == 0 { self.o_mm0 } else { self.o_mm1 }) }
    }
    fn ptr_row(&mut self, bank: usize) -> *mut u64 {
        unsafe { self.pub_buf.ptr_mut().add(if bank == 0 { self.o_row0 } else { self.o_row1 }) }
    }
}

#[inline]
fn eq1_c<C: ChallengeField>(z: C, r: C) -> C {
    let one = C::one();
    (one - z) * (one - r) + z * r
}

fn expf_rc(rc: i32, at: &'static str) -> Res<()> {
    if rc == 0 { Ok(()) } else { Err(format!("expf {at}: cuda rc {rc}")) }
}

#[cfg(test)]
static EXPF_FORCE_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
pub(crate) fn set_expf_force_off_for_test(off: bool) -> bool {
    EXPF_FORCE_OFF.swap(off, std::sync::atomic::Ordering::SeqCst)
}

fn expf_eligible(blocks: &[(usize, usize, usize)]) -> Res<bool> {
    #[cfg(test)]
    if EXPF_FORCE_OFF.load(std::sync::atomic::Ordering::SeqCst) {
        return Ok(false);
    }
    if crate::gpu1to1::ak3::tx::devtx_mode()? > 0 {
        return Ok(false);
    }
    Ok(!blocks.is_empty()
        && blocks.iter().all(|&(nr, nc, row_lo)| {
            nr >= 1
                && nc >= 2
                && nr <= 14
                && nc <= 14
                && row_lo % (1usize << nr) == 0
                && (1usize << nc) == row_lo + (1usize << nr)
        }))
}

#[allow(clippy::too_many_arguments)]
fn dev_exp_head_fast<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    ex: &ExpLayer,
    layer: u32,
    h: usize,
    hw: &ExpHeadWit,
    cl: &CastClaim<C>,
    cheat: Cheat,
    ch: &mut F,
    after: &mut dyn FnMut(usize, &EvalClaim<C>, &mut dyn FsChain),
    ws: &mut ExpFastWs,
) -> Res<(ExpHeadProof<C>, Vec<Vec<C>>)> {
    use crate::gpu1to1::ak3_ffi as effi;
    let blocks = ex.blocks();
    let nb = blocks.len();
    let st = eng.stream().raw();

    // E1: v_b = W_b-weighted MLE of the block's e = (1 - mm) A Bz.
    let r_split = crate::nvtx::range("ak3.exp.split");
    let mut split: Vec<C> = if hw.blocks.iter().all(|bw| bw.lo.is_empty()) {
        crate::gpu1to1::wit_dev::with_held_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(layer, 0), |d| {
            for (b, &blk) in blocks.iter().enumerate() {
                let (nr, nc, _) = blk;
                let (sub, w) = xp::block_subpoint(ex.log_s, blk, &cl.r_out).ok_or("subpoint")?;
                let sub_w: Vec<u64> = e3s(&sub).into_iter().flat_map(|x| x).collect();
                let w_w = of_c(w);
                // SAFETY: `ws.buf_a` holds >= `max_len` words; `ws.d_out` holds >= `3 * nb` words.
                unsafe {
                    let n_blk = d.e_into_on(h, b, ws.buf_a.ptr_mut(), eng.stream())?;
                    if n_blk > ws.max_len {
                        return Err("expf split: block exceeds workspace".to_string());
                    }
                    expf_rc(
                        effi::zkml_1to1_expf_split_dot(
                            sub_w.as_ptr(),
                            nr as u32,
                            nc as u32,
                            w_w.as_ptr(),
                            ws.buf_a.ptr(),
                            ws.ptr_sub_r(),
                            ws.ptr_sub_c(0),
                            ws.partials.ptr_mut(),
                            ws.d_out.ptr_mut().add(3 * b),
                            st,
                        ),
                        "split_dot",
                    )?;
                }
            }
            let raw = ws.dl_out(3 * nb, st)?;
            d.check_on(eng.stream())?;
            raw.chunks_exact(3).map(|c| to_c([c[0], c[1], c[2]])).collect::<Res<Vec<C>>>()
        })?
    } else {
        blocks
            .iter()
            .zip(&hw.blocks)
            .map(|(&blk, bw)| {
                let (sub, w) = xp::block_subpoint(ex.log_s, blk, &cl.r_out).named("subpoint")?;
                Ok(w * dev_mle_base(eng, &block_e_words(blk, bw), &sub)?)
            })
            .collect::<Res<_>>()?
    };
    drop(r_split);
    if let Some((hh, b, add)) = cheat.exp_split_add {
        if hh == h {
            split[b] += C::from(add);
            if cheat.exp_split_balance {
                split[(b + 1) % nb] -= C::from(add);
            }
        }
    }
    let mut cb = ext_bytes(&cl.r_out);
    cb.extend_from_slice(&ext_bytes(&[cl.y]));
    ch.absorb(EXP_CLAIM, &cb);
    let mut early =
        (cheat.exp_order == ExpOrder::RowPointBeforeSplit).then(|| challenges::<C, F>(ch, SC_ROW_POINT, blocks[0].0));
    absorb_ext(ch, EXP_SPLIT, &split);
    let two_lb_u64 = 1u64 << ex.lb;
    let mut out = Vec::with_capacity(nb);
    let mut rhos = Vec::with_capacity(nb);
    for (b, (&blk, bw)) in blocks.iter().zip(&hw.blocks).enumerate() {
        let (nr, nc, row_lo) = blk;
        let n = nr + nc;
        let len = 1usize << n;
        let theta: Vec<C> = early.take().unwrap_or_else(|| challenges(ch, SC_ROW_POINT, nr));
        let tau: Vec<C> = challenges(ch, SC_ZC_POINT, n);
        let bt: Vec<C> = challenges(ch, EXP_BATCH, xp::N_EXP_BATCH);
        let (sub, w) = xp::block_subpoint(ex.log_s, blk, &cl.r_out).named("subpoint")?;

        let r_load = crate::nvtx::range("ak3.exp.load");
        // SAFETY: `ws.buf_a` holds `5 * 3 * max_len` words and `len <= max_len`.
        let o = [0usize, 1, 2, 3, 4].map(|k| unsafe { ws.buf_a.ptr_mut().add(3 * len * k) });
        let (d_lo, d_hi, d_att) = if bw.lo.is_empty() {
            crate::gpu1to1::wit_dev::with_held_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(layer, 0), |d| {
                d.fill_5_slots_on(h, b, o, eng.stream())
            })?
        } else {
            let (wa, wbz) = (par_words(&bw.a), par_words(&bw.bz));
            let cols: [&[u64]; 5] = [&wa, &wbz, &bw.att, &bw.lo, &bw.hi];
            for (k, c) in cols.iter().enumerate() {
                let d = eng.upload(c).named("col")?;
                eng.lift_into(&d, len, o[k]).named("lift")?;
            }
            (std::ptr::null(), std::ptr::null(), std::ptr::null())
        };
        let sub_w: Vec<u64> = e3s(&sub).into_iter().flat_map(|x| x).collect();
        let th_w: Vec<u64> = e3s(&theta).into_iter().flat_map(|x| x).collect();
        let tau_w: Vec<u64> = e3s(&tau).into_iter().flat_map(|x| x).collect();
        let w_w = of_c(w);
        let bt_w: Vec<u64> = e3s(&bt).into_iter().flat_map(|x| x).collect();
        // SAFETY: workspace tables are sized for `max_r >= 2^nr` and `max_c >= 2^nc`.
        unsafe {
            expf_rc(
                effi::zkml_1to1_expf_init_pub(
                    sub_w.as_ptr(),
                    th_w.as_ptr(),
                    tau_w.as_ptr(),
                    w_w.as_ptr(),
                    nr as u32,
                    nc as u32,
                    ws.ptr_sub_r(),
                    ws.ptr_th_r(),
                    ws.ptr_tau_r(),
                    ws.ptr_sub_c(0),
                    ws.ptr_tau_c(0),
                    ws.ptr_mm(0),
                    st,
                ),
                "init_pub",
            )?;
        }
        drop(r_load);

        let r_rounds = crate::nvtx::range("ak3.rounds");
        let mut rounds: Vec<Vec<C>> = Vec::with_capacity(n);
        let mut rho: Vec<C> = Vec::with_capacity(n);
        let mut sub_scale = C::one();
        let mut tau_scale = C::one();
        let mut mm_bank = 0usize;
        let mut col_bank = 0usize;
        let mut row_bank = 0usize;
        let mut cur_is_a = true;

        // Round 0: base-field secret ops on `buf_a` (or direct `d_lo/d_hi/d_att` on held path).
        unsafe {
            expf_rc(
                effi::zkml_1to1_expf_r0(
                    ws.buf_a.ptr(),
                    d_lo,
                    d_hi,
                    d_att,
                    nr as u32,
                    nc as u32,
                    row_lo as u64,
                    two_lb_u64,
                    bt_w.as_ptr(),
                    sub_w.as_ptr(),
                    tau_w.as_ptr(),
                    ws.ptr_sub_r(),
                    ws.ptr_th_r(),
                    ws.ptr_tau_r(),
                    ws.ptr_sub_c(col_bank),
                    ws.ptr_tau_c(col_bank),
                    ws.partials.ptr_mut(),
                    ws.d_out.ptr_mut(),
                    st,
                ),
                "r0",
            )?;
        }
        let raw0 = ws.dl_out(15, st)?;
        if bw.lo.is_empty() {
            crate::gpu1to1::wit_dev::with_held_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(layer, 0), |d| {
                d.check_on(eng.stream())
            })?;
        }
        let s0: Vec<C> = raw0.chunks_exact(3).map(|c| to_c([c[0], c[1], c[2]])).collect::<Res<_>>()?;
        absorb_ext(ch, SC_ROUND, &s0);
        let mut r_prev = C::challenge(ch, SC_CH);
        rounds.push(s0);
        rho.push(r_prev);
        sub_scale *= eq1_c(sub[0], r_prev);
        tau_scale *= eq1_c(tau[0], r_prev);
        {
            let rp_w = of_c(r_prev);
            let ss_w = of_c(sub_scale);
            let ts_w = of_c(tau_scale);
            unsafe {
                expf_rc(
                    effi::zkml_1to1_expf_col_pub_step(
                        0,
                        nr as u32,
                        nc as u32,
                        row_lo as u64,
                        rp_w.as_ptr(),
                        ss_w.as_ptr(),
                        ts_w.as_ptr(),
                        ws.ptr_mm(mm_bank),
                        ws.ptr_mm(mm_bank ^ 1),
                        ws.ptr_sub_c(col_bank),
                        ws.ptr_sub_c(col_bank ^ 1),
                        ws.ptr_tau_c(col_bank),
                        ws.ptr_tau_c(col_bank ^ 1),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        st,
                    ),
                    "pub_step0",
                )?;
            }
            mm_bank ^= 1;
            col_bank ^= 1;
        }

        // Column rounds j = 1 .. nc - 1.
        for j in 1..nc {
            let (src, dst) = if cur_is_a {
                (ws.buf_a.ptr(), ws.buf_b.ptr_mut())
            } else {
                (ws.buf_b.ptr(), ws.buf_a.ptr_mut())
            };
            let rp_w = of_c(r_prev);
            let ss_w = of_c(sub_scale);
            let ts_w = of_c(tau_scale);
            unsafe {
                expf_rc(
                    effi::zkml_1to1_expf_col_round(
                        src,
                        dst,
                        if j == 1 { d_lo } else { std::ptr::null() },
                        if j == 1 { d_hi } else { std::ptr::null() },
                        if j == 1 { d_att } else { std::ptr::null() },
                        nr as u32,
                        nc as u32,
                        j as u32,
                        row_lo as u64,
                        two_lb_u64,
                        rp_w.as_ptr(),
                        ss_w.as_ptr(),
                        ts_w.as_ptr(),
                        bt_w.as_ptr(),
                        sub_w.as_ptr().add(3 * j),
                        tau_w.as_ptr().add(3 * j),
                        ws.ptr_sub_r(),
                        ws.ptr_th_r(),
                        ws.ptr_tau_r(),
                        ws.ptr_sub_c(col_bank),
                        ws.ptr_tau_c(col_bank),
                        ws.ptr_mm(mm_bank),
                        ws.partials.ptr_mut(),
                        ws.d_out.ptr_mut(),
                        st,
                    ),
                    "col_round",
                )?;
            }
            cur_is_a = !cur_is_a;
            let raw = ws.dl_out(15, st)?;
            let sj: Vec<C> = raw.chunks_exact(3).map(|c| to_c([c[0], c[1], c[2]])).collect::<Res<_>>()?;
            absorb_ext(ch, SC_ROUND, &sj);
            r_prev = C::challenge(ch, SC_CH);
            rounds.push(sj);
            rho.push(r_prev);
            sub_scale *= eq1_c(sub[j], r_prev);
            tau_scale *= eq1_c(tau[j], r_prev);
            let rp_w = of_c(r_prev);
            let ss_w = of_c(sub_scale);
            let ts_w = of_c(tau_scale);
            let last_col = j + 1 == nc;
            let row0 = ws.ptr_row(0);
            unsafe {
                expf_rc(
                    effi::zkml_1to1_expf_col_pub_step(
                        j as u32,
                        nr as u32,
                        nc as u32,
                        row_lo as u64,
                        rp_w.as_ptr(),
                        ss_w.as_ptr(),
                        ts_w.as_ptr(),
                        ws.ptr_mm(mm_bank),
                        ws.ptr_mm(mm_bank ^ 1),
                        if last_col { std::ptr::null() } else { ws.ptr_sub_c(col_bank) },
                        if last_col { std::ptr::null_mut() } else { ws.ptr_sub_c(col_bank ^ 1) },
                        if last_col { std::ptr::null() } else { ws.ptr_tau_c(col_bank) },
                        if last_col { std::ptr::null_mut() } else { ws.ptr_tau_c(col_bank ^ 1) },
                        if last_col { ws.ptr_sub_r() } else { std::ptr::null() },
                        if last_col { ws.ptr_th_r() } else { std::ptr::null() },
                        if last_col { ws.ptr_tau_r() } else { std::ptr::null() },
                        if last_col { row0 } else { std::ptr::null_mut() },
                        if last_col { row0.add(3 * ws.max_r) } else { std::ptr::null_mut() },
                        if last_col { row0.add(6 * ws.max_r) } else { std::ptr::null_mut() },
                        if last_col { row0.add(9 * ws.max_r) } else { std::ptr::null_mut() },
                        st,
                    ),
                    "pub_step",
                )?;
            }
            mm_bank ^= 1;
            if !last_col {
                col_bank ^= 1;
            } else {
                row_bank = 0;
            }
        }

        // Row rounds j = nc .. n - 1 (single-CTA fused fold + eval).
        for j in nc..n {
            let (src, dst) = if cur_is_a {
                (ws.buf_a.ptr(), ws.buf_b.ptr_mut())
            } else {
                (ws.buf_b.ptr(), ws.buf_a.ptr_mut())
            };
            let len_j = 1usize << (n - j);
            let fold_pub = if j == nc { 0u32 } else { 1u32 };
            let pub_src = ws.ptr_row(row_bank);
            let pub_dst = ws.ptr_row(row_bank ^ 1);
            let rp_w = of_c(r_prev);
            unsafe {
                expf_rc(
                    effi::zkml_1to1_expf_row_round(
                        src,
                        dst,
                        pub_src,
                        pub_dst,
                        len_j as u32,
                        ws.max_r as u32,
                        fold_pub,
                        two_lb_u64,
                        rp_w.as_ptr(),
                        bt_w.as_ptr(),
                        ws.d_out.ptr_mut(),
                        st,
                    ),
                    "row_round",
                )?;
            }
            cur_is_a = !cur_is_a;
            if fold_pub != 0 {
                row_bank ^= 1;
            }
            let raw = ws.dl_out(15, st)?;
            let sj: Vec<C> = raw.chunks_exact(3).map(|c| to_c([c[0], c[1], c[2]])).collect::<Res<_>>()?;
            absorb_ext(ch, SC_ROUND, &sj);
            r_prev = C::challenge(ch, SC_CH);
            rounds.push(sj);
            rho.push(r_prev);
        }
        drop(r_rounds);

        // Final fold of T0..T4 + piggybacked smax MLE in 1 sync.
        let r_sm = crate::nvtx::range("ak3.exp.smax");
        let src = if cur_is_a { ws.buf_a.ptr() } else { ws.buf_b.ptr() };
        let rp_w = of_c(r_prev);
        let (fin_a, fin_bz, fin_att, fin_lo, fin_hi, sm) = if hw.smax.is_empty() {
            let off = h * (1usize << ex.log_s) + row_lo;
            let smax_ptr = crate::gpu1to1::wit_dev::with_held_keyed(
                crate::gpu1to1::wit_dev::HeldKey::exp(layer, 0),
                |d| d.smax_ptr_at(off, 1 << nr),
            )?;
            let rho_r_w: Vec<u64> = e3s(&rho[nc..]).into_iter().flat_map(|x| x).collect();
            unsafe {
                expf_rc(
                    effi::zkml_1to1_expf_finals_smax(
                        src,
                        rp_w.as_ptr(),
                        smax_ptr,
                        rho_r_w.as_ptr(),
                        nr as u32,
                        ws.d_out.ptr_mut(),
                        st,
                    ),
                    "finals_smax",
                )?;
            }
            let raw = ws.dl_out(18, st)?;
            let f: Vec<C> = raw.chunks_exact(3).map(|c| to_c([c[0], c[1], c[2]])).collect::<Res<_>>()?;
            (f[0], f[1], f[2], f[3], f[4], f[5])
        } else {
            unsafe {
                expf_rc(
                    effi::zkml_1to1_expf_finals_smax(
                        src,
                        rp_w.as_ptr(),
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        ws.d_out.ptr_mut(),
                        st,
                    ),
                    "finals",
                )?;
            }
            let raw = ws.dl_out(15, st)?;
            let f: Vec<C> = raw.chunks_exact(3).map(|c| to_c([c[0], c[1], c[2]])).collect::<Res<_>>()?;
            let sm = dev_mle_base(eng, &base_words(&hw.smax[row_lo..row_lo + (1 << nr)]), &rho[nc..])?;
            (f[0], f[1], f[2], f[3], f[4], sm)
        };
        drop(r_sm);
        let finals = vec![fin_lo, fin_hi, fin_att, fin_a, fin_bz, sm];
        absorb_ext(ch, SC_FINALS, &finals);
        let _: Vec<C> = challenges(ch, SC_SLOT_POINT, 2);
        let e5 = EvalClaim { point: rho.clone(), value: exp_prove::v5_of(ex, blk, &rho, &finals) };
        after(b, &e5, ch);
        out.push(ExpBlockProof { rounds, finals });
        rhos.push(rho);
    }
    Ok((ExpHeadProof { split, blocks: out }, rhos))
}

#[allow(clippy::too_many_arguments)]
fn dev_exp_head_with_ws<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    ex: &ExpLayer,
    layer: u32,
    h: usize,
    hw: &ExpHeadWit,
    cl: &CastClaim<C>,
    cheat: Cheat,
    ch: &mut F,
    after: &mut dyn FnMut(usize, &EvalClaim<C>, &mut dyn FsChain),
    ws: &mut Option<ExpFastWs>,
) -> Res<(ExpHeadProof<C>, Vec<Vec<C>>)> {
    deg3::<C>()?;
    let blocks = ex.blocks();
    if expf_eligible(&blocks)? {
        let fast_ws = match ws {
            Some(w) => w,
            None => ws.insert(ExpFastWs::new(eng, &blocks)?),
        };
        return dev_exp_head_fast(eng, ex, layer, h, hw, cl, cheat, ch, after, fast_ws);
    }
    dev_exp_head_generic(eng, ex, layer, h, hw, cl, cheat, ch, after)
}

/// E1-E4 of head `h` with `after(b, E5)` per block; the proof and `rho_b`.
pub(crate) fn dev_exp_head<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    ex: &ExpLayer,
    layer: u32,
    h: usize,
    hw: &ExpHeadWit,
    cl: &CastClaim<C>,
    cheat: Cheat,
    ch: &mut F,
    after: &mut dyn FnMut(usize, &EvalClaim<C>, &mut dyn FsChain),
) -> Res<(ExpHeadProof<C>, Vec<Vec<C>>)> {
    let mut local_ws = None;
    dev_exp_head_with_ws(eng, ex, layer, h, hw, cl, cheat, ch, after, &mut local_ws)
}

#[allow(clippy::too_many_arguments)]
fn dev_exp_head_generic<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    ex: &ExpLayer,
    layer: u32,
    h: usize,
    hw: &ExpHeadWit,
    cl: &CastClaim<C>,
    cheat: Cheat,
    ch: &mut F,
    after: &mut dyn FnMut(usize, &EvalClaim<C>, &mut dyn FsChain),
) -> Res<(ExpHeadProof<C>, Vec<Vec<C>>)> {
    deg3::<C>()?;
    let blocks = ex.blocks();
    let nb = blocks.len();
    // E1: v_b = W_b-weighted MLE of the block's e = (1 - mm) A Bz.
    let r_split = crate::nvtx::range("ak3.exp.split");
    let mut split: Vec<C> = blocks
        .iter()
        .zip(&hw.blocks)
        .enumerate()
        .map(|(b, (&blk, bw))| {
            let (sub, w) = xp::block_subpoint(ex.log_s, blk, &cl.r_out).named("subpoint")?;
            if bw.lo.is_empty() {
                // Device-held witness: e is built on the device from the stack.
                let e = crate::gpu1to1::wit_dev::with_held_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(layer, 0), |d| d.e_buf(h, b))?;
                return Ok(w * dev_mle_ptr(eng, e.ptr(), &sub)?);
            }
            Ok(w * dev_mle_base(eng, &block_e_words(blk, bw), &sub)?)
        })
        .collect::<Res<_>>()?;
    drop(r_split);
    if let Some((hh, b, add)) = cheat.exp_split_add {
        if hh == h {
            split[b] += C::from(add);
            if cheat.exp_split_balance {
                split[(b + 1) % nb] -= C::from(add);
            }
        }
    }
    let mut cb = ext_bytes(&cl.r_out);
    cb.extend_from_slice(&ext_bytes(&[cl.y]));
    ch.absorb(EXP_CLAIM, &cb);
    let mut early =
        (cheat.exp_order == ExpOrder::RowPointBeforeSplit).then(|| challenges::<C, F>(ch, SC_ROW_POINT, blocks[0].0));
    absorb_ext(ch, EXP_SPLIT, &split);
    let two_lb = C::from(1u64 << ex.lb);
    let mut out = Vec::with_capacity(nb);
    let mut rhos = Vec::with_capacity(nb);
    for (b, (&blk, bw)) in blocks.iter().zip(&hw.blocks).enumerate() {
        let (nr, nc, row_lo) = blk;
        let n = nr + nc;
        let theta: Vec<C> = early.take().unwrap_or_else(|| challenges(ch, SC_ROW_POINT, nr));
        let tau: Vec<C> = challenges(ch, SC_ZC_POINT, n);
        let bt: Vec<C> = challenges(ch, EXP_BATCH, xp::N_EXP_BATCH);
        let (sub, w) = xp::block_subpoint(ex.log_s, blk, &cl.r_out).named("subpoint")?;
        let len = 1usize << n;
        let r_load = crate::nvtx::range("ak3.exp.load");
        let mut sc = Sc::new_uninit(eng, 10, len).named("sc")?;
        // Slots: W_b, eq(theta, row), 1 - mm, A, Bz, att, eq(tau), lo, hi, mm.
        let s0 = sc.slot(0);
        eng.eq_into(&e3s(&sub), s0).named("eq sub")?;
        eng.lincomb_into(&[(s0 as *const u64, of_c(w))], len, s0).named("W_b")?;
        let s1 = sc.slot(1);
        eng.eq_skip_into(&e3s(&theta), nc, s1).named("eq theta")?;
        if bw.lo.is_empty() {
            // Device-held witness: the 7 slots come from the device stack.
            let o = [2usize, 3, 4, 5, 7, 8, 9].map(|k| sc.slot(k));
            crate::gpu1to1::wit_dev::with_held_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(layer, 0), |d| d.fill_slots(h, b, o))?;
        } else {
            let (mm, omm): (Vec<u64>, Vec<u64>) = {
                use rayon::prelude::*;
                let mm: Vec<u64> = (0..len).into_par_iter().map(|x| mask_bit(blk, x)).collect();
                let omm = mm.par_iter().map(|&m| 1 - m).collect();
                (mm, omm)
            };
            let (wa, wbz) = (par_words(&bw.a), par_words(&bw.bz));
            let cols: [(usize, &[u64]); 7] =
                [(2, &omm), (3, &wa), (4, &wbz), (5, &bw.att), (7, &bw.lo), (8, &bw.hi), (9, &mm)];
            for &(k, c) in cols.iter() {
                let d = eng.upload(c).named("col")?;
                let s = sc.slot(k);
                eng.lift_into(&d, len, s).named("lift")?;
            }
        }
        let s6 = sc.slot(6);
        eng.eq_into(&e3s(&tau), s6).named("eq tau")?;
        drop(r_load);
        // E3 (spec 1.8.2), degree 4.
        let v = Poly::<C>::v;
        let att = v(5);
        let f = v(0)
            .scale(bt[0])
            .add(&v(1).scale(bt[1]))
            .mul(&v(2))
            .mul(&v(3))
            .mul(&v(4))
            .add(&v(1).mul(&att).scale(bt[2]))
            .add(
                &v(6).mul(
                    &att.mul(&v(7).add(&v(8).scale(two_lb)))
                        .scale(bt[3])
                        .add(&att.mul(&v(9)).scale(bt[4]))
                        .add(&att.mul(&att).sub(&att).scale(bt[5])),
                ),
            );
        let (rounds, rho, fin) = dev_rounds(eng, sc, &f, xp::EXP_DEGREE, ch)?;
        let r_sm = crate::nvtx::range("ak3.exp.smax");
        let sm = if hw.smax.is_empty() {
            // Device-held witness: the smax column never left the device.
            let off = h * (1usize << ex.log_s) + row_lo;
            crate::gpu1to1::wit_dev::with_held_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(layer, 0), |d| {
                dev_mle_ptr(eng, d.smax_ptr_at(off, 1 << nr)?, &rho[nc..]).map_err(|e| format!("held smax mle: {e:?}"))
            })?
        } else {
            dev_mle_base(eng, &base_words(&hw.smax[row_lo..row_lo + (1 << nr)]), &rho[nc..])?
        };
        drop(r_sm);
        let finals = vec![fin[7], fin[8], fin[5], fin[3], fin[4], sm];
        absorb_ext(ch, SC_FINALS, &finals);
        let _: Vec<C> = challenges(ch, SC_SLOT_POINT, 2);
        let e5 = EvalClaim { point: rho.clone(), value: exp_prove::v5_of(ex, blk, &rho, &finals) };
        after(b, &e5, ch);
        out.push(ExpBlockProof { rounds, finals });
        rhos.push(rho);
    }
    Ok((ExpHeadProof { split, blocks: out }, rhos))
}

/// X0: the `smax` batch DS (degree 2).
pub(crate) fn dev_smax<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    ex: &ExpLayer,
    ew: &ExpWitness,
    layer: u32,
    rhos: &[Vec<Vec<C>>],
    ch: &mut F,
) -> Res<(Vec<Vec<C>>, C)> {
    deg3::<C>()?;
    let alpha: Vec<C> = challenges(ch, SC_CLAIM_BATCH, ex.nb());
    let n = ex.n_smax();
    let len = 1usize << n;
    let mut eqs = Vec::new();
    let mut k = 0;
    for (h, rh) in rhos.iter().enumerate() {
        for (b, rho) in rh.iter().enumerate() {
            eqs.push((eng.eq(&e3s(&xp::smax_point(ex, h, b, rho))).named("eq")?, alpha[k]));
            k += 1;
        }
    }
    let mut sc = Sc::new_uninit(eng, 2, len).named("sc")?;
    let held = ew.heads.iter().all(|h| h.smax.is_empty());
    let d = if held {
        // Device-held witness: the column goes D2D into a zero padded buffer.
        let mut d = eng.zeroed(len).named("smax")?;
        crate::gpu1to1::wit_dev::with_held_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(layer, 0), |e| {
            let n = e.smax_len()?;
            if n > len {
                return Err(format!("held smax column {n} cells past {len}"));
            }
            // SAFETY: d holds len >= n words.
            unsafe { e.copy_smax_to(d.ptr_mut(), n) }.map(|_| ())
        })?;
        d
    } else {
        eng.upload(&base_words(&exp_prove::smax_column(ex, ew))).named("smax")?
    };
    let s0 = sc.slot(0);
    eng.lift_into(&d, len, s0).named("lift")?;
    let parts: Vec<(*const u64, E3)> = eqs.iter().map(|(t, a)| (t.ptr(), of_c(*a))).collect();
    let s1 = sc.slot(1);
    eng.lincomb_into(&parts, len, s1).named("g")?;
    let f = Poly::<C>::v(0).mul(&Poly::v(1));
    let (rounds, _rho, fin) = dev_rounds(eng, sc, &f, 2, ch)?;
    absorb_ext(ch, SC_FINALS, &[fin[0]]);
    Ok((rounds, fin[0]))
}

/// The device side of the exp epilogue.
pub(crate) struct DevExpEpi<C> {
    p: ExpEpiProof<C>,
    y_lo: Option<Tab>,
    y_hi: Option<Tab>,
    /// Per block (table order): weight point, `beta_lo`, `beta_hi`, `lo`, `hi` columns.
    wpt: Vec<(Vec<C>, C, C, ScrubBuf, ScrubBuf)>,
    per_head: usize,
    /// C2': `Y_lo`, `Y_hi` share 1 root (oracle 3), absorbed once.
    one_root: bool,
}

impl<C: ChallengeField> DevExpEpi<C> {
    fn new(x0_rounds: Vec<Vec<C>>, x0_final: C) -> Self {
        DevExpEpi {
            p: ExpEpiProof {
                x0_rounds,
                x0_final,
                y_lo_root: [0; 32],
                y_hi_root: [0; 32],
                y_lo_zeta: Vec::new(),
                y_hi_zeta: Vec::new(),
                tab_rounds: Vec::new(),
                tab_final: C::zero(),
                y_lo_rho: Vec::new(),
                y_hi_zero: Vec::new(),
            },
            y_lo: None,
            y_hi: None,
            wpt: Vec::new(),
            per_head: 0,
            one_root: false,
        }
    }

    /// X3: `Y_lo = sum_b beta_lo_b lo_b*(eq_w)`, `Y_hi` likewise; commit both
    /// (under `c2p` as 1 commitment, oracle 3).
    #[allow(clippy::too_many_arguments)]
    fn commit_ys(
        &mut self,
        eng: &Eng,
        ex: &ExpLayer,
        ew: &ExpWitness,
        layer: u32,
        rhos: &[Vec<Vec<C>>],
        beta: &[C],
        cheat: Cheat,
        c2p: bool,
        reduce: bool,
        oracle: &mut hz::Oracle,
    ) -> Res<()> {
        let (ml, mh) = (1usize << ex.lb, 1usize << ex.hb);
        let _r = crate::nvtx::range("ak3.fin.x3");
        self.per_head = ex.blocks().len();
        // 1 accumulator per Y: a pushed table is folded in and dropped at once.
        let (mut ylo, mut yhi) = (eng.tab(ml).named("Y_lo")?, eng.tab(mh).named("Y_hi")?);
        // Honest path: beta is fixed before the first push (X3, LS-1 pre-combined), so
        // every block pushes beta*e into 1 zeroed accumulator per table, reduced once.
        let fast = !reduce && !cheat.exp_y_shift;
        // Else 1 push scratch (6 m words) for every block: push_fold zeroes it per call.
        let (mut pacc, mut pacc_h) = if fast {
            (eng.zeroed(6 * ml).named("push scratch")?, eng.zeroed(6 * mh).named("push scratch hi")?)
        } else {
            (eng.zeroed(6 * ml.max(mh)).named("push scratch")?, eng.zeroed(1).named("push scratch hi")?)
        };
        let mut k = 0;
        let r_push = crate::nvtx::range("ak3.fin.x3.push");
        for (h, (hw, rh)) in ew.heads.iter().zip(rhos).enumerate() {
            for (b, (bw, rho)) in hw.blocks.iter().zip(rh).enumerate() {
                let held = bw.lo.is_empty();
                if held && (reduce || cheat.exp_y_shift) {
                    return Err("ak3 layer: a device-held witness has no forger paths".to_string());
                }
                let w = if cheat.exp_weight_zero { vec![C::zero(); rho.len()] } else { rho.clone() };
                let e = eng.eq(&e3s(&w)).named("eq")?;
                let (bl, bh) = (beta[2 * k], beta[2 * k + 1]);
                // As they are (an index >= m sets E_INDEX); only the test
                // driver reduces mod the table size, as the forger's reference.
                let shift = cheat.exp_y_shift as u64;
                let (dlo, dhi) = if held {
                    crate::gpu1to1::wit_dev::with_held_keyed(crate::gpu1to1::wit_dev::HeldKey::exp(layer, 0), |d| Ok((d.col_copy_n(h, b, 0, e.n)?, d.col_copy_n(h, b, 1, e.n)?)))?
                } else {
                    (eng.upload_staged(&bw.lo).named("lo col")?, eng.upload_staged(&bw.hi).named("hi col")?)
                };
                if fast {
                    eng.push_acc(e.ptr(), e.n, &dlo, ml, of_c(bl), &mut pacc).named("push acc lo")?;
                    eng.push_acc(e.ptr(), e.n, &dhi, mh, of_c(bh), &mut pacc_h).named("push acc hi")?;
                } else if !reduce && shift == 0 {
                    // The pushed indices are the columns themselves: 1 upload each.
                    eng.push_fold(e.ptr(), e.n, &dlo, ml, of_c(bl), &mut pacc, &mut ylo).named("push fold lo")?;
                    eng.push_fold(e.ptr(), e.n, &dhi, mh, of_c(bh), &mut pacc, &mut yhi).named("push fold hi")?;
                } else {
                    let (ilo, ihi): (Vec<u64>, Vec<u64>) = {
                        use rayon::prelude::*;
                        if reduce {
                            (
                                bw.lo.par_iter().map(|&i| (i + shift) % ml as u64).collect(),
                                bw.hi.par_iter().map(|&i| i % mh as u64).collect(),
                            )
                        } else {
                            (bw.lo.par_iter().map(|&i| i + shift).collect(), bw.hi.clone())
                        }
                    };
                    {
                        let up = eng.upload_staged(&ilo).named("lo")?;
                        eng.push_fold(e.ptr(), e.n, &up, ml, of_c(bl), &mut pacc, &mut ylo).named("push fold lo")?;
                    }
                    {
                        let up = eng.upload_staged(&ihi).named("hi")?;
                        eng.push_fold(e.ptr(), e.n, &up, mh, of_c(bh), &mut pacc, &mut yhi).named("push fold hi")?;
                    }
                }
                #[cfg(test)]
                if crate::gpu1to1::ak3::scrub_test::commit_fault() {
                    return Err("ak3 layer: commit_ys test fault".to_string());
                }
                self.wpt.push((w, bl, bh, dlo, dhi));
                k += 1;
            }
        }
        if fast {
            eng.push_fin(&pacc, ml, &mut ylo).named("push fin lo")?;
            eng.push_fin(&pacc_h, mh, &mut yhi).named("push fin hi")?;
        }
        drop((pacc, pacc_h));
        if let Some((j, add, hi)) = cheat.exp_y_add {
            let y = if hi { &mut yhi } else { &mut ylo };
            let mut v = eng.download(y).named("Y")?;
            v[j] = of_c(to_c::<C>(v[j])? + C::from(add));
            *y = eng.upload_tab(&v).named("Y")?;
        }
        if c2p && oracle.forge.is_none() && crate::gpu1to1::p2c_b1::y_dev_hook_active() {
            let _r_commit = crate::nvtx::range("ak3.fin.x3.commit");
            let r = crate::gpu1to1::p2c_b1::call_y_dev_hook(
                C2P_EXP_Y,
                eng,
                &[(CommitId::YLo, &ylo, ex.lb), (CommitId::YHi, &yhi, ex.hb)],
            )?;
            (self.p.y_lo_root, self.p.y_hi_root) = (r, r);
        } else {
            let cols = |t: &Tab| -> Res<Vec<Vec<B>>> {
                use rayon::prelude::*;
                let mut out: Vec<Vec<B>> = (0..3).map(|_| Vec::with_capacity(t.n)).collect();
                eng.download_chunks(t, |first, w| {
                    for (k, col) in out.iter_mut().enumerate() {
                        let n = w.len() / 3;
                        col.spare_capacity_mut()[first..first + n]
                            .par_iter_mut()
                            .zip(w.par_chunks_exact(3))
                            .for_each(|(o, e)| {
                                o.write(B::from(e[k]));
                            });
                    }
                })
                .named("Y")?;
                // SAFETY: every entry `0 .. n` of each column was written above.
                out.iter_mut().for_each(|c| unsafe { c.set_len(t.n) });
                Ok(out)
            };
            let r_cols = crate::nvtx::range("ak3.fin.x3.cols");
            let (lo, hi) = (cols(&ylo)?, cols(&yhi)?);
            drop(r_cols);
            let _r_commit = crate::nvtx::range("ak3.fin.x3.commit");
            if c2p {
                let (lb, hb) = (ex.lb as usize, ex.hb as usize);
                let r = oracle.commit_multi(&[(CommitId::YLo, &lo, lb), (CommitId::YHi, &hi, hb)]);
                (self.p.y_lo_root, self.p.y_hi_root) = (r, r);
            } else {
                self.p.y_lo_root = oracle.commit(CommitId::YLo, &lo, ex.lb as usize);
                self.p.y_hi_root = oracle.commit(CommitId::YHi, &hi, ex.hb as usize);
            }
        }
        self.one_root = c2p;
        self.y_lo = Some(ylo);
        self.y_hi = Some(yhi);
        Ok(())
    }

    fn absorb_roots<F: FsChain>(&self, ch: &mut F) {
        ch.absorb(LS_ROOT, &self.p.y_lo_root);
        if !self.one_root {
            ch.absorb(LS_ROOT, &self.p.y_hi_root);
        }
    }

    /// Witness tree of block `(h, b)`: `p = beta eq(w)`, `q = gamma - index`.
    #[allow(clippy::too_many_arguments)]
    fn wit_tree_into(&self, eng: &Eng, h: usize, b: usize, hi: bool, gamma: C, n: usize, pp: *mut u64, qp: *mut u64) -> Res<()> {
        let (w, bl, bh, dlo, dhi) = self.wpt.get(h * self.per_head + b).named("witness tree block")?;
        let beta = if hi { *bh } else { *bl };
        eng.eq_into(&e3s(w), pp).named("eq w")?;
        eng.lincomb_into(&[(pp as *const u64, of_c(beta))], n, pp).named("beta eq")?;
        let idx = if hi { dhi } else { dlo };
        eng.affine_into(of_c(gamma), of_c(-C::one()), Some(idx), ZERO, None, n, qp).named("q")
    }

    /// The `TabExp` (on `Y_lo`) or `Z0` (on `Y_hi`) table tree.
    fn tab_tree_into(&self, eng: &Eng, hi: bool, gamma: C, n: usize, pp: *mut u64, qp: *mut u64) -> Res<()> {
        let y = if hi { self.y_hi.as_ref() } else { self.y_lo.as_ref() }.named("Y")?;
        eng.lincomb_into(&[(y.ptr(), ONE)], n, pp).named("Y copy")?;
        eng.affine_into(of_c(gamma), of_c(-C::one()), None, ZERO, None, n, qp).named("q")
    }

    /// X6: `Y_lo`, `Y_hi` at `zeta` when the batch has their depth.
    fn open_ys_at_zeta<F: FsChain>(&mut self, eng: &Eng, ex: &ExpLayer, d: usize, z: &[C], ch: &mut F) -> Res<()> {
        for hi in [false, true] {
            let dep = if hi { ex.hb } else { ex.lb };
            if dep as usize != d {
                continue;
            }
            let y = if hi { self.y_hi.as_ref() } else { self.y_lo.as_ref() }.named("Y")?;
            let sv = dev_coord_mles(eng, y, z)?;
            absorb_ext(ch, SC_SLOT_VALS, &sv);
            let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(C::DEGREE));
            if hi {
                self.p.y_hi_zeta = sv;
            } else {
                self.p.y_lo_zeta = sv;
            }
        }
        Ok(())
    }

    /// X7: the `TabExp` inner-product DS and the `Y_lo` opening.
    fn prove_tab_ip<F: FsChain>(&mut self, eng: &Eng, ex: &ExpLayer, ch: &mut F) -> Res<()> {
        let ylo = self.y_lo.as_ref().named("Y_lo")?;
        let len = 1usize << ex.lb;
        let mut sc = Sc::new_uninit(eng, 2, len).named("sc")?;
        let s0 = sc.slot(0);
        let held_tab = if crate::gpu1to1::wit_dev::held_on() {
            crate::gpu1to1::wit_dev::with_held(|d| Ok(d.tab_ptr_if_matches(&ex.tab))).ok().flatten()
        } else {
            None
        };
        if let Some((ptr, n)) = held_tab.filter(|&(_, n)| n == len) {
            eng.lift_ptr_into(ptr, len, s0).named("lift tab")?;
        } else {
            let tab_u64 = tab_exp_canon_cached(&ex.tab);
            let d = eng.upload_staged(&tab_u64).named("tab")?;
            eng.lift_into(&d, len, s0).named("lift tab")?;
        }
        sc.set(eng, 1, ylo).named("Y_lo")?;
        let f = Poly::<C>::v(0).mul(&Poly::v(1));
        let (rounds, rho, fin) = dev_rounds(eng, sc, &f, 2, ch)?;
        absorb_ext(ch, SC_FINALS, &[fin[1]]);
        let sv = dev_coord_mles(eng, ylo, &rho)?;
        absorb_ext(ch, SC_SLOT_VALS, &sv);
        let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(C::DEGREE));
        self.p.tab_rounds = rounds;
        self.p.tab_final = fin[1];
        self.p.y_lo_rho = sv;
        Ok(())
    }

    /// X7 end: `Y_hi` at the zero point.
    fn open_hi_zero<F: FsChain>(&mut self, eng: &Eng, ch: &mut F) -> Res<()> {
        let yhi = self.y_hi.as_ref().named("Y_hi")?;
        let y0 = yhi.buf.download_slice_on(0, 3, eng.stream()).named("Y_hi")?;
        let sv: Vec<C> = y0.iter().map(|&w| C::from_base(B::from(w))).collect();
        absorb_ext(ch, SC_SLOT_VALS, &sv);
        let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(C::DEGREE));
        self.p.y_hi_zero = sv;
        Ok(())
    }
}

/// X3 alone on a new epilogue and a new oracle, for the held-arm test of the
/// exp prover (`commit_ys` is private): the `Y_lo` and `Y_hi` roots.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn commit_ys_roots_for_test<C: ChallengeField>(
    eng: &Eng,
    ex: &ExpLayer,
    ew: &ExpWitness,
    layer: u32,
    rhos: &[Vec<Vec<C>>],
    beta: &[C],
    cheat: Cheat,
    c2p: bool,
) -> Res<([u8; 32], [u8; 32])> {
    let mut x = DevExpEpi::<C>::new(Vec::new(), C::zero());
    let mut oracle = hz::Oracle::default();
    x.commit_ys(eng, ex, ew, layer, rhos, beta, cheat, c2p, false, &mut oracle)?;
    Ok((x.p.y_lo_root, x.p.y_hi_root))
}

/// Requant body Q0-Q4 of head `h` (`params` under `req/params`); proof, rho.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dev_req_body<C: ChallengeField, F: FsChain>(
    eng: &Eng,
    st: &LayerStmt,
    h: usize,
    params: &[u8],
    rw: &ReqWitness,
    cl: &CastClaim<C>,
    zr: &[C],
    ch: &mut F,
) -> Res<(CastBodyProof<C>, Vec<C>)> {
    deg3::<C>()?;
    let ri = &st.reqs[h];
    let (n, rt) = (ri.n(), st.rt);
    ch.absorb(REQ_PARAMS, params);
    let mut cb = ext_bytes(&cl.r_out);
    cb.extend_from_slice(&ext_bytes(&[cl.y]));
    ch.absorb(REQ_CLAIM, &cb);
    let tau: Vec<C> = challenges(ch, SC_ZC_POINT, n);
    let bt: Vec<C> = challenges(ch, REQ_BATCH, rq::N_LEGS + 2);
    let len = 1usize << n;
    let r_load = crate::nvtx::range("ak3.req.load");
    let mut sc = Sc::new_uninit(eng, 3 + rq::N_ATOMS + 2, len).named("sc")?;
    for (k, pt) in [zr.to_vec(), tau, cl.r_out.clone()].iter().enumerate() {
        let s = sc.slot(k);
        eng.eq_into(&pt.iter().map(|&c| of_c(c)).collect::<Vec<_>>(), s).named("eq")?;
    }
    if rw.cols[0].is_empty() {
        // REQDEV: the witness is on the device; no host column, no upload.
        use crate::gpu1to1::req_dev as rd;
        rd::each_atom(st.layer, h, |k, a| {
            let s = sc.slot(3 + k);
            eng.lift_ptr_into(a, len, s).named("lift")
        })?;
        let (dd, dh) = rd::dcols(eng, st.layer, h)?;
        for (k, c) in [&dd, &dh].into_iter().enumerate() {
            let s = sc.slot(3 + rq::N_ATOMS + k);
            eng.lift_into(c, len, s).named("lift D")?;
        }
    } else {
        for k in 0..rq::N_ATOMS {
            let d = eng.upload_canon_ring(&rw.cols[k]).named("atom")?;
            let s = sc.slot(3 + k);
            eng.lift_into(&d, len, s).named("lift")?;
        }
        let col_vars = ri.col_vars();
        let d_rows = &rw.d;
        for (k, shift) in [0u32, 1u32].into_iter().enumerate() {
            let d = eng
                .upload_ring_with(len, |off, dst| {
                    use rayon::prelude::*;
                    if dst.len() >= (1 << 15) {
                        dst.par_chunks_mut(1 << 15).enumerate().for_each(|(ci, ch)| {
                            let base = off + (ci << 15);
                            for (j, slot) in ch.iter_mut().enumerate() {
                                *slot = d_rows[(base + j) >> col_vars] >> shift;
                            }
                        });
                    } else {
                        for (j, slot) in dst.iter_mut().enumerate() {
                            *slot = d_rows[(off + j) >> col_vars] >> shift;
                        }
                    }
                })
                .named("D")?;
            let s = sc.slot(3 + rq::N_ATOMS + k);
            eng.lift_into(&d, len, s).named("lift D")?;
        }
    }
    drop(r_load);
    // Q3: eq(zeta) sum delta g + nu eq(tau) sg(sg - 1) + eps eq(r_out) s m
    let one = Poly::<C>::k(C::one());
    let (sg, mlo, mhi, alo, blo, z, d, dh) =
        (Poly::v(3), Poly::v(4), Poly::v(5), Poly::v(6), Poly::v(7), Poly::v(8), Poly::v(9), Poly::v(10));
    let two_s = C::from_base(B::from(2u64).pow_u64(u64::from(rt)));
    let inv = C::from_base(inv_pow2(rt)?);
    let s = one.sub(&sg).sub(&sg);
    let m = mlo.add(&mhi.scale(two_s));
    let a = s.mul(&z).sub(&m.mul(&d)).add(&d.sub(&one).sub(&dh));
    let b = dh.add(&m.mul(&d)).sub(&s.mul(&z));
    let g = [mlo.clone(), mhi.clone(), alo.clone(), a.sub(&alo).scale(inv), blo.clone(), b.sub(&blo).scale(inv)];
    let mut lin = Poly::k(C::zero());
    for (t, gt) in g.iter().enumerate() {
        lin = lin.add(&gt.scale(bt[t]));
    }
    let f = Poly::<C>::v(0)
        .mul(&lin)
        .add(&Poly::v(1).mul(&sg).mul(&sg.sub(&one)).scale(bt[6]))
        .add(&Poly::v(2).mul(&s).mul(&m).scale(bt[7]));
    let (rounds, rho, fin) = dev_rounds(eng, sc, &f, 3, ch)?;
    let finals = fin[3..3 + rq::N_ATOMS].to_vec();
    absorb_ext(ch, SC_FINALS, &finals);
    let _: Vec<C> = challenges(ch, SC_SLOT_POINT, 3);
    Ok((CastBodyProof { rounds, finals }, rho))
}

// ---------------------------------------------------------------------------
// The k = 3 layer prover in stages (spec 1.5.5, 1.6.3-1.6.4, 1.7.2, 1.8.2-3).
// ---------------------------------------------------------------------------

/// The device twin of `harness::LayerP`: prologue at `begin`, each unit in
/// the caller's order, epilogue at `finish`.
pub(crate) struct LayerPDev<'a, C: ChallengeField> {
    eng: &'a mut Eng,
    st: &'a LayerStmt,
    ph: &'a mut Phase1,
    wits: &'a [CastWitness],
    rws: &'a [ReqWitness],
    ew: Option<&'a ExpWitness>,
    cheat: Cheat,
    reps: usize,
    dlimbs: Vec<Vec<Vec<ScrubBuf>>>,
    /// Device atoms of the casts the twin built (`None`: uploaded at `cast`).
    datoms: Vec<Option<Vec<ScrubBuf>>>,
    /// Device codes (u64 words) of the held casts, for the `Y` pushforwards.
    dcodes_held: Vec<Option<ScrubBuf>>,
    mu: Vec<C>,
    gam_r: Vec<C>,
    prologue: Vec<FtBatchProof<C>>,
    /// Version 4: 1 stacked batch per depth (`prologue` stays empty).
    stacks: Vec<StackProof<C>>,
    zeta_r: Vec<(usize, Vec<C>)>,
    claims: Vec<Option<CastClaim<C>>>,
    bodies: Vec<Option<CastBodyProof<C>>>,
    rhos: Vec<Vec<C>>,
    reqs: Vec<Option<CastBodyProof<C>>>,
    eheads: Vec<Option<ExpHeadProof<C>>>,
    erhos: Vec<Option<Vec<Vec<C>>>>,
    /// Test driver only: reduce pushed exp indices mod the table size.
    reduce_idx: bool,
    /// Version 4: the block limb columns `l0, l1, l2` (`2^n_b` words) of each
    /// form B1 instance; the other columns are rebuilt in its cast unit.
    b1: Vec<Option<[ScrubBuf; 3]>>,
    /// Reusable layer-lifetime exp sumcheck workspace (scrubbed/dropped before `finish`).
    exp_ws: Option<ExpFastWs>,
}

/// The `h` cells as signed words (two's complement) on the device.
fn b1_cells(eng: &Eng, w: &[B]) -> Res<DevBuf<u64>> {
    use rayon::prelude::*;
    let v: Vec<u64> = w.par_iter().map(|&x| zkml_reduction::fasr_next::field::lift_centred(x) as i64 as u64).collect();
    DevBuf::<u64>::upload_on(&v, Class::Secret, eng.stream()).named("B1 cells upload")
}

/// Limb column `limb` of form B1 instance `inst`.
fn b1_limb(b1: &[Option<[ScrubBuf; 3]>], inst: usize, limb: usize) -> Res<&ScrubBuf> {
    let c = chk_at(b1, inst, "b1")?.as_ref().named("B1 columns")?;
    chk_at(c, limb, "b1 limb")
}

fn b1_err(what: &str, e: b1d::B1Err) -> String {
    match e {
        b1d::B1Err::Refused(n) => format!("ak3 layer: {what}: refused: {n}"),
        e => format!("ak3 layer: {what}: {e:?}"),
    }
}

impl<'a, C: ChallengeField> LayerPDev<'a, C> {
    /// The test driver's form: pushed exp indices reduce mod the table size,
    /// as in the forger's reference (a production proof never does this).
    pub(crate) fn with_host_index_reduce(mut self) -> Self {
        self.reduce_idx = true;
        self
    }

    /// The prologue: `mu`, `gamma` and the range witness batches.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin<F: FsChain>(
        eng: &'a mut Eng,
        st: &'a LayerStmt,
        ph: &'a mut Phase1,
        wits: &'a [CastWitness],
        rws: &'a [ReqWitness],
        ew: Option<&'a ExpWitness>,
        cheat: Cheat,
        ch: &mut F,
    ) -> Res<Self> {
        deg3::<C>()?;
        // Prover forgeries this twin does not implement: refuse, never prove
        // honestly (exp_claim_add is applied by the caller, not here).
        if cheat.old_x7
            || cheat.x6_swap
            || cheat.exp_fit.is_some()
            || cheat.req_fit
            || cheat.exp_lie_root
            || cheat.c2p_val_shift.is_some()
            || cheat.seg_pad_zero
            || cheat.seg_row.is_some()
        {
            return Err("LayerPDev: old_x7, x6_swap, exp_fit, req_fit, exp_lie_root, c2p_val_shift, seg_pad_zero and seg_row are host-harness forgeries only".to_string());
        }
        eng.begin_batch().named("batch")?;
        let reps = 1;
        let rt = st.rt;
        let widths = st.widths();
        let r_b1 = crate::nvtx::range("ak3.begin.b1");
        let mut b1: Vec<Option<[ScrubBuf; 3]>> = Vec::new();
        for (i, inst) in st.casts.iter().enumerate() {
            let Some(bf) = inst.b1 else {
                b1.push(None);
                continue;
            };
            if rt != 24 {
                return Err("ak3 layer: form B1 needs RT = 24 (the limb trees are 24, 24 and 14 bits)".to_string());
            }
            let m = inst.mlph.as_ref().named("B1 mlp.h")?;
            let n_b = inst.n_b().named("B1 block variables")?;
            let key = (st.layer, inst.p.kind, inst.p.instance);
            if let Some(mut d) = crate::gpu1to1::witdev::take_b1(key) {
                if (d.cols.f, d.cols.f_lo) != (bf.f, bf.f_lo) {
                    return Err("ak3 layer: B1 frac range differs from the statement (F, F_lo)".to_string());
                }
                eprintln!("[WITDEV] b1 stash hit in begin (cell {i})");
                let mut stub = |_: ()| eng.zeroed(1).named("b1 stub");
                let l0 = std::mem::replace(&mut d.cols.l0, stub(())?);
                let l1 = std::mem::replace(&mut d.cols.l1, stub(())?);
                let l2 = std::mem::replace(&mut d.cols.l2, stub(())?);
                crate::gpu1to1::witdev::stash_b1(key, d);
                b1.push(Some([l0, l1, l2]));
                continue;
            }
            let wi = &wits.get(i).named("B1 witness")?.w;
            if wi.len() != 1usize << inst.n() {
                return Err("ak3 layer: B1 witness length".to_string());
            }
            let w = b1_cells(eng, wi)?;
            let c = b1d::b1_witness(eng, &w, m.n_c, n_b as u32).map_err(|e| b1_err("B1 witness", e))?;
            if (c.f, c.f_lo) != (bf.f, bf.f_lo) {
                return Err("ak3 layer: B1 frac range differs from the statement (F, F_lo)".to_string());
            }
            // `OH` and the other columns are freed here.
            b1.push(Some([c.l0, c.l1, c.l2]));
        }
        drop(r_b1);
        // Phase 1 built the limbs, requant legs and `M_R` of this layer on the
        // host already (same inputs, same math): upload them, rebuild nothing.
        let r_up = crate::nvtx::range("ak3.begin.upload");
        // Cast columns a device phase 1 already built (taken before the host views borrow `ph`).
        let mut held_dev: Vec<Option<crate::gpu1to1::p2dev::DevCast>> = (0..st.casts.len()).map(|_| None).collect();
        let mut held_flag = vec![false; st.casts.len()];
        let mut dcodes_held: Vec<Option<ScrubBuf>> = (0..st.casts.len()).map(|_| None).collect();
        let mut dev_mr: Option<(*const u64, usize)> = None;
        if let Some(dc) = ph.dev_holder().and_then(|h| h.as_any_mut().downcast_mut::<crate::gpu1to1::p2dev::DevCasts>()) {
            dev_mr = dc.mr_ptr();
            for i in 0..st.casts.len() {
                if dc.held.get(i).copied().unwrap_or(false) {
                    held_flag[i] = true;
                    held_dev[i] = dc.take_ak3(i);
                    if held_dev[i].is_none() {
                        return Err("ak3 layer: a device-held cast has no AK3 columns (a P2 holder at P4)".to_string());
                    }
                }
            }
        }
        let (dlimbs, drlegs, datoms) = {
            let hc = ph.host_cols();
            let mr_len = 1usize << (rt + 1);
            let mr_ok = hc.mr.len() == mr_len || dev_mr.is_some_and(|(_, l)| l == mr_len);
            if hc.limbs.len() != st.casts.len() || hc.req_legs.len() != st.reqs.len() || !mr_ok {
                return Err("ak3 layer: phase-1 columns do not match the statement".to_string());
            }
            let up = |v: &[B], want: usize| -> Res<ScrubBuf> {
                if v.len() != want {
                    return Err("ak3 layer: a phase-1 column is not 2^n words".to_string());
                }
                eng.upload_canon_ring(v).named("upload")
            };
            let mut dlimbs: Vec<Vec<Vec<ScrubBuf>>> = Vec::with_capacity(st.casts.len());
            let mut datoms: Vec<Option<Vec<ScrubBuf>>> = Vec::with_capacity(st.casts.len());
            let p2 = crate::gpu1to1::p2dev::on();
            for (i, (inst, legs)) in st.casts.iter().zip(hc.limbs).enumerate() {
                let ws = inst.legs(rt);
                if held_flag[i] {
                    let mut d = held_dev[i].take().ok_or("ak3 layer: a held cast was taken twice")?;
                    dcodes_held[i] = d.codes.take();
                    let n_at = if inst.sat() { 5 } else { 3 };
                    if d.atoms.len() != n_at
                        || d.limbs.len() != ws.len()
                        || d.limbs.iter().zip(&ws).any(|(l, w)| l.len() != w.len())
                    {
                        return Err("ak3 layer: the device columns do not match the legs".to_string());
                    }
                    dlimbs.push(d.limbs);
                    datoms.push(Some(d.atoms));
                    continue;
                }
                if legs.len() != ws.len() || legs.iter().zip(&ws).any(|(l, w)| l.len() != w.len()) {
                    return Err("ak3 layer: phase-1 limb columns do not match the legs".to_string());
                }
                let n = 1usize << inst.n();
                if wits[i].w.is_empty() && inst.b1.is_none() {
                    return Err(format!("ak3 layer: cast {i} has no host witness and no device columns (a skipped site that no twin took)"));
                }
                if p2 && inst.b1.is_none() {
                    if let Some(r) = crate::gpu1to1::p2dev::build_cast(&*eng, inst, &wits[i], st.stmt_version()) {
                        let d = r?;
                        let n_at = if inst.sat() { 5 } else { 3 };
                        if d.atoms.len() != n_at
                            || d.limbs.len() != ws.len()
                            || d.limbs.iter().zip(&ws).any(|(l, w)| l.len() != w.len())
                        {
                            return Err("ak3 layer: the twin's columns do not match the legs".to_string());
                        }
                        dlimbs.push(d.limbs);
                        datoms.push(Some(d.atoms));
                        continue;
                    }
                }
                datoms.push(None);
                dlimbs.push(legs.iter().map(|l| l.iter().map(|c| up(c, n)).collect::<Res<_>>()).collect::<Res<_>>()?);
            }
            let mut drlegs: Vec<Vec<ScrubBuf>> = Vec::with_capacity(st.reqs.len());
            for (h, (ri, legs)) in st.reqs.iter().zip(hc.req_legs).enumerate() {
                let n = 1usize << ri.n();
                if legs[0].is_empty() {
                    // REQDEV: the legs are on the device; device copies.
                    drlegs.push(crate::gpu1to1::req_dev::legs_to(eng, st.layer, h)?);
                    continue;
                }
                drlegs.push(legs.iter().map(|c| up(c, n)).collect::<Res<_>>()?);
            }
            if p2 {
                eprintln!("[P2GPU] AK3 begin: {} of {} casts from the device twin", datoms.iter().flatten().count(), st.casts.len());
            }
            (dlimbs, drlegs, datoms)
        };
        drop(r_up);
        let neg1 = of_c(-C::one());

        // ---- prologue (1.5.5)
        let _r_pro = crate::nvtx::range("ak3.prologue");
        let mu: Vec<C> = challenges(ch, RG_MU, reps);
        let gam_r: Vec<C> = challenges(ch, RG_GAMMA, reps);
        let tag = |b: u32| embed::<C>(b as i128);
        let mut prologue = Vec::new();
        let mut stacks: Vec<StackProof<C>> = Vec::new();
        let v4 = zkml_verifier::fasr_next::base_version(st.stmt_version()) == STMT_V4;
        let mut zeta_r: Vec<(usize, Vec<C>)> = Vec::new();
        for (d, trees) in st.prologue_trees(reps) {
            let (nt, n) = (trees.len(), 1usize << d);
            let mut fill = |t: usize, pp: *mut u64, qp: *mut u64| {
                let (b, col, rep) = match trees[t] {
                    Tree::RangeWit { inst, leg, limb, rep } => {
                        (st.casts[inst].legs(rt)[leg][limb], &dlimbs[inst][leg][limb], rep)
                    }
                    Tree::ReqWit { head, leg, rep } => (st.req_widths(head)[leg], &drlegs[head][leg], rep),
                    Tree::B1Limb { inst, limb, rep } => (b1r::LIMB_W[limb], b1_limb(&b1, inst, limb)?, rep),
                    _ => return Err("ak3 layer: prologue trees are range witness trees".to_string()),
                };
                let a = of_c(gam_r[rep] - mu[rep] * tag(b));
                eng.affine_into(ONE, ZERO, None, ZERO, None, n, pp).named("p")?;
                eng.affine_into(a, neg1, Some(col), ZERO, None, n, qp).named("q")
            };
            if v4 && cheat.lie_range_root && prologue.is_empty() {
                return Err("E1B3_V4_NO_FT_FORGER: a range root lie has no stacked form".to_string());
            }
            let lie = (cheat.lie_range_root && prologue.is_empty()).then(|| -> Res<_> {
                let hc = ph.host_cols();
                let tab = range::table_entries(rt, &widths);
                let dev_mr_host: Option<zkml_reduction::wipe::SecretVec<u64>> = if hc.mr.len() >= tab.len() {
                    None
                } else if let Some((ptr, len)) = dev_mr {
                    if len < tab.len() {
                        return Err(format!("ak3 layer: lie_range_root: device M_R length {len} < {}", tab.len()));
                    }
                    let copy = eng.copy_dev(ptr, len).named("lie_range_root mr copy")?;
                    let v = copy.download_on(eng.stream()).named("lie_range_root mr download")?;
                    Some(zkml_reduction::wipe::SecretVec::new(v))
                } else {
                    return Err(format!("ak3 layer: lie_range_root: host M_R length {} < {}", hc.mr.len(), tab.len()));
                };
                let mr_slice: &[u64] = match &dev_mr_host {
                    Some(v) => &v[..],
                    None => hc.mr,
                };
                let mut tsum = C::zero();
                for (j, &(v, b)) in tab.iter().enumerate() {
                    let q = gam_r[0] - (C::from_base(B::from(v)) + mu[0] * tag(b));
                    tsum += C::from_base(B::from(mr_slice[j])) * q.inverse().named("q != 0")?;
                }
                let mut others = C::zero();
                for tr in trees.iter().skip(1) {
                    let (b, hcol, dcol) = match *tr {
                        Tree::RangeWit { inst, leg, limb, rep: 0 } => {
                            let c_inst = chk_at(st.casts.as_slice(), inst, "lie cast")?;
                            let legs = c_inst.legs(rt);
                            let bw = *chk_at(chk_at(legs.as_slice(), leg, "lie leg")?.as_slice(), limb, "lie limb")?;
                            let h: &[B] = hc
                                .limbs
                                .get(inst)
                                .and_then(|v| v.get(leg))
                                .and_then(|v| v.get(limb))
                                .map_or(&[], Vec::as_slice);
                            let d = chk_at(chk_at(chk_at(dlimbs.as_slice(), inst, "lie dlimbs")?, leg, "lie dlimbs leg")?, limb, "lie dlimbs limb")?;
                            (bw, h, d)
                        }
                        Tree::ReqWit { head, leg, rep: 0 } => {
                            let bw = *chk_at(st.req_widths(head).as_slice(), leg, "lie req width")?;
                            let h: &[B] = hc.req_legs.get(head).and_then(|v| v.get(leg)).map_or(&[], Vec::as_slice);
                            let d = chk_at(chk_at(drlegs.as_slice(), head, "lie drlegs")?, leg, "lie drlegs leg")?;
                            (bw, h, d)
                        }
                        _ => continue,
                    };
                    if !hcol.is_empty() {
                        for &v in hcol {
                            let q = gam_r[0] - (C::from_base(v) + mu[0] * tag(b));
                            others += q.inverse().named("q != 0")?;
                        }
                    } else {
                        let dv = zkml_reduction::wipe::SecretVec::new(
                            dcol.download_on(eng.stream()).named("lie_range_root col download")?,
                        );
                        for &w in dv.iter() {
                            let q = gam_r[0] - (C::from_base(B::from(w)) + mu[0] * tag(b));
                            others += q.inverse().named("q != 0")?;
                        }
                    }
                }
                Ok((0, [tsum - others, C::one()]))
            });
            let lie = lie.transpose()?;
            // E1 streamed FT (only when on): the same trees as `fill`, as
            // virtual leaf sources.
            let e1_on = crate::gpu1to1::e1_ft::mode()? != 0;
            let (pr, z) = if !e1_on && !v4 {
                dev_ft_by(eng, nt, d, &mut fill, lie, ch)?
            } else {
                let leaves: Vec<crate::gpu1to1::e1_ft::Leaf> = trees
                    .iter()
                    .map(|tr| {
                        let (b, col, rep) = match *tr {
                            Tree::RangeWit { inst, leg, limb, rep } => {
                                let legs = chk_at(st.casts.as_slice(), inst, "cast")?.legs(rt);
                                let b = *chk_at(legs.as_slice(), leg, "cast leg")?
                                    .get(limb)
                                    .ok_or("e1 ft: cast limb index out of range")?;
                                let col = chk_at(chk_at(chk_at(dlimbs.as_slice(), inst, "dlimbs")?, leg, "dlimbs leg")?, limb, "dlimbs limb")?;
                                (b, col, rep)
                            }
                            Tree::ReqWit { head, leg, rep } => (
                                *chk_at(&st.req_widths(head), leg, "req width")?,
                                chk_at(chk_at(drlegs.as_slice(), head, "drlegs")?, leg, "drlegs leg")?,
                                rep,
                            ),
                            Tree::B1Limb { inst, limb, rep } => {
                                (*chk_at(&b1r::LIMB_W, limb, "b1 limb width")?, b1_limb(&b1, inst, limb)?, rep)
                            }
                            _ => return Err("e1 ft: a prologue tree is not a range witness tree".to_string()),
                        };
                        let (g, m) = (*chk_at(gam_r.as_slice(), rep, "gam_r")?, *chk_at(mu.as_slice(), rep, "mu")?);
                        Ok(crate::gpu1to1::e1_ft::Leaf::R { c: of_c(g - m * tag(b)), col: col.ptr() })
                    })
                    .collect::<Res<_>>()?;
                if v4 {
                    let (sp, zn) = crate::gpu1to1::e1_ft::dev_ft_e1_stacked(eng, nt, d, &leaves, None, ch)?;
                    stacks.push(crate::gpu1to1::e1_ft::stack_proof(sp)?);
                    zeta_r.push((d, crate::gpu1to1::e1_ft::leaf_zeta(zn, d)?));
                    continue;
                }
                crate::gpu1to1::e1_ft::dev_ft_e1(eng, nt, d, &leaves, &mut fill, lie, ch)?
            };
            zeta_r.push((d, z));
            prologue.push(pr);
        }
        #[cfg(feature = "field_k3")]
        crate::gpu1to1::ak3_mem::report("prologue done");
        let (nc, nh) = (st.casts.len(), st.exp.as_ref().map_or(0, |e| e.heads()));
        Ok(LayerPDev {
            eng,
            st,
            ph,
            wits,
            rws,
            ew,
            cheat,
            reps,
            dlimbs,
            datoms,
            dcodes_held,
            mu,
            gam_r,
            prologue,
            stacks,
            zeta_r,
            claims: vec![None; nc],
            bodies: vec![None; nc],
            rhos: vec![Vec::new(); nc],
            reqs: vec![None; st.reqs.len()],
            eheads: vec![None; nh],
            erhos: vec![None; nh],
            reduce_idx: false,
            b1,
            exp_ws: None,
        })
    }

    fn zeta_of(&self, n: usize) -> Res<Vec<C>> {
        Ok(self.zeta_r.iter().find(|z| z.0 == n).named("zeta")?.1.clone())
    }

    /// Cast `i` on its incoming claim (1.6.4 C0-C5); returns the C6 claim.
    pub(crate) fn cast<F: FsChain>(&mut self, i: usize, cl: &CastClaim<C>, ch: &mut F) -> Res<EvalClaim<C>> {
        if self.st.casts[i].b1.is_some() {
            return self.cast_b1(i, cl, ch);
        }
        let (st, rt) = (self.st, self.st.rt);
        let zeta = self.zeta_of(st.casts[i].n())?;
        let eng = &*self.eng;
        let inst = &st.casts[i];
        ch.absorb(CAST_PARAMS, &inst.p.to_bytes());
        let mut cb = ext_bytes(&cl.r_out);
        cb.extend_from_slice(&ext_bytes(&[cl.y]));
        ch.absorb(CAST_CLAIM, &cb);
        let legs = inst.legs(rt);
        let n_trees: usize = legs.iter().map(|l| l.len()).sum();
        let delta: Vec<C> = challenges(ch, CAST_BATCH, n_trees);
        let sat = inst.sat();
        let n = 1usize << inst.n();
        let n_atoms = if sat { 5 } else { 3 };
        let committed: usize = legs.iter().map(|l| l.len() - 1).sum();
        let r_load = crate::nvtx::range("ak3.cast.load");
        let mut sc = Sc::new(eng, 1 + n_atoms + committed, n).named("sc")?;
        let zr: Vec<E3> = zeta.iter().map(|&c| of_c(c)).collect();
        let s0 = sc.slot(0);
        eng.eq_into(&zr, s0).named("eq")?;
        if let Some(da) = self.datoms[i].take() {
            if da.len() != n_atoms {
                return Err("ak3 layer: the twin's atoms do not match the cast".to_string());
            }
            for (k, a) in da.iter().enumerate() {
                let s = sc.slot(1 + k);
                eng.lift_into(a, n, s).named("lift")?;
            }
        } else {
            let hc = self.ph.host_cols();
            let mut abuf: Vec<u64> = vec![0u64; n];
            let mut asg = WipeGuard::new(&mut abuf);
            for k in 0..n_atoms {
                if hc.atoms[i][k].len() != n {
                    return Err("ak3 layer: a phase-1 atom column is not 2^n words".to_string());
                }
                let d = eng.upload(asg.canon_from(&hc.atoms[i][k])?).named("upload")?;
                let s = sc.slot(1 + k);
                eng.lift_into(&d, n, s).named("lift")?;
            }
        }
        let mut slot = 1 + n_atoms;
        let mut ell: Vec<Poly<C>> = Vec::new();
        let (w, l, h) = (Poly::<C>::v(1), Poly::v(2), Poly::v(3));
        let g = if sat {
            let (sp, sn) = (Poly::v(4), Poly::v(5));
            let t = Poly::k(C::one()).sub(&sp).sub(&sn);
            vec![t.mul(&w.sub(&l)), t.mul(&h.sub(&w)), sp.mul(&w.sub(&l)).add(&sn.mul(&h.sub(&w)))]
        } else {
            vec![w.sub(&l), h.sub(&w)]
        };
        for (li, ws) in legs.iter().enumerate() {
            let k = ws.len();
            let mut acc = Poly::k(C::zero());
            let mut sc_pow = C::one();
            let two_rt = C::from_base(B::from(2u64).pow_u64(u64::from(rt)));
            for lim in 0..k - 1 {
                let s = sc.slot(slot);
                eng.lift_into(&self.dlimbs[i][li][lim], n, s).named("lift limb")?;
                ell.push(Poly::v(slot));
                acc = acc.add(&Poly::v(slot).scale(sc_pow));
                sc_pow *= two_rt;
                slot += 1;
            }
            ell.push(g[li].sub(&acc).scale(C::from_base(inv_pow2(rt * (k as u32 - 1))?)));
        }
        if ell.len() != n_trees {
            return Err(format!("ak3 layer: cast {i} has {} legs for {n_trees} trees", ell.len()));
        }
        drop(r_load);
        let mut f = Poly::k(C::zero());
        for (t, e) in ell.iter().enumerate() {
            f = f.add(&e.scale(delta[t]));
        }
        let f = Poly::<C>::v(0).mul(&f);
        let degree = if sat { 3 } else { 2 };
        let (rounds, rho, fin) = dev_rounds(eng, sc, &f, degree, ch)?;
        let finals = fin[1..].to_vec();
        absorb_ext(ch, SC_FINALS, &finals);
        let slots = inst.stack_slots(rt);
        if slots > 0 {
            let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(slots));
        }
        let c6 = EvalClaim { point: rho.clone(), value: finals[0] };
        self.claims[i] = Some(cl.clone());
        self.bodies[i] = Some(CastBodyProof { rounds, finals });
        self.rhos[i] = rho;
        Ok(c6)
    }

    /// Form B1 `mlp.h` (spec 11.3 (e)): the cast terms and the 11 B1 terms in
    /// 1 DS (`mlph_ds`, folded form), in the order of the host `cast_b1`.
    fn cast_b1<F: FsChain>(&mut self, i: usize, cl: &CastClaim<C>, ch: &mut F) -> Res<EvalClaim<C>> {
        let (st, rt) = (self.st, self.st.rt);
        let inst = &st.casts[i];
        let bf = inst.b1.named("B1 form")?;
        let zeta = self.zeta_of(inst.n())?;
        ch.absorb(CAST_PARAMS, &inst.p.to_bytes());
        let mut cb = ext_bytes(&cl.r_out);
        cb.extend_from_slice(&ext_bytes(&[cl.y]));
        ch.absorb(CAST_CLAIM, &cb);
        let n_trees: usize = inst.legs(rt).iter().map(|l| l.len()).sum();
        let delta: Vec<C> = challenges(ch, CAST_BATCH, n_trees);
        let lam: [C; 11] = b1r::squeeze_lambdas::<C, F>(ch);
        let eng = &*self.eng;
        let blk = self.b1[i].take().named("B1 columns")?;
        let r_load = crate::nvtx::range("ak3.cast.b1.legs");
        let k = (bf.f as usize + 6).div_ceil(24);
        let limbs = self.dlimbs.get(i).named("B1 limbs")?;
        if limbs.len() != 2 || limbs.iter().any(|l| l.len() != k) || n_trees != 2 * k {
            return Err(format!("ak3 layer: B1 cast {i}: {k} limbs per leg expected"));
        }
        // The committed limb columns are the DS cast limbs: no second copy.
        let ext: Vec<*const u64> = limbs.iter().flatten().map(|b| b.ptr()).collect();
        let key = (self.st.layer, inst.p.kind, inst.p.instance);
        let (legs, cols) = if let Some(d) = crate::gpu1to1::witdev::take_b1(key) {
            eprintln!("[WITDEV] b1 stash hit in cast_b1 (cell {i})");
            // Made once at the witness: the block limbs are the prologue's own buffers.
            let crate::gpu1to1::witdev::DevB1 { cells, mut cols, .. } = d;
            let mut blk = blk;
            std::mem::swap(&mut cols.l2, &mut blk[2]);
            std::mem::swap(&mut cols.l1, &mut blk[1]);
            std::mem::swap(&mut cols.l0, &mut blk[0]);
            drop(blk);
            let legs = b1d::cast_legs_ext(eng, &cells, &cols, &ext).map_err(|e| b1_err("B1 cast legs", e))?;
            (legs, cols)
        } else {
            let w = b1_cells(eng, &self.wits[i].w)?;
            let n_b = inst.n_b().named("B1 block variables")?;
            let m = inst.mlph.as_ref().named("B1 mlp.h")?;
            let cols = b1d::b1_witness(eng, &w, m.n_c, n_b as u32).map_err(|e| b1_err("B1 witness", e))?;
            // The committed block limbs are the ones the prologue range-checked.
            for (a, b) in [(&cols.l0, &blk[0]), (&cols.l1, &blk[1]), (&cols.l2, &blk[2])] {
                if a.download_on(eng.stream()).named("B1 limb")? != b.download_on(eng.stream()).named("B1 limb")? {
                    return Err("ak3 layer: B1 block limbs changed between the prologue and the cast unit".to_string());
                }
            }
            drop(blk);
            let legs = b1d::cast_legs_ext(eng, &w, &cols, &ext).map_err(|e| b1_err("B1 cast legs", e))?;
            drop(w);
            (legs, cols)
        };
        drop(r_load);
        let _r = crate::nvtx::range("ak3.cast.b1.ds");
        let zeta_e: Vec<E3> = zeta.iter().map(|&c| of_c(c)).collect();
        let delta_e: Vec<E3> = delta.iter().map(|&c| of_c(c)).collect();
        let lam_e: [E3; 11] = std::array::from_fn(|t| of_c(lam[t]));
        let inp = b1d::DsIn {
            zeta: &zeta_e,
            delta: &delta_e,
            lambda: &lam_e,
            f: bf.f,
            f_lo: bf.f_lo,
            wf: &legs.wf,
            cast: Some(&legs),
            bump: None,
        };
        let (mut rounds, mut point): (Vec<Vec<C>>, Vec<C>) = (Vec::new(), Vec::new());
        let mut bad: Option<String> = None;
        let out = b1d::mlph_ds(eng, &cols, &inp, &mut |_, s4: &[E3; 4]| {
            // Round form (b): s(0), s(2), s(3).
            match [s4[0], s4[2], s4[3]].into_iter().map(to_c::<C>).collect::<Res<Vec<C>>>() {
                Ok(s) => {
                    absorb_ext(ch, SC_ROUND, &s);
                    let r = C::challenge(ch, SC_CH);
                    rounds.push(s);
                    point.push(r);
                    of_c(r)
                }
                Err(e) => {
                    bad = Some(e);
                    ZERO
                }
            }
        })
        .map_err(|e| b1_err("B1 DS", e))?;
        if let Some(e) = bad {
            return Err(e);
        }
        drop(legs);
        drop(cols);
        // The cast limbs are not read again.
        self.dlimbs[i] = Vec::new();
        let finals: Vec<C> = out.finals.into_iter().map(to_c).collect::<Res<_>>()?;
        absorb_ext(ch, SC_FINALS, &finals);
        let nl = inst.committed_limbs(rt);
        for slots in [nl + 1, 5, 3, 3] {
            let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(slots));
        }
        let c6 = EvalClaim { point: point.clone(), value: *finals.get(1).named("B1 finals")? };
        self.claims[i] = Some(cl.clone());
        self.bodies[i] = Some(CastBodyProof { rounds, finals });
        self.rhos[i] = point;
        Ok(c6)
    }

    /// Requant head `h` on its incoming claim; returns the Q5 claim.
    pub(crate) fn req<F: FsChain>(&mut self, h: usize, cl: &CastClaim<C>, ch: &mut F) -> Res<EvalClaim<C>> {
        let st = self.st;
        let mut p = st.reqs[h].p;
        if let Some(qb) = self.cheat.req_params_qb {
            p.qb = qb;
        }
        let zr = self.zeta_of(st.reqs[h].n())?;
        let (bp, rho) = dev_req_body(self.eng, st, h, &p.to_bytes(), &self.rws[h], cl, &zr, ch)?;
        let ri = &st.reqs[h];
        let scale = rq::pow2::<C>(ri.p.num_frac as i64 - ri.p.out_frac as i64);
        let q5 = EvalClaim { point: rho, value: bp.finals[5] * scale };
        self.reqs[h] = Some(bp);
        Ok(q5)
    }

    /// Exp head `h` on its dense claim; `after` proves each block's binder.
    pub(crate) fn exp_head<F: FsChain>(
        &mut self,
        h: usize,
        cl: &CastClaim<C>,
        ch: &mut F,
        after: &mut dyn FnMut(usize, &EvalClaim<C>, &mut dyn FsChain),
    ) -> Res<()> {
        let (ex, ew) = (self.st.exp.as_ref().named("exp")?, self.ew.named("exp witness")?);
        let (hp, rh) = dev_exp_head_with_ws(
            self.eng,
            ex,
            self.st.layer as u32,
            h,
            &ew.heads[h],
            cl,
            self.cheat,
            ch,
            after,
            &mut self.exp_ws,
        )?;
        self.eheads[h] = Some(hp);
        self.erhos[h] = Some(rh);
        Ok(())
    }

    /// The epilogue (1.8.3), after every unit ran once.
    /// The epilogue and the proof; refuses (named error) on a nonzero device
    /// error word (`E_INDEX`, `E_SCRUB`, ...) or a failed scrub at proof end.
    pub(crate) fn finish<F: FsChain>(self, ch: &mut F) -> Res<LayerProof<C>> {
        let (proof, err, eng) = self.finish_err(ch)?;
        let end = eng.scrub_scratch();
        if err != 0 {
            return Err(format!("ak3 device refusal word {err:#x} (E_NONCANON 1, E_INDEX 2, E_SCRUB 4)"));
        }
        end.map_err(|e| format!("ak3 proof end refused: {e:?}"))?;
        Ok(proof)
    }

    /// As [`Self::finish`]: the proof, the batch error word (not asserted)
    /// and the engine (its scratch not scrubbed yet).
    pub(crate) fn finish_err<F: FsChain>(self, ch: &mut F) -> Res<(LayerProof<C>, u32, &'a mut Eng)> {
        let LayerPDev {
            eng,
            st,
            ph,
            wits,
            rws: _,
            ew,
            cheat,
            reps,
            dlimbs,
            datoms: _,
            mut dcodes_held,
            mu,
            gam_r,
            prologue,
            stacks,
            zeta_r: _,
            claims,
            bodies,
            rhos,
            reqs,
            eheads,
            erhos,
            reduce_idx,
            b1: _,
            exp_ws,
        } = self;
        // Release and scrub exp sumcheck workspace before epilogue/C2' (C4-MEM headroom).
        drop(exp_ws);
        for inst in st.casts.iter() {
            if inst.b1.is_some() {
                crate::gpu1to1::witdev::forget_b1((st.layer, inst.p.kind, inst.p.instance));
            }
        }
        let eng_mut = eng;
        let r = (|| -> Res<(LayerProof<C>, u32)> {
            let eng = &*eng_mut;
            let claims: Vec<CastClaim<C>> =
                claims.into_iter().map(|c| c.named("every cast unit ran")).collect::<Res<_>>()?;
            let bodies: Vec<CastBodyProof<C>> = bodies.into_iter().map(|b| b.named("cast body")).collect::<Res<_>>()?;
            let reqs: Vec<CastBodyProof<C>> =
                reqs.into_iter().map(|r| r.named("every requant unit ran")).collect::<Res<_>>()?;
            let eheads: Vec<ExpHeadProof<C>> =
                eheads.into_iter().map(|e| e.named("every exp unit ran")).collect::<Res<_>>()?;
            let erhos: Vec<Vec<Vec<C>>> = erhos.into_iter().map(|e| e.named("exp rhos")).collect::<Res<_>>()?;
            let nc = st.casts.len();
            let rt = st.rt;
            let widths = st.widths();
            let up = |v: &[u64]| eng.upload_staged(v).named("upload");
            let up_mr = |v: &[u64], want: usize| -> Res<ScrubBuf> {
                check_mr_len(v.len(), want)?;
                up(v)
            };
            let neg1 = of_c(-C::one());
            let fams = st.families();
            let r_y = crate::nvtx::range("ak3.fin.y");
            // Held casts keep their codes on the device; the host widening runs only for the others.
            let dcodes: Vec<_> = wits
                .iter()
                .enumerate()
                .map(|(i, w)| match dcodes_held.get_mut(i).and_then(Option::take) {
                    Some(b) => Ok(b),
                    None if w.codes.is_empty() => Err("ak3 layer: a cast with no host codes and no device codes".to_string()),
                    None => up(&w.codes.iter().map(|&c| c as u64).collect::<Vec<_>>()),
                })
                .collect::<Res<_>>()?;
            let e1s: Vec<Tab> = (0..nc)
                .map(|i| eng.eq(&rhos[i].iter().map(|&c| of_c(c)).collect::<Vec<_>>()).named("e1"))
                .collect::<Res<_>>()?;
            let e2s: Vec<Tab> = (0..nc)
                .map(|i| eng.eq(&claims[i].r_out.iter().map(|&c| of_c(c)).collect::<Vec<_>>()).named("e2"))
                .collect::<Res<_>>()?;
            let ys: Vec<(Tab, Tab)> = (0..nc)
                .map(|i| {
                    let m = 1usize << st.casts[i].table.code_bits();
                    Ok((eng.push(&e1s[i], &dcodes[i], m).named("Y1")?, eng.push(&e2s[i], &dcodes[i], m).named("Y2")?))
                })
                .collect::<Res<_>>()?;
            let use_y_dev = st.c2p
                && !fams.is_empty()
                && ph.oracle.forge.is_none()
                && crate::gpu1to1::p2c_b1::y_dev_hook_active();
            let yh: Vec<(Vec<E3>, Vec<E3>)> = if use_y_dev {
                Vec::new()
            } else {
                let r_dl = crate::nvtx::range("ak3.fin.y.dl");
                let v = ys
                    .iter()
                    .map(|(a, b)| Ok((eng.download(a).named("Y1")?, eng.download(b).named("Y2")?)))
                    .collect::<Res<_>>()?;
                drop(r_dl);
                v
            };
            drop(r_y);
            let y_cols = |ty: u8| -> Vec<Vec<B>> {
                let mut out = Vec::new();
                for &i in &st.family(ty) {
                    for y in [&yh[i].0, &yh[i].1] {
                        for k in 0..3 {
                            out.push(y.iter().map(|v| B::from(v[k])).collect());
                        }
                    }
                }
                out
            };
            // Every Y coordinate slot of a type: (instance, which, coordinate).
            let y_slots = |ty: u8| -> Vec<(usize, usize, usize)> {
                st.family(ty).into_iter().flat_map(|i| (0..2).flat_map(move |q| (0..3).map(move |k| (i, q, k)))).collect()
            };
            if cheat.exp_order == ExpOrder::IndexRootLate {
                for (id, r) in ph.roots.iter().filter(|x| ph.exp_ids.contains(&x.0)) {
                    hz::absorb_root(*id, r, ch);
                }
            }
            let mut xe = st
                .exp
                .as_ref()
                .map(|ex| -> Res<_> {
                    let _r = crate::nvtx::range("ak3.fin.x0");
                    let (x0_rounds, x0_final) = dev_smax(eng, ex, ew.named("exp witness")?, st.layer as u32, &erhos, ch)?;
                    Ok(DevExpEpi::new(x0_rounds, x0_final))
                })
                .transpose()?;
            let mut y_roots = Vec::new();
            if st.c2p && !fams.is_empty() {
                let _r = crate::nvtx::range("ak3.fin.ycommit");
                // X1 under C2': every family in 1 commitment (oracle 2).
                let r = if use_y_dev {
                    let mut tabs: Vec<(CommitId, &Tab, u32)> = Vec::new();
                    for &ty in &fams {
                        let cb = code_bits_of(ty) as u32;
                        for &i in &st.family(ty) {
                            tabs.push((CommitId::Y(ty), &ys[i].0, cb));
                            tabs.push((CommitId::Y(ty), &ys[i].1, cb));
                        }
                    }
                    crate::gpu1to1::p2c_b1::call_y_dev_hook(C2P_CAST_Y, eng, &tabs)?
                } else {
                    let cols: Vec<(u8, Vec<Vec<B>>)> = fams.iter().map(|&ty| (ty, y_cols(ty))).collect();
                    let parts: Vec<hz::C2pPart<'_>> =
                        cols.iter().map(|(ty, c)| (CommitId::Y(*ty), &c[..], code_bits_of(*ty))).collect();
                    ph.oracle.commit_multi(&parts)
                };
                ch.absorb(LS_ROOT, &r);
                y_roots = vec![r; fams.len()];
            }
            for &ty in fams.iter().filter(|_| !st.c2p) {
                let _r = crate::nvtx::range("ak3.fin.ycommit");
                let r = ph.oracle.commit(CommitId::Y(ty), &y_cols(ty), code_bits_of(ty));
                ch.absorb(LS_ROOT, &r);
                y_roots.push(r);
            }
            let nbt = st.exp.as_ref().map_or(0, |e| e.nb());
            let beta: Vec<C> = challenges(ch, LS_BATCH, 2 * nc + 2 * nbt);
            let late = cheat.exp_order == ExpOrder::GammaBeforeY;
            if let Some(x) = xe.as_mut() {
                let (ex, ew) = (st.exp.as_ref().named("exp")?, ew.named("exp witness")?);
                x.commit_ys(eng, ex, ew, st.layer as u32, &erhos, &beta[2 * nc..], cheat, st.c2p, reduce_idx, &mut ph.oracle)?;
                if !late {
                    x.absorb_roots(ch);
                }
            }
            let gam_ls: Vec<C> = challenges(ch, LS_GAMMA, reps);
            if let (true, Some(x)) = (late, xe.as_ref()) {
                x.absorb_roots(ch);
            }
            let r_epi = crate::nvtx::range("ak3.fin.epi");
            #[cfg(test)]
            let drop_dev_mr = EPI_DROP_DEV_MR.with(|c| c.get());
            #[cfg(not(test))]
            let drop_dev_mr = false;
            let dev_mr: Option<(*const u64, usize)> = if drop_dev_mr {
                None
            } else {
                ph.dev_holder()
                    .and_then(|h| h.as_any_mut().downcast_mut::<crate::gpu1to1::p2dev::DevCasts>())
                    .and_then(|dc| dc.mr_ptr())
            };
            let mr = ph.host_cols().mr;
            let tab_entries = LazyRangeTab::new(rt, &widths);
            let mut epilogue = Vec::new();
            let mut stacks = stacks;
            let v4 = zkml_verifier::fasr_next::base_version(st.stmt_version()) == STMT_V4;
            let mut y_vals_zeta: Vec<Vec<C>> = vec![Vec::new(); fams.len()];
            for (d, trees) in st.epilogue_trees(reps) {
                let (nt, n) = (trees.len(), 1usize << d);
                // The range tables are the same for every rep: 1 upload per depth.
                let mut range_up: Option<(Option<ScrubBuf>, ScrubBuf, ScrubBuf)> = None;
                let mut fill = |t: usize, pp: *mut u64, qp: *mut u64| {
                    match trees[t] {
                        Tree::CodeWit { inst, rep } => {
                            let parts = [(e1s[inst].ptr(), of_c(beta[2 * inst])), (e2s[inst].ptr(), of_c(beta[2 * inst + 1]))];
                            eng.lincomb_into(&parts, n, pp).named("p")?;
                            eng.affine_into(of_c(gam_ls[rep]), neg1, Some(&dcodes[inst]), ZERO, None, n, qp).named("q")
                        }
                        Tree::YTab { ty, rep } => {
                            let parts: Vec<(*const u64, E3)> = st
                                .family(ty)
                                .into_iter()
                                .flat_map(|i| [(ys[i].0.ptr(), of_c(beta[2 * i])), (ys[i].1.ptr(), of_c(beta[2 * i + 1]))])
                                .collect();
                            eng.lincomb_into(&parts, n, pp).named("p")?;
                            eng.affine_into(of_c(gam_ls[rep]), neg1, None, ZERO, None, n, qp).named("q")
                        }
                        Tree::RangeTab { rep } => {
                            if range_up.is_none() {
                                let te = tab_entries.get();
                                let dm = if dev_mr.is_some_and(|(_, l)| l == n) { None } else { Some(up_mr(mr, n)?) };
                                range_up = Some((
                                    dm,
                                    up(&te.iter().map(|e| e.0).collect::<Vec<_>>())?,
                                    up(&te.iter().map(|e| u64::from(e.1)).collect::<Vec<_>>())?,
                                ));
                            }
                            let (dm, tv, tb) = range_up.as_ref().ok_or("range tables missing")?;
                            match (dev_mr.filter(|&(_, l)| l == n), dm) {
                                (Some((p, _)), _) => eng.lift_ptr_into(p, n, pp).named("p")?,
                                (None, Some(b)) => eng.lift_into(b, n, pp).named("p")?,
                                (None, None) => return Err("range table m missing".to_string()),
                            }
                            let s2 = of_c(-mu[rep]);
                            eng.affine_into(of_c(gam_r[rep]), neg1, Some(tv), s2, Some(tb), n, qp).named("q")
                        }
                        Tree::ExpWit { head, block, hi, rep } => {
                            let x = xe.as_ref().named("exp epilogue")?;
                            x.wit_tree_into(eng, head, block, hi, gam_ls[rep], n, pp, qp)
                        }
                        Tree::ExpTab { hi, rep } => {
                            let x = xe.as_ref().named("exp epilogue")?;
                            x.tab_tree_into(eng, hi, gam_ls[rep], n, pp, qp)
                        }
                        _ => Err("ak3 layer: unexpected epilogue tree".to_string()),
                    }
                };
                // E1 streamed FT (only when on): the same trees as `fill`, as virtual
                // leaf sources (YTab p and the range multiplicities materialized once).
                let r_ft = crate::nvtx::range("ak3.fin.epi.ft");
                let (pr, z) = if crate::gpu1to1::e1_ft::mode()? == 0 && !v4 {
                    let (p, z) = dev_ft_by(eng, nt, d, &mut fill, None, ch)?;
                    (Some(p), z)
                } else {
                    use crate::gpu1to1::e1_ft::{Leaf, dev_ft_e1, fallback_line, fit_point};
                    let need_rt = trees.iter().any(|t| matches!(t, Tree::RangeTab { .. }));
                    let dm_e1 = if need_rt && !dev_mr.is_some_and(|(_, l)| l == n) { Some(up_mr(mr, n)?) } else { None };
                    let dm_e1_ptr: Option<*const u64> = if need_rt {
                        dev_mr.filter(|&(_, l)| l == n).map(|(p, _)| p).or_else(|| dm_e1.as_ref().map(|b| b.ptr()))
                    } else {
                        None
                    };
                    let mut keep_t: Vec<Tab> = Vec::new();
                    for tr in trees.iter() {
                        if let Tree::YTab { ty, .. } = *tr {
                            let parts: Vec<(*const u64, E3)> = st
                                .family(ty)
                                .into_iter()
                                .map(|i| -> Res<_> {
                                    let y = chk_at(ys.as_slice(), i, "ys")?;
                                    let (b0, b1) = (*chk_at(beta.as_slice(), 2 * i, "beta")?, *chk_at(beta.as_slice(), 2 * i + 1, "beta")?);
                                    Ok([(y.0.ptr(), of_c(b0)), (y.1.ptr(), of_c(b1))])
                                })
                                .collect::<Res<Vec<_>>>()?
                                .into_iter()
                                .flatten()
                                .collect();
                            let mut t = eng.tab_uninit(n).named("e1 Y p")?;
                            let o = t.buf.ptr_mut();
                            eng.lincomb_into(&parts, n, o).named("e1 Y p")?;
                            keep_t.push(t);
                        }
                    }
                    let leaves: Result<Vec<Leaf>, LeafErr> = {
                        let mut yk = keep_t.iter();
                        trees
                            .iter()
                            .map(|tr| match *tr {
                                Tree::CodeWit { inst, rep } => Ok(Leaf::W {
                                    gamma: of_c(*chk_at(gam_ls.as_slice(), rep, "gam_ls")?),
                                    col: chk_at(dcodes.as_slice(), inst, "dcodes")?.ptr(),
                                    pts: vec![
                                        fit_point(*chk_at(beta.as_slice(), 2 * inst, "beta")?, chk_at(rhos.as_slice(), inst, "rhos")?, d)
                                            .ok_or("codewit_point_1_short")?,
                                        fit_point(
                                            *chk_at(beta.as_slice(), 2 * inst + 1, "beta")?,
                                            &chk_at(claims.as_slice(), inst, "claims")?.r_out,
                                            d,
                                        )
                                        .ok_or("codewit_point_2_short")?,
                                    ],
                                }),
                                Tree::YTab { rep, .. } => Ok(Leaf::Y {
                                    gamma: of_c(*chk_at(gam_ls.as_slice(), rep, "gam_ls")?),
                                    p: yk.next().ok_or("ytab_table_missing")?.ptr(),
                                }),
                                Tree::RangeTab { rep } => Ok(Leaf::T {
                                    gamma: of_c(*chk_at(gam_r.as_slice(), rep, "gam_r")?),
                                    mu: of_c(*chk_at(mu.as_slice(), rep, "mu")?),
                                    m: dm_e1_ptr.ok_or("rangetab_m_missing")?,
                                    rt,
                                    widths: widths.clone(),
                                }),
                                Tree::ExpWit { head, block, hi, rep } => {
                                    let x = xe.as_ref().ok_or("exp_epilogue_missing")?;
                                    let (w, bl, bh, dlo, dhi) = chk_at(x.wpt.as_slice(), head * x.per_head + block, "wpt")?;
                                    if w.len() != d {
                                        return Err("expwit_point_length_not_depth".into());
                                    }
                                    let (beta_w, idx) = if hi { (*bh, dhi) } else { (*bl, dlo) };
                                    let pt = fit_point(beta_w, w, d).ok_or("expwit_point_short")?;
                                    Ok(Leaf::W { gamma: of_c(*chk_at(gam_ls.as_slice(), rep, "gam_ls")?), col: idx.ptr(), pts: vec![pt] })
                                }
                                Tree::ExpTab { hi, rep } => {
                                    let x = xe.as_ref().ok_or("exp_epilogue_missing")?;
                                    let y = if hi { x.y_hi.as_ref() } else { x.y_lo.as_ref() }.ok_or("exptab_y_missing")?;
                                    Ok(Leaf::Y { gamma: of_c(*chk_at(gam_ls.as_slice(), rep, "gam_ls")?), p: y.ptr() })
                                }
                                _ => Err("tree_kind_without_leaf".into()),
                            })
                            .collect()
                    };
                    let out = match &leaves {
                        Ok(lv) if v4 => {
                            let (sp, zn) = crate::gpu1to1::e1_ft::dev_ft_e1_stacked(eng, nt, d, lv, None, ch)?;
                            stacks.push(crate::gpu1to1::e1_ft::stack_proof(sp)?);
                            (None, crate::gpu1to1::e1_ft::leaf_zeta(zn, d)?)
                        }
                        Ok(lv) => {
                            let (p, z) = dev_ft_e1(eng, nt, d, lv, &mut fill, None, ch)?;
                            (Some(p), z)
                        }
                        Err(LeafErr::Bad(e)) => return Err(e.clone()),
                        Err(LeafErr::Fall(why)) if v4 => {
                            return Err(format!("E1FT_STACK_REFUSED reason={why} nt={nt} depth={d}"));
                        }
                        Err(LeafErr::Fall(why)) => {
                            fallback_line(why, nt, d, "?");
                            let (p, z) = dev_ft_by(eng, nt, d, &mut fill, None, ch)?;
                            (Some(p), z)
                        }
                    };
                    drop(leaves);
                    drop(keep_t);
                    drop(dm_e1);
                    out
                };
                drop(r_ft);
                let _r_ym = crate::nvtx::range("ak3.fin.epi.mles");
                if let Some(pr) = pr {
                    epilogue.push(pr);
                }
                if trees.iter().any(|t| matches!(t, Tree::CodeWit { .. })) {
                    let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(st.code_stack(d).len()));
                }
                if let Some(ex) = &st.exp {
                    for _h in 0..ex.heads() {
                        for b in 0..ex.blocks().len() {
                            if ex.n_b(b) == d {
                                let _: C = C::challenge(ch, SC_SLOT_POINT);
                            }
                        }
                    }
                }
                for (fi, &ty) in fams.iter().enumerate() {
                    if !trees.contains(&Tree::YTab { ty, rep: 0 }) {
                        continue;
                    }
                    let sv = y_mles(eng, &ys, &y_slots(ty), &z)?;
                    absorb_ext(ch, SC_SLOT_VALS, &sv);
                    let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(y_slots(ty).len()));
                    y_vals_zeta[fi] = sv;
                }
                if let Some(x) = xe.as_mut() {
                    x.open_ys_at_zeta(eng, st.exp.as_ref().named("exp")?, d, &z, ch)?;
                }
            }
            drop(r_epi);
            let _r_ip = crate::nvtx::range("ak3.fin.ip");
            let eps: Vec<C> = challenges(ch, LS_IP_BATCH, nc + 4);
            if let Some(x) = xe.as_mut() {
                x.prove_tab_ip(eng, st.exp.as_ref().named("exp")?, ch)?;
            }
            let mut ip = Vec::new();
            for &ty in &fams {
                let fam = st.family(ty);
                let m = 1usize << code_bits_of(ty);
                let mut sc = Sc::new_uninit(eng, 7 * fam.len(), m).named("sc")?;
                let (e1, e2, e3, e4) = (eps[nc], eps[nc + 1], eps[nc + 2], eps[nc + 3]);
                let mut f = Poly::k(C::zero());
                // Public code tables: cache device copies within this family loop (freed at
                // loop end) and canonical u64 columns across layers (0 secrets).
                let mut dev_tabs: std::collections::HashMap<IpTableKey, [ScrubBuf; 5]> =
                    std::collections::HashMap::new();
                for (j, &i) in fam.iter().enumerate() {
                    let inst = &st.casts[i];
                    let has_seg = inst.mlph.is_some() && !zkml_reduction::fasr_next::site::no_seg();
                    if let Some(key) = ip_table_key(st, i) {
                        if !dev_tabs.contains_key(&key) {
                            let host_cols = ip_table_canon_cached(st, i, key);
                            let mut bufs: Vec<ScrubBuf> = Vec::with_capacity(5);
                            for c in host_cols.iter() {
                                let d = eng
                                    .upload_ring_with(c.len(), |off, dst| {
                                        dst.copy_from_slice(&c[off..off + dst.len()]);
                                    })
                                    .named("upload")?;
                                bufs.push(d);
                            }
                            let Ok(arr) = <[ScrubBuf; 5]>::try_from(bufs) else {
                                return Err("ak3 ip: table column count".to_string());
                            };
                            dev_tabs.insert(key, arr);
                        }
                        let Some(bufs) = dev_tabs.get(&key) else {
                            return Err("ak3 ip: cached table missing".to_string());
                        };
                        for (k, d) in bufs.iter().enumerate() {
                            let s = sc.slot(7 * j + k);
                            eng.lift_into(d, m, s).named("table col")?;
                        }
                    } else {
                        let tb: &CodeTable = &inst.table;
                        let seg = opt_c_seg(inst);
                        let (c_sp, c_sn) = match &seg {
                            Some(sg) => (sg.clone(), vec![B::from(0u64); sg.len()]),
                            None => (tb.col_sp(), tb.col_sn()),
                        };
                        let tcols = [zkml_reduction::fasr_next::silu::x7_val_col(st, i), tb.col_lo(), tb.col_hi(), c_sp, c_sn];
                        for (k, c) in tcols.iter().enumerate() {
                            let d = eng.upload_canon_ring(c).named("upload")?;
                            let s = sc.slot(7 * j + k);
                            eng.lift_into(&d, m, s).named("table col")?;
                        }
                    }
                    sc.set(eng, 7 * j + 5, &ys[i].0).named("Y1")?;
                    sc.set(eng, 7 * j + 6, &ys[i].1).named("Y2")?;
                    let o = 7 * j;
                    let (val, lo, hi, sp, sn, y1, y2) =
                        (Poly::v(o), Poly::v(o + 1), Poly::v(o + 2), Poly::v(o + 3), Poly::v(o + 4), Poly::v(o + 5), Poly::v(o + 6));
                    let mut t = lo.mul(&y1).add(&hi.mul(&y1).scale(e1)).add(&val.mul(&y2).scale(e4));
                    if inst.sat() {
                        t = t.add(&sp.mul(&y1).scale(e2)).add(&sn.mul(&y1).scale(e3));
                    } else if has_seg {
                        t = t.add(&sp.mul(&y1).scale(e2));
                    }
                    f = f.add(&t.scale(eps[i]));
                }
                drop(dev_tabs);
                let (rounds, rho, fin) = dev_rounds(eng, sc, &f, 2, ch)?;
                let finals: Vec<C> = (0..fam.len()).flat_map(|j| [fin[7 * j + 5], fin[7 * j + 6]]).collect();
                absorb_ext(ch, SC_FINALS, &finals);
                let slot_vals = y_mles(eng, &ys, &y_slots(ty), &rho)?;
                absorb_ext(ch, SC_SLOT_VALS, &slot_vals);
                let _: Vec<C> = challenges(ch, SC_SLOT_POINT, ceil_log2(y_slots(ty).len()));
                ip.push(IpProof { rounds, finals, slot_vals });
            }
            {
                let cb = |v: usize| v * 8 * C::DEGREE;
                let nr = |r: &Vec<Vec<C>>| r.iter().map(|x| x.len()).sum::<usize>();
                for &k in &[0x02u8, 0x03, 0x04, 0x01, 0x06, 0x07, 0x05, 0x0A] {
                    let idx: Vec<usize> = (0..st.casts.len()).filter(|&i| st.casts[i].p.kind == k).collect();
                    let rv: usize = idx.iter().map(|&i| nr(&bodies[i].rounds)).sum();
                    let fv: usize = idx.iter().map(|&i| bodies[i].finals.len()).sum();
                    let iv = 2 * idx.len();
                    eprintln!("[CASTLEAK] layer {} kind {:#04x} inst {} body_round_vals {} body_finals {} ip_finals {} bytes {}", st.layer, k, idx.len(), rv, fv, iv, cb(rv + fv + iv));
                }
                for (fi, &ty) in fams.iter().enumerate() {
                    let (rv, sl, yz) = (nr(&ip[fi].rounds), ip[fi].slot_vals.len(), y_vals_zeta[fi].len());
                    eprintln!("[CASTLEAK] layer {} family {:#04x} ip_round_vals {} ip_slot_vals {} y_vals_zeta {} bytes {}", st.layer, ty, rv, sl, yz, cb(rv + sl + yz));
                }
                let ftv: usize = epilogue.iter().map(|b| 2 * b.roots.len() + b.layers.iter().map(|l| nr(&l.rounds) + 4 * l.children.len()).sum::<usize>()).sum();
                let stv: usize = stacks.iter().map(|s| 2 * s.roots.len() + s.unstack.len() + s.layers.iter().map(|l| nr(&l.rounds) + 4).sum::<usize>()).sum();
                eprintln!("[CASTLEAK] layer {} epilogue_ft_vals {} stack_vals {} bytes {}", st.layer, ftv, stv, cb(ftv + stv));
            }
            let exp = xe
                .map(|mut x| -> Res<_> {
                    x.open_hi_zero(eng, ch)?;
                    {
                        let (hn, bn) = (eheads.len(), eheads.first().map_or(0, |e| e.blocks.len()));
                        let sv: usize = eheads.iter().map(|e| e.split.len()).sum();
                        let rv: usize = eheads.iter().flat_map(|e| e.blocks.iter()).map(|b| b.rounds.iter().map(|r| r.len()).sum::<usize>()).sum();
                        let fv: usize = eheads.iter().flat_map(|e| e.blocks.iter()).map(|b| b.finals.len()).sum();
                        let p = &x.p;
                        let ev: usize = p.x0_rounds.iter().map(|r| r.len()).sum::<usize>() + 1 + p.y_lo_zeta.len() + p.y_hi_zeta.len()
                            + p.tab_rounds.iter().map(|r| r.len()).sum::<usize>() + 1 + p.y_lo_rho.len() + p.y_hi_zero.len();
                        let nb = (sv + rv + fv + ev) * 8 * C::DEGREE + 64;
                        eprintln!("[EXPLEAK] layer {} heads {} blocks {} split_vals {} round_vals {} finals {} epi_vals {} bytes {}", st.layer, hn, bn, sv, rv, fv, ev, nb);
                    }
                    Ok(ExpProof { heads: eheads, epi: x.p })
                })
                .transpose()?;
            // The witness uploads drop here, so their scrubs count in the word.
            drop(dlimbs);
            let err = eng.err_word().unwrap_or(crate::gpu1to1::ak3::E_NONCANON);
            Ok((LayerProof { prologue, casts: bodies, reqs, y_roots, epilogue, y_vals_zeta, ip, exp, stacks }, err))
        })();
        match r {
            Ok((p, err)) => Ok((p, err, eng_mut)),
            Err(e) => {
                let _ = eng_mut.scrub_scratch();
                Err(e)
            }
        }
    }
}

/// Key for caching public IP code-table columns across instances and layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct IpTableKey {
    q: zkml_verifier::fasr_next::CastQuantizer,
    kcap: Option<u32>,
    silu_gate: bool,
    b1: Option<(u32, u32)>,
    no_seg: bool,
}

fn ip_table_key(st: &LayerStmt, i: usize) -> Option<IpTableKey> {
    let inst = st.casts.get(i)?;
    if inst.mlph.is_some() && inst.b1.is_none() {
        return None;
    }
    Some(IpTableKey {
        q: inst.table.q,
        kcap: inst.table.kcap,
        silu_gate: zkml_reduction::fasr_next::silu::is_silu_gate(st, i),
        b1: inst.b1.map(|b| (b.f_lo, b.f)),
        no_seg: zkml_reduction::fasr_next::site::no_seg(),
    })
}

/// Canonical Goldilocks u64 of a signed i64 (|x| < P).
#[inline]
fn i64_to_gl_canon(x: i64) -> u64 {
    const P: u64 = 0xFFFF_FFFF_0000_0001;
    if x >= 0 { x as u64 } else { P.wrapping_sub(x.unsigned_abs()) }
}

/// Public canonical u64 columns `[val, lo, hi, sp, sn]` for IP sumcheck, cached across layers.
fn ip_table_canon_cached(
    st: &LayerStmt,
    i: usize,
    key: IpTableKey,
) -> std::sync::Arc<[Vec<u64>; 5]> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<IpTableKey, Arc<[Vec<u64>; 5]>>>> = OnceLock::new();
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = map.lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned() {
        return hit;
    }
    let inst = &st.casts[i];
    let tb: &CodeTable = &inst.table;
    let val: Vec<u64> = if key.silu_gate {
        zkml_reduction::fasr_next::silu::silu_code_table().into_iter().map(canon).collect()
    } else {
        tb.rows.iter().map(|r| i64_to_gl_canon(r.val)).collect()
    };
    let lo: Vec<u64> = tb.rows.iter().map(|r| i64_to_gl_canon(r.lo)).collect();
    let hi: Vec<u64> = tb.rows.iter().map(|r| i64_to_gl_canon(r.hi)).collect();
    let (sp, sn) = if let Some(sg) = opt_c_seg(inst) {
        let len = sg.len();
        (sg.into_iter().map(canon).collect(), vec![0u64; len])
    } else {
        (
            tb.rows.iter().map(|r| u64::from(r.sp)).collect(),
            tb.rows.iter().map(|r| u64::from(r.sn)).collect(),
        )
    };
    let entry = Arc::new([val, lo, hi, sp, sn]);
    let mut g = map.lock().unwrap_or_else(|e| e.into_inner());
    g.entry(key).or_insert_with(|| entry.clone()).clone()
}

/// Option (c) at `mlp.h` (spec 10.18 (c8)): `SEG` takes the SP place (weight
/// `eps''`) and SN is zero. `None` for any other instance.
fn opt_c_seg(inst: &CastInst) -> Option<Vec<B>> {
    inst.mlph.as_ref().filter(|_| !zkml_reduction::fasr_next::site::no_seg())?;
    if let Some(bf) = inst.b1 {
        // Form B1: POW[r] = 2^(F_lo + (r >> 8)) in the SP place.
        let rows = 1usize << zkml_verifier::fasr_next::MLPH_TABLE_BITS;
        let hi_count = rows >> 8;
        let pows: Vec<B> = (0..hi_count).map(|hi| B::from(2u64).pow_u64((bf.f_lo as usize + hi) as u64)).collect();
        return Some((0..rows).map(|r| pows[r >> 8]).collect());
    }
    Some(zkml_reduction::fasr_next::mlph::MlpH::seg_col())
}

/// The k = 3 device prover of a layer slice, units in table order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_layer_dev<C: ChallengeField, F: FsChain>(
    eng: &mut Eng,
    st: &LayerStmt,
    ph: &mut Phase1,
    wits: &[CastWitness],
    rws: &[ReqWitness],
    ew: Option<&ExpWitness>,
    claims: &[CastClaim<C>],
    req_claims: &[CastClaim<C>],
    exp_claims: &[CastClaim<C>],
    cheat: Cheat,
    ch: &mut F,
) -> Res<LayerProof<C>> {
    let (p, err) = prove_layer_dev_err(eng, st, ph, wits, rws, ew, claims, req_claims, exp_claims, cheat, ch)?;
    if err != 0 {
        return Err(format!("ak3 layer: device error word {err:#x}"));
    }
    Ok(p)
}

/// As [`prove_layer_dev`]; returns the batch error word, not asserting 0.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_layer_dev_err<C: ChallengeField, F: FsChain>(
    eng: &mut Eng,
    st: &LayerStmt,
    ph: &mut Phase1,
    wits: &[CastWitness],
    rws: &[ReqWitness],
    ew: Option<&ExpWitness>,
    claims: &[CastClaim<C>],
    req_claims: &[CastClaim<C>],
    exp_claims: &[CastClaim<C>],
    cheat: Cheat,
    ch: &mut F,
) -> Res<(LayerProof<C>, u32)> {
    let mut lp = LayerPDev::begin(eng, st, ph, wits, rws, ew, cheat, ch)?.with_host_index_reduce();
    for u in st.units() {
        match u {
            Unit::Cast(i) => {
                lp.cast(i, &claims[i], ch)?;
            }
            Unit::Req(h) => {
                lp.req(h, &req_claims[h], ch)?;
            }
            Unit::Exp(h) => {
                lp.exp_head(h, &exp_claims[h], ch, &mut |_, _, _| {})?;
            }
        }
    }
    let (p, err, _) = lp.finish_err(ch)?;
    Ok((p, err))
}

#[cfg(test)]
mod wipe_guard_tests {
    use super::*;

    fn all_zero(v: &mut Vec<u64>) -> bool {
        // SAFETY: the allocation holds `capacity` u64 words; the guard (or the
        // mutant) wrote them all before this read.
        unsafe { v.set_len(v.capacity()) };
        v.iter().all(|&x| x == 0)
    }

    fn fill(g: &mut WipeGuard<'_>) {
        let col: Vec<B> = (0..g.0.len()).map(|i| B::from(i as u64 + 1)).collect();
        assert!(g.canon_from(&col).unwrap().iter().all(|&x| x != 0));
    }

    /// The mutant: a guard that skips the zeroing.
    struct NoWipe<'a>(&'a mut Vec<u64>);

    #[test]
    fn scratch_reads_zero_after_a_normal_drop() {
        let mut v = vec![0u64; 1 << 12];
        {
            let mut g = WipeGuard::new(&mut v);
            fill(&mut g);
        }
        assert!(all_zero(&mut v));
    }

    #[test]
    fn scratch_reads_zero_after_an_unwind() {
        let mut v = vec![0u64; 1 << 12];
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut g = WipeGuard::new(&mut v);
            fill(&mut g);
            panic!("unwind with a filled scratch");
        }));
        assert!(r.is_err());
        assert!(all_zero(&mut v));
    }

    #[test]
    fn the_whole_capacity_is_zeroed_not_only_the_length() {
        let mut v: Vec<u64> = Vec::with_capacity(1 << 12);
        v.resize(1 << 10, 0);
        {
            let g = WipeGuard::new(&mut v);
            let p = g.0.as_mut_ptr();
            // stale words past the length, as after a truncating resize
            for i in 0..(1 << 12) {
                // SAFETY: inside the allocation.
                unsafe { p.add(i).write(7) };
            }
        }
        assert!(all_zero(&mut v));
    }

    #[test]
    fn the_mutant_without_the_guard_is_caught_by_the_check() {
        let mut v = vec![0u64; 1 << 12];
        {
            let g = NoWipe(&mut v);
            g.0.iter_mut().for_each(|x| *x = 9);
        }
        assert!(!all_zero(&mut v));
    }
}

#[cfg(test)]
mod range_tab_tests {
    use super::*;

    impl LazyRangeTab<'_> {
        fn built(&self) -> bool {
            self.cell.get().is_some()
        }
    }

    /// Width sets of the shapes a layer uses: `limb_widths(b, rt)` of the cast, requant and B1 widths, as `LayerStmt::widths` builds them.
    fn width_sets(rt: u32) -> Vec<Vec<u32>> {
        let mut out = Vec::new();
        for bs in [&[8u32][..], &[8, 16], &[16, 21, 31, 32], &[3, 5, 8, 13, 21], &[]] {
            let mut w: Vec<u32> = bs.iter().flat_map(|&b| range::limb_widths(b, rt)).filter(|&b| b < rt).collect();
            w.sort_unstable_by(|a, b| b.cmp(a));
            w.dedup();
            out.push(w);
        }
        out
    }

    #[test]
    fn the_lazy_range_table_equals_the_eager_one_for_every_shape() {
        let mut n = 0;
        for rt in 6u32..=11 {
            for w in width_sets(rt) {
                let lt = LazyRangeTab::new(rt, &w);
                assert!(!lt.built(), "built before the first read (rt {rt})");
                let eager = range::table_entries(rt, &w);
                assert_eq!(lt.get(), eager.as_slice(), "rt {rt} widths {w:?}");
                n += 1;
            }
        }
        assert!(n >= 30, "the loop ran {n} shapes");
    }

    #[test]
    fn the_range_table_is_built_only_when_read_and_only_once() {
        let w = vec![8u32, 5, 3];
        let lt = LazyRangeTab::new(9, &w);
        assert!(!lt.built());
        let a = lt.get().as_ptr();
        assert!(lt.built());
        assert_eq!(a, lt.get().as_ptr(), "a second read rebuilt the table");
    }

    #[test]
    fn the_table_is_read_at_one_call_site_inside_the_range_tab_arm() {
        let src = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu1to1/ak3_layer.rs")).expect("read src");
        let body = src.split("#[cfg(test)]\nmod range_tab_tests").next().expect("split");
        assert_eq!(body.matches("tab_entries.get()").count(), 1, "the table must be read at 1 call site");
        let at = body.find("tab_entries.get()").expect("call site");
        let arm = body[..at].rfind("Tree::RangeTab { rep } =>").expect("the RangeTab arm");
        assert!(at - arm < 400, "the call site is not in the RangeTab arm");
        assert_eq!(body.matches("LazyRangeTab::new(").count(), 1, "1 construction");
    }
}
