//! **The port verifier's statement version 4 arm** (spec v1.4.4 11.1, 11.4 (g)).
//!
//! At statement version 4 the port has no Ligero: each weight, `x0` and
//! embedding opening of the port verifier becomes a claim on a slot of oracle 5
//! or 6, collected here in producer order and fed to [`V4Verifier`] (`Lambda`).
//! Nothing of a claim enters `t`: the verifier builds `Lambda` from its own
//! transcript and never reads a claim, a root or an opening from the proof.
//!
//! The arm is selected by the auditor-held statement version
//! ([`crate::skel::stmt_version`]), never by the proof. Below version 4
//! [`open`] is `LigeroPcs::verify_ext`, byte for byte.

use std::cell::RefCell;

use crate::fasr_next::c2p_verify::gf;
use crate::goldilocks::Ext as E;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt};
use crate::skel::v4v::{Refused, V4Verifier};
use crate::transcript::Transcript;
use zkml_verifier::statement_v14::{NAME_PORT_LIGERO, STMT_V14};

/// A producer of 11.4 (g) that the port verifier still runs at version 4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Site {
    /// Fused head claims of layer `l` (P4, open profile).
    Wq,
    Wo,
    Wk,
    Wv,
    /// The 3 MLP matmuls of layer `l` (P4).
    Gate,
    Up,
    Down,
    /// Head: unembed matmul (P3).
    Unembed,
    /// Embed gather (end of the chain): embedding.
    Embed,
    /// The chain's `x0` claim, after layer 0.
    X0,
    /// Private profile: the row-scale range FT's multiplicity column.
    RowscaleMult,
    /// Private profile: the logit-limb FT's multiplicity column.
    LimbMult,
}

impl Site {
    fn layered(self) -> bool {
        !matches!(self, Site::Unembed | Site::Embed | Site::X0 | Site::RowscaleMult | Site::LimbMult)
    }

    /// A claim on a slot of oracle 5 (the weights); the rest are on oracle 6.
    pub fn is_weight(self) -> bool {
        !matches!(self, Site::X0 | Site::RowscaleMult | Site::LimbMult)
    }

    /// The slot name of `skel::v4v::model_slots` / `boundary_slots`.
    pub fn slot(self, layer: Option<u32>) -> Option<String> {
        let l = layer;
        Some(match self {
            Site::Unembed => "unembedding".into(),
            Site::Embed => "embedding".into(),
            Site::X0 => "x0".into(),
            Site::RowscaleMult => "rowscale_mult".into(),
            Site::LimbMult => "logit_limb_mult".into(),
            s => {
                let n = match s {
                    Site::Wq => "wq",
                    Site::Wo => "wo",
                    Site::Wk => "wk",
                    Site::Wv => "wv",
                    Site::Gate => "gate",
                    Site::Up => "up",
                    _ => "down",
                };
                format!("{n}_{}", l?)
            }
        })
    }
}

/// One port opening turned into a claim.
#[derive(Clone, Debug)]
pub struct PortClaim {
    pub site: Site,
    pub layer: Option<u32>,
    pub point: Vec<E>,
    pub value: E,
}

#[derive(Default)]
struct Sink {
    on: bool,
    layer: Option<u32>,
    claims: Vec<PortClaim>,
    why: Option<String>,
}

thread_local! {
    static SINK: RefCell<Sink> = RefCell::new(Sink::default());
    #[cfg(any(test, feature = "test-support"))]
    static FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

thread_local! {
    /// `MR14` and `BR14` bytes for the in-process check of the prover (the
    /// prover's own roots: the independent root check is the file verifier's).
    static HEADS: RefCell<Option<(Vec<u8>, Vec<u8>)>> = const { RefCell::new(None) };
}

/// Set the root records the in-process verifier absorbs (`None` clears).
pub fn set_heads(h: Option<(Vec<u8>, Vec<u8>)>) {
    HEADS.with(|x| *x.borrow_mut() = h);
}

/// `MR14` on `t` right after `SB14`, when heads are set (in-process check).
pub fn absorb_mr14(t: &mut Transcript) {
    // The installed driver absorbs the head itself (one absorb per head).
    if super::v4drv::installed() {
        return;
    }
    HEADS.with(|x| {
        if let Some((m, _)) = x.borrow().as_ref() {
            t.absorb_bytes(m);
        }
    });
}

/// `BR14`, the first P2 event on `t`, when heads are set.
pub fn absorb_br14(t: &mut Transcript) {
    // The installed driver absorbs the head itself (one absorb per head).
    if super::v4drv::installed() {
        return;
    }
    HEADS.with(|x| {
        if let Some((_, b)) = x.borrow().as_ref() {
            t.absorb_bytes(b);
        }
    });
}

/// `RS14` on `t` right after `BR14`, for the in-process check without an
/// installed driver (open profile: the BR14 record's mode byte is 0). With a
/// driver installed it absorbs RS14 itself (`V4Verifier::absorb_rs14`).
pub fn absorb_rs14(
    t: &mut Transcript,
    layers: usize,
    rows: usize,
    final_rf: &[crate::goldilocks::Goldilocks],
    attn_r: &[Vec<crate::goldilocks::Goldilocks>],
    mlp_rf: &[Vec<crate::goldilocks::Goldilocks>],
) -> Result<(), String> {
    if super::v4drv::installed() {
        return Ok(());
    }
    HEADS.with(|x| {
        if let Some((_, b)) = x.borrow().as_ref() {
            if b.last() == Some(&0) {
                t.absorb_bytes(&rs14_record(layers, rows, final_rf, attn_r, mlp_rf)?);
            }
        }
        Ok(())
    })
}

/// Is this process at statement version 4? The auditor-held version decides.
pub fn active() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(f) = FORCE.with(|f| f.get()) {
        return f;
    }
    zkml_verifier::fasr_next::base_version(crate::skel::stmt_version()) >= STMT_V14
}

/// Tests: force the version-4 arm on or off for this thread (`None`: the
/// adopted version decides).
#[cfg(any(test, feature = "test-support"))]
pub fn force(on: Option<bool>) {
    FORCE.with(|f| f.set(on));
}

/// Start collecting the claims of 1 proof (clears the previous run).
pub fn begin() {
    SINK.with(|s| *s.borrow_mut() = Sink { on: true, ..Sink::default() });
}

/// The layer of the port's P4 body that follows (the reverse chain calls this
/// next to `full::v_layer`).
pub fn set_layer(l: usize) {
    SINK.with(|s| s.borrow_mut().layer = u32::try_from(l).ok());
}

/// Take the layer out of scope for a head-level batch (verifier twin of the
/// prover's take_cur_layer); give it back with [`restore_layer`].
pub fn take_layer() -> Option<u32> {
    SINK.with(|s| s.borrow_mut().layer.take())
}

pub fn restore_layer(l: Option<u32>) {
    SINK.with(|s| s.borrow_mut().layer = l);
}

/// The layer the sink holds (set by [`set_layer`]).
pub fn current_layer() -> Option<u32> {
    SINK.with(|s| s.borrow().layer)
}

/// Stop collecting: the claims in producer order, or the first refusal.
pub fn end() -> Result<Vec<PortClaim>, String> {
    SINK.with(|s| {
        let mut s = s.borrow_mut();
        let k = std::mem::take(&mut *s);
        match k.why {
            Some(w) => Err(w),
            None if !k.on => Err("no claim sink (the version-4 arm did not begin)".into()),
            None => Ok(k.claims),
        }
    })
}

fn refuse(k: &mut Sink, why: String) -> bool {
    if k.why.is_none() {
        k.why = Some(why);
    }
    false
}

thread_local! {
    /// The prover's own check holds real port commitments (the file route's
    /// statement roots are zero); only `install_v4_self_check` sets it.
    static IN_PROCESS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The prover's in-process check reads its own commitments: skip the zero-root
/// screen of [`open`] (the file route keeps it).
pub fn set_in_process(on: bool) {
    IN_PROCESS.with(|f| f.set(on));
}

/// The port's opening site. Version 3 and below: the Ligero verifier. Version
/// 4: the opening is not a Ligero opening: `c` is the zero placeholder root,
/// `proof` is the empty opening (anything else is "port Ligero at statement
/// version 4"), and the claim goes to the sink. No event on `t`.
#[allow(clippy::too_many_arguments)]
pub fn open(
    pcs: &LigeroPcs,
    site: Site,
    c: &LigeroCommitment,
    point: &[E],
    value: E,
    proof: &LigeroProofExt,
    n_vars: usize,
    t: &mut Transcript,
) -> bool {
    if !active() {
        return pcs.verify_ext(c, point, value, proof, n_vars, t);
    }
    SINK.with(|s| {
        let mut k = s.borrow_mut();
        if !k.on {
            return refuse(&mut k, "no claim sink (the version-4 arm did not begin)".into());
        }
        // E-18 (b)(5): the multiplicity sites have no in-process exception.
        let skip = IN_PROCESS.with(|f| f.get()) && !matches!(site, Site::RowscaleMult | Site::LimbMult);
        if c.root != [0u8; 32] && !skip {
            return refuse(&mut k, format!("{NAME_PORT_LIGERO}: root at {site:?}"));
        }
        if !proof.is_empty() {
            return refuse(&mut k, format!("{NAME_PORT_LIGERO}: opening at {site:?}"));
        }
        // Private weights (MSC): the masked DS closes each weight claim as a
        // linear claim; its placeholder claim (no point, value 0) and an empty
        // opening are all a weight site may hand here. Anything else is a
        // weight claim in clear.
        if site.is_weight() && super::v4v::msc_ds::active() {
            let placeholder = point.is_empty() && value == <E as ark_ff::Zero>::zero();
            if !placeholder {
                return refuse(&mut k, format!("{}: {site:?}", super::v4v::msc_ds::NAME_IN_CLEAR));
            }
            return true;
        }
        if point.len() != n_vars {
            return refuse(&mut k, format!("{site:?}: {} coordinates, {n_vars} variables", point.len()));
        }
        let layer = if site.layered() { k.layer } else { None };
        if site.layered() && layer.is_none() {
            return refuse(&mut k, format!("{site:?}: no layer selected"));
        }
        k.claims.push(PortClaim { site, layer, point: point.to_vec(), value });
        true
    })
}

/// A declared row-scale exponent above the ledger domain (FRAC_DOMAIN_MAX).
pub const NAME_ROWSCALE_FRAC: &str = "row-scale exponent outside the ledger domain";

/// Version 4: keep a named refusal for a port check with no site; `None`.
pub fn named<T>(what: &str) -> Option<T> {
    if active() {
        super::v4drv::refuse(Refused { site: crate::skel::v4v::V4Site::Input, why: what.to_string() });
    }
    None
}

/// E-18 (b)(6): an FT multiplicity column with no version-4 slot.
pub const NAME_FT_FAMILY: &str = "FT multiplicity column of an unregistered family at statement version 4";

/// A joined opening of the private profile (11.4 (c2)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Joined {
    RowScale,
    LogitRow,
}

/// Version 4: a port root on the wire must be 32 zero bytes (E-18 (b)(1)).
pub fn root_ok(site: &str, root: &[u8; 32]) -> bool {
    if !active() || *root == [0u8; 32] {
        return true;
    }
    super::v4drv::refuse(Refused {
        site: crate::skel::v4v::V4Site::Shape,
        why: format!("{NAME_PORT_LIGERO}: root at {site}"),
    });
    false
}

/// The port's joined opening of `which`. Below version 4 the Ligero verify;
/// at version 4 the empty opening only, no event on `t`, and the batch's
/// `(z*, y)` become the linear claim of 11.4 (c2) in `Lambda`.
#[allow(clippy::too_many_arguments)]
pub fn open_joined(
    pcs: &LigeroPcs,
    which: Joined,
    c: &LigeroCommitment,
    point: &[E],
    value: E,
    proof: &LigeroProofExt,
    n_vars: usize,
    t: &mut Transcript,
) -> bool {
    if !active() {
        return pcs.verify_ext(c, point, value, proof, n_vars, t);
    }
    let kept = |why: String| {
        super::v4drv::refuse(Refused { site: crate::skel::v4v::V4Site::Shape, why });
        false
    };
    if !root_ok(&format!("{which:?}"), &c.root) {
        return false;
    }
    if !proof.is_empty() {
        return kept(format!("{NAME_PORT_LIGERO}: opening at {which:?}"));
    }
    if point.len() != n_vars {
        return kept(format!("{which:?}: {} coordinates, {n_vars} variables", point.len()));
    }
    let z = match point.iter().map(|&x| gf_e(x)).collect::<Result<Vec<_>, _>>() {
        Ok(z) => z,
        Err(e) => return kept(e.why),
    };
    let y = match gf_e(value) {
        Ok(y) => y,
        Err(e) => return kept(e.why),
    };
    super::v4drv::with(|v| match which {
        Joined::RowScale => v.rowscale_joined(&z, y),
        Joined::LogitRow => v.logit_joined(&z, y),
    })
    .is_some()
}

/// E-18 (b)(4): the verifier's own zero-root object of a port column, with
/// the statement's hiding bit (never the open placeholder).
pub fn stand_in(hide: bool) -> LigeroCommitment {
    LigeroCommitment::with_hiding([0u8; 32], hide)
}

/// The port's own check that a placeholder commitment carries no root. At
/// version 4 the statement holds no port root.
pub fn placeholder() -> LigeroCommitment {
    LigeroCommitment::open([0u8; 32])
}

fn gf_e(x: E) -> Result<gf::E, Refused> {
    gf::E::from_bytes(&crate::fasr_next::fs::ext_bytes(&[x])).ok_or_else(|| Refused {
        site: crate::skel::v4v::V4Site::Statement,
        why: "version 4 is GF(p^3)".into(),
    })
}

/// Feed the collected claims to `Lambda` in producer order (O-D4). The slot
/// check (name, point length) is the verifier's.
pub fn feed(v: &mut V4Verifier, claims: &[PortClaim]) -> Result<(), Refused> {
    for c in claims {
        let Some(name) = c.site.slot(c.layer) else {
            return Err(Refused { site: crate::skel::v4v::V4Site::Input, why: format!("{:?}: no layer", c.site) });
        };
        let pt = c.point.iter().map(|&x| gf_e(x)).collect::<Result<Vec<_>, _>>()?;
        v.slot_claim(&name, pt, gf_e(c.value)?)?;
    }
    Ok(())
}

/// Version-4 round form (b) of the port DS (11.9b (b)): the message carries
/// `s(0), s(2), .., s(d)`, `s(1) = claim - s(0)`.
pub fn round_form_b() -> bool {
    active()
}

/// `RS14` (E-14 (2)): `"FASRRS14" ++ u32 n_vec ++ u32 rows ++` the vectors in
/// the port's slot order (`final_rf`, then `attn_r[l]` and `mlp_rf[l]`), each
/// value 1 canonical base element, u64 LE. `n_vec = 2 L + 1` and `rows = S`
/// are the statement's; any other count or length, or an entry that is not a
/// positive dyadic of the vector's frac, is refused with a reason.
pub fn rs14_record(
    layers: usize,
    rows: usize,
    final_rf: &[crate::goldilocks::Goldilocks],
    attn_r: &[Vec<crate::goldilocks::Goldilocks>],
    mlp_rf: &[Vec<crate::goldilocks::Goldilocks>],
) -> Result<Vec<u8>, String> {
    use ark_ff::PrimeField;
    if attn_r.len() != layers || mlp_rf.len() != layers {
        return Err(format!("{} attention and {} MLP vectors for {layers} layers", attn_r.len(), mlp_rf.len()));
    }
    let vecs: Vec<&[crate::goldilocks::Goldilocks]> = std::iter::once(final_rf)
        .chain((0..layers).flat_map(|l| [attn_r[l].as_slice(), mlp_rf[l].as_slice()]))
        .collect();
    for (p, v) in vecs.iter().enumerate() {
        if v.len() != rows {
            return Err(format!("vector {p} has {} entries, {rows} expected", v.len()));
        }
        if !crate::resident::attn::sound::row_scales_are_positive_dyadics(v) {
            return Err(format!("vector {p} is not a positive dyadic row scale"));
        }
    }
    let mut b = Vec::with_capacity(16 + 8 * vecs.len() * rows);
    b.extend_from_slice(b"FASRRS14");
    b.extend_from_slice(&(vecs.len() as u32).to_le_bytes());
    b.extend_from_slice(&(rows as u32).to_le_bytes());
    for v in vecs {
        for x in v {
            b.extend_from_slice(&x.into_bigint().as_ref()[0].to_le_bytes());
        }
    }
    Ok(b)
}
