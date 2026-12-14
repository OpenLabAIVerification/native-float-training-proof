//! **THE ROTATION LINK, VERIFIER SIDE.** Two hiding Ligero commitments hold the
//! SAME tensor — checkable by an auditor that holds neither the tensor nor the
//! pads. Step 5 of `docs/findings/model-pin-under-hiding.md` §E (Route 2).
//!
//! # Why a registration has to rotate at all
//!
//! A hiding commitment may be opened at most
//! [`K_MAX_OPENINGS`](crate::hash_pcs::K_MAX_OPENINGS) times in its LIFETIME —
//! past that the pad stops masking the queried columns and the channel the pad
//! closes re-opens ([`crate::hash_pcs::pad_len`]). A REGISTERED commitment is
//! reused by every proof, so at `k` openings per proof it serves `K/k` proofs and
//! then the owner must commit the same tensor again, under fresh entropy, and
//! publish the new root. That is a NEW commitment: nothing about it says it holds
//! the tensor the auditor's registration names.
//!
//! This is the argument that says it does.
//!
//! # The argument
//!
//! ```text
//!   absorb root_a  ->  absorb root_b  ->  squeeze ζ ∈ GF(p²)^n
//!   open A at ζ, open B at ζ, ship both openings and ONE value
//!   verify: both openings verify against their own roots, at ζ, for that value
//! ```
//!
//! Soundness is the standard multilinear-identity one: `verify_ext` binds each
//! opening's `v` to its commitment with the conjecture-free `T`-query Ligero
//! argument, and two multilinears over `n` variables that agree at a uniformly
//! random `ζ ∈ GF(p²)^n` are equal except with probability `n/|GF(p²)| ≈
//! n/2^128` (Schwartz–Zippel over the extension). The equality of the two VALUES
//! is not compared — it is STRUCTURAL: there is one `value` field, handed to both
//! `verify_ext` calls, so a link between two different tensors cannot be written
//! down, only written down wrong.
//!
//! # FS ordering: both roots are absorbed BEFORE `ζ` is squeezed
//!
//! The defect class this tree has hit ten times over (`FS-ordering`, "anything
//! the verifier is HANDED rather than DERIVES"): if `ζ` did not depend on `root_b`
//! then an owner could pick `ζ` first and search for a `B` agreeing with `A` at
//! that one point while holding a different tensor. So the transcript here is
//! built from the two roots and nothing else, and [`verify_link`] rebuilds it
//! rather than reading any challenge off the file. The label and the order are
//! part of the protocol; a link written with the roots the other way round is a
//! link between B and A and does not verify against the chain's direction.
//!
//! # Privacy: a link costs the pad, and it is charged
//!
//! Both sides are HIDING commitments, so both openings are padded and masked and
//! reveal nothing about the tensor beyond one evaluation — which is exactly what
//! an ordinary weight opening in a proof reveals. What a link DOES spend is one
//! opening of each root out of the lifetime budget: the prover's
//! `zkml_proto::hide_seed::charge_persisted_open` counts them like any other —
//! into the directory `ZKML_HIDE_LEDGER` names, which a rotation must have set —
//! so
//! a chain of `i` links leaves `K − 2` openings of each interior commitment for
//! the proofs it was rotated for (the registered root `C_0` is opened once, ever).
//!
//! # What it is NOT
//!
//! It is not a proof that either commitment holds any PARTICULAR model — that is
//! the owner's signature over the registration, and no cryptography in this
//! repository supplies it. It is the statement "the same tensor, still".

use zkml_verifier::wire::{self, Reader, WireError};
use zkml_verifier::Root;

use crate::goldilocks::Ext as E;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt};
use crate::proof_wire::ProofWire;
use crate::transcript::Transcript;

/// The transcript label. Its own domain: a link is not an inference proof and
/// must not be replayable as one, or vice versa.
pub const LINK_LABEL: &[u8] = b"zkml-commitment-link-v1";

/// Distinct from `wire::MAGIC`, `EXPECT_MAGIC` and `REGISTRATION_MAGIC` for the
/// reason they are all distinct from each other: feeding the wrong file to the
/// wrong flag must be a decode failure and not a check of something else.
pub const LINK_MAGIC: &[u8; 8] = b"ZKMLLNK1";

/// Its own version line. A link outlives the proofs either side of it.
pub const LINK_VERSION: u32 = 1;

/// **ONE ROTATION OF ONE TENSOR.** `old` was registered (or reached by an earlier
/// link); `new` is what the prover's statement will carry.
pub struct CommitmentLink {
    pub old_root: Root,
    pub new_root: Root,
    /// `n_vars` of the tensor. PUBLIC, and it has to be: it fixes `ζ`'s length and
    /// the row/column split both openings are read at. A wrong one is a refusal,
    /// not a different check — `verify_ext` compares `point.len()` to it.
    pub n_vars: usize,
    /// The shared evaluation at `ζ`. ONE field, used twice — see the module doc:
    /// "the two values are equal" is structural rather than compared.
    pub value: E,
    pub old_open: LigeroProofExt,
    pub new_open: LigeroProofExt,
}

impl CommitmentLink {
    /// `LINK_MAGIC | LINK_VERSION | fields`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Vec::new();
        w.extend_from_slice(LINK_MAGIC);
        wire::put_u32(&mut w, LINK_VERSION);
        wire::put_arr32(&mut w, &self.old_root);
        wire::put_arr32(&mut w, &self.new_root);
        wire::put_usize(&mut w, self.n_vars);
        crate::proof_wire::put_e(&mut w, self.value);
        self.old_open.put(&mut w);
        self.new_open.put(&mut w);
        w
    }

    /// Inverse of [`Self::to_bytes`]. TOTAL: truncation, bad magic, an unknown
    /// version and trailing bytes are all `Err`.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, WireError> {
        let mut r = Reader::new(buf);
        if r.take(8)? != &LINK_MAGIC[..] {
            return Err(WireError::BadFraming);
        }
        if r.u32()? != LINK_VERSION {
            return Err(WireError::BadFraming);
        }
        let out = CommitmentLink {
            old_root: r.arr32()?,
            new_root: r.arr32()?,
            n_vars: r.usize()?,
            value: crate::proof_wire::get_e(&mut r)?,
            old_open: LigeroProofExt::get(&mut r)?,
            new_open: LigeroProofExt::get(&mut r)?,
        };
        r.finish()?;
        Ok(out)
    }
}

/// **THE TRANSCRIPT, BUILT FROM THE TWO ROOTS AND NOTHING ELSE**, in this order.
/// Prover and verifier call THIS — there is one definition, so they cannot drift.
pub fn link_point(old_root: &Root, new_root: &Root, n_vars: usize) -> (Transcript, Vec<E>) {
    let mut t = Transcript::new(LINK_LABEL);
    t.absorb_bytes(old_root);
    t.absorb_bytes(new_root);
    let point: Vec<E> = (0..n_vars).map(|_| crate::goldilocks::challenge_goldilocks2(&mut t)).collect();
    (t, point)
}

/// Does this link hold? Both openings verify against their OWN root at the
/// squeezed point, for the SAME value.
///
/// Both commitments are asserted HIDING (`hide: true`): a link exists to rotate a
/// registered commitment, a registered root is a hiding root, and an open
/// commitment carries no pad to spend — so accepting one here would be accepting
/// a link between objects of different shapes, which `verify_ext` would then
/// check at the wrong `v.len()`.
pub fn verify_link(pcs: &LigeroPcs, link: &CommitmentLink) -> bool {
    let (mut t, point) = link_point(&link.old_root, &link.new_root, link.n_vars);
    let (a, b) = (
        LigeroCommitment { root: link.old_root, hide: true },
        LigeroCommitment { root: link.new_root, hide: true },
    );
    // Both against ONE `t`: the second opening's queries depend on the first's
    // `v`, so the two halves cannot be assembled from separate sessions.
    pcs.verify_ext(&a, &point, link.value, &link.old_open, link.n_vars, &mut t)
        && pcs.verify_ext(&b, &point, link.value, &link.new_open, link.n_vars, &mut t)
}

/// **THE CHAIN.** Walk `links`, in the order given, from the roots an auditor
/// REGISTERED to the roots a statement carries.
///
/// `registered` and `current` are parallel: the caller supplies the expectation's
/// roots in a canonical order and the statement's in the same one
/// ([`crate::verifier_boundary::pinned_roots`] is that order for a
/// `ModelExpectation` / `SoundInferenceStatement` pair).
///
/// Four ways to fail, each with its own message, because "REFUSED" over a
/// 114-tensor rotation is not something an auditor can act on:
///
/// * a link that does not verify — the two commitments hold different tensors,
///   or the file is damaged;
/// * a link whose `old_root` is not a CURRENT root — which is what a REORDERED
///   chain looks like (`C_1 → C_2` before `C_0 → C_1`: at that point `C_1` is not
///   current), and also what a link belonging to another model looks like;
/// * a chain that does not END at the statement's roots — the rotation stopped
///   short, or the prover used a commitment nothing links to the registration;
/// * a root the statement carries that the walk never produced.
///
/// An EMPTY chain is legal and is the steady state: no rotation has happened yet,
/// so the statement's roots must be the registered ones exactly.
pub fn walk_chain(
    pcs: &LigeroPcs,
    registered: &[Root],
    statement: &[Root],
    links: &[CommitmentLink],
) -> Result<(), String> {
    if registered.len() != statement.len() {
        return Err(format!(
            "chain: the expectation pins {} root(s), the statement carries {}",
            registered.len(),
            statement.len()
        ));
    }
    let mut current: Vec<Root> = registered.to_vec();
    for (i, l) in links.iter().enumerate() {
        if !verify_link(pcs, l) {
            return Err(format!(
                "links[{i}]: the link from {} to {} DOES NOT VERIFY — the two commitments do not \
                 hold the same tensor (or the file is damaged). A rotation that cannot be \
                 checked is a new model.",
                hx(&l.old_root),
                hx(&l.new_root)
            ));
        }
        match current.iter().position(|r| *r == l.old_root) {
            Some(k) => current[k] = l.new_root,
            None => {
                return Err(format!(
                    "links[{i}]: its `old_root` {} is not a current root of this chain. Either \
                     the links are OUT OF ORDER (a successor before its predecessor), or this \
                     link belongs to another model's chain.",
                    hx(&l.old_root)
                ))
            }
        }
    }
    for (k, (got, want)) in current.iter().zip(statement).enumerate() {
        if got != want {
            return Err(format!(
                "chain: root {k} walks from the registration to {}, but the statement carries \
                 {}. The chain does not reach this proof's commitment.",
                hx(got),
                hx(want)
            ));
        }
    }
    Ok(())
}

fn hx(r: &Root) -> String {
    r[..6].iter().map(|b| format!("{b:02x}")).collect::<String>() + "…"
}

/// Every root a [`zkml_verifier::expectation::ModelExpectation`] pins, in ONE
/// canonical order — and the same order read off a statement.
///
/// One function returning both sides rather than two that must agree: the chain
/// walk is positional, so a prover-side and a verifier-side ordering that drifted
/// would silently compare `wq` against `wk`.
pub fn pinned_roots(
    e: &zkml_verifier::expectation::ModelExpectation,
    s: &zkml_verifier::sound_inference::SoundInferenceStatement,
) -> (Vec<Root>, Vec<Root>) {
    fn of_layers<'a>(
        out: &mut Vec<Root>,
        unemb: &Root,
        embed: &Root,
        layers: impl Iterator<Item = &'a zkml_verifier::sound_inference::LayerRoots>,
    ) {
        out.push(*unemb);
        out.push(*embed);
        for r in layers {
            out.extend(r.wq.iter().copied());
            out.extend(r.wo.iter().copied());
            out.extend(r.wk.iter().copied());
            out.extend(r.wv.iter().copied());
            out.push(r.gate);
            out.push(r.up);
            out.push(r.down);
        }
    }
    let (mut a, mut b) = (Vec::new(), Vec::new());
    of_layers(&mut a, &e.w_unemb_root, &e.w_embed_root, e.layers.iter().map(|l| &l.roots));
    of_layers(&mut b, &s.w_unemb_root, &s.w_embed_root, s.layers.iter().map(|l| &l.roots));
    (a, b)
}
