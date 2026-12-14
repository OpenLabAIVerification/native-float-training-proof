//! **THE AUDITOR'S INPUT CHANNEL.** A file the auditor holds, and the prover
//! never touches, pinning WHICH MODEL a `.zkp` is allowed to be about.
//!
//! # The defect this closes
//!
//! Until this module existed, `zkml_verify_file`'s entire interface was
//! `<proof-file> [--expect-reject]`. It read the statement AND the proof out of
//! one prover-written file and supplied nothing of its own. So every field
//! [`crate::sound_inference`] marks "(I) — an auditor must supply its own" was,
//! on the only shipped auditor, supplied by the prover: `w_unemb_root`, every
//! `LayerRoot`, `x0_root`, `dims`, the RoPE configuration, `pcs_queries`.
//!
//! What a `.zkp` established on its own is therefore exactly:
//!
//! > there exists an assignment, consistent with roots the file itself chose,
//! > whose logits multilinear evaluates to a field element the file itself
//! > chose, at a point the prover knew in advance.
//!
//! Nothing in that sentence names a model. The twin defect is
//! [`crate::sound_inference::LeafFracs`], whose own doc says taking it from the
//! prover makes `validate_exponent_rows` circular — and on the file path it did
//! exactly that. Weight fracs are the only anchors mapping committed integers to
//! reals, so a prover that shifts every leaf by Δ (and the declared exponents
//! with them) keeps every equality row satisfied while the proof comes to denote
//! a model whose weights are 2^Δ different.
//!
//! [`ModelExpectation::check`] runs BEFORE any arithmetic and absorbs nothing
//! into any transcript, so no Fiat-Shamir digest moves because of it. It is a
//! screen, not a protocol step.
//!
//! # What is deliberately NOT in here
//!
//! A manifest field with no binding behind it is theatre, and shipping one would
//! be the same defect class this module fixes. So:
//!
//! * ~~**No token ids, at either end.**~~ **THEY ARE IN, 2026-08-22, because they
//!   are now BOUND.** This entry used to say "the proof does not bind them […]
//!   pinning a token here would pin nothing", and it was right at the time. Two
//!   arguments landed: `embed_scatter::verify_embed_gather` reduces the chain's
//!   final `x0` claim to a gather of the public ids out of the committed
//!   embedding table, and the head reveals the R claimed rows of the logits,
//!   ties each `response[i]` to one by INDEX, and derives `logits_value` from
//!   all of them through the batched tie. So
//!   [`ModelExpectation::token_ids`], [`ModelExpectation::w_embed_root`] and
//!   [`ModelExpectation::prompt_len`]/[`ModelExpectation::response`] pin something.
//! * **Still no `logits_value`.** It is DERIVED now rather than claimed, which is
//!   strictly better than pinning it: the challenge point is Fiat-Shamir, so an
//!   auditor could not have known the value in advance, and the verifier
//!   recomputes it from the revealed row.
//! * **No `DeclaredFracs`, no MLP gather table, no `silu_format`.** Every one of
//!   them is already RECOMPUTED by the verifier from the fields that *are* pinned
//!   here (`validate_exponent_rows` from [`LeafFracs`], `check_table_spec` from a
//!   derived SiLU table). Pinning a derived value adds a second place to get it
//!   wrong and no soundness.
//!
//! # One field is not about the model at all
//!
//! [`ModelExpectation::min_soundness_epoch`] pins WHICH VERIFIER, not which model:
//! it is a floor on [`crate::wire::SOUNDNESS_EPOCH`], the verifying binary's own
//! constant. Every other field asks "is this proof about my model"; that one asks
//! "is this program entitled to answer". Both questions are the auditor's, and
//! before it there was no channel for the second.
//!
//! # What [`ModelExpectation::x0_root`] does and does not buy
//!
//! `x0_root` IS bound: the layer-0 input is opened against it. Pinning it means
//! "the run started from the activation *I* committed" — which closes the input
//! side for an auditor who computes the embedding from its own tokens. What it
//! does not do is prove that activation is the embedding of any particular token
//! sequence; that work is done by the auditor, outside the proof, which is why
//! this is a per-INPUT file and not a per-model manifest.
//!
//! # Where an auditor gets one
//!
//! **Not from the prover.** From its own copy of the published checkpoint: commit
//! each weight tensor with the same PCS parameters and read the exponents off the
//! weights. `zkml_expect_from_model` (a bin of `zkml-proto`) is the reference
//! producer and does exactly that — it never opens a `.zkp`.

use crate::sound_inference::{
    Dims, LayerRoots, LeafFracs, RopeStatement, SoundInferenceStatement,
};
use crate::wire::{self, Reader, WireError};
use crate::Root;

/// Distinct from `wire::MAGIC` on purpose: handing the verifier a `.zkp` as its
/// own expectation is the exact mistake this file exists to prevent, so it has to
/// be a decode failure rather than a coincidence.
pub const EXPECT_MAGIC: &[u8; 8] = b"ZKMLEXP1";

/// Independent of `wire::VERSION`. This is a NEW file format; the `.zkp` wire is
/// untouched, so no already-written proof becomes undecodable.
///
/// **5 — RESERVED.** Taken by the `token_ids` work landing alongside this; the
/// number is left here rather than silently reused, because two files at one
/// version with two layouts is the one failure a version constant exists to
/// prevent.
///
/// **5 -> 6, 2026-09-16: [`ModelExpectation::profile`].** WHICH MODULE OF THE
/// STACK a proof is to be checked under used to be shell hygiene: the auditor
/// read `ZKML_COMMITTED_*` / `ZKML_HIDE` out of its own environment, and an
/// operator who set eight of the nine got an auditor silently demanding a
/// different protocol from the one it thought it was checking. The profile is
/// an auditor INPUT of exactly the kind this file exists to carry — obtained
/// independently of the prover, like every root below it — so it travels here
/// and the shell no longer decides. **`Break::Soundness` by the classification
/// `wire::VERSION_BREAKS` uses** (argued on [`ModelExpectation::profile`]).
/// A v5 file does not decode here, which is the point: it carried no profile
/// and there is no safe default to invent for one — `Open` would silently
/// re-arm the reveal-arm screens a closed-weights auditor was asking to lift,
/// and "whatever the shell says" is the hole the field closes.
///
/// **4 -> 5, 2026-09-16: the prompt became OPTIONAL.** `wire::VERSION` 19 lets a
/// statement decline to name its prompt ([`SoundInferenceStatement::token_ids`]
/// `== None`), and an auditor asking for such a proof is asking for the opposite
/// of what every other field here does: not to RECOGNISE. So
/// [`ModelExpectation::token_ids`] is an `Option` too, the two arms must AGREE
/// (a mismatch is refused by name, in both directions), and under `None` the
/// file pins neither `token_ids` nor [`ModelExpectation::x0_root`] and REQUIRES
/// `hiding.x0`. A v4 file does not decode here, which is the point: it carried
/// an unconditional prompt pin, and defaulting a v4 prompt into `Some` would
/// silently turn "I do not want to know the prompt" into "I pin this one".
///
/// **3 -> 4, 2026-09-16: [`ModelExpectation::pin`].** An expectation used to have
/// exactly one way of knowing a root — RE-DERIVE it from the auditor's own copy
/// of the weights — and that is the mechanism a hiding commitment defeats by
/// construction (see [`ModelExpectation::check`]'s `hiding.weights` refusal). A
/// closed-weights model has no auditor copy to re-derive from, so the root has to
/// arrive some other way: from the owner's signed [`ModelRegistration`], which
/// publishes the HIDING roots once and every proof reuses. The layout moved, so
/// the constant moved with it; a `v3` file does not decode here, which is the
/// point — it carried no pin mode and there is no safe default to invent for it
/// (guessing `Derived` would silently re-arm a refusal the file's author may have
/// been asking to lift).
///
pub const EXPECT_VERSION: u32 = 8;

/// **HOW THIS EXPECTATION KNOWS THE ROOTS IT PINS**, and therefore which of the
/// two mutually exclusive mechanisms the auditor is asking for.
///
/// `docs/findings/model-pin-under-hiding.md` §A.3: an auditor who may not see the
/// weights can never check "these are Llama-3.2-1B's weights". The strongest
/// available statement is "the model this proof ran is the one the owner
/// committed to at registration", and the two modes are exactly the two ways of
/// getting a root to compare against.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PinMode {
    /// **RE-DERIVED** from the auditor's own copy of the published checkpoint,
    /// with the same PCS parameters — `zkml_expect_from_model`'s default and the
    /// only mode before 2026-09-16. Open weights, public prompt: the shipping
    /// case. A hiding statement is REFUSED by name, because a root drawn with
    /// fresh entropy cannot be recognised.
    #[default]
    Derived,
    /// **REGISTERED**: the roots came from the model owner's published
    /// [`ModelRegistration`], which the auditor obtained and accepted out of band
    /// (a signature over the registration is the owner's naming claim and is
    /// deliberately NOT checked here — signature verification is any detached
    /// tool's job, and this crate's `[dependencies]` table is enforced empty).
    ///
    /// A registered root IS a hiding root — that is what makes it publishable
    /// without disclosing the weights — so under this mode a statement that does
    /// NOT declare `hiding.weights` is refused, the mirror image of the `Derived`
    /// refusal. What it establishes is one link of a chain: "the tensor the owner
    /// registered ran". It does not say the tensor is any particular model, and
    /// it is bounded — a hiding commitment may be opened
    /// `zkml_reduction::hash_pcs::K_MAX_OPENINGS` times in its LIFETIME, so a
    /// registration serves `K / k` proofs and then the owner must rotate to a
    /// fresh commitment and prove the two hold the same tensor.
    Registered,
}

/// The pinned half of one layer's statement.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct LayerExpectation {
    pub roots: LayerRoots,
    pub leaves: LeafFracs,
}

/// Everything about a statement an auditor can know before seeing a proof.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct ModelExpectation {
    /// **WHICH PROTOCOL THE AUDITOR ACCEPTS.** A floor on
    /// [`crate::wire::SOUNDNESS_EPOCH`] — the verifying CODE's own constant, not
    /// anything on the wire. Read that constant for the whole argument: why the
    /// floor is over soundness-relevant bumps rather than over
    /// [`crate::wire::VERSION`], why one monotone number rather than flags, and
    /// what it does not buy.
    ///
    /// This is the only pinned field with no counterpart in the statement, and
    /// that is the point: it is a statement about the verifier, which is the one
    /// party in the exchange the expectation file could not previously say
    /// anything about. `0` accepts any verifier, which is what every expectation
    /// file written before this field existed meant — and those files do not
    /// decode here anyway, [`EXPECT_VERSION`] moved with the layout.
    pub min_soundness_epoch: u32,
    /// **WHICH OF THE TWO PINS THIS FILE IS.** See [`PinMode`]; it decides how
    /// `hiding.weights` is read (a disqualification under `Derived`, a
    /// REQUIREMENT under `Registered`) and whether [`Self::x0_root`] is compared
    /// at all.
    pub pin: PinMode,
    /// **WHICH MODULE OF THE STACK THIS PROOF IS TO BE CHECKED UNDER.**
    ///
    /// `zkml_verify_file --expect` sets its EFFECTIVE FLAG BUNDLE from this
    /// field ([`crate::profile::Profile::defaults`], resolved by
    /// `zkml_reduction::privacy_profile::adopt`), so every existing arm screen
    /// keeps working unchanged — the profile is only where the bundle comes
    /// from. **The file wins over the shell**, and a shell profile that
    /// disagrees is refused by name rather than overruled in silence.
    ///
    /// # `Layout` or `Soundness`?
    ///
    /// **`Soundness`**, on version 3's and version 16's grounds verbatim: the
    /// bump changes what an ACCEPTING VERIFIER ESTABLISHES, not merely how the
    /// bytes are laid out. An auditor at `open` and an auditor at
    /// `private-weights` run different arguments over the same `.zkp` — one
    /// demands the plaintext cast / wide-exp / requant reveals and REFUSES the
    /// committed shapes, the other demands the committed arguments (each with
    /// its own lookup, its own commitments and its own openings) and refuses
    /// the reveals. A v4 file cannot express either demand; it left the choice
    /// to whatever was in the auditor's shell, so for the closed-weights class
    /// a v4 expectation establishes nothing about which protocol was checked.
    ///
    /// The objection is real and loses the same way version 10's did: *"the
    /// arm screens already shipped, so the verifier's behaviour has not
    /// changed."* It has not — but a protocol version governs ARTEFACTS, and no
    /// v4 artefact could carry the demand. An expectation whose answer to "which
    /// protocol am I checking?" is "ask the operator" is not an auditor input.
    ///
    /// It is also why this is not a FLOOR like [`Self::min_pcs_queries`]. There
    /// is no ordering on profiles: `private-weights` is not "more" than `open`,
    /// it is a different statement, so the comparison is equality and the
    /// refusal names both sides.
    pub profile: crate::profile::Profile,
    pub dims: Dims,
    pub rope: RopeStatement,
    /// See the module docs: bound, but per-INPUT.
    pub x0_root: Root,
    pub x0_frac: u32,
    pub w_unemb_root: Root,
    /// The unembedding's LEAF EXPONENT — an (I) trust boundary of exactly the
    /// [`LeafFracs`] kind, and the SCALE of the revealed logits row the output
    /// claim is read off. An auditor that pins the roots but not this has pinned
    /// which weights ran and not what their numbers mean.
    pub w_unemb_frac: u32,
    /// **THE MODEL'S EMBEDDING TABLE**, `dm × vocab` row-major. Derived exactly
    /// like [`Self::w_unemb_root`]: commit the auditor's own copy.
    pub w_embed_root: Root,
    /// **THE PROMPT THE AUDITOR IS ASKING ABOUT** — `Some`, `2^dims.n_s_vars` ids
    /// — **or `None`, THE AUDITOR ASKING NOT TO KNOW.**
    ///
    /// `Some` is the field that makes the file worth holding: everything else
    /// pins WHICH MODEL, this pins WHICH RUN. It is checked by equality here and
    /// SPENT by the reduction (`verify_embed_gather` derives the gather's one-hot
    /// factor from the statement's copy), so agreeing here and disagreeing there
    /// is not possible.
    ///
    /// `None` is the private-prompt pin, and it is a REQUIREMENT rather than an
    /// omission: it demands a statement that names no prompt AND whose `x0`
    /// commitment hides. It is the third instance of the mutual exclusivity
    /// `PinMode` records — an expectation works by recognising, a hiding
    /// commitment cannot be recognised — and it is resolved the same way, per
    /// field. What such a file still pins is the whole model, `prompt_len` and
    /// the whole `response`; what it establishes about the input is only that `x0`'s rows
    /// are rows of the pinned embedding table.
    ///
    /// **Both mismatches are refused by name.** `Some` against a private
    /// statement means the auditor was handed a proof that cannot answer its
    /// question; `None` against a public statement means the prover published
    /// what the auditor asked to be kept — the direction that matters.
    pub token_ids: Option<Vec<u32>>,
    /// **THE RESPONSE THE AUDITOR IS BEING SHOWN**, and where it starts.
    ///
    /// Unlike every other field, an auditor does not derive these from the
    /// checkpoint — they are the CLAIM being made to it ("this prompt, fed to
    /// this model, produces THESE tokens"), and the proof is what establishes
    /// the claim. Pinning them here is what turns "the proof is internally
    /// consistent" into "the proof is about the response I was shown". This is
    /// the point of the whole exercise: `response` is where the auditor says
    /// *this is the text I was given*.
    ///
    /// Compared by EQUALITY, whole, and refused by name — a statement whose
    /// response differs at one position is a proof about a different run.
    pub prompt_len: u32,
    pub response: Vec<u32>,
    /// **THE EOS SET THE AUDITOR LICENSED**, and the only reason a span may end
    /// before the window end.
    ///
    /// Same class as [`Self::response`]: not a property of the checkpoint but
    /// the auditor's own parameter, compared by EQUALITY and refused by name. It
    /// has to be pinned here and not merely screened in the statement, because
    /// the statement's own copy is what the rule is evaluated against — a prover
    /// free to write its own set could name the token it wanted to stop on and
    /// satisfy the rule trivially. Empty pins "the span must fill the window".
    pub eos_ids: Vec<u32>,
    /// A FLOOR, not a pin. More Ligero columns is more soundness, so a statement
    /// above the auditor's floor is fine; the protocol's own
    /// [`crate::sound_inference::MIN_PCS_QUERIES`] still applies underneath.
    ///
    /// **This is the ONLY knob an auditor needs for soundness LEVEL, and there is
    /// deliberately no companion "which regime am I accepting" field.** The
    /// regime is a property of the ANALYSIS, not of the bytes: the same `T = 40`
    /// proof is `2^-16.6` or `2^-40` depending on which proximity theorem you
    /// assert, and both auditors run identical code over identical bytes. A field
    /// would be config for a value that never reaches the verifier. What an
    /// auditor actually needs is the `T` → bits mapping so it can set THIS number
    /// meaningfully, and that table is on
    /// [`crate::sound_inference::MIN_PCS_QUERIES`]: **40 → 17 bits, 100 → 41.5,
    /// 241 → 100, all conjecture-free at rate ½.** The default is 40, i.e. 17
    /// bits — an auditor that wants a cryptographic level must say so here.
    ///
    /// (An auditor wanting to RECORD "accepted under the capacity conjecture" for
    /// governance provenance wants an audit-log entry, not an input field; this
    /// file is a verification input.)
    pub min_pcs_queries: usize,
    /// In LAYER order, layer 0 first — the same order the statement uses.
    pub layers: Vec<LayerExpectation>,
    /// The auditor-held version record (spec v1.3.1 S-V): `None` = a pre-v1.3
    /// file, which means version 2 at GF(p^2); every v1.3 tool writes `Some`.
    pub stmt: Option<crate::statement_v13::StatementVersion>,
    /// The auditor-held layer design (new-design arguments in place of the
    /// port's): `None` = the port. Only with a version-3 record.
    pub design: Option<crate::statement_v13::LayerDesign>,
    /// Version 4 only (spec 11.1, 11.4): the proof-end pins, after the design
    /// record. `None` at every other version; `Some` exactly at version 4.
    pub v4: Option<V4Pins>,
}

/// Magic of the version-4 pin block of an expectation file.
pub const V4_PINS_MAGIC: &[u8; 8] = b"FASRXP14";

/// **THE VERSION-4 PINS** the auditor holds beside the statement record
/// (`SB14` carries `n_g` and the design): the C2' mode of every opening, the
/// proof shape, and the 2 root records the proof must repeat (spec 11.4 (e)).
///
/// Mode 0: both roots are functions of public data (the weights; the auditor's
/// own prompt embedding) and are pinned; the verifier refuses a differing
/// `MR14` by name. Mode 7: the roots are the prover's own, new per proof, so
/// the pinned roots are 32 zero bytes and only the fields are compared.
/// Bytes: `FASRXP14 || u8 mode || u32 batch || u32 seq || u32 layers ||
/// MR14 (53) || BR14 (53)`, little-endian.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct V4Pins {
    /// 0 (open) or 7 (private), the C2' mode of every opening and of `O_end`.
    pub mode: u8,
    /// `(B, S, L)` of the registered proof-end layout `PE(B, S, L)`.
    pub shape: (u32, u32, u32),
    pub model: crate::statement_v14::RootRecord,
    pub boundary: crate::statement_v14::RootRecord,
}

impl V4Pins {
    pub fn bytes(&self) -> Vec<u8> {
        let mut b = V4_PINS_MAGIC.to_vec();
        b.push(self.mode);
        for x in [self.shape.0, self.shape.1, self.shape.2] {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b.extend_from_slice(&self.model.bytes());
        b.extend_from_slice(&self.boundary.bytes());
        b
    }

    /// Total. Refuses a mode outside {0, 7}, records of the wrong kind or with
    /// another mode, a zero shape, a mode-7 root that is not zero, and a
    /// mode-0 root that is zero.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, WireError> {
        use crate::statement_v14::{RootKind, RootRecord, MODE_7, MODE_OPEN, ROOT_RECORD_LEN};
        let mut r = Reader::new(buf);
        if r.take(8)? != &V4_PINS_MAGIC[..] {
            return Err(WireError::BadFraming);
        }
        let mode = r.u8()?;
        let shape = (r.u32()?, r.u32()?, r.u32()?);
        let model = RootRecord::from_bytes(r.take(ROOT_RECORD_LEN)?)?;
        let boundary = RootRecord::from_bytes(r.take(ROOT_RECORD_LEN)?)?;
        r.finish()?;
        let zero = |x: &RootRecord| x.root == [0u8; 32];
        let ok = (mode == MODE_OPEN || mode == MODE_7)
            && shape.0 >= 1
            && shape.1 >= 1
            && shape.2 >= 1
            && model.kind == RootKind::Model
            && boundary.kind == RootKind::Boundary
            && model.mode == mode
            && boundary.mode == mode
            && if mode == MODE_7 { zero(&model) && zero(&boundary) } else { !zero(&model) && !zero(&boundary) };
        if !ok {
            return Err(WireError::BadFraming);
        }
        Ok(V4Pins { mode, shape, model, boundary })
    }
}

/// **THE MODEL OWNER'S PUBLISHED REGISTRATION** — the per-MODEL half of an
/// expectation, for a model whose weights nobody outside may see.
///
/// Route 2 of `docs/findings/model-pin-under-hiding.md`: the owner commits every
/// weight tensor ONCE with hiding and a persisted seed
/// (`zkml_proto::hide_seed`), publishes these roots, and REUSES that commitment
/// in every proof. An auditor that accepts the registration (the owner's
/// signature over it is the naming claim, verified by any detached-signature
/// tool — deliberately not here, see [`PinMode::Registered`]) can then pin WHICH
/// MODEL RAN without ever holding a weight.
///
/// # What is in it, and why each field has to be
///
/// Exactly the fields of [`ModelExpectation`] that are properties of the MODEL,
/// and no field that is a property of the RUN:
///
/// | field | derived from | why published |
/// |---|---|---|
/// | [`Self::layers`] roots, [`Self::w_unemb_root`], [`Self::w_embed_root`] | committing the owner's weights WITH the registered pad | the pin itself |
/// | [`Self::layers`] leaves, [`Self::w_unemb_frac`], [`Self::x0_frac`] | reading the exponents off those weights | `validate_exponent_rows` needs them, and they are the anchors the Δ attack moves — a few bits of format metadata per tensor, which is the disclosure §B(iii) prices |
/// | [`Self::dims`], [`Self::rope`] | the model's published configuration | shape, not secret |
///
/// `token_ids`, `prompt_len`, `response`, `x0_root` and the auditor's own policy
/// floors are NOT here: they are the auditor's, per run, and an owner that
/// supplied them would be supplying the claim as well as the model.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct ModelRegistration {
    pub dims: Dims,
    pub rope: RopeStatement,
    /// The leaf exponent of any gather of the registered embedding table — a
    /// property of the table's format, which is why an owner can publish it once
    /// while `x0_root` itself is per-prompt.
    pub x0_frac: u32,
    pub w_unemb_root: Root,
    pub w_unemb_frac: u32,
    pub w_embed_root: Root,
    /// In LAYER order, layer 0 first.
    pub layers: Vec<LayerExpectation>,
}

/// Distinct from [`EXPECT_MAGIC`] and from `wire::MAGIC`, for the same reason
/// they are distinct from each other: a registration is not an expectation (it
/// pins no run) and handing one to `--expect` must be a decode failure rather
/// than a file that silently pins nothing.
pub const REGISTRATION_MAGIC: &[u8; 8] = b"ZKMLREG1";

/// Its own version line, independent of [`EXPECT_VERSION`] and of
/// `wire::VERSION`: a registration outlives the proofs made against it, so it
/// must not be re-issued (which means re-committing, which means a new root and
/// a link proof) because an unrelated layout moved.
pub const REGISTRATION_VERSION: u32 = 1;

impl ModelRegistration {
    /// `REGISTRATION_MAGIC | REGISTRATION_VERSION | fields`, canonical and
    /// deterministic — it is what an owner signs.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Vec::new();
        w.extend_from_slice(REGISTRATION_MAGIC);
        wire::put_u32(&mut w, REGISTRATION_VERSION);
        self.dims.put(&mut w);
        self.rope.put(&mut w);
        wire::put_u32(&mut w, self.x0_frac);
        wire::put_arr32(&mut w, &self.w_unemb_root);
        wire::put_u32(&mut w, self.w_unemb_frac);
        wire::put_arr32(&mut w, &self.w_embed_root);
        wire::put_vec(&mut w, &self.layers, |w, l| {
            l.roots.put(w);
            l.leaves.put(w);
        });
        w
    }

    /// Inverse of [`Self::to_bytes`], and TOTAL like every decoder in this file.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, WireError> {
        let mut r = Reader::new(buf);
        if r.take(8)? != &REGISTRATION_MAGIC[..] {
            return Err(WireError::BadFraming);
        }
        if r.u32()? != REGISTRATION_VERSION {
            return Err(WireError::BadFraming);
        }
        let out = ModelRegistration {
            dims: Dims::get(&mut r)?,
            rope: RopeStatement::get(&mut r)?,
            x0_frac: r.u32()?,
            w_unemb_root: r.arr32()?,
            w_unemb_frac: r.u32()?,
            w_embed_root: r.arr32()?,
            layers: r.vec(|r| {
                Ok(LayerExpectation { roots: LayerRoots::get(r)?, leaves: LeafFracs::get(r)? })
            })?,
        };
        r.finish()?;
        Ok(out)
    }

    /// The expectation an auditor holding this registration and its own
    /// `(token_ids, prompt_len, response)` pins with.
    ///
    /// The model half comes from here; the RUN half and both policy floors are
    /// the auditor's arguments, which is the whole division of labour Route 2
    /// rests on. [`ModelExpectation::x0_root`] is left zero and is not compared
    /// under [`PinMode::Registered`] — see [`ModelExpectation::check`].
    #[allow(clippy::too_many_arguments)]
    pub fn expectation(
        &self,
        min_soundness_epoch: u32,
        min_pcs_queries: usize,
        // THE AUDITOR'S, not the registration's. A registration is about the
        // MODEL and a profile is about the RUN — `private-weights` and
        // `private-prompt` share a registration, and it is the auditor who says
        // which of the two it is being shown.
        profile: crate::profile::Profile,
        token_ids: Option<Vec<u32>>,
        prompt_len: u32,
        response: Vec<u32>,
        eos_ids: Vec<u32>,
    ) -> ModelExpectation {
        ModelExpectation {
            min_soundness_epoch,
            pin: PinMode::Registered,
            profile,
            dims: self.dims,
            rope: self.rope.clone(),
            x0_root: [0u8; 32],
            x0_frac: self.x0_frac,
            w_unemb_root: self.w_unemb_root,
            w_unemb_frac: self.w_unemb_frac,
            w_embed_root: self.w_embed_root,
            token_ids,
            prompt_len,
            response,
            eos_ids,
            min_pcs_queries,
            layers: self.layers.clone(),
            stmt: None,
            design: None,
            v4: None,
        }
    }
}

fn hx(r: &Root) -> String {
    r[..6].iter().map(|b| format!("{b:02x}")).collect::<String>() + "…"
}

fn roots_eq(l: usize, what: &str, want: &[Root], got: &[Root]) -> Result<(), String> {
    if want.len() != got.len() {
        return Err(format!(
            "layers[{l}].roots.{what}: expectation has {} root(s), statement has {}",
            want.len(),
            got.len()
        ));
    }
    for (h, (w, g)) in want.iter().zip(got).enumerate() {
        if w != g {
            return Err(format!(
                "layers[{l}].roots.{what}[{h}]: expectation {}, statement {}",
                hx(w),
                hx(g)
            ));
        }
    }
    Ok(())
}

fn root_eq(l: usize, what: &str, want: &Root, got: &Root) -> Result<(), String> {
    if want != got {
        return Err(format!(
            "layers[{l}].roots.{what}: expectation {}, statement {}",
            hx(want),
            hx(got)
        ));
    }
    Ok(())
}

impl ModelExpectation {
    /// **THE SCREEN.** Does `s` describe the model this expectation pins?
    ///
    /// `Err` names the FIELD that disagrees, because "REFUSED" alone leaves an
    /// auditor unable to tell a wrong model from a wrong expectation file.
    ///
    /// Pure comparison: allocates nothing proportional to the dims, absorbs
    /// nothing, and is safe to run before
    /// [`SoundInferenceStatement::shape_ok`] or after it.
    /// **REPLACE THIS EXPECTATION'S WEIGHT ROOTS WITH THE STATEMENT'S**, AFTER
    /// a rotation chain has established that each one is reachable from the
    /// registered root by verified same-tensor links
    /// (`zkml_reduction::commitment_link::walk_chain`, called by
    /// `zkml_verify_file --links`). Rebuilding the expectation this way is sound
    /// ONLY because the walk proved each step: every root below is one the
    /// registered root reaches, so the substitution is the conclusion of an
    /// argument and not an assumption.
    ///
    /// **ROOTS ONLY, and that is the whole contract.** Every other pinned field —
    /// dims, rope, the leaf exponents, the prompt, the completion, both policy
    /// floors — is untouched and still compared by [`Self::check`]: a rotation
    /// changes the COMMITMENT, never the model's shape or its numbers. A version
    /// of this that also adopted `leaves` or `dims` would let a chain launder a
    /// different model past a registration, and it lives HERE, beside the type
    /// and its fixtures, rather than as a private `fn` of a binary — which is
    /// where it was, with no gate of its own, until the red team noted that a
    /// mutation adding two lines to it passed every test in the tree
    /// ([`tests::the_chain_adopts_the_roots_and_nothing_else`]).
    ///
    /// **ORDERING, and it is load-bearing.** The walk runs BEFORE `check`,
    /// because `check` compares the statement's roots to the expectation's and a
    /// rotated commitment is SUPPOSED to differ. It is therefore handed
    /// `stmt.pcs_queries` before `check` has applied `min_pcs_queries` — safe as
    /// composed (a short `T` is refused a moment later, either way), but the
    /// safety is the COMPOSITION's and not the walk's: a caller that adopted
    /// roots without running `check` afterwards would have pinned nothing at all.
    pub fn adopt_walked_roots(&mut self, s: &SoundInferenceStatement) {
        self.w_unemb_root = s.w_unemb_root;
        self.w_embed_root = s.w_embed_root;
        for (le, ls) in self.layers.iter_mut().zip(&s.layers) {
            le.roots = ls.roots.clone();
        }
    }

    pub fn check(&self, s: &SoundInferenceStatement) -> Result<(), String> {
        // FIRST, and not against `s`: "may this program be the one checking?"
        // precedes every question about the model. The right-hand side is a
        // compile-time constant of the verifying binary, so a prover cannot reach
        // it.
        if wire::SOUNDNESS_EPOCH < self.min_soundness_epoch {
            return Err(format!(
                "min_soundness_epoch: the auditor requires a verifier at protocol epoch {}, \
                 this one is at {} (wire v{})",
                self.min_soundness_epoch,
                wire::SOUNDNESS_EPOCH,
                wire::VERSION
            ));
        }
        if s.pcs_queries < self.min_pcs_queries {
            return Err(format!(
                "pcs_queries: the auditor's floor is {}, the statement offers {}",
                self.min_pcs_queries, s.pcs_queries
            ));
        }
        // **HIDING AND THIS FILE ARE MUTUALLY EXCLUSIVE ON THE SAME COMMITMENT**,
        // by definition rather than by defect, and it is said HERE — before any
        // root comparison — so that the auditor is told which of the two it asked
        // for rather than being shown a root mismatch it cannot explain.
        //
        // Every root below is pinned by RE-DERIVING it: `zkml_expect_from_model`
        // commits the auditor's own copy of each tensor with the same PCS
        // parameters and never opens a `.zkp`. The mechanism works by RECOGNISING
        // a commitment. A hiding commitment absorbs fresh OS entropy per
        // commitment, so the prover's root and the auditor's root over the same
        // tensor differ every time, and the comparison could only ever fail. "Hide
        // what is in this commitment" and "prove this commitment holds the tensor
        // I already have" are opposite requests; no flag reconciles them.
        //
        // Which is why the policy is per CLASS. This file pins the weights AND
        // `x0`, so both bits collide with it — but a proof that hides only one
        // class is refused for that class alone, with the other still pinned,
        // which is the whole point of the mask.
        //
        // …AND UNDER [`PinMode::Registered`] THE SAME SENTENCE RUNS BACKWARDS.
        // The roots below did not come from the auditor's weights — there are
        // none — they came from the owner's registration, which publishes the
        // HIDING roots of one commitment that every proof reuses. So a statement
        // with OPEN weight commitments cannot be the one the registration is
        // about: its roots are of a differently shaped object, and comparing them
        // would refuse for a reason ("these digests differ") that hides the real
        // one ("you sent me an open-weights proof against a closed-weights
        // registration"). Named, like its twin.
        match (self.pin, s.hiding.weights()) {
            (PinMode::Derived, true) => {
                return Err(
                    "hiding.weights: this proof's weight commitments are HIDING, and this \
                     expectation pins a model by re-deriving its roots and recognising them. A \
                     hidden root is fresh entropy and cannot be recognised, so an auditor holding \
                     this file cannot establish WHICH MODEL RAN — closed weights need a \
                     REGISTERED expectation (`PinMode::Registered`, from the owner's published \
                     registration), not a root comparison against your own checkpoint. Verify \
                     without an expectation, or ask the prover for a proof with open weight \
                     commitments."
                        .to_string(),
                );
            }
            (PinMode::Registered, false) => {
                return Err(
                    "hiding.weights: this expectation pins REGISTERED roots, and a registered \
                     root is a HIDING root — that is what lets an owner publish it without \
                     disclosing the weights. This proof's weight commitments are OPEN, so it \
                     cannot be a proof against that registration whatever its digests say. Use \
                     a re-derived expectation for an open-weights proof."
                        .to_string(),
                );
            }
            _ => {}
        }
        // **A REGISTERED PIN UNDER `open` IS INCOHERENT, NOT MERELY WEAK.**
        //
        // A registered root is a HIDING root — that is what lets an owner publish
        // it without disclosing the weights — and `Profile::Open` is the one
        // profile that commits NO reveal family: cast, wide-exp, requant,
        // `mlp.h`, the three Bf16 sites and perm are all plaintext in an `open`
        // proof. `Profile::PrivateWeights`' own doc says why that combination is
        // not a cheaper closed-weights run: *"hiding alone does NOT close them …
        // the two halves ship together or neither is worth setting."*
        // `docs/findings/activation-reveal-extracts-weights.md` measures the open
        // half at 79 % of the checkpoint from TWO honest proofs and
        // `ligero-column-extraction-attack.md` at all of it from 568. So a
        // `VERIFIED … BOUND` verdict from an `open` registered expectation would
        // say "this is the owner's registered model" about a proof that hands the
        // reader the checkpoint — and the auditor would have no way to tell,
        // because `Open` compares no declared `HidingPolicy` at all (the clause
        // below is scoped to private profiles, deliberately: see its own note).
        //
        // Refused HERE, after the `PinMode`/`hiding.weights` pair above and
        // before the equality clause below. Not by arming that equality at
        // `open`, which is the wrong shape: it would pre-empt the `hiding.weights`
        // refusal under `PinMode::Derived`, whose sentence ("an expectation pins
        // by RECOGNISING a re-derived root, and a hidden root is fresh entropy")
        // is better than "your profile differs" and is the one four gates and the
        // whole record are written against.
        //
        // Keyed on "does this profile hide the weights", not on the name `open`:
        // `private-prompt-open` has open weight commitments too, so a registered
        // (hiding) root can never be its proof's root. Identical at `open`.
        if self.pin == PinMode::Registered && !self.profile.hiding().0 {
            if self.profile != crate::profile::Profile::Open {
                return Err(format!(
                    "profile: a REGISTERED expectation under `{}` pins nothing that profile's \
                     proofs can carry. A registered root is a HIDING root, and `{}` proofs \
                     commit the weights OPENLY — the weights are public by choice there, so \
                     the auditor pins them by re-deriving the roots from its own copy. Produce a \
                     re-derived expectation (no `--registered`) under the same profile.",
                    self.profile.name(),
                    self.profile.name()
                ));
            }
            return Err(
                "profile: a REGISTERED expectation under the `open` profile establishes nothing \
                 about the weights. A registered root is a HIDING root, and `open` is the \
                 profile whose proofs publish every reveal family — cast, wide-exp, requant, \
                 `mlp.h`, the three Bf16 sites, perm — which is the channel that reconstructs \
                 the checkpoint bit-exactly from HONEST proofs. Hiding the commitments while \
                 revealing the activations is not a cheaper closed-weights run; it is an open \
                 run wearing a closed label, and a `BOUND` verdict on it would say the opposite \
                 of what is true. Produce the expectation under `private-weights` or \
                 `private-prompt` (`ZKML_PRIVACY_PROFILE`), against a proof that ran there."
                    .to_string(),
            );
        }
        // **WHICH MODULE OF THE STACK — before every question about the model.**
        // The profile decides which reveal families are committed and which
        // commitments hide; the arm screens downstream already refuse a proof
        // whose SHAPE disagrees with the reader's flags, but they refuse it with
        // a shape message, and an auditor shown "requant arm mismatch" cannot
        // tell a wrong proof from a wrong profile. So the one consequence that
        // IS visible in the statement is checked here, by name, in both
        // directions: `hiding` is a declared `HidingPolicy` byte and the profile
        // fixes it (`Profile::hiding`).
        //
        // **ONLY UNDER A PRIVATE PROFILE, and that is not timidity.** Under
        // `open` the two clauses immediately below already name the collision
        // exactly — `hiding.weights` under `PinMode::Derived` says that an
        // expectation pins by RECOGNISING a re-derived root and a hidden root is
        // fresh entropy, which is a better sentence than "your profile differs"
        // and is the one the record (`LIGERO_HIDING_STATUS.md`,
        // `model-pin-under-hiding.md` §A.2) is written against. What those
        // clauses cannot express is the OTHER direction: nothing in a v4
        // expectation could say "I REQUIRE a proof that hides", because nothing
        // in it knew it was a closed-weights auditor. That is what a private
        // profile says, and it is where this clause speaks.
        // The activation class (`HidingPolicy::ACTIVATIONS`, issue #99) is part
        // of the same equality: the bundle fixes it as it fixes the other two.
        let want = (self.profile.hiding(), self.profile.hides_activations());
        let got = ((s.hiding.weights(), s.hiding.x0()), s.hiding.activations());
        if self.profile != crate::profile::Profile::Open && want != got {
            let cls = |((w, x), a): ((bool, bool), bool)| {
                let base = match (w, x) {
                    (false, false) => "nothing".to_string(),
                    (true, false) => "the WEIGHT commitments".to_string(),
                    (false, true) => "the `x0` commitment".to_string(),
                    (true, true) => "the WEIGHT commitments and `x0`".to_string(),
                };
                if a { format!("{base} plus the fused wide-exp ACTIVATION column") } else { base }
            };
            return Err(format!(
                "profile: this expectation is to be checked under `{}`, whose proofs hide {};                  this proof hides {}. A profile is not a floor and there is no ordering on                  profiles — `{}` and the proof's are different statements, proved and checked                  by different arguments — so this is an equality and not a downgrade. Verify                  with the expectation produced under the profile the prover ran, or ask the                  prover for a `{}` proof.",
                self.profile.name(),
                cls(want),
                cls(got),
                self.profile.name(),
                self.profile.name(),
            ));
        }
        // **THE PROMPT ARM, DECIDED BEFORE ANY COMPARISON.** Derived from the two
        // `Option`s and from nothing else — not from `ZKML_PRIVATE_PROMPT`, which
        // is the prover's knob and is not read on this side of the boundary.
        match (self.token_ids.is_some(), s.token_ids.is_some()) {
            (true, false) => {
                return Err(
                    "token_ids: this expectation pins a PROMPT, and this statement names none \
                     (`wire` v19's private-prompt arm). The proof cannot answer the question \
                     this file asks — it establishes only that `x0`'s rows are rows of the \
                     pinned embedding table, not which rows. Verify against a private-prompt \
                     expectation (`zkml_expect_from_model --private-prompt`), or ask the prover \
                     for a public-prompt proof."
                        .to_string(),
                );
            }
            (false, true) => {
                return Err(
                    "token_ids: this expectation asks for a PRIVATE prompt, and this statement \
                     spells the prompt out in the clear. That is the refusal that matters: a \
                     prover has published exactly what the auditor asked to be kept. (Note that \
                     it is also the weaker direction to get wrong — accepting here would make \
                     the private-prompt pin advisory.)"
                        .to_string(),
                );
            }
            (false, false) => {
                // The private arm. `shape_ok` already refuses `None` without
                // `hiding.x0`; restated here so an auditor holding THIS file gets
                // the reason in its own vocabulary rather than a bare shape
                // refusal, and so the two cannot drift apart silently.
                if !s.hiding.x0() {
                    return Err(
                        "hiding.x0: this expectation asks for a private prompt, and this \
                         statement's `x0` commitment does NOT hide. A recognisable `x0_root` is \
                         a dictionary oracle on the prompt — anyone who guesses it confirms it \
                         exactly, which is how this very file pins a run on the public arm."
                            .to_string(),
                    );
                }
            }
            // The public arm: unchanged, including the refusal below.
            (true, true) => {
                // ONLY A RE-DERIVED PIN RECOGNISES `x0_root`. A REGISTERED one
                // does not pin it at all (a closed-weights auditor has no table
                // to embed the prompt with), and since 2026-10-02 (issue #99,
                // D1) `private-weights` HIDES `x0` — its rows are rows of the
                // private embedding table — so refusing here under
                // `Registered` would refuse every honest closed-weights proof.
                if s.hiding.x0() && self.pin == PinMode::Derived {
                    return Err(
                        "hiding.x0: this proof's `x0` commitment is HIDING (`ZKML_HIDE` \
                         includes `x0`), and this file pins `x0_root` by committing the auditor's \
                         own copy of the layer-0 input. A hidden root cannot be recognised. (Note that hiding `x0` buys no prompt \
                         privacy on its own while `token_ids` is a plaintext statement field — \
                         see `SoundInferenceStatement`.)"
                            .to_string(),
                    );
                }
            }
        }
        if s.dims != self.dims {
            return Err(format!(
                "dims: expectation {:?}, statement {:?}",
                self.dims, s.dims
            ));
        }
        if s.rope != self.rope {
            return Err(format!(
                "rope: expectation {:?}, statement {:?}",
                self.rope, s.rope
            ));
        }
        // **`x0_root` IS NOT PINNED UNDER `Registered`, and that is the route's
        // design and not a gap.** This field is derived by EMBEDDING the prompt —
        // `x0 = E[ids]` — which an auditor with no copy of `E` cannot do, and
        // which the registration cannot publish because it is per-RUN. What binds
        // `x0` there is the argument rather than the file: `verify_embed_gather`
        // reduces the layer-0 claim to a gather of the PINNED `token_ids` out of
        // the commitment at the PINNED `w_embed_root`, both of which are still
        // compared below. `docs/findings/model-pin-under-hiding.md` §B, Route 2's
        // second table row; §D.5 is the standing request to confirm it, and the
        // thing to confirm is exactly this comment.
        if self.pin == PinMode::Derived && self.token_ids.is_some() && s.x0_root != self.x0_root {
            return Err(format!(
                "x0_root: expectation {}, statement {}",
                hx(&self.x0_root),
                hx(&s.x0_root)
            ));
        }
        if s.x0_frac != self.x0_frac {
            return Err(format!(
                "x0_frac: expectation {}, statement {}",
                self.x0_frac, s.x0_frac
            ));
        }
        if s.w_unemb_root != self.w_unemb_root {
            return Err(format!(
                "w_unemb_root: expectation {}, statement {}",
                hx(&self.w_unemb_root),
                hx(&s.w_unemb_root)
            ));
        }
        if s.w_unemb_frac != self.w_unemb_frac {
            return Err(format!(
                "w_unemb_frac: expectation {}, statement {}",
                self.w_unemb_frac, s.w_unemb_frac
            ));
        }
        if s.w_embed_root != self.w_embed_root {
            return Err(format!(
                "w_embed_root: expectation {}, statement {}",
                hx(&self.w_embed_root),
                hx(&s.w_embed_root)
            ));
        }
        // THE PROMPT. Named position-by-position, because "the tokens differ" is
        // not an answer an auditor can act on when the sequence is 2048 long.
        if let (Some(want), Some(got)) = (&self.token_ids, &s.token_ids) {
            if got.len() != want.len() {
                return Err(format!(
                    "token_ids: expectation has {} id(s), statement has {}",
                    want.len(),
                    got.len()
                ));
            }
            if let Some((i, (w, g))) =
                want.iter().zip(got).enumerate().find(|(_, (w, g))| w != g)
            {
                return Err(format!("token_ids[{i}]: expectation {w}, statement {g}"));
            }
        }
        if s.prompt_len != self.prompt_len {
            return Err(format!(
                "prompt_len: expectation {}, statement {}",
                self.prompt_len, s.prompt_len
            ));
        }
        if s.response.len() != self.response.len() {
            return Err(format!(
                "response: expectation pins {} token(s), statement claims {}",
                self.response.len(),
                s.response.len()
            ));
        }
        if let Some((i, (w, g))) =
            self.response.iter().zip(&s.response).enumerate().find(|(_, (w, g))| w != g)
        {
            return Err(format!("response[{i}]: expectation {w}, statement {g}"));
        }
        // **THE EOS SET, BY NAME.** The stop rule is evaluated against the
        // STATEMENT's copy, so an unpinned set is a set the prover chose: name
        // the token you wanted to stop on and the rule is satisfied. Order is
        // part of the pin — the set is small, the auditor writes it, and a
        // canonical order costs nothing next to a codec that has to sort.
        if s.eos_ids != self.eos_ids {
            return Err(format!(
                "eos_ids: expectation {:?}, statement {:?}",
                self.eos_ids, s.eos_ids
            ));
        }
        if s.layers.len() != self.layers.len() {
            return Err(format!(
                "layers: expectation pins {} layer(s), statement has {}",
                self.layers.len(),
                s.layers.len()
            ));
        }
        for (l, (want, got)) in self.layers.iter().zip(&s.layers).enumerate() {
            roots_eq(l, "wq", &want.roots.wq, &got.roots.wq)?;
            roots_eq(l, "wo", &want.roots.wo, &got.roots.wo)?;
            roots_eq(l, "wk", &want.roots.wk, &got.roots.wk)?;
            roots_eq(l, "wv", &want.roots.wv, &got.roots.wv)?;
            root_eq(l, "gate", &want.roots.gate, &got.roots.gate)?;
            root_eq(l, "up", &want.roots.up, &got.roots.up)?;
            root_eq(l, "down", &want.roots.down, &got.roots.down)?;
            // THE Δ ATTACK LANDS HERE. Leaf fracs are the only anchors mapping
            // committed integers to reals; shifting all of them (and the declared
            // exponents with them) leaves every equality row satisfied.
            if want.leaves != got.leaves {
                return Err(format!(
                    "layers[{l}].leaves: expectation {:?}, statement {:?}",
                    want.leaves, got.leaves
                ));
            }
        }
        Ok(())
    }

    /// `EXPECT_MAGIC | EXPECT_VERSION | fields`, canonical and deterministic.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Vec::new();
        w.extend_from_slice(EXPECT_MAGIC);
        wire::put_u32(&mut w, EXPECT_VERSION);
        wire::put_u32(&mut w, self.min_soundness_epoch);
        wire::put_u32(&mut w, match self.pin {
            PinMode::Derived => 0,
            PinMode::Registered => 1,
        });
        wire::put_u32(&mut w, match self.profile {
            crate::profile::Profile::Open => 0,
            crate::profile::Profile::PrivateWeights => 1,
            crate::profile::Profile::PrivatePrompt => 2,
            crate::profile::Profile::PrivatePromptOpen => 3,
        });
        self.dims.put(&mut w);
        self.rope.put(&mut w);
        wire::put_arr32(&mut w, &self.x0_root);
        wire::put_u32(&mut w, self.x0_frac);
        wire::put_arr32(&mut w, &self.w_unemb_root);
        wire::put_u32(&mut w, self.w_unemb_frac);
        wire::put_arr32(&mut w, &self.w_embed_root);
        match &self.token_ids {
            Some(ids) => {
                wire::put_u8(&mut w, 1);
                wire::put_vec(&mut w, ids, |w, x| wire::put_u32(w, *x));
            }
            None => wire::put_u8(&mut w, 0),
        }
        wire::put_u32(&mut w, self.prompt_len);
        wire::put_vec(&mut w, &self.response, |w, x| wire::put_u32(w, *x));
        wire::put_vec(&mut w, &self.eos_ids, |w, x| wire::put_u32(w, *x));
        wire::put_usize(&mut w, self.min_pcs_queries);
        wire::put_vec(&mut w, &self.layers, |w, l| {
            l.roots.put(w);
            l.leaves.put(w);
        });
        // The version record trails the pre-v1.3 layout; absent in a pre-v1.3 file.
        if let Some(sv) = &self.stmt {
            wire::put_bytes(&mut w, &sv.bytes());
            // The layer design trails the version record; absent = the port.
            if let Some(d) = &self.design {
                wire::put_bytes(&mut w, &d.bytes());
                // Version 4 only: the pin block trails the design record.
                if let Some(p) = &self.v4 {
                    wire::put_bytes(&mut w, &p.bytes());
                }
            }
        }
        w
    }

    /// Inverse of [`Self::to_bytes`]. TOTAL, like every other decoder here:
    /// truncation, bad magic, an unknown version and trailing bytes all return
    /// `Err` rather than panicking or allocating on an unvalidated length.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, WireError> {
        let mut r = Reader::new(buf);
        if r.take(8)? != &EXPECT_MAGIC[..] {
            return Err(WireError::BadFraming);
        }
        if r.u32()? != EXPECT_VERSION {
            return Err(WireError::BadFraming);
        }
        let out = ModelExpectation {
            min_soundness_epoch: r.u32()?,
            // TOTAL, like every other decoder here: an unknown mode is a decode
            // failure and not a fall-through to `Derived`. A file asking for a
            // pin this program does not implement must not be answered with a
            // different pin.
            pin: match r.u32()? {
                0 => PinMode::Derived,
                1 => PinMode::Registered,
                _ => return Err(WireError::BadFraming),
            },
            // TOTAL, like `pin` above: an unknown profile is a decode failure,
            // not a fall-through to `Open`. A file asking to be checked under a
            // module this program does not have must not be answered with a
            // different one.
            profile: match r.u32()? {
                0 => crate::profile::Profile::Open,
                1 => crate::profile::Profile::PrivateWeights,
                2 => crate::profile::Profile::PrivatePrompt,
                3 => crate::profile::Profile::PrivatePromptOpen,
                _ => return Err(WireError::BadFraming),
            },
            dims: Dims::get(&mut r)?,
            rope: RopeStatement::get(&mut r)?,
            x0_root: r.arr32()?,
            x0_frac: r.u32()?,
            w_unemb_root: r.arr32()?,
            w_unemb_frac: r.u32()?,
            w_embed_root: r.arr32()?,
            token_ids: match r.u8()? {
                0 => None,
                1 => Some(r.vec(|r| r.u32())?),
                _ => return Err(WireError::BadFraming),
            },
            prompt_len: r.u32()?,
            response: r.vec(|r| r.u32())?,
            eos_ids: r.vec(|r| r.u32())?,
            min_pcs_queries: r.usize()?,
            layers: r.vec(|r| {
                Ok(LayerExpectation { roots: LayerRoots::get(r)?, leaves: LeafFracs::get(r)? })
            })?,
            stmt: None,
            design: None,
            v4: None,
        };
        let mut out = out;
        if !r.is_empty() {
            let b = r.bytes()?;
            out.stmt = Some(crate::statement_v13::StatementVersion::from_bytes(&b)?);
        }
        if !r.is_empty() {
            let b = r.bytes()?;
            let d = crate::statement_v13::LayerDesign::from_bytes(&b)?;
            d.allowed_at(out.stmt_version()).map_err(|_| WireError::BadFraming)?;
            out.design = Some(d);
        }
        if !r.is_empty() {
            let b = r.bytes()?;
            out.v4 = Some(V4Pins::from_bytes(&b)?);
        }
        // Version 4 and its pin block go together; at every other version
        // the block does not exist.
        let is_v4 = out.stmt.as_ref().is_some_and(|s| crate::fasr_next::base_version(s.stmt_version) == crate::statement_v14::STMT_V14);
        if is_v4 != out.v4.is_some() {
            return Err(WireError::BadFraming);
        }
        if let Some(p) = &out.v4 {
            let n = out.layers.len() as u32;
            let seq = 1u32.checked_shl(out.dims.n_s_vars as u32);
            if p.shape.2 != n || seq != Some(p.shape.1) {
                return Err(WireError::BadFraming);
            }
        }
        r.finish()?;
        Ok(out)
    }

    /// The layer design this expectation fixes (absent = the port).
    pub fn layer_design(&self) -> crate::statement_v13::LayerDesign {
        self.design.unwrap_or_default()
    }

    /// The version-4 pins (`Some` exactly at version 4).
    pub fn v4_pins(&self) -> Option<&V4Pins> {
        self.v4.as_ref()
    }

    /// The version record this expectation fixes (absent = version 2, GF(p^2)).
    pub fn statement_version(&self) -> crate::statement_v13::StatementVersion {
        self.stmt.clone().unwrap_or_else(crate::statement_v13::StatementVersion::v125)
    }

    /// The statement version this expectation fixes (spec v1.3 S-V.1).
    pub fn stmt_version(&self) -> u8 {
        self.statement_version().stmt_version
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sound_inference::{DeclaredFracs, HidingPolicy, LayerStatement, SiluIndex};

    /// **THE PROFILE EVERY REGISTERED FIXTURE IS BUILT UNDER**, and it cannot be
    /// [`expectation`]'s `Open`: `check` refuses a `Registered` pin at `open`
    /// outright, because a registered root is a HIDING root and `open` is the
    /// profile whose proofs publish every reveal family. Named once, so a future
    /// gate that reaches for `e.profile` here fails loudly instead of quietly
    /// testing the incoherent configuration.
    const REG: crate::profile::Profile = crate::profile::Profile::PrivateWeights;

    fn expectation() -> ModelExpectation {
        ModelExpectation {
            min_soundness_epoch: wire::SOUNDNESS_EPOCH,
            pin: PinMode::Derived,
            profile: crate::profile::Profile::Open,
            dims: Dims {
                n_s_vars: 2,
                n_model_vars: 3,
                n_ff_vars: 4,
                n_dim_vars: 2,
                n_q_heads: 2,
                n_kv_heads: 1,
                n_vocab_vars: 5,
            },
            rope: RopeStatement {
                n_seq_vars: 2,
                n_dim_vars: 2,
                q_base: 0,
                theta_base: 500000.0,
                llama3_scaling: Some((8.0, 1.0, 4.0, 8192)),
                table_format: 1,
            },
            x0_root: [3u8; 32],
            x0_frac: 4,
            w_unemb_root: [5u8; 32],
            w_unemb_frac: 9,
            w_embed_root: [6u8; 32],
            token_ids: Some(vec![1, 2, 30, 0]),
            prompt_len: 3,
            response: vec![30, 17],
            // NON-EMPTY on purpose: an empty set is the `Default`, and a
            // wire/compare mutant that flips a field to the value the base
            // already holds is a gate that passes under its own mutant.
            eos_ids: vec![17, 29],
            min_pcs_queries: 40,
            layers: vec![LayerExpectation {
                roots: LayerRoots {
                    wq: vec![[9u8; 32], [10u8; 32]],
                    wo: vec![[11u8; 32], [12u8; 32]],
                    wk: vec![[13u8; 32]],
                    wv: vec![[14u8; 32]],
                    gate: [15u8; 32],
                    up: [16u8; 32],
                    down: [17u8; 32],
                },
                leaves: LeafFracs {
                    wq: vec![1, 2],
                    wo: vec![3, 4],
                    wk: vec![5],
                    wv: vec![6],
                    gate: 7,
                    up: 8,
                    down: 9,
                },
            }],
            stmt: None,
            design: None,
            v4: None,
        }
    }

    /// The statement an honest prover would emit for [`expectation`].
    fn agreeing_statement() -> SoundInferenceStatement {
        let e = expectation();
        SoundInferenceStatement {
            pcs_queries: e.min_pcs_queries,
            // An expectation can only be met by a proof that hides nothing — see
            // the two refusals in `check`.
            hiding: HidingPolicy::OPEN,
            dims: e.dims,
            rope: e.rope.clone(),
            x0_root: e.x0_root,
            x0_frac: e.x0_frac,
            w_unemb_root: e.w_unemb_root,
            w_unemb_frac: e.w_unemb_frac,
            w_embed_root: e.w_embed_root,
            token_ids: e.token_ids.clone(),
            prompt_len: e.prompt_len,
            response: e.response.clone(),
            eos_ids: e.eos_ids.clone(),
            logits_value: { let mut v = crate::Fe2::default(); v[0] = 7; v[1] = 11; v },
            layers: vec![LayerStatement {
                roots: e.layers[0].roots.clone(),
                leaves: e.layers[0].leaves.clone(),
                declared: DeclaredFracs::default(),
                mlp_table_inputs: vec![],
                mlp_table_outputs: vec![],
                silu_format: 0,
                silu_index: SiluIndex::default(),
            }],
        }
    }

    #[test]
    fn the_matching_statement_is_accepted() {
        assert_eq!(expectation().check(&agreeing_statement()), Ok(()));
    }

    /// Every pinned field, one at a time, and the message must NAME it. A screen
    /// that refuses without saying which field leaves an auditor unable to tell a
    /// wrong model from a wrong expectation file.
    #[test]
    fn every_pinned_field_refuses_and_names_itself() {
        type Mut = fn(&mut SoundInferenceStatement);
        let cases: [(&str, Mut); 22] = [
            ("pcs_queries", |s| s.pcs_queries -= 1),
            // THE TWO THAT ARE NOT DISAGREEMENTS. Every other case here is "you
            // ran something else"; these two are "what you ran cannot be pinned
            // by a file like this one at all", and the message has to say so
            // rather than print two unequal hex digests.
            ("hiding.weights", |s| s.hiding = HidingPolicy::new(true, false)),
            ("hiding.x0", |s| s.hiding = HidingPolicy::new(false, true)),
            ("w_unemb_frac", |s| s.w_unemb_frac += 1),
            ("w_embed_root", |s| s.w_embed_root[7] ^= 1),
            // THE PROMPT, one id at a time and the LENGTH separately: an auditor
            // that cannot tell "you ran a different prompt" from "you ran a
            // longer one" is back to reading "REFUSED".
            ("token_ids[2]", |s| s.token_ids.as_mut().expect("public arm")[2] += 1),
            ("token_ids", |s| s.token_ids.as_mut().expect("public arm").push(0)),
            ("prompt_len", |s| s.prompt_len -= 1),
            // THE RESPONSE. This is the one an operator actually reads.
            ("response[0]", |s| s.response[0] += 1),
            ("response", |s| s.response.pop().map(|_| ()).unwrap_or(())),
            // **THE STOP SET.** Unpinned it is the prover's, and a prover that
            // names the token it wanted to stop on satisfies the rule for free.
            ("eos_ids", |s| s.eos_ids.push(3)),
            ("dims", |s| s.dims.n_ff_vars += 1),
            ("rope", |s| s.rope.theta_base = 10000.0),
            ("x0_root", |s| s.x0_root[0] ^= 1),
            ("x0_frac", |s| s.x0_frac += 1),
            ("w_unemb_root", |s| s.w_unemb_root[31] ^= 1),
            ("layers", |s| s.layers.clear()),
            ("layers[0].roots.wq[1]", |s| s.layers[0].roots.wq[1][0] ^= 1),
            ("layers[0].roots.wk[0]", |s| s.layers[0].roots.wk[0][0] ^= 1),
            ("layers[0].roots.gate", |s| s.layers[0].roots.gate[0] ^= 1),
            ("layers[0].roots.down", |s| s.layers[0].roots.down[0] ^= 1),
            // THE Δ ATTACK: every leaf shifted by the same amount.
            ("layers[0].leaves", |s| {
                let f = &mut s.layers[0].leaves;
                for v in f.wq.iter_mut().chain(&mut f.wo).chain(&mut f.wk).chain(&mut f.wv) {
                    *v += 1;
                }
                f.gate += 1;
                f.up += 1;
                f.down += 1;
            }),
        ];
        for (field, mutate) in cases {
            let mut s = agreeing_statement();
            mutate(&mut s);
            let msg = expectation().check(&s).expect_err(&format!("`{field}` must be refused"));
            assert!(msg.starts_with(field), "the message must name `{field}`, got: {msg}");
        }
    }

    /// **THE PROTOCOL FLOOR.** The 19th pinned field, and the only one that cannot
    /// be exercised by mutating the statement: it is compared against
    /// [`wire::SOUNDNESS_EPOCH`], a constant of the verifying binary, which is
    /// exactly what makes it a floor a prover cannot influence. So the mutation is
    /// on the AUDITOR'S side — an expectation demanding a verifier this one is not.
    ///
    /// Written as `SOUNDNESS_EPOCH + 1` and never as a literal: an arm meaning
    /// "one past what this code offers" that spells the number stops meaning it at
    /// the next bump, silently, which is precisely how the `min_pcs_queries = 41`
    /// arm went stale when `T` moved.
    #[test]
    fn a_verifier_below_the_auditors_protocol_floor_is_refused_and_named() {
        let mut e = expectation();
        e.min_soundness_epoch = wire::SOUNDNESS_EPOCH + 1;
        let msg = e.check(&agreeing_statement()).expect_err("a stale verifier must be refused");
        assert!(
            msg.starts_with("min_soundness_epoch"),
            "the message must name the field: {msg}"
        );

        // AT the floor accepts, and so does BELOW it — the floor is a floor, and a
        // verifier newer than the auditor's policy is the good case.
        for f in [wire::SOUNDNESS_EPOCH, 0] {
            let mut e = expectation();
            e.min_soundness_epoch = f;
            assert_eq!(e.check(&agreeing_statement()), Ok(()), "floor {f}");
        }
    }

    /// **THE DERIVATION, not the number.** [`wire::SOUNDNESS_EPOCH`] is worth
    /// having only if a layout-only bump does not move it; a test that pinned `9`
    /// could notice the value changing and never whether the value is right.
    ///
    /// So: feed [`wire::soundness_epoch`] tables it will never see in production
    /// and assert the RULE. The last clause is the one that matters — it is the
    /// operational promise the constant's doc makes to an auditor holding a file.
    #[test]
    fn the_epoch_advances_on_soundness_bumps_and_ignores_layout_ones() {
        use wire::Break::{Layout, Soundness};
        assert_eq!(wire::soundness_epoch(&[]), 0, "no protocol, no epoch");
        assert_eq!(wire::soundness_epoch(&[Soundness]), 1);
        assert_eq!(wire::soundness_epoch(&[Soundness, Layout, Layout]), 1, "layout is free");
        assert_eq!(wire::soundness_epoch(&[Soundness, Layout, Soundness]), 3);
        assert_eq!(wire::soundness_epoch(&[Layout, Layout]), 0, "no soundness bump, no epoch");

        // THE PROMISE: appending a layout-only bump to the REAL table leaves every
        // expectation file an auditor holds valid, and appending a soundness one
        // does not.
        let mut t = wire::VERSION_BREAKS.to_vec();
        t.push(Layout);
        assert_eq!(wire::soundness_epoch(&t), wire::SOUNDNESS_EPOCH);
        *t.last_mut().unwrap() = Soundness;
        // The epoch is the VERSION of the last soundness break, not a count: a
        // soundness bump appended after one or more layout bumps jumps the epoch
        // past them (v23 is `Layout`, so this is `+2` at the current table). What
        // the promise needs is that it MOVES, and lands on the new version.
        assert!(wire::soundness_epoch(&t) > wire::SOUNDNESS_EPOCH);
        assert_eq!(wire::soundness_epoch(&t), t.len() as u32);
    }

    /// **A BUMP CANNOT LAND UNCLASSIFIED — and this test is not what enforces it.**
    ///
    /// `VERSION_BREAKS: [Break; VERSION as usize]` makes an unclassified bump a
    /// COMPILE ERROR, so the `len() == VERSION` assertion this test was first
    /// written with could never fail. Deleted rather than kept as a "backstop":
    /// an assertion that cannot fail is decoration standing exactly where the next
    /// reader expects a gate, which is the `sites.len() == 2` failure mode from
    /// the other side.
    ///
    /// What survives is the one clause the type does NOT give — the origin's
    /// class. Flip it to `Layout` and a tree whose bumps were all layout-only
    /// would derive `SOUNDNESS_EPOCH == 0`, a floor every verifier passes.
    #[test]
    fn version_one_is_classified_as_the_origin() {
        assert_eq!(
            wire::VERSION_BREAKS[0],
            wire::Break::Soundness,
            "version 1 is the origin: a shipped protocol establishes something, so the \
             epoch is never 0 and `min_soundness_epoch: 1` is a real (weakest) policy"
        );
        assert!(wire::SOUNDNESS_EPOCH >= 1, "so no expectation file can floor at nothing");
    }

    /// MORE columns than the floor is not a disagreement — the floor is a floor.
    #[test]
    fn a_stronger_soundness_parameter_is_accepted() {
        let mut s = agreeing_statement();
        s.pcs_queries += 100;
        assert_eq!(expectation().check(&s), Ok(()));
    }

    #[test]
    fn the_codec_round_trips() {
        let e = expectation();
        assert_eq!(ModelExpectation::from_bytes(&e.to_bytes()).unwrap(), e);
        let mut r = expectation();
        r.pin = PinMode::Registered;
        assert_eq!(ModelExpectation::from_bytes(&r.to_bytes()).unwrap(), r);
    }

    /// The registration an owner of [`expectation`]'s model would publish: the
    /// MODEL half, and nothing about any run.
    fn registration() -> ModelRegistration {
        let e = expectation();
        ModelRegistration {
            dims: e.dims,
            rope: e.rope.clone(),
            x0_frac: e.x0_frac,
            w_unemb_root: e.w_unemb_root,
            w_unemb_frac: e.w_unemb_frac,
            w_embed_root: e.w_embed_root,
            layers: e.layers.clone(),
        }
    }

    /// **THE ROUTE-2 PIN, BOTH WAYS ROUND.** A registered expectation accepts a
    /// statement whose roots are the registered ones AND which declares
    /// `hiding.weights`; it refuses an OPEN-weights statement by name, which is
    /// the mirror image of the refusal a re-derived expectation gives a hiding
    /// one. Neither mode accepts what the other is for.
    #[test]
    fn a_registered_expectation_pins_the_hiding_proof_and_refuses_the_open_one() {
        let reg = registration();
        let e = expectation();
        let pinned = reg.expectation(
            e.min_soundness_epoch,
            e.min_pcs_queries,
            REG,
            e.token_ids.clone(),
            e.prompt_len,
            e.response.clone(),
            e.eos_ids.clone(),
        );
        assert_eq!(pinned.pin, PinMode::Registered);

        // The proof a closed-weights prover produces against that registration.
        let mut hiding = agreeing_statement();
        hiding.hiding = HidingPolicy::new(true, true).with_activations(true);
        // …and its `x0_root` is one the auditor could not have computed: it has
        // no embedding table. Not compared under `Registered`.
        hiding.x0_root = [0xAB; 32];
        assert_eq!(pinned.check(&hiding), Ok(()));

        // The SAME proof against a re-derived expectation: today's refusal, kept.
        let msg = e.check(&hiding).expect_err("a hiding proof is not re-derivable");
        assert!(msg.starts_with("hiding.weights"), "{msg}");

        // And an OPEN-weights proof against the registration: refused, by name,
        // BEFORE any digest is printed.
        let msg = pinned
            .check(&agreeing_statement())
            .expect_err("a registered root is a hiding root");
        assert!(msg.starts_with("hiding.weights"), "{msg}");
        assert!(msg.contains("REGISTERED"), "the refusal must name the mode: {msg}");

        // A DIFFERENT registration — one root of one tensor moved, which is what a
        // different seed or a different model looks like from here — refuses.
        let mut other = registration();
        other.layers[0].roots.wk[0][0] ^= 1;
        let msg = other
            .expectation(e.min_soundness_epoch, e.min_pcs_queries, REG, e.token_ids.clone(), e.prompt_len, e.response.clone(), e.eos_ids.clone())
            .check(&hiding)
            .expect_err("a proof against another registration must be refused");
        assert!(msg.starts_with("layers[0].roots.wk[0]"), "{msg}");
    }

    /// Everything a registered expectation still refuses. `Registered` lifts
    /// exactly two comparisons — the `hiding.weights` disqualification (which it
    /// inverts) and `x0_root` (which no auditor of a closed model can derive) —
    /// and a mode that quietly lifted a third would be a hole with a doc comment
    /// over it.
    #[test]
    fn the_registered_mode_lifts_exactly_two_checks() {
        let e = expectation();
        let reg = registration();
        let pinned = reg.expectation(
            e.min_soundness_epoch,
            e.min_pcs_queries,
            REG,
            e.token_ids.clone(),
            e.prompt_len,
            e.response.clone(),
            e.eos_ids.clone(),
        );
        let base = || {
            let mut s = agreeing_statement();
            s.hiding = HidingPolicy::new(true, true).with_activations(true);
            s
        };
        type Mut = fn(&mut SoundInferenceStatement);
        let cases: [(&str, Mut); 12] = [
            ("pcs_queries", |s| s.pcs_queries -= 1),
            // NAMED BY THE PROFILE CLAUSE since the `Registered`-at-`open`
            // refusal landed: this fixture is `private-weights`, whose proofs
            // hide the WEIGHTS and not `x0`, so a statement that hides both is a
            // profile disagreement and is refused as one — before the
            // `hiding.x0` sentence, which talks about pinning `x0_root` by
            // re-derivation and is about a DERIVED expectation. Still refused,
            // still by name, and by the name that is true here.
            ("profile", |s| s.hiding = HidingPolicy::new(true, true)),
            ("dims", |s| s.dims.n_ff_vars += 1),
            ("rope", |s| s.rope.theta_base = 10000.0),
            ("x0_frac", |s| s.x0_frac += 1),
            ("w_unemb_root", |s| s.w_unemb_root[31] ^= 1),
            ("w_unemb_frac", |s| s.w_unemb_frac += 1),
            ("w_embed_root", |s| s.w_embed_root[7] ^= 1),
            ("token_ids[2]", |s| s.token_ids.as_mut().expect("public arm")[2] += 1),
            ("response[0]", |s| s.response[0] += 1),
            ("layers[0].roots.gate", |s| s.layers[0].roots.gate[0] ^= 1),
            ("layers[0].leaves", |s| s.layers[0].leaves.down += 1),
        ];
        for (field, mutate) in cases {
            let mut s = base();
            mutate(&mut s);
            let msg = pinned.check(&s).expect_err(&format!("`{field}` must be refused"));
            assert!(msg.starts_with(field), "the message must name `{field}`, got: {msg}");
        }
    }

    /// A registration is not an expectation and an expectation is not a
    /// registration — distinct magic, and neither decodes as the other.
    #[test]
    fn the_registration_codec_round_trips_and_is_not_an_expectation() {
        let r = registration();
        assert_eq!(ModelRegistration::from_bytes(&r.to_bytes()).unwrap(), r);
        assert!(ModelExpectation::from_bytes(&r.to_bytes()).is_err());
        assert!(ModelRegistration::from_bytes(&expectation().to_bytes()).is_err());
    }

    /// TOTALITY for the new format: every truncation, trailing bytes, garbage and
    /// a stale version — the twin of `malformed_expectation_files_are_refused`.
    #[test]
    fn malformed_registration_files_are_refused_and_never_panic() {
        let b = registration().to_bytes();
        for cut in 0..b.len() {
            assert!(ModelRegistration::from_bytes(&b[..cut]).is_err(), "truncation at {cut}");
        }
        let mut trailing = b.clone();
        trailing.push(0);
        assert!(ModelRegistration::from_bytes(&trailing).is_err());
        assert!(ModelRegistration::from_bytes(b"nope").is_err());
        let mut stale = b.clone();
        stale[8..12].copy_from_slice(&(REGISTRATION_VERSION + 1).to_le_bytes());
        assert!(ModelRegistration::from_bytes(&stale).is_err());
    }

    /// An unknown pin mode is a DECODE failure, not a fall-through to `Derived`.
    /// A file asking for a pin this program does not implement must not be
    /// answered with a different pin.
    #[test]
    fn an_unknown_pin_mode_does_not_decode() {
        let mut b = expectation().to_bytes();
        // magic(8) + version(4) + min_soundness_epoch(4) = the pin's offset.
        b[16..20].copy_from_slice(&2u32.to_le_bytes());
        assert!(ModelExpectation::from_bytes(&b).is_err());
    }

    /// Handing the verifier a proof file as its own expectation must be a decode
    /// failure, not a coincidence — hence a distinct magic.
    #[test]
    fn a_proof_frame_is_not_an_expectation_file() {
        let zkp = wire::frame(&agreeing_statement().to_bytes(), b"proof");
        assert!(ModelExpectation::from_bytes(&zkp).is_err());
    }

    /// TOTALITY: every truncation, plus garbage, plus a stale version.
    #[test]
    fn malformed_expectation_files_are_refused_and_never_panic() {
        let b = expectation().to_bytes();
        for cut in 0..b.len() {
            assert!(ModelExpectation::from_bytes(&b[..cut]).is_err(), "truncation at {cut}");
        }
        let mut trailing = b.clone();
        trailing.push(0);
        assert!(ModelExpectation::from_bytes(&trailing).is_err());
        assert!(ModelExpectation::from_bytes(b"not an expectation").is_err());
        let mut stale = b.clone();
        stale[8..12].copy_from_slice(&(EXPECT_VERSION + 1).to_le_bytes());
        assert!(ModelExpectation::from_bytes(&stale).is_err());
    }

    // ---------------------------------------------------------------------
    // RED TEAM 2026-09-16 (`redteam-route2-0916`). `PinMode::Registered` against
    // the profile it is checked under.
    // ---------------------------------------------------------------------

    /// **HOLE 3, CLOSED: `Registered` IS REFUSED AT `Profile::Open`.** The
    /// NEGATIVE CONTROL of the attack gated green here on `a0af4c4` as
    /// `a_registered_expectation_at_the_default_open_profile_checks_no_hiding_policy`
    /// (kept under a truthful name: it now asserts the opposite).
    ///
    /// Two facts that only bit together:
    ///
    /// 1. the profile clause in [`ModelExpectation::check`] is guarded by
    ///    `self.profile != Profile::Open`, so an `open` expectation compares no
    ///    declared [`HidingPolicy`] at all — and that guard is deliberate, since
    ///    at `open` the `hiding.weights` clauses say something better;
    /// 2. `Profile` derives `Default` as `Open`, and `zkml_expect_from_model
    ///    --registered` wrote `zkml_reduction::privacy_profile::active()` — so an
    ///    auditor who did not set `ZKML_PRIVACY_PROFILE` wrote `open` into a
    ///    REGISTERED expectation, and `check` accepted it.
    ///
    /// What that admitted was a proof produced with `ZKML_HIDE=weights` and
    /// `ZKML_HIDE_SEEDS` and **none of the eight committed-argument flags**: the
    /// weight COMMITMENTS hide, the registration recognises them, the verdict is
    /// `VERIFIED … BOUND` — and every reveal family (cast, wide-exp, requant,
    /// `mlp.h`, the three Bf16 sites, perm) is in the clear. That is precisely the
    /// channel `docs/findings/activation-reveal-extracts-weights.md` measures as
    /// recovering 79 % of the checkpoint from TWO honest proofs and
    /// `ligero-column-extraction-attack.md` as recovering all of it from 568.
    ///
    /// It was not hypothetical: Route 2's shipped out-of-process demonstration
    /// was this configuration exactly, on all four processes, and asserted
    /// `BOUND`. It no longer can, and the cost is recorded there and in
    /// `docs/findings/model-pin-under-hiding.md` §B — `private-weights` is
    /// unrunnable at any out-of-process shape a suite can afford (the committed
    /// cast's honest size gate is `2^18` at EVERY servable site), so the positive
    /// direction of the pin is this crate's, in process, and out of process what
    /// is gated is the refusal.
    #[test]
    fn a_registered_expectation_at_the_open_profile_is_refused() {
        use crate::profile::Profile;
        let e = expectation();
        let reg = registration();
        let pin_at = |p: Profile| {
            reg.expectation(e.min_soundness_epoch, e.min_pcs_queries, p, e.token_ids.clone(), e.prompt_len, e.response.clone(), e.eos_ids.clone())
        };
        let hiding_weights_only = || {
            let mut s = agreeing_statement();
            s.hiding = HidingPolicy::new(true, true).with_activations(true);
            s.x0_root = [0xAB; 32];
            s
        };

        // The default an auditor gets by typing nothing — still the default, and
        // still the profile that compares no hiding policy. That is why the pin
        // is refused rather than checked under it.
        assert_eq!(Profile::default(), Profile::Open);
        assert_eq!(Profile::Open.hiding(), (false, false));

        let open_pin = pin_at(Profile::Open);
        assert_eq!(open_pin.pin, PinMode::Registered);
        let msg = open_pin
            .check(&hiding_weights_only())
            .expect_err("a registered pin at `open` establishes nothing about the weights");
        assert!(msg.starts_with("profile"), "and it must be named: {msg}");
        assert!(msg.contains("reveal family"), "…and say what is open about it: {msg}");

        // The same refusal for the prompt-shaped statement the attack used: it is
        // the PIN and the PROFILE that disagree, not anything about the run.
        let private_prompt_shaped = {
            let mut s = hiding_weights_only();
            s.hiding = HidingPolicy::new(true, true).with_activations(true);
            s.token_ids = None;
            s
        };
        let mut open_pin_no_prompt = pin_at(Profile::Open);
        open_pin_no_prompt.token_ids = None;
        assert!(open_pin_no_prompt.check(&private_prompt_shaped).is_err());

        // …and the pin WORKS under a private profile, which is what makes the
        // profile the defect rather than the pin.
        let armed = pin_at(Profile::PrivateWeights);
        assert_eq!(armed.check(&hiding_weights_only()), Ok(()));
        let mut nothing_hides = hiding_weights_only();
        nothing_hides.hiding = HidingPolicy::OPEN;
        let msg = armed.check(&nothing_hides).expect_err("armed, the clause speaks");
        assert!(msg.starts_with("hiding.weights"), "{msg}");

        // THE CLAUSE IT MUST NOT PRE-EMPT. Arming the profile EQUALITY at `open`
        // instead would have refused this with "your profile differs"; four gates
        // and the whole record are written against the sentence below.
        let msg = expectation()
            .check(&hiding_weights_only())
            .expect_err("a DERIVED expectation cannot recognise a hidden root");
        assert!(msg.starts_with("hiding.weights"), "the Derived refusal is unchanged: {msg}");
    }

    /// **THE PROPERTY** (was `#[ignore = "LIVE: …"]` on `a0af4c4`). One clause in
    /// [`ModelExpectation::check`], refusing by name before any root is compared.
    #[test]
    fn a_registered_expectation_must_not_be_checked_under_the_open_profile() {
        use crate::profile::Profile;
        let e = expectation();
        let reg = registration();
        let pinned = reg.expectation(
            e.min_soundness_epoch,
            e.min_pcs_queries,
            Profile::Open,
            e.token_ids.clone(),
            e.prompt_len,
            e.response.clone(),
            e.eos_ids.clone(),
        );
        let mut s = agreeing_statement();
        s.hiding = HidingPolicy::new(true, false);
        let msg = pinned.check(&s).expect_err("a registered pin at `open` is incoherent");
        assert!(msg.starts_with("profile"), "and it must be named: {msg}");
    }

    /// **ALL FOUR PROFILES TRAVEL IN THE FILE**, each on its own code. Two
    /// profiles sharing a code, or one the decoder does not know, fails here.
    #[test]
    fn every_profile_round_trips_through_the_expectation_codec() {
        for p in crate::profile::Profile::ALL {
            let mut e = expectation();
            e.profile = p;
            let back = ModelExpectation::from_bytes(&e.to_bytes()).expect("decodes");
            assert_eq!(back.profile, p, "{}", p.name());
        }
    }

    /// **`private-prompt-open` BINDS ITS OWN PROOF, WITH THE WEIGHTS PINNED BY
    /// RE-DERIVATION, AND REFUSES `open` BY NAME IN BOTH DIRECTIONS.** The
    /// re-derived weight pin is the one thing this profile has that
    /// `private-prompt` cannot: there the weight roots hide, so an auditor needs
    /// the owner's registration to say which model ran.
    #[test]
    fn private_prompt_open_binds_its_own_proof_and_refuses_open_by_name() {
        use crate::profile::Profile;
        // The fourth profile's file: a DERIVED pin (the auditor's own weight
        // roots, exactly as under `open`) and NO prompt.
        let mut ppo = expectation();
        ppo.profile = Profile::PrivatePromptOpen;
        ppo.token_ids = None;
        ppo.x0_root = [0u8; 32];
        // …and its proof: open weight commitments, a hiding `x0`, no ids.
        let mut s_ppo = agreeing_statement();
        s_ppo.hiding = HidingPolicy::new(false, true).with_activations(true);
        s_ppo.token_ids = None;
        s_ppo.x0_root = [0xAB; 32];
        assert_eq!(ppo.check(&s_ppo), Ok(()), "weights pinned by re-derivation, prompt not pinned");
        // CONTROL: the weight pin is real — a root the auditor did not derive is refused.
        let mut other_model = s_ppo.clone();
        other_model.w_unemb_root[0] ^= 1;
        let msg = ppo.check(&other_model).expect_err("a different unembedding is a different model");
        assert!(msg.starts_with("w_unemb_root"), "{msg}");

        // (1) A `private-prompt-open` PROOF against an `open` file: the file pins
        //     a prompt and the proof names none.
        let msg = expectation().check(&s_ppo).expect_err("an open file cannot bind it");
        assert!(msg.starts_with("token_ids"), "{msg}");

        // (2) An `open` PROOF against a `private-prompt-open` file: refused by
        //     PROFILE, before any other question, naming what was asked for.
        let msg = ppo.check(&agreeing_statement()).expect_err("an open proof is a different statement");
        assert!(msg.starts_with("profile"), "{msg}");
        assert!(
            msg.contains("`private-prompt-open`")
                && msg.contains("the `x0` commitment")
                && msg.contains("this proof hides nothing"),
            "{msg}"
        );

        // (3) THE NEIGHBOUR: a `private-prompt` proof hides the weights too, so a
        //     re-derived file cannot recognise its roots — named as that.
        let mut s_pp = s_ppo.clone();
        s_pp.hiding = HidingPolicy::new(true, true).with_activations(true);
        let msg = ppo.check(&s_pp).expect_err("hidden weight roots cannot be re-derived");
        assert!(msg.starts_with("hiding.weights"), "{msg}");

        // (4) A REGISTERED file under this profile is incoherent: a registered
        //     root is a hiding root and this profile's weight roots are open.
        //     Refused by profile even against a weights-hiding statement, which
        //     is the one case the `hiding.weights` pair above lets through.
        let e = expectation();
        let pinned = registration().expectation(
            e.min_soundness_epoch,
            e.min_pcs_queries,
            Profile::PrivatePromptOpen,
            None,
            e.prompt_len,
            e.response.clone(),
            e.eos_ids.clone(),
        );
        let msg = pinned.check(&s_pp).expect_err("a registered pin needs a weights-hiding profile");
        assert!(msg.starts_with("profile") && msg.contains("`private-prompt-open`"), "{msg}");
    }

    /// **THE CHAIN ADOPTS THE ROOTS AND NOTHING ELSE.**
    ///
    /// [`ModelExpectation::adopt_walked_roots`] had no gate of its own: it was a
    /// private `fn` of `zkml_verify_file`, and the red team's note on `a0af4c4`
    /// is that a mutation which also adopted `leaves` or `dims` would have passed
    /// every test in the tree — while letting a rotation chain launder a
    /// DIFFERENT MODEL past a registration, since a chain proves "the same
    /// tensor, still" about commitments and says nothing about exponents or
    /// shapes.
    ///
    /// Written as the complement rather than as a list: adopt, then put the roots
    /// BACK, and require the file to be what it was. A new pinned field is
    /// covered the day it is added, which a list of field comparisons would not
    /// be. (MUTATION-CHECKED: adding `le.leaves` and `self.dims` to the adoption
    /// turns this red.)
    #[test]
    fn the_chain_adopts_the_roots_and_nothing_else() {
        // A statement that disagrees with the expectation about EVERYTHING a
        // rotation must not be able to move — and about the roots, which it must.
        let mut s = agreeing_statement();
        s.w_unemb_root = [0x11; 32];
        s.w_embed_root = [0x22; 32];
        s.layers[0].roots.gate = [0x33; 32];
        s.layers[0].roots.wq[1] = [0x44; 32];
        s.layers[0].leaves.down += 1;
        s.dims.n_ff_vars += 1;
        s.rope.theta_base = 10000.0;
        s.x0_frac += 1;
        s.w_unemb_frac += 1;
        s.response[0] += 1;
        s.token_ids.as_mut().expect("public arm")[0] += 1;

        let before = expectation();
        let mut e = expectation();
        e.adopt_walked_roots(&s);

        // The roots MOVED…
        assert_eq!(e.w_unemb_root, s.w_unemb_root);
        assert_eq!(e.w_embed_root, s.w_embed_root);
        assert_eq!(e.layers[0].roots, s.layers[0].roots);
        assert_ne!(e, before, "a rotation that adopted nothing would be a no-op");

        // …and NOTHING else did: restore exactly the roots and the file is the
        // one the auditor holds.
        e.w_unemb_root = before.w_unemb_root;
        e.w_embed_root = before.w_embed_root;
        for (le, lb) in e.layers.iter_mut().zip(&before.layers) {
            le.roots = lb.roots.clone();
        }
        assert_eq!(
            e, before,
            "`adopt_walked_roots` moved something that is not a root: a chain proves \"the same \
             tensor, still\" about a COMMITMENT and establishes nothing about the exponents, the \
             shapes, the prompt or the claim"
        );

        // …so `check` still refuses this statement, and not on a root: the
        // adoption is not a pardon.
        let msg = e.check(&s).expect_err("the walked-to roots do not excuse the rest");
        assert!(!msg.starts_with("w_unemb_root"), "the roots are the one thing adopted: {msg}");
    }

    /// **COULD NOT BREAK — the registered root cannot be reinterpreted at another
    /// SCALE.** The `Δ` attack against Route 2: the registration publishes roots
    /// and exponents together, so reusing a registered root under a shifted set of
    /// [`LeafFracs`] would give the same committed integers a different meaning.
    ///
    /// It is refused, and by the right name, in all four places a scale lives —
    /// but only because `ModelRegistration` carries the exponents rather than
    /// leaving them to the statement. The gate is here so that a future
    /// registration that dropped a `*_frac` "because it is public metadata" fails
    /// loudly: `the_registered_mode_lifts_exactly_two_checks` mutates the
    /// STATEMENT and would still pass if the REGISTRATION stopped publishing the
    /// field, because it reads both sides from the same `expectation()`.
    #[test]
    fn a_registered_root_cannot_be_reinterpreted_at_another_scale() {
        let e = expectation();
        let honest = || {
            let mut s = agreeing_statement();
            s.hiding = HidingPolicy::new(true, true).with_activations(true);
            s
        };
        type RegMut = fn(&mut ModelRegistration);
        let cases: [(&str, RegMut); 4] = [
            ("x0_frac", |r| r.x0_frac += 1),
            ("w_unemb_frac", |r| r.w_unemb_frac += 1),
            ("layers[0].leaves", |r| r.layers[0].leaves.wq[1] += 1),
            ("layers[0].leaves", |r| r.layers[0].leaves.gate += 1),
        ];
        for (field, mutate) in cases {
            let mut reg = registration();
            mutate(&mut reg);
            let msg = reg
                .expectation(e.min_soundness_epoch, e.min_pcs_queries, REG, e.token_ids.clone(), e.prompt_len, e.response.clone(), e.eos_ids.clone())
                .check(&honest())
                .expect_err(&format!("a registration whose `{field}` moved must be refused"));
            assert!(msg.starts_with(field), "the message must name `{field}`, got: {msg}");
        }
    }

    #[test]
    fn stmt_v13_trailer_round_trips_and_v125_bytes_are_unchanged() {
        use crate::statement_v13::{StatementBlock13, StatementVersion, FIELD_GL2, STMT_V125, STMT_V13};
        let e = expectation();
        let b2 = e.to_bytes();
        assert_eq!(e.stmt_version(), STMT_V125);
        let mut e2 = e.clone();
        e2.stmt = Some(StatementVersion::v125());
        let b2v = e2.to_bytes();
        assert_eq!(&b2v[..b2.len()], &b2[..], "the record only appends");
        assert_eq!(ModelExpectation::from_bytes(&b2v).unwrap(), e2);
        let mut e3 = e.clone();
        let sb = Some(StatementBlock13 {
            fp8_grid: 0x01,
            fp8_tie: 0x01,
            rope_theta: 500_000.0,
            llama3: Some((32.0, 1.0, 4.0, 8192)),
            weights_sha256: [7; 32],
            tokenizer_sha256: [8; 32],
            chat_template_sha256: [9; 32],
            date_string: b"26 Jul 2024".to_vec(),
            rope_table_digest: [10; 32],
            silu_table_digest: [11; 32],
        });
        e3.stmt = Some(StatementVersion { stmt_version: STMT_V13, field_id: FIELD_GL2, sb13: sb, n_g: None });
        let b3 = e3.to_bytes();
        assert_eq!(&b3[..b2.len()], &b2[..], "version 3 only appends");
        assert_eq!(ModelExpectation::from_bytes(&b2).unwrap(), e);
        let back = ModelExpectation::from_bytes(&b3).unwrap();
        assert_eq!(back, e3);
        assert_eq!(back.stmt_version(), STMT_V13);
        let mut bad = b3.clone();
        let n = bad.len();
        bad[n - 70] ^= 0xFF;
        assert!(ModelExpectation::from_bytes(&bad).is_err() || ModelExpectation::from_bytes(&bad).unwrap() != e3);
        let mut junk = b2.clone();
        junk.push(0);
        assert!(ModelExpectation::from_bytes(&junk).is_err(), "a stray byte is not a block");
    }

    /// F4: the auditor's file, decoded as `zkml_verify_file` decodes it, meets
    /// `port_ok` with this build's field; each refusal names the field site.
    #[test]
    fn f4_the_auditor_field_id_must_be_the_build_field_from_the_file() {
        use crate::statement_v13::{
            tests::sample, StatementVersion, FIELD_BUILD, FIELD_GL2, FIELD_GL3, STMT_V125, STMT_V13,
        };
        const K2: &str = "this build proves GF(p^2) (field id 0x474C0207) only";
        const K3: &str = "this field_k3 build proves GF(p^3) (field id 0x474C0307) only";
        const V2: &str = crate::statement_v14::NAME_V2_RETIRED;
        let site = |rec: Option<StatementVersion>| {
            let mut e = expectation();
            e.stmt = rec;
            ModelExpectation::from_bytes(&e.to_bytes()).unwrap().statement_version().port_ok()
        };
        let rec = |v, f, sb| Some(StatementVersion { stmt_version: v, field_id: f, sb13: sb, n_g: None });
        let v3_gl3 = rec(STMT_V13, FIELD_GL3, Some(sample()));
        let v3_gl2 = rec(STMT_V13, FIELD_GL2, Some(sample()));
        let v2_gl2 = rec(STMT_V125, FIELD_GL2, None);
        if cfg!(feature = "field_k3") {
            assert_eq!(FIELD_BUILD, FIELD_GL3);
            assert_eq!(site(v3_gl3), Ok(()), "honest twin: (3, GF(p^3))");
            assert_eq!(site(v3_gl2), Err(K3), "(a) GF(p^2) id at version 3");
            assert_eq!(site(v2_gl2), Err(V2), "(b) version 2 is retired");
            assert_eq!(site(None), Err(V2), "(b) absent record = version 2");
        } else {
            assert_eq!(FIELD_BUILD, FIELD_GL2);
            assert_eq!(site(v2_gl2), Err(V2), "(c) version 2 is retired");
            assert_eq!(site(None), Err(V2), "(c) absent record = version 2");
            assert_eq!(site(v3_gl2), Ok(()), "(c) version 3");
            assert_eq!(site(v3_gl3), Err(K2), "GF(p^3) id on a k = 2 port");
        }
        let mut e = expectation();
        e.stmt = Some(StatementVersion { stmt_version: STMT_V125, field_id: FIELD_GL3, sb13: None, n_g: None });
        assert!(ModelExpectation::from_bytes(&e.to_bytes()).is_err(), "(2, GF(p^3)) never decodes");
    }

    #[test]
    fn layer_design_trails_the_version_record_and_needs_version_3() {
        use crate::statement_v13::{LayerDesign, StatementVersion, FIELD_GL3, LD_FULL, STMT_V13};
        let e = expectation();
        let mut v2 = e.clone();
        v2.stmt = Some(StatementVersion::v125());
        let b2 = v2.to_bytes();
        let mut v3 = v2.clone();
        v3.stmt = Some(StatementVersion {
            stmt_version: STMT_V13,
            field_id: FIELD_GL3,
            sb13: Some(crate::statement_v13::tests::sample()),
            n_g: None,
        });
        let b3 = v3.to_bytes();
        let mut nd = v3.clone();
        nd.design = Some(LayerDesign(LD_FULL));
        let bn = nd.to_bytes();
        assert_eq!(&bn[..b3.len()], &b3[..], "the design record only appends");
        let back = ModelExpectation::from_bytes(&bn).unwrap();
        assert_eq!(back, nd);
        assert_eq!(back.layer_design(), LayerDesign(LD_FULL));
        assert_eq!(ModelExpectation::from_bytes(&b3).unwrap().layer_design(), LayerDesign::PORT);
        // A new-design record under the v1.2.5 statement is refused at decode.
        let mut bad = b2.clone();
        wire::put_bytes(&mut bad, &LayerDesign(LD_FULL).bytes());
        assert!(ModelExpectation::from_bytes(&bad).is_err(), "new design at version 2");
        // Without a version record the design cannot be written or parsed.
        let mut none = e.clone();
        none.design = Some(LayerDesign(LD_FULL));
        assert_eq!(none.to_bytes(), e.to_bytes(), "no design without a version record");
        let mut port = b3.clone();
        wire::put_bytes(&mut port, &LayerDesign::PORT.bytes());
        assert!(ModelExpectation::from_bytes(&port).is_err(), "a port record is never written");
    }

    fn v4_expectation(mode: u8) -> ModelExpectation {
        use crate::statement_v13::{LayerDesign, StatementVersion, FIELD_GL3};
        use crate::statement_v14::{RootKind, RootRecord, DESIGN_V14, STMT_V14};
        let mut e = expectation();
        let l = e.layers.len() as u32;
        let seq = 1u32 << e.dims.n_s_vars;
        e.stmt = Some(StatementVersion {
            stmt_version: STMT_V14,
            field_id: FIELD_GL3,
            sb13: Some(crate::statement_v13::tests::sample()),
            n_g: Some(1),
        });
        e.design = Some(LayerDesign(DESIGN_V14));
        let root = |b: u8| if mode == 0 { [b; 32] } else { [0u8; 32] };
        let rec = |kind, b, n, m| RootRecord { kind, root: root(b), log_n: n, log_m: m, mode };
        e.v4 = Some(V4Pins {
            mode,
            shape: (1, seq, l),
            model: rec(RootKind::Model, 0xA1, 30, 6),
            boundary: rec(RootKind::Boundary, 0xB2, 21, 3),
        });
        e
    }

    #[test]
    fn v4_pins_trail_the_design_record_and_round_trip() {
        for mode in [0u8, 7] {
            let e = v4_expectation(mode);
            let b = e.to_bytes();
            let back = ModelExpectation::from_bytes(&b).unwrap();
            assert_eq!(back, e, "mode {mode}");
            assert_eq!(back.v4_pins().unwrap().mode, mode);
            // The pin block only appends to the version-4 record plus design.
            let mut nopins = e.clone();
            nopins.v4 = None;
            let head = nopins.to_bytes();
            assert_eq!(&b[..head.len()], &head[..]);
            assert_eq!(b.len(), head.len() + 8 + 8 + 1 + 12 + 106, "length prefix, magic, mode, shape, 2 records");
        }
    }

    #[test]
    fn v4_pins_refusals_with_honest_twin() {
        use crate::statement_v14::{RootKind, MODE_7};
        let ok = v4_expectation(0);
        assert!(ModelExpectation::from_bytes(&ok.to_bytes()).is_ok(), "honest twin");
        let bad = |what: &str, f: &dyn Fn(&mut ModelExpectation)| {
            let mut e = ok.clone();
            f(&mut e);
            assert!(ModelExpectation::from_bytes(&e.to_bytes()).is_err(), "{what}");
        };
        bad("version 4 without its pin block", &|e| e.v4 = None);
        bad("mode 3", &|e| {
            let p = e.v4.as_mut().unwrap();
            (p.mode, p.model.mode, p.boundary.mode) = (3, 3, 3);
        });
        bad("mode 7 with a model root", &|e| {
            let p = e.v4.as_mut().unwrap();
            (p.mode, p.model.mode, p.boundary.mode) = (MODE_7, MODE_7, MODE_7);
        });
        bad("mode 0 with a zero model root", &|e| e.v4.as_mut().unwrap().model.root = [0; 32]);
        bad("record mode differs from the pin mode", &|e| e.v4.as_mut().unwrap().boundary.mode = MODE_7);
        bad("kinds swapped", &|e| {
            let p = e.v4.as_mut().unwrap();
            std::mem::swap(&mut p.model, &mut p.boundary);
            p.model.kind = RootKind::Model;
            p.boundary.kind = RootKind::Model;
        });
        bad("layer count differs from L", &|e| e.v4.as_mut().unwrap().shape.2 += 1);
        bad("seq differs from the dims", &|e| e.v4.as_mut().unwrap().shape.1 *= 2);
        bad("pin block at version 3", &|e| {
            e.stmt.as_mut().unwrap().stmt_version = crate::statement_v13::STMT_V13;
            e.stmt.as_mut().unwrap().n_g = None;
            e.design = Some(crate::statement_v13::LayerDesign(crate::statement_v13::LD_FULL));
        });
        // A truncated or extended block never decodes.
        let b = ok.to_bytes();
        assert!(ModelExpectation::from_bytes(&b[..b.len() - 1]).is_err());
        let mut long = b.clone();
        long.push(0);
        assert!(ModelExpectation::from_bytes(&long).is_err());
    }
}
