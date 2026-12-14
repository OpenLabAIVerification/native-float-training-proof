//! **THE INGESTION SEAM** — `CODESIGN_ARCHITECTURE.md` pillar 1 ("the run is the
//! witness"), increment 1.
//!
//! # What this splits, and why the split is the whole point
//!
//! Today the prover COMPUTES every tensor it proves. `run_forward_layers` runs a
//! second, in-field execution of the model and then proves that execution. Pillar
//! 1 says the lab's real training pipeline is already field-exact, so its tensors
//! ARE the witness and the shadow re-execution is deletable — `STATUS.md` Table 2
//! sizes it at ~3–4× on prove+witness, and witness is 42% of the M0-v6 wall.
//!
//! Deleting the re-execution is an M2-sized change. What is buildable NOW, and
//! what this module is, is the SEAM it needs: a documented interface at which a
//! tensor may come either from the internal forward (the default) or from
//! outside, with the property that choosing "outside" is **not a trust
//! downgrade**.
//!
//! # The load-bearing structural claim
//!
//! *Ingestion must not bypass a single check.* The way this module gets that is
//! not by re-implementing the checks on the ingested path — a second copy of a
//! check is a second copy to drift ([`fix one, grep for siblings`]) — but by
//! placing the seam so that **every value check is DOWNSTREAM of it**.
//!
//! Concretely, at the `mlp.h` site the forward's checks all run *after* `h`
//! exists:
//!
//! | # | check | where |
//! |---|---|---|
//! | 1 | `scale::trace_buffer` / `trace_magnitude` (diagnostic) | `cast_h_operand` |
//! | 2 | **`scale::guard_budget`** — refuses an over-62-bit buffer, at the site | `cast_h_operand` |
//! | 3 | **the blocked operand cast** — refuses a value that is not an exact dyadic at the declared frac | `cast_resident_blocked` |
//! | 4 | **`guard_operand_spread`** — refuses an operand whose down-GEMM cannot decode (wall #7) | `cast_h_operand_guarded` |
//! | 5 | **`measured <= bound`** — the guard's own claim, asserted every layer | `mlp_block_forward_resident` |
//! | 6 | the reveal arguments the reduction builds over `h`, `h_q` and `out` | `resident::mlp::sound` |
//!
//! The seam hands its result to that identical code. So the ingested path is
//! check-for-check the internal path by CONSTRUCTION, and the only thing the seam
//! itself must police is the one property the downstream cannot see:
//!
//! * **SHAPE**, `rows × cols` — BOTH dimensions and the length, not just the
//!   product. The cast and the GEMM take their dimensions from the caller, not
//!   from the tensor, so a short/long buffer *or a transpose* would be silently
//!   re-interpreted: a `cols × rows` tensor has the same length and makes the
//!   down-GEMM contract the wrong axis, producing a well-formed wrong `mlp.out`
//!   that every downstream guard accepts. Checked here and nowhere else.
//!
//! That is the honest inventory. This module deliberately does NOT re-check
//! budgets, fracs or grids — doing so would create exactly the divergent second
//! opinion the repo has been bitten by four times.
//!
//! # Why the ingested tensor is UPLOADED rather than adopted
//!
//! [`crate::gpu_pipeline::GpuPipeline::upload_base`] (not `adopt_resident_base`):
//! an ingested tensor genuinely crosses the host boundary, exactly as `x0` and the
//! weights do, and the transfer ledger should say so. Adopting it would under-report
//! the dataflow — and in the real run-is-witness end state the ingested tensors
//! arrive already resident, which is a saving that must be MEASURED, not assumed
//! by mislabelling it today.
//!
//! # Extending this to more sites
//!
//! Add a [`WitnessSite`] variant, give it a `SiteContract` constructor stating the
//! element count and the site's declared analytic exponent, and call
//! [`resolve_resident`] at the point in the forward where that tensor is produced
//! — **choosing a point with every value check downstream of it**. If a candidate
//! site has a check UPSTREAM of the production point (e.g. a frac derived from the
//! producer's inputs rather than from the buffer), that check has to move down
//! before the site can be ingested; do not add a copy of it here.
//!
//! # What this increment does NOT claim
//!
//! * It does not delete the shadow re-execution. Supplying `mlp.h` skips one
//!   hadamard; every other tensor in the layer is still computed. Deleting the
//!   re-execution means ingesting the whole graph, which is M2.
//! * It does not make ingestion CHEAPER yet — an ingested tensor is uploaded, so
//!   at this one site it trades a device hadamard for an H2D transfer. The seam is
//!   the interface, not the saving.
//! * The guards check REPRESENTABILITY, never PROVENANCE. An in-budget
//!   substitution is accepted here, exactly as it is when the internal forward
//!   produces it — what binds `h` to the rest of the computation is the
//!   reduction's reveals, i.e. the proof. The gate asserts the substituted run
//!   comes out DIFFERENT, so it cannot pass as the original.
//!
//! # RECONCILIATION WITH THE M1 WITNESS DUMP (`python/m1/witness.py`)
//!
//! The M1 harness's `--dump-witness` writes a `ZKMLWIT\0` container — the
//! `stark::weights` layout, the repo's fp8 byte, and `cast.rs`'s 18-byte reveal
//! record. It is the intended PRODUCER for this seam. Where the two meet:
//!
//! **They agree on:**
//! * *Per-block scales are not transmitted.* The dump omits them on purpose and
//!   the seam recomputes them, because `cast_h_operand` derives
//!   `scale::block_operand_fracs` from the buffer's own magnitudes. Two copies
//!   would drift; neither side has a second copy.
//! * *The tensor.* The dump's `wide_a` for the down-GEMM — documented there as
//!   "the buffer the cast ROUNDED FROM, at `edge.h_frac`" — **is**
//!   [`WitnessSite::MlpH`]. Same tensor, same point in the graph.
//! * *Shape is explicit.* The dump records `shape` per tensor and
//!   [`SiteContract`] requires `rows`/`cols`. (This seam checked only `len` until
//!   the reconciliation; that gap is now closed and gated by
//!   `a_transposed_ingested_tensor_is_refused_even_though_its_length_is_right`.)
//!
//! **They differ on, and these are the merge-time items:**
//! 1. **Element encoding.** The dump emits `(sign u8, magnitude u64 LE)` at a
//!    declared `frac`; [`WitnessIngest::supply`] takes `Vec<B>` (field elements).
//!    These reconcile exactly through `wide::fixed_point_to_field`, which the
//!    dump's own docstring names as the intended decode — but **no Rust reader
//!    for `ZKMLWIT` exists yet**. Someone has to write it, and the decode belongs
//!    on the seam side (once) rather than in each caller.
//! 2. **What `frac` means.** The container's `frac` is the buffer's OWN exponent
//!    (`edge.h_frac`, post-tightening). [`SiteContract::analytic`] is the exponent
//!    the forward DECLARES from public leaves, BEFORE `scale::guard_budget`
//!    tightens it. They are not the same number — in this crate's own gate the
//!    analytic is 2 where the tightened frac is 0. The required relation is
//!    `container.frac <= contract.analytic`; a dump that violates it IS refused
//!    (the buffer is then not an exact dyadic at the analytic, so `guard_budget`
//!    fails closed) but the message talks about mantissa bits, not about the frac
//!    disagreement. A boundary check comparing the two would blame the right
//!    layer; it is not built.
//! 3. **The seam consumes only the WIDE tensor.** It does not read the dump's
//!    `*.fp8` codes or `*_reveal` records — the production cast REGENERATES both
//!    from the wide buffer, which is strictly safer (the reveal is derived, not
//!    trusted). For this seam those dump entries are provenance only. Ingesting
//!    the fp8 codes directly would skip the cast, which is exactly the check the
//!    "every value check is downstream" placement argument relies on, so that is a
//!    separate increment with its own design — not a config flag.
//! 4. **Site naming.** The dump keys ops by a free-form `site: String`; this seam
//!    uses a typed [`WitnessSite`]. A canonical spelling has to be agreed (the
//!    obvious one is `layer{l}.mlp.h`) or the mapping hard-codes a string on one
//!    side.
//!
//! Nothing above is a conflict in the format; items 1 and 4 are glue, item 2 is a
//! diagnostic improvement, item 3 is a scope boundary.
//!
//! # Gates
//!
//! * `the_default_supplier_is_the_internal_forward`,
//!   `a_supplied_tensor_replaces_the_computation_entirely`,
//!   `a_wrong_length_ingested_tensor_is_refused`,
//!   `a_transposed_ingested_tensor_is_refused_even_though_its_length_is_right`,
//!   `supply_for_takes_the_shape_from_the_contract`,
//!   `a_supplied_site_does_not_alias_the_same_tensor_in_another_layer`,
//!   `a_shape_mismatch_refuses_it_does_not_silently_fall_back` — this module.
//! * `resident::model::faithful_inference::the_seam_fed_the_internal_tensor_reproduces_the_internal_forward_bit_for_bit`
//! * `resident::model::faithful_inference::the_seam_refuses_a_tampered_ingested_tensor_exactly_as_the_internal_guards_do`
//! * `resident::model::faithful_inference::the_manifest_reports_every_site_the_forward_resolved`
//!
//! MUTATIONS EXECUTED, all three caught:
//!
//! * **a "sanitising" ingest** — map each element through
//!   `decompose_exact_dyadic(v, 0, 62)` and zero the failures, the shape a
//!   well-meaning "validate on the way in" change takes. The over-budget tamper
//!   stops being refused at all: `over-budget element: the ingested forward must
//!   be REFUSED`.
//! * **drop the layer from the site key** — three gates fail
//!   (`sites in LAYER ORDER`, `the seam must be TRANSPARENT` at L=2, and
//!   `layer 1 is NOT supplied and must compute internally`).
//! * **check the LENGTH only, not both dimensions** — only
//!   `a_transposed_ingested_tensor_is_refused_even_though_its_length_is_right`
//!   fails, on `8x2 has the right LENGTH but the wrong SHAPE at a 2x8 site`. The
//!   other nine stay green, which is why that gate had to be written separately
//!   rather than folded into the length one.
//!
//! [`fix one, grep for siblings`]: crate::resident::mlp::sound

use std::collections::BTreeMap;

use crate::goldilocks::Goldilocks as B;
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};

/// A tensor site the forward is willing to accept from outside.
///
/// One kind of site today. The enum (rather than a `&'static str`) is deliberate:
/// a supplier that names a site this build does not have is a compile error, not
/// a silently-ignored map entry.
///
/// **Sites are keyed BY LAYER**, and that is not cosmetic. A site key that named
/// only the tensor kind would make one supplied `h` stand in for every layer's
/// `h` in a stacked forward — a silent, catastrophic aliasing that would still
/// pass every downstream guard, because layer 3's `h` is a perfectly well-formed
/// tensor at layer 7's site.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WitnessSite {
    /// **`mlp h (silu⊙up)`** — the SwiGLU product at layer `layer`, i.e. the WIDE
    /// value of record that the MLP's down-GEMM operand edge is cast from.
    ///
    /// The first site because it is the one with the deepest downstream check
    /// stack (all six rows of the table above), so it is the site at which the
    /// "ingestion bypasses nothing" claim is worth the most.
    MlpH { layer: usize },
}

impl WitnessSite {
    /// The site's tensor-kind name, matching the `scale::trace_buffer` site
    /// strings the guards' own diagnostics use — so a refusal reads the same
    /// whichever supplier produced the tensor.
    pub fn name(self) -> &'static str {
        match self {
            WitnessSite::MlpH { .. } => crate::resident::mlp::sound::H_SITE,
        }
    }

    /// Which layer of the stack this site is in.
    pub fn layer(self) -> usize {
        match self {
            WitnessSite::MlpH { layer } => layer,
        }
    }
}

/// **THE PUBLIC CONTRACT OF A SITE** — everything an outside supplier has to know
/// in order to produce a tensor the forward will accept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SiteContract {
    pub site: WitnessSite,
    /// **SHAPE**, `rows × cols` — the properties the downstream cast and GEMM
    /// cannot see, because they take their dimensions from the caller, and
    /// therefore the things the seam itself checks.
    ///
    /// Both dimensions, not just their product: the flat buffer of a `rows × cols`
    /// tensor and of its `cols × rows` transpose have the same length, and the
    /// down-GEMM would happily contract the wrong axis of either. The M1
    /// witness dump (`python/m1/witness.py`) carries a `shape` list per tensor for
    /// exactly this reason, so the supplier always has both numbers to state.
    pub rows: usize,
    pub cols: usize,
    /// **The ANALYTIC exponent the forward declares at this site**, from public
    /// leaf exponents (here: `hadamard(frac(silu table), frac(up))`).
    ///
    /// This is contract, NOT a seam check. The forward derives the buffer's true
    /// shared frac by TIGHTENING this with `scale::guard_budget`, which is also
    /// what refuses an over-budget buffer — so an ingested tensor must go through
    /// that same derivation rather than declare an exponent of its own, and the
    /// seam deliberately does not test the values against it. It is carried
    /// because a supplier that does not know the site's declared exponent cannot
    /// produce a conforming tensor, and because `WitnessIngest::manifest` is how a
    /// supplier finds out.
    pub analytic: crate::scale::Frac,
}

impl SiteContract {
    /// The `mlp.h` contract for one layer at a given `rows × d_ff`.
    pub fn mlp_h(layer: usize, rows: usize, d_ff: usize, analytic: crate::scale::Frac) -> Self {
        Self { site: WitnessSite::MlpH { layer }, rows, cols: d_ff, analytic }
    }

    /// Element count — `rows · cols`.
    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// **THE SUPPLIER.** Which sites' tensors come from outside; everything absent
/// comes from the internal forward.
///
/// [`WitnessIngest::internal`] — an empty supplier — is the default and is what
/// every production entry point passes today, so the forward is bit- and
/// transcript-identical to the pre-seam one.
/// A tensor as a supplier hands it over: the values, and the SHAPE the supplier
/// believes they have. The shape is the supplier's own claim, checked against the
/// site's contract — it is not inferred from the length, because inferring it is
/// precisely what makes a transpose invisible.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuppliedTensor {
    pub rows: usize,
    pub cols: usize,
    pub values: Vec<B>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WitnessIngest {
    supplied: BTreeMap<WitnessSite, SuppliedTensor>,
    /// **THE MANIFEST** — every contract the forward resolved, in the order it
    /// resolved them, whether supplied or computed internally.
    ///
    /// This is the discovery half of the interface. A supplier cannot produce a
    /// conforming tensor without knowing the site's element count and declared
    /// exponent, and hard-coding either against a shape is how the two drift. So a
    /// run with `WitnessIngest::internal()` doubles as the query: run it once, read
    /// `manifest()`, supply against those contracts.
    manifest: Vec<SiteContract>,
}

impl WitnessIngest {
    /// **THE DEFAULT SUPPLIER: the internal forward.** No site is ingested.
    pub fn internal() -> Self {
        Self { supplied: BTreeMap::new(), manifest: Vec::new() }
    }

    /// Every site the forward resolved, in order — see the [`Self::manifest`]
    /// field docs. Empty until a forward has run with this supplier.
    pub fn manifest(&self) -> &[SiteContract] {
        &self.manifest
    }

    /// Supply `site`'s tensor from outside, with the SHAPE the supplier claims for
    /// it. Builder-style so a caller can chain several sites.
    ///
    /// The shape is required rather than inferred. A `rows × cols` tensor and its
    /// transpose flatten to the same length, so a length-only interface cannot
    /// tell them apart — and the down-GEMM, which takes its dimensions from the
    /// caller, would contract the wrong axis without complaint. The M1 witness
    /// container records `shape` per tensor, so a supplier reading that dump always
    /// has both numbers.
    pub fn supply(mut self, site: WitnessSite, rows: usize, cols: usize, values: Vec<B>) -> Self {
        self.supplied.insert(site, SuppliedTensor { rows, cols, values });
        self
    }

    /// [`Self::supply`] against a contract taken from [`Self::manifest`] — the
    /// intended workflow, and the one that cannot get the shape wrong.
    pub fn supply_for(mut self, contract: &SiteContract, values: Vec<B>) -> Self {
        self.supplied.insert(
            contract.site,
            SuppliedTensor { rows: contract.rows, cols: contract.cols, values },
        );
        self
    }

    /// True when nothing is ingested — i.e. this is the pre-seam forward exactly.
    pub fn is_internal(&self) -> bool {
        self.supplied.is_empty()
    }

    /// The sites this supplier covers, in a stable order.
    pub fn sites(&self) -> impl Iterator<Item = WitnessSite> + '_ {
        self.supplied.keys().copied()
    }

    fn get(&self, site: WitnessSite) -> Option<&SuppliedTensor> {
        self.supplied.get(&site)
    }
}

/// The panic text a shape refusal produces. Exposed so the gates can assert on it
/// rather than on a substring they invent.
pub fn shape_refusal(contract: &SiteContract, got_rows: usize, got_cols: usize, got_len: usize) -> String {
    format!(
        "INGESTED WITNESS REFUSED at site `{}` (layer {}): the supplier gave a \
         {got_rows}x{got_cols} tensor of {got_len} elements and the forward's contract here is \
         {}x{} = {} — SHAPE is the one defect the downstream checks cannot catch, because the \
         cast and the GEMM take their dimensions from the caller and would silently \
         re-interpret it. Note both dimensions are checked, not just the product: a transpose \
         has the same length and contracts the wrong axis.",
        contract.site.name(),
        contract.site.layer(),
        contract.rows,
        contract.cols,
        contract.len(),
    )
}

/// **THE SEAM.** Produce the site's tensor: from the supplier if it has one,
/// otherwise by running `compute`.
///
/// The returned handle is fed to the identical downstream code either way — which
/// is what makes "ingestion bypasses no check" a structural property rather than a
/// promise. See the module docs for the full inventory.
///
/// Panics (refuses) if a supplied tensor's SHAPE does not match the contract —
/// both dimensions and the length they imply.
pub fn resolve_resident(
    p: &mut GpuPipeline,
    contract: &SiteContract,
    ingest: &mut WitnessIngest,
    compute: impl FnOnce(&mut GpuPipeline) -> DeviceResident<B>,
) -> DeviceResident<B> {
    ingest.manifest.push(*contract);
    let Some(t) = ingest.get(contract.site) else {
        return compute(p);
    };
    // All three, and the length independently of the dimensions: a supplier whose
    // declared shape is right but whose buffer is short would otherwise pass.
    assert!(
        t.rows == contract.rows && t.cols == contract.cols && t.values.len() == contract.len(),
        "{}",
        shape_refusal(contract, t.rows, t.cols, t.values.len())
    );
    let _g = crate::profile::scope("wit.ingest");
    // UPLOAD, not adopt: this tensor crossed the host boundary and the ledger
    // must say so. See the module docs.
    p.upload_base(&t.values)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(n: usize) -> Vec<B> {
        (0..n as u64).map(B::from).collect()
    }

    /// The default supplier IS the internal forward: nothing ingested, `compute`
    /// runs, and the handle is the computed one.
    #[test]
    fn the_default_supplier_is_the_internal_forward() {
        let mut p = GpuPipeline::new();
        let mut ingest = WitnessIngest::internal();
        assert!(ingest.is_internal());
        assert_eq!(ingest.sites().count(), 0);

        let mut ran = false;
        let contract = SiteContract::mlp_h(0, 2, 8, crate::scale::Frac(0));
        let d = resolve_resident(&mut p, &contract, &mut ingest, |p| {
            ran = true;
            p.upload_base(&v(16))
        });
        assert!(ran, "with no supplier the internal computation MUST run");
        assert_eq!(p.materialize(&d), v(16));
    }

    /// A supplied tensor REPLACES the computation — and the computation does not
    /// run at all, which is the point of the seam (in the end state there is no
    /// second execution to run).
    #[test]
    fn a_supplied_tensor_replaces_the_computation_entirely() {
        let mut p = GpuPipeline::new();
        let supplied: Vec<B> = (100..116u64).map(B::from).collect();
        let mut ingest =
            WitnessIngest::internal().supply(WitnessSite::MlpH { layer: 0 }, 2, 8, supplied.clone());
        assert!(!ingest.is_internal());
        assert_eq!(ingest.sites().collect::<Vec<_>>(), vec![WitnessSite::MlpH { layer: 0 }]);

        let mut ran = false;
        let contract = SiteContract::mlp_h(0, 2, 8, crate::scale::Frac(0));
        let d = resolve_resident(&mut p, &contract, &mut ingest, |p| {
            ran = true;
            p.upload_base(&v(16))
        });
        assert!(!ran, "the shadow re-execution MUST NOT run for an ingested site");
        assert_eq!(p.materialize(&d), supplied, "and the values are the supplied ones");
    }

    /// SHAPE is the seam's own check, and it is fail-closed in both directions.
    #[test]
    fn a_wrong_length_ingested_tensor_is_refused() {
        let contract = SiteContract::mlp_h(0, 2, 8, crate::scale::Frac(0));
        for bad in [0usize, 1, 15, 17, 32] {
            let mut ingest = WitnessIngest::internal().supply(WitnessSite::MlpH { layer: 0 }, 2, 8, v(bad));
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut p = GpuPipeline::new();
                resolve_resident(&mut p, &contract, &mut ingest, |p| p.upload_base(&v(16)))
            }));
            assert!(caught.is_err(), "a {bad}-element tensor at a 16-element site must be refused");
            let msg = format!("{:?}", caught.unwrap_err().downcast_ref::<String>());
            assert!(
                msg.contains("INGESTED WITNESS REFUSED"),
                "…and refused BY THE SEAM, naming itself: {msg}"
            );
        }
        // Control: the RIGHT length is accepted.
        let mut p = GpuPipeline::new();
        let mut ingest = WitnessIngest::internal().supply(WitnessSite::MlpH { layer: 0 }, 2, 8, v(16));
        let d = resolve_resident(&mut p, &contract, &mut ingest, |p| p.upload_base(&v(16)));
        assert_eq!(p.materialize(&d).len(), 16);
    }

    /// **SITES DO NOT ALIAS ACROSS LAYERS.** A supplier for layer 0 leaves layer 1
    /// computing internally.
    ///
    /// This is the gate on the site key itself. Drop `layer` from
    /// [`WitnessSite::MlpH`] and one supplied `h` silently becomes every layer's
    /// `h` — which passes every downstream guard, because another layer's `h` is a
    /// perfectly well-formed tensor.
    #[test]
    fn a_supplied_site_does_not_alias_the_same_tensor_in_another_layer() {
        let mut p = GpuPipeline::new();
        let supplied: Vec<B> = (900..916u64).map(B::from).collect();
        let mut ingest =
            WitnessIngest::internal().supply(WitnessSite::MlpH { layer: 0 }, 2, 8, supplied.clone());

        let mut l0_ran = false;
        let d0 = resolve_resident(&mut p, &SiteContract::mlp_h(0, 2, 8, crate::scale::Frac(0)), &mut ingest, |p| {
            l0_ran = true;
            p.upload_base(&v(16))
        });
        let mut l1_ran = false;
        let d1 = resolve_resident(&mut p, &SiteContract::mlp_h(1, 2, 8, crate::scale::Frac(0)), &mut ingest, |p| {
            l1_ran = true;
            p.upload_base(&v(16))
        });
        assert!(!l0_ran, "layer 0 is supplied");
        assert!(l1_ran, "layer 1 is NOT supplied and must compute internally");
        assert_eq!(p.materialize(&d0), supplied);
        assert_eq!(p.materialize(&d1), v(16), "layer 1 must NOT get layer 0's tensor");
    }

    /// A shape mismatch REFUSES rather than quietly falling back to the internal
    /// computation. A silent fallback is how an ingested run would turn into an
    /// internal one without anyone noticing.
    #[test]
    fn a_shape_mismatch_refuses_it_does_not_silently_fall_back() {
        let mut ingest = WitnessIngest::internal().supply(WitnessSite::MlpH { layer: 0 }, 2, 8, v(16));
        let wrong_shape = SiteContract::mlp_h(0, 4, 8, crate::scale::Frac(0));
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut q = GpuPipeline::new();
            resolve_resident(&mut q, &wrong_shape, &mut ingest, |q| q.upload_base(&v(32)))
        }));
        assert!(caught.is_err(), "a shape mismatch must refuse, never silently fall back");
    }

    /// **A TRANSPOSE IS REFUSED, AND A LENGTH CHECK CANNOT DO IT.** `8×2` and
    /// `2×8` flatten to the same 16 elements, so the seam checks both dimensions.
    ///
    /// This is the hole that `SiteContract::len`-only checking left open, found
    /// while reconciling the seam against the M1 witness container
    /// (`python/m1/witness.py`), whose tensor entries carry a `shape` list. A
    /// transposed `h` would sail through a length check and the down-GEMM — which
    /// takes `r0 × d_ff × d_model` from the CALLER, not from the tensor — would
    /// contract the wrong axis and produce a well-formed, wrong `mlp.out` that
    /// every downstream guard accepts.
    ///
    /// MUTATION CHECK: weaken `resolve_resident` to `t.values.len() ==
    /// contract.len()` and this gate fails while every other one stays green.
    #[test]
    fn a_transposed_ingested_tensor_is_refused_even_though_its_length_is_right() {
        let contract = SiteContract::mlp_h(0, 2, 8, crate::scale::Frac(0));
        assert_eq!(contract.len(), 16);
        for (r, c) in [(8usize, 2usize), (16, 1), (1, 16), (4, 4)] {
            assert_eq!(r * c, contract.len(), "the fixture must keep the LENGTH right");
            let mut ingest =
                WitnessIngest::internal().supply(WitnessSite::MlpH { layer: 0 }, r, c, v(16));
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut p = GpuPipeline::new();
                resolve_resident(&mut p, &contract, &mut ingest, |p| p.upload_base(&v(16)))
            }));
            assert!(
                caught.is_err(),
                "{r}x{c} has the right LENGTH but the wrong SHAPE at a 2x8 site — a length \
                 check cannot see this, and the down-GEMM would contract the wrong axis"
            );
        }
        // …and a right shape with a short buffer is refused too: the length is
        // checked independently of the declared dimensions, so a supplier cannot
        // pass by declaring the right shape over the wrong data.
        let mut lying =
            WitnessIngest::internal().supply(WitnessSite::MlpH { layer: 0 }, 2, 8, v(15));
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut p = GpuPipeline::new();
            resolve_resident(&mut p, &contract, &mut lying, |p| p.upload_base(&v(16)))
        }));
        assert!(caught.is_err(), "a correct declared shape over a short buffer must be refused");
    }

    /// `supply_for` — the manifest-driven workflow — cannot get the shape wrong,
    /// which is the point of having it.
    #[test]
    fn supply_for_takes_the_shape_from_the_contract() {
        let contract = SiteContract::mlp_h(3, 4, 8, crate::scale::Frac(11));
        let mut ingest = WitnessIngest::internal().supply_for(&contract, v(32));
        let mut p = GpuPipeline::new();
        let mut ran = false;
        let d = resolve_resident(&mut p, &contract, &mut ingest, |p| {
            ran = true;
            p.upload_base(&v(32))
        });
        assert!(!ran, "the site is supplied");
        assert_eq!(p.materialize(&d), v(32));
        assert_eq!(ingest.manifest(), &[contract]);
    }
}
