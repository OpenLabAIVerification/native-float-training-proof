# GATE_DISCIPLINE.md

> ### ⚠ CITATION HEALTH — audited 2026-08-21
>
> **14 of ~15 references resolve** — the cleanest in the live set, because this
> document cites mechanisms rather than lines. One correction: `field_bound!`
> lives in `zkml-reduction/src/field_bound.rs`, not `src/`.

Use these rules when changing a verifier clause or test gate. The incident notes
keep the paths and results from their original revisions, including inference
targets since removed from this training checkout. See the [CI guide](../CI.md)
for current automated coverage.

The tooling that enforces the mechanical parts:

| mechanism | run it | enforces |
|---|---|---|
| `scripts/gate.sh` | `scripts/gate.sh` | the whole checklist below, in one command |
| `scripts/mutants.sh` + `scripts/mutants_gate.py` | `scripts/mutants.sh diff` (per commit) | §1 — a guard whose mutants all survive is a FINDING |
| [`field_bound!`](../../verifier/zkml-reduction/src/field_bound.rs) | `cargo test -p zkml-reduction --lib field_bound` | §2 — a vacuous range check is a failing test |
| `src/test_census.rs` | runs inside the normal suite, both profiles | §3, §4 — declared == executed; no release-only gates |
| `src/gpu_ref_models.rs::gpu_only_test_census` | same | §4 — the 48 compiled-out CUDA tests, with reasons |
| `MUTATION_LEDGER.md` | read by `mutants_gate.py` | §1 — the GREEN register: a clause whose mutants cannot be isolated must SAY SO |
| `src/verifier_twin_pins.rs` | same | §6 — duplicated verifiers must be executably equivalent |

---

## 1. Every new verifier clause ships with its mutation result — **including "GREEN"**

**The incident.** 5 of 12 load-bearing gates survived hand-applied mutation.
Deleting Merkle path verification from **both** Ligero verifiers left all 934
tests green. Deleting the softmax-normalizer tie: also all green.

**The rule.** When you add a clause that can reject, delete it and run the tests.
Record what happened in the code, next to the clause:

```rust
// MUTATION: deleting this clause fails `chained_cast_rejects_the_alias`.
```

and if nothing fails, say **that**:

```rust
// MUTATION: GREEN — no test in the suite distinguishes this clause from its
// deletion. It is here because <analytic reason>; the input that would exercise
// it is <shape>, which no gate currently builds.
```

A clause whose test cannot isolate it is not a scandal. A clause whose test
cannot isolate it **and does not say so** is how the Merkle finding stayed
invisible for months.

**A worked example, produced by this tooling on its first run.** The arity clause
of `verifier_boundary::verify_sound_inference` survived `|| -> &&`. Two arity
tamper arms were written, they passed, and the mutant survived *anyway* — because
the clause is redundant with Fiat-Shamir (the statement's per-layer Merkle roots
seed the transcript, so a layer-count mismatch already fails arithmetically).
The clause stays, under §9, and now carries the annotation and a
`MUTATION_LEDGER.md` entry. That is the second-most-useful outcome a run can
have, after a real bug: it turned "we have an arity check" into "we have an
arity check, it is currently redundant, here is what with, and here is why we
keep it."

**One limitation, named.** The gate is per-function-all-survive, so a single
survivor inside an otherwise well-covered function does not fail it — which is
exactly the shape above (4 of that function's 5 mutants died). Survivors are
therefore always LISTED, and `scripts/mutants_gate.py --strict` fails on any
unregistered one. Use `--strict` on a small curated tier you have actually read.

**Why per-function and not a percentage.** `scripts/mutants_gate.py` fails on
functions where *every viable mutant survived*, not on a tree-wide score. A
percentage moves for reasons nobody cares about and stays high while the one
function that decides accept-vs-reject is completely uncovered — which is
precisely the observed failure.

**Corollary — three agents, three self-inflicted findings.** Three separate
agents independently wrote a gate, mutation-tested it, and found *their own gate
was vacuous*. Mutation-checking catches bad gates, not just bad code. Do it to
your own work first.

---

## 2. A bound must be a bound over **this** field, and it must bite

**The incident.** Four verifier-side magnitude caps were literal `63`/`64`,
correct over BN254 (`p ≈ 2^254`) and vacuous over Goldilocks
(`p = 2^64 − 2^32 + 1`). **Tightening all four left the suite byte-identical.**

**The pattern** — established by `wide::{magnitude_bound_is_effective,
max_emittable_magnitude, effective_magnitude_bound_ceiling,
CONST_EFFECTIVE_MAGNITUDE_BOUND}`, and now packaged as `field_bound!`:

1. Take the caller's **ANALYTIC** bound, not the widest the field permits.
2. **Fail closed** unless the field can enforce it. A bound the field cannot
   express must REJECT, never fall through.
3. **Discharge in u128.** A comparison on field elements is a comparison mod `p`.
4. Close the alias: `(false, m)` and `(true, p−m)` are the same element, and
   `m ∈ [p, 2^64)` aliases onto `m − p`.

**The measured subtlety.** Clamping to the field ceiling was **not** sufficient.
Over Goldilocks the ceiling is 62 — one bit under `(p−1)/2` — so a 62-bit cap
still admits `2·2^62/p ≈ 0.500` of random elements, and the R9 forgery went
through **as a coin flip per row**. `field_bound!` therefore also measures the
admitted fraction and makes you declare a ceiling on it. *Effective* is a
precondition; it is not strength.

**Do not lower a bound to make a gate pass.** If converting a bound to
`field_bound!` shows it was vacuous, that is a finding to report, not a number to
adjust.

---

## 3. Declared tests and executed tests must reconcile, in-suite

**The incident.** 1015 `#[test]`s declared, 934 executed. The 81-test gap was
invisible from a passing run.

**The rule.** `src/test_census.rs` reconciles them *inside the suite* and gets
its right-hand side by re-invoking the test binary with `--list` — libtest's own
enumeration, not a number typed into a doc. Arithmetic as of that pass — **the
lib totals below are NOT current** (the pins have moved every week since; a
suite run on a CPU box is owed, and `src/test_census.rs` is the live copy):

```
1065 declared  −  48 compiled-out (allowlisted, per file, with reasons)
               −   4 macro-definition lines  +  8 invocations x 4 emitted
             =  1045 listed        (libtest agrees, because it is asked)
```

Suite totals after this work: **release 1023 passed / 22 ignored**, **debug
1025 / 20** — up from 978/22 and 980/20. The +45 are 38 `field_bound` gates
(6 own + 8 conversions x 4 generated), 5 census gates, and 2 boundary
round-trip gates. `tests/` adds **77 more across nine binaries** (2026-09-22; it was 27 in four
when this was written), pinned per file because the lib census cannot see them
— `src/test_census.rs` holds the pins and is the number to read.

Adding a `#[cfg(feature = ...)]` test fails the census until you add an
allowlist entry **with a reason** — and writing that reason is the moment to ask
the question in §4.

---

## 4. A cuda-gated test is not a test

**The incident.** Three real defects hid behind feature-gated tests. 48 `#[test]`s
never compile on the default build, and 13 of them read as ordinary unit tests —
no `#[ignore]`, no per-test `cfg`, just a plain `#[test]` inside a module gated
at `lib.rs`.

**The rule.** Every device driver needs an **ungated CPU model**. When you add a
gated test, the allowlist reason must answer: *does the kernel it covers have
one?* `gpu_only_test_census` names the three that still do not
(`zkml_cast_quantize_host`, `zkml_ozaki_int8_gemm_host`,
`zkml_goldilocks_ntt_host`) — recorded rather than hidden.

**And `#[cfg_attr(debug_assertions, ignore)]` is banned outright.** Eight
soundness tamper gates carried it, so the default profile — what a developer
runs, what a pre-commit hook runs — skipped exactly the tests that prove the
verifier rejects a forgery. All eight now pass in both profiles; the census
enforces it. "Slow in debug" is not a reason to stop checking soundness on the
profile everyone actually runs.

---

## 5. A test whose reference shares code with the thing under test proves nothing

If the "independent" reference calls the same helper, the same table, or the same
decode as the implementation, the test asserts that a function equals itself. Two
of this repo's total breaks were reference-echoes at the error-code level: with
the guard stubbed to `true`, the reference agreed.

**The rule.** State in the test what the reference is independent *of*. If it
shares anything load-bearing, either replace the shared part with a literal
expected value, or write down which part is not independent.

---

## 6. Fix one, grep for siblings

**The incident.** Four times, a fixed defect survived in a twin. The repo carries
up to four parallel families per argument — base-generic / `_ext` / `resident_` /
`_gpu` — and a fix applied to one leaves the other three live.

**The rule.** Every fix ends with a grep for the pattern across all families, and
where a twin pair exists, an **executable equivalence assertion** between them
(`src/verifier_twin_pins.rs`). "I checked the other one by reading it" is how
this happened four times.

---

## 7. Never weaken a gate for a privacy claim without checking the module boundary

**The incident.** Two total breaks survived review behind the excuse "the test
can't reach that field, it's private". **`mod tests` is a CHILD module** — it
sees every `pub(crate)`, every private field of its parent, and every private
function. The privacy argument was simply false, and it was accepted twice.

**The rule.** Before you accept "the test cannot construct that", construct it.
If the type is in the same file or the same crate, the test can almost certainly
reach it.

---

## 8. Gates must be exercised at PRODUCTION magnitudes

**The incident.** An M1 gate tested at `O(0.3)` missed a floor that destroys
`O(1e-6)` gradients; recalibrated to production magnitudes, the measurement
**inverted by 260×**.

**The rule.** A gate at a toy scale certifies the toy scale. State the production
magnitude the clause must hold at, and either test there or record the gap. This
generalises: `fp8` is only *interior*-scale-invariant, so always ask what the
format does at the **extremes** — "the arithmetic self-cancels so the scale is
safe" was wrong twice.

---

## 9. Unreachable is not deletable

**The incident.** A carry backstop looked dead — no input in the suite reached
it. It catches a widened early return.

**The rule.** Before deleting an apparently-unreachable clause, find the change
that makes it reachable. If you cannot, leave it and write down *why it looks
dead*. Deleting it is a mutation you applied to production and shipped.

The converse also holds and was exercised: `wide::verify_fixed_point_reconstruction`
had the classic vacuous-guard shape, had **no caller anywhere**, and was DELETED
rather than hardened. An unused verifier primitive that silently degrades to
`true` is a trap waiting for its first caller. The distinction is whether the
clause is load-bearing when reached, not whether it is reached today.

---

## 10. A gate must not name a directory, and a scan must prove it found something

**The incident, five times in one pass.** Every source-text gate in this repo was
written against the crate layout of the day it was written — and a TCB split is
precisely the thing that changes the layout. The 2026-08-05 audit found:

| gate | what the layout did to it |
|---|---|
| `test_census::no_test_is_release_only` | never walked `zkml-reduction/src`, so the ban on `#[cfg_attr(debug_assertions, ignore)]` — written *because* eight tamper gates were found parked behind it — was silently unenforced there for five passes |
| `the_reduction_crate_names_no_prover_type` | flat `read_dir`, so `src/bin/zkml_verify_file.rs` — the one file whose whole purpose is to construct no prover object — was the one file it could not see; and a floor of `files >= 12` against a real 38 |
| `the_integration_test_binaries_are_pinned` | walked one crate, so a gate PROMOTED into another read as a DELETION |
| an operand-edge `include_str!` | pointed at one crate's copy of a file that now exists in two |
| `boundary_crate_has_no_dependencies` | decided "is this a dependency section?" by PREFIX, so `[target."cfg(unix)".dependencies]` was invisible and a live, linked `sha2` entered the empty-dependency crate with the gate green |

Only `the_head_row_scale_screen_has_exactly_one_call_site` survived a move, and
only because it had a hard `== 2`. That is the design that worked.

**The rule, in two halves.**

1. **Enumerate from the workspace manifest, never from a directory name.**
   `zkml_reduction::tcb_scan` is the single substrate: `workspace_crates()` reads
   `[workspace] members` plus the root package; `tcb_crates()` DERIVES the
   auditor's trusted base as every workspace crate from which the prover is
   unreachable over *all* dependency sections. A crate added to the workspace is
   scanned from the moment it is a member, and a dev-dependency on the prover
   ejects a crate from its own TCB rather than merely failing an allowlist.

2. **A scan must prove it found something before its silence counts as a pass.**
   `tcb_scan::scan_crate_sources` will not return unless (a) every enumerated
   crate contributed at least one file — named in the panic if not; (b) it read a
   line; and (c) the caller's predicate has been shown to flag a synthetic
   offender AND to pass a synthetic innocent. The positive control is a required
   argument, not a convention: three of the four bypassed gates were green
   because their predicate matched nothing, and every one of them would have been
   red on two lines of synthetic input.

   `the_scan_substrate_sees_every_source_file_in_the_workspace` is the
   conservation law that makes moving a file safe: an independent filesystem walk
   must produce exactly the manifest-derived set, so a file landing where no crate
   claims it turns ONE gate red instead of making every other gate quietly
   short by one file.

**Historical acceptance tests:** The source-move probe at
`full_zkp_training@5a96b5bc:cpu/scripts/tcb_move_a_file.sh` checked coverage
across crates, nested directories and unclaimed source. The boundary probe at
`full_zkp_training@5a96b5bc:cpu/scripts/tcb_bypass_probe.sh` recorded the
before-and-after gate results.

**Corollary — a gate that certifies X must be runnable by whoever trusts X.**
The boundary gates used to live in `zkml-proto`, the crate the split exists to
make untrusted, so `cargo test -p zkml-reduction -p zkml-verifier` could not
certify the code inside the boundary: mutants deleting the Ligero query-count
check, the RS codeword-consistency check and the base A2 scale binding all
survived it. They MOVED (not duplicated — a second copy is what goes stale) into
`zkml_reduction::tcb_scan::tests`, `zkml_reduction::hash_pcs::tests`,
`zkml_reduction::cast::scale_binding_tests` and
`zkml_verifier::sound_inference::codec_census`.

---

## Costs, and what to run when

Measured on the 22-core dev box, `[profile.mutants]`, `-j 4`:

| | cost | cadence |
|---|---|---|
| `cargo test --lib --tests` release | 20s (+ build) | every commit |
| `cargo test --lib --tests` debug | 108s (+ build) | every commit — the census and the tamper gates must pass in BOTH |
| `scripts/mutants.sh diff` | minutes on a normal diff | **every commit** |
| `scripts/mutants.sh subset <tier>` / `inplace` | ~65s per mutant; tier 3 = 56, tier 2 = 401, tier 4 = 872 | on demand, when you touch that tier |
| `scripts/mutants.sh shard K 8` | full target set = **2332 mutants ≈ 42 CPU-hours**, ~5h per shard | **nightly**, sharded |

Tier 3 measured end to end: **21 mutants in 23 minutes**, 17 caught, 3 unviable,
1 survivor (registered GREEN). Full numbers and the per-tier priority order are
in `MUTATION_LEDGER.md`.

The two numbers that decide all of this:

* **rebuild after a one-function edit: 11.8s with `incremental = true`, 192s
  without.** Cargo disables incremental for non-dev profiles unless the profile
  says otherwise. Getting this wrong is a 16× tax and it is silent.
* **the build phase compiles all 33 `examples/` unless you stop it.**
  cargo-mutants runs `cargo test --no-run --package=zkml-proto`, which with no
  target filter links the whole crate 33 extra times.
  `additional_cargo_args = ["--lib", "--tests"]` took the baseline build 259s →
  172s.
* **cold build: 7m43s; `target/` to copy: 918 MB.** So every mode pre-warms an
  in-tree `target/` and passes `--copy-target true`; without it, `-j 4` pays four
  contending cold builds measured at ~470s each on every invocation.

Never run a mutation sweep with `CARGO_TARGET_DIR` set to a shared directory: the
jobs then serialise behind cargo's target lock and the parallelism is fictitious.

And check `scripts/mutants.sh list`'s COUNT. The tier-3 target entry was first
written as `zkml-verifier/src/lib.rs` and matched nothing (the code is in
`sound_inference.rs`, and `--workspace` is needed for a non-root package). A
target-set entry that silently matches nothing is a vacuous bound wearing
different clothes.
