# MUTATION_LEDGER.md

> ### ⚠ CITATION HEALTH — audited 2026-08-21
>
> **Of 17 `file:line` citations checked, 2 resolved — but all 24 functions this
> ledger names still exist**, which is what matters for a register of
> unkillable mutants. Same cause: the migration of the crypto leaves into
> `zkml-reduction/src/`. One content note: `proof_bytes` is gone from
> `src/hash_pcs.rs` entirely (now `zkml-reduction/src/hash_pcs.rs:253`) and the
> formula quoted here no longer matches its body. **Run the sweep rather than
> reading the line numbers.**

The measured mutation baseline for the verifier/guard target set, and the
register of functions whose mutants **cannot** be isolated by any test.

Run it: `scripts/mutants.sh subset <tier>` / `scripts/mutants.sh shard K N` /
`scripts/mutants.sh inplace`, then `scripts/mutants.sh gate`. Target set:
`scripts/mutation_targets.txt`. Norms: `GATE_DISCIPLINE.md` §1.

---

## Why a ledger and not just a percentage

A tree-wide mutation score is the wrong instrument for this repo. The finding
that motivated the whole exercise —

> deleting Merkle path verification from **both** Ligero verifiers left all 934
> tests green

— would barely move a percentage, because `hash_pcs.rs` has hundreds of other
mutants that die fine. So `scripts/mutants_gate.py` fails per **function**: a
function with at least one viable mutant, *all* of which survived, has no test
that can tell it from its own deletion. That is the signal.

A fully-surviving function is not automatically a bug. Some clauses are
genuinely unreachable-but-load-bearing (`GATE_DISCIPLINE.md` §9). The rule is
that they must be **recorded here**, in this exact form, which the gate parses:

```
- GREEN `src/file.rs::function_name` -- why no test can isolate its mutants
```

An unrecorded fully-surviving function fails the gate.

---

## Target set

| tier | files | mutants |
|---|---|---:|
| 1 — range checks & encodings | `field_bound.rs` `zkml-reduction/{wide,dyadic}.rs` `scale.rs` | 491 |
| 2 — PCS & transcript | `hash_pcs.rs` `zkml-reduction/transcript.rs` | **428** |
| 3 — auditor boundary | `zkml-verifier/src/*.rs` `verifier_boundary.rs` `proof_wire.rs` | **310** |
| 4 — verifier-side numeric reductions | `reduce.rs` `stark/requant_ext.rs` `stark/norm.rs` | 872 |
| 5 — CPU reference models of CUDA kernels | `gpu_ref_models.rs` | 512 |
| | **total** | **2613** |

Counts re-taken from `scripts/mutants.sh list` on `8aba35a`, 2026-08-05.

> **SUPERSEDED 2026-08-15.** This table is kept for the incident it records, but
> its numbers are no longer the target set: two of its entries turned out to be
> re-export shims contributing zero mutants, and two tiers have been added. The
> current set is 4597 mutants over seven tiers — see the 2026-08-15 section at
> the end of this file, §3.

**THE TARGET SET HAD GONE VACUOUS ON THREE FILES.** The TCB split moved
`wide.rs`, `dyadic.rs` and `transcript.rs` into `zkml-reduction/`, and this list
still said `src/`. cargo-mutants accepts a `--file` that matches nothing in
SILENCE, so half of tier 2 -- the transcript, the terminal binding of every
proof, in the tier this file names as the top priority -- and half of tier 1 were
being skipped while the table above still claimed to cover them. Tier 2 goes
401 -> 428 with the paths corrected. The tier-3 note in
`scripts/mutation_targets.txt` already warned that "a target-set entry that
silently matches nothing is the same failure mode as a vacuous bound"; the class
recurred anyway, through a file MOVE rather than a typo. `scripts/mutants.sh`
now REFUSES TO START on an entry that matches no file.

**The baseline was also RED**, which aborts a run outright rather than degrading
it. `tests/train_profile_residue.rs` asserts a wall-clock share, and that is a
property of the build profile: measured three runs each on this tree and
fixture, `[profile.mutants]` gives 60.9/71.7/60.9% residue (FAIL) against
`--release` 19.5/11.2/11.9% (pass) -- ~40-60x on the same code, because
`lto = false` stops `zkml-reduction`'s field arithmetic inlining across the
crate boundary. Restoring LTO was measured and rejected (one-function
incremental rebuild 2m25s at `lto = false` vs 5m21s at `lto = "thin"`), so
`.cargo/mutants.toml` names its four test targets instead of `--tests`. That is
recorded there as a GAP, and it is safe in one direction only: it can turn a
killed mutant into a reported survivor, never the reverse.

`src/gpu_ntt.rs` is excluded by `.cargo/mutants.toml`: every test that could
kill a mutant there is compiled out on a machine without CUDA, so each one would
be a false MISSED.

**A trap worth naming.** Tier 3 was first written as
`zkml-verifier/src/lib.rs` and generated **zero** mutants — the code is in
`sound_inference.rs`, and cargo-mutants mutates only the package it is told to
test, so `--workspace` is required as well. A target-set entry that silently
matches nothing is the same failure mode as a vacuous bound. `scripts/mutants.sh
list` prints the count; read it.

---

## Measured baseline

### Tier 3 — auditor boundary: COMPLETE

`scripts/mutants.sh inplace src/verifier_boundary.rs`, 21 mutants, **23 minutes**.

| outcome | n |
|---|---:|
| caught | 17 |
| MISSED, unexplained | 0 |
| MISSED, registered GREEN with a reason | 1 |
| unviable (does not compile) | 3 |
| **score** | **17/18 = 94%**, and the 18th is accounted for |

Run twice, before and after the fix, and the two survivors were **different**:

**Survivor #1 — `un_rope`, `delete match arm 1`. FIXED.**

```
src/verifier_boundary.rs:118:13: delete match arm 1 in un_rope
```

`un_rope` decodes `match s.table_format { 1 => Bf16, _ => Fp8 }`. Delete the
`Bf16` arm — every statement decodes as `Fp8` — and the whole suite stayed green.
The boundary's claim is that an auditor holding only a
`SoundInferenceStatement` RECOMPUTES the RoPE cos/sin tables (module doc,
"Derived, not declared"), so a silent format downgrade in the decode has the
auditor rebuild a *different table* than the prover used. Killed by
`the_rope_table_format_round_trips_through_the_boundary_encoding`.

**Survivor #2 — `verify_sound_inference`, `|| → &&`. GREEN, and the "green" is
the finding.**

```
src/verifier_boundary.rs:297:25: replace || with && in verify_sound_inference
```

The guard is

```rust
if !stmt.shape_ok() || proof.layers.len() != stmt.layers.len() { return false; }
```

Under `&&` the arity half stops biting whenever the statement's own structural
screen passes — which for an honest-shaped statement it always does. The layer
counts are the only thing tying "the proof I verified" to "the statement I was
handed" — or so it looked.

Two arity arms were added to `whole_model_rejects_tampered_logits_claim` (a
statement one layer SHORT of the proof, and one LONG), the mutant was re-run, and
**it survived anyway**. The clause is REDUNDANT WITH FIAT-SHAMIR: the statement's
per-layer Merkle roots seed the transcript (`SoundInferenceStatement::roots`), so
a different layer count absorbs a different root sequence, draws different
challenges, and the proof fails arithmetically. The two versions never disagree
about the ANSWER, only about how fast it arrives.

The clause STAYS — `GATE_DISCIPLINE.md` §9, "unreachable is not deletable": it
is a fail-fast that bounds pre-rejection work, and the backstop if transcript
seeding ever stops covering every layer root. It is registered below, and the
code carries the `// MUTATION: GREEN, and here is why` annotation §1 requires.

This is the second-most-useful outcome a mutation run can have, after a real
bug: it converted "we have an arity check" into "we have an arity check, it is
currently redundant, here is what it is redundant WITH, and here is why we keep
it".

This is the payoff shape in miniature: 21 mutants on the **newest and
most-reviewed surface in the repo**, and two live gaps.

ours
### Tier 3 — `zkml-verifier/src/sound_inference.rs`: COMPLETE, 100% (2026-08-05)

`scripts/mutants.sh file zkml-verifier/src/sound_inference.rs`, run twice around
the `pcs_queries` / `MAX_LOG2_DIM` clauses.

| run | mutants | caught | MISSED |
|---|---:|---:|---:|
| as the clauses first landed | 101 | 87 | **14** |
| after the gate work | **88** | **88** | **0** |

**All 14 survivors were in `shape_ok`, and none of them meant "the gate does not
work".** They meant the gate's EDGES were unpinned — the generic weakness of a
long compound condition:

* **8 × `>` → `>=` on the dimension ceiling.** Nothing exercised
  `== MAX_LOG2_DIM`, so an off-by-one in the *refusing* direction was invisible.
  In a liveness clause that is the bug that matters.
* **`final_rf.len() != s || layers.is_empty()` → `&&`.** No fixture violated
  exactly one side. Under the mutant an empty `layers` reaches
  `layers.iter().all(..)`, vacuously TRUE — a statement about no layers passes.
* **`denom.len() == s && denom_field.len() == s` → `||`.** Same shape.
* **`silu_format == SILU_FORMAT_BF16` → `!=`.** Every fixture used FP8, so the
  first disjunct short-circuited and the bf16 arm was never evaluated.

The fix was four tests plus one refactor. The refactor is load-bearing, not
cosmetic: the ceiling moved into `dims_within_ceiling()` because inside
`shape_ok` the `n_s_vars` boundary is untestable at any sane cost — accepting
`n_s_vars == 24` needs a `final_rf` of 2^24 elements (134 MB) to survive the next
line. **A clause that cannot be reached by a test is a clause that cannot be
mutation-gated; splitting it out is the general remedy.**

The mutant count fell 101 → 88 because the ceiling's eight `>` comparisons became
eight `<=` in one predicate, which cargo-mutants enumerates more tightly. Score
is on the new denominator.

### Tiers 1, 2, 4, 5: NOT YET MEASURED

### Tier 2 — PCS & transcript: MEASURED on the 16-core box, 2026-08-05

Base commit **`8aba35a`** (`integration-round7`), snapshot minus
`llama32-1b.zkll`. Box: 16 real cores, `cpu.max = max 100000` (no quota),
`memory.max = 64 GB`. Harness `scripts/mutants.sh subset 2`, `-j 6`,
`CARGO_BUILD_JOBS=3`, `--copy-target`, `--iterate`.

**428 mutants, not the 401 this file used to claim** — see "the target set had
gone vacuous" below. Wall-clock ~40-60 s/mutant of throughput at `-j 6`.

| outcome | n | what it means |
|---|---:|---|
| caught | see table below | a test told the mutant from the original |
| Timeout | 3 | the bit-reversal loop made non-terminating; a hang IS a detection |
| unviable | 10 | does not compile |
| MISSED, **cfg-gated device code** | 71+ | **false MISSED — not in the binary at all** |
| MISSED, **genuine missing gate** | 8 | `proof_bytes`; **FIXED in this commit** |
| MISSED, equivalent mutant | 3 | provably no observable difference |
| MISSED, redundant + demonstrated | 2 | registered GREEN below |
| MISSED, **unexplained** | **0** | |

#### The finding: THREE QUARTERS OF THE SURVIVOR LIST WAS NOT COMPILED

`exclude_globs` drops `src/gpu_ntt.rs` wholesale, and says why: "the tests that
would catch a mutant here are compiled out on any machine without CUDA, so every
mutant would be a false MISSED". That reasoning was never carried past the file
boundary. `src/hash_pcs.rs` contains

```rust
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
impl LigeroPcs { fn fill_padded ... fn finish_commit_gpu ... commit_gpu ... commit_many_gpu }
```

plus a cfg-gated `hash_col_strided_u64`, and nothing excluded any of it. Those
five items produced **71 of the 84 survivors** standing at the 367/428 mark.

VERIFIED, not inferred — `strings` on the compiled test binary
(`target/mutants/deps/zkml_proto-c8ac0176016a18fc`):

| symbol | occurrences |
|---|---:|
| `hash_col_strided_u64` | **0** |
| `fill_padded` | **0** |
| `finish_commit_gpu` | **0** |
| `commit_many_gpu` | **0** |
| `hash_col_strided` (not cfg-gated) | 1 |
| `verify_ext` | 43 |

This is worse than noise. `scripts/mutants_gate.py` fails on a FULLY-surviving
function, and every one of these is fully surviving *by construction*, so the
gate would cry wolf on them permanently — and the one real finding
(`proof_bytes`) sat in the same undifferentiated list. They are now in
`exclude_re`, with the note that **a CPU box cannot say anything about them and
the GPU box must**: re-run tier 2 there with `--features cuda_kernels` and drop
those two lines. This is the same contract `gpu_ref_models.rs` is in the target
set to discharge.

#### THE REAL FINDING — `LigeroProofExt::proof_bytes`, a ONE-SIDED PIN. FIXED.

**All eight** mutants of `proof_bytes` survived:

```
src/hash_pcs.rs:754:9:  replace LigeroProofExt::proof_bytes -> usize with 1
src/hash_pcs.rs:754:32: replace * with /        src/hash_pcs.rs:754:32: replace * with +
src/hash_pcs.rs:755:65: replace + with -        src/hash_pcs.rs:755:75: replace * with +
src/hash_pcs.rs:755:75: replace * with /        src/hash_pcs.rs:755:92: replace * with +
src/hash_pcs.rs:755:92: replace * with /
```

A function whose every mutant survives is exactly what this ledger exists to
catch, and the cause is a defect class this repo has a name for. The gate was

```rust
assert!(measured > structural, ...);
```

**one-sided.** Every one of the eight mutants makes `structural` *smaller*, and a
`>` cannot see a shrink. `proof_bytes` returning the constant `1` passed. The
doc above it claimed "the gap is documented and any future drift is loud";
drift downward was totally silent.

It matters because this is a **published number**. `proof_bytes` is the
historical size oracle behind the proof-size figures this project quotes, and
its own doc said `proof_wire::tests` "pins the two against each other". The pin
existed and did not bite.

FIXED by making it the exact identity it always was. `LigeroProofExt::put`
writes two top-level 8-byte length prefixes plus two more per column (`col`'s
and `path`'s), and the structural count already charges the 8-byte query index,
so

```
measured == structural + 16 + 16 * cols.len()
```

MEASURED on the fixture: structural 5504 B, measured 6160 B, 40 columns —
`5504 + 16 + 16*40 = 6160`, to the byte. Hand-applied three of the eight mutants
against the new pin (`-> 1`, `* -> /`, `+ -> -`): **all three now FAIL**, where
all three passed before.

#### Equivalent mutants — provably unkillable, category (c)

**`RsEncoder::ntt:210` `if i < j` → `<=` and → `>` (2 mutants).** This is the
bit-reversal permutation guard. `bitrev` is an INVOLUTION, so the pairs
`{i, bitrev(i)}` partition the index set and each unordered pair is swapped
exactly once under *either* orientation; disjoint transpositions commute, so the
resulting permutation is identical. `<=` only adds `a.swap(i, i)`, a no-op.
DEMONSTRATED by simulating the exact loop for n = 2..1024: `<`, `<=`, `>`, `>=`
all produce the identical permutation and all equal `bitrev`; only `!=` differs.
No test can ever kill these two. **Do not write one.**

The three `Timeout`s are the same loop's `while j & bit != 0` (`!=`→`==`,
`&`→`|`, `&`→`^`), each of which makes it non-terminating. A hang is a
detection, not a hole.

**`build_tree:305` `if cur.len() >= PAR_MIN` → `<` (1 mutant).** This chooses
`par_chunks(2)` over `chunks(2)`. Both arms compute the same `hash_pair` fold and
rayon's `map().collect()` preserves order — the function's own doc says
"Identical output to the serial build". Inverting the predicate changes only
*which* implementation runs, never the result. A performance switch, not a guard.

#### GREEN, and demonstrated — the arity clause in both Ligero verifiers

```
src/hash_pcs.rs:603:48: replace || with && in <impl MultilinearPcs<F> for LigeroPcs>::verify
src/hash_pcs.rs:885:52: replace || with && in LigeroPcs::verify_ext
```

Column 48/52 is the SECOND `||` in
`*jq != q || col.len() != m_rows || path.len() != depth`. Because `&&` binds
tighter, the mutant reads `*jq != q || (col.len() != m_rows && path.len() != depth)`
— a column of the WRONG length is no longer refused there when the path length is
right. Both twins survived, which is the `fix one, grep for siblings` shape
arriving in the mutation output.

NOT ASSUMED REDUNDANT — MEASURED. Two arms were added to
`ligero_merkle_path_binds_the_queried_column` (a short column and a long one,
each with a correct-length Merkle path, on BOTH the base and ext verifiers), and
both mutants were then hand-applied and the whole lib suite re-run:

| mutant | lib suite under it |
|---|---|
| `603 ` `\|\|`→`&&` (base) | **967 passed, 0 failed** — SURVIVES |
| `885 ` `\|\|`→`&&` (ext) | **967 passed, 0 failed** — SURVIVES |

The clause is redundant with the COMMITMENT BINDING: `verify_path(hash_col(col), ..)`
hashes the whole column into the leaf, so a column of any other length lands on a
different Keccak digest and the Merkle comparison refuses it. Defeating it needs
a collision across two different-length preimages.

The clauses STAY (§9, "unreachable is not deletable"): they are the fail-fast that
stops a malformed column reaching the `col[i]` indexing in the fold below, and the
backstop if the leaf hash ever stops covering the whole column. The new arms stay
too — they are regression guards on wrong-length columns in general, and they are
the evidence for this entry.

#### The transcript half — and the third vacuous-target finding

`zkml-reduction/src/transcript.rs` was measured only on the SECOND attempt. The
first run scored all 52 of its mutants **Unviable**, because
`additional_cargo_args` named zkml-proto's integration binaries and
cargo-mutants scopes its test command to the mutant's own package:

```
cargo test --no-run --profile=mutants --package=zkml-reduction@0.1.0 --lib --test grad_cap ...
error: no test target named `grad_cap` in `zkml-reduction@0.1.0` package
```

That is the vacuous-target failure for the THIRD time in one tier, by a third
route — first a stale path, then a red baseline, then a per-package build error
— and each time the symptom is identical: a tidy number for code that never ran.
A per-TEST filter is package-agnostic; a per-TARGET list is not. Re-run clean:
**37 caught, 11 missed, 2 unviable, 2 Timeout**.

Two of those 11 are the finding:

```
zkml-reduction/src/transcript.rs:185:9: replace Transcript::absorb_u64s with ()
zkml-reduction/src/transcript.rs:285:9: replace Transcript::absorb_bulk_digest with ()
```

**An absorb deleted outright, and nothing broke.** Prover and verifier both stop
absorbing, the transcripts stay in lockstep, every challenge is unchanged and
every proof still verifies — `cancellation is not safety` in its purest form.
What is lost is invisible from inside: the data is no longer BOUND, so it can be
changed after the fact without moving a challenge. And `absorb_u64s` is not a
corner — it binds the row-scale vectors (`scale.rs`), the training leaf counts
and per-layer arities (`resident/model/train_sound.rs`), the reduction scales
(`resident/reduce.rs`), the normalizer words (`stark/norm.rs`) and the LogUp
multiplicities (`logup_float_cast.rs`): ten call sites, all on the sound path.

`different_absorbed_data_yields_different_challenge` existed, but only for
`absorb_field_element`. The pattern had never been repeated per primitive, and a
data-vs-data comparison cannot see a DELETED absorb anyway — only an
`assert_ne!(absorbed, empty)` arm can. FIXED by
`the_bulk_absorbs_ACTUALLY_BIND_their_input`, which pins values, length and
non-emptiness for both primitives. Both mutants hand-applied: both now FAIL.

The third, `108:29 `|| -> &&`` on `if items.is_empty() || width == 0`, is a real
guard on a `pub` entry point: under `&&` a `width == 0` call falls through to
`used.chunks_exact_mut(0)`, which PANICS. Same test now pins both degenerate
shapes as silent no-ops. Killed.

The remaining 8 transcript survivors are 3 profiling-meter mutants (now in
`exclude_re` — `absorb_records` inlines its own M0-A counter, so the
`src/profile.rs` exclusion did not reach it) and 5 equivalent mutants: the
`ABSORB_PAR_MIN` and `bulk_keccak_root` rayon thresholds, the `blocks.len() > 1`
staging-buffer allocation, and the `ABSORB_BLOCK_BYTES / width` block size. None
can change a byte of the absorbed image, and the function's own doc is the
proof: "a sequence of `update` calls is indistinguishable from a single `update`
over their concatenation ... as long as the concatenated byte image is
unchanged, the transcript state is BIT-IDENTICAL".

### Tier 2 — the bottom line

| | n |
|---|---:|
| mutants generated | 428 |
| caught | 310 |
| Timeout (non-terminating = a detection) | 5 |
| unviable (does not compile) | 13 |
| MISSED, **never compiled** (cfg'd-out CUDA code) | 74 |
| MISSED, profiling counters (declared noise) | 3 |
| MISSED, **genuine gaps — ALL 13 NOW FIXED** | 13 |
| MISSED, equivalent mutants (GREEN, proved) | 8 |
| MISSED, redundant (GREEN, demonstrated) | 2 |
| **MISSED, unexplained** | **0** |

Adjudicable population = 428 − 74 never-compiled − 13 unviable − 3 noise = **338**.

* killed as found: **315 / 338 = 93.2%**
* after the gates added here: **328 / 338 = 97.0%**, and the remaining 10 are
  proved unkillable (8 equivalent + 2 redundant), all registered below.

The 13 genuine gaps: 8 × `LigeroProofExt::proof_bytes` (one-sided pin),
2 × `HyraxPcs` (`verify -> true`, `absorb_commitment -> ()`),
3 × `Transcript` (`absorb_u64s -> ()`, `absorb_bulk_digest -> ()`, the
`width == 0` guard). Every one was hand-applied against its new gate and
confirmed to FAIL.

Whole-workspace suite after the additions: **1092 passed, 0 failed, 20 ignored**
(zkml-proto 968, zkml-reduction 79, zkml-verifier 14, grad_cap 1,
out_of_process_verify 5, redteam_edges 8, tranche2_ported_tamper 17).

**What tier 2 could NOT say.** 74 mutants are cfg-gated CUDA code that a CPU box
never compiles, and `commit_gpu` / `commit_many_gpu` / `finish_commit_gpu` /
`fill_padded` / `hash_col_strided_u64` therefore have NO mutation evidence at
all. That is a hole with an owner: re-run tier 2 on the GPU box with
`--features cuda_kernels` and delete those two `exclude_re` lines.

### Tiers 1, 4, 5: NOT YET MEASURED

> **TIER 2 PARTIAL RESULT, 2026-08-05 (remote box, in flight): 18 surviving
> mutants, clustered in `hash_pcs.rs`.** The leaf hash `hash_col_strided_u64`
> can be replaced **wholesale with a constant** and no test notices;
> `build_tree` and `RsEncoder::ntt` comparison swaps survive. This is the same
> under-gated-Merkle-side shape as the `verify_path` deletion that left all 934
> tests green, and it is now evidence rather than anecdote: **the commitment
> side's coverage is measurably weaker than the argument side's.** Recorded in
> `full_zkp_training@a9ec4f3c:cpu/STATUS.md` §6.2 as an open item. Full tier-2 numbers land when the sweep
> finishes.

2276 mutants at the measured ~65s each is **~41 CPU-hours**. That is nightly
work, not session work. Run `scripts/mutants.sh shard K 8` for K in 0..7 —
`--iterate` makes each night resume rather than restart — then
`scripts/mutants.sh gate`, which merges the shard outputs.

Priority order if the budget is smaller than that: **tier 2 first** (401
mutants, ~7h) — that is where the Ligero Merkle-path finding lives and it is the
terminal binding of every proof. Then tier 4 (the softmax-normalizer tie), then
tier 1, then tier 5.

---

## GREEN register — fully-surviving functions with a written reason

*(the gate parses the `- GREEN` lines; keep the backticked `file::function` form
exact)*

- GREEN `src/verifier_boundary.rs::verify_sound_inference` -- the `|| -> &&`
  mutant on the arity clause is redundant with Fiat-Shamir: the statement's
  per-layer Merkle roots seed the transcript, so a layer-count mismatch already
  fails arithmetically. MEASURED: two arity tamper arms were added and the mutant
  still survived. Kept as a fail-fast and as the backstop if transcript seeding
  ever stops covering every layer root (§9).
- GREEN `src/hash_pcs.rs::verify` (the `MultilinearPcs for LigeroPcs` impl) --
  the `|| -> &&` mutant at 603:48 collapses the standalone `col.len() != m_rows`
  rejection into a conjunction with the path-length clause. Redundant with the
  commitment binding: `verify_path(hash_col(col), ..)` hashes the entire column
  into the leaf, so a wrong-length column lands on a different digest. MEASURED:
  short- and long-column arms were added to
  `ligero_merkle_path_binds_the_queried_column` and the hand-applied mutant still
  left the lib suite at 967 passed / 0 failed. Kept as the fail-fast that stops a
  malformed column reaching the `col[i]` fold (§9).
- GREEN `src/hash_pcs.rs::verify_ext` -- the ext twin of the above, 885:52,
  identical clause and identical evidence (967 passed / 0 failed under the
  hand-applied mutant). Recorded separately because the two are separate
  functions and the gate is per-function.
- GREEN `src/hash_pcs.rs::ntt` (`RsEncoder<F>::ntt`) -- the two surviving mutants
  at 210:18 (`<` -> `<=`, `<` -> `>`) are EQUIVALENT MUTANTS on the bit-reversal
  guard: `bitrev` is an involution, so the swap pairs partition the index set and
  either orientation performs each transposition exactly once; `<=` only adds the
  no-op `swap(i,i)`. Demonstrated by simulating the loop for n = 2..1024 -- `<`,
  `<=`, `>`, `>=` all yield the identical permutation. No test can exist. The
  function is not fully surviving (its other mutants die, three by Timeout).
- GREEN `src/hash_pcs.rs::build_tree` -- 305:48 `>=` -> `<` flips the rayon
  threshold `cur.len() >= PAR_MIN`. Both arms compute the same `hash_pair` fold
  and rayon preserves collect order ("Identical output to the serial build"), so
  the mutant changes only WHICH implementation runs. A performance switch, not a
  guard.
- GREEN `zkml-reduction/src/transcript.rs::absorb_records` -- four surviving
  mutants are BLOCKING AND SCHEDULING choices that cannot move a byte of the
  absorbed image: `src.len() >= ABSORB_PAR_MIN` (rayon vs serial fill),
  `ABSORB_BLOCK_BYTES / width` -> `%` / `*` (block size), and `blocks.len() > 1`
  -> `>=` (whether the second staging buffer is allocated at all; it is only ever
  read when `blocks.get(i+1)` is `Some`, which needs `blocks.len() > 1`). The
  function's own doc carries the proof: a sequence of `update` calls is
  indistinguishable from a single `update` over their concatenation, so only the
  concatenated image matters and none of these change it.
- GREEN `zkml-reduction/src/transcript.rs::bulk_keccak_root` -- 361:32
  `level.len() >= PAR_MIN` -> `<`, the same rayon-vs-serial switch over an
  order-preserving `map().collect()`.

- GREEN `src/rowscale_certify.rs::absorb_sum_sq` -- moving the absorb to AFTER
  the `τ_a` challenge, on BOTH sides so the transcripts stay in sync, survives
  every gate in the module. MEASURED 2026-08-05 (M9). Every prover in the suite
  is NON-ADAPTIVE, the lying one included, so none of them cares whether the
  challenge depends on the reveal. The ordering defends against a prover that
  reads `τ_a` first and then solves `Σ_r eq(τ_a,r)·sum_sq_r = <the sum-check's
  own answer>` -- one linear equation in `rows` unknowns -- and carries a forged
  row scale with it. Same class as the `stark::requant_ext` /
  `stark::wide_exp_ext` reveal-after-the-point defects (`full_zkp_training@a9ec4f3c:cpu/SOUNDNESS.md`
  2026-07-25): transcript order is a discipline that cannot be gated from inside
  a fixture.

Two results from the same pass that are NOT green, recorded because the first
draft of each gate named the wrong clause:

* `resident::model::sound`'s `attn.head.num` EQUALITY row and the LEDGER ABSORB of
  the same exponent are each singly survivable and JOINTLY killed (M3 and M3b
  survive; M3c kills). Defence in depth, not redundancy -- with the ledger
  removed, `attn.head.num ±1` was historically ACCEPTED
  (`tampered_exponent_rejected`). Isolating the row alone needs a
  self-consistently-wrong prover, which no fixture expresses; the gate says so
  in its own doc comment.
* `verifier_boundary::head_row_scale_gate`'s in-process arm is GREEN BY
  CONSTRUCTION -- one body serves both entry points today, so no mutation can
  make them disagree. It is a regression detector for the planned TCB split and
  is labelled as one rather than counted as a check.

Two further candidates are already annotated in code and will land here when
their tiers are measured:

* `stark::attn::base::ATTN_EXP_MAX_DELTA_BITS` — the source already says, in so many
  words, "with magnitudes capped at 2^54 a delta can never reach 2^62, so this
  check is unreachable and kills no mutant. It is inherited verbatim from
  `stark::layer_ext` and kept only so the two twins stay diff-identical." That is
  exactly the §1 GREEN annotation, written before this file existed.
* The carry backstop of `GATE_DISCIPLINE.md` §9 — unreachable under current
  inputs, catches a widened early return.

---

## Cost, measured on the 22-core dev box

| phase | `-j 4`, copied trees | `inplace` (serial, real tree) |
|---|---|---|
| cold build (`--lib --tests`, `[profile.mutants]`) | 7m43s, 918 MB | same |
| source+target copy per job | ~28s, 2.77 GB | none |
| baseline build + test | 172s + 22s | **65s + 5s** |
| per-mutant build | 127-451s | **41-95s** |
| per-mutant test | 11-40s | **6-12s** |
| unviable mutant | 5-11s | 5-9s |
| **throughput** | ~60s/mutant | **~65s/mutant** |

Throughput is a wash; `inplace` is far more **predictable**, and its test phase
is honest — under `-j 4` the suite runs 3-5x slower purely from contention,
which is what forced `minimum_test_timeout` up to 420 after 120 produced false
`Timeout` verdicts on mutants that cannot possibly loop.

**Full target set: 2332 × ~65s ≈ 42 CPU-hours.** That is the honest number.

### The two levers that were applied, and the one that was not

1. **`incremental = true` in `[profile.mutants]`.** Cargo disables incremental
   for non-dev profiles unless the profile says otherwise. Measured directly: a
   rebuild after a one-function edit is **11.8s** with it and **192s** without —
   16x, and silent.
2. **`additional_cargo_args = ["--lib", "--tests"]`.** cargo-mutants' build phase
   runs `cargo test --no-run --package=zkml-proto`, which with no target filter
   compiles all **33 `examples/` binaries**, each linking the whole crate.
   Baseline build 259s → 172s.
3. **NOT applied, and worth ~4x if someone cracks it.** Even in `inplace` mode
   the per-mutant build is 41-95s, not 11.8s. The 11.8s figure was measured for
   `--lib` alone; adding `--tests` means re-codegen'ing the test binary, which
   contains every `#[cfg(test)]` module in a 6.7 MB single-crate tree. Splitting
   the crate, or finding a way to rebuild only the lib for mutants whose gates
   live in `tests/`, is where the remaining factor is.

### Recommended cadence

| | what | why |
|---|---|---|
| **per commit** | `scripts/mutants.sh diff` (via `scripts/gate.sh`) | only mutants on lines the diff touched; a normal single-file change is a handful, i.e. minutes |
| **nightly** | `scripts/mutants.sh shard K 8`, K = 0..7 | full target set, ~5h per shard; `--iterate` means each night only re-tests what previously survived |
| **on demand** | `scripts/mutants.sh subset <tier>` or `inplace <file>` | when you touch a tier, BEFORE you claim the gate works |

Never wire `all` into a pre-commit hook.

---

## On merging with `integration-round7` @ `de4a3c7`

That branch (proof serialization, out-of-process verify) landed after this one
forked. Checked against its tree so the merger does not have to rediscover it:

* **`src/proof_wire.rs` (1253 lines, 12 tests) and `zkml-verifier/src/wire.rs`
  (430 lines, 7 tests) are NEW and belong in the target set.** They are a
  hand-written binary codec on the auditor boundary — length prefixes, offsets,
  a `from_bytes` that must reject truncation. That is exactly the shape mutation
  testing is good at and exactly the shape a round-trip test alone misses (a
  codec whose encoder and decoder share a bug round-trips fine —
  `GATE_DISCIPLINE.md` §5). Add both to `scripts/mutation_targets.txt` tier 3;
  tier 3 is the cheapest tier and the one already proven to yield.
* **The census allowlist survives unchanged** (39 / 5 / 2 / 2 both sides) — the
  serialization work adds no feature-gated test.
* **Two pins move**, both recorded in `src/test_census.rs` doc comments:
  `the_integration_test_binaries_are_pinned` gains
  `("out_of_process_verify.rs", 5)`, and `the_ignored_set_is_pinned` goes
  `(7, 29) -> (8, 29)`.
* **`src/verifier_boundary.rs` conflicts are doc-only** — that branch rewrites
  the "What this does NOT buy" module-doc paragraph; this branch adds a comment
  at line 297 and two tests at the end of `mod tests`. Both apply.

### A gap this census does NOT cover

`zkml-verifier` is a separate crate with its own test binary, and
`test_census.rs` reconciles only `zkml-proto`'s. Its test count goes 3 -> ~10 on
that merge and nothing counts it. The fix is small — a second census in
`zkml-verifier/src/lib.rs` using the same `current_exe --list` trick — and it
matters more after the merge than before, because `wire.rs` puts real decode
logic in that crate for the first time.

---

# 2026-08-15 — the harness had not run for two days, and two more tiers were shims

This section records one session: what stopped `scripts/mutants.sh` from
completing a single target file, what the fix does and does not measure, the
per-file scores it produced, and what it did not reach. It is written after the
`2026-08-05` sections above and supersedes their target-set table.

## 1. What was actually broken

Two independent faults, in sequence.

**The one already fixed before this session** (`5291fb2`):
`scripts/mutation_targets.txt` still pointed at `src/field_bound.rs` after the
file moved to `zkml-reduction/` on 2026-08-05, and the stale-path guard
correctly refused to start. It refused for nine days. The guard was right — an
entry matching nothing reports a perfect score for code that never ran — but
nobody repointed the entry, so the refusal read as "the tool is broken".

**The one this session fixed.** With the paths corrected, five of six target
files aborted with

```
ERROR cargo test failed in an unmutated tree, so no mutants were tested
```

and, in the log above it,

```
thread 'a_proof_written_by_one_process_verifies_in_another' panicked at
tests/out_of_process_verify.rs:65:9:
no `zkml_verify_file` executable under .../target/mutants
```

That panic is the test behaving correctly. `tests/out_of_process_verify.rs`
drives the real executables through `std::process::Command`, and its
`verifier_exe()` deliberately refuses to skip when its subject is missing —
"a gate that silently skipped when it was missing would be the vacuous kind".
The bug is entirely upstream of it, and it is the composition of two facts
neither of which is visible from the other:

1. `warm_target()` in `scripts/mutants.sh` built the pre-warm without
   `--workspace`, so the seed `target/mutants` that `--copy-target true` hands
   to every scratch tree contained only the ROOT package's artifacts; and
2. cargo-mutants scopes its own build to the package the mutant lives in
   (`cargo test --no-run --profile=mutants --package=zkml-proto@0.1.0 --lib
   --tests`), and `zkml_verify_file` is a bin of `zkml-reduction` — so that
   build was never going to produce it either.

MEASURED, directly, on this tree:

| command | `target/mutants/zkml_verify_file` |
|---|---|
| `cargo test --no-run --profile mutants --lib --tests` | absent |
| `cargo test --no-run --profile mutants --workspace --lib --tests` | present |

One word. `warm_target` now passes `--workspace`, tests for the BIN rather than
for the directory (a `target/mutants` left from before the fix satisfies `-d`
and would reproduce the outage silently), and follows with an explicit
`cargo build -p zkml-reduction --bin zkml_verify_file` because that bin carries
`test = false` and `--tests` is therefore not *obliged* to build it.

**Why `--lib` did not help, and could not.** `additional_cargo_args` in
`.cargo/mutants.toml` is ADDITIVE. A `--lib` passed on the command line lands
next to the config's `--tests` rather than replacing it, so the integration
tests ran either way. There was no third cause; the appearance of one was this.

Verified end to end: `scripts/mutants.sh file src/verifier_boundary.rs
--shard 0/40` — unmutated baseline **ok** in 261s build + 55s test.

## 2. What the chosen test scope does and does not measure

The fix keeps the integration tests IN. Nothing was excluded to make the
baseline pass, which was the outcome to avoid: a score whose scope silently
drops the integration tests is the flattering failure the target-set guard
exists to prevent. But the scope has three real limits, and two of them are
consequences of the fix itself.

**(a) The verifier binary is never rebuilt under mutation.** It is built once by
the pre-warm and copied into each scratch tree. For mutants in `zkml-proto` this
costs nothing: `zkml_verify_file` does not link `zkml-proto` (that is the whole
point of the TCB split, and `the_verifier_binary_does_not_link_the_prover`
asserts it against the build graph and the symbol table), so no mutant in the
prover crate can change a byte of it. The prover binary those tests drive IS
rebuilt per mutant, so the out-of-process gates do real work on `zkml-proto`
mutants.

**(b) Mutants in `zkml-reduction` used to be scored against that crate's own
tests only. FIXED mid-session — see §7, which is the largest finding in this
entry.** `test_workspace = true` now runs the whole workspace per mutant. It
also closes limit (a) for `zkml-reduction` mutants in passing, because their
build becomes `cargo test --no-run --workspace --lib --tests`, which rebuilds
`zkml_verify_file` WITH the mutation applied. So (a) survives only for
`zkml-proto` mutants, where it costs nothing.

**Every number in §4 below that predates §7 was taken under the old behaviour
and its survivor list is not trustworthy.** Which ones those are is marked.

**(c) `tests/train_profile_residue.rs` is still filtered out** by name
(`--skip the_sound_training_step_is_mostly_keyed`), for the reason recorded in
`.cargo/mutants.toml`: it asserts a wall-clock SHARE, and `[profile.mutants]`
has `lto = false`, which taxes the keyed and unkeyed regions differently
(60.9/71.7/60.9% residue under this profile against 19.5/11.2/11.9% under
`--release`). Also one-directional: it can turn a killed mutant into a reported
survivor, never the reverse.

**(d) `scale::cast_site_diagnosis` is newly excluded.** See §4.

## 3. The target set was reporting scores on two re-export shims

The stale-path guard tests a PROXY — "the entry matches a file" — for the
property that matters, "the entry contributes mutants". The proxy has now been
escaped twice by the same mechanism, a file move that leaves a `pub use` behind.

| entry | mutants | where the code went |
|---|---:|---|
| `src/proof_wire.rs` (tier 3) | **0** | `zkml-reduction/src/proof_wire.rs`, 486 |
| `src/scale.rs` (tier 1) | **0** after §4 | `zkml-reduction/src/scale.rs`, 277 |

`src/proof_wire.rs` is thirteen lines of `pub use zkml_reduction::proof_wire::*;`
plus its test module. `src/scale.rs` is `pub use zkml_reduction::scale::*;` plus
one panic-message formatter. Tier 3's published total of 310 mutants and tier
1's of 491 were both counting a file that had nothing in it.

`scripts/mutants.sh` now runs one `cargo mutants --list` over the whole target
set before starting (~3s at the old size) and REFUSES on any entry that
contributes zero mutants. It fired on `src/scale.rs` within minutes of the
`cast_site_diagnosis` exclusion landing, which is the guard working on its first
day.

**Two tiers were also added**, ahead of being measured and deliberately so.
Tiers 1–5 were drawn when the product claim was proven INFERENCE; it is not any
more. Tier 6 is the training statement (`train_run.rs`, `shard_bind.rs`,
`resident/model/train_sound.rs`, `stark/model/backward_ext.rs`) — a verifier
that accepts a step against the wrong data shard has verified nothing about the
run anyone cares about. Tier 7 is the other half of the 2026-08-05 finding: the
TCB split did not MOVE `hash_pcs`, `stark::norm` and `scale`, it FORKED them, and
each `zkml-reduction` twin's own header calls itself "the VERIFIER half" of a
`src/` module already in a tier above.

Target set: **1766 → 4597 mutants.** The 2613 in the table above was never true
at that size — it predates the fork and double-counted the empty shim.

## 4. Per-file scores

Five runs, all on the 22-core dev box, 2026-08-15, at `-j 4`. **The box was
contended throughout by a second agent running its own four-job cargo-mutants
sweep; load average sat at 90–135 on 22 cores.** Wall-clock figures below are
therefore an upper bound on cost and say nothing about the tool.

### `zkml-reduction/src/wide.rs` — 82/82, **100%**

| | before | after |
|---|---:|---:|
| mutants | 86 | 82 |
| caught | 81 | **82** |
| missed | **5** | **0** |

All five survivors of the box run were in `max_emittable_magnitude`, all five on
one line, and they split into two different findings — see §5. The count drops
86 → 82 because the fix DELETED a clause, removing four of its mutants; the
fifth is now killed by a new gate. Run: 14 min including baseline (~10s/mutant).

### `src/scale.rs` — 9/17 caught, and the number is meaningless

All 17 mutants and all 8 survivors were in `cast_site_diagnosis`. Excluded, and
the entry repointed — §3 and the paragraph below.

### `src/train_run.rs` + `src/shard_bind.rs`, diff-scoped — 24/25 viable, **96%**

The run that answers the brief: `scripts/mutants.sh subset src/train_run.rs
src/shard_bind.rs --in-diff`, i.e. every mutant on a line the last two days of
soundness fixes touched, in the two files the training statement rests on. 27
mutants, **24 caught, 2 unviable, 1 MISSED** — `scripts/mutants.sh gate --score`
reports 96.0% (24/25 viable), `src/shard_bind.rs` 9/9 = 100% and
`src/train_run.rs` 15/16 = 94%. Taken AFTER §7, so the survivor list is
trustworthy.

The survivor:

```
src/train_run.rs:212:24: replace match guard o.len() != n_masters with false
                        in check_run_structure
```

**CLOSED**, and the reason it survived is worth more than the fix. Deleting the
outputs arity check does not make a bad run verify — a wrong-length outputs list
then fails to match the next step's inputs and returns `Link`, or fails to match
`C_N` and returns `FinalAnchor`. The run is still refused. It survived because
nothing asserted WHICH fault, and the fault name is exactly what this function
is for: its doc promises each of reuse, reorder, insert and delete is "refused
here by a named fault rather than by an incidental arithmetic failure three
arguments down". An auditor handed `Link` goes looking for a substituted model
and finds a miscount.

**Generalise it: wherever a verifier's product is that it says WHY, an
`is_err()` assertion is not a gate.** The new test pins all three sites a master
list is counted, not just the mutated one.

`src/shard_bind.rs` contributed 9 viable diff-scoped mutants and no survivors.

### `src/scale.rs` — 9/17 caught, and the number is meaningless

All 17 mutants and all 8 survivors were in `cast_site_diagnosis`. Excluded, and
the entry repointed — §3 and the paragraph below.

### `zkml-reduction/src/hash_pcs.rs` — VOID, then 8/8 on the subset re-run

30 survivors in 54 mutants under the package-scoped default. The eight
adjudicated by hand were all artifacts; re-run with `test_workspace = true`,
**8 tested, 8 caught**. See §7. The remaining 117 of that file are not measured.

### Not reached

Whole-file: `src/shard_bind.rs` (115 total, 10 of them diff-scoped and swept),
`src/verifier_boundary.rs` (11),
`zkml-verifier/src/sound_inference.rs` (105), `zkml-verifier/src/wire.rs` (140),
`src/stark/norm.rs` (147), `src/hash_pcs.rs` (228),
`zkml-reduction/src/proof_wire.rs` (486), `zkml-reduction/src/hash_pcs.rs`
(171), `zkml-reduction/src/stark/norm.rs` (128),
`zkml-reduction/src/scale.rs` (277), `src/stark/model/backward_ext.rs` (696),
`src/resident/model/train_sound.rs` (958).

And, whole-file, everything in tiers 2, 4 and 5, which this session did not
touch at all.

**Why — and the cost table is in §8.** At 3.3 min per mutant, `src/shard_bind.rs`
whole-file is six hours and the two tier-6 giants are three days each. The
session spent its budget on (i) making the harness run, (ii) the one file with a
known survivor list, and (iii) the diff-scoped sweep of the training statement,
in that order, and did not reach the rest. Nothing here was skipped because it
looked clean; it was skipped because it was not started.

Two consequences for how this harness should be used. First, **the per-commit
`diff` mode is the only affordable cadence for `zkml-proto` files** — whole-file
sweeps of that crate belong on a box nobody else is using, overnight. Second,
the cheap tiers are the `zkml-reduction` ones, which is convenient, because §2(b)
says those are also the ones whose numbers are least complete.

## 5. Survivors closed

### `max_emittable_magnitude` — three missing tests and two equivalent mutants

The five survivors were `>` → `==`, `>=`, `<`; `&&` → `||`; and `!=` → `==`, all
on `if limbs.len() > 1 && limbs[1..].iter().any(|&limb| limb != 0)`.

**Three were a missing test.** `>` → `==`, `>` → `<` and `!=` → `==` all make
the multi-limb branch fall through to `limbs[0]`, so over BN254 the function
returns `0xA1F0FAC9F8000000` instead of `u64::MAX`. Nothing in the suite noticed
because the only tested caller, `magnitude_bound_is_effective`, compares the
result against `1 << bits` — an INEQUALITY, which cannot distinguish `u64::MAX`
from any other value on the same side of the bound being asked about. That is
worth generalising: **a bound tested only through a comparison against it is not
tested.**

`max_emittable_magnitude_is_what_the_decode_can_actually_emit` pins the value,
and pins it by round trip rather than by constant — a literal is the exact thing
this function exists to avoid. Each field asserts the number, asserts the decode
REACHES it, and asserts nothing exceeds it.

**Two were equivalent mutants, and that is a finding about the code.** An
arkworks `BigInt<N>` always has `N >= 1`, and `limbs[1..]` on a one-limb slice
is an EMPTY slice rather than a panic. So `limbs.len() > 1` cannot change the
value of the conjunction for any field that exists, which is precisely what
`>` → `>=` and `&&` → `||` surviving was reporting. The clause is deleted rather
than tested. It was not guarding the zero-limb case either — the `else` arm
indexes `limbs[0]` unconditionally two lines down.

So of five survivors on one line, three meant "the test is missing" and two
meant "the clause does nothing", and only reading each one individually says
which. Re-measured after the fix: **82 mutants, 82 caught.**

### `cast_site_diagnosis` — excluded, because a panic message is not a check

Eight survivors, all arithmetic inside the numbers a `panic!` message quotes.
The function is called at three cast sites in `gpu_pipeline.rs` and takes the
`CastError` as an argument: by the time it runs the rejection has already
happened. Nothing it computes can move an accept-or-reject decision.

The nine mutants that DIED are the more interesting half — they died because two
tests assert on parts of the message's wording, so the file's score was a
measurement of how much of a string literal somebody once pinned. Excluded in
`.cargo/mutants.toml`, scoped to the one function.

### Not closed

Nothing else surviving was found, because nothing else was reached.

## 6. A hazard that did not fire, and should be watched

`cast_census::tests::the_top_grid_point_is_not_a_clamp` is a known flake
(process-global census state racing ~1000 other tests; passes in isolation).
cargo-mutants treats a RED unmutated tree as fatal and aborts the entire target,
so a single flaky baseline throws away the whole run — the same total-loss
failure mode as the missing binary, from a completely different cause. It did
not fire in either run this session. If it starts to, the run does not degrade,
it disappears, and the fix is to make the census test not share global state
rather than to skip it.

## 7. The largest finding: half of a verifier file's "survivors" were the tool's package scope

Mid-session, `zkml-reduction/src/hash_pcs.rs` was swept and came back **30
survivors in its first 54 mutants**. A survivor rate over 50% on the file the
2026-08-05 sections above call the terminal binding of every proof is not a
result, it is a symptom. The first eight were:

```
zkml-reduction/src/hash_pcs.rs:43:5:  replace dot -> F with Default::default()
zkml-reduction/src/hash_pcs.rs:43:51: replace + with * in dot
zkml-reduction/src/hash_pcs.rs:43:56: replace * with + in dot
zkml-reduction/src/hash_pcs.rs:43:56: replace * with / in dot
zkml-reduction/src/hash_pcs.rs:43:51: replace + with - in dot
zkml-reduction/src/hash_pcs.rs:55:61: replace * with + in rs_encode
zkml-reduction/src/hash_pcs.rs:60:5:  replace hash_col -> [u8; 32] with [1; 32]
zkml-reduction/src/hash_pcs.rs:101:5: replace absorb_opening with ()
```

`absorb_opening` is the fix for an executed forgery. Omit it and the Ligero
query set becomes a function of the commitment alone — fixed at commit time,
known to the prover before it chooses its row combination — so it can add any
multiple of the query set's vanishing polynomial and open to any value it wants,
with every column check, Merkle path and consistency check still passing. At
real weight dims (n_vars = 24, 40 queries) that space is ~4055-dimensional. Its
doc comment says "leaving it out is fatal".

**Hand-applied, the mutant took 0.03 seconds to die**, in
`zkml_proto::hash_pcs::tests::ligero_query_set_depends_on_the_claimed_opening`.
The gate exists and works. cargo-mutants was not running it, because by default
it runs only the tests of the package the mutant lives in — and the TCB split
put the verifier half in `zkml-reduction` while leaving its gates in
`zkml-proto`.

`test_workspace = true` in `.cargo/mutants.toml`. RE-MEASURED on the same eight
mutants: **8 tested, 8 caught, 0 missed**, 26 min.

Three things are worth carrying forward from this.

**Pessimistic is not the same as safe.** §2(c) tolerates the residue-gate skip
on the grounds that it can only turn a killed mutant into a reported survivor.
That argument does not extend to a 50% false-survivor rate, because
`scripts/mutants_gate.py` fails on a fully-surviving FUNCTION and `dot`,
`hash_col` and `absorb_opening` were each fully surviving by the artifact alone.
The gate would have cried wolf on them permanently, which is the same
drowning-the-signal failure the `hash_col_strided_u64` exclusion exists to stop.
A one-directional error is safe when it is rare and read; at scale it is just
noise with a reassuring justification attached.

**A caught mutant stays caught.** Adding tests can only kill more. So every
CAUGHT verdict taken before this fix is still good, including
`zkml-reduction/src/wide.rs`'s 82/82 — the run that mattered most is unaffected.
Only survivor LISTS taken before it are void.

**A debugging note that cost an hour.** The flag looks like it does not work if
you check the baseline log: cargo-mutants deliberately scopes the BASELINE to
the mutated packages whatever you ask for (`lab.rs`,
`PackageSelection::Explicit(all_mutated_packages)`), and only mutant scenarios
get `PackageSelection::All`. Read a mutant's log, not `baseline.log`.

### The same blind spot, in the script

Found while writing the above: `scripts/mutants.sh diff` ran
`git diff BASE -- src zkml-verifier` and omitted `zkml-reduction` entirely. The
per-commit mode — the cadence the whole discipline is built on — could not see a
change to any of the tiers that live in that crate, which after this session is
most of them. `inplace`'s uncommitted-changes guard had the same two-directory
blind spot, so a hard kill could leave a mutant in `zkml-reduction` and the
guard would report a clean tree. Both now name all three directories.

## 8. What a run costs, and what that means for the cadence

MEASURED on the contended 22-core box, `-j 4`:

| scope | per mutant |
|---|---:|
| `zkml-reduction` mutant, package-scoped tests (the old, wrong behaviour) | ~33 s |
| `zkml-proto` mutant | ~3.3 min |
| any mutant, workspace-scoped tests (current) | ~3.3 min |

The 20x is structural: a `zkml-proto` test build relinks the lib plus sixteen
integration-test binaries at `opt-level = 2`. Correctness costs that 20x on the
`zkml-reduction` tiers, and it is worth it — §7 is what the discount was buying.

The consequence for how this is used:

* **`scripts/mutants.sh diff` per commit is the only affordable cadence**, and it
  is the one `GATE_DISCIPLINE.md` §1 mandates anyway. A normal commit touches a
  handful of mutable lines; minutes.
* **Whole-file and whole-tier sweeps are an overnight job on a box nobody else
  is using.** The target set is 4597 mutants. At 3.3 min/mutant and `-j 4` that
  is about 63 hours; on a quiet box it will be a good deal less, but it is not a
  working-session activity, and this session measured it while a second agent
  ran its own four-job sweep on the same 22 cores (load average 90–135
  throughout).
* The `--iterate` resume is what makes this tolerable: an interrupted sweep
  costs only what it had not reached.

## 9. GREEN register additions

None. Every survivor this session either had a gate written for it (§5,
`max_emittable_magnitude`), was excluded as not-a-check (§5,
`cast_site_diagnosis`), or was an artifact of the tool's package scope and dies
under `test_workspace = true` (§7). Nothing was found that needs a written
reason to keep surviving.

## 10. Session ledger — what ran, in order

| # | scope | mutants | caught | missed | outcome |
|---|---|---:|---:|---:|---|
| A | `src/scale.rs`, `src/shard_bind.rs`, `src/verifier_boundary.rs`, `zkml-verifier/src/*.rs` | 405 queued | 21 | 9 | INTERRUPTED at 32; scale complete, shard_bind 8/115 |
| B | `zkml-reduction/src/{hash_pcs,scale,stark::norm,proof_wire}.rs` | 1062 queued | 23 | 30 | STOPPED at 54 — survivor list VOID, see §7 |
| C | `zkml-reduction/src/hash_pcs.rs`, 8 of B's survivors, `test_workspace = true` | 8 | **8** | **0** | the §7 proof |
| D | `src/{train_run,shard_bind}.rs`, diff-scoped to the last two days | 27 | 24 | 1 | 2 unviable; 96% viable; the survivor closed |
| E | `src/train_run.rs`, the closed survivor and its sibling | 2 | **2** | **0** | the gate verified |
| — | `zkml-reduction/src/wide.rs`, whole file, before and after | 86 → 82 | 81 → **82** | 5 → **0** | the box's known survivors, closed |

Runs A and B were stopped rather than completed, for two different reasons: A
because at 3.3 min/mutant its 405 were 22 hours, B because §7 made its numbers
meaningless while it was running. Both are resumable — `--iterate` skips what is
already caught — and their output directories are on the box.

**The one number to quote from this session** is D: 24 of 25 viable mutants
caught, on every line the last two days of soundness fixes touched in the two
files the training statement rests on, with the workspace scope on. The 24th is
closed and verified by E.
