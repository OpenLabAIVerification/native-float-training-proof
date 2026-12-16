# Registered Llama Nano M2 verification on H100

On 15 December 2026, one NVIDIA H100 80 GB generated two consecutive
`TVF8STPC` step proofs with `TVOPT19v5` optimizer archives. The standalone
CPU verifier accepted both proofs against the pre-training registration.
It confirmed that step 2 started with the FP32 master weights and both
AdamW moments committed at the end of step 1. All six handoff checks
passed. A second CPU also verified the saved run.

## What the verifier checked

Each step used one 256-token TinyStories sequence. The first 255 positions
have next-token targets. The verifier checked that the final position
contributed zero loss gradient. It also derived the five backward operand
grids for Q, K, V, AV and H from the FP8 format and the forward computation.
The [archive specification](../../docs/specs/b3_gradient_binding.md#masked-loss-row-and-operand-grids)
explains both additions to `TVF8STPC`.

| Check or measurement | Step 1 | Step 2 |
| --- | ---: | ---: |
| Registered dataset slot | 0 | 32 |
| Supervised loss rows | 255/255 | 255/255 |
| Masked loss row | 1/1 | 1/1 |
| Derived operand grids | 5/5 | 5/5 |
| Backward weight-gradient claims | 342/342 | 342/342 |
| Input-gradient matrix products | 88/88 | 88/88 |
| Forward operand joins | 112/112 | 112/112 |
| Optimizer chunks | 19/19 | 19/19 |
| Proof archive size in bytes | 57,822,872 | 57,813,160 |
| CPU verification in milliseconds | 3,102.9 | 2,828.2 |

The [run script](../../scripts/run_m1_m2.sh) measured 123.642 seconds for
registration, proving and per-step verification. GPU memory peaked at
68,953 MiB in 200 ms samples. The separate registered verification took
6.125 seconds of wall time. The verifier reported 6,115.9 ms internally,
including the two step checks in the table. These measurements describe
one run.

## Rejection checks

The [H100 control suite](../../scripts/run_forgeries.sh) accepted both
valid steps. All 13 negative cases across nine classes reached their
expected checks. For example, the optimizer rejected the inconsistent
weight recast. The separate model-swap case reached the `MR14` equality
check. The [evidence file](run_evidence.json) lists each case and the
check that rejected it.

On 16 December, two [CPU regressions](../../scripts/README.md#registered-m2-boundary-regressions)
replayed the same registered M2 proofs. Both accepted the original chain
and its handoff. Each test changed one expectation in the verifier test
build and checked the rejection separately at each step.

| Mismatch | Expected rejection | Step 1 | Step 2 |
| --- | --- | --- | --- |
| Row 255 numerator | Head opening | Rejected | Rejected |
| Row 255 denominator | Head opening | Rejected | Rejected |
| Layer 0 gate gradient read from the Up slot | `BR14` proof-end opening | Rejected | Rejected |

These six CPU checks and the three one-step runs below are separate
from the 13 H100 controls on 15 December.

## One-step H100 boundary regressions

On 16 December 2026, one H100 generated three complete `TVF8STPC` archives
using the same TinyStories batch in slot 0. Each run registered its own
starting commitment. Only the test producers used alternate conventions.
The unmodified standalone CPU verifier gave the same results on Linux and
macOS. The Mac also checked each step directly against its registered pins.

| Case | What the producer supplied | Standalone CPU result |
| --- | --- | --- |
| Valid control | Standard Nano step | Accepted, including the masked row and all 342 gradient claims |
| `NEW-GPU-1` | Row 255 used 2/2 in place of the required 1/1. Its loss gradient stayed zero. | Rejected at `HeadB3`, opening `{11, 12}` |
| `S6` | The layer 0 gate gradient entered `BR14` in matrix output order instead of the required transpose. | Rejected at `Main0xB8`, the `C2p(ScReduce)` opening |

The standalone optimizer verifier accepted all 19 chunks in each archive.
These tests check the two specific connections within one step. The M2
run above covers the handoff. [CPU replay instructions](../../scripts/README.md#one-step-h100-boundary-regressions)
require the private fixtures.

## Scope and reproduction

The verifier used the `0xf9` development design with `stmt_dev=true`
and `test_support=false`. It checked the prover's registered starting
commitment. Derivation of that state from seed 42 remains unproved. The
development transcript exposes batch token IDs and scales, and the
[privacy analysis](../../FUTURE_WORK.md#1-closing-the-remaining-soundness-and-zero-knowledge-conditions)
for repeated openings remains incomplete.

The [earlier M1 numerical comparison](../04_registered_nano_m1_m2/README.md)
covered a `TVF8STPB` step. This M2 run did not include an independent
full-step numerical comparison.

[run_evidence.json](run_evidence.json) lists the counts shared by both
step receipts, registered epoch checks, timing, and SHA-256 digests of
the packaged GPU source and release binaries used on 15 December.
The digests identify those artifacts. Repacking or rebuilding can change
them. The public summary omits the private archives, statements and
registration required to reverify the run.

To reproduce the checks with new proofs, follow the
[GPU run sequence](../../README.md#exact-run-sequence) with `--steps 2`.
Keep the registration separate from the proof directory. Use
[`tv_m2_verify --f8-epoch`](../../verifier/README.md#registered-verification-and-historical-replay)
and check for `TV_F8_EPOCH VERIFIED`, `proofs_opened=2/2`, `or14_links=1/1`
and `obligations=6/6`.
