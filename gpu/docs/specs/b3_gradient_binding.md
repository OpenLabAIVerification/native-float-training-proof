# B3 gradient binding for the composed GPU step

AdamW and the backward proof open the same `BR14` root. The development
archives record which connections the standalone verifier checks. Registered
verification requires `TVF8STPC` with `TVOPT19v5` for every step. Use explicit
`--f8-replay-epoch` mode to check older formats under their original proof
rules.

| Step archive | Backward-to-optimizer checks |
| --- | --- |
| `TVF8STP2` | The optimizer opens its gradient inputs against `BR14`. |
| `TVF8STP3` | Adds 342 authenticated backward GEMM claims. |
| `TVF8STP4` | Adds nine floor-exponent blocks, the tied embedding scatter and both layer-0-to-H6 checks. Requires `TVOPT19v5`. |
| `TVF8STP5` | Adds the [HN1 and HN2 operand connections and the dlogits A17 pass condition](nano_head_operand_bindings.md). |
| `TVF8STP6` | Adds the [head and inter-layer gradient connections, denominator ties and VJP fractions](nano_head_operand_bindings.md#backward-connections-in-tvf8stp6). |
| `TVF8STP7` | Adds the attention and loss numerator proofs, the attention probability transpose, the layer RMSNorm row-scale and MLP Up joins, and exact A17 dlogits scale selection. |
| `TVF8STP8` | Adds 88 layer input-gradient GEMM reductions, 56 masked MR14 weight openings, 112 forward operand joins, and local attention, RoPE, RMSNorm, SwiGLU and residual backward checks. |
| `TVF8STP9` | Adds eight masked equality openings that bind the B.2 exact-field SiLU derivative to the B.3 derivative checked against the forward gate code. |
| `TVF8STPA` | Adds the exact A17 guard for B.2 `gnf`. One masked opening ties the committed tensor to the backward computation, and a second is used by the scale proof. |
| `TVF8STPB` | Adds a masked lookup that derives the initial BF16 embedding fraction from the gathered `x0` values and the tied embedding weight scale. |
| `TVF8STPC` | Requires the final masked loss row and derives all five common operand grids. The `TVH1GNF8` bridge omits the five legacy grid bytes. |

## Masked loss row and operand grids

- Positions 0 through 254 have next-token labels. Position 255 has no label.
  The existing numerator and denominator joins cover the 255 supervised
  positions. B.3 reads all 256 positions, so it also needs a check on the last.
- The verifier fixes the last target to token 0. After the step context,
  `BR14` and both head roots are fixed, it draws a vocabulary point and
  an independent coefficient. One linear opening checks the last row's
  numerator against the unit vector at token 0 and its denominator against 1.
  The existing rounded division then gives the target probability 1 and zero
  gradient for every token. The receipt reports `masked_loss_row=1/1`.
- The prover and verifier use the same integer grids. Q, K and V use the
  E4M3 alphabet fraction 9. AV uses the largest checked `avn` across all
  eight layers, bounded by the forward requantization rule. H uses the
  largest `h_s + h_shift`, floored at zero, including block descaling.
  Each layer checks its own shift when opening its operands. The verifier
  requires all 112 operand joins before reporting `operand_grids=5/5`.
- The new archive has a distinct seal domain. Registered verification
  rejects the older versions. Historical replay keeps their original rules
  and does not report the new checks.

## Proof interface

- The verifier derives the 57 GEMM layouts from the Nano step design and its
  canonical head and layer layouts. The archive carries the masked values and
  sum-check messages.
- Each of the nine producer sections binds the step transcript, its producer
  roots and the `BR14` root before deriving the GEMM challenges. The head and
  layers authenticate four operand claims per GEMM, 228 in total.
- Each GEMM has a reserved block in `BR14` for its round masks and one output
  mask. The two claims per GEMM use this same mask home. The existing
  proof-end opening authenticates those 114 claims.
- Layers build the `O2` cast reads at the GEMM points and give distinct
  masked reads to GEMMs that consume the same cast. The CPU verifier requires
  the producer and proof-end openings before it reports 342 authenticated
  claims.

### Floor exponents and embedding scatter

- The eight layer producers and the head open their floor exponents against
  the same nine blocks in `BR14`. The optimizer opens those blocks against
  its own committed floor columns, so it uses the exponents from the
  authenticated casts.
- The embedding-scatter proof checks that the `BR14` scatter equals the
  sum of the committed H6 cast values at each token ID in the verified batch.
  Repeated tokens contribute to the same row. AdamW already opens its scatter
  input against that `BR14` data.
- The CPU verifier checks the source and `BR14` openings before reporting
  backward coverage. For the composed step it also requires the optimizer's
  floor openings. The training arithmetic stays the same.

### Layer 0 to H6

| What H6 reads | Layer 0 source | H6 destination | Equality checked |
| --- | --- | --- | --- |
| Signed gradient integers | Final normalizer `N15+N16` `q_out` in layer 0 O1 | `CastW(H6)` in head O11 | Transpose the token and channel axes. The two 8-bit halves of the opening point swap places. |
| Block exponents | The same normalizer's two `EBlk` cells in layer 0 O1 | `CastGrid(H6)` in head O11 | Repeat both 128-token block exponents for every channel. Account for the grid's encoding offset. |

Each equality uses its own mask and transcript challenge. Both sections
commit their mask homes before the verifier derives the points from the step
context, BR14, the head roots and the layer-0 roots. The proof carries two
masked evaluations in integer, then exponent order. The layer-0 and head
proofs authenticate them in their existing openings. The standalone verifier
requires both before reporting `h6_handoff=2/2`.

### Additional backward operands

| Consumer | Authenticated source and layout |
| --- | --- |
| Attention division `L12.e` | P4 exponentials in `[head, query, key]` order. The layer opens to a packed causal mirror in BR14, and P4 opens the same mirror at its own point. Each strictly upper block represents zero. |
| Attention cast `L13` | `L12.p` on Q24. The layer proof swaps query and key in the opening point and checks the cast's input grid. |
| Loss numerator | The forward head's full logits. The loss proof checks the row maximum, centered logits and the declared exponential table. It binds the numerator to B.2 through the field product `p × D` and to B.3 before Q24 division across all 255 supervised rows. |
| Layer RMSNorm VJP row scales | Each `rowscale_vec` in BR14. The join converts the declared forward mantissa into the Q14 units of the matching VJP arm in the layer. |
| MLP Up in the backward `N1b` normalization | The forward P4 Up evaluation, converted to the declared integer grid. The early layer and late P4 openings read the same BR14 mirror. |
| Gradient input to `N1b` | The `N1` quotient, block exponent, and activity bit. The incoming exponent includes the declared Up fraction. |
| Paired backward casts | Eight pairs per layer share signed inputs under transpose and map back to the same token-block exponent grid. Each cast keeps its own quantization tiles. |
| Dlogits A17 scales | Four contiguous, masked BR14 views of 64 token rows each. Auxiliary proofs check every tile maximum, the FP32 rounding cutoffs and the row-clamped exponents. The training guard discards the scale words. |
| Casts `L23` to `L29` in `TVF8STP8` | Masked joins to the forward SwiGLU product, attention output projection inputs, rotated Q and K, V, and both normalized FP8 operands. The proof checks the token, channel and head layout and the scale between the representations. Through `TVF8STPB`, the archive supplies the five common backward operand grid exponents for H, AV, Q, K and V. |
| RMSNorm adjoints `N4` and `N15` | The layer proof checks row dot products and elementwise numerators from the authenticated normalized inputs, reciprocal RMS values and upstream gradients. |
| Softmax and RoPE adjoints | The softmax check authenticates the row dot and score gradient using the `N7` gradient and `L12.p`. The RoPE checks bind both Q and K adjoints to the registered rotation tables. |
| SwiGLU adjoints | A masked join authenticates the forward gate code. A joint lookup checks SiLU and its derivative for that code, and both activation values feed the checked gradient products. |
| B.2 SiLU derivative in `TVF8STP9` | B.2's `dsilu` product reads `BwdDsiluPrime` and B.3's SwiGLU lookup reads `SILU_PRIME`. Both columns hold the raw E4M3 derivative in the field, in token-major order. A separate challenge after both roots are committed ties the columns using the dedicated mask at per-layer index 14. The verifier requires `b2_silu_prime_layers=8/8`. |
| Residual leg `N5` | The exponent handoff also authenticates incoming block activity, including the connection from the head to layer 7. |

## Validation and remaining work

On 15 December 2026 the standalone CPU verifier opened both proofs from
the [registered H100 M2 run](../../experimental_results/05_registered_nano_m2_stpc/README.md).
Each `TVF8STPC` receipt reported `masked_loss_row=1/1`, `operand_grids=5/5`,
`b3_forward_operands=112/112` and `b3_wgrad_claims=342/342`. The outgoing
`OR14` of step 1 matched the incoming `OR14` of step 2. All six handoff
checks passed. This run did not include an independent numerical comparison.

Targeted CPU fixtures verify the 57 reductions across all nine producer
sections and the 342-claim inventory against reference cells. The floor,
scatter and H6 fixtures check signed exponents, repeated token IDs, the
integer transpose and inactive blocks. The standalone CPU verifier replays
both steps of the existing H100 `TVF8STP6` run and checks the checkpoint
handoff. The CPU regression checks that backward and optimizer facts with
different `BR14` roots are rejected. The separate, opt-in CLI test requires
a `TVF8STPC` first step and its separately retained registration.
It verifies the original proof bytes and substitutes a different optimizer
root at the equality check.

Two [registered M2 regressions](../../scripts/README.md#registered-m2-boundary-regressions)
exercise earlier checks against the unchanged H100 proofs. One asks the
verifier to check a different numerator on row 255, then a different
denominator in a separate replay. The other checks the layer 0 gate gradient against
the slot for the same-shaped Up projection. The backward GEMMs and shared
`BR14` root stay fixed. The tests require refusal at the head opening
and the proof-end opening respectively. Both use the verifier's test
build to supply the mismatch.

The [one-step H100 regressions](../../experimental_results/05_registered_nano_m2_stpc/README.md#one-step-h100-boundary-regressions)
changed the producer instead. The standalone verifier rejected a
noncanonical masked row at the head opening and a misordered layer 0
gate gradient at the `BR14` proof-end opening.

The seven linear input-gradient GEMMs per layer read the corresponding MR14
weights and feed `N1`, `N2N3`, `N6` and `N12N14`. The four attention
input-gradient GEMMs per layer feed `N7`, `N9`, `N10` and `N11`. A CPU
fixture checks all 11 GEMMs and their 15 cast openings in layer 0 against
the Nano reference trace. Both steps of a full H100 `TVF8STP8` run passed
standalone CPU verification with the checkpoint handoff under that archive's
original rules.

The [earlier `TVF8STPB` M1 run](../../experimental_results/04_registered_nano_m1_m2/README.md)
on H100 passed standalone CPU verification. Its separate
numerical comparison found zero differences across 859 recorded boundaries
and 139,942,987 words. The replay uses a separately implemented Python
forward pass and the project's CPU backward and AdamW references. The GPU
backward witness takes host-produced cast inputs and normalizer legs from the
same backward reference.

The 12 December CPU verifier accepted the saved `TVF8STPB` M1 and M2
archives under its then-current registered policy. The saved-archive
regression refused historical `TVF8STP8` and `TVF8STPB` runs under registered
verification and accepted them under retrospective replay. [Verifier modes and regression coverage](../../verifier/README.md#registered-verification-and-historical-replay)

Record-mode builds continue to refuse this development statement.
Two-opening privacy remains open. See the [Nano M1 boundary list](nano_m1_boundaries.md)
for the embedding fraction proof and numerical comparison.
