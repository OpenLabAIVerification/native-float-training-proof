# Nano M1 boundary list

This inventory is for the `0xF9` Nano step with one 256-token sequence, 255
supervised positions, eight layers, width 256, MLP width 1,024, four query heads,
one KV head, head width 64, and vocabulary 4,096. The comparison starts from
the captured incoming FP32 checkpoint and the input at registered slot 0.
It uses the step's declared tensor-wide weight scales, FP8-grid RoPE, frozen
RMSNorm gains, loss rules, and AdamW hyperparameters. Registration records
the start root supplied by the prover. It does not establish that the
checkpoint came from the public seed-42 initializer.

## Values to compare

The required identity of a tensor includes its stage, layer or head when
applicable, shape, element order, representation, and scale. Compare words in
their declared representation. Use canonical Goldilocks words where the
relation is a field operation, signed integers for exact integer lanes, raw
E4M3 codes and their signed exponents for casts, and raw FP32 words for the
optimizer. Record a shared layout or transpose explicitly before comparing.
The SiLU gate uses the value-ordered E4M3 table indices recorded by the capture.

| Boundary | Producer and required values | Consumer and proof home |
| --- | --- | --- |
| Registration and incoming state | Ordered token IDs `[S]`, next-token targets, supervision mask, iteration, FP32 master weights and moments in optimizer order | Dataset opening and verified batch digest, registered `OR14_in`, target and mask rules in the loss |
| Weight recast and embedding | Weight codes and scales in model order, the shared embedding and head table, embedding output `[S,D]` | `A11` opens the committed master words and binds the recast to `MR14`. Forward reads the embedding and all projection weights from `MR14`. |
| Attention pre-normalization | Residual input, row scale `[S]`, rounded normalized operand `[S,D]`, its codes and scales | Q/K/V project the normalized operand. The backward RMSNorm arms read its corresponding inputs and row scale. |
| Q/K/V and attention | Projection results, rotated Q `[H,S,Dh]` and K `[KV,S,Dh]`, V `[KV,S,Dh]`, scores and causal numerators `[H,S,S]`, row denominators `[H,S]`, probabilities, context, output projection, and its residual sum | Forward attention and output projection. Backward reads the corresponding P4 and `BR14` openings. Compare B.2 field probabilities and B.3 Q24 probabilities on their own grids. |
| MLP | Input residual, row scale, normalized operand and its codes and scales, Gate and Up `[S,F]`, gate code, SiLU and SiLU derivative per live recipe, product, down projection, and outgoing residual | Forward SwiGLU and the next layer or final RMSNorm. Backward consumes the matching gate, Up, activation, and row-scale openings. |
| Output and cross-entropy | Final residual and RMSNorm row scale, head operand, logits `[S,V]`, row maxima, centered logits, exponential numerators, denominators, probabilities, and dlogits | The head consumes the tied embedding weights. The loss proof binds the committed logits to B.2 field probabilities and B.3 rounded probabilities over the 255 supervised rows. |
| Backward | Head and each of the eight layers: inputs and outputs of live casts, block exponents and activity, GEMM reductions, nonlinear and residual gradients, weight-gradient integers and scales, and embedding scatter | B.2 exact-field and B.3 integer boundaries as specified by each relation. Layer and head commitments feed the verified joins, then `BR14` binds gradients to the optimizer. |
| Clipping and update | Packed `BR14` gradient values and exponents, converted FP32 gradients, global norm and clip factor, and every outgoing FP32 weight and moment | All 19 AdamW chunks open the committed gradient inputs and bind the updated state to `OR14_out`. |

## Proof extensions

- For every extra scale check, record the committed operand, tile order and
  extent, the scale algorithm actually used at that cast, and the exact
  consumer. Check the tile maximum, cutoff rounding, clamping and activity.
  The already-checked dlogits scale guard and weight-scale checks keep their
  current meaning. Any live cast still relying on prover-only scale selection
  stays open until its committed scale is bound to the cast.
- The forward MLP checks its two data-dependent FP8 scales in the existing
  proof. For the normalized Gate/Up input, the joined exhibit fixes the lower
  cutoff and the non-saturable cast checks the upper cutoff on every element.
  The SwiGLU product uses Form B1 to prove the same bounds per contiguous
  block of 128 channels within a token and to check both exponent extrema.
  At positive fraction `f` the bounds are an attained magnitude greater
  than `224 * 2^f` and an all-element bound of `448 * 2^f`.
  The attention ledger derives
  the Q/K/V grids and requantization fractions from the input, row scales,
  registered weight fractions, RoPE, and the format grids.
- The producer derives `x0_frac` from the BF16 embeddings selected by the
  verified batch and puts it in the inner expectation. The verifier checks
  this declaration and authenticates the values in the token-major `x0`
  slot of `BR14` against the tied embedding table in `MR14`. Since `TVF8STPB`
  the verifier also requires that the declaration was derived from those
  values. This fraction seeds the layer-0 RMSNorm and attention fraction
  ledger. The check uses the optimizer-authenticated tied embedding fraction
  `g = 9 + s` and centered integer magnitude `a = |2^g * x0|` on the E4M3 grid. Zero
  contributes fraction zero. A nonzero normal BF16 value contributes
  `max(0, g + 7 - floor(log2(a)))` and a nonzero BF16-exact subnormal
  contributes 133. This is the BF16 format fraction, including its stored
  significand width. The verifier derives a table of distinct BF16-exact
  E4M3 field values at that scale and admits entries at or below the
  declaration. For a positive declaration, a masked inverse constraint
  checks that the committed count of entries attaining it is nonzero.
  The auxiliary proof authenticates the lookup and attainment constraints,
  and the proof-end opening ties the auxiliary copy to the existing `BR14`
  `x0` slot. The standalone receipt reports `x0_frac_openings=1/1`.
- The exact-field SiLU derivative is joined to the B.3 derivative on each
  layer in the current format. The masked cross-entropy proof authenticates
  the B.2 probability and denominator slots and the B.3 numerators.
  For each new join, record the producer and consumer commitments, their
  layouts and grids, and their place in the opening schedule.
- Allocate any new commitment ranges and opening points together. Check
  disjointness against the padded optimizer read ranges and existing
  regions. Any new required proof data needs an explicit format discriminator
  and its own coverage checks. Historical replay preserves the original
  interpretation of saved proofs.

## Acceptance

Require zero differing words and complete coverage of each required boundary.
Report counts per boundary and keep private tensor contents on the prover side.
The AdamW replay uses the CPU backward reference's gradients. The existing
all-row AdamW check can also localize differences using the captured
gradients. For the integrated result, require the standalone CPU verifier to
accept the proof for the same captured step and registered commitments. The
second step and cross-step handoff are the subsequent M2 check.

## Private diagnostics

Add `--capture-nano-m1 PRIVATE_DIR` to the registered `scripts/run_m1_m2.sh`
invocation for `--steps 1`. Choose a new directory outside the proof output.
The mode captures the same training step, enables the all-row AdamW twin, and
writes the archive digest after standalone step acceptance. The capture files
contain raw model and trace words and belong on the prover's private storage.

On CPU, run the separately implemented Python forward replay from the
registered inputs, then run the project's backward and AdamW references on
its results. Run these from `gpu/` with a private storage directory containing
the capture as `actual` and the proof output as `proofs`.

```sh
python3 experimental_setup/nano_m1_reference/reference.py \
  --inputs "$PRIVATE/actual" --output "$PRIVATE/reference-forward"
cargo run --release -p zkml-proto --features field_k3,stmt_dev,test-support \
  --bin tv_nano_m1_backward_ref -- \
  "$PRIVATE/actual" "$PRIVATE/reference-forward" "$PRIVATE/reference-backward"
cargo run --release -p zkml-proto --features field_k3,stmt_dev \
  --bin tv_nano_m1_optimizer_reference -- \
  "$PRIVATE/actual" "$PRIVATE/reference-backward" "$PRIVATE/reference-optimizer"
python3 scripts/compare_nano_m1.py \
  --actual "$PRIVATE/actual" \
  --reference "$PRIVATE/reference-forward" \
  --reference "$PRIVATE/reference-backward" \
  --reference "$PRIVATE/reference-optimizer" \
  --proof-archive "$PRIVATE/proofs/step0001.tvf8"
```

Replay starts from the registered input words in `actual`. The CPU backward
reference consumes the Python forward outputs. The GPU backward witness also
uses host-produced cast inputs and normalizer legs from the same backward
reference. The AdamW replay uses the project's FP32 rounding primitives.
An error in shared reference arithmetic could therefore appear on both sides
of the comparison.

The comparator checks shape, scale, and exact word bytes. It fails if a required
boundary is missing and checks the archive digest to tie the capture to its
proof. The [256-token M1 comparison](../../experimental_results/04_registered_nano_m1_m2/README.md)
found zero differences across 859 recorded boundaries and 139,942,987
words for a `TVF8STPB` step. The [15 December M2 run](../../experimental_results/05_registered_nano_m2_stpc/README.md)
verified two `TVF8STPC` proofs and the checkpoint handoff. It did not
repeat this numerical comparison.
