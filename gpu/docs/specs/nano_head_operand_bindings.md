# Nano head operand bindings

The declared `0xF9` recipe has two logit-gradient representations. The B.3
head uses its `H2` FP8 cast as the left operand of the head input gradient.
The B.2 A17 guard uses the centered FP32 conversion of the BR14 `dlogits`
field column. The A17 guard discards its scale arrays.

| Relation | Authenticated sources | Destination |
| --- | --- | --- |
| HN1 input | Head O11 `H2` mantissas, tile multipliers, floor and row activity. MR14 unembedding weights in feature-major order and the declared unembedding fraction. | O11 `NormN(Hn1)` in token-major order. The row exponent is `H2.EFloor + (9 - w_unemb_frac) - 18`. The `NormEIn` cells store this exponent plus 3. Row activity is `H2.RowNz`. |
| HN2 input | O11 `HN1` normalized integers and block metadata, O11 `HN0` rounded forward activation, and BR14 `rowscale_vec_16`, the final forward RMSNorm row scale. BR14 stores the integer mantissas at the certified `final_rf_frac`. Multiply them by `2^(14 - final_rf_frac)` to recover the Q14 integers. | O11 `NormN(Hn2)`. The row exponent is the HN1 block exponent minus 14. The `NormEIn` cells store it plus 3. Row activity repeats the HN1 block flag across each block. |
| B.2 `dlogits` A17 guard | BR14 `dlogits`, token-major `[256, 4096]` Goldilocks cells. Center each canonical field representative and round the resulting integer to FP32. Each token row has 32 tiles of width 128. | The guard checks the A17 rule and clamped spread. Its scale words are temporary. |

For HN1, reuse the existing `head.gnf` masked degree-three GEMM reduction.
Authenticate head claims in the head opening and the masked MR14 weight
read in the proof-end opening. Bind the step context, MR14, BR14, the two
head roots, and the declared unembedding fraction before drawing challenges.
The head mask homes are `HEAD_RS_BASE + {48, 52, 56}`, with round masks
starting at `HEAD_RS_BASE + 256`. The weight-opening pad occupies the first
four cells after the TVF8STP4 gradient bridge.

For HN2, the signed row dot is `D[s] = sum_c(Q[s,c] * X[c,s])`.
The two rounded intermediates are `d1 = RNE(D / 2^(8 + op_frac))` and
`c2 = RNE(u_Q14 * d1 / 2^op_frac)`. The head normalizer must consume
`u_Q14 * Q - c2 * X`, with the HN1 block activity and exponents.
The authenticated HN0 operand fraction is `min(F, 12)`. Reserve the
head data interval `[62 << 20, HEAD_DATA_CEIL)` for the HN2 witness and
the head mask interval starting at `HEAD_RS_BASE + 1024`. The BR14
row-scale tie pad follows the four-cell HN1 weight-opening pad.

Retrospective replay checks saved `TVF8STP4` evidence with its original coverage.
`TVF8STP5` requires both head sections and their authenticated openings before
reporting `head_norms=2/2`. It reports `dlogits_a17_domain=1/1` after
authenticating BR14 and checking that the guard passes for the whole committed
operand domain. Centered field integers round to finite FP32 values, and the
A17 clamp bounds the active tile spread. A proof authenticating the GPU's
particular tile maxima and scale words remains open.
The section layout is the Nano proof microbatch, with one sequence of 256 tokens.

## Backward connections in TVF8STP6

| Verified connection | Source and consumer |
| --- | --- |
| `head_tail=2/2` | HN2's signed output words and two block exponents feed layer 7's L1 cast. |
| `interlayer=7/7` | The sum of each pair of N15 and N16 output legs and their block exponents feeds the next lower layer's L1 cast. Both sides open the same canonical BR14 mirror with independent masked challenges. |
| `ce_denom_rows=255/255` | B.2 BR14 and B.3 head commitments agree on the cross-entropy denominators of all supervised rows. The last row uses the head's loss-masked dummy. |
| `attention_denom_layers=8/8` | All eight B.3 backward attention layers use the forward proof's per-head row sums. |
| `vjp_frac_layers=8/8` | All eight B.3 layers derive their MLP VJP fraction from the verified forward operand edge and their attention VJP fraction from the recipe's unshifted FP8 grid. |

The new gradient connections authenticate the operands whose per-tile scale
rules the L1 cast circuits already check. The proof still needs to connect
the cross-entropy and attention numerators to the forward exponential
tables and tie the remaining forward activation mirrors to their producers.
The exact-field A17 test fixture checks centered magnitudes, tile maxima,
the FP32 rounding cutoffs and clamping. Opening those auxiliary witnesses
against the run's BR14 commitment remains production work.
