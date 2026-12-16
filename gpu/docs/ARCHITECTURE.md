# Proof Architecture and Commitment Flow

Each `0xF9` training step produces one composed proof covering forward pass, cross-entropy loss, backward pass, global L2 norm gradient clipping, FP32 AdamW update, FP32-to-E4M3 master weight recast, and cross-step checkpoint handoff (`OR14_out(t) == OR14_in(t + 1)`). The proof runs over Goldilocks (`p = 2^64 - 2^32 + 1`) with `GF(p^3)` challenges, masked sum-check, LogUp-GKR, and WHIR-family `C2'` commitments (fused NTT + BLAKE3).

![One proved 0xF9 training step and cross-step handoff](figures/step_proof_0xf9.svg)

## Commitments per step

- **`MR14` (`(26, 6)`, `2^19` pads/row):** single model commitment shared between `0xB9` forward/backward and the `opt19` optimizer (`57/57` `DeclaredFracs57 = 9 + s_T`, tied embedding and unembedding).
- **`BR14` (`(25, 3)`, `4,096` pads/row):** boundary oracle holding `0xB9` slots `[0, 13,304,832)` and the `B3` integer gradient region `[2^24, 2^24 + 9,699,328)` (`57` weight gradients plus the tied scatter leg). In registered verification, the backward and optimizer proofs authenticate their shared gradient inputs through this commitment.
- **`OR14_in` and `OR14_out` (`(26, 6)`, `2^19` pads/row):** FP32 master weights and AdamW first/second moments (`m`, `v`) carried across consecutive steps (`6/6` handoff obligations).
- **`H_D`:** registered dataset Merkle root; each step opens a distinct batch digest at a distinct slot index (`0` and `32` in the 2-step chain).

## Two-crate verifier isolation boundary

The verifier boundary is enforced by Cargo's one-way crate graph (`zkml-verifier <-- zkml-reduction <-- zkml-proto`):

- `verifier/zkml-verifier/` has an empty `[dependencies]` table and owns only the public statement structs, wire codecs, and expectation schemas (making it a compile error for a statement to hold a prover handle or device pointer).
- `verifier/zkml-reduction/` is the actual CPU verifier crate (and shared bit-exact field/transcript leaves). It compiles the standalone CPU verifier binaries (`tv_m2_verify`, `tv_opt19_verify`, `zkml_verify_file`) and never depends on `zkml-proto` or CUDA.

## Registered coverage and open conditions

Registered verification requires `TVF8STPC` with `TVOPT19v5` for every
step. In the [15 December M2 run](../experimental_results/05_registered_nano_m2_stpc/README.md),
the CPU verifier checked the masked loss row and derived all five backward
operand grids for each step. It also verified 342 backward GEMM claims per
step, nine floor-exponent blocks on each side of `BR14`, the tied embedding
scatter, head and layer joins, and all six checkpoint handoff obligations.
[B3 gradient binding and archive history](specs/b3_gradient_binding.md)

The verifier checks that the first incoming state matches the prover's
recorded start root. Its relationship to the public seed-42 initializer
remains outside the proof. The development statement, host witness staging,
public transcript values, and privacy analysis for two openings remain
disclosed conditions. Older archives retain their original coverage in
retrospective replay. [Verifier modes](../verifier/README.md) · [Remaining proof work](../FUTURE_WORK.md)

For detailed protocol specs and the reading order, see [`README.md`](README.md).
