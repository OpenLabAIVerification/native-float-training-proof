# Future Work: Soundness Closure, Full-Epoch Scaling, and Multi-GPU Parallelism

The [15 December Nano M2 run](experimental_results/05_registered_nano_m2_stpc/README.md) verified two `TVF8STPC` development proofs with `TVOPT19v5` optimizer archives. This roadmap covers the remaining proof conditions, a 488-step (`4.0M`-token) short epoch, and larger models. The [original H100 measurements](experimental_results/02_proved_training_h100_sxm/README.md) describe an earlier proof and verifier, including the 25-step stability run. Figures use `[M]` for measured results, `[D]` for derived figures, `[E]` for estimates, `[C]` for datasheets or publications, and `[I]` for inferences from code.

## 1. Closing the remaining soundness and zero-knowledge conditions

Both `TVF8STPC` steps passed the masked final loss row and five derived operand grid checks. The standalone verifier also checked all 342 backward GEMM claims, nine floor-exponent blocks on each side of `BR14`, the tied embedding scatter, both layer-0-to-H6 checks, head and layer joins, forward operands, attention and loss numerators, SiLU derivatives, dlogits and `gnf` A17 guards, and the initial embedding fraction. The [format history](docs/specs/b3_gradient_binding.md) identifies the coverage of older archives.

- **Start authorization and development scope.** The registrar records the prover's proposed starting root. Verification checks equality to that root. Linking it to the public seed-42 initializer remains open. The current statement is `DEV 0xf4` and uses 256 tokens per step, frozen RMSNorm gains, tensor-wide weight scales and FP8-grid RoPE.
- **Independent numerical comparison.** The [earlier M1 comparison](experimental_results/04_registered_nano_m1_m2/README.md) used `TVF8STPB` and shared some reference arithmetic with the prover. The two `TVF8STPC` updates still need an independent numerical comparison.
- **Backward and public transcript.** The verifier still discloses the exact-field forward `C1b` clear parts, `d_rows`, public `D_pub`, reference independence, auditor pins and step scope. The backward trace uses host staging. Batch token IDs, per-tensor weight scales and any `normed_exhibit` are visible to the verifier. The current format derives the five backward grids from public information. The host also reads the clipping factor for validation.
- **Two-opening privacy (`TV-C11`).** `MR14` and `BR14` are opened by two proofs in a step, and successive proofs open the shared `OR14` handoff. The `H1-ZK-E` amendment, simulator and pad accounting for the composed openings remain open.
- **Optimizer and deployment boundary.** Open conditions include `OC6` GPU atomic multiplicities, host-side mask generation, 19 per-chunk openings and scrubbed device-to-host staging of weights. The legacy v4 query count (`TV-C01`) still needs reconciliation. A record statement for Nano remains future work.
- **Regression coverage.** The saved-archive tests cover registered verification, historical replay and [two mismatches in the verifier’s expected inputs](scripts/README.md#registered-m2-boundary-regressions). The [one-step H100 cases](scripts/README.md#one-step-h100-boundary-regressions) also cover two producer-side mismatches. Replaying them requires private archives.

## 2. Historical GPU idle time and optimization targets

The original quiet H100 80GB SXM trace measured `23.44%` kernel-union GPU busy (`11.393 s` of kernel execution in a `48.615 s` span across `252,486` launches `[M]`). It identifies idle time across the run. The saved main-body logs lack a detailed breakdown to attribute that idle time to individual stages. Host witness staging and device-side control loops are candidates for profiling and optimization. A `3-4x` speedup of the original `27.1 s` `0xB9` phase would put it at `6.8-9.0 s` `[D from E]`. The performance projections below use that historical baseline. [Original Nsight trace summary](experimental_results/02_proved_training_h100_sxm/nsys/NSYS_BUSY.txt)

## 3. Full 488-step (`4.0M`-token) `S = 8,192` epoch on `8x` H100

The one-hour H100 test exercised exact gradient accumulation over 32 micro-batches and a joint opening. The production `S = 8,192` step proof remains open. The single-shot `B = 32` design reaches the `ZK_MAX_ELL = 25` ceiling and is projected to exceed 80 GB HBM `[E]`. [Full-batch kill test](experimental_results/03_full_batch_8192_scaling_study/kill_test_report.md)

- **Kill-test measurements (`[M]`).** `32/32` real TinyStories micro-batches accumulate with `0/9,699,328` wraps (`max log2|sum N| = 55.920`, `6.08` bits below `2^62`) and `0/8,650,752` FP32 differences against the one-shot `K = 8,192` comparison. A joint `O_end` opening took `62 ms` to open and `5 ms` to verify, with `1.11 MB` of proof data. The historical test recorded a `68,949 MiB` (`67.3 GiB`) peak during the optimizer phase. The `i64` gradient accumulator uses `74 MiB`.
- **Required implementation (`~3,750` LoC `[E]`, detailed file-by-file in `kill_test_report.md` Section 6):**
  1. Replace the per-micro-batch `RowMaxSum` cast check with a step-level floor gate across all 32 micro-batches (a soundness change requiring separate-author CPU reference, GPU twin, verifier arm, and malicious-prover tests).
  2. Refactor `0xB9` into a phased transcript (phase 1 commit all micro-batches and drop rows; phase 2 prove each wgrad GEMM once over `K = 8,192 < 2^17`; phase 3 restore and open each micro-batch's single layer opening; phase 4 joint `O_end` + `opt19` with `n_tgt = 8,160`, shift `36`).
  3. Add a device `i64` accumulator kernel with `< 2^62` overflow refusal (`74 MiB`).
  4. Build an 8-GPU coordinator/worker dispatcher (`4` micro-batches per GPU per step, moving `~2.8 GB` `[D]` of wgrad operands to GPU 0 over pinned shared memory or sockets with `0` secret files).
- **Projected `8x` H100 SXM (`$35.12/hr`) 488-step (`4.0M`-token) epoch cost `[D from E]`.** The model estimates `~114.6 s/step` and `15.5-15.8 h` (`~$544-$554`) at the historical `0xB9` rate. It projects `4.8-6.0 h` (`~$167-$210`) if the proposed phase speedup in Section 2 is achieved.

## 4. Scaling up the model ladder: Llama Micro 150M, Llama 3.2 1B, and 8B

| Model Rung | Exact Params | Per-Layer Domain (built / `S = 8,192`) | FP32 State (`W, m, v` in + out) | 1x H100 80GB Fit | B200 192GB Fit |
| --- | ---: | --- | ---: | --- | --- |
| Llama Nano 8M (built) | `8,655,104` `[M]` | `2^26` (`S=256` built) `[M]` / `32 x 2^26` micro-batched `[D]` | `0.21 GB` `[D]` | Fits in the measured historical run (`67.3 GiB` peak `[M]`) | Estimated fit `[E]` |
| Llama Micro 150M (`L=16, d=768, 12q/3kv, ffn=3,072, V=16,384`) | `149,447,424` `[D]` | `2^31` (`1.31G` cells `[E]`) | `3.6 GB` `[D]` | Tight (forward/backward layer split drops to `2^30`) `[E]` | Fits `[E]` |
| Llama 3.2 1B (`L=16, d=2,048`) | `1.236B` `[D]` | `2^31` (`1.41G` cells `[E]`) | `29.7 GB` (`6.3 GB` tied head `[D]`) | Needs per-layer state streaming from pinned host RAM `[E]` | Fits resident `[E]` |
| Llama 3.1 8B | `8.03B` `[C]` | `2^32` `[D]` | `96.4 GB` per state `[D]` | Requires witness split (TP or token chunking) + state streaming `[E]` | `2^32` layer fits with state streaming `[E]` |

**Memory study for 150M and 1B.** The original Nano run reported about `67.3 GiB` for the entire optimizer phase and `29.1-29.9 GiB` for optimizer pass 1 `[M]`. These are distinct process peaks. A larger-model memory study needs to measure allocation lifetimes, retained pools, table size and chunk size before selecting a streaming or chunking strategy. Linear scaling from the historical phase peak would conflate those terms. Full-fidelity larger-model runs also need trained RMSNorm gains and per-tile `[-126, 126]` scales.

## 5. Distributed parallelism and collectives (DP, Step, PP, and TP AllReduce)

- **Data Parallelism (exact `int64` AllReduce):** our recipe defines each weight gradient as one RNE cast of an exact integer sum over all tokens. Any DP split must AllReduce `int64` (or field) partial sums *before* the RNE cast. That makes the gradient sum strictly order-independent across ranks at `2-4x` the wire bytes of FP32/BF16 AllReduce (`74 MiB` per Nano step `[M]`; `[D]` for scaling). Every collective result must be bound into the step transcript.
- **Step parallelism (multi-GPU epoch proving):** once boundary state commitments (`OR14`) are recorded by the unproved exact trainer, independent steps prove in parallel across `N` GPUs with linear epoch speedup and zero inter-GPU collectives `[I]`. This is the highest-efficiency multi-GPU strategy up to at least 1B parameters `[I]`.
- **Pipeline / layer split (PP):** splitting layers across ranks for low-latency short chains adds only `~0.1%` committed elements `[D]` for cross-stage boundary commitments.
- **Tensor Parallelism (TP AllReduce):** TP becomes necessary only when a single layer's witness or state exceeds one GPU (first hit at Llama 3.1 8B on H100 80GB at `S = 8,192`) or when single-step latency is strictly bounded. Proving TP requires either a distributed commitment across sharded HBM (with per-round `72 B` extension-field AllReduces during sum-check) or per-rank proofs that add `+8.3%` committed elements and `512` doubly-opened partials per 8B step at `R = 4`, moving `268 MB` per TP AllReduce vs `67 MB` in BF16 `[D]`.

## 6. Hardware roadmap and model-family choices

- **Blackwell and Rubin INT8 cliff:** dense INT8 tensor-core throughput drops from `1,979 TOPS` (H100) and `4,500 TOPS` (B200) to `166.7 TOPS` (GB300) and `250 TOPS` (Vera Rubin projected) `[C]`. Because today's Goldilocks prover is `INT32`-bound rather than INT8-tensor-bound, the cliff hits the exact trainer witness rather than the prover (even at 8B, the GB300 INT8 witness is `~2-4%` of total proof time `[D, E]`). Retaining the split-K FP8/BF16 limb fallback path (`prover/src/ozaki_float.rs`) is a candidate path on future GPUs without native INT8 MMA once a per-SKU exactness KAT passes `[I]`.
- **MXFP8 co-design:** MXFP8 uses shift-only power-of-2 scales and runs natively on `sm_100`/`sm_103`/`sm_120` `[C]`, requiring a `13.4`-binade spread clamp at `K = 8,192` `[D]` and an extra activation copy along `1x32` K-blocks; it is a clean post-M2 K1 ablation arm.
- **Dense models before MoE:** every dense proof primitive (GEMM sum-check, casts, AdamW, handoff, masks) carries straight into an MoE layer, whereas MoE adds oblivious expert routing, batch-coupled router loss, and an optimizer state commitment that scales with total parameters (`18 x P_total`, which is `18.1x` for DeepSeek-V3 `671B/37B` and `23.5x` for Llama 4 Maverick `400B/17B` relative to an equal-active dense model `[D]`).
