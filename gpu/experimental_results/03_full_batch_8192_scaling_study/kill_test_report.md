OPT1_KILL_TEST PASS

# Option 1 kill test: M = 32 micro-batch accumulation for S = 8,192 tokens per step

Date: 2 Dec 2026. Host: 1x H100 80GB HBM3 SXM (224 cores, 2 TB RAM), quiet (0 MiB, 0 compute apps before each run). Status: lane debug probe (`[DEBUG-METRICS, NOT CLOSED-WEIGHTS]`, not a step proof, never a row of record). Source: `analysis/s8192_epoch_study_2026-12-02.md` Section 4.

## 0. Verdict

PASS on the 3 halting criteria that test Option 1 itself: 0 wraps, exact integer and FP32 parity of the 32 micro-batch sum against a 1-shot K = 8,192 step, and 0 verifier misses (5 of 5 controls refused, 2 of 2 honest re-verifies accepted, rc arm `rc=1` forged, `rc=0` honest) `[M]`.

The historical run exceeded the proposed 50 GiB cutoff. Device use before the trim was 2,145 MiB for step 1 and 3,437 MiB for step 2 `[M]`. Trimming before `opt19` changed the device-wide high-water mark from 68,687 to 68,437 MiB at step 1 and from 68,951 to 68,949 MiB at step 2 `[M]`. Both step-2 peaks occurred during the optimizer phase. The trim experiment points away from a retained B9 pool as the cause of the observed peak. The B9 probe plateaued at 32,995 MiB for the 32 consecutive micro-batch proofs `[M]`. The trimmed step peak was under K2 (`68,949 <= 74,752 MiB`, 73 GiB), with 12,610 MiB (12.3 GiB) headroom on the 81,559 MiB device `[D]`.

Two findings change the study's Option 1 plan (Section 5): 33 separate `O_end` openings are refused by 4 current guards, so the step needs 1 joint `O_end` (measured working); and a shared step floor breaks the per-cast `RowMaxSum` gate, so it needs a step-level gate. The study's `350-500 LoC, zero soundness risk` estimate does not hold; this report's estimate is about 3,750 LoC `[E]`.

## 1. Setup

- Code: lane copy `<lane_dir>` (`cp -a` of `prover/`, files byte-equal to the local `prover/` before the patch), target `<lane_target>` (`cp -a` of `<release_target>`), `ZKML_CUDA_ARCH=sm_90`, build of record `cargo build --release -p zkml-proto --features cuda_kernels,skel,field_k3,stmt_dev,test-support --bin tv_f8_m2_prove` (148 s incremental, rc 0 `[M]`). Local `prover/` untouched.
- Probe edits (lane only): `zkml-reduction/src/tv/bwd_e4m3_ref.rs` +62/-1 (`d39_floor` record and override, `cast_e4m3_ovr`), `src/tv/bwd_engine.rs` +33 (`FwdWitness` capture, `d39_release_all`), `src/bin/tv_f8_m2_prove.rs` +9 (`D39_PROBE`, `D39_FREE_B9` hooks), new `src/bin/d39/probe.rs` 1,064 lines `[M]`. The hooks are inert unless the env variable is set; the probe refuses to run without `--debug-metrics`.
- Data and model: real TinyStories `<data>/train.bin`, micro-batch m = `train[256m : 256(m+1)]`, m = 0..31 (8,192 tokens); Llama Nano 8M `W_0` from `<model>/nano8m.{zkll,manifest}` (8,655,104 params) `[M]`.
- Logs: `<lane_dir>/d39/log_{m32,base,free,o33,o33neg,o33pos}.txt`, `nvidia-smi` at 200 ms in `smi_*.csv`.

## 2. Objective 1: wrap and exact sum over 32 real micro-batches

Method. 32 consecutive in-process `0xB9` proofs (forward + B3 backward, current per-micro-batch floors), each with a fresh `GpuSeed`, each verified by the fresh-process `--b8-facts` child. Each proof's `FwdWitness` was captured. Host pass A re-ran the B3 engine on the 32 witnesses and recorded each wgrad-feeding site's group max `e_max` (91 sites: `H3, H4, H6` and 11 per layer: `L2, L4, L6, L9, L17, L19, L21, L23, L24, L25, L26`). The step floor is `max_m e_max - 6` per group (12-binade clamp, K1-8). Host pass B re-ran all 32 under that floor. Independent check: the 32 pass-B inputs of each site concatenated along the token axis (K = 8,192) and cast once with the unmodified `cast_e4m3`, then 57 exact GEMMs and the scatter leg at K = 8,192.

| Check | Result |
| --- | --- |
| `0xB9` proofs verified by the facts child | 32/32 `[M]` |
| Host re-run vs prover host twin (58 rows: `N`, `e_G`) | 0 mismatches `[M]` |
| Host re-run vs prover device wgrads | 0 of 276,824,064 cells `[M]` |
| Casts not on a wgrad path, pass A vs pass B (inputs, floors, grids) | 0 of 3,872 differ `[M]` |
| `e_G` per cell across the 32 micro-batches under the step floor | 0 mismatches `[M]` |
| Wraps `\|partial or final sum\| >= 2^62` (57 tensors + scatter, 9,699,328 cells) | 0 `[M]` |
| `max log2 \|sum_m N_m\|` | 55.920 (`embedding`; next `l4.wo` 55.141, `l5.wo` 55.108) `[M]` |
| `max log2 \|N_m\|` (1 micro-batch, step floor) | 53.322 `[M]` |
| 1-shot K = 8,192 floors vs step floors | 0 mismatches `[M]` |
| Scaled operand tile rows, 1-shot vs each micro-batch under the step floor | 0 of 1,359,872 rows differ `[M]` |
| `N` and `e_G`, 1-shot GEMM vs `sum_m N_m` (all 9,699,328 cells) | 0 and 0 mismatches `[M]` |
| FP32 (`castin`, embedding `fl32(dU + scatter)`), step vs 1-shot | 0 of 8,650,752 cells `[M]` |
| FP32 naive sum of 32 per-micro-batch FP32 grads vs step | differs on 5,659,119 of 8,650,752 cells (65.4% `[D]`) `[M]` |
| Mean over 32 as `e_G - 5`: `castin(S, e-5) == castin(S, e) * 2^-5` | 0 of 8,650,752 cells inexact `[M]` |
| Operand tile spread (max minus min `e_b` per row) | 6; pair (GEMM) 10; `e_b - floor` max 6 `[M]` |
| Active tiles at the floor | step floor 70,597 / 2,719,744 (2.60% `[D]`); per-micro-batch floor 8,833 / 2,719,744 (0.32% `[D]`) `[M]` |

Reading.
- The sum is exact and wrap-free with 6.08 bits of margin `[D]`. Growth from 1 micro-batch to 32 is 2.60 bits, against a worst case of 5 `[D]`. With signs aligned, the bound holds to `2^(62 - 53.322) ~ 409` micro-batches `[D]`; the protocol still needs its `|N| < 2^62` refusal (`write_br14_wgrads`).
- Under 1 step floor, each micro-batch's operand tiles equal the 1-shot cast tile for tile. Since the GEMM is exact integer arithmetic, `N_step = sum_m N_m` at one `e_G`, and its FP32 equals the 1-shot step bit for bit.
- The step floor is the declared recipe at batch 32 x 256. The K1-8 emulator casts each wgrad operand with the row max over all `B*S` tokens (`k1/b3_core_emul.py` `_wgrad`, `_tile_grid` `[B, NB] -> [1, B*NB]` `[M]`). Per-micro-batch floors would deviate from that recipe, and FP32 accumulation of per-micro-batch grads differs on 65.4% of cells. So integer accumulation under the step floor is required.
- Bit parity with K1-8 itself cannot be tested: the prover declares `rope_grid=fp8_cr:DIFF(K1-8_Q14)` and `a17_s_T=[-9,126]:DIFF(12-binade clamp_clamp_[-126,126])` (`recipe_diff_words`, `log_base.txt` `[M]`).
- The loss scale for 32 x 255 = 8,160 targets has the same mantissa as for 255 and shift 36 = 31 + 5, so the step gradient is the micro-batch sum at `e_G - 5` `[D]`; the final cast of that shift is exact on all cells `[M]`. That the full backward is exponent-equivariant under the 5-binade grid shift is `[I]` (from the code structure; not run at `sh = 36`).
- Footprints: 32 `B3HostGrads` hold 3,730,767,872 B (111.2 MiB per micro-batch) `[M]`. A device i64 accumulator of 9,699,328 cells is 77,594,624 B `[D]`, measured as a 74.0 MiB `cudaMemGetInfo` delta `[M]`. Accumulation ran on the host in i128 with checked partials. `leg_sum` (`b3_bwd_wit.cu`) refuses legs beyond `Q_LIM`, so it cannot serve as a 62-bit device accumulator: a device version needs a new add kernel (Section 6).
- Host cost: pass A 11.8 s and pass B 11.6 s for 32 micro-batches in parallel `[M]`. The step-floor pre-pass costs about 0.37 s of a 224-core box per micro-batch `[D]`.

## 3. Objective 2: 33 openings of 1 MR14 `(26, 6)` and the micro-batch #31 control

MR14 holds the real `W_0` (`commit_dev_slots`, `end_cfg(Private, ORACLE_MODEL)`, `2^19` pads per row). BR14 holds synthetic FP32 grads (scale 1e-3); its shape in this tree is `(25, 3)` (the chained layout with the B3 region). The mask is `commit_zk_mask_e(.., END_LAYER, ..)` (oracle 7). Claims are 2-term linear claims, MR14 slot plus BR14 slot of 1 tensor at a distinct point per claim. Every honest opening is checked by the production `verify_end_ext` (mode 7, `SETTLED`) with transcript digest equality `[M]`.

Z-L0 opening budgets from `zl0_max_openings` (`A' = P/8 >= t0 Q + 3(Q - 1) + 1`, `t0 = 189`): MR14 341 (pads 524,288), BR14 2 (pads 4,096), mask 1 (pads 2,048) `[M]`.

| Arm | Result `[M]` |
| --- | --- |
| Production cap (`cap_opens(2)`, as `finish_retaining`) | opens 1 and 2 verified; open 3 refused: `open cap: commitment (layer 0x10000, oracle 5) already opened 2 time(s)` |
| Fresh mask under the same seed | accepted with `same_root=true`: the mask is fixed by (seed, layer, oracle), so a second mask is the same mask |
| Fresh BR14 (micro-batch 2) under the same seed | refused: `seed reuse: 2nd fresh commit of (layer 0x10000, commit oracle 6) under 1 seed` |
| Mask at opening index 2 (layer `0x0002_0000`) beside MR14 at o = 1 | refused: `batch config` |
| BR14 and mask under their own seed beside MR14 | refused: `1 seed per proof` |
| 33 separate openings, 1 BR14 and 1 mask reused (soundness only) | 33/33 verified; 1,956 ms open, 154 ms verify, 36,492,520 B in all; hiding lost (mask opened 33 times, budget 1; BR14 34 times, budget 2) |
| 1 joint opening, 32 micro-batch claims + 1 opt19 claim (66 terms) | verified; 62 ms open, 5 ms verify, 1,106,856 B; MR14, BR14 opened once each |
| NEG 1: claim #31 value + 1 | refused: `Refusal { site: ScReduce, why: "round 0" }` |
| NEG 2: 1-bit flip mid wire | refused: `Refusal { site: BaseOpen, why: "X2 leaf 15430179: path" }` |
| NEG 3: second opening over `cap_opens(1)` | refused: `open cap: ... already opened 1 time(s)` |
| NEG 4: 1 cell of micro-batch #31's BR14 slot (`wo_3`) flipped, claims from honest cells | prover produced a proof; verifier refused: `Refusal { site: ScReduce, why: "round 0" }` |
| POS 0: honest re-verify of the joint wire | accepted |
| rc arm, forged claim #31 (`D39_PROBE=open33neg`) | `verifier=REFUSE`, process `rc=1` |
| rc arm, honest (`D39_PROBE=open33pos`) | `verifier=ACCEPT`, process `rc=0` |
| VRAM peak of the arms | 7,983 MiB (sampler), 7,111 MiB (`nvidia-smi`) |

Reading.
- SeedBook: 0 seed collisions; every second fresh commit under one seed was refused or returned the same root.
- `o <= 0xFF` is a tail-domain rule (`check_tail_domain_ids`). An `O_end` at o > 1 is refused today (`batch config`).
- So 33 separate openings of one MR14 are sound but lose hiding under the current guards. Separate openings would need 4 changes: an open cap of at least 33, a fresh mask per opening (an o-indexed `O_end` or new mask oracles), mixed opening indices in one batch, and BR14 pads of at least `8 (192 x 33 - 2) = 50,672`, that is `2^16` per row (16x today) `[D]`.
- The joint opening needs none of these and stays within every budget. It is the path for Option 1.

## 4. Objective 3: VRAM, the B9 pool release and wall time

Per micro-batch, from the 32-proof loop `[M]`:
- B9 wall (prove + facts child verify), min/med/max/mean: 24,995 / 26,840 / 28,198 / 26,647 ms.
- Prove: 23,559 / 25,403 / 26,817 ms. Facts verify: 1.04 to 1.23 s. Loop: 855.7 s.
- B9 peak: 32,839 MiB (m = 0), then 32,995 MiB for m = 1..31. `nvidia-smi` peak 32,995 MiB.
- Device used after each micro-batch: 2,145 MiB (m = 0), then 2,407 MiB for m = 1..31: no growth over 32 proofs.

Historical two-step development chain, same binary, without and with `D39_FREE_B9=1` (`d39_release_all`: `drain_dcache`, `free_staging`, `clear_resident_caches`, `ak3_mem::trim_pool`, `k2::trim_pool`, `evict_front`, `devpool_scrub(1,1)`, `devpool_test_trim`) between `prove_b9` and `opt19_step` `[M]`:

| Run, step | MiB before trim / after | B9 phase peak MiB | Optimizer phase peak MiB | Optimizer pass-1 peak MiB | Post-optimizer use MiB | Step wall ms |
| --- | --- | --- | --- | --- | --- | --- |
| base, 1 | n/a | 32,839 | 68,687 | 29,823 | 49,623 | 44,389 |
| base, 2 | n/a | 38,141 | 68,951 | 30,599 | 49,993 | 44,029 |
| free, 1 | 2,145 / 1,383 | 32,839 | 68,437 | 29,573 | 49,479 | 45,518 |
| free, 2 | 3,437 / 2,925 | 38,139 | 68,949 | 30,597 | 49,991 | 44,915 |

Both historical launchers reported `TV_F8_M2_CHAIN PASS` and `verified_out_of_process=2/2` `[M]`. The trim run passed the same development checks as the baseline. The `nvidia-smi` peaks were 62,807 MiB in the base run (200 ms sampling missed the transient) and 68,949 MiB in the trim run `[M]`.

Reading.
- The study's `68,559 MiB because B9's ~36.5 GiB pool stays live during standalone 30,489 MiB opt19` misread `opt19_pass1_peak_mib` (29.6 to 30.6 GiB) as `opt19`'s whole peak.
- The measured device-wide peak during `opt19` was 68,437 to 68,949 MiB (66.8 to 67.3 GiB) after trimming. Device use after `opt19` was 49,479 to 49,991 MiB (48.3 to 48.8 GiB). The pass-1 peaks are a separate measurement.
- Option 1 would run `opt19` once per step on `N_step`. The baseline optimizer-phase peak gives a planning reference. Peak use in the proposed full-batch proof still needs measurement.
- Derived step cost on 1 GPU: `32 x 26.647 + 8.0 = 860.7 s` per S = 8,192 step `[D]`, without the step-level wgrad sum-checks and the joint `O_end`, which are not built.
- On 8 GPUs (4 micro-batches each): about 114.6 s per step `[D]`, with linear scaling an assumption `[E]`. For 488 steps: 116.7 h on 1 GPU, 15.5 h on 8 `[D]`. This is in line with the study's 15.8 h.

## 5. Findings that change the Option 1 design

1. Openings: 1 seed per step, 1 MR14, 1 BR14 holding `N_step`, and 1 mask in 1 joint `O_end` carrying every micro-batch's deferred claims (Section 3). Each micro-batch's layer and head commitments keep their own seed and their own single opening: the layer oracles have pads of 2,048 per row, Z-L0 budget 1 `[M]`.
2. Cross-micro-batch tie: per-micro-batch `N_m` has no commitment that the step `O_end` may open (BR14 budget 2, seed rule). Instead, prove each wgrad GEMM once at step level over K = M S = 8,192 (`< 2^17`, Ozaki guard kept), which is exactly the identity measured in Section 2. Its operand claims land in each micro-batch's cast columns. Those columns open in that micro-batch's single layer opening, so the layer openings must wait for the step challenge: a phased transcript (phase 1 commit all micro-batches and drop rows; phase 2 step wgrad sum-checks; phase 3 restore and open; phase 4 joint `O_end` and `opt19`).
3. Floor gate: `check_cast` requires `sum_rm[g] = row_nz[g]` (`RowMaxSum`) with the max tile at `fs = 6` (`RowMaxAttained`), per cast. Under a step floor, only the micro-batches that reach the step max have such a tile, so the gate becomes per micro-batch `sum_rm_m[g] in {0, row_nz[g]}` plus a step-level `sum_m sum_rm_m[g] = row_nz[g]`, and the floor columns are tied equal across micro-batches. This is a soundness change: it needs a CPU reference by a separate author, a GPU twin, a verifier arm and malicious-prover tests (separate-author).
4. Recipe: the step floor matches the K1-8 recipe at batch 32 x 256 and closes `batch_seqs=1:RULED_DEV_CUT_D32(plan_32)`. Floor-clamped tiles rise from 0.32% to 2.60%, which is part of the declared recipe at that batch.
5. VRAM: the historical run peaked at 67.3 GiB during `opt19`. Trimming B9 barely moved that peak. Option 2's `48-62 GiB (free B9)` estimate needs new measurements.

## 6. Implementation plan: full M = 32 and 8-GPU dispatch (all LoC `[E]`)

| # | Files | Change | LoC |
| --- | --- | --- | --- |
| 1 | `zkml-reduction/src/tv/bwd_e4m3_ref.rs` | step floor in `RunOpts` (replaces the probe's global), floor record API, `check_cast` knob for the per-micro-batch `RowMaxSum` | 150 |
| 2 | `zkml-reduction/src/tv/layer_bwd_oracle.rs`, `head_bwd_oracle.rs`, `m1_bwd_chain/{layers_b3,head_b3}` | `RowMaxSum` as a step-level linear claim; floor columns tied across micro-batches | 400 |
| 3 | `zkml-reduction/src/tv/b3_gemm_ver.rs`, `src/tv/b3_gemm_gpu.rs` | wgrad GEMM sum-check over (m, k), K = M S, operand claims routed per micro-batch; device i64 add kernel for `N_step` with the `< 2^62` refusal | 350 |
| 4 | `src/tv/bwd_engine.rs`, `src/tv/b8_inproc.rs` | forward-only floor pre-pass; split `prove_inproc` into phase 1 (commit, non-wgrad sum-checks, drop rows) and phase 3 (restore, open) | 500 |
| 5 | `src/c2p_gpu.rs` | host-cell retention for layer restores (MR14 already has `restore_rows_device`); no guard change on the joint path | 50 |
| 6 | `src/bin/tv_f8_m2_prove.rs` | `--micro-batches M`; `run_step` phases 1 to 4; exact `N_step`; `opt19` on `N_step` with `n_tgt = 8,160`, shift 36; wire layout | 400 |
| 7 | `src/bin/tv_f8_m2_prove.rs` (worker and coordinator modes) | 8-GPU dispatch: 1 process per GPU (`CUDA_VISIBLE_DEVICES`), 4 micro-batches each; roots to the coordinator, step challenges back; wgrad operands (about 349M cells, 2.8 GB `[D]`) to GPU 0 over a socket or pinned shared memory, never a file (`n_secret_files=0`) | 500 |
| 8 | `zkml-reduction/src/bin/tv_m2_verify.rs`, `zkml-reduction/src/tv/{f8_step_wire,f8_contract}.rs` | M micro-batch sections, step wgrad sum-checks, floor tie and step `RowMaxSum`, joint `O_end` claim set, statement fields (M, `n_tgt`, shift) | 600 |
| 9 | tests next to each file | CPU references (separate author), GPU twins, malicious prover: floor too high (no max tile in any micro-batch), floor too low (`fs > 6`), micro-batch swap or omit, `N_step` forgery, claim #31 forgery as here | 800 |
|  | Total |  | about 3,750 |

Order (risk first): items 1 to 3 with their tests on 1 GPU at M = 2, then M = 32 on 1 GPU (expect about 861 s per step `[D]`), then item 7. The probe's capture-and-rerun path (Section 2) is the reference harness for item 3.

## 7. Open design choices

1. VRAM bar.
   - Context. The 50 GiB bar assumed a large B9 pool remained live during `opt19`. The two-step probe still reached 68,949 MiB after trimming. An end-to-end Option 1 proof was outside this probe.
   - Options: (a) re-base on K2 (`<= 73 GiB`, 12.3 GiB headroom measured); (b) keep 50 GiB binding, which kills every option and the shipped chain until `opt19` is cut by more than 18 GiB.
   - Recommendation: (a), because the bar tested Option 1's added memory, which is 0 plus at most 74 MiB.
2. Opening path.
   - Options: (a) 1 joint `O_end` per step with the phased transcript (measured working today); (b) 33 separate `O_end`s, which need the 4 guard changes of Section 3 and BR14 pads x16.
   - Recommendation: (a), because it touches no soundness or ZK parameter of C2' and stays within every Z-L0 budget.
3. Plan size.
   - Context: about 3,750 LoC `[E]` against the study's 350-500, with one soundness change (the step-level `RowMaxSum`).
   - Options: (a) keep the 4 Dec report to this kill test and the plan; (b) push an M = 2 cut of items 1 to 3 first.
   - Recommendation: (a), because the step-level gate needs its twin-rule tests before any row of record.

## 8. Artifacts and disk

- Lane tree `<lane_dir>`: 268,369,525 B (logs, `nvidia-smi` traces, 2-step proof outputs of the base and free runs) `[M]`.
- Lane target `<lane_target>`: 1,146,616,663 B (1.07 GiB) `[M]`. Kept, because it is small against 184 GB free on `/` `[M]` and holds the probe binary for re-runs.
- GPU idle (0 MiB) after the last run `[M]`. No box created or touched besides the H100 SXM test host.
