> Historical design record (30 Nov 2026; Stage C step composition and checkpoint handoff design record). The built code in `../../prover/` uses design `0xF9`/`0xB9` (single `MR14`, declared weight fractions, `BR14 (25, 3)`). References to `sprint_tree/` map to `prover/`, and `PLAN` / `D*` tags are internal sprint references.

---
id: tv-stage-c-adamw-composition-spec
title: "Stage C: A10 clip + A9 FP32 RNE AdamW in the composed M1 step proof, and the OR14 checkpoint handoff for M2"
author: "Deepak Buddha"
date: 2026-11-30
version: "1.0"
status: "draft for red-team review; implementation starts when Stage B.2 freezes"
predecessors:
  - "sprint_tree/TV_M1_SPRINT_SPEC.md"
  - "sprint_tree/TV_STAGE_B2_CHAINING_SPEC.md"
  - "sprint_tree/TV_STAGE_B2_VERIFIER_NEON_REDTEAM.md"
  - "sprint_tree/TV_STAGE_B2_PROVER_OPUS_REDTEAM.md"
---

# Stage C: A10 + A9 in the composed M1 step, and the OR14 handoff

Labels: [M] is a path:line in this tree or a ledger row of record. [D] is arithmetic on the numbers given. [E] is the method. [I] is a design estimate, a planning count, or a fact from a source outside this tree. No time estimate appears here: the AGENTS rule needs the item list, the census and a composed run first. G7 in section 7 produces the time numbers.

## 0. Bottom line

1. **The handoff runs on one chained root: OR14, the FP32 optimizer state.** Each step proves that its own model oracle equals the E4M3 re-cast of the state it opens, `MR14_t = A11(OR14_t.W32)` (consumer-side A11). The M2 verifier checks 1 root equality per link, `OR14_out(step 1) == OR14_in(step 2)`. Step t never commits `MR14_{t+1}`. Section 1.3 gives the reason: this design has no genesis gap, and only OR14 is opened by 2 proofs (R-b7). The producer-side design leaves a genesis gap and opens 2 roots twice.
2. **Option 2 (pack into Oracle 6) is refuted.** Oracle 6 has 3,456,000 free cells [D]. The 6 state vectors alone need 51,930,624 cells [D], which is 15.0 times more.
3. **A single O_opt of 2^27 cells or fewer is refuted for any design that commits 1 cell or more per RNE op.** The step has 164,446,976 RNE op records [D], which is 1.23 times 2^27 even at 1 cell per op. With the verified 48-cell record it is 7,893,454,848 cells, or 58.8 times 2^27 [D].
4. **Chosen design: Option 1-S (streamed).** It has these oracles:
   - 2 persistent state oracles, `OR14_in` and `OR14_out`, each at (26,6).
   - 1 tail oracle, `O_tail`, at (26,6). It holds the norm tree top, `c`, the per-tile A17 records for A11, and the gains block.
   - 132 ephemeral chunk oracles at (27,6). Each holds 2^16 params times 19 op records of 64 cells, plus its own RG multiplicities: 113,246,208 data cells, all of them 2^27 or fewer [D].

   Each chunk is committed, proved and opened before the next chunk. So 1 chunk is on the device at a time. The peak VRAM bound is 42,808 MiB or less, against 76,293 MiB for 80 GB [D on M+I].
5. **What must change in the current code:**
   - The clip scalar `c` must become a committed private cell, read on the device. Today it is a public kernel argument (`fp32_rne.cu:642`, `adamw_gpu.rs:134`).
   - The bias-correction words must use an exact declared rule. Today they come from the platform-dependent `f64::powi` (`adamw_gpu.rs:127-128`).
   - The step path must have no host round trip. Today the A9 runner copies W, m and v to the host and back (`adamw_gpu.rs:667-670, 728-730`).
   - The clip witness `clip_prove.rs` uses a different cell layout and a different param order (`clip_prove.rs:225, 1122-1129`). Both are replaced.
6. **Claim words at the Stage C target:** 'closed weights, masked, conditions open (9), from a committed start' for M1. 'closed weights, masked, conditions open (10), from a committed start' for M2. The conditions are listed in section 7.4. The counts drop to (6) and (7) when lane B2-5 closes the 3 B.2 DEV gaps.

## 1. The M1 relation and the M2 contract

### 1.1 Public inputs (the step statement)

| Field | Value | Evidence |
|---|---|---|
| Shape | `PE(1, 256, 8)` Llama Nano 8M with gains, `n = 8,655,104` params in 74 tensors (1 embedding, 9 per layer, 1 final norm) | [M `c2p_verify/v4.rs:1360-1380` test], [D] 1,048,576 + 8 x 950,272 + 17 x 256 = 8,655,104 |
| `t` | step index, `t >= 1`, public | [E] |
| Hyper `H` | 7 FP32 words: `lr > 0`, `beta1`, `beta2`, `eps`, `wd`, `max_norm`, `clip_eps = 1e-6` | [M `clip_prove.rs:41`], [M `tv_conditions.txt:11` lr > 0] |
| Derived words | 8 FP32 words: `wdfac, b1, omb1, b2, omb2, bc2s, eps, negstep`, recomputed by the verifier from `H, t` (section 2.6). `c` is not one of them. | [M `adamw_gpu.rs:133-143`] |
| Recipe ids | RNE cfg `SPEC` (clamp 27), A17 rule K1-7 (D12), OCP E4M3 grid 448, weight tiles of 128 x 128, decay on every tensor except the 17 gains | [M `fp32_rne_ref.rs:66-75`], [M `tv_conditions.txt:8-9`] |
| Cast-in table | 74 x (`sigma_T`, `e_T`): the gradient slot scale and the FP32 exponent per tensor (section 2.2) | [I] pinned by C-1 KAT |
| `OR14_in` | 53-byte root record of the FP32 state `(W32, m, v)` at step t. Step 1: the auditor pins the registered start (D23). Step t >= 2: the chain link supplies it. | [E] |
| `OR14_out` | 53-byte root record of the state at step t + 1. It is an output, bound in the step statement digest. | [E] |
| Batch | public token ids in DEV (TV-C12 open) | [M `tv_conditions.txt:17`] |
| Design | SB14 row 12 = `0xF8` (`DESIGN_M1_CHAIN` 0xB8 plus `LD_OPT` 0x40, the only free LD bit), DEV bytes `0xF4`/`0xF5` only | [M `zkml-verifier/src/statement_v13.rs:277-288`], [M `statement_v14.rs:30-35`] |

The step digest is `TVSTEP1 = BLAKE3("tv.step.stmt.v1" || SB14 || bwd_stmt_digest_v3 || opt_stmt_bytes)`. The auditor pins it with `--expect-step-statement <hex>`, never from the prover. `bwd_stmt_digest_v3` is the B.2 digest with the label bumped from `tv.bwd.stmt.v2` to `tv.bwd.stmt.v3`, after the field change in section 3.4 [M `m1_bwd_section.rs:126-128, 217-222`].

### 1.2 The relation

Witness: the state `S_t = (W_t, m_t, v_t)`, 3n FP32 words opened from `OR14_in`; the Oracle-5 content `W8_t`; all forward and backward values; the Oracle-6 gradients `G`; every A10, A9 and A11 record. The step proof is valid only if all of the following hold.

- (R1) `W8_t = A11(W_t)`. For each weight tile, `e_tile` is the K1-7 rule on the tile `amax` (with the per-tensor `max_k - 6` floor). Each code is `RNE_E4M3(W_t[i] x 2^-e_tile)`. Both Oracle-5 vocab slots hold the one tied master.
- (R2) Forward, CE loss and backward on `(W8_t, batch)` give `G`. This is the B.2 relation, with its conditions open.
- (R3) `g32[i] = castin(2^sigma_T * G[i], e_T)`, FP32 RNE [M `fp32_rne_ref.rs:341-359`].
- (R4) `nu = SUM_tree g32[i]^2` in the declared tree order (section 2.4). Then `c = min(1, max_norm / (sqrt(nu) + clip_eps))`, with every op in FP32 RNE.
- (R5) For each i, `(W_{t+1}, m_{t+1}, v_{t+1})[i]` comes from the 15 A9 ops in PyTorch non-fused order, on `(W_t, m_t, v_t, g32, c)[i]` with `decay(i)` [M `fp32_rne.cu:635-684`].
- (R6) `OR14_out = Commit_sigma(S_{t+1})`, with fresh randomness `sigma` for this step (TV-C11).

### 1.3 Handoff placement: why A11 runs on the consumer side

| Design | Roots opened by 2 proofs | Genesis (step 1) | Extra oracle per step |
|---|---|---|---|
| P: step t proves A11 and exports `MR14_{t+1}` and `OR14_{t+1}` | 2 (`MR14_{t+1}` at (26,6) and `OR14_{t+1}`) | gap: `MR14_1 = A11(OR14_1)` is never proved | 1 model-sized oracle |
| **Q (chosen): step t proves `MR14_t = A11(OR14_t)`** | **1 (`OR14`)** | **closed: step 1 proves the tie** | **none** (A11 claims close on the Oracle 5 that O_end opens anyway) |

[E] Under Q, the gradient of step t is the gradient of the model whose master weights A9 updates. P cannot say this at step 1. Q's cost is an A11 instance in every step, including step 1. That is the same A11 count as P over a chain, plus an optional export instance at the last step (`MR14_{T+1}`, which opens `OR14_out` a second time in the same proof only).

`adamw_mr_next` [M `m1_bwd_section.rs:66, 164`] is therefore not `MR14_{t+1}`. Wire v3 (`TVBWDCH3`) replaces it with a non-optional `or14_out: [u8; 32]`. Under `0xB8` the v2 refusal at [M `m1_bwd_section.rs:365-367`] stays, so a v2 proof cannot carry an unverified root.

### 1.4 The M2 contract (D22, D23)

M2 is 2 step proofs, `p1` at t = 1 and `p2` at t = 2, from one recipe. The chain verifier (`zkml_verify_file --chain p1 p2 --expect-state-in <OR14_1>`) does the following:

1. It verifies each step out of process, at its own pinned `TVSTEP1`.
2. It checks `p1.or14_in == OR14_1`, the auditor's registered start.
3. It checks `p1.or14_out == p2.or14_in`, byte for byte over the full 53-byte record (root, shape, mode, domain).
4. It checks `p1.t = 1` and `p2.t = 2`, the same recipe ids and hyper words, and different batch digests.
5. It prints `TV_M2 CHAIN PASS steps=2 or14_links=1/1 ...`.

For `t >= 2`, the Oracle-5 root is not an auditor pin. It is bound by the (R1) tie to the chained `OR14_in`.

Zero host leakage [E]: `tv_m2_chain` runs both steps in 1 process. `(W, m, v)_{t+1}` and the commitment randomness of `OR14_{t+1}` stay in device memory, in an `OptCarry` that has no `Clone`, no `Debug`, and a scrub on drop. Step 2 recomputes `OR14_in` from the carry and refuses to prove unless the root equals `p1.or14_out`. The chain verifier reads only proof files and pins.

## 2. The gradient-to-optimizer bridge

### 2.1 One frozen canonical order and layout

- Tensor order: the Oracle-6 listed `g_*` order [M `v4.rs:216-229`]. That is `g_embedding`; `g_{gate,up,down}_l` layer-major; `g_{wq,wo}_l`; `g_{wk,wv}_l`; `g_{attn,mlp}_norm_l`; `g_final_norm`. It equals the A9 gate order [M `tv_adamw_gate.rs:63-87`]. `clip_prove.rs` uses a different order (embedding, then per layer attn_norm, wq, wk, wv, wo, mlp_norm, gate, up, down) [M `clip_prove.rs:1122-1129`]; C-2 changes it to this one.
- Sizes decrease (2^20, 2^18, 2^16, 2^14, 2^8), so every tensor range is aligned to its own size [D].
- Inside a tensor the order is tile-major: `[in-tile col | in-tile row | tile col | tile row]`. Every map to an existing slot is then a permutation of variables, and a point permutation costs 0 cells [E].
- Embedding master layout: the Oracle-5 layout, with vocab bits low. Both Oracle-5 readers use it: Embed `ContractedFirst` with `(n_vocab, n_model)` [M `embed_scatter.rs:794-796`], and Unembed `ColsFirst` [M `resident/head/sound.rs:1053-1054`]. `g_embedding` in Oracle 6 is `(V x d)`, with d bits low [M `TV_STAGE_B2_VERIFIER_NEON_REDTEAM.md:44`]. The bridge reads it at the swapped point `(r_d || r_v)`.
- Open item, flagged for C-1 Phase 0: the A9 gate commits the two vocab slots as transposes of each other (`tv_adamw_gate.rs:100-161`), and so does `tv_m1_prove.rs:824-825`. The verifier reads both slots with vocab bits low. One of the three is wrong. A11 writes the layout that the verifier reads, and a KAT pins it.

### 2.2 Cast-in contract

The `g_W` slots hold the field value whose `2^sigma_T` multiple is the exact backward sum [M `bwd.rs:13`]. Cast-in reads `N = 2^sigma_T * g_slot`, which is affine in the slot MLE. The signed bound is `|N| < 2^62` [M `fp32_rne_ref.rs:341-359`]. The exponent `e_T` is public in the DEV exact-field backward. In the E4M3 path, the tile scale makes `e_T` private, so it becomes a committed per-tile cell bound by A17 (TV-C03 and TV-C04 open) [I].

### 2.3 Per-param op chain: 19 records [D]

| Block | Op | Source |
|---|---|---|
| 0 | cast-in `g32 = castin(N, e_T)` | (R3) |
| 1 | A10 square `g32 x g32` | (R4) |
| 2 | A10 tree add (1 per param, amortized; section 2.4) | (R4) |
| 3..17 | A9 `AO_G1..AO_W2`. `AO_G1 = g32 x c` is the A10 clip multiply, shared by both, so there is no duplicate op. | [M `fp32_rne.cu:650-676`] |
| 18 | A11 E4M3 re-cast of `W_t` (input), with the `amax` selector and difference cells | (R1) |

Every record is **R64**:
- Cells 0..47 are the verified `fp32_rne.cu` record, byte for byte [M `fp32_rne.cu:99-112`].
- Cells 48..63 are 16 auxiliary cells: limbs, powers of 2, and degree-reduction products. They make every constraint of degree 2 or less: [E] the `tv_chk_*` predicates [M `fp32_rne.cu:395-574`] become polynomial identities plus tagged RG lookups [M `fasr_next/range.rs:1-12`].
- Operands are not copied across records. Operand ties between blocks of the same param are same-point constraints.
- The 18-cell `RoundW` layout of `clip_prove.rs:225` is retired from the proof path.

### 2.4 A10 order

The declared order is a perfect binary tree per tensor over the tile-major index (every tensor size is a power of 2), followed by a fixed pairwise tree over the 74 tensor sums in canonical order [E]. In MLE form, each level reads its children at `(0 || z)` and `(1 || z)`. So every wiring check is a 2-term LinClaim with value 0 on the chunk oracle: no new argument class and no mask. The current order is a sequential chain of 1,024 per block [M `clip_prove.rs:43`], which would need a new shift argument. This choice is decision C-D2.

Counts [D]:
- In-tensor adds: `n - 74 = 8,655,030`.
- Tail adds: 160. The embedding gives 16 partials and 15 adds; each MLP tensor gives 4 partials and 3 adds (24 x 3 = 72); the 74-leaf tree takes 73.
- Scalar tail: sqrt, add `clip_eps`, div, min.

At `c = 1.0` the RNE multiply is the exact identity, so the record shape does not depend on whether a clip happens (TV-C07) [M `tv_conditions.txt:12`].

### 2.5 A11 at the consumer: 544 weight tiles [D on I]

The tile counts follow from 128 x 128 tiles: embedding 64, MLP 24 x 16 = 384, wq/wo 16 x 4 = 64, wk/wv 16 x 2 = 32 (tiles of 128 x 64).

Per element:
- A selector bit `sel`.
- `key = bits & 0x7FFF_FFFF`, and the difference `amax_key - key >= 0`, as 2 RG limbs.
- `sel x (amax_key - key) = 0`.
- Per tile, `SUM sel = 1`. This is a LinClaim with the public value 1, so it needs no mask.

Per tile, the tail holds `amax`, the K1-7 rule `e = (exp - 135) + (mant > 0x600000)`, and the per-tensor floor clamp. Each chunk ties its tile copies to the tail cells.

This is the masked in-proof A17 argument of TV-C04, applied to weights. It is a new argument under the twin rule, and the top risk (K-C3, section 8).

### 2.6 Hyperparameter words

Today `bc1` and `bc2` are `(1 - (b as f64).powi(t)) as f32` [M `adamw_gpu.rs:127-128`]. This is double rounding, and Rust documents the precision of `powi` as non-deterministic [I, Rust std docs]. Proposed rule (decision C-D4): `p_1 = beta`, `p_{k+1} = RNE32(p_k x beta)`, then `bc = RNE32(1 - p_t)`, then `bc2s = sqrt32(bc2)` and `negstep = -(lr / bc1)` in FP32 RNE. The verifier recomputes all 8 words with a production integer FP32 module and refuses a mismatch (`NAME_OPT_HYPER`). `fp32_rne_ref` is test-support only [M `zkml-reduction/src/tv/mod.rs:30-33`], so the verifier cannot link it. At t = 1 both rules give the same words, because `1 - beta` is exact in both (Sterbenz) [D]. From t = 2 they can differ by 1 ulp, so the A9 KATs regenerate.

## 3. Cryptographic architecture

### 3.1 Oracles

| Oracle | Id / domain | Shape | Data cells | Opened |
|---|---|---|---|---|
| Model `MR14_t` | 5 / `0xC200_0005` | (26,6), model pads 2^19 per row | 9,703,680 + `opt_home` 1,024 | O_end, once |
| Boundary `BR14_t` | 6 / `0xC200_0006` | (24,3) | 13,304,832 + `opt_home6` 1,024 = 13,305,856 of 16,760,832 | O_end, once |
| `OR14_in` | 8 / `0xC200_0008` | (26,6), model pads (2 openings) | 3n = 25,965,312 (222 slots: 74 tensors x {W, m, v}) + home 4,096 | O_end of step t-1 (as 9) and of step t (as 8) |
| `OR14_out` | 9 / `0xC200_0008` (one domain for both roles, so the root reproduces) | (26,6) | as above | O_end of step t and of step t+1 |
| `O_tail` | 10 / `0xC200_000A` | (26,6), E pads 2048 | gains block 9,961,472 + records 262,144 + multiplicities 33,554,432 + pow2 64 + home 16,384 + frames 262,144 = 44,056,640 | O_end, once |
| Chunk `k = 0..131` | layer label `0x8000 + k` | (27,6), E pads; layer mask slot at `[2^27 - 2^20, 2^27 - 2^19)` | 19 x 2^22 records = 79,691,776, plus RG multiplicities 2^25 = 113,246,208 | its own layer-style opening, once |

Shape checks [D]:
- (27,6) gives `ell = 21`, inside `[19, 25]`. Rows of 2^21 hold more than the 2048 pads. Data ends at 113,246,208, below the slot base 133,169,152 [M `v4.rs:450-479`, `mask_slot.rs:11-20`].
- OR14: 25,969,408 data cells + 33,554,432 pads = 59,523,840, which fits in 67,108,864 [M `v4.rs:246-248`].
- O_end `ell_max` stays at 21 (Oracle 6), so the O_end mask shape does not change.

Chunk map [D]:
- Chunks 0..15: embedding.
- Chunks 16..111: 24 MLP tensors x 4 chunks.
- Chunks 112..127: wq/wo, 1 chunk each.
- Chunks 128..131: wk/wv, 4 tensors per chunk.
- `O_tail`: the 17 gains (2^13 records per block, 4,352 valid; padding params have zero state, which the bridges force).

132 x 65,536 + 4,352 = 8,655,104.

### 3.2 Transcript order under `0xF8`

The B.2 prefix does not change (SB14, MR14, P1, BR14, `msc/root6`, layer P2s, bwd statement, bwd units, head) [M `m1_bwd_section.rs:1-31`]. The optimizer section then runs just before O_end:

- **OPT-0:** absorb `tv/opt_stmt`, which includes the `OR14_in` record.
- **OPT-1:** absorb the roots of `OR14_out` and `O_tail`. Both use the commit-for-root, free, recompute-at-O_end pattern [M `src/skel/v4.rs:1252-1254`].
- **OPT-2:** the `O_tail` units: masked zero-check on the gains block and the tail records, and masked LogUp-GKR on the tail multiplicities. Their finals are owed to `O_tail`.
- **OPT-3:** for k = 0..131, in order:
  1. Absorb `root_k`, then squeeze `alpha_k`, `gamma_k` and `tau_k`.
  2. Run 1 masked zero-check over 16 variables with round degree 3. It batches the R64 constraints, the bridge terms `(col_q(x) - E_q(pi_q(k||x)))` and the tail-tie terms. Then run 1 masked LogUp-GKR (2^24 lookup leaves, 2^25 table leaves).
  3. Open the chunk.
  4. Hand the cross-oracle finals to `OptLedger`.
- **OPT-4:** `check_opt_count` with the frozen tuple (section 3.3).
- **O_end:** oracles 5, 6, 8, 9 and 10 under mask 7. `check_end_roots` gains 3 rows: 8 == `or14_in`, 9 == `or14_out`, 10 == the OPT-1 root [M `v4.rs:482-497`].

[E] Each chunk is committed before its own challenges. A later chunk sees earlier challenges, but its relation is checked only against fixed earlier commitments (Oracles 5, 6 and 8, `OR14_out`, `O_tail`). This is the same sequential composition as the per-layer forward. Each chunk has its own LogUp instance, so no global `alpha` exists and no chunk is committed twice.

### 3.3 Masking, finals and homes

- Every cross-oracle tie is a final of a masked unit, owed to its own oracle's receiver and taken once (the pattern of the B.2 `eval_bridge` and D-s units [M `TV_STAGE_B2_CHAINING_SPEC.md:105-106`]). No LinClaim spans a chunk oracle and an O_end oracle, because they are opened in different openings. Today O_end takes terms on Oracles 5 and 6 only [M `skel/v4v.rs:1728-1736`]; under `0xF8`, C-1 widens the set to 5, 6, 8, 9 and 10.
- No optimizer scalar is ever on the wire in the clear: not `c`, `nu`, `amax`, `e_tile`, nor any state word.
- E-side finals: Oracle 8: 399; Oracle 9: 399; Oracle 6: 133; Oracle 5: 132 + 16 unembedding + 1 gains = 149. Total 1,080 [D].
- Tail-tie finals: `c` 132, partials 144, `amax` 544, `e_tile` 544. Total 1,364 [D].
- Homes take 4 cells per final: `opt_home` in Oracle 5 (256 groups for 149), `opt_home6` in Oracle 6 (256 groups for 133). This keeps Stage C away from the B.2 `bwd_scal_region`, which B2-5 still uses. OR14 holds 2 disjoint home sets: the out-role set is used by step t and the in-role set by step t+1. Both are drawn when OR14 is committed, so no home is used twice.
- Chunk-local finals: 2 x 1,216 column evaluations (zero-check point and LogUp leaf point) + 1 multiplicity evaluation + 64 wiring terms. That fits in the 16,384 R-S groups of a chunk [D, `mask_slot.rs:34-41`].
- Chunk frames: about 16 + 300 + 325 = 641 rounds of 32 cells = 20,512 cells, inside R-B (393,216 cells) [D on I].
- PRF spaces `opt_space(kind)`: 4096..=4227 (chunk blocks), 4608..=4739 (chunk scalars), 5120..=5123 (tail blocks, tail scalars, OR14 home, Oracle-5/6 homes). They are disjoint from the forward spaces and from `bwd_space` [M `mask_slot.rs:273-278`]. A test in `opt_section.rs` checks it, with a failing positive control.
- The masked nonlinear final (degree 2 or less, round degree 3) reuses the B.2 raised form (`verify_instance_raised`). Kill test K-C1 confirms that it covers a batched body before any GPU work.

### 3.4 Wire and verifier

- Tail magic `TVSTEP1\0`, version 1. It wraps `TVBWDCH3` (the `TVBWDCH2` fields, with `adamw_mr_next` replaced by `or14_out`), then `OptStatement`, then the opt proof: the tail units, 132 chunk sections, and the ledger counts.
- `zkml_verify_file` gains `--expect-step-statement`, `--expect-state-in` and `--chain`. It is a release build without `test-support`, it links no prover symbols, and the verifier arm is `rne_constraints.rs` plus `fp32_exact.rs`. In the prover, no CPU fallback is allowed in a row of record; `clip_prove.rs` and the synthetic `--with-clip` path [M `tv_m1_prove.rs:1996-2023`] are banned from it.
- The current A9 "GPU verify" [M `adamw_gpu.rs:747-866`] is a prover-side witness check. It is not a proof, and its 82.2 ms [M `tv_conditions.txt:11`] is not a verifier time.

## 4. Budgets

### 4.1 Cells [D]

| Design | Cells per step | Against 2^27 = 134,217,728 | Verdict |
|---|---|---|---|
| Option 2: in Oracle 6 (3,456,000 free) | at least 51,930,624 (6 state vectors) | at least 15.0x the free cells | refuted |
| A9 records only, 720 per param | 6,231,674,880 | 46.4x | refuted [M `adamw_gpu.rs:29`] |
| Option 1 floor: 1 cell per op | 164,446,976 | 1.23x | refuted |
| Option 1 single O_opt, R48 (19 x 48 per param) | 7,893,454,848 | 58.8x | refuted |
| Option 1 single O_opt, R64 | 10,524,606,464 | 78.4x | refuted |
| **Option 1-S, chunk** | **113,246,208 data per (27,6) chunk** | **0.84x per oracle** | **fits** |

- Option 1-S totals per step: 132 x 79,691,776 records + 9,961,472 tail records = 10,529,275,904 record cells. Multiplicities: 133 x 2^25.
- Lookups: 236 per param [D on I: mul 10, add 16, div 11, sqrt 12, cast-in 9, re-cast 11, 3 state unpacks 4 each, from `TV_M1_SPRINT_SPEC.md` section 4.2]. That is 2,043,510,784 per step, below 2^31 and far below p, so no multiplicity can wrap.
- Reconciliation: the sprint spec estimated about 375 cells per param [I]. R64 is 1,216, because it keeps the verified R48 kernels and a uniform 64-cell record. C-D6 is the lean follow-up.

### 4.2 VRAM [D on M+I]

| Item | MiB |
|---|---|
| Chunk witness, 2^27 x 8 B | 1,024 |
| RS codeword, rate0 2 (blowup 4) [M `fasr_next/c2p/params.rs:43`] | 4,096 |
| Merkle, 2^23 leaves | 512 |
| Zero-check scratch, 1,216 x 2^15 x 24 B | 912 |
| LogUp lookup side, 2^24 leaves | 768 |
| LogUp table side, 2^25 leaves | 2,048 |
| **Per chunk** | **9,360** |
| State + gradients resident (6 x 4 B + 12 B per param) | 297 |
| O_end extra: Oracles 8, 9, 10 at 2,816 each | 8,448 |
| Stage A measured peak, H100 SXM [M `tv_conditions.txt:7`] | 24,703 |
| **Sum, if everything coexisted** | **42,808** |
| 80 GB = 76,293 MiB; margin | 33,485 |

The B.2 peak is not measured yet. The budget holds while the B.2 peak is 58,188 MiB or less (76,293 - 9,360 - 297 - 8,448) [D].

### 4.3 Commit volume and openings [D]

- Per step: 132 x 2^27 + 4 x 2^26 (`OR14_out` and `O_tail`, root then O_end) + 2^26 (`OR14_in` recomputed) = 18,052,284,416 oracle cells.
- The M1 forward plus Oracles 5 and 6: 8 x 2^26 + 2 x (2^26 + 2^24) = 704,643,072.
- Ratio: 25.6x. This fits the sprint-spec estimate that the optimizer is about 97.6% of the step at S = 256 [I].
- Openings added: 132 chunk openings, plus 3 oracles in O_end.
- Proof bytes and time are not estimated. G7 measures both.

## 5. Closing the B.2 DEV gaps (lane B2-5, in parallel)

Stage C reads only the Oracle-6 `g_*` slots and Oracle 5, so it runs in parallel with these gaps. The one hard ordering: P1-5 must close before step 2 of M2.

| Gap | Evidence | Fix | Blocks |
|---|---|---|---|
| 352 pending forward views (44 per layer x 8) | [M `m1_bwd_chain.rs:792-798, 837-861`; `bwd_graph.rs:362-370, 472-487`] | A committed column map per view kind (X, XMid, HOp, Up, P(h), Oh, Q, K, V) on the layer O1; open on C2'; take in the ledger | the claim count only |
| Head `ce_probs` and `normed_final` not tied to the forward | [M `m1_bwd_section.rs:451-460`] | Tie `normed_final` to the forward head's unembed claim; prove `ce_probs` from the forward exp table and `ce_denom` | the claim count only |
| `fwd_gain_final` forces `normed_final == normed_final x final_norm` | [M `TV_STAGE_B2_VERIFIER_NEON_REDTEAM.md:241`] | The exact gain VJP. It breaks after 1 AdamW step (gains no longer 1). | **M2 step 2** |
| Head RMSNorm VJP wrong (sign, `1/d`, power of `rf`, `2^k`) | [M `TV_STAGE_B2_PROVER_OPUS_REDTEAM.md:104-117`] | `c3 = Prod(rowscale_vec_2L, drms_dot_2L)`, multipliers `2^-k` and `-2^-k inv_d` (`bwd_engine.rs:704-719`, `bwd_graph.rs:291-296`), plus a CPU fixture test | every `g_*` value |
| `prove_uspec_masked` on CPU, 15.7 s (target under 2 s) | [M `bwd_engine.rs:2092`]; 15.7 s [I, parent brief, no log in tree] | GPU twin `uspec_gpu.rs` plus `uspec_masked.cu`. The CPU version stays as the reference. Transcript byte-equal on the same seed. Add the missing `claim` self-check (N-5) [M `..._OPUS_REDTEAM.md:239`] | speed only |

## 6. Lanes and file ownership

**Phase 0 (C-1 only, serial).** C-1 freezes 9 contracts:
1. `OptStatement` with `TVSTEP1`, `0xF8`, and `TVBWDCH3`.
2. The geometry constants (C, K, R64, the op order, oracle ids 8, 9 and 10, the domains, chunk labels, shapes).
3. The R64 cell map and constraint list, with KATs on the 4,096 + 4,352 CPU vectors.
4. `opt_layout`: the canonical order, the tile-major map, and the slot point maps (with the transpose KAT).
5. `opt_space`, with its disjointness test.
6. `OptLedger` and `check_opt_count` (1,080 and 1,364).
7. `fp32_exact` and the hyper KAT.
8. The cast-in contract KAT against `bwd_ref.rs`.
9. The A11 output contract KAT against the forward weight reader.

Phase 0 also creates every new module and `.cu` as a stub, and their `mod` and `build.rs` lines. So no Phase 1 lane edits a `mod.rs` or `build.rs`.

**Phase 1.** C-1, C-2, C-3 and B2-5 run in parallel. Each file has exactly one owner; the 3 Phase 0 rows are noted.

| Lane | Owned files |
|---|---|
| **C-1** verifier, wire, statement | NEW `zkml-reduction/src/tv/{opt_section,opt_layout,rne_constraints,fp32_exact,step_wire}.rs`; NEW test-support `zkml-reduction/src/tv/opt_ref.rs` (the CPU R64 record builder: the twin by a separate author); `zkml-reduction/src/tv/{m1_bwd_section,mod}.rs`; `zkml-reduction/src/fasr_next/c2p_verify/{v4,verify}.rs`; `zkml-reduction/src/skel/{v4drv,v4v}.rs`; `zkml-reduction/src/bin/{zkml_verify_file,tv_m1_verify}.rs`; `zkml-verifier/src/{statement_v13,statement_v14}.rs`; `zkml-reduction/Cargo.toml`; `Cargo.toml`; `src/tv/mod.rs` and `build.rs` (Phase 0 only) |
| **C-2** GPU prover | `cuda/tv/fp32_rne.cu` (op-major chunk emit, 16 auxiliary cells, `c` by device pointer, re-cast and min ops); NEW `cuda/tv/{opt_chunk,opt_chunk_harness}.cu`; `cuda/tv/{build,gate,mutants}.sh`; `src/tv/adamw_gpu.rs` (device-resident step entry, no host round trip); `src/tv/clip_prove.rs` (canonical and tree order; CPU order reference only); NEW `src/tv/{opt_prove,opt_gpu}.rs`; `src/skel/v4.rs` (prover O_end with Oracles 8, 9 and 10) |
| **C-3** M2 driver, out-of-process tests, mutants | NEW `src/bin/tv_m2_chain.rs`; NEW `src/tv/opt_carry.rs`; `src/bin/{tv_m1_prove,zkml_prove_to_file,zkml_expect_from_model,v4_end_gate}.rs`; `src/expect_v14.rs`; NEW `tests/{tv_opt_forgery,tv_m2_oop}.rs` |
| **B2-5** B.2 DEV gaps | `zkml-reduction/src/tv/{m1_bwd_chain,head_ref}.rs`; NEW `zkml-reduction/src/tv/dev_gaps.rs` (C-1 creates it in Phase 0 as a pure move of the DEV list out of `open_line`); `zkml-reduction/src/skel/v4v/{bwd,bwd_graph,bwd_head}.rs`; `zkml-reduction/src/skel/full.rs`; `src/skel/full.rs`; `src/resident/bwd/{head_masked,mlp_masked,attn_masked}.rs`; `src/tv/bwd_engine.rs`; NEW `src/tv/uspec_gpu.rs`; NEW `cuda/tv/uspec_masked.cu`; `tests/{tv_m1_forgery,tv_m1_oop}.rs` |

The `OptMutant` enum (test-support) lives in `opt_section.rs` (C-1). C-3 uses it and does not edit it.

## 7. Forgery matrix, gates and claim words

### 7.1 Forgeries (each refused by the composed step or chain verifier; each paired mutant must accept its forgery)

| Row | Forgery | Honest refusal | Paired mutant |
|---|---|---|---|
| 1 | F-clip (a): `c = 1` while the norm is above `max_norm` | `NAME_OPT_TAIL` | `SkipTailCheck` |
| 2 | F-clip (b): drop or reorder 1 tensor in the norm tree | `NAME_OPT_TREE` | `SkipTreeWiring` |
| 3 | F-round: flip 1 `inc` in `AO_U` at param 41 | `NAME_OPT_RNE` | `RneCfg(NoSticky)` (the 7 ref mutants [M `fp32_rne_ref.rs:66-75`]) |
| 4 | F-range: `f = 2^23 + x` in 1 record | `NAME_OPT_LOOKUP` | `SkipLimbLookup` |
| 5 | F-hyper: t = 1 words at t = 2, or 1 ulp off in `bc2s` | `NAME_OPT_HYPER` | `TrustHyperWords` |
| 6 | F-grad: `g_embedding` read without the swap, or 1 `g_*` scaled | `NAME_OPT_BRIDGE` at O_end | `NoTransposeSwap` |
| 7 | F-decay: decay a gain, or skip decay on `wq_3` | `NAME_OPT_RNE` (public decay MLE) | `IgnoreDecayMle` |
| 8 | F-state (a): `OR14_out` is not the A9 output | `NAME_OPT_BRIDGE` (Oracle 9) | `SkipStateOut` |
| 9 | F-state (b): reset m and v at step 2 | `NAME_CHAIN_LINK` | `SkipChainLink` |
| 10 | F-state (c): wrong counter (t = 1 twice) | `NAME_CHAIN_T` + `NAME_OPT_HYPER` | `SkipChainT` |
| 11 | F-recast: 1 weight code +1, or 1 `e_tile` +1 binade | `NAME_OPT_RECAST` | `SkipRecastTie` |
| 12 | F-tie: the 2 vocab slots of Oracle 5 differ | `NAME_OPT_RECAST` | `SkipUnembTie` |
| 13 | F-count: 131 chunks, or 1 chunk twice | `NAME_OPT_COUNT` | `SkipOptCount` |
| 14 | F-order: squeeze `tau_k` before `root_k` | `NAME_OPT_ORDER` | `SkipOptOrder` |
| 15 | F-mask-reuse: 1 optimizer draw in `bwd_space` | `NAME_MASK_REUSE` | `DisableSpaceAudit` |
| 16 | F-pin: flip 1 bit of `--expect-step-statement`, or 1 byte of the `.zkp` | non-zero exit | (tamper gate) |

### 7.2 Gates

All gates run on an sm_90 box. A box needs Deepak's word. No cargo or nvcc runs on the Mac. Each gate needs a nonzero checked count and a positive control that fails.

1. **G1 Phase 0:** `cargo test -p zkml-reduction --features field_k3,stmt_dev,test-support`. It covers the R64 constraints on 8,448 CPU vectors with 0 violations, and each of the 7 RNE mutants violating at least 1 constraint. It also covers geometry asserts (132, 113,246,208, the shapes), the transpose and cast-in KATs, the hyper KAT at t = 1, 2 and 7, and `opt_space` disjointness with the space-2 control.
2. **G2 GPU twin:** the R64 chunks 0, 131 and the tail are byte-equal to `opt_ref.rs`. `--strict` SASS taint is 0/0/0/0/0/0/0 on the changed and new kernels, including the multiplicity histogram (K-C4). compute-sanitizer reports 0 errors. The CUDA API trace shows 0 D2H copies of `Class::Secret` buffers, `c` included.
3. **G3 M1 out of process:** `zkml_verify_file p.zkp --expect model.zkexp --expect-step-statement <hex> --expect-state-in <OR14_1>` exits 0 with `TV_M1_STEP PASS opt_chunks=132/132 opt_records=164,519,936 e_side=1080/1080 tail_ties=1364/1364 or14_out=<hex> waivers=0 open_conditions=N`. A 1-byte tamper exits 1.
4. **G4 M2:** `tv_m2_chain` writes `p1` and `p2`. `--chain` prints `TV_M2 CHAIN PASS steps=2 or14_links=1/1`. Rows 9 and 10 are refused. The CUDA trace shows 0 secret D2H between the steps.
5. **G5:** all 16 rows of 7.1 pass with their mutants.
6. **G6 TCB:** `nm` finds no prover symbols, no `cuda*`, and no `fp32_rne_ref` in `zkml_verify_file`.
7. **G7 census:** peak VRAM measured below 76,293 MiB; data cells per chunk printed (promoting the [D] values to [M]); wall time and proof bytes recorded for the first time.

### 7.3 Order

1. Phase 0 runs with K-C1, K-C2 and K-C3.
2. Phase 1 runs C-1, C-2 and C-3 in parallel, with B2-5 running throughout.
3. G3 (M1).
4. B2-5 P1-5 closes.
5. G4 (M2).
6. G5 to G7.

### 7.4 Claim words

The M1 Stage C row is 'closed weights, masked, conditions open (9), from a committed start'. The 9 conditions:
1. Forward C1b clear parts at `0xF5`.
2. 352 views pending.
3. Head softmax and `normed_final` not tied to the forward.
4. Head RMSNorm VJP.
5. A17 prover-side only for activation and gradient tiles (exact-field DEV backward without E4M3 cast VJPs; TV-C03, TV-C04).
6. Twin-rule author (D7).
7. Auditor pins (model, step statement, `OR14_1`).
8. Public tokens, no dataset root (TV-C12).
9. Committed start, open to offline W0 grinding (TV-C13).

M2 adds a 10th: the 2-opening state commitment (TV-C11, R-b7, inheriting G-j, G-m and G-y) [M `PLAN.md:746, 843-850`]. B2-5 removes conditions 2 to 4. The inherited fasr TRUNK25 conditions stay listed apart [M `tv_conditions.txt:21-23`]. Never write 'zero knowledge', 'bit-exact Marin', or 'proves training' without shape, steps, tokens and recipe.

## 8. Risks and kill tests (before code)

- **K-C1:** a masked zero-check with a batched body of degree 2 or less over 1,216 masked column finals plus cross-oracle finals, on 1 toy chunk on the CPU. Kill: split the products into Gain-style units. That costs more rounds but no new cells.
- **K-C2:** all 7 op types fit in 16 auxiliary cells at degree 2 or less. Kill: R128 and C = 2^15, which gives 264 chunks.
- **K-C3:** the A11 output form and the tile-scale location match the forward reader by KAT, and the `amax` argument passes on 1 tile. Kill: M1 runs with the open condition "MR14 not tied to OR14". That is the genesis gap, and M2 waits for A11.
- **K-C4:** the RG multiplicity histogram on secret limbs passes `--strict` SASS taint by the fasr forward's multiplicity method. Kill: a sort-based oblivious histogram.
- **R-b7:** OR14 pads at 2^19 per row cover 2 openings by count. The theorem stays open (TV-C11). The fallback is a joint opening (option a).

## Decisions needed from you

| Id | Context | Options | Recommendation and why |
|---|---|---|---|
| C-D1 | Where A11 runs | (a) consumer side: each step proves `MR14_t = A11(OR14_t)`; (b) producer side: step t exports `MR14_{t+1}` | (a). Only 1 root is opened by 2 proofs, step 1 has no gap, and no oracle is added. `adamw_mr_next` becomes `or14_out`. |
| C-D2 | The A10 declared sum order | (a) a binary tree per tensor plus a 74-leaf tree; (b) keep the chain of 1,024 per block | (a). The wiring is 2-term LinClaims with value 0, with no new shift argument. No proof has used (b) yet. |
| C-D3 | The cap per chunk oracle | (a) 2^27: 132 openings; (b) 2^28: 66 openings, about 16,672 MiB per chunk [D on I] | (a) for M1, because it matches the brief. Revisit after G7, because (b) halves the openings at the same commit volume. |
| C-D4 | The bias-correction words | (a) an exact FP32 RNE chain; (b) keep `f64::powi` | (a). It is reproducible on every host. The 2 rules agree at t = 1; from t = 2 they can differ by 1 ulp. |
| C-D5 | A fresh optimizer at the start | (a) prove `m_1 = v_1 = 0` with zero claims; (b) leave it open | (a). The fact is public and leaks nothing. |
| C-D6 | A lean record after M2 | (a) R32 (no auxiliary waste, per-type packing); (b) keep R64 | (a) after G7, because it is the main lever on commit volume (25.6x the forward). |
