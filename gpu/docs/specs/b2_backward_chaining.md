> Historical design record (29 Nov 2026; Stage B.2 backward chaining design record). The built code in `../../prover/` uses design `0xF9`/`0xB9` (single `MR14`, declared weight fractions, `BR14 (25, 3)`). References to `sprint_tree/` map to `prover/`, and `PLAN` / `D*` tags are internal sprint references.

---
id: tv-stage-b2-chaining-spec
title: "Stage B.2 Zero-Waiver M1-bwd Composed Chaining Spec (v2)"
author: "Deepak Buddha"
date: 2026-11-29
version: "2.0"
status: "revised for execution after cross-model red-team review"
predecessors:
  - "sprint_tree/TV_M1_SPRINT_SPEC.md"
  - "sprint_tree/TV_STAGE_B2_OPUS_REDTEAM.md"
---

# Stage B.2 Zero-Waiver `M1-bwd` Composed Chaining Spec (v2)

## 0. Revision Summary (v1 -> v2) and Target Claim Words

Version 2 closes all 4 P0 findings, 6 P1 findings, 9 P2 findings, and 3 P3 findings from the cross-model red-team review (`sprint_tree/TV_STAGE_B2_OPUS_REDTEAM.md`, verdict `REVISE_SPEC_FIRST`):

1. **P0-1 closed (`is_bwd_slot` privacy gate):** Oracle-6 privacy is driven from an explicit `private: bool` flag on every entry of `BoundarySlot` / `boundary_wants` / `o6_groups`, covering all 11 new bridge/intermediate slots (`grad_x_1..8`, `dlogits`, `normed_final`, `ce_probs`) plus all existing backward slots (`g_*`, `tgt`, `drms_dot_*`, `ce_denom`). Unit tests and positive controls fail `check_no_clear_grad` with `NAME_GRAD_CLEAR` on every new slot family.
2. **P0-2 closed (`A17` removed from Stage B.2 clear wire):** `WireA17Row`, `a17_layer_rows`, `a17_tiles_checked`, `BwdMutant::SkipA17Clamp`, and clear `amax` FP32 words are removed from the Stage B.2 proof wire, verifier, and claim words so zero private tile maxima leak. `scale_a17` (`K1-7` `clamped_max_abs`) stays a prover-side exact enforcement and standalone verified `sm_90` kernel (`cuda/tv/scale_a17.cu` + `scale_a17_ref.rs` + `scale_a17_gpu.rs`). An in-proof masked `A17` argument is tracked as a separate risk-first study (covering open decision `D12`). Removing the 7 `BwdA17Tile` columns shrinks Layer Oracle-1 backward additions to **7 cols (`983,296` cells) at `l = 1..7`** and **8 cols (`1,048,832` cells) at `l = 0`**.
3. **P0-3 closed (strictly disjoint PRF mask spaces):** One frozen function `bwd_space(kind: BwdSpaceKind) -> u32` in `mask_slot.rs` allocates strictly disjoint space IDs (`1024..=1279`, `1536..=1791`, `2048..=2053`) disjoint from forward spaces (`0`, `1..=256`, `0x7FFF_0001`), retiring Stage A's colliding spaces `2..5` in `tv_m1_prove.rs` and duplicate constants in `bwd_engine.rs`. Backed by a compile-time disjointness test and a runtime audit over both `fasr.sc.mask.v1` and `fasr.zf.scal.v1` with a failing positive control at space 2.
4. **P0-4 closed (explicit non-overlapping Layer `R_B` and `R_S` offsets):** Backward layer round blocks start at `BWD_RB_BASE = round_up_32(FWD_RB_END)` (`12,672` cells = round `396` at Nano, strictly inside `R_B = [0, 393,216)`); backward layer home scalars start at `BWD_RS_BASE_GROUP = FWD_RS_GROUPS` (`60` at Nano, cell `393,456`, strictly inside `R_S = [393,216, 458,752)`, never inside `R_B`).
5. **P1-1 through P1-6 closed:** Erroneous `attn_masked.rs` `wo/wq` loop split removed and Table 1.3 indices fixed (`10 + 2h` / `11 + 2h` + `17*(7 - l)`); one frozen 211-instance execution-order W-DS list (`schedule_ks_m1_exec_dims`) shared by `msc_route.rs` and `msc_ds.rs`; sibling `verify_instance_raised` added to `fasr_next/msc.rs` (leaving forward `verify_instance_pt` untouched); second run/ledger (`AuxBwdRun` + `AuxLedger`) plus `WdsBwdLedger` added alongside the untouched 142-unit `ds_schedule` / `DsRun`; full take-once receiver census across all 448 ledgered cross-oracle/Head finals plus 1,536 layer backward port finals (1,984 total, zero waivers); 100%-disjoint file ownership covering all 13+ previously unowned files behind a Phase 0 (freeze 9 shared contracts in `zkml-reduction`) -> Phase 1 (3 parallel lanes) schedule.
6. **P2-1 through P2-9 and P3-1 through P3-3 closed:** Duplicate `O6Slot::Onehot` dropped (reusing `tgt` + `O(S)` public `token_ids` MLE evaluation, saving `1,048,576` cells -> Oracle-6 census `13,304,832` cells across `130` slots, `o6_msc_base = 4,718,592`); exact `check_bwd_count` tuple `(0, 4, 430)` (`gains = true`) / `(0, 4, 376)` (`gains = false`); exact itemization of all `75` `AuxBwdRun` + Head direct claims; exact `reads = 1` vs `reads = 2` scalar counts; exact `15` `eval_bridge` (`7` write + `8` read) + `1` Head `final_drms_term2` closing = `16 = 2L` Oracle-6 `grad_x_1..8` touches (zero cross-oracle `LinClaim` violations); exact `block_cells(3) == 16` citation (`msc_prove.rs:600-605`); exact `gain_mul` alignment upper bound (`<= 5,440` cells).

### Target Claim Words (`AGENTS.md` Compliant)

> **Stage B.2 target claim (`PE(1, 256, 8)`, Llama Nano 8M, 1 step forward + CE loss + backward, `gains = true`, `0xF5` / `GF(p^3)`):**
> **"closed weights, masked, conditions open (5)"**, with zero receiver waivers across all 448 cross-oracle/Head ledgered masked finals and 1,536 internal layer backward port finals (`1,984` backward masked finals verified take-once) and out-of-process verification via `zkml_verify_file` (`verified_and_tamper_refused`).

The **5 open conditions** carried explicitly on the Stage B.2 acceptance line and in any report are:
1. **Forward `CLEAR_AT_C1B` parts at `0xF5` (`zkml-reduction/src/resident/reduce/masked_port/c1b.rs:102-114`):** 11 forward clear parts remain on `CLEAR_AT_C1B` (parts 3..13: `HeadTie`, `HeadNorm`, `RowscaleLinkOff`, `AvFinal`, `VfinalA`, `ClassC`, `RangeTie`, `ExpSplit`, `RangeMult`, `RowscaleOutHead`, and part 13 forward weight-DS activation final `c`; forward parts 1 and 2 are masked).
2. **`A17` (`K1-7` scale clamp) prover-side only:** Enforced identically on CPU and `sm_90` GPU (`scale_a17.cu` / `scale_a17_ref.rs`) by the prover, not yet proved inside the zero-knowledge circuit; a masked in-proof `A17` argument is a separate study (`D12` open).
3. **Twin-rule separate author (`PLAN D7`):** Who counts as an independent reference author remains open for Deepak's ruling.
4. **Auditor statement & model-root pinning:** Composed security requires the auditor to supply independent `--expect <model.zkexp>` and `--expect-bwd-statement <hex>` pins (never accepted from the prover).
5. **Step scope (M1-bwd only, before Stage C):** Global norm clipping (`A10`), FP32 AdamW update (`A9`), and 2-step checkpoint handoff (`M2`) are not yet included in Stage B.2.

*(Note on Stage A artifacts: until the P0-3 disjoint-mask-space commit lands, any proof emitted by Stage A `src/bin/tv_m1_prove.rs` MUST be labeled `"DEV Stage A: masks reused, not private"` because spaces `2..5` collide with forward `layer_space(1..4)`.)*

---

## 1. End-to-End Composed Proof Topology (`M1-bwd`, `PE(1, 256, 8)`)

### 1.1 Single-Proof Wire & Verification Architecture

Stage B.2 emits **one composed proof file** per training step (Llama Nano 8M, `PE(1, 256, 8)`, `d = 256`, `d_ff = 1024`, `H = 4`, `KV = 1`, `d_h = 64`, `V = 4096`, `L = 8`, `S = 256`, tied embeddings, unfolded RMSNorm gains `G-b`, `MODE_H1K3E` / mode 7, `GF(p^3)`, statement byte `0xF5`), proved by `zkml_prove_to_file --m1-bwd` and verified out-of-process by `zkml_verify_file` (`zkml-reduction` + `zkml-verifier` only, zero prover symbols, **no `--waive-receivers`**).

`tv_m1_prove` and `tv_m1_verify` are retired from the record path once `zkml_prove_to_file --m1-bwd` + `zkml_verify_file` pass end-to-end; `tv_m1_verify` remains a test/diagnostic wrapper around the same zero-waiver verifier core with `Receivers::Waived` removed from record builds.

```text
Prover (GPU-resident sm_90, 0 D2H on private tensors)
  1. Model Commit (Oracle 5, mode 7):
       W_embed/unembed (tied), 8 layers x (wq, wk, wv, wo, gate, up, down),
       17 unfolded RMSNorm gains (attn_norm_0..7, mlp_norm_0..7, final_norm) -> model_root
  2. Forward + Backward Resident Execution on GPU:
       - Forward pass (l = 0..7) + Head + CE loss (prover-side exact K1-7 scale_a17.cu)
       - Backward pass (Head -> l = 7..0 -> emb_scatter)
       - Populate Oracle 6 (130 slots = 13,304,832 cells, PeOpts::M1_BWD_CHAIN):
           fwd slots + 17 norm grads + 8*13 weight grads + g_embedding + tgt + 17 drms_dot
           + ce_denom + 8 grad_x_1..8 + dlogits + normed_final + ce_probs + msc (2^18)
       - Commit Oracle 6 -> boundary_root (root6 absorbed on transcript BEFORE any rho draw)
  3. Per-Layer Reverse Pass + Chained Commit/Verify (l = 7 down to 0, then O_end):
       - Layer l Oracle 1 commits forward columns + 7 backward columns (8 at l = 0)
         + Layer mask slot (524,288 cells: fwd R_B [0, 12,672), bwd R_B [12,672, 41,216),
         fwd R_S [393,216, 393,456), bwd R_S [393,456, 394,452))
       - Head backward (before layer 7 closes, F-11 head_open):
           ce_denom, tgt (tgt_shift), drms_dot_16, g_final_norm, unembed^T (raised W-DS),
           fwd/bwd final gain_mul, 7 Head AuxBwdRun units, 19 Head direct closings
           (final_drms_term2 directly closes Oracle-6 grad_x_8; tgt_shift & emb_scatter
           close O against public token_ids MLE in O(S) = 256 ops)
       - For each layer l = 7 down to 0:
           * eval_bridge_read_l (AuxBwdRun): ties Oracle-6 grad_x_{l+1} -> Layer l O1 BwdGradOut
           * Forward + Backward layer units in frozen P4 execution order:
               - Interleaved 211-instance W-DS schedule (fwd degree-2 + bwd raised degree-3)
               - Layer l D-s units (17 per layer in ds_schedule)
               - Layer l fwd + bwd gain_mul (4 per layer in AuxBwdRun)
               - Layer l internal backward port units (103 non-wgrad units from BWD_PORT_LIST)
           * If l >= 1: eval_bridge_write_l (AuxBwdRun): ties Layer l residual-add -> Oracle-6 grad_x_l
           * If l == 0: emb_scatter (D-s #140) + head_du (D-s #141) with tied split pad m_emb_split
           * Layer l close gates:
               DsLedger::finish_layer(Some(l)) == 0
               WdsBwdLedger::finish_layer(Some(l)) == 0
               AuxLedger::finish_layer(Some(l)) == 0
               bwd_layer::final_partition(l) + Layer R_B / R_S CopyTie
  4. O_end Final Close:
       - DsLedger::finish() == 0 (282/282)
       - WdsBwdLedger::finish() == 0 (105/105)
       - AuxLedger::finish() == 0 (61/61 = 15 bridge + 34 gain_mul + 12 head_aux)
       - check_bwd_count: exact tuple (0, 4, 430) [gains=true] or (0, 4, 376) [gains=false]
       - check_no_clear_grad: private-flag gate over all 130 Oracle-6 slots
       - DsFrames::check_ties: CopyTie over entire DsFrames block region and bwd_scal_region
       - Batched C2' opening on Oracle 5 and Oracle 6 -> single composed .zkp file
```

### 1.2 Cross-Oracle Boundary Algebra & Zero-Leak Bridges (Closing P2-4 and P2-8)

Every `LinClaim` in `V4Verifier` obeys strict single-oracle isolation:
- `O_end` `LinClaim`s may reference **only Oracle 5 and Oracle 6** (`zkml-reduction/src/skel/v4v.rs:1500`).
- Layer `l` `LinClaim`s may reference **only Layer `l` Oracle 1** (`src/skel/msc_route.rs:640`).

Accordingly, every boundary tensor shared between Layer `l` (Oracle 1) and `O_end` (Oracle 6) is bound exclusively by a masked form-(b) sum-check whose round blocks live on Oracle 6 (`DsFrames`) and whose raised final `A = T_O1(r') + kappa(r'_t) * m` is handed through a take-once ledger to Layer `l`, where the home scalar `m` was committed in Layer `l` Oracle 1 `R_S` **before** `r'` was drawn (`ds_order` requires Layer `l` in `Phase::Open`):

1. **Inter-layer activation gradients `grad_x_1..8` (`8` Oracle-6 slots, `16 = 2L` Oracle-6 touches):**
   - **Write side of `grad_x_8` (Head, `1` touch):** `final_drms_term2` runs natively in `O_end` (`AuxBwdRun`, Oracle 6) and binds Oracle-6 slot `grad_x_8` directly with `-w * grad_x_8(rho_gx8)` alongside `-m_term_split` (`reads = 2`, shared with `final_drms_term1`). Zero cross-oracle bridge is needed.
   - **Write side of `grad_x_1..7` (`7` touches):** `7` `eval_bridge_write_l` units (`l = 1..7`, `AuxBwdRun`, `16` rounds `[2; 15, 3]`, `256` cells each on `DsFrames`). At fresh `rho_w` drawn after Layer `l` Oracle 1 and `root6` are committed, each unit proves `sum_{x in {0,1}^{16}} eq(rho_w, x) * grad_in_l(x) = grad_x_l(rho_w)`. Its `O_end` `LinClaim` binds Oracle-6 `DsFrames` + `-eps * 2^-16 * grad_x_l(rho_w)`; its 1 masked final `A_write_l` is owed in `AuxLedger` (`layer = Some(l)`) and taken once by Layer `l`'s residual-add combiner (`grad_x_mid_l + d_attn_in_l`, avoiding any `BwdGradIn` Oracle-1 column at `l = 1..7`).
   - **Read side of `grad_x_1..8` (`8` touches):** `8` `eval_bridge_read_l` units (`l = 0..7`, `AuxBwdRun`, `16` rounds `[2; 15, 3]`, `256` cells each on `DsFrames`). At fresh `rho_r` drawn after Layer `l` Oracle 1 and `root6` are committed, each unit proves `sum_{x in {0,1}^{16}} eq(rho_r, x) * BwdGradOut_l(x) = grad_x_{l+1}(rho_r)`. Its `O_end` `LinClaim` binds Oracle-6 `DsFrames` + `-eps * 2^-16 * grad_x_{l+1}(rho_r)`; its 1 masked final `A_read_l` is owed in `AuxLedger` (`layer = Some(l)`) and taken once by Layer `l` on Oracle-1 column `BwdGradOut`.
   - **Layer 0 `grad_x_0` (no Oracle-6 slot):** Layer `0` commits `BwdGradIn` (`8`th Oracle-1 column at `l = 0` only). `emb_scatter` (`ds_schedule` #140) owes final 1 (`grad_x_0`) to `DsLedger` (`layer = Some(0)`), taken once by Layer `0` on `BwdGradIn`.
   - **Total `grad_x_1..8` Oracle-6 touches:** `1` (Head `final_drms_term2`) + `7` (`eval_bridge_write_1..7`) + `8` (`eval_bridge_read_0..7`) = **`16 = 2L`**, with zero cross-oracle `LinClaim` violations and zero clear gradient values.

2. **Reusing Oracle-6 `tgt` and dropping duplicate `O6Slot::Onehot` (P2-8):**
   - `O6Slot::Tgt` (`2^20` cells at Nano) remains committed in Oracle 6 (`private = true`), read masked by `ce_grad` and `tgt_shift` (`ds_schedule` #1, `DsKind::Tgt`).
   - No duplicate `O6Slot::Onehot` (`2^20` cells) is added. Under Stage B.2 (`LossMask::Full` or `LossMask::Public`, public `token_ids` on the statement; `LossMask::Private` refused by `NAME_MASK_PRIVATE` at `bwd_head.rs:30, 72`), the token one-hot multilinear extension `O(r_v, r_s) = sum_{s=0}^{S-1} eq(r_s, s) * eq(r_v, token_ids[s])` is evaluated directly by the verifier in `O(S)` (`256` field ops at Nano).
   - Both `tgt_shift` (`ds_schedule` #1, final 0: `A_O' = O(r_c, r_y) + kappa_O' * m_O'`) and `emb_scatter` (`ds_schedule` #140, final 0: `A_O = O(r_s, rho_v) + kappa_O * m_O`) close their `O` masked finals directly in `O_end` via 1-term scalar claims `kappa * m = A - O_public(point)` on Oracle-6 `bwd_scal_region`, saving `1,048,576` cells at `S = 256` and `33,554,432` cells at `S = 8,192`.
   - When `D11` (private tokens/loss mask) is later designed, `O` can derive rows `1..S-1` from `tgt` (`O(s, v) = tgt(s - 1, v)`) plus one single `2^12` slot for `token[0]`, still avoiding a duplicate `2^20` slot.

3. **Unfolded RMSNorm `gain_mul` (`34` units = `17` fwd + `17` bwd, `AuxBwdRun`):**
   - Each unit (`src/resident/bwd/gain_masked.rs:10-16`) proves `sum_{c in 0..d} eq(r_c, c) * act(r_r, c) * gamma[c]` over `nm = 8` rounds with `degs = [3; 7, 4]`, `Sc3Open { a: true, b: false }` (`gamma` never opened in clear).
   - Its `O_end` `LinClaim` binds Oracle-6 `DsFrames` round blocks and Oracle-5 `gamma` slot (`attn_norm_0..7`, `mlp_norm_0..7`, `final_norm`); its 1 masked activation final `A_act` is owed in `AuxLedger` (`layer = Some(l)` for the `32` layer norms; `layer = None` for the `2` final norms).

### 1.3 Frozen `ds_schedule` Index Table (142 Units, `bwd.rs:280-313`, Closing P1-1)

`ds_schedule` is **frozen and untouched** (all 142 units, 282 finals, and all `F-11` tests stay identical). Table 1.3 fixes the v1 index error on `g_wo` / `g_wq` to match `bwd.rs:298-301`, `bwd.rs:1325-1328`, and `src/resident/bwd/attn_masked.rs:417-462` (which ALREADY emits `g_wo[h]` then `g_wq[h]` per head `h`; no loop split in `attn_masked.rs` is needed!):

| `ds_schedule` index (`gains = true`) | Unit (`DsSpec::name()`) | `DsKind` | Rounds / `degs` | Finals | Receiver Layer(s) |
|---:|---|---|---|---:|---|
| `0` | `ce_denom` | `CeDenom` | `12`: `[2; 11, 3]` | `1` | `None` (Head) |
| `1` | `tgt` (`tgt_shift`) | `Tgt` | `8`: `[2; 7, 3]` | `1` | `None` (Head -> public `O`) |
| `2` | `drms_dot_16` | `Dot { avg: false }` | `16`: `[3; 14, 4, 4]` | `2` | `None, None` (Head) |
| `3` | `g_final_norm` | `Gain` | `16`: `[3; 14, 4, 4]` | `2` | `None, None` (Head) |
| `4 + 17*(7 - l)` | `drms_dot_{2l+1}` (`l = 7..0`) | `Dot { avg: true }` | `16`: `[3; 14, 4, 4]` | `2` | `Some(l), Some(l)` |
| `5 + 17*(7 - l)` | `g_down_l` | `Wgrad(HiddenOp)` | `8`: `[2; 6, 3, 3]` | `2` | `Some(l), Some(l)` |
| `6 + 17*(7 - l)` | `g_gate_l` | `Wgrad(MlpNorm)` | `8`: `[2; 6, 3, 3]` | `2` | `Some(l), Some(l)` |
| `7 + 17*(7 - l)` | `g_up_l` | `Wgrad(MlpNorm)` | `8`: `[2; 6, 3, 3]` | `2` | `Some(l), Some(l)` |
| `8 + 17*(7 - l)` | `g_mlp_norm_l` | `Gain` | `16`: `[3; 14, 4, 4]` | `2` | `Some(l), Some(l)` |
| `9 + 17*(7 - l)` | `drms_dot_{2l}` | `Dot { avg: true }` | `16`: `[3; 14, 4, 4]` | `2` | `Some(l), Some(l)` |
| **`10 + 2h + 17*(7 - l)`** | **`g_wo_l` head `h` (`h = 0..3`)** | `Wgrad(One)` | `8`: `[2; 6, 3, 3]` | `2` | `Some(l), Some(l)` |
| **`11 + 2h + 17*(7 - l)`** | **`g_wq_l` head `h` (`h = 0..3`)** | `Wgrad(AttnNorm)` | `8`: `[2; 6, 3, 3]` | `2` | `Some(l), Some(l)` |
| `18 + 17*(7 - l)` | `g_wk_l` head `0` | `Wgrad(AttnNorm)` | `8`: `[2; 6, 3, 3]` | `2` | `Some(l), Some(l)` |
| `19 + 17*(7 - l)` | `g_wv_l` head `0` | `Wgrad(AttnNorm)` | `8`: `[2; 6, 3, 3]` | `2` | `Some(l), Some(l)` |
| `20 + 17*(7 - l)` | `g_attn_norm_l` | `Gain` | `16`: `[3; 14, 4, 4]` | `2` | `Some(l), Some(l)` |
| `140` | `g_embedding` (`emb_scatter`) | `Scatter` | `8`: `[2; 6, 3, 3]` | `2` | `None` (public `O`), `Some(0)` (`BwdGradIn`) |
| `141` | `g_embedding` (`head_du`) | `HeadDu` | `8`: `[2; 6, 3, 3]` | `2` | `None, None` (`dlogits`, `normed_final`) |

---

## 2. Privacy, Mask-Space, and Soundness Contracts (P0-1 through P0-4, P1-2 through P1-5)

### 2.1 P0-1: Slot-Table-Driven Privacy Gate (`is_bwd_slot` & `check_no_clear_grad`)

`is_bwd_slot(name)` MUST NOT rely on hand-maintained prefix checks that silently miss new slots.

- **Single source of truth (`zkml-reduction/src/fasr_next/c2p_verify/v4.rs` & `mask_slot.rs`):**
  1. Add `pub private: bool` to `BoundarySlot` (`c2p_verify/v4.rs`) and `o6_groups` metadata (`mask_slot.rs`).
  2. Set `private = false` **only** on the forward public-boundary slots (`x0`, `rowscale_mult`, `msc`, `logit_col_0..4`, `logit_limb_mult`, `rowscale_vec_0..16`).
  3. Set `private = true` on **every** backward gradient, target, and intermediate bridge slot:
     - Existing (`M1_BWD`): `g_embedding`, `g_gate_*`, `g_up_*`, `g_down_*`, `g_wq_*`, `g_wo_*`, `g_wk_*`, `g_wv_*`, `g_attn_norm_*`, `g_mlp_norm_*`, `g_final_norm`, `tgt`, `drms_dot_*`, `ce_denom`.
     - New (`M1_BWD_CHAIN`, 11 slots): **`grad_x_1..8`, `dlogits`, `normed_final`, `ce_probs`**.
  4. `check_no_clear_grad` (`zkml-reduction/src/skel/v4v/bwd.rs:965-991`) filters `t.iter().filter(|x| x.private)` directly (and `is_bwd_slot(name)` delegates to the same helper so no drift is possible). Under `private == true`, any single claim on `self.lambda.boundary` intersecting a `private` slot, or any `self.lambda.lin` claim touching a `private` slot without a nonzero mask term inside the `msc` slot, is refused with `Site::GradInClear` / `NAME_GRAD_CLEAR`.
- **Mandatory unit tests & positive controls:**
  - `all_non_fwd_o6_slots_are_private`: iterates every `BoundarySlot` of `PeOpts::M1_BWD_CHAIN` at `(1, 256, 8)` and `(1, 256, 2)`, asserting that every slot not in `PeOpts::FWD` has `private == true`.
  - Positive controls in `tests/tv_m1_forgery.rs` (rows `9b` targeting `grad_x_4`, `9c` targeting `ce_probs` and `dlogits`, `9d` targeting `tgt` and `normed_final`): each injects a clear single claim on the named slot and asserts refusal with `NAME_GRAD_CLEAR` on the honest verifier and acceptance on `BwdMutant::SkipClearGradCheck`.

### 2.2 P0-2: `A17` Removed from Stage B.2 Clear Wire (Zero `amax` Leakage)

To keep Stage B.2 100% free of clear witness leakage:

- **Removed from Stage B.2 wire, verifier, acceptance output, and claim words:**
  - Delete `WireA17Row`, `a17_layer_rows` from `M1BwdWireV2` / `M1BwdPayload`.
  - Remove `verify_a17_row` / `verify_a17_product_spread` calls from `m1_bwd_section.rs` and `m1_wire.rs`.
  - Remove `a17_tiles_checked=86016`, `BwdMutant::SkipA17Clamp`, and forgery row 5 (`F-scale / A17`) from Stage B.2 acceptance and forgery tests.
  - Remove the `7` `CommitId::BwdA17Tile(0..7)` columns (`102,400` cells/layer) from Layer Oracle 1.
- **Retained prover-side exact enforcement & standalone verified `sm_90` twin:**
  - `zkml-reduction/src/tv/scale_a17_ref.rs` (CPU reference + all 8 `A17Mutant` unit tests) and `cuda/tv/scale_a17.cu` + `src/tv/scale_a17_gpu.rs` (`sm_90` GPU twin, byte-equal to CPU reference on every K1-7 test vector) remain compiled, tested, and run by the prover (`src/tv/bwd_engine.rs`) to enforce exact `K1-7` `clamped_max_abs` (`<= 6` binades per row, `<= 12` product spread, `B_k * 128 * 229_376^2 * 2^spread < 2^62`) on every FP8 tensor before quantization.
- **Tracked separate study (risk-first rule, `PLAN D12`):**
  - Proving `A17` *inside* the zero-knowledge proof without sending `amax` in clear requires a masked max-abs/range-bracket argument over committed E4M3 tile maxima; this is tracked as a separate study + kill test outside Stage B.2 and listed as Open Condition #2 in Section 0.

### 2.3 P0-3: Strictly Disjoint PRF Mask Spaces (Zero Mask Reuse)

Stage A (`src/bin/tv_m1_prove.rs:451-505`) drew backward masks in spaces `2, 3, 4, 5` with `uid`/`sid` starting at `0` under the same `attempt::seed()`, colliding with forward `layer_space(l) = 1 + l` for `l = 1..4` (`mask_slot.rs:263-265`), while `src/tv/bwd_engine.rs:58-60` carried duplicate hardcoded constants `0x7476_0001/0002`.

Stage B.2 eliminates all mask reuse by freezing **one single space allocator** in `zkml-reduction/src/skel/mask_slot.rs`:

```rust
pub const BWD_LAYER_BLOCKS_BASE: u32 = 1024;  // 1024..=1279 (l = 0..255)
pub const BWD_LAYER_SCALARS_BASE: u32 = 1536; // 1536..=1791 (l = 0..255)
pub const BWD_HEAD_SPACE: u32 = 2048;
pub const BWD_BRIDGE_SPACE: u32 = 2049;
pub const BWD_GAIN_SPACE: u32 = 2050;
pub const BWD_WDS_SPACE: u32 = 2051;
pub const BWD_DS_BLOCKS_SPACE: u32 = 2052;
pub const BWD_DS_SCALARS_SPACE: u32 = 2053;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BwdSpaceKind {
    LayerBlocks(u32),  // l < 256 -> 1024 + l
    LayerScalars(u32), // l < 256 -> 1536 + l
    Head,              // 2048
    Bridge,            // 2049
    Gain,              // 2050
    WdsBwd,            // 2051
    DsBlocks,          // 2052
    DsScalars,         // 2053
}

pub fn bwd_space(kind: BwdSpaceKind) -> Result<u32, String> { ... }
```

- **Disjointness table (all `L <= 256`):**
  - Forward spaces (existing, untouched): `{0}` (`O_end` forward W-DS), `1..=256` (`layer_space(0..255)`), `{0x7FFF_0001}` (`HEAD_PORT_LAYER`, `mask_slot.rs:889`).
  - Backward spaces (new): `1024..=1279`, `1536..=1791`, `{2048, 2049, 2050, 2051, 2052, 2053}`.
  - Pairwise intersection between forward and backward spaces, and between any two `BwdSpaceKind` variants, is **empty**.
- **Per-space monotonic instance counter:** Within each `(domain, space)`, `inst` starts at `0` and strictly increases by `1` per unit/scalar draw, never resetting within a single proof attempt.
- **First-commit cleanup:** Retire literal spaces `2..5` in `src/bin/tv_m1_prove.rs` and `0x7476_0001/0002` in `src/tv/bwd_engine.rs` in the first Stage B.2 commit so all call sites go exclusively through `bwd_space(...)`.
- **Mandatory tests & positive control:**
  1. `bwd_space_disjoint_from_all_fwd_spaces` (unit test in `mask_slot.rs`): enumerates `0`, `layer_space(0..256)`, `layer_space(HEAD_PORT_LAYER)`, and every `bwd_space(...)` for `l = 0..256`; asserts `HashSet` cardinality equals total count (zero collisions) and `LayerBlocks(256)` / `LayerScalars(256)` return `Err`.
  2. `prf_mask_audit_zero_reuse` (test-support audit hook in `mask_slot.rs` / `tests/tv_m1_oop.rs`): records every `(domain, space, inst)` drawn through **both** `fasr.sc.mask.v1` and `fasr.zf.scal.v1` (`mask_slot.rs:664-665`) over a full Nano `M1-bwd` proof and asserts zero duplicate triples, paired with a **positive control** injecting one extra draw at `space = 2, inst = 0` (reproducing Stage A) that MUST fail the audit by name (`NAME_MASK_REUSE`).

### 2.4 P0-4: Explicit Non-Overlapping Layer `R_B` and `R_S` Backward Base Offsets

Each layer's `524,288`-cell mask slot (`mask_slot.rs:34-43`) is partitioned into four fixed regions (`ROUND_FRAME = 32`):
- `R_B`: `[0, 393,216)` (`393,216` cells = `12,288` frames of 32 cells)
- `R_S`: `[393,216, 458,752)` (`65,536` cells = `16,384` scalar groups of 4 cells)
- `R_F`: `[458,752, 491,520)` (`32,768` cells)
- `R_C`: `[491,520, 524,288)` (`32,768` cells)

Stage A (`src/bin/tv_m1_prove.rs:457-458`) erroneously started `layer_block_cursor = 0` (overwriting forward `R_B`) and `layer_scal_cursor = 1 << 18 = 262,144` (inside `R_B`, not `R_S`). Stage B.2 fixes both with shape-derived offsets frozen in `zkml-reduction/src/skel/mask_slot.rs`:

| Region | Sub-region | Formula (`LayerDims` / Nano `PE(1,256,8)`) | Exact Nano Offset Range (cells) | Usage / Free Headroom |
|---|---|---|---|---|
| `R_B` `[0, 393,216)` | Forward port rounds | `39` units (`port_layer_list_for(4,1)`), `396` rounds x `32` `[D]` | `[0, 12,672)` (`FWD_RB_END = 12,672`) | `12,672` cells (`3.2%`) |
| `R_B` `[0, 393,216)` | **Backward port rounds** | **`BWD_RB_BASE = round_up_32(FWD_RB_END) = 12,672`** (round `396`); `103` non-wgrad units = `892` rounds x `32` `[D]` | **`[12,672, 41,216)`** | `28,544` cells (`7.3%`); **`352,000` cells (`89.5%`) free** |
| `R_S` `[393,216, 458,752)` | Forward port scalars | `FWD_RS_GROUPS = 60` (`port_scalars_per_layer` at Nano) x `4` `[M: msc_route.rs:1403]` | `[393,216, 393,456)` (groups `0..60`) | `240` cells (`0.4%`) |
| `R_S` `[393,216, 458,752)` | **Backward home scalars** | **`BWD_RS_BASE_GROUP = FWD_RS_GROUPS = 60`**; `249` groups/layer x `4` (`249` = `192` internal + `34` D-s (`35` at `l=0`) + `13` bwd W-DS + `2` bridge (`1` at `l=0`) + `4` gain + `4` split pads) `[D]` | **`[393,456, 394,452)`** (groups `60..309`) | `996` cells (`1.5%`); **`64,300` cells (`98.1%`) free** |

*(Forward Nano `R_B` exact derivation `[D]` from `src/skel/msc_route.rs:550-578, 1262-1275` at `ns=8, nm=8, nd=6, nf=10, H=4, KV=1`: `swiglu` 18 + `normed_batch/normed_wide_join/x2_batch/n1_batch/x_batch` `5*16=80` + `mlp_norm/n1_norm` `2*8=16` + `4` heads x (`av_mm` 8 + `4*scores_mm` 24 + `q_join` 14 + `q_rope` 14 = 60) `240` + `1` kv group x (`k_batch/k_rope/v_batch` `3*14=42`) = **`396` rounds = `12,672` cells**, correcting v1's erroneous `~7,000` estimate [P2-6].)*

- **Mandatory guard (`mask_slot.rs` + `bwd_layer.rs`):** `plan_slot` and a dedicated unit test assert `FWD_RB_END <= BWD_RB_BASE`, `BWD_RB_BASE % 32 == 0`, `BWD_RB_END <= R_B_CELLS`, `FWD_RS_GROUPS <= BWD_RS_BASE_GROUP`, and `R_S_START + 4 * BWD_RS_END_GROUP <= R_S_START + R_S_CELLS` for every layer `l = 0..L-1`, plus Layer `CopyTie` checking `[BWD_RB_BASE, BWD_RB_END)` and `[R_S_START + 4*BWD_RS_BASE_GROUP, R_S_START + 4*BWD_RS_END_GROUP)`.

### 2.5 P1-2 & P1-3: Unified 211-Instance W-DS Schedule and Degree-3 Raised Backward W-DS

1. **One frozen execution-order W-DS list (`schedule_ks_m1_exec_dims`, P1-2):**
   - Replace the two separate forward/backward sequential lists under `PeOpts::M1_BWD_CHAIN` with ONE canonical constructor in `zkml-reduction/src/skel/msc_prove.rs`:
     ```rust
     pub struct WdsExecEntry {
         pub inst_id: u32,          // 0..210 in exact P4 execution order
         pub is_bwd: bool,          // false = fwd (106), true = bwd (105)
         pub layer: Option<u32>,    // None = embed/unembed/unembed^T, Some(l) = layer l
         pub site: &'static str,    // e.g. "wq", "down_t", "unembed_t"
         pub k: usize,              // number of sum-check rounds
         pub raised_round: Option<usize>, // None for fwd (deg 2); Some(k - 1) for bwd (deg 3)
         pub first_round: u64,      // cumulative round cursor in [0, 1584)
         pub prf_space: u32,        // 0 for fwd; BWD_WDS_SPACE (2051) for bwd
         pub prf_inst: u32,         // monotonic counter per prf_space (0..105 / 0..104)
     }
     pub fn schedule_ks_m1_exec_dims(d: &SchedDims) -> Result<Vec<WdsExecEntry>, String>
     ```
   - Both prover (`src/skel/msc_route.rs`) and verifier (`zkml-reduction/src/skel/v4v/msc_ds.rs`) iterate this single table in exact reverse-pass P4 execution order. Total rounds = `804` (fwd) + `780` (bwd) = `1,584` (`NANO_HEAD_ROUND0_BWD`, `[M: mask_slot.rs:1013]`), occupying one contiguous block `[0, 25,344)` (`1,584 * 16` cells) inside Oracle 6's `msc` slot.
   - `PeOpts::FWD` keeps `schedule_ks_dims(d, false)` untouched, so **zero 1B or Nano M1-fwd KATs move**. Under `PeOpts::M1_BWD_CHAIN`, interleaved execution order assigns each W-DS instance its exact P4 `first_round` and `inst_id`, replacing Stage A's `next_round` sequential assumption in `msc_ds.rs`.

2. **Sibling `verify_instance_raised` in `fasr_next/msc.rs` (P1-3):**
   - `zkml-reduction/src/fasr_next/msc.rs:303-344` (`verify_instance_pt`) is **NOT modified** so all forward degree-2 proof bytes and tests stay bit-identical.
   - Add a new sibling function `verify_instance_raised` in `zkml-reduction/src/fasr_next/msc.rs` (wired through `zkml-reduction/src/skel/v4v/msc_ds.rs` when `entry.raised_round == Some(t)`):
     - Expects `degs = [2; k - 1, 3]` (round `t = k - 1` raised to degree 3; `block_cells(3) == 16` `[M: zkml-reduction/src/skel/msc_prove.rs:600-605]`, so every round still takes 16 cells in `[0, 25,344)`).
     - Reads the masked activation final `A = c + kappa(r_t) * m` (never clear `c`; refuses if `kappa(r_t) == 0` with `NAME_BOOLEAN_T` or if clear `c` is supplied).
     - Emits the `O_end` `LinClaim` on Oracle-5 weight slot + Oracle-6 W-DS round blocks, and pushes `(entry.site, entry.layer, r_point, A, kappa)` into `WdsBwdLedger` (105 entries total: 1 `unembed^T` at `layer = None` + `8 * 13 = 104` layer `W^T` dgrads at `layer = Some(l)`).
   - Prover side (`src/skel/msc_route.rs` + `src/resident/reduce.rs`): raises round `k - 1` of every backward W-DS call using `set_msc_atoms_at` with mask drawn from `(BWD_WDS_SPACE, entry.prf_inst)`.
   - **Mandatory 1-instance raised-WDS KAT:** CPU reference + GPU twin (`sm_90`, byte-equal) + verifier arm (`verify_instance_raised`) + drop-raise mutant (refuses when round `k - 1` is unraised or `c` is sent clear).
   - *(Forward weight-DS activation final `c` stays on `CLEAR_AT_C1B` part 13 at `0xF5` (`msc_ds.rs:189-191`) and is explicitly disclosed in Open Condition #1.)*

### 2.6 P1-4 & P1-5: `AuxBwdRun`, `AuxLedger`, `WdsBwdLedger`, and Complete Zero-Waiver Receiver Census

`ds_schedule` (`142` units, `282` finals), `DsRun`, and `DsLedger` remain **frozen and untouched** (keeping all existing `F-11` tests green). Stage B.2 adds two sibling ledgers and one sibling run sharing `DsRun`'s `DsFrames` cursor (`alloc_blocks` / `alloc_scalar`, `bwd.rs:692-700`) in one frozen canonical emission order:

1. **`AuxBwdRun` + `AuxLedger` (`zkml-reduction/src/skel/v4v/bwd.rs` & `bwd_layer.rs`):**
   Verifies and tracks all `56` non-D-s masked units whose round blocks live on Oracle-6 `DsFrames` (`gains = true`; `22` units if `gains = false`):
   - `15` `eval_bridge` units (`7` write `l = 1..7` + `8` read `l = 0..7`, `[2; 15, 3]`, `1` final each -> `15` finals in `AuxLedger`).
   - `34` `gain_mul` units (`17` fwd + `17` bwd, `[3; 7, 4]`, `1` final each -> `34` finals in `AuxLedger`; `0` when `gains = false`).
   - `7` Head non-D-s masked units (`layer = None`, `12` finals in `AuxLedger`):
     1. `ce_grad` (`[2; 7, 3]`, `1` final: `diff`)
     2. `ce_softmax_div` (`[3; 18, 4, 4]`, `2` finals: `ce_probs`, `ce_denom`)
     3. `final_drms_term1` (`[3; 6, 4, 4]`, `2` finals: `rf`, `dnorm_final`; reads `+m_term_split`)
     4. `final_drms_term2` (`[3; 6, 4, 4]`, `2` finals: `c3_dot`, `x_final`; reads `-m_term_split` and closes Oracle-6 `grad_x_8`)
     5. `final_drms_c3_dot` (`[3; 6, 4, 4]`, `2` finals: `rf_sq`, `drms_dot_16`)
     6. `final_drms_rf_sq` (`[3; 6, 4, 4]`, `2` finals: `rf_a`, `rf_b`)
     7. `head_batch_dnorm_final` (`[2; 15, 3]`, `1` final: `dnorm_final_out` -> form-(b) input to `bwd_gain_final`)
2. **`WdsBwdLedger` (`zkml-reduction/src/skel/v4v/msc_ds.rs`):**
   Tracks all `105` raised backward weight-DS finals (`1` Head `unembed^T` + `8 * 13 = 104` layer `W^T` dgrads), with `take(site, layer)`, `finish_layer(Some(l))`, and `finish()` enforcing take-once (`left == 0`).

#### Complete Receiver Census Table (Nano `PE(1, 256, 8)`, `gains = true`, Zero Waivers)

| # | Masked Unit Family | Producer Region | Masked Finals | Home Scalar Location | Take-Once / Tie Gate |
|---|---|---|---:|---|---|
| 1 | `DsRun` (`ds_schedule`, 142 units) | O6 `DsFrames` | **282** (`9` Head + `273` Layer) | `9` O6 `bwd_scal_region`; `273` Layer O1 `R_S` | `DsLedger::take` + `finish_layer` + `finish` |
| 2 | Backward W-DS raised (`105` units) | O6 W-DS `[0, 25,344)` | **105** (`1` Head + `104` Layer) | `1` O6 `bwd_scal_region`; `104` Layer O1 `R_S` | `WdsBwdLedger::take` + `finish_layer` + `finish` |
| 3 | Inter-layer `eval_bridge` (`15`: `7`W + `8`R) | O6 `DsFrames` (`AuxBwdRun`) | **15** (`2` at `l=1..7`, `1` at `l=0`) | `15` Layer O1 `R_S` | `AuxLedger::take` + `finish_layer` + `finish` |
| 4 | Norm `gain_mul` (`34`: `17` fwd + `17` bwd) | O6 `DsFrames` (`AuxBwdRun`) | **34** (`2` Head + `32` Layer) | `2` O6 `bwd_scal_region`; `32` Layer O1 `R_S` | `AuxLedger::take` + `finish_layer` + `finish` |
| 5 | Head non-D-s masked (`7` units) | O6 `DsFrames` (`AuxBwdRun`) | **12** (all Head, `layer = None`) | `12` O6 `bwd_scal_region` | `AuxLedger::take` + `finish_layer(None)` |
| 6 | Layer internal bwd port (`8 * 103` non-wgrad units from `BWD_PORT_LIST`) | Layer `0..7` O1 `R_B` | **1,536** (`8 * (13 MLP + 179 Attn)`) | Layer `0..7` O1 `R_S` (`BWD_RS_BASE_GROUP..`) | `bwd_layer::final_partition` + Layer `CopyTie` |
| **Total** | **All backward masked finals** | **O6 + Layer O1** | **1,984** (`448` ledgered + `1,536` layer) | **`27` O6 scalar groups + `1,992` Layer `R_S` groups** | **Zero waivers across all 6 families** |

### 2.7 Exact `O_end` Claim Tuple (`check_bwd_count`) & Scalar `reads` Counts (P2-1, P2-2, P2-3)

#### Full `check_bwd_count` Tuple `(o5_single, o6_single, lin)` (`bwd.rs:406, 994`, `v4drv.rs:68`)

| Component | `gains = true` (C2 record) | `gains = false` (C3 fallback) | Source / Notes |
|---|---:|---:|---|
| `o5_single` | **0** | **0** | Private model weights (mode 7) |
| `o6_single` | **4** | **4** | Forward public-boundary singles (`private_schedule_ex`) |
| `lin`: `private_schedule_ex` | **213** | **213** | `106` fwd W-DS + `105` bwd raised W-DS + `2` fwd joined (`rowscale_joined`, `logit_joined`) |
| `lin`: `ds_schedule` (`DsRun`) | **142** | **125** | Frozen `bwd.rs:280-313` (`-17` norm gains in C3) |
| `lin`: `AuxBwdRun` (`eval_bridge` + `gain_mul` + Head aux) | **56** | **22** | `15` `eval_bridge` + `34` `gain_mul` (`0` in C3) + `7` Head aux units |
| `lin`: `HEAD_DIRECT_LIN` (itemized below) | **19** | **16** | Direct masked slot/scalar closings on Oracle 6 (`-3` final-norm gain closings in C3) |
| **Exact `check_bwd_count` tuple `(o5, o6, lin)`** | **`(0, 4, 430)`** | **`(0, 4, 376)`** | Checked by `Site::BwdCount` before `check_no_clear_grad` |

#### Complete Itemization of `HEAD_DIRECT_LIN` (`19` Claims at `gains = true`)

1. `ce_exp_logits_bind` (`ce_denom` D-s #0 final 0 <-> `ce_softmax_div` `exp_logits`)
2. `tgt_shift_onehot_close` (`tgt` D-s #1 final 0 <-> public `token_ids` MLE `O(r_c, r_y)`)
3. `drms_dot16_normed_close` (`drms_dot_16` D-s #2 final 1 <-> Oracle-6 `normed_final`)
4. `g_final_norm_normed_close` (`g_final_norm` D-s #3 final 1 <-> Oracle-6 `normed_final`) *(omitted in C3)*
5. `emb_scatter_onehot_close` (`emb_scatter` D-s #140 final 0 <-> public `token_ids` MLE `O(r_s, rho_v)`)
6. `head_du_dlogits_close` (`head_du` D-s #141 final 0 <-> Oracle-6 `dlogits`)
7. `head_du_normed_close` (`head_du` D-s #141 final 1 <-> Oracle-6 `normed_final`)
8. `unembed_t_dlogits_close` (`unembed^T` bwd W-DS #0 raised final <-> Oracle-6 `dlogits`)
9. `fwd_gain_final_normed_close` (`fwd_gain_final` `AuxBwdRun` final <-> Oracle-6 `normed_final`) *(omitted in C3)*
10. `bwd_gain_final_dout_close` (`bwd_gain_final` `AuxBwdRun` final <-> `unembed^T` output) *(omitted in C3)*
11. `ce_grad_diff_split` (`ce_grad` final 0 `diff` <-> Oracle-6 `tgt` + `m_diff` + `-m_diff_split`, `head_masked.rs:770`)
12. `ce_probs_open_ce_grad` (Oracle-6 `ce_probs` + `+m_diff_split`, second read of `m_diff_split`)
13. `ce_probs_open_softmax_div` (`ce_softmax_div` final 0 <-> Oracle-6 `ce_probs`)
14. `ce_denom_open_softmax_div` (`ce_softmax_div` final 1 <-> Oracle-6 `ce_denom`)
15. `final_drms_t1_rf_close` (`final_drms_term1` final 0 <-> Oracle-6 `rowscale_vec_16`)
16. `final_drms_t2_xfinal_close` (`final_drms_term2` final 1 <-> forward Head `x_final` tie)
17. `final_drms_c3_dot_close` (`final_drms_c3_dot` final 1 <-> Oracle-6 `drms_dot_16`)
18. `final_drms_rf_sq_a_close` (`final_drms_rf_sq` final 0 <-> Oracle-6 `rowscale_vec_16`)
19. `final_drms_rf_sq_b_close` (`final_drms_rf_sq` final 1 <-> Oracle-6 `rowscale_vec_16`)

#### Exact Oracle-6 `bwd_scal_region` Allocation & `reads` Counts (`27` Groups = `108` Cells, P2-3)

Every scalar group in Oracle-6 `bwd_scal_region` (`DsFrames::alloc_scalar(reads)`) is explicitly typed as `reads = 2` (split pad) or `reads = 1` (single-consumer home scalar):
- **Split pads (`reads = 2`, `3` groups):**
  1. `m_emb_split`: tied `g_embedding` split (`emb_scatter` #140 `+w` and `head_du` #141 `-w`)
  2. `m_diff_split`: `ce_grad` `diff = p - one_scale * tgt` split (`ce_grad_diff_split` #11 and `ce_probs_open_ce_grad` #12)
  3. `m_term_split`: `final_drms` `grad_x_8 = term1 - inv_d * term2` split (`final_drms_term1` `+w_1` and `final_drms_term2` `-w_2`)
- **Head direct closing home scalars (`reads = 1`, `18` groups):** one each for `HEAD_DIRECT_LIN` items #1..#11 and #13..#19 (item #12 uses `m_diff_split`; item #11 uses `m_diff` (`reads = 1`) + `m_diff_split` (`reads = 2`)).
- **Head internal form-(b) edge home scalars (`reads = 1`, `6` groups):** `drms_dot_16` final 0, `g_final_norm` final 0, and `final_drms_term1` final 1 (consumed by `head_batch_dnorm_final`); `final_drms_term2` final 0 (`c3_dot` -> `final_drms_c3_dot`); `final_drms_c3_dot` final 0 (`rf_sq` -> `final_drms_rf_sq`); `head_batch_dnorm_final` final (`dnorm_final_out` -> `bwd_gain_final`).
- **Total Oracle-6 `bwd_scal_region` groups:** `3 + 18 + 6 = 27` groups (`108` cells out of `539` groups / `2,156` cells reserved -> **`512` groups / `95.0%` free**). All Layer `0..7` receiver home scalars live in Layer `l` Oracle 1 `R_S` (`249` groups/layer: `4` split pads with `reads = 2`, `245` single-consumer home scalars with `reads = 1`).

---

## 3. Memory & Oracle Layout Census (`PeOpts::M1_BWD_CHAIN`, P0-2, P2-5, P2-8, P3-1, P3-3)

### 3.1 Layer Oracle-1 Census (Without `BwdA17Tile`, `PE(1, 256, 8)`)

Removing the 7 `BwdA17Tile` columns (`102,400` cells/layer) reduces Layer Oracle-1 backward additions to **7 columns at `l = 1..7` (`983,296` cells)** and **8 columns at `l = 0` (`1,048,832` cells)**:

| # | `CommitId` Variant (`zkml-reduction/src/fasr_next/cast_exact.rs`) | Tensor / Role (Nano `S=256, d=256, d_ff=1024, H=4, KV=1, d_h=64`) | `log_size` | Cells | Layers |
|---:|---|---|---:|---:|---|
| 1 | `CommitId::BwdGradOut` | `grad_out_l` (`S x d = 256 x 256`) | `16` | `65,536` | `0..7` |
| 2 | `CommitId::BwdGradXMid` | `grad_x_mid_l` (`S x d = 256 x 256`) | `16` | `65,536` | `0..7` |
| 3 | `CommitId::BwdDGate` | `d_gate_l` (`S x d_ff = 256 x 1024`) | `18` | `262,144` | `0..7` |
| 4 | `CommitId::BwdDUp` | `d_up_l` (`S x d_ff = 256 x 1024`) | `18` | `262,144` | `0..7` |
| 5 | `CommitId::BwdAttnQ` | Packed `grad_q_l`, `grad_k_l`, `grad_v_l`, `grad_o_l` (`163,840` active cells inside 1 aligned `2^18` column) | `18` | `262,144` | `0..7` |
| 6 | `CommitId::BwdDSoftmax` | `d_scores_l` causal blocks (`H * 4 * 64 * 64 = 65,536`) | `16` | `65,536` | `0..7` |
| 7 | `CommitId::BwdDrmsScal` | Per-row RMSNorm backward intermediates (`c3_dot`, `rf_sq`, `S = 256`) | `8` | `256` | `0..7` |
| 8 | `CommitId::BwdGradIn` | `grad_x_0` (`S x d = 256 x 256`, consumed by `emb_scatter` at `l = 0` only) | `16` | `65,536` | `0` only |

**Exact Layer Oracle-1 Cell Arithmetic (`PE(1, 256, 8)`):**
- Backward columns at `l = 1..7` (**7 cols**): `65,536 + 65,536 + 262,144 + 262,144 + 262,144 + 65,536 + 256 = 983,296` cells `[D]`.
- Backward columns at `l = 0` (**8 cols**): `983,296 + 65,536 = 1,048,832` cells `[D]`.
- Forward Layer Oracle-1 base (sum of `CastStack`, `B1Blk`, `B1Lmb`, `Code`, `Mr`, `Req`, `ExpBlock`, `Smax` columns from `c2p_map::layer_map` at Nano `S=256, d=256, d_ff=1024, H=4, KV=1`): `37,934,080` cells `[D]` *(to be confirmed against `main_data_end` from the first Nano census run before promotion to `[M]`, closing P2-5)*.
- Combined Layer 0 Oracle-1 data: `37,934,080 + 1,048,832 = 38,982,912` cells `[D]` (worst-case alignment padding `<= 131,072` -> `39,113,984` cells).
- Layer Oracle-1 capacity at `(26, 6)`: `2^26 = 67,108,864` cells; reserved top window (`SLOT_WINDOW = 1 << 20 = 1,048,576`, holding the `524,288`-cell mask slot plus guard); usable `data_end` ceiling = `66,060,288` cells.
- **Free headroom at Layer 0:** `66,060,288 - 38,982,912 = 27,077,376` cells (**`41.0%` free**). **Zero `H1-K3E` parameter change.**

### 3.2 Oracle-6 Census (`PeOpts::M1_BWD_CHAIN`, Dropping Duplicate `O6Slot::Onehot`, P2-8 & P3-1)

Baseline Stage A `PeOpts::M1_BWD` at Nano `(1, 256, 8)` has **119 slots** totaling **`10,617,856` cells** `[M: zkml-reduction/src/fasr_next/c2p_verify/v4.rs:1282, 1360]`:
`x0` (`2^16`) + `rowscale_mult` (`2^19`) + `msc` (`2^18`) + `logit_col_0..4` (`5 * 2^12`) + `logit_limb_mult` (`2^15`) + `rowscale_vec_0..16` (`17 * 2^8`) + `g_embedding` (`2^20`) + `g_mlp` (`24 * 2^18`) + `g_qo` (`16 * 2^16`) + `g_kv` (`16 * 2^14`) + `g_norm` (`16 * 2^8`) + `g_final_norm` (`2^8`) + `tgt` (`2^20`) + `drms_dot_0..16` (`17 * 2^8`) + `ce_denom` (`2^8`) = `119` slots = `10,617,856` cells.

Stage B.2 (`PeOpts::M1_BWD_CHAIN`) adds **11 new `private = true` slots** (dropping duplicate `O6Slot::Onehot` and reusing `tgt`):

| New `O6Slot` Variant | Name(s) | Count | `log_size` (`S=256`) | Cells (`S=256`) | `private` |
|---|---|---:|---:|---:|---|
| `O6Slot::GradX(l)` | `grad_x_1` .. `grad_x_8` | `8` | `16` (`S * d`) | `524,288` | `true` |
| `O6Slot::DLogits` | `dlogits` | `1` | `20` (`S * V`) | `1,048,576` | `true` |
| `O6Slot::NormedFinal` | `normed_final` | `1` | `16` (`S * d`) | `65,536` | `true` |
| `O6Slot::CeProbs` | `ce_probs` | `1` | `20` (`S * V`) | `1,048,576` | `true` |
| **New subtotal** | | **11** | | **`2,686,976`** | **all `true`** |
| **Grand total (`M1_BWD_CHAIN`, `S = 256, L = 8`)** | | **130** | | **`13,304,832`** | |

- **Oracle-6 `(24, 3)` capacity check (`S = 256, L = 8`):**
  - Total cells `2^24 = 16,777,216`; C2' pad budget `2048 << 3 = 16,384`; usable ceiling = `16,760,832` `[M: c2p_verify/v4.rs:142]`.
  - Data cells = **`13,304,832`** (`10,617,856 + 2,686,976`, saving `1,048,576` cells vs v1) `[D]`.
  - **Free headroom:** `16,760,832 - 13,304,832 = 3,456,000` cells (**`20.6%` free**). **Zero `(24, 3)` shape change.**
- **Exact `o6_msc_base` shift (`S = 256, L = 8`):**
  - `boundary_slot_table_opts` packs descending by `log_size` (`mask_slot.rs:1153-1159`). `msc` (`2^18`) sits immediately after all slots with `log_size > 18`: `g_embedding` (`2^20`), `tgt` (`2^20`), `dlogits` (`2^20`), `ce_probs` (`2^20`), and `rowscale_mult` (`2^19`).
  - **`o6_msc_base(M1_BWD_CHAIN, S = 256, L = 8) = 4 * 1,048,576 + 524,288 = 4,718,592`** (`18 * 2^18`, aligned to `log_size = 18`) `[D]` (up from Stage A's `2,621,440` by `+2 * 2^20`).
- **Scaling check (`S = 8,192, L = 8`, future packed rung):**
  - Stage A `M1_BWD` Oracle-6 cells = `45,433,088` `[D]`.
  - New 11 slots at `S = 8,192`: `8 * 2^21` (`grad_x_1..8`) + `2^25` (`dlogits`) + `2^21` (`normed_final`) + `2^25` (`ce_probs`) = `85,983,232` cells (saving `33,554,432` cells by dropping `onehot`).
  - Combined = `131,416,320 <= 2^27 - (2048 << 6) = 134,086,656` -> **fits in `(27, 6)`** with `2,670,336` cells free (saving a full power of 2 vs v1's `(28, 7)`)!

### 3.3 Oracle-6 `msc` Slot Layout Census (`262,144` Cells at `o6_msc_base = 4,718,592`, P1-2 & P3-3)

| Region inside `msc` (`[0, 262,144)`) | Contents (Frozen Canonical Emission Order) | Exact / Upper-Bound Cells |
|---|---|---:|
| `[0, 25,344)` | **Unified 211-instance W-DS schedule (`schedule_ks_m1_exec_dims`, P1-2):** `106` fwd (`804` deg-2 rounds) + `105` bwd (`780` rounds, last raised deg-3, `block_cells(3) == 16` `[M: msc_prove.rs:600-605]`) = `1,584` rounds x `16` cells | `25,344` |
| `[25,344, 25,968)` | Forward Head Port Frame (`NANO_HEAD_ROUNDS = 39` rounds x `16`) `[M: mask_slot.rs:1015]` | `624` |
| `[25,968, 259,276)` (`DsFrames` block region; `233,308` usable) | 1. `DsRun` (`ds_schedule` = `142` D-s units): `23,680` base, `<= 24,224` with worst-case 16-cell align before deg-4 blocks `[D]`<br>2. `AuxBwdRun` `15` `eval_bridge` (`7`W + `8`R, `[2; 15, 3]`): `15 * 256 = 3,840` (zero deg-4 align) `[D]`<br>3. `AuxBwdRun` `34` `gain_mul` (`17` fwd + `17` bwd, `[3; 7, 4]`): **`<= 5,440`** (`34 * 160` incl. 16-cell align before every 32-cell deg-4 block, closing P3-3) `[D]`<br>4. `AuxBwdRun` `7` Head non-D-s masked units: `1,376` base, `<= 1,456` with worst-case align `[D]` | `<= 34,960` (`198,348` / `85.0%` free!) |
| `[259,276, 259,988)` | Forward Head Scalars (`178` groups x `4`) `[M: mask_slot.rs:1016-1017]` | `712` |
| `[259,988, 262,144)` | `bwd_scal_region` (`NANO_BWD_SCAL_GROUPS = 539` groups reserved = `2,156` cells; `27` groups = `108` cells allocated, `512` groups / `95.0%` free) `[M: mask_slot.rs:1018]` | `2,156` reserved (`108` used) |
| **Total `msc` slot** | **Reserved + worst-case allocated = `63,796` cells (`61,748` actually allocated)** | **`63,796 / 262,144` (`75.7%` free)** |

---

## 4. Forward Statement & KAT Impact Audit (Closing P1-2 & P2-7)

Under `PeOpts::FWD` (1B and Nano M1-fwd), **nothing changes**: `schedule_ks_dims(d, false)`, `verify_instance_pt`, `msc_slot_base(..., None)`, and forward `gain_mul` (absent) are untouched, so zero 1B or M1-fwd KATs break.

Under `PeOpts::M1_BWD_CHAIN` (`PeOpts { bwd: true, gains: true, chain: true }`), two changes affect the backward-enabled statement and transcript relative to Stage A `PeOpts::M1_BWD`:
1. **Unfolded forward `gain_mul` (`17` units in `AuxBwdRun`):** Forward RMSNorm outputs are multiplied by committed Oracle-5 gain vectors `gamma_0..16`, changing the forward transcript under `M1_BWD_CHAIN` (while `PeOpts::FWD` remains folded and untouched).
2. **Interleaved 211-instance W-DS order & `o6_msc_base = 4,718,592`:** Because `PeOpts::M1_BWD_CHAIN` adds 11 Oracle-6 slots (`+2 * 2^20` before `msc`) and uses `schedule_ks_m1_exec_dims`, the following Stage A tests that pin `2_621_440` or sequential W-DS instance IDs either stay pinned on Stage A `PeOpts::M1_BWD` (during Phase 0) and gain parallel `M1_BWD_CHAIN` assertions (`4_718_592` and interleaved `inst_id`), or update when Stage A `M1_BWD` is retired:
   - `zkml-reduction/src/tv/m1_bwd_section.rs:348, 503, 506` (`2_621_440`)
   - `zkml-reduction/src/skel/v4v/bwd.rs:1447, 1480, 1503, 1805` (`HeadGeo::nano(2_621_440, true)`)
   - `zkml-reduction/src/skel/mask_slot.rs:1246` (`2_621_440`)
   - `zkml-reduction/src/fasr_next/c2p/msc.rs:256-257` (`msc_slot_base(256, l, Some(_))`)
   - `zkml-reduction/src/skel/v4drv.rs:451-455` (`schedule_ks_dims` count checks)
   - `zkml-reduction/src/skel/v4v/msc_ds_tests.rs` (add `verify_instance_raised` & interleaved order tests alongside existing `verify_instance_pt` tests)

---

## 5. Wire Format (`M1BwdWireV2`) & Out-of-Process Verifier Contract

### 5.1 Wire Format (`zkml-reduction/src/tv/m1_wire.rs` & `m1_bwd_section.rs`)

- Bump wire magic/version to `M1_BWD_WIRE_V2` (`version = 2`), appended after the `O_end` wire inside format-8 `parse_f6_ex` (`zkml-reduction/src/skel/v4v.rs:650`).
- **Contents of `M1BwdSectionV2` (zero clear `amax` / zero `WireA17Row`):**
  1. Header: `version = 2`, `shape = (1, 256, L)`, `gains: bool`, `loss_mask: LossMask` (`Full` or `Public`; `Private` refused with `NAME_MASK_PRIVATE`), `ce_scale_claim: CeScaleClaim`, `bwd_stmt_digest: [u8; 32]`.
  2. `ds_units: Vec<MaskedUnitWire>` (`142` units in `ds_schedule` order; `125` in C3).
  3. `a_scat: E` (masked tied-embedding scatter leg, absorbed at `SC_FINALS` before `emb_scatter`).
  4. `aux_units: Vec<MaskedUnitWire>` (`56` units in frozen `AuxBwdRun` emission order: `7` Head aux + `34` `gain_mul` + `15` `eval_bridge`; `22` in C3).
  5. `head_direct_finals: Vec<E>` (`19` Head direct masked opening values / split scalars `a_p`, `a_t1`, etc.; `16` in C3).
  6. `wds_bwd_raised_finals: Vec<E>` (`105` masked activation finals `A = c + kappa * m`, ordered by `schedule_ks_m1_exec_dims` where `is_bwd == true`).
  7. `layer_bwd_ports: Vec<LayerBwdPortWire>` (`L` layers in reverse order `l = L-1 .. 0`, each carrying its `103` non-wgrad `BWD_PORT_LIST` masked units, form-(b) edge witnesses, and layer closing bindings).
- **Zero-waiver verifier (`zkml_verify_file`):**
  - `zkml-reduction/src/bin/zkml_verify_file.rs` enforces `Receivers::Checked` unconditionally on `full,c2p,bwd` proofs (no `--waive-receivers` flag exists on `zkml_verify_file`).
  - Pins `--expect <model.zkexp>` and `--expect-bwd-statement <64 hex>` (refuses mismatch by name).
  - Prints explicit per-family zero-waiver counts on pass:
    `TV_M1_BWD PASS ds_finals=282/282 wds_bwd_finals=105/105 bridge_finals=15/15 gain_finals=34/34 head_aux_finals=12/12 layer_port_finals=1536/1536 o6_scals=27/27 oend_counts=(0,4,430) waivers=0 open_conditions=5`

---

## 6. Two-Phase Execution Plan & 100%-Disjoint File Ownership (Closing P1-6)

Stage B.2 executes in **two strictly ordered phases** so shared types, enums, layouts, and verifier traits freeze once before the 3 parallel prover/test lanes touch a line of code.

### 6.1 Phase 0: Freeze 9 Shared Contracts in `zkml-reduction` + `Cargo.toml` (Lane B2-1, Serial Gate First)

Before Phase 1 starts, **Lane B2-1** lands and passes `cargo test -p zkml-reduction --features field_k3,stmt_dev,test-support` on these **9 frozen contracts**:

1. **Contract 1 (`c2p_verify/v4.rs`, `c2p/oend.rs`, `c2p/msc.rs`, `mask_slot.rs`):** `PeOpts::M1_BWD_CHAIN` (+ `M1_BWD_CHAIN_C3`), 11 new `O6Slot` variants (`GradX(1..8)`, `DLogits`, `NormedFinal`, `CeProbs`; NO `Onehot`), explicit `private: bool` on every `BoundarySlot` / `o6_groups` entry (P0-1), and `o6_msc_base = 4_718_592` (`13,304,832` cells, `130` slots).
2. **Contract 2 (`mask_slot.rs`):** `BwdSpaceKind` + `bwd_space(...)` disjoint space IDs (`1024..=1279`, `1536..=1791`, `2048..=2053`), compile-time disjointness test, runtime PRF mask-audit hook (P0-3), and `BWD_RB_BASE` / `BWD_RS_BASE_GROUP` helpers + bounds tests (P0-4).
3. **Contract 3 (`fasr_next/cast_exact.rs`, `skel/full.rs`):** 8 new `CommitId` variants (`BwdGradOut`, `BwdGradXMid`, `BwdDGate`, `BwdDUp`, `BwdAttnQ`, `BwdDSoftmax`, `BwdDrmsScal`, `BwdGradIn` at `l = 0`; NO `BwdA17Tile`) wired into `is_main` (`true` for all 8) and `c2p_map::layer_map`.
4. **Contract 4 (`skel/msc_prove.rs`):** Frozen 211-instance `WdsExecEntry` + `schedule_ks_m1_exec_dims` (P1-2), keeping `schedule_ks_dims(..., false)` untouched.
5. **Contract 5 (`fasr_next/msc.rs`, `skel/v4v/msc_ds.rs`):** Sibling `verify_instance_raised` (degree-3 raised round, masked final `A`, P1-3) + `WdsBwdLedger` (`105` take-once finals) wired into `msc_ds::begin_opts` under `M1_BWD_CHAIN`.
6. **Contract 6 (`skel/v4v/bwd.rs`, `bwd_head.rs`, `v4drv.rs`, `v4v.rs`):** `AuxBwdRun` + `AuxLedger` (`15` `eval_bridge` + `34` `gain_mul` + `7` Head aux, sharing `DsRun`'s `DsFrames`, P1-4), `HEAD_DIRECT_LIN` (`19` closings), `check_bwd_count` `(0, 4, 430)` / `(0, 4, 376)`, and slot-table-driven `check_no_clear_grad` (P0-1).
7. **Contract 7 (`skel/v4v/bwd_layer.rs` NEW):** Per-layer backward port verifier (`103` non-wgrad units from `BWD_PORT_LIST` per layer, `BWD_RB_BASE` / `BWD_RS_BASE_GROUP` cursors, `final_partition`, Layer `R_B`/`R_S` `CopyTie`, and `take` calls into `DsLedger`, `WdsBwdLedger`, and `AuxLedger`).
8. **Contract 8 (`tv/m1_bwd_section.rs`, `tv/m1_wire.rs`):** `M1BwdSectionV2` wire codec (zero `WireA17Row`, zero `amax` words, P0-2), `BwdMutant` enum (test-support only, covering all 12 forgery rows), and zero-waiver verifier entrypoint.
9. **Contract 9 (`zkml-reduction/src/bin/{zkml_verify_file,tv_m1_verify}.rs`, `zkml-reduction/Cargo.toml`, root `Cargo.toml`):** Out-of-process `zkml_verify_file` wired to zero-waiver `M1BwdSectionV2` + acceptance summary line; mutant test binary registered under `test-support` only.

### 6.2 Phase 1: Three Strictly Disjoint Parallel Lanes (`B2-2`, `B2-3`, `B2-4`)

Once Phase 0 freezes and passes all `zkml-reduction` unit tests, **Lanes B2-2, B2-3, and B2-4** execute in parallel with **zero overlapping files**:

| Lane | Role & Deliverables | Owned Files (100% Disjoint: Every Touched File Assigned) |
|---|---|---|
| **B2-1** *(Phase 0, then verifier fixes only)* | 9 frozen shared contracts in `zkml-reduction`, verifier core, wire v2, `zkml_verify_file`, `Cargo.toml` manifests | `zkml-reduction/src/fasr_next/cast_exact.rs`<br>`zkml-reduction/src/fasr_next/msc.rs`<br>`zkml-reduction/src/fasr_next/c2p_verify/v4.rs`<br>`zkml-reduction/src/fasr_next/c2p/oend.rs`<br>`zkml-reduction/src/fasr_next/c2p/msc.rs`<br>`zkml-reduction/src/skel/mask_slot.rs`<br>`zkml-reduction/src/skel/msc_prove.rs`<br>`zkml-reduction/src/skel/full.rs`<br>`zkml-reduction/src/skel/v4drv.rs`<br>`zkml-reduction/src/skel/v4v.rs`<br>`zkml-reduction/src/skel/v4v/bwd.rs`<br>`zkml-reduction/src/skel/v4v/bwd_head.rs`<br>`zkml-reduction/src/skel/v4v/bwd_layer.rs` *(NEW)*<br>`zkml-reduction/src/skel/v4v/msc_ds.rs`<br>`zkml-reduction/src/tv/m1_bwd_section.rs`<br>`zkml-reduction/src/tv/m1_wire.rs`<br>`zkml-reduction/src/bin/zkml_verify_file.rs`<br>`zkml-reduction/src/bin/tv_m1_verify.rs`<br>`zkml-reduction/Cargo.toml`<br>`Cargo.toml` |
| **B2-2** *(Phase 1, GPU Layer + MSC Prover)* | Layer Oracle-1 backward columns (`7`/`8` cols), Layer `R_B`/`R_S` scatter at `BWD_RB_BASE`/`BWD_RS_BASE_GROUP`, `bwd_space(LayerBlocks/LayerScalars)`, unified 211-instance W-DS routing + degree-3 raised backward W-DS prover (`reduce.rs`, `msc_route.rs`), MLP + Attn backward port emission (keeping existing `attn_masked.rs:417-462` `g_wo[h]`/`g_wq[h]` loop intact per P1-1!) | `src/skel/full.rs`<br>`src/skel/msc_route.rs`<br>`src/resident/reduce.rs`<br>`src/resident/reduce/bwd_masked.rs`<br>`src/resident/bwd/mlp_masked.rs`<br>`src/resident/bwd/attn_masked.rs` |
| **B2-3** *(Phase 1, GPU Head + O_end + Prover Bins + Prover-Side A17)* | `EndLayout` `M1_BWD_CHAIN` (`130` slots, `o6_msc_base = 4_718_592`), `AuxBwdRun` prover (`15` `eval_bridge` + `34` `gain_mul` + `7` Head aux) + `19` Head direct closings (no `O6Slot::Onehot`, `final_drms_term2` closes `grad_x_8`), `bwd_space(Head/Bridge/Gain/DsBlocks/DsScalars)` in `bwd_engine.rs` & `tv_m1_prove.rs` (retiring spaces `2..5` and `0x7476_xxxx`), `zkml_prove_to_file --m1-bwd`, `zkml_expect_from_model` + `expect_v14.rs` + `v4_end_gate.rs` `M1_BWD_CHAIN` pins, standalone prover-side `scale_a17_gpu.rs` wrapper (not on wire) | `src/skel/v4.rs`<br>`src/expect_v14.rs`<br>`src/resident/bwd/head_masked.rs`<br>`src/resident/bwd/embed_masked.rs`<br>`src/resident/bwd/gain_masked.rs`<br>`src/tv/bwd_engine.rs`<br>`src/tv/scale_a17_gpu.rs` *(NEW, prover-side only)*<br>`src/tv/mod.rs`<br>`src/bin/zkml_prove_to_file.rs`<br>`src/bin/zkml_expect_from_model.rs`<br>`src/bin/tv_m1_prove.rs`<br>`src/bin/v4_end_gate.rs` |
| **B2-4** *(Phase 1, Integration, OOP & Forgery Tests ONLY)* | Out-of-process `zkml_prove_to_file --m1-bwd` -> `zkml_verify_file` harness (`verified_and_tamper_refused`), 1-instance raised-WDS KAT, PRF mask-reuse audit + space-2 positive control, full 12-row forgery matrix + paired mutant kills (including P0-1 new-slot clear-grad controls & P1-5 dropped W-DS / `eval_bridge` receiver controls) | `tests/tv_m1_oop.rs` *(NEW)*<br>`tests/tv_m1_forgery.rs` |

*Disjointness verification:* Every file appears in **exactly one** lane. All 13 previously unowned files flagged in red-team P1-6 (`c2p_verify/v4.rs`, `c2p/oend.rs`, `c2p/msc.rs`, `fasr_next/msc.rs`, `skel/full.rs`, `skel/v4drv.rs`, `skel/v4v.rs`, `skel/v4v/msc_ds.rs`, `src/skel/v4.rs`, `src/skel/msc_route.rs`, `src/resident/reduce.rs`, `src/bin/zkml_prove_to_file.rs`, `src/bin/zkml_expect_from_model.rs`) plus `cast_exact.rs`, `expect_v14.rs`, `v4_end_gate.rs`, and both `Cargo.toml` files are explicitly owned.

---

## 7. Forgery Matrix, Paired Mutants, and Acceptance Gates

### 7.1 Composed Forgery Suite (`tests/tv_m1_forgery.rs` & `tests/tv_m1_oop.rs`)

Every forgery MUST be tested on the **composed step verifier** (`zkml_verify_file` out-of-process or composed `V4Verifier`), with a paired mutant that accepts the exact forgery the honest verifier refuses (`AGENTS.md` L-094, L-102). Row 5 from v1 (`F-scale / A17` clear wire) is removed per P0-2 and replaced by the new P0-1, P0-3, P1-3, and P1-5 controls:

| Row | Forgery Class | Tamper Applied to Honest Proof / Transcript | Honest Verifier Refusal | Paired Mutant (MUST Accept) |
|---:|---|---|---|---|
| 1 | `F-val (a)` | Flip 1 field element in a D-s unit round polynomial (`g_down_0`) | `Site::DsRound` / sum-check failure | `BwdMutant::SkipDsRoundCheck` |
| 2 | `F-val (b)` | Corrupt masked final handed from `DsRun` (`g_down_0`) to Layer 0 receiver | `Site::DsUnbound` / Layer closing mismatch | `BwdMutant::SkipDsBind` |
| 3 | `F-scale (CE)` | Forge `CeScaleClaim` (`1/N` mantissa or modular-inverse wrap) | `NAME_CE_SCALE` | `HeadMutant::scale_from_proof()` |
| 4 | `F-mask (3 arms)` | Shift `tgt` via `Identity`, `Cyclic`, or `By2` instead of `Next`, or turn on row `S - 1` | `NAME_TGT_SHIFT` / `tgt_shift` closing | `HeadMutant::shift(Identity/Cyclic/By2)` |
| 5 | `F-wds-raise` *(NEW, P1-3)* | Drop degree-3 raise on 1 backward W-DS unit (`down_t` at `l = 0`) or send clear `c` | `verify_instance_raised` refusal | `BwdMutant::AllowClearWdsBwd` |
| 6 | `F-tied-split` | Corrupt `m_emb_split` or break `emb_scatter + head_du == g_embedding` | `NAME_DS_TIE` / `O_end` C2' | `BwdMutant::SkipCopyTie` |
| 7 | `F-count` | Drop or duplicate 1 `O_end` `LinClaim` (e.g. drop 1 `gain_mul` or `HEAD_DIRECT_LIN`) | `NAME_BWD_COUNT` (`got != (0,4,430)`) | `BwdMutant::SkipBwdCount` |
| 8 | `F-order (F-11)` | Draw `rho` for `drms_dot_16` or `g_down_0` before `root6` or after layer closes | `NAME_DS_ORDER` / `NAME_DS_ROOT6` | `BwdMutant::SkipDsOrder` |
| 9a | `F-priv (grad)` | Inject clear single claim on `g_down_0` (`private = true`) | `NAME_GRAD_CLEAR` | `BwdMutant::SkipClearGradCheck` |
| 9b | `F-priv (grad_x)` *(NEW, P0-1)* | Inject clear single claim on new bridge slot `grad_x_4` (`private = true`) | `NAME_GRAD_CLEAR` | `BwdMutant::SkipClearGradCheck` |
| 9c | `F-priv (head)` *(NEW, P0-1)* | Inject clear single claim on new slots `ce_probs`, `dlogits`, `normed_final`, and `tgt` | `NAME_GRAD_CLEAR` | `BwdMutant::SkipClearGradCheck` |
| 10a | `F-drop-wds-recv` *(NEW, P1-5)* | Omit Layer-0 receiver `take` of 1 backward W-DS raised final (`down_t`) | `WdsBwdLedger` `left == 1` refusal | `BwdMutant::SkipWdsBwdFinish` |
| 10b | `F-drop-bridge-recv` *(NEW, P1-5)* | Omit Layer-3 receiver `take` of 1 `eval_bridge` final (`eval_bridge_read_3` or `write_3`) | `AuxLedger` `left == 1` refusal | `BwdMutant::SkipAuxFinish` |
| 11 | `F-mask-reuse` *(NEW, P0-3)* | Positive control: draw 1 backward mask at `space = 2, inst = 0` | `NAME_MASK_REUSE` (runtime PRF audit) | `AuditMutant::DisableSpaceAudit` |
| 12 | `F-stmt-pin` | Flip 1 bit of `--expect-bwd-statement` or tamper 1 byte of `.zkp` out-of-process | `zkml_verify_file` non-zero exit | *(tamper gate: honest proof passes, 1-byte flip fails)* |

### 7.2 Mandatory Acceptance Gates (Run on `sm_90` Box Only; Never `cargo`/`nvcc` on Mac)

Stage B.2 is **DONE** only when every gate below passes with a nonzero checked count and green positive control:

1. **Phase 0 unit & layout gate (`zkml-reduction`):**
   - `cargo test -p zkml-reduction --features field_k3,stmt_dev,test-support` passes 100%, including:
     - `all_non_fwd_o6_slots_are_private` (130 slots checked, P0-1)
     - `bwd_space_disjoint_from_all_fwd_spaces` (P0-3)
     - `layer_bwd_rb_rs_non_overlapping` (P0-4)
     - `schedule_ks_m1_exec_dims` exact 211 entries / 1,584 rounds (P1-2)
     - `verify_instance_raised` 1-instance KAT + drop-raise mutant (P1-3)
     - `scale_a17_ref` 8/8 `A17Mutant` kills (prover-side exactness, P0-2)
     - `PeOpts::FWD` 1B and Nano M1-fwd regressions unchanged (P2-7)
2. **GPU twin & sanitizer gate (`sm_90`):**
   - `scale_a17.cu` byte-equal to `scale_a17_ref.rs` on all K1-7 vectors; raised W-DS GPU twin byte-equal to CPU reference on 1-instance KAT.
   - `compute-sanitizer --tool memcheck` and `--tool racecheck` clean (0 errors) on every new/modified kernel.
   - Zero D2H reads of private weights, activations, gradients, or masks during proving (`SASS` taint 0/0).
3. **Out-of-process composed proof gate (`PE(1, 256, 8)`):**
   - `zkml_prove_to_file --m1-bwd` emits one `.zkp` proof file and prints exact `main_data_end` census (promoting `[D]` `37,934,080` to `[M]`!).
   - `zkml_verify_file <proof.zkp> --expect <model.zkexp> --expect-bwd-statement <hex>` (separate process, release build without `test-support`) exits `0` with:
     `TV_M1_BWD PASS ds_finals=282/282 wds_bwd_finals=105/105 bridge_finals=15/15 gain_finals=34/34 head_aux_finals=12/12 layer_port_finals=1536/1536 o6_scals=27/27 oend_counts=(0,4,430) waivers=0 open_conditions=5`
   - Tampering any byte of `<proof.zkp>` exits `1` (`verified_and_tamper_refused`).
4. **Forgery & mask-audit gate:**
   - All 15 rows of Section 7.1 (`1..12` including `9a/9b/9c`, `10a/10b`) pass: every forgery refused on the honest composed verifier, every paired mutant accepts its target forgery, honest control passes, and `prf_mask_audit_zero_reuse` records nonzero draws across both `fasr.sc.mask.v1` and `fasr.zf.scal.v1` with 0 duplicates and fails on the space-2 positive control.
5. **TCB / symbol gate:**
   - `nm` / symbol check confirms `zkml_verify_file` links zero prover symbols (`zkml-proto`, `GpuPipeline`, `DeviceResident`, `cuda*`, `scale_a17_gpu`).

---

## 8. Cross-Model Red-Team Closure Ledger (All 22 Findings Verified)

| Red-Team ID | Finding Summary | Resolution in Spec v2 | Section |
|---|---|---|---|
| **P0-1** | `is_bwd_slot` missed 11 new Oracle-6 bridge slots | `private: bool` flag on every `BoundarySlot`/`o6_groups` entry + unit test + forgery rows `9b`/`9c` | §2.1, §3.2, §7.1 |
| **P0-2** | `WireA17Row` leaked private `amax` in clear on wire | Removed `WireA17Row`/`BwdA17Tile`/clear `amax` from wire/verifier/claims; kept prover-side `scale_a17` twin + separate masked study (`D12`) | §0, §2.2, §3.1, §5.1 |
| **P0-3** | Stage A `tv_m1_prove.rs` reused spaces `2..5` (`layer_space(1..4)`) | Single `bwd_space(BwdSpaceKind)` (`1024..=1279`, `1536..=1791`, `2048..=2053`), retire `2..5` & `0x7476_xxxx`, compile + runtime PRF audit + space-2 positive control | §2.3, §7.1 |
| **P0-4** | Layer `R_B` cursor started at `0`, `R_S` at `1<<18` (inside `R_B`) | Exact `BWD_RB_BASE = round_up_32(FWD_RB_END) = 12,672` and `BWD_RS_BASE_GROUP = 60` (`393,456` inside `R_S`), with `plan_slot` assertions | §2.4 |
| **P1-1** | Wrong `wo/wq` loop split in B2-2; Table 1.3 indices off | Dropped bogus loop split (`attn_masked.rs:417-462` already matches `bwd.rs:298-301`); fixed Table 1.3 to `10 + 2h` / `11 + 2h` + `17*(7 - l)` | §1.3, §6.2 |
| **P1-2** | Two separate W-DS lists conflicted with P4 interleaved order | Single frozen 211-instance `schedule_ks_m1_exec_dims` shared by `msc_route.rs` and `msc_ds.rs`; one `[0, 25,344)` W-DS region | §2.5, §3.3, §4 |
| **P1-3** | `verify_instance_pt` is deg-2 clear-`c` only; core MSC files unowned | Kept `verify_instance_pt` untouched; added sibling `verify_instance_raised` + 1-instance KAT + assigned `msc.rs`/`msc_ds.rs`/`msc_route.rs`/`reduce.rs` | §2.5, §6.2, §7.1 |
| **P1-4** | `eval_bridge`/`gain_mul` had no run/ledger on `DsFrames` | Added `AuxBwdRun` + `AuxLedger` sharing `DsRun`'s `DsFrames` cursor; kept frozen 142-unit `ds_schedule` untouched | §2.6, §3.3 |
| **P1-5** | "Zero waivers" only checked 282 D-s finals | Full Receiver Census across all 448 ledgered finals (`282` D-s + `105` bwd W-DS + `15` bridge + `34` `gain_mul` + `12` head aux) + `1,536` layer port finals + forgery rows `10a`/`10b` | §2.6, §5.1, §7.1 |
| **P1-6** | 13+ files unowned; no Phase 0 freeze | Phase 0 (9 frozen contracts in `zkml-reduction` + `Cargo.toml`) -> Phase 1 (3 disjoint lanes); every touched file assigned once | §6.1, §6.2 |
| **P2-1** | `check_bwd_count` omitted `(o5_single, o6_single)` tuple | Exact tuple `(0, 4, 430)` (`gains=true`) / `(0, 4, 376)` (`gains=false`) | §2.7 |
| **P2-2** | `HEAD_BWD_OEND_LIN` not itemized | All 56 `AuxBwdRun` + 19 `HEAD_DIRECT_LIN` claims itemized by name | §2.6, §2.7 |
| **P2-3** | `bwd_scal_region` omitted `reads = 1` vs `2` split counts | Exact `3` split pads (`reads=2`) + `24` single-read groups (`reads=1`) = `27` O6 groups + `249` Layer `R_S` groups | §2.7 |
| **P2-4** | Head `grad_x_8` closing ambiguous in `16 = 2L` | Explicitly closed by `final_drms_term2` (`1`) + `7` write `eval_bridge` + `8` read `eval_bridge` = `16 = 2L` (zero cross-oracle `LinClaim`s) | §1.2, §2.6 |
| **P2-5** | Forward Oracle-1 `37,934,080` labeled `[M+D]` | Relabeled `[D]` with formula, pending `[M]` promotion from Nano `main_data_end` census | §3.1, §7.2 |
| **P2-6** | Forward Layer `R_B` cited `~7,000` cells instead of `396 * 32` | Fixed to exact `396` rounds x `32` = `12,672` cells `[D]` from `port_layer_list_for(4,1)` | §2.4 |
| **P2-7** | Forward `gain_mul` transcript/KAT impact unstated | Explicitly documented under `PeOpts::M1_BWD_CHAIN` while `PeOpts::FWD` stays unchanged; listed affected tests | §4 |
| **P2-8** | Duplicate `O6Slot::Onehot` wasted `2^20` cells | Dropped `O6Slot::Onehot`; reused `tgt` + `O(S)` public `token_ids` MLE -> `13,304,832` cells (`130` slots), `o6_msc_base = 4,718,592` | §1.2, §3.2 |
| **P2-9** | Claim words omitted `AGENTS.md` `"conditions open (N)"` | Adopted exact `"closed weights, masked, conditions open (5)"` and enumerated all 5 conditions | §0, §5.1 |
| **P3-1** | Stage A Oracle-6 baseline slot count said 99 instead of 119 | Fixed to `119` baseline + `11` new = `130` slots (`10,617,856 + 2,686,976 = 13,304,832` cells) | §3.2 |
| **P3-2** | `block_cells(3) == 16` cited `msc_prove.rs:212` | Fixed citation to `zkml-reduction/src/skel/msc_prove.rs:600-605` | §2.5, §3.3 |
| **P3-3** | `gain_mul` bound `<= 4,912` ignored 16-cell deg-4 alignment | Fixed upper bound to `<= 5,440` cells (`34 * 160`) | §3.3 |
