> Historical design record (30 Nov 2026; Stage C.2 one-chunk optimizer kill-test design record). The built code in `../../prover/` uses design `0xF9`/`0xB9` (single `MR14`, declared weight fractions, `BR14 (25, 3)`). References to `sprint_tree/` map to `prover/`, and `PLAN` / `D*` tags are internal sprint references.

---
id: tv-stage-c2-kc2-design
title: "Stage C.2 K-C2: 1-chunk kill test design (lean record, degree-5 masked zero-check, masked LogUp-GKR, gate)"
author: "Deepak Buddha"
updated: 2026-11-30
type: design
status: "draft: every design choice is a proposal for Deepak's review; no code written, no box used"
inputs: "TV_STAGE_C_GEMINI_REDTEAM.md (the 7 P0s), TV_STAGE_C_ADAMW_COMPOSITION_SPEC.md, the code lines cited below"
---

# Stage C.2 K-C2 design

Evidence labels: [M] a line in this tree (path:line, paths relative to `sprint_tree/`), [D] arithmetic from [M] inputs, [E] a design choice or an estimate that a run or a proof must still confirm, [C] a claim from the red-team document that this file did not re-derive. No number here is a measurement of a run: K-C2 (section 6) makes the first ones.

## 0. Bottom line

1. **Masked FT exists in pieces, not as a route.** The device blinding parts are in the tree and pass KAT tests: `k_ftbl_scatter` (R-C blinds c, d) [M `cuda/c2p/c2p_msc.cuh:78`], `k_ftsc_scatter` (R-F child scalars) [M `cuda/c2p/c2p_ftsc.cuh:13`], the masked ragged top levels A and B [M `cuda/e1ft/ft_ragged.cu:1-15, 52, 95`], the masked un-stack check [M `zkml-reduction/src/resident/reduce/masked_arm/unstack.rs`] and the generic masked sum-check arm [M `zkml-reduction/src/resident/reduce/masked_arm.rs`]. No production route calls them: only a test registers `SlotUnit::Ftbl` [M `src/c2p_gpu.rs:2117`], and only `src/gpu1to1/tests/e1_ft_rag.rs` calls the ragged kernels. The deep FT layers in `e1_ft.cu` have no mask path, `ft.rs` and `ft_stack.rs` verify clear values, and no CPU verifier arm for levels A and B is in the tree. The forward 0xF5 build still sends range lookups in clear (parts 9 RangeTie and 11 RangeMult on `CLEAR_AT_C1B`) [M `zkml-reduction/src/resident/reduce/masked_port/c1b.rs:102-114`, `zkml-reduction/src/logup_ftree_verify.rs:334-341`].
2. **Lean record: 486 cells and 232 lookups per param** for the 22 per-param operations (3 state unpacks, castin, square, tree add, the 15 AdamW operations, the A11 recast), plus a 4-cell, 2-lookup reserve for the A17 per-tensor scale proof: **490 cells, 234 lookups** [D, section 3.6]. The budget is 510 cells (column 510 is the mask slot, column 511 holds the pads) [D] and 350 lookups.
3. **Chunks: 17 × (28,6) of 2^19 params.** 16 chunks need 540,944 params per chunk, more than 2^19. A split hypercube (2^19 + 2^15 rows) fits only at 480 cells or fewer, with zero cells of margin, so it fails at 490 [D, section 3.1].
4. **Shared RG table:** 1 table of 2^25 entries per step, 1 multiplicity column in O_tail, 1 masked table-side FT, and 1 squeeze of (γ, μ, β) after all chunk roots and the O_tail root [E]. Against per-chunk tables this removes 16 × 2^25 = 536,870,912 committed cells and 16 table-side FTs per step [D].
5. **Degree-5 masked zero-check:** Form (b), with only the last variable (round 18) raised. That round has degree 5, which `block_shape(5)` puts in a 32-cell block [M `masked_arm/block.rs`]. The GPU computes it from 1 folded pair, so it is cheap. The CPU arm is `verify_masked_unit` plus `round_block` plus a generated constraint evaluator (section 4).
6. **Wire [D]:** C2' for 17 chunks under `c2p::defer` with n_g = 17 is about 7.54 MB. With the zero-check and FT data the optimizer proof is about 8.3 MB per step. Without defer the C2' part alone is 16.2 MB.
7. **K-C2** (`tv_kc2_gate`, section 6) uses a stand-in end oracle (O_kc2), so it does not wait for Stage C.1. It needs a box and Deepak's word.
8. **Spec conflict:** decision C-D2 says "a binary tree per tensor plus a 74-leaf tree" [M `TV_STAGE_C_ADAMW_COMPOSITION_SPEC.md:124, 367`]. The engine kernel and the reference compute 1 perfect binary tree over 2^24 leaves [M `cuda/tv/fp32_rne.cu:871-879`, `zkml-reduction/src/tv/fp32_rne_ref.rs:429-435`]. The two orders give different FP32 sums. Decision D-KC2-2.

## 1. Scope and reads

Read in full or at the cited lines: the red-team document; `zkml-reduction/src/tv/fp32_rne_ref.rs`; `cuda/tv/fp32_rne.cu`; `zkml-reduction/src/fasr_next/ft.rs`, `ft_stack.rs`; `cuda/e1ft/e1_ft.cu` (mode flags, tags), `cuda/e1ft/ft_ragged.cu`; `zkml-reduction/src/fasr_next/c2p_verify/verify.rs`, `v4.rs`; `src/c2p_gpu.rs`, `src/c2p_gpu_ft.rs`; `cuda/c2p/c2p_driver.cuh`, `c2p_msc.cuh`, `c2p_ftsc.cuh`, `c2p_api.cu`; `zkml-reduction/src/fasr_next/c2p/defer.rs`, `pcs.rs`; `zkml-reduction/src/skel/mask_slot.rs`, `msc_prove.rs`, `v4v.rs`; `src/skel/msc_route.rs`, `v4.rs`; `zkml-reduction/src/resident/reduce/masked_arm*.rs`, `masked_port.rs`; `zkml-reduction/src/fasr_next/msc.rs`, `range.rs`; `cuda/gl2_sumcheck.cu`; `zkml-verifier/src/statement_v14.rs`; `FLAGS.md:401`.

Out of scope here: the forward and backward proofs, the composed ZK theorem, and Stage C.1 itself (section 6.6 only lists its diffs).

## 2. The masked FT check

| Piece | Where [M] | What it does | Tested by [M] | In a production route? |
|---|---|---|---|---|
| R-C blind scatter | `cuda/c2p/c2p_msc.cuh:78` `k_ftbl_scatter`; API `cuda/c2p/c2p_api.cu:260`; Rust `src/c2p_gpu.rs:656` | Writes the c_u (w = 0) and d_u (w = 1) blinds of a stack's 2^k units in R-C | `src/c2p_gpu.rs:1879-1908` (device equals `mask_slot::ftbl_value`, 2 refusals) | Only via `SlotUnit::Ftbl` [M `src/skel/msc_route.rs:1595-1597`], which only a test registers [M `src/c2p_gpu.rs:2117`] |
| R-F child scalars | `cuda/c2p/c2p_ftsc.cuh:13` `k_ftsc_scatter`; API `cuda/c2p/c2p_api.cu:320`; Rust `src/c2p_gpu_ft.rs:29` | Writes 4 groups (3 on ragged levels) of 4 cells per FT level | `src/c2p_gpu_ft.rs` tests (label KATs, refusals at :124) | No (no `SlotUnit` kind exists for it) |
| Ragged levels A and B | `cuda/e1ft/ft_ragged.cu:52` `k_rag_init`, `:95` `k_rag_level`, externs from `:172`; included by `cuda/e1ft/e1_ft.cu:1176` | Form (a) rounds over the 2^k unit roots with c, d blinds; masked last round with 5 nodes (`:126-148`); masked children | `src/gpu1to1/tests/e1_ft_rag.rs` against the external separate-author KAT files | No |
| Masked sum-check arm (CPU) | `zkml-reduction/src/resident/reduce/masked_arm.rs` `verify_masked_unit` | Form (b) rounds of any degree ≤ 7, raised rounds, κ ≠ 0, distinct t per group | Unit tests in the module | Used by the masked port, not by FT |
| Closing terms of degree 4 to 7 | `masked_arm/block.rs` `block_shape`, `block_terms` | 32-cell mask blocks | Unit tests | Yes, for the masked port |
| Masked un-stack (CPU) | `masked_arm/unstack.rs` `check_unstack` | Un-stack linear claims with 2 mask terms | Unit tests | No |
| Slot plan | `zkml-reduction/src/skel/mask_slot.rs` (`plan_slot`, `ftbl_frames`, `ftbl_value`, `FtBindOrder`) | Region layout R-B, R-S, R-F, R-C; main root before the first ragged coin | Unit tests | Plan only |
| Deep FT layers | `cuda/e1ft/e1_ft.cu:378` stacked mode (`flags & 16`), tags at `:60` | Clear rounds, children, roots, un-stack values | KATs | Yes, clear |
| FT verifiers | `zkml-reduction/src/fasr_next/ft.rs`, `ft_stack.rs` | Clear roots and children; form (a) stacked | Unit tests | Yes, clear |

Result: sprint_tree has **no** masked FT route. The forward `fasr_next` does not mask its FT stacks today. A file `v4v/ft_a.rs` does not exist. The blinding needs the wiring of section 5; it does not need a new design.

## 3. Blueprint 1: lean packed record

### 3.1 Chunk geometry

| Item | Value | Label |
|---|---|---|
| Chunk shape | (28,6): 2^28 = 268,435,456 cells, 64 rows of 2^22, ell = 22 | [D] |
| ZK window | `ZK_E_MIN_ELL` 19 ≤ 22 ≤ `ZK_MAX_ELL` 25 | [M `verify.rs` constants] |
| Layout | column-major: cell(j, x) = j · 2^19 + x, x the param in the chunk, j the column | [E] |
| Mask slot | [2^28 - 2^20, 2^28 - 2^19) = column 510 exactly | [D from `mask_slot.rs` `layer_mask_slot`] |
| Pads | 2,048 coefficients × 64 rows = 131,072 cells at [2^28 - 2^17, 2^28), inside column 511 | [D from `ZK_PAD_COEFFS_E`] |
| Cell budget per param | 510 (columns 0 to 509) | [D] |
| Design point | 490 columns used, 20 free | [D, 3.6] |
| Chunk count | ceil(8,655,104 / 524,288) = 17; chunk 16 holds 266,496 params | [D] |
| Mask commitment | (23,1): 2 rows of E, base leaves 2^24 | [D] |
| Base opening per chunk | data 189 × (32 + 512 + 768) = 247,968 B; mask 189 × (32 + 48 + 768) = 160,272 B; total 408,240 B | [D, t0 = 189] |

Why not 16 chunks [D]: 540,944 params need a 20-bit x, and 2^28 / 2^20 gives only 256 columns. A split hypercube runs 2 zero-checks per chunk (2^19 rows plus 2^15 rows, 16,656 of the 32,768 used). It needs c × (2^19 + 2^15) ≤ 2^28 - 2^20 = 267,386,880, which means c ≤ 480.0 exactly. At 490 cells it does not fit, and even at 480 it leaves no free cell.

Option (29,6) × 9 [D]: 2^20 params per chunk, 9 chunks, a budget of 511 columns. The base opening is 189 × (1,344 + 880) = 420,336 B per chunk, so 3,783,024 B for 9 chunks. The ell 23 tails add about 0.57 MB, for about 4.4 MB of C2'. The cost is 4 GiB of rows per chunk and about 2× the per-chunk VRAM [E]. Decision D-KC2-1.

Tensor census [D, it fits the count; a read of the config is owed]: Llama Nano 8M has 8 layers, d 256, MLP width 1,024, vocab 4,096, KV width 64 and a tied embedding: 2^20 + 8 × (2·2^16 + 2·2^14 + 3·2^18 + 2·2^8) + 2^8 = 8,655,104. That is 74 tensors, which agrees with the "74 tensor sums" of C-D2 [M spec :124]. Sorted by size and aligned, the chunks hold:

| Chunks | Pieces in each chunk |
|---|---|
| 0, 1 | half of the embedding (2^19) |
| 2 to 13 | 2 MLP matrices (2^18 each) |
| 14, 15 | 8 attention q or o matrices (2^16 each) |
| 16 | 16 k or v matrices (2^14 each) and 17 norms (2^8 each) = 266,496 params |

### 3.2 Encoding rules

- L1. Reference, do not copy. A constraint reads any column of the param's row. Each value is 1 cell, and no input is copied inside a row [E].
- L2. Bridge values are atoms, not cells. A value whose home is another oracle enters the zero-check as a masked atom of that oracle: OR14_in w, m, v; Oracle-6 g; OR14_out w2, m1, v1; the Oracle-5 code; the O_tail scalars c, e_T and the chunk root (3.9) [E].
- L3. Public constants are affine. b1, 1 - b1, b2, 1 - b2, eps, bc2s, negstep and wdfac are public outputs of `tv_adam_hyper_kernel`, so a constant multiply has no product cell [E].
- L4. Each core has its own width W and right-shift cap Dmax = W + 1, and a cap cell Qcap only when W > 52 [D].
- L5. Power-of-2 tuples. 1 lookup returns (Dpos, 2^(Dpos-1) - 1, [Dpos ≥ 1], Qcap) under a per-core tag, and 1 lookup returns (Lsh, 2^Lsh) [E].
- L6. No zero flag where a regular path covers N = 0. This holds for constant multiplies (every public constant is normal, with exponent field ≤ 150), for g1 (c is normal), for squares, and for non-negative adds [D per operation in 3.3].
- L7. Fixed-shift core for sqrt and dd. Their results are always normal, so D = 2 [D]. This needs the exhaustive check of 3.11.
- L8. The range check e - h ≥ 0 is dropped on core outputs because K6 and K9 imply it (3.3) [E].
- L9. Degree rule. Every constraint has degree ≤ 2 in cells and atoms, and a public factor multiplies only a degree-1 term. The masked round then has degree ≤ 5 [D, 4.2].

### 3.3 The lean core

Inputs from the front (affine or degree 1): N (an integer < 2^W), eraw (a small signed integer), ex (external sticky, EX cores only), and the output sign s (affine).

Cells: Dpos; from the tag-D tuple HfM1, nz and Qcap (QC only); Lsh and P_L (LS only); N_lo (LS with W > 39); lsb, q1, hq; G; the rlo limbs; Sr, invr; S (EX only, otherwise S = Sr); t_sl; cl (CL only); carry; e, f, h.

Derived (affine): Hf = HfM1 + nz; P_D = 2·Hf + 1 - nz; q = lsb + 2·q1 + 2^23·hq; g = Dpos - Lsh - 1 + eraw.

| Id | Constraint | Degree |
|---|---|---|
| K1 | N·P_L = q·P_D + G·Hf + rlo (LS), else N = q·P_D + G·Hf + rlo | 2 |
| K2 | G·(1 - nz) = 0; lsb, hq, G, cl, carry, h, Sr boolean | 2 |
| K3 | lookups: q1 < 2^22; rlo limbs and (HfM1 - rlo) limbs ≥ 0; f < 2^23; 254 - e ≥ 0 | 1 |
| K4 | QC: Qcap - 1 - q ∈ [0, 2^24), so q·P_D < 2^W | 1 |
| K5 | LS: Lsh·Dpos = 0; N = N_lo + 2^24·N_hi with N_lo < 2^24 and Lsh·N_hi = 0 | 2 |
| K6 | g·(1 - hq - cl) = 0; g + 1024·cl ∈ [0, 2^10); cl·hq = 0; cl·(Dpos - Dmax) = 0 | 2 |
| K7 | rlo·invr = Sr; rlo·(1 - Sr) = 0; EX: S = Sr + ex - Sr·ex | 2 |
| K8 | t_sl = S·lsb; f + 2^23·h = q + G·(S + lsb - t_sl) - 2^23·carry; carry·f = 0; carry·(1 - h) = 0 | 2 |
| K9 | e = h·(eraw + Dpos - Lsh + carry) | 2 |

Uniqueness sketch [E, a written proof is owed (OC1)]. K1, K3, K4 and K5 fix q, G and rlo once D = Dpos - Lsh is fixed. K6 leaves only 3 choices of D: D = L - 24 with hq = 1 and g ≥ 0, D = 1 - eraw with g = 0 and hq = 0, or the clamp (cl = 1 forces g < 0, so the true D is more than Dmax, and q = 0 because N < 2^W = 2^(Dmax-1)). Then K7 to K9 give the RNE output of `tv_core` [M `cuda/tv/fp32_rne.cu:209-246`]. This includes the carry into the next binade and the step from subnormal to normal. e ≥ h follows from these cases: with hq = 1, g ≥ 0 gives eraw + D ≥ 1; with g = 0, e = 1 + carry; with cl = 1, q = 0, so h = 0.

No-wrap table [D]. Every identity holds over the integers because both sides stay below p ≈ 2^64:

| Identity | Bound |
|---|---|
| K1 LHS | Lsh > 0 gives N < 2^24, so N·P_L < 2^48; Lsh = 0 gives N < 2^62 |
| K1 RHS | q·P_D < 2^W by K4, or q < 2^24 and P_D ≤ 2^28 when there is no QC (< 2^52); G·Hf + rlo < P_D |
| mul P = Mx·My | < 2^48 |
| add N = Ma·2^dc ± Mbp | < 2^52 |
| div q·My + rem, Mx·2^Dd | < 2^50 (Xcap) |
| sqrt q² + rem, Mx2·4^cc | < 2^53 (Xcap) |
| castin mag | < 2^62 by its limbs |

### 3.4 Core variants [D from 3.3]

| Core | Used by | LS | CL | QC | EX | rlo bits | Cells | Lookups |
|---|---|---|---|---|---|---|---|---|
| C_M | g1, w1, t1 to t5 | no | yes | yes | no | 48 | 19 | 10 |
| C_ML | sq, gg | yes, with N_lo | yes | yes | no | 48 | 22 | 12 |
| C_A | m1, w2 | yes, with N_lo | no | no | no | 27 | 20 | 11 |
| C_N | v1, den, tree | no | no | no | no | 27 | 17 | 9 |
| C_D | u | no | yes | no | yes | 26 | 19 | 9 |
| C_2 | sv, dd | D = 2 fixed | no | no | yes | 1 | 10 | 3 |
| C_C | castin | yes, N_lo = m0 | yes | yes | no | 62 | 23 | 13 |
| C_8 | A11 (E4M3, 4-bit target) | yes, no N_lo | yes | yes | no | 23 | 20 incl. sat | 10 |

The base core (no flags, rlo ≤ 24 bits) has 15 cells (Dpos, HfM1, nz, lsb, q1, hq, G, rlo, Sr, invr, t_sl, carry, e, f, h) and 7 lookups. A 48-bit rlo is r0 + 2^24·r1 with (HfM1 - rlo) = s0 + 2^24·s1, where s1 is affine. That adds 2 cells and 2 lookups; 62 bits adds 4 and 4.

Why some cores have no left shift [D]. For a constant K that is normal, N = Mx·MK ≥ 2^23·Mx, so Mx ≥ 1 gives L ≥ 24 and Mx = 0 gives N = 0. The same holds for g1 with c normal (O_tail enforces h_c = 1). Non-negative adds, div (N ≥ 2^25 when x ≠ 0) and sqrt never shift left.

Why C_2 [D]. sqrt of a positive FP32 is normal, and dd = sv / bc2s with bc2s ∈ (0, 1] is ≥ sv. So q_op ∈ [2^25, 2^26) when x ≠ 0, D = 2, hq = 1 - zx, rlo ∈ {0, 1} and Sr = rlo. The g lookup is redundant, provided bc2s ∈ (0, 1] is a public statement check.

### 3.5 Fronts [D from `cuda/tv/fp32_rne.cu` gadget semantics, trimmed by L1 to L6]

| Front | Used by | Cells | Lookups |
|---|---|---|---|
| F_K constant multiply | t1 to t5 | 0 | 0 |
| F_P product cell | g1, w1 (public row factor), sq, gg | 1 (P) | 0 |
| F_AS signed add | m1, w2 | 18: w, δ0, δ1, sa, Ea, Ma, sub, big, dc, P_dc, nzMb, invMb, Mbp, N, zN, invN, t_zs, s | 4: δ0, δ1, big, dc tuple |
| F_AN non-negative add | v1, den | 12: w, δ0, δ1, Ea, Ma, big, dc, P_dc, nzMb, invMb, Mbp, N | 4 |
| F_AT tree add | A10 node | 12 + 6 child copies (e, f, h of each child) | 4 |
| F_DS division | u | 11: Dd, P_Dd, Xcap, qa, qb, rem, ex, inv_rem, zx, invMx, invMy | 5 |
| F_DK division by a constant ≤ 1 | dd | 10 (no invMy) | 5 |
| F_SQ sqrt | sv | 14: cc, par, P_4cc, Xcap, Mx2, qa, qb, a0, a1, b0, ex, inv_rem, zx, invMx | 8 |
| F_C castin | g | 6: neg, mag, m0, m1, zN, invN (m2 affine) | 3 |
| F_8 A11 | w | 2: sM8, P_E | 1 (P_E tuple) |
| UNP state input | w, m | 4: s, e, f, h | 3: f, 254 - e, e - h |
| UNP state input | v | 3: e, f, h (the sign bit is forced 0 by the packing) | 3 |

Bridge words are constraints and add no cells. For example OR14_in w gives E_w(x) = 2^31·s + 2^23·e + f, and h is tied by e·(1 - h) = 0 and the e - h lookup.

### 3.6 Row ledger: 1 row per param

| # | Operation | Front + core | Cells | Lookups |
|---|---|---|---|---|
| 1 | UNP w (OR14_in) | UNP | 4 | 3 |
| 2 | UNP m | UNP | 4 | 3 |
| 3 | UNP v | UNP (no sign) | 3 | 3 |
| 4 | g32 = CASTIN(g) | F_C + C_C | 29 | 16 |
| 5 | sq = g32² (A10 leaf) | F_P + C_ML | 23 | 12 |
| 6 | A10 tree add (heap node) | F_AT + C_N | 35 | 13 |
| 7 | g1 = g32 · c | F_P + C_M | 20 | 10 |
| 8 | w1 = w · fac(x) | F_P + C_M | 20 | 10 |
| 9 | t1 = b1 · m | F_K + C_M | 19 | 10 |
| 10 | t2 = (1 - b1) · g1 | F_K + C_M | 19 | 10 |
| 11 | m1 = t1 + t2 | F_AS + C_A | 38 | 15 |
| 12 | gg = g1² | F_P + C_ML | 23 | 12 |
| 13 | t3 = b2 · v | F_K + C_M | 19 | 10 |
| 14 | t4 = (1 - b2) · gg | F_K + C_M | 19 | 10 |
| 15 | v1 = t3 + t4 | F_AN + C_N | 29 | 13 |
| 16 | sv = sqrt(v1) | F_SQ + C_2 | 24 | 11 |
| 17 | dd = sv / bc2s | F_DK + C_2 | 20 | 8 |
| 18 | den = dd + eps | F_AN + C_N | 29 | 13 |
| 19 | u = m1 / den | F_DS + C_D | 30 | 14 |
| 20 | t5 = negstep · u | F_K + C_M | 19 | 10 |
| 21 | w2 = w1 + t5 | F_AS + C_A | 38 | 15 |
| 22 | A11 code of w (per-tensor scale e_T) | F_8 + C_8 | 22 | 11 |
| | **Sum of rows 1 to 22** | | **486** | **232** |
| R | A17 per-tensor scale reserve (sel and 3 spare cells; the (e_max,T - e_w) lookup and 1 spare) | | 4 | 2 |
| | **Design point** | | **490 ≤ 510** | **234 ≤ 350** |

Per chunk [D]: 234 × 2^19 = 122,683,392 lookups, which is 234 leaf columns in a stack of 256 trees (k = 8) of depth 19, that is 2^27 leaves. Per step: 17 × 122,683,392 = 2,085,617,664 lookups, which is less than 2^32, so every multiplicity fits in 32 bits.

The order follows the AdamW item of `cuda/tv/fp32_rne.cu:725-759` (AO_G1 to AO_W2) and the A10 kernels of `:856-923`. The 15 AdamW rows are exactly `TV_ADAM_OPS = 15`.

### 3.7 Column map [E]

| Columns | Content | Columns | Content |
|---|---|---|---|
| 0-3 | UNP w | 256-274 | t4 |
| 4-7 | UNP m | 275-303 | v1 |
| 8-10 | UNP v | 304-327 | sv |
| 11-39 | castin | 328-347 | dd |
| 40-62 | sq | 348-376 | den |
| 63-97 | tree add | 377-406 | u |
| 98-117 | g1 | 407-425 | t5 |
| 118-137 | w1 | 426-463 | w2 |
| 138-156 | t1 | 464-485 | A11 |
| 157-175 | t2 | 486-489 | A17 reserve |
| 176-213 | m1 | 490-509 | free (zero) |
| 214-236 | gg | 510 | mask slot |
| 237-255 | t3 | 511 | zeros and the 2^17 pad cells |

The data ends at 490 × 2^19 = 256,901,120, below the slot start 267,386,880 [D].

### 3.8 The A10 tree and its ties

Order. The engine computes 1 perfect binary tree over 2^24 leaves, padded with +0, and does not store all-pad subtrees [M `cuda/tv/fp32_rne.cu:871-879`, `zkml-reduction/src/tv/fp32_rne_ref.rs:389, 429-435`]. With chunks aligned at multiples of 2^19 in the same param order, the bottom 19 levels of that tree are exactly 17 chunk-local trees [D]. Pad params (g = 0, w = m = v = 0) give +0 + +0 = +0 and x + 0 = x exactly, so the padded chunk 16 matches the reference [D]. Levels 20 to 24 run in O_tail: ceil(n / 2^l) nodes for l = 20 to 24, that is 9 + 5 + 3 + 2 + 1 = 20 adds, then the 4 tail records (sqrt, add, div, min) [D]. With the C-D2 text order, the chunk trees stop at the tensor roots and O_tail builds the 74-leaf tree (D-KC2-2).

Heap layout [E]. Row x ∈ [1, 2^19) is node x, its children are 2x and 2x + 1, and node j ≥ 2^19 is the leaf SqOut(j - 2^19). Row 0 is a valid dummy row. The child copies form 1 vector C(2x + b) over 2^20 indices: the Lc and Rc columns are adjacent, so this is one aligned subcube. Node(j) is AddOut(j) for j < 2^19 and SqOut(j - 2^19) above. For each field e, f, h:

C~(r_i, r_b) = (1 - r_i,18)·AddOut~(r_b, r_i,0..17) + r_i,18·SqOut~(r_b, r_i,0..17) + Σ_{j∈{0,1}} eq(r, j)·(C(j) - Node(j))

The 2 corrections are single-cell LinTerms on the same chunk oracle. So the whole tree tie is 1 LinClaim with value 0 (the 3 fields are batched with random weights): 9 subcube terms and 12 single-cell terms, in the chunk opening and without a mask [E]. The spec plan of 1 LinClaim per level [M spec :124] would need 19 claims.

Chunk root to O_tail: 3 zero-check constraints sel_1(x)·(AddOut_φ(x) - R_φ) = 0 for φ ∈ {e, f, h}, where R_φ is an O_tail scalar atom (3.9). Each has degree 4 when masked (4.2).

### 3.9 Bridges and scalar atoms [E]

| Atom | Home oracle | Region read | Chunk constraint | Atoms per chunk |
|---|---|---|---|---|
| W_in, M_in, V_in | OR14_in (8) | the chunk's 2^19 slice of the w, m and v regions (same param order) | E = 2^31·s + 2^23·e + f (V: no s term) | 3 |
| W_out, M_out, V_out | OR14_out (9) | same slices | E = 2^31·s + 2^23·e + f of w2, m1, v1 | 3 |
| G | Oracle 6 (boundary) | 1 aligned piece per tensor, with the point permuted for a transposed layout | mag = G·(1 - 2·neg) | 1 per piece |
| Q5 | Oracle 5 (MR14) | 1 piece per tensor, 2 for the tied vocab slots | Q5 = sM8·P_E | 1 or 2 per piece |
| e_c, f_c | O_tail | 2 cells (c is normal: h_c = 1 checked in O_tail) | g1: P = Mg·(2^23 + f_c), eraw = Eg + e_c - 150 | 2 |
| R_e, R_f, R_h | O_tail | chunk-root leaf of the tail tree | sel_1(x)·(AddOut_φ - R_φ) = 0 | 3 |
| e_T, e_max,T | O_tail | per tensor piece | A11 exponent; A17 reserve | 2 per piece |

Pieces per chunk (3.1): 1 (chunks 0, 1), 2 (chunks 2 to 13), 8 (chunks 14, 15), 33 (chunk 16: 16 K/V matrices and 17 gains). So a chunk has between 13 and about 210 masked atom finals beyond its 490 column finals [D].

Each atom is masked as A + m_A·κ(x_18), and its final is A~(r) + κ(r_18)·m_A. The home group of m_A is in the home oracle's slot (O_tail R-S for O_end atoms), so the claim that binds the final stays inside that home opening. This is the pattern the masked port uses for class-B inputs. No LinClaim crosses openings [E].

### 3.10 The shared 2^25 RG table [E]

Table T (public, 2^25 entries), extending `range.rs` (`RT = 24`):

- Region 0 holds j + μ·24 for j < 2^24.
- Region 1 holds aligned blocks j + μ·b for widths b ∈ {23, 22, 14, 13, 10, 8, 7, 4, 3, 2} (13: the A11 Cast8 leaf), plus 1 block of 2^10 tuple entries v0 + β1·v1 + β2·v2 + β3·v3 + μ·tag (tags 25 and up: tag-D per core, tag-L, tag-dc, tag-Dd, tag-cc, tag-E).
- Region 1 uses 12,609,948 ≤ 2^24 entries [D]; the rest is 0 + μ·24, as in `range.rs`. The Rust contract is `RG_RANGE_WIDTHS` and `rg_tuple_table_entries()` in `opt_lean_gates.rs`; a tuple entry's v0 is the canonical key fi(κ) (Dec8 κ = -135 is p - 135), not the shifted leaf value κ + 135.
- The verifier evaluates the MLE in closed form for the range blocks and as a direct sum of at most 1,024 terms for the tuple block.

Multiplicity m (2^25 cells, each < 2^32): 1 column in O_tail at offset 0, which is O_tail (26,6) with the slot at [2^26 - 2^20, 2^26 - 2^19) [D].

Shared challenge, after the identity of `FLAGS.md:401` (`ZKML_WEXP_SHARED_ALPHA`): Σ_k Σ_i 1/(γ - w_ki) = Σ_j m_j/(γ - T_j). The proof order:

1. Pass 1, per chunk: generate the rows, commit them, keep the root, accumulate the device histogram (2^25 × u32 = 128 MiB), drop the rows.
2. Commit OR14_out and O_tail (m inside).
3. Absorb all roots, then squeeze (γ, μ, β1, β2, β3) once.
4. Pass 2, per chunk: regenerate the rows (`restore_rows` digest check [M `cuda/c2p/c2p_driver.cuh:429`]), run the zero-check, the witness FT stack and the C2' prefix, then drop the rows.
5. Run the table FT once (depth 25, k = 0) and the O_tail checks.
6. Run the group end (n_g = 17) and the O_end opening.

Savings [D]: 16 × 2^25 = 536,870,912 committed cells and 16 table-side FTs of 2^25 leaves per step against 17 per-chunk tables. Against the 132 copies of the red-team plan [C], 131 × 2^25.

### 3.11 Equivalence and twin-rule obligations

- Output equivalence of the lean gadgets with `cuda/tv/fp32_rne.cu` [E]:
  - all 2^31 non-negative inputs for sqrt and dd, on GPU;
  - for each binary operation, the cross product of the reference edge sets, the gap pairs and the KAT pairs [M `zkml-reduction/src/tv/fp32_rne_ref.rs:600-682`], plus 2^32 random pairs;
  - castin over the KAT vectors and every exponent of the public frac grid.
- Completeness: the honest witness satisfies every constraint on all those inputs (CPU).
- Soundness:
  - the written uniqueness proof (OC1);
  - mutation tests: delete each constraint in turn; the test must find a forged output that passes, which shows that every constraint carries load.
- Twin rule (AGENTS):
  - the CPU reference `zkml-reduction/src/tv/lean_rne_ref.rs` by a separate author (who counts is open, D7);
  - the GPU twin `cuda/tv/kc2_pack.cu`, byte-equal on sm_90;
  - the verifier arm (4.5);
  - the malicious-prover tests (6.4).

## 4. Blueprint 2: degree-5 masked zero-check (P0-7)

### 4.1 Algebra (Form (b))

- Atoms: the 490 chunk columns F_j(x), x ∈ {0,1}^19; the O_end atoms G_a(x); the O_tail scalars c_b.
- Public multilinears π(x): the fac and castin exponent per piece, the piece selectors, sel_1.
- Constraints C_i, i < n_c (about 750 [E]), with degree ≤ 2 by L9.
- Challenges: τ ∈ E^19 and α ∈ E, drawn after the chunk root and the O_end and O_tail roots are absorbed.
- Claim: Σ_x eq(τ, x)·Σ_i α^i·C_i(x) = 0.

Masking:

- Each atom A becomes A'(x) = A(x) + m_A·κ(x_18), with κ(y) = y(1 - y) and m_A ∈ E derived from the seed in an R-S group. A' = A on the cube, so the claim does not change.
- The Libra mask S(x) = Σ_j s_j(x_j) has deg s_j = d_j and sits in R-B blocks.
- The prover sends μ_t = Σ_x S(x), and the verifier draws ε. The running claim is ε·0 + μ_t.

| Round | Polynomial in X | Degree d_j | Sent (Form (b)) | Block (`block_shape`) |
|---|---|---|---|---|
| j = 0..17 | Σ_{x>j} [ε·f'(r_<j, X, x_>j) + S(...)]; κ is not in x_j | 3 (eq 1 + C 2) | h(0), h(2), h(3) | (2, 16) |
| j = 18 (t) | eq(τ_18, X)·C(A + m_A·X(1 - X)) | 5 (1 + 2·2) | h(0), h(2), h(3), h(4), h(5) | (3, 32) |

- Finals: A'(r) = A(r) + κ(r_18)·m_A for every atom. The verifier refuses κ = 0 (`NAME_BOOLEAN_T`).
- Final check: σ = v - ε·eq(τ, r)·Σ_i α^i·C_i(A'(r), π(r)) must equal Σ_j s_j(r_j). That is 1 LinClaim over the 19 round blocks via `round_block(r_j, d_j, at_j)` [M `masked_port.rs:668-703`].
- Binding: draw ρ ∈ E^9. Σ_{j<490} eq(ρ, j)·A'_j = 5 data terms (columns [0,256), [256,384), [384,448), [448,480), [480,496); columns 490 to 495 are zero) + κ·(1 + X)(1 + X²)·R-S~(...). The last term uses the 2-point read of the 4-cell groups of `masked_arm/unstack.rs`.
- The O_end and O_tail atom finals become LinClaims in their home openings (3.9).
- Raising only the last variable (t = 18, as `verify_instance_raised` does at k - 1 [M `zkml-reduction/src/fasr_next/msc.rs:374-431`]) means the degree-5 round reads 1 folded pair per atom.

### 4.2 Degree rule [D]

| Term | Masked degree in x_18 | With eq | Round degree |
|---|---|---|---|
| cell·cell or cell·atom | 4 | +1 | 5 |
| cell·public | 3 | +1 | 4 |
| sel·(cell - atom) | 3 | +1 | 4 |
| cell | 2 | +1 | 3 |

The maximum is 5 ≤ `MASK_DEGREE_MAX` = 7 [M `zkml-reduction/src/skel/msc_prove.rs`]. A public factor on a cell·cell term would give 6 (still a 32-cell block); L9 forbids it so that the degree stays 5.

Slot use per chunk [D]:

| Region | Content | Cells used | Capacity |
|---|---|---|---|
| R-B | zero-check 18·16 + 32 = 320; FT deep layers in Form (b) Σ_{i=0}^{18} [(7 + i)·16 + 32] = 5,472; ragged A and B 2·144 = 288 | 6,080 | 393,216 |
| R-S | about 700 groups × 4 | about 2,800 | 65,536 |
| R-F | 21 levels × 16 | 336 | 32,768 |
| R-C | 8·2^8 | 2,048 | 32,768 |

### 4.3 GPU kernels [E]

Reused as they are:

- `k_msc_scatter` for the round blocks; d = 3 uses e + 4t and d = 5 uses e + 8t, both already supported [M `cuda/c2p/c2p_msc.cuh:58`].
- `k_scal_scatter` for the R-S groups [M `:93`].
- `k_scal_masked_final` for A' = V + m·κ(r_t) [M `:113`].
- The ε, μ_t and S combination of `msc_h_kernel` [M `cuda/gl2_sumcheck.cu`] for rounds 0 to 17 (base 3).

New file `cuda/tv/kc2_zc.cu`, about 300 lines:

```cuda
// Rounds 0..17: x-pair m covers cells (m, m + half) of every column, column stride 2 * half.
// prog: the constraint program (terms a*b*coef, a*coef*pub, a*coef), from the gadget table.
template <bool BASE>  // BASE: round 0 reads u64 cells of the committed rows in place
__global__ void kc2_zc_round(const void* F, uint32_t half, const ZcTerm* prog, uint32_t n_terms,
                             const ext3* alpha_pow, const ext3* eq_rest, ext3* part /* 3 per block */) {
  // per thread: acc[3] for X = 0, 2, 3 (G without eq(tau_j, X); host multiplies it back)
  // loop over prog: load lo/hi of the 1 or 2 referenced columns (coalesced over m),
  // value(X) = lo + X (hi - lo); acc[X] += eq_rest[m] * alpha_pow[i] * term(X)
  // block reduce into part; a second kernel sums the parts (sc_reduce pattern)
}
__global__ void kc2_zc_fold(const void* F, ext3* Fn, uint32_t half, uint32_t n_cols, ext3 r, bool base);
// Round 18: 1 CTA. Loads the 1 remaining (lo, hi) per atom and the masks m_A from the slot
// (device only), evaluates C at X = 0..5 with A + m_A X (1 - X), times eq(tau_18, X) * eq_prefix,
// adds eps and the degree-5 block s_18 (the msc_h path with 6 nodes, no extrapolation), and
// writes h(0), h(2..5): the only values the host reads.
__global__ void kc2_zc_raised(const ext3* F2, const uint64_t* slot, uint32_t rs_base, ZcRaisedArgs a);
```

Memory [D]: the committed rows are 2 GiB. The round-0 fold writes 490 × 2^18 × 24 B = 2.87 GiB of E (or 1.44 GiB if rounds 0 and 1 are fused), and each later round halves it. The zero-check peak is about 5 GiB beside the rows.

### 4.4 Change to `msc_h_kernel` [E]

Add a 6-node path (out holds g(0..5), with no finite-difference extrapolation) for the raised round. This is about 30 lines. Base 2 and 3 do not change.

### 4.5 CPU verifier arm (proposed `zkml-reduction/src/tv/kc2_zc.rs`)

The production arm hands the round loop to `masked_arm::verify_masked_unit` (claim 0, degs [3; 18] ++ [5], ts [18]). The sketch writes the same steps inline so that the transcript order is visible. Argument order and tag names are fixed at implementation time; each tag must be a new domain tag.

```rust
pub const ZC_VARS: usize = 19;
pub const ZC_T: usize = ZC_VARS - 1;
const fn zc_deg(j: usize) -> usize { if j == ZC_T { 5 } else { 3 } }

pub struct ZcProof { pub mu_t: E, pub rounds: Vec<Vec<E>>, pub finals: Vec<E> }
pub struct ZcOut { pub sigma: LinClaim, pub cols: LinClaim, pub homes: Vec<HomeClaim> }

pub fn verify_zc_masked(ch: &mut Channel, sh: &ChunkShape, cs: &ConstraintSet, pf: &ZcProof)
    -> Result<ZcOut, Refusal> {
    if pf.rounds.len() != ZC_VARS { return refuse(Site::Input, "zc: round count"); }
    for (j, m) in pf.rounds.iter().enumerate() {
        if m.len() != zc_deg(j) { return refuse(Site::Input, "zc: round width"); }
    }
    if pf.finals.len() != cs.n_atoms() { return refuse(Site::Input, "zc: finals count"); }
    let tau = ch.challenges(TAG_ZC_TAU, ZC_VARS);
    let alpha = ch.challenge(TAG_ZC_ALPHA);
    ch.absorb_e(TAG_MSC_MU_T, pf.mu_t);
    let eps = ch.challenge(TAG_MSC_EPS);
    let mut claim = pf.mu_t;
    let mut r = Vec::with_capacity(ZC_VARS);
    for m in &pf.rounds {
        let mut ev = Vec::with_capacity(m.len() + 1);
        ev.push(m[0]);
        ev.push(claim - m[0]);
        ev.extend_from_slice(&m[1..]);
        ch.absorb_es(TAG_SC_ROUND, m);
        let rj = ch.challenge(TAG_SC_CH);
        claim = interp_at(&ev, rj);
        r.push(rj);
    }
    let kappa = r[ZC_T] * (E::ONE - r[ZC_T]);
    if kappa == E::ZERO { return refuse(Site::Input, NAME_BOOLEAN_T); }
    ch.absorb_es(TAG_ZC_FINALS, &pf.finals);
    let pub_at = cs.public_at(&r);
    let phi = eq_eval(&tau, &r) * cs.eval(alpha, &pf.finals, &pub_at);
    let mut blocks = Vec::new();
    for (j, &rj) in r.iter().enumerate() {
        blocks.extend(round_block(rj, zc_deg(j), sh.rb_cell(j))?);
    }
    let sigma = LinClaim { terms: blocks, value: claim - eps * phi };
    let rho = ch.challenges(TAG_ZC_RHO, 9);
    let (fc, fa) = pf.finals.split_at(cs.n_cols());
    let cols = sh.column_claim(&r, &rho, kappa, fc)?;
    let homes = cs.home_claims(&r, kappa, fa)?;
    Ok(ZcOut { sigma, cols, homes })
}
```

`ConstraintSet::eval` is generated from the gadget table of 3.3 to 3.6 (about 250 lines), and so is the GPU program `prog`. The generator is the only source of both.

### 4.6 Malicious-prover tests for the zero-check

1. 1 cell off by 1: refused at the σ claim.
2. A round value changed: refused at the σ claim.
3. A final changed: refused by the column binding claim.
4. A final sent unmasked (m_A = 0): refused by name.
5. 2 atoms that share 1 mask label: refused by name.
6. A raised round sent with 4 values: refused at the width check.
7. κ = 0, forced in a test transcript: `NAME_BOOLEAN_T`.
8. A wrong public π (fac of a norm piece): refused at the σ claim.

## 5. Blueprint 3: minimal masked LogUp-GKR (P0-6)

### 5.1 Masking map

| Object | Today [M] | Masked form | Slot | Existing piece | New work |
|---|---|---|---|---|---|
| Unit roots | clear roots absorbed (`ft.rs`, `ft_stack.rs`) | ragged levels A and B over the 2^k unit roots with blinds c_u, d_u | R-C | `k_ftbl_scatter`; `k_rag_init`, `k_rag_level` | CPU arm `fasr_next/ft_ragged.rs`, about 120 lines; production call |
| Deep rounds | clear form (a), degree 2 | Form (b), degree 3; the last round of each layer is raised to degree 5 | R-B | `k_msc_scatter`, `msc_h_kernel` | masked path in `e1_ft.cu` |
| Children | clear | V(ρ) + κ(r_t)·u_h, h = 0..3 (p0, p1, q0, q1) | R-F | `k_ftsc_scatter` | device epilogue in `e1_ft.cu` |
| Un-stack | clear values (`TG_UNSTACK` [M `cuda/e1ft/e1_ft.cu:60`]) | masked un-stack with 2 mask terms | R-S | `masked_arm/unstack.rs` (CPU) | device side and wiring |
| Leaves | clear leaf claim | masked leaf finals bound by LinClaims in the chunk opening (the leaf is affine in columns) | R-S | the column binding of 4.1 | none beyond 4.1 |
| Multiplicity | clear `m_at` at 0xF5 (part 11) [M `logup_ftree_verify.rs:334-341`] | committed in O_tail, read only through the masked table stack | O_tail | none | table stack call |

### 5.2 Patch list [E]

1. **`cuda/e1ft/e1_ft.cu`**, about 300 lines. Add a mask flag (`flags & 128`) to the stacked driver (`:378`). It takes device pointers to the slot, the R-B base per round, the R-F frame of each level, ε and μ_t.
   - Rounds 0 to n - 2 of a layer keep the current G evaluation and send Form (b) values.
   - The last round evaluates 5 nodes with masked atoms, using the pattern of `cuda/e1ft/ft_ragged.cu:126-148`.
   - The children epilogue writes V + κ·u_h on the device.
   - The host reads only the masked round values and the masked children.
   - In this mode `TG_ROOTS` is replaced by `zkml_e1ft_rag_*` (levels A and B) and the un-stack values are sent masked.
2. **`zkml-reduction/src/fasr_next/ft_stack.rs`**: a new `verify_ft_stacked_masked`, about 180 lines. Per layer it runs `verify_masked_unit` (degs [3; n-1] ++ [5], t = n - 1). The children enter as masked finals, and the next layer's incoming masked claim uses the input-shift terms of `verify_instance_raised`. The un-stack runs through `check_unstack`. The output is LinClaims (the round blocks, the R-F group terms, the un-stack terms) with no clear value.
3. **`zkml-reduction/src/fasr_next/ft_ragged.rs`** (new, about 120 lines): the CPU arm of levels A and B, by a separate author, checked against the existing RRAG KAT files.
4. **`src/skel/msc_route.rs`**: add `SlotUnit::Ftsc { space, f, frame, n_lev, n_rag }` (about 20 lines), and register Ftbl and Ftsc units for each chunk label 0x8000 + k.
5. **`zkml-reduction/src/fasr_next/ft.rs`**: no change (the clear arm stays for debug rows), except a refusal of clear FT data under a masked statement.
6. **`FtBindOrder`** [M `mask_slot.rs`]: the chunk root is absorbed before the chunk's first ragged coin. The proof order of 3.10 already does this.

Form choice [E]: the deep layers use Form (b) so that `verify_masked_unit` can be reused. This costs 1 more value per round, that is 304 E = 7.3 KB per chunk [D]. Levels A and B keep form (a) as KAT-gated (D-KC2-4).

### 5.3 The sum across stacks under blinding [E, open (OC3)]

Level A reduces Σ_y eq(ζ, y)(X + λY)Z with X = R_num + c·R_den, Y = R_den, Z = d [M `cuda/e1ft/ft_ragged.cu:4`]. So each unit fraction becomes S_u + c_u. With 17 chunk stacks, 1 table stack and the O_tail stack, LogUp needs Σ (blinded stack totals) = 0 with Σ_all c = 0. Each stack total alone must stay blinded, because an unblinded per-chunk total S_k is a field value derived from secret limbs.

- Option (a): put the R-C blinds of all 19 stacks in the O_tail slot. Σ c = 0 is then 1 LinClaim with value 0 inside the O_tail opening, and each stack's c, d claims become O_tail LinClaims. This is the recommendation.
- Option (b): reveal each S_k unblinded. This leaks; reject it.

How P-FTB itself closes the top (its rule for Σ c) is in the P-FTB spec text, which is not in sprint_tree. That text must be read before 5.2 item 1 fixes the top.

### 5.4 Forward note

Parts 9 and 11 of `CLEAR_AT_C1B` are forward items, not C.2 items. The composed ZK claim stays "conditions open" until they close (OC9).

## 6. Blueprint 4: `tv_kc2_gate` (1-chunk kill test)

### 6.1 Harness [E]

New files:

- `src/bin/tv_kc2_gate.rs`
- `cuda/tv/kc2_pack.cu` (lean witness generator, column-major)
- `cuda/tv/kc2_zc.cu`
- the `e1_ft.cu` mask patch
- `zkml-reduction/src/tv/kc2_verify.rs` (composed chunk verifier)
- a separate verifier binary `tv_kc2_verify` (CPU, out of process)

The stand-in O_kc2 is 1 (26,6) mode-7 commitment, label 0x8FFF. It holds the chunk's slices of OR14_in, OR14_out, g and MR14, plus the O_tail content (m, c, e_T, the root leaf) and its slot. It stands in for the C.1 O_end and O_tail, so K-C2 does not wait for C.1. It measures the same costs, except the 2^19-pad behaviour of the twice-opened OR14 oracles.

Chunk statement:

- Shapes: [(28,6,1), (23,1,4)], mode `MODE_H1K3E` (7), labels 0x8000 + k (open index 0 [D]).
- Data oracle 1, mask 4, scope [1, 4].
- This needs a chunk kind in `verify.rs` and `check_layer_v4` (6.6, OC4).

Inputs (a debug row, public weights, D2b; claim words "proof of training, public weights"):

- a real Nano 8M checkpoint slice;
- the gradient from 1 B.2 backward on 1 real batch;
- m and v from 1 earlier real step (t = 2, so they are not zero);
- the hyperparameters from `tv_adam_hyper_kernel`.

A second input set replaces 4,096 params with edge values (signed zeros, subnormals, the largest finite value, ties at each operation) from the reference edge sets.

Runs:

| Run | Content | Purpose |
|---|---|---|
| R1 | chunk 2 (2 MLP matrices, full 2^19) + O_kc2, n_g = 1 | per-chunk cost |
| R2 | chunks 2 and 3 in 1 defer group (n_g = 2) + O_kc2 | cost of 1 more group member |
| R3 | chunk 16 (49 pieces, 266,496 params + pads), n_g = 1 | the case with the most atoms |
| R0 (no box) | the CPU lean reference and constraint system against `fp32_rne_ref.rs` on the Mac | equivalence before any GPU spend |

Hosts: H100 SXM, then H100 PCIe. Box and window on Deepak's word only.

### 6.2 Metrics (1 TSV row per run)

- `prove_s`: wall time from the first kernel to the proof bytes on the host (cudaEvent).
- Per-phase seconds from NVTX ranges: gen, commit, hist, regen, zc, ft_w, ft_t, prefix, group_end, end.
- `peak_vram_gib`: allocator high-water and a cudaMemGetInfo poll.
- `gpu_busy`: from nsys, the union of kernel and copy intervals divided by the prove wall time.
- Bytes per part: C2' base, prefix, tails, zero-check, FT, LinClaims.
- `verify_s`: the out-of-process CPU verifier, with 1 thread and with 8.
- Counts: params; cells per param and lookups per param, as counted by the packer and the histogram; constraints checked; controls caught.

### 6.3 Pass and kill thresholds (proposed; Deepak to rule, D-KC2-6)

| Gate | Pass | Kill action |
|---|---|---|
| G1 | cells/param ≤ 510 and lookups/param ≤ 350, as counted by the packer | redesign (D-KC2-1 option c, or cut) |
| G2 | the honest proof verifies with nonzero counts (524,288 params; all constraints; all lookups) | stop |
| G3 | all 12 positive controls of 6.4 are refused by the composed chunk verifier, each at its named site | stop (soundness) |
| G4 | peak VRAM per chunk ≤ 24 GiB [E target: it must fit beside the B.2 working set on an 80 GB H100] | stream the folds, then re-run |
| G5 | `gpu_busy` ≥ 60 % | profile, then re-run |
| G6 | C2' bytes per chunk in group mode ≤ 412,000 B; the 17-chunk extrapolation ≤ 8 MB C2' and ≤ 9 MB in total | re-plan |
| G7 | verify per chunk ≤ 0.25 s; the step extrapolation ≤ 6 s | re-plan |
| G8 | the extrapolated optimizer prove time per step ≤ 60 s on SXM [E target, no estimate behind it] | kernel work before C.2 |

### 6.4 Positive controls (each must fail on the composed chunk verifier)

| # | Forgery | Expected refusal |
|---|---|---|
| 1 | m1 changed by 1 ulp for 1 param, with the cells adjusted where possible | zero-check σ claim |
| 2 | shift-wrap: a (q, Dpos) pair above Qcap | lookup (multiplicity) |
| 3 | a wrong carry | zero-check σ claim |
| 4 | clamp set where D ≤ Dmax | g lookup |
| 5 | a wrong swap bit in an add | δ lookup |
| 6 | 1 multiplicity count moved | LogUp final identity |
| 7 | a masked final plus 1 | column binding LinClaim (C2') |
| 8 | a round value changed | σ LinClaim (C2') |
| 9 | 1 mask label reused across 2 chunks | refusal by name |
| 10 | a final sent unmasked | refusal by name |
| 11 | a heap child copy not equal to the child | tree tie LinClaim |
| 12 | a chunk w not equal to the OR14_in w | O_kc2 home claim |

### 6.5 Extrapolation to 1 step [D]

- T_step = Σ_k t_chunk(k) + t_hist + t_table_ft + t_ge(17) + t_end, with:
  - t_chunk(k) = R1 for k ≠ 16, and R3 for k = 16;
  - t_ge(17) = t_ge(1) + 16·(t_ge(2) - t_ge(1)), from R1 and R2. This is linear because each member adds its own base openings while the tails are shared [M `defer.rs`, `group_end_base`].
- VRAM_step = max(R1, R3, table FT, group end) + 128 MiB histogram (the chunks run in sequence).

Wire table [D]. Base openings come from 3.1. The ell 22 tails come from `sizes()` [M `verify.rs:742-766`], which gives 4 tails with leaf logs 21, 17, 13 and 9, a final message of 2^6 E, and t_tail = 155. Bytes per query are 32 + 384 + 32·leaf_log, times the expected unique leaves. All values are unpruned upper bounds. The prefix (about 3.2 KB per chunk) and the LinClaim bytes are [E].

| Part | 1 chunk (n_g = 1) | 16 chunks (n_g = 16) | 17 chunks (n_g = 17) |
|---|---|---|---|
| Base openings | 408,240 | 6,531,840 | 6,940,080 |
| Prefixes [E] | 3,240 | 51,840 | 55,080 |
| Tails (168,634 + 148,714 + 127,746 + 94,146) | 539,240 | 539,240 | 539,240 |
| Final message, roots, tail rounds | 3,248 | 3,248 | 3,248 |
| Defer rounds and dvals | 0 | 1,968 | 1,992 |
| **C2' total** | **954,000** | **7,128,000** | **7,540,000** |
| Zero-check (59 + 1 + about 506 E) | 13,600 | | 231,000 |
| Witness FT stack (about 1,321 E) | 31,700 | | 539,000 |
| Table FT (once, about 1,075 E) | 25,800 | | 25,800 |
| **Optimizer proof total** | **about 1.03 MB** | | **about 8.34 MB** |

Without defer, 17 separate openings cost 17 × 954,000 ≈ 16.2 MB of C2' [D]. The red-team Option 1-S figure is 138 to 143 MB [C].

### 6.6 Stage C.1 diff list (O_end {5, 6, 8, 9}, mask 15, FASROR14; reserve 10 for O_tail)

All line numbers below were read in this tree [M].

**`cuda/c2p/c2p_driver.cuh`**

- `:85` `pad_coeffs`: oracles 8 and 9 get `ZK_PAD_COEFFS_MODEL` (2^19), because they are opened in 2 steps.
- `:92` constants: add `ORACLE_STATE_IN = 8`, `ORACLE_STATE_OUT = 9`, `ORACLE_TAIL = 10`, and the C.2 end mask `15`.
- `:96` `mask_oracle`: returns 15 for the C.2 end profile.
- `:98` `data_oracle_ok`: End accepts {5, 6, 8, 9, 10} under that profile.
- `:103` `base_tree_domain`, and the salt and pad keys at `:436`, `:463`, `:2170`: key them by a commit tag (tag(8) = tag(9) = 8). Then step t's OR14_out reproduces as step t+1's OR14_in.
- `:429` reuse check: compare the commit tag.
- `:1770` "1 seed per proof": allow a seed per commitment, so that OR14_in keeps seed t-1.
- The `:1784` ascending check passes as it is with [5, 6, 8, 9, 10, 15].
- `:1800` "weight claim in clear": extend to 8 and 9 through the slot table.

**`zkml-reduction/src/fasr_next/c2p/pcs.rs`**

- `:168-172` `pad_coeffs_e`: 8 and 9.
- `:225-231` `base_tree_domain`: commit tag; mask 15 gets the open-index byte.
- `:514-518` `pad_cell` and `:579-583` `leaf_salt`: commit tag.
- `:1018-1024` `lin_at`: works unchanged.
- `:1160-1166` hiding scope: 6 refs under the C.2 profile.
- `:1395-1400` 1 seed: per commitment.

**`zkml-reduction/src/fasr_next/c2p_verify/verify.rs`**

- `:41-43` `base_domain` and `:100-102` `pad_coeffs_of`: as in `pcs.rs`.
- `:637-646` End data oracles: as above.
- `:693-699` scope list: [5, 6, 8, 9, 10, 15].
- Add the chunk kind (labels 0x8000 to 0x8FFF; data 1, mask 4; scope [1, 4]).

**`zkml-reduction/src/fasr_next/c2p_verify/v4.rs`**

- `:367` `proof_end_at` and `:383-400` `EndStatement`: 4 roots (model, boundary, state in, state out) and the hidden flags.
- `:405`, `:426` `check_end`, `check_end_at`: the new shapes.
- `:482` `check_end_roots` and `:568` `weights_hidden`: cover 8 and 9.
- `:710-720` `check_layer_v4`: admit the chunk statement.
- `:1073` `OpenLedger::claim`: the slot map.

**`zkml-reduction/src/skel/v4v.rs`**

- `:1705-1709` Lambda: add the state roots.
- `:1732-1736` linear terms: on {5, 6, 8, 9, 10}.
- `:1826-1838` `end_commitments`: the mask moves to the last shape.
- `:1881-1892` singles mapping.

**`src/skel/v4.rs`** (the prover, needed with the above)

- `:375-379` shape.
- `:418-424` `singles: [_; 2]` becomes a slot map.
- `:444-448` `oracle - ORACLE_MODEL` becomes the slot map.
- `:748-770` `EndProver::finish` refs [m, b, s_in, s_out, tail, mask 15].
- `:1488-1492`.

**`zkml-verifier/src/statement_v14.rs`**

- `:24-28` add `FASROR14` and `DOMAIN_STATE = 0xC200_0008`.
- `:78-86` the design byte for the C.2 profile.
- `:100-126` `RootKind::State`.

**`zkml-reduction/src/fasr_next/msc.rs`**

- `:445`, `:451` `OpeningKind::End`: the mask id and the data set.

## 7. P0 resolution

| P0 | Red-team finding [C] | Resolution here | State |
|---|---|---|---|
| P0-1 | 132 unbatched (27,6) openings, 111.18 MB | 17 × (28,6) under `c2p::defer` n_g = 17, 7.54 MB C2' | design [D]; K-C2 R1 and R2 measure it |
| P0-2 | R64 fails; 330 to 411 lookups | lean record: 490 cells, 234 lookups | design [D]; OC1 and 3.11 open |
| P0-3 | 1 seed, 9 to 8 pad and salt keys, no `RootKind::State` | 6.6 commit tag, seed per commitment, FASROR14 | diff list [M lines] |
| P0-4 | ascending deadlock with mask 7; hardcoded locks | mask id 15, O_tail 10; each lock listed in 6.6 | diff list [M lines] |
| P0-5 | A11 per-tile against per-tensor Oracle 5 | A11 per tensor in the chunk (22 cells), e_T and e_max,T in O_tail; reserve of 4 cells | open (OC2) |
| P0-6 | no masked LogUp | section 5: existing pieces wired, deep layers masked, new verifier arms | design [E]; OC3 |
| P0-7 | degree-5 masking | section 4: last round raised, 32-cell block, `verify_masked_unit` | design [E] |

## 8. Open conditions

- OC1. Write the uniqueness proof of the lean core and run the mutation tests (3.3, 3.11).
- OC2. The A11 and A17 scale (P0-5): tile or tensor, the E4M3 saturation rule, and the proof that e_max,T is attained (the reserve of 4 cells is a budget, not a design).
- OC3. The P-FTB rule for the sum across stacks under blinding (5.3); read the P-FTB spec text.
- OC4. The chunk statement kind (scope [1, 4], labels 0x8000 + k) needs an advisor review for soundness and ZK. The rule that `pcs.rs:1160-1166` enforces guards masks of K = 1 layers that share labels; chunk labels are distinct.
- OC5. A separate author for the masked deep-FT verifier and the ragged arm (D7).
- OC6. The constant-flow histogram for the secret multiplicities (K-C4).
- OC7. The tensor census from the config, not from the count (3.1).
- OC8. The A10 order (D-KC2-2).
- OC9. Forward parts 9 and 11 on `CLEAR_AT_C1B` (5.4).
- OC10. An advisor review of the C.1 change to 1 seed per commitment.

## 9. Decisions needed from you

**D-KC2-1. Chunk geometry.**
- Context: 490 cells per param; 8,655,104 params.
- Options:
  - (a) 17 × (28,6), 7.54 MB C2';
  - (b) 16 chunks on a split cube, which needs ≤ 480 cells with zero margin, so it fails today;
  - (c) 9 × (29,6), about 4.4 MB C2' but about 2× the VRAM per chunk.
- Recommendation: (a). It fits with 20 free columns and uses settled C2' sizes. Keep (c) as the fallback if G6 fails.

**D-KC2-2. A10 sum order.**
- Context: the C-D2 text gives per-tensor trees plus a 74-leaf tree; the engine kernel and the reference give 1 global tree over 2^24 leaves. The FP32 sums differ.
- Options:
  - (a) keep the engine order and correct the C-D2 text;
  - (b) change the kernel and the reference to the C-D2 text.
- Recommendation: (a). It is built and tested [M `fp32_rne_ref.rs:1250-1271`], it needs only 17 root ties and 20 tail adds, and the chunk trees are exactly its bottom levels.

**D-KC2-3. Blinds across stacks.**
- Options:
  - (a) all R-C blinds in O_tail with Σ c = 0;
  - (b) reveal the per-chunk sums.
- Recommendation: (a), after the P-FTB read. Option (b) leaks a value derived from secret data.

**D-KC2-4. Form of the deep FT layers.**
- Options:
  - (a) Form (b), which reuses `verify_masked_unit` and costs 7.3 KB per chunk;
  - (b) form (a), like `ft_ragged`, which needs a new arm.
- Recommendation: (a). It needs 1 verifier arm, not 2.

**D-KC2-5. K-C2 box.**
- Context: R1 to R3 need H100 SXM and PCIe hours; R0 runs on the Mac.
- Options:
  - (a) run R0 now and the box runs after your word on the box and the window;
  - (b) wait for C.1 first.
- Recommendation: (a). O_kc2 removes the C.1 dependency.

**D-KC2-6. K-C2 thresholds G4 to G8.**
- Context: the values in 6.3 are targets, not estimates.
- Recommendation: rule them before R1, so that the kill decision does not move after the data.
