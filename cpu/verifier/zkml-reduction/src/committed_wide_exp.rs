//! **The 2-POSITION COMMITTED WIDE-EXP — the verifier half.**
//!
//! The last step of reveal elimination on the attention softmax. The reveal path
//! ([`crate::stark::wide_exp_ext::verify_wide_exp_block_ext`]) ships one `i64` per
//! covered position — `172·S²` bytes per layer, the largest `S²` term in the
//! file. This module proves the same statement against COMMITTED columns, so the
//! residual never crosses the wire and the Ligero-column extraction channel over
//! the exp matrix closes.
//!
//! # The form, and why it is TWO slots
//!
//! `wexp_costing`'s cost skeleton scores a committed wide-exp by LogUp SLOTS
//! (188.8 ns/slot-element measured, against 23.4 ns/column-element for the base
//! commits — `SUBLINEAR_REVEAL_SPIKE.md` §6.1). Three forms:
//!
//! | form | live | dead | muls | raw slots | padded |
//! |---|---|---|---|---|---|
//! | 8×8, mask inside the delta | 4 | 4 | 3 | 20 | 32 |
//! | mask factored, `num_digits = 4` | 4 | 0 | 3 | 16 | 16 |
//! | **mask factored, 2 positions** | **1** | **1** | **0** | **2** | **2** |
//!
//! `muls = live − 1 = 0` is the whole mechanism. The deployed exp is a RESCALE
//! CHAIN over `num_digits` digit tables (`WideExpTables::exp_fixed_from_delta`),
//! and every multiply in that chain needs a committed quotient and remainder,
//! each limb-decomposed into its own range slot. Tabulate the chain over its
//! entire live range and the chain — with every quotient, remainder and limb —
//! evaporates: ONE table lookup, ONE range check on what is left.
//!
//! # The exp vector is BIT-IDENTICAL, and that is a construction, not a hope
//!
//! [`TabExp`] entry `d` is `spec.exp_fixed_from_delta(d)` — **the deployed chain,
//! memoised**. It is NOT `round(exp(−d·2^−frac)·2^F)`: those two differ at
//! **46.3 %** of the live range at the production attention config (max 3 ULP at
//! `out_frac_bits = 20`, measured over all `2^25` deltas), because the chain
//! truncates after each of its four live multiplies. Sizing the table from the
//! correctly-rounded exp would have been a silent model-arithmetic change of
//! exactly the class `REQUANT_REVEAL`'s head-domain lever is refused for.
//! Tabulating the chain moves nothing at all, and
//! `the_tabulated_table_is_the_deployed_chain` asserts it entry by entry.
//!
//! # THE TWO BOUNDS ARE DERIVED, NOT MEASURED
//!
//! Both come out of public constants; neither is fitted to a histogram. Sizing
//! either from the measured residual (16 bits at the production sites) would
//! build a COMPLETENESS CLIFF: a prover that legitimately reaches `rho = 2^17`
//! could not prove, and would have no fallback.
//!
//! * [`live_delta_bits`] — where the chain UNDERFLOWS. Each digit table's
//!   nonzero entries are a prefix `[0, c_j)`, and the chain multiplies every
//!   position's factor in, so one zero factor zeroes the result. Hence
//!   `chain(delta) ≠ 0 ⟹ ∀j: d_j < c_j ⟹ delta ≤ Σ_j (c_j − 1)·2^(j·digit_bits)`.
//!   At the production attention config that sum is exactly `2^25 − 1`, so
//!   **25 bits** covers every delta with a nonzero exp and everything above is
//!   public zero. (The binary search for the true threshold gives `2^24.79`; the
//!   derived bound is that rounded up to the digit grid, and it is the one used.)
//! * [`hi_bits`] — the RESIDUAL SPAN. Scaled scores are `c·(Q·Kᵀ)` over fp8
//!   operands, so `|score| < 2^reachable_scaled_score_log2` and, as an integer at
//!   `frac_bits`, `|score_int| < 2^(reachable + frac)`. `rho = s_max − score_int`
//!   is a difference of two of those, so `|rho| < 2^(reachable + frac + 1)` —
//!   **43 bits** at `d_head = 64`. The committed column is `u = rho + mm·2^43`
//!   (see below), which spans `[0, 2^44)`, and `44 − 25` leaves **19 bits** for
//!   the high position.
//!
//! # The encoding, and the one trick in it
//!
//! `u = rho + mm·OFF` with `OFF = 2^rho_span_bits` and `mm` the public causal
//! mask indicator, split as `u = lo + 2^live_bits·hi`.
//!
//! * At an UNMASKED position `u = rho`, so the split's own range check
//!   (`lo < 2^live_bits`, `hi < 2^hi_bits`) IS the non-negativity clause
//!   `rho ≥ 0` that makes `s_max` an upper bound. No extra slot buys it.
//! * At a MASKED position the residual is genuinely signed (39 124 of 130 816
//!   negative at `L0 h0` seq 512, MEASURED), and the offset absorbs the sign.
//!   Its exp is zero by public construction either way.
//!
//! That is why the form is two slots and not three: the sign clause rides the
//! offset instead of buying its own range column.
//!
//! # What is still revealed — `denom`, AND NOTHING ELSE
//!
//! **This section used to say `s_max` and `denom`, and `s_max` was not
//! harmless.** `full_zkp_training@8ce4b36f:cpu/docs/findings/complete-commitment.md` §2c measured the
//! consequence: the public mask makes `s_max[r]` the max over CAUSAL keys and
//! row 0 has exactly one, so `s_max[0] = scaled[0,0]` handed over ONE bit-exact
//! entry of `Q·Kᵀ` per head per proof out of a proof in which every other
//! family was committed — 8 per proof at `S = 32`, against 5 504 on the reveal
//! arm. A 688× cut and not to zero, and on no ledger in this tree.
//!
//! `s_max` is COMMITTED as of `wire::VERSION` 11 — [`SM_LO`] carries the form
//! and the cost. What is left per BLOCK is `denom`, one per query row, `O(S)`
//! and not `O(S²)`, and it is STRUCTURAL rather than a discharge choice: it is
//! this argument's zero-check target AND it leaves the argument as the requant's
//! `d_int`, so committing it needs one commitment two independent arguments open
//! against, and no cross-argument shared commitment exists anywhere in this tree
//! (`complete-commitment.md` §2b). The `S²` object — the residual, from which
//! the score matrix and hence the operands are solvable — was already committed.
//!
//! **MEASURED cost of committing `s_max`**, `examples/cwexp_ab 9 6 2` on the
//! v10 and v11 binaries ALTERNATING in one window, 2026-09-04, 32-core CPU box,
//! `RAYON_NUM_THREADS = 4`, min of 6 alternations:
//!
//! | per head (4 blocks), committed arm | v10 | v11 | Δ |
//! |---|---:|---:|---:|
//! | prove | 1 804.0 ms | 1 908.7 ms | **+5.8 %** |
//! | prove, MARGINAL (the `8×9` cover minus the `7×8`, so the fixed per-block table cancels) | 3.048 µs/position | 3.798 µs/position | **+24.6 %** |
//! | `core_bytes` | 1 090 541 424 | 1 090 538 480 | **−2 944 B** |
//! | structural | 1 102 702 893 | 1 103 666 189 | **+963 296 B (+0.087 %)** |
//!
//! Read the marginal, not the total: the fixed ~250 ms/block table build is
//! IDENTICAL across the two binaries and dilutes the change to +5.8 % at this
//! cover, while the part that scales with `N` — the LogUp witness, `2n → 4n` —
//! is the +24.6 %. At the two smallest blocks the measured Δ is NEGATIVE, which
//! is contention and not a speedup: the v11 prover does strictly more work.
//! `core_bytes` FALLS because the three column roots and five terminal values
//! are smaller than the sign-folded `s_max` run they replace; structural pays
//! the 20 extra Ligero openings per head.
//!
//! # MEASURED, AND IT DOES NOT PRICE THE WAY THE PLAN SAID
//!
//! `examples/cwexp_ab`, alternating both arms in one process on ONE witness, at
//! the REAL causal cover of `n_s_vars = 9` (seq 512) and `n_dim_vars = 6`.
//! `RAYON_NUM_THREADS = 4`, shared 22-core box. The MARGINAL row is the
//! difference between the `n_s_vars = 9` and `n_s_vars = 8` covers, which have
//! the same four-block structure, so every table-sized cost cancels exactly.
//!
//! **BOTH ARMS AT `T = 241`** — a `2^-100` figure. The first pass of this
//! measurement was not: [`QUERIES`] was `committed_cast_lean::QUERIES`, still the
//! literal 40, so the committed arm was `2^-16.6` while the reveal arm it is
//! scored against was `2^-100`. Read that constant's doc; the numbers below are
//! the corrected ones.
//!
//! | marginal, per covered position | reveal | committed 2-position | ratio |
//! |---|---|---|---|
//! | prove | 0.0437 µs | **4.28 µs** | **98×** |
//!
//! Split of the 4.28 µs, and **only 7.5 % of it is Ligero openings**, so raising
//! T is not what makes this expensive:
//!
//! | phase | µs/position | scales with T? |
//! |---|---|---|
//! | 8 column commits | 0.93 | no (NTT encode + Merkle) |
//! | 8-slot zero-check (build + sum-check) — **4 slots since `issue-11`, below** | 1.42 | no |
//! | LogUp proper (2 slots then — **4 since `s_max` was committed**, see below) | 1.61 | no |
//! | column openings | 0.32 | **yes** |
//!
//! The ratio is contention-sensitive because the reveal arm is a tight parallel
//! row loop and gains more from a quiet box: the earlier `T = 40`, heavily
//! contended pair read 0.108 µs against 7.36 µs, i.e. **68×**. Both ends of
//! 68–98× are two orders of magnitude from the plan.
//!
//! FIXED, per LogUp instance and independent of `N` — **the paragraph that used
//! to be here said ~5 s and called a per-block instance unshippable. It was
//! right about the number and wrong about the conclusion: 95.5 % of that 5 s was
//! waste, not structure.** `306384e` + `1d5600c`, MEASURED on the
//! same harness at the same shape, `RAYON_NUM_THREADS = 4`:
//!
//! | per block | before | after | |
//! |---|---:|---:|---:|
//! | `ccl.logup.mult` | 1 754.4 ms | 91.5 ms | 19.2× |
//! | `ccl.logup.rhs_sum` | 1 269.4 ms | 7.2 ms | 175× |
//! | `ccl.logup.absorb` | 471.5 ms | 16.7 ms | 28.3× |
//! | `cwexp.table_build` | 241.9 ms | 94.5 ms | 2.56× |
//! | **`bkt.cwexp` (whole block)** | **3 914.5 ms** | **408.1 ms** | **9.59×** |
//! | per head, 4 blocks | 13 903.9 ms | 1 522.6 ms | 9.13× |
//! | peak RSS, whole run | 3 194 MB | 680 MB | 4.70× |
//!
//! The nine phases that were NOT touched moved +9 % over the same window, which
//! is this box's contention spread and is the control.
//!
//! What remains fixed is ~200 ms/block — three bandwidth-bound streams over the
//! `34 078 720`-entry table (`table_build` materialises it, `multiplicities`
//! streams it, `absorb`/`rhs_sum` scan `m`). Removing the last of it needs the
//! table to stop being a `Vec` and become an index closure, which is an
//! interface change through `prove_logup_virtual`. **One model-wide instance is
//! now a 2× preference, not a 19× necessity.**
//!
//! The `272 629 760 B` of multiplicities is unchanged AS A VECTOR but is no
//! longer what the transcript sees: the absorb takes the ≤ `2^18` nonzero
//! `(index, count)` pairs, so the FS image of that term fell ~130× and a wire
//! encoding can do the same. The `[PROOFCSV]` census below still counts
//! `len·8` and therefore still overstates it.
//!
//! Bytes, from this tree's own `[PROOFCSV]` wire census, `T = 241` on both arms:
//!
//! | quantity | reveal | committed, ONE batched instance |
//! |---|---|---|
//! | `L=2` `wide_exp` bucket (wire) | 24 043 560 B | 945 850 496 B (**39.3×**) |
//! | `L=2` whole proof (wire) | 646 288 250 B | 1 568 095 186 B (**2.43×**) |
//! | `L=4` `wide_exp` bucket (wire) | 48 630 064 B | 1 619 071 232 B (**33.3×**) |
//! | `L=4` whole proof (wire) | 1 301 633 978 B | 2 872 075 146 B (**2.21×**) |
//!
//! The committed column is `272 629 760` fixed plus `10 519 074` of Ligero
//! openings per head-instance (64 of them at `L=2`, 128 at `L=4`); the ratio
//! falls with scale only because the fixed term amortises. That openings term is
//! **3.00×** its `T = 40` value, which is where the whole 20.7×→39.3× move comes
//! from. The `wide_exp` bucket itself is T-INDEPENDENT — it is the reveal, not
//! Ligero — and both reveal rows reproduce the pre-`T=241` census exactly, which
//! the whole-proof rows do not.
//!
//! Prove, same shapes: the reveal `wide_exp` is ~1.0 s of `L = 4`'s 64.26 s
//! prove-only; the committed arm is `5 + 96.5 = 101.5` s, taking the whole prove
//! to **2.6×**.
//!
//! Name the quantity or it is not a number: `core` (argument payload, EXCLUDING
//! every Ligero opening), `structural` (`+ LigeroProofExt::proof_bytes()`), FS
//! image (whole-proof **1.585×** the wire) and wire are four different things
//! here as everywhere, and the documented spread between them is 104× / 106.4×.
//!
//! **This contradicts the plan of record**, which had prove CLOSING at +6.9 %
//! (`1248 − 929 + 1015 s`) — i.e. the committed arm at ~1.09× the reveal arm it
//! replaces. Measured, it is 68–98× on the marginal, and the gap is not
//! contention or T: normalising every primitive to the box-measured rates (23.4
//! ns/column-element, 188.8 ns/slot-element) moves both arms together, and 92.5 %
//! of the committed marginal does not depend on T at all. Bytes not closing was
//! expected; **prove not closing was not.**
//!
//! # WHERE A RE-PRICING WOULD HAVE TO LOOK — not attempted here
//!
//! Two slots is already the floor, so the slot count is not the lever. The LogUp
//! proper is 38 % of the marginal; the other 55 % is **8 committed columns and an
//! 8-slot zero-check**, and that is the surface. Three observations, in the order
//! I would test them:
//!
//! 1. **`t0` and `e` are the two columns the design could plausibly lose.** `e`
//!    exists only so the exp claim and the denominators open against something
//!    linear; `t0` only so the pair lookup has a second component. Making `e`
//!    virtual costs one degree-3 sum-check and saves a commit plus two openings —
//!    plausibly a wash, and worth one measurement rather than an argument.
//! 2. **The zero-check was 8 slots because six constraint slots padded to a
//!    power of two — it is 4 now**; see the section below. Four of the six exist
//!    only for `att` and `mm`. Revealing the per-row attained index instead of
//!    committing `att` removes a column and three constraints for `O(S)` bytes —
//!    but it publishes the attention argmax per row, which is a privacy
//!    regression in the one dimension this whole change exists to improve. That
//!    is a product call, not an optimisation.
//! 3. **The cost skeleton the +6.9 % came from costed 5 data columns and no
//!    stacked zero-check at all** (`src/bin/wexp_costing.rs`, `Layout::data_cols`).
//!    A skeleton that omits the arithmetic half is a FLOOR, and its own doc says
//!    so. The gap between 5 columns / 1 sum-check and 8 columns / 8 slots is most
//!    of the discrepancy, and it is not obviously removable — the constraints are
//!    what make the argument sound.
//!
//! # THE TWO DEGREE-1 SLOTS ARE DISCHARGED BY OPENING — `N_ZC_SLOTS` 8 → 4
//!
//! `DISCHARGE_FLOOR.md` §9.4's second lever, built. Six constraint slots padded
//! to eight; two of them had `g = 1`, so their contribution to the stacked sum
//! is a fixed linear combination of MLE evaluations and needs no sum-check at
//! all. Four remain, four is already a power of two, and the stack loses a
//! variable: `n_vars + 3` rounds over `8n` become `n_vars + 2` over `4n`.
//! [`D1_OPENS`] carries the arithmetic and the two points.
//!
//! **What the verifier now checks, and where each value comes from.** The
//! discharge moves two summands out of the sum-check and into its TARGET; the
//! scalar equation is the same one, so the claim does not move.
//!
//! | discharged slot | the verifier checks | the value comes from |
//! |---|---|---|
//! | `ν4·e + ν1·(zm − 1)`, weighted `eq(τ,·)` | `ν4·ẽ(τ) + ν1·(z̃m(τ) − 1)`, subtracted from the target | two `verify_ext` openings of `col_comms[C_E]` and `col_comms[C_ZM]` at `τ` |
//! | `att + ν6·e`, weighted `eq(θ, row(·))` | `2^n_col_vars·(ãtt + ν6·ẽ)(½,…,½, θ)`, subtracted from the target | two `verify_ext` openings of `col_comms[C_ATT]` and `col_comms[C_E]` at the row point |
//!
//! Neither value is HANDED. `τ` and `θ` are squeezed by [`prover_challenges`]
//! after [`absorb_statement`] has bound all eight column roots; the column half
//! of the row point is the CONSTANT `½` (summing a multilinear over a variable
//! is twice its value there); and each of the four openings is checked against
//! its commitment before [`d1_value`] folds it into the target. The openings are
//! emitted BEFORE the sum-check on both sides, so the rounds they feed are
//! squeezed from a transcript that already contains them.
//!
//! Two independent bindings, both executed. The forgery that isolates the
//! opening check is the TARGET-PRESERVING one — move `ẽ(τ)` by `δ` and `z̃m(τ)`
//! by `−δ·ν4/ν1` and the target is bit-identical —
//! `a_forged_degree1_opening_at_tau_is_refused` and
//! `a_forged_degree1_row_opening_is_refused` execute both, and both survive the
//! mutation that neuters `verify_ext`'s verdict, because a forged value also
//! truncates the transcript. Under the mutant that keeps the transcript exact
//! and only hands the value over, both fail. Read the note on
//! `committed_wide_exp::tests::forge_and_refuse`.
//!
//! **MEASURED, both binaries back to back in one 27-second window**, 2026-09-03,
//! `cwexp_ab {9,8} 6 2`, `RAYON_NUM_THREADS=4`, `ZKML_PROFILE=1`, min-of-2, the
//! MARGINAL being the 9-cover minus the 8-cover over 264 192 covered positions.
//! Logs:
//! `full_zkp_training@1574b859:cpu/logs/discharge_floor/zcslots_before_2026-09-03.log`
//! and `full_zkp_training@1574b859:cpu/logs/discharge_floor/zcslots_after_2026-09-03.log`.
//!
//! | marginal, ns/covered position | 8 slots | 4 slots | Δ |
//! |---|---:|---:|---:|
//! | `cwexp.zerocheck` (`prove3_ext`) | 429.0 | 222.0 | −207.0 |
//! | `cwexp.zc_build` | 311.6 | 187.8 | −123.9 |
//! | **zero-check, build + sum-check** | **740.6** | **409.8** | **−330.8 (1.81×)** |
//! | `cwexp.col_open` (16 → 20 openings/block) | 168.5 | 229.6 | **+61.1** |
//! | **net** | | | **−269.7** |
//!
//! The two costs are reported UNNETTED on purpose: re-price the `+61.1` at a
//! different query count and the net moves with it. §9.4 said the zero-check
//! would HALVE and the openings would cost `+82`; measured, 1.81× and `+61.1`.
//! Against the same-quantity denominator measured on the same binaries — the
//! witness-scaled leaves, `1 953.1 ns/position` — this is **−13.8 %**, so
//! §9.4's `−12.2 %` holds as a share. Its absolute `−445 ns` does not, and could
//! not: the `3 634` it was derived from is 1.86× this tree's rate.
//!
//! Proof bytes: `core_bytes` is **byte-identical**, because the four extra
//! terminal values (`4 × 16 B`) exactly cancel the sum-check round the
//! zero-check no longer runs (`4 × 16 B`); structural grows by the four Ligero
//! openings per block, `+1 666 395 B` on `1 101 036 498 B`, **+0.151 %**, from
//! the same two logs named above.
//!
//! # A SOUNDNESS GAP THIS FORM INTRODUCED: the λ-fold was 39 bits — CLOSED 2026-09-02
//!
//! Slot 0 folds the pair `(lo, t0)` as `lo + λ·t0` against a table of `2^25`
//! rows, with λ in the BASE field. A wrong pair lands in the table with
//! probability `|table|/p = 2^25/2^64 = 2^-39`. **That is per element AND
//! argument-level — the earlier "over `2^27` elements that is `2^-12`" here was a
//! union in the wrong direction**, since the LogUp forces every element into the
//! table and a K-forgery prover needs an INTERSECTION of bad-λ sets, not a union;
//! see the derivation at `committed_cast_logup.rs` and the executed
//! `many_forgeries_are_conjunctive_so_the_bound_does_not_scale_with_n`.
//! `committed_cast_lean`'s Fold slot has the same shape but a smaller merged table
//! (`2^16` rows MEASURED, not the 256-row alphabet), hence `2^-48` — the
//! 2-position form's whole point, one big table, is what costs the 9 bits. The fix
//! is a λ drawn in
//! `GF(p²)`, which needs an extension-valued twin of `prove_logup_virtual`;
//! `multiplicities_ext` and `rhs_sum_ext` already exist, the virtual prover does
//! not.
//!
//! **CLOSED.** `prove_logup_virtual_ext` / `verify_logup_virtual_ext` landed and
//! this module uses them: λ and μ are full `challenge_goldilocks2` squeezes, the
//! merged table and the looked-up column are GF(p²)-valued, and the bound is
//! **2^-103**. The bad-λ set does not shrink — every root is a quotient of
//! base-field differences and stays in GF(p) — it is the field λ is drawn from
//! that grows by `p`. Both halves are executed in
//! `zkml_proto::committed_cast::lambda_fold_gate`, and
//! `the_pair_fold_challenge_is_extension_valued` guards against a partial revert.
//!
//! **MEASURED cost**, `examples/cwexp_ab.rs` run as `cwexp_ab 9 6 2`,
//! `RAYON_NUM_THREADS=4`,
//! `ZKML_PROFILE=1`, 22-core laptop, the real `n_s_vars = 9` causal cover:
//! committed prove **16 187.7 -> 21 609.9 ms per head, +33.5 %**; `core_bytes`
//! **IDENTICAL** (1 090 541 424 B — the multiplicity vector is the only
//! table-sized proof object and it is `u64` counts either way); structural
//! +4 426 B on 1.101 GB, **+0.0004 %**. The whole delta is in three
//! table-sized leaves: the multiplicity probe (`u128` key, 2x table memory)
//! +57 %, the public absorb (2x field elements) +67 %, the table build (2x
//! muls) +38 %. `rhs_sum` did not move — it was already ext arithmetic.
//!
//! That +33.5 % is charged against a shape where **97 % of the prove is the
//! 34 M-entry table**, re-walked per block; the "one model-wide LogUp instance"
//! item below amortises exactly those three leaves, so the ext fold's share
//! shrinks with the fix that is already planned.
//!
//! **RE-MEASURED 2026-09-02 AFTER THE MERGE — the +33.5 % does not hold as
//! built, and the fold is not what costs the difference.** `DISCHARGE_FLOOR.md`
//! §10, three arms in one window. Against `dischargeopt-0901`'s `O(|table|)`
//! levers the ext fold costs **7.59×** (1 069.1 → 8 114.1 ms/head), not
//! +33.5 %: the base-λ arm got both levers and the ext twins got neither, so
//! `rhs_sum_ext` still pays a 34 M-wide batch inversion that is ≥ 99.2 % zeros
//! (+8 608 ms) and `absorb_logup_public_ext` still hashes the whole table
//! (+5 112 ms). Those two are **96.8 % of the gap**. The fold's own cost is the
//! +375 ms on `table_build`.
//!
//! Two corrections to the paragraph above, both `[M]`: the multiplicity probe
//! did **not** cost +57 % once `count_by_witness` indexes the witness instead of
//! the table — it is 1 074.8 → 959.2 ms, slightly FASTER — and `rhs_sum` very
//! much did move, because the base twin stopped being dense and the ext one did
//! not.
//!
//! **BOTH TWINS PORTED 2026-09-03 and the `[D]` held.** `DISCHARGE_FLOOR.md`
//! §10.4, control and treatment back to back in one window,
//! `examples/cwexp_ab.rs` at `cwexp_ab 9 6 2`: `bkt.cwexp`
//! **16 652.3 → 2 665.6 ms per head** (6.29×) against a predicted 2 774;
//! `ccl.logup.rhs_sum` 8 864.2 → 38.5, `ccl.logup.absorb` 5 308.8 → 82.5, peak
//! RSS 2 525 → 1 350 MB. The extension fold therefore costs **+24.6 %** over
//! the base-λ arm, not 7.59× — which is the +33.5 % this doc opened with,
//! finally measured on an implementation that matches it. `core_bytes`
//! IDENTICAL; structural −6 042 B on 1.101 GB, Ligero query indices landing
//! differently under the changed transcript.
//!
//! What is left is `ccl.logup.mult` + `cwexp.table_build`, **77 % of the
//! remaining per-block prove**, and both are exactly what the model-wide LogUp
//! instance below amortises.
//!
//! # WIRED, BEHIND A DEFAULT-OFF FLAG — 2026-09-03
//!
//! **`ZKML_COMMITTED_WIDE_EXP=1` puts this argument on the production sound
//! inference path.** [`committed_wide_exp_on`] is read by
//! `resident::attn::sound`'s prover and verifier alike; with it off, not one byte
//! and not one Fiat–Shamir absorb moves (all six `fs_transcript_fingerprint_
//! golden*` are green, and the argument is not on the wire at all). With it on,
//! `prove_attn_half_sound` / `verify_attn_half_sound` prove and verify the
//! committed arm end to end, gated by
//! `a_softmax_normalizer_that_is_not_the_exp_row_sum_is_refused`, which now runs
//! BOTH arms and refuses the denominator forgery in each.
//!
//! Two of the three items the old "NOT WIRED" note listed are done:
//!
//! * the ext-valued fold — **landed**, `2^-103`, see above;
//! * the cover's whole-matrix exp claim re-plumbed onto per-block openings —
//!   **landed**, `resident::attn::sound::block_subpoint`. The `s × s` exp matrix is
//!   the disjoint sum of its cover blocks, so `E_full(pt) = Σ_b w_b · E_b(sub_b)`
//!   with `w_b` and `sub_b` both DERIVED from the point and the cover. That
//!   replaces the reveal path's dense `eval_base_at_ext` over a reconstructed
//!   `e_pub`, which cannot exist once the matrix is committed.
//!
//! **The third is not, and it is the expensive one.** The LogUp instances are
//! still PER BLOCK — one `2^25`-entry table built, streamed, absorbed and
//! inverted per block per head per layer. `DISCHARGE_FLOOR.md` §10.3: at the
//! shipping `2^-103` fold a per-block arm costs **7.59×** the base-λ arm the
//! 36.4× / 25.2× / 4.0–6.5× ladder was measured on, and §9.1's rider says the
//! fraction-tree route cannot be run per-block at all. **So a wired measurement
//! taken today is an upper bound on the per-block regime, not a point on that
//! ladder** — quote it as such. The two `_ext` twins §10.1 names
//! (`rhs_sum_ext`, `absorb_logup_public_ext`, 96.8 % of the gap) **are no longer
//! the dense forms** — they were ported on `exttwins-0903` and merged before
//! this branch, taking the sound arm from 8 310.4 to 1 321.5 ms/head. So a
//! wired per-block measurement taken today already has that win in it, and the
//! residue is `ccl.logup.mult` + `cwexp.table_build` — the per-instance table,
//! which only model-wide batching removes.
//!
//! **THE ARGUMENT IS ON THE WIRE — `wire::VERSION` 10, 2026-09-03.** This
//! paragraph used to say it was not, and that "an ON run verifies in process
//! only" was the reason this was a measurement flag rather than a shippable
//! one. [`CommittedWideExpProof`] now has a `ProofWire` impl in
//! `crate::proof_wire`, `HeadProof::wide_exp_c` round-trips, and
//! `tests/out_of_process_verify.rs::
//! the_committed_wide_exp_arm_verifies_out_of_process` proves under the flag,
//! writes a `.zkp`, and gets `VERIFIED` out of a second process holding an
//! independently derived `.zkexp`. `zkml-verifier`'s `VERSION_BREAKS[9]`
//! carries the classification. **`wire::VERSION` 11 since**, when `s_max` left
//! the wire; that test still passes, so the arm is still shippable and the round
//! trip still ends at a verdict.
//!
//! The per-block LogUp instance above — a COST item, not a shippability one —
//! **has a second arm since `wire::VERSION` 22**: [`wexp_ftree_on`] discharges
//! the same merged lookup through the LogUp-GKR fraction tree, which COMMITS the
//! `|table|`-row multiplicity vector instead of publishing it. That is 74.6× off
//! the lookup sub-term's bytes and 60× off the family's, and it is 24× ON to
//! prove: the LogUp arm is sparse in the multiplicities on both sides and a
//! fraction tree cannot be. `DISCHARGE_FLOOR.md` §8.11.6 has both halves and the
//! reason neither is an implementation defect.
//!
//! What is still open is that WHICH ARM RAN — of either pair — is read from the
//! environment on both sides rather than from the auditor's file. The screen at
//! `resident/attn/sound.rs:872` and [`WexpLookup`]'s own screen in
//! [`verify_committed_wide_exp`] make a mismatch a refusal in both directions,
//! never an accept, so no proof is misread; an auditor whose shell disagrees
//! with the prover's simply gets no verdict.

use crate::committed_cast_lean::{eq_weights_ext, lift};
use crate::committed_cast_logup::{verify_logup_virtual_ext, LogupInstVirtual};
use crate::goldilocks::{challenge_goldilocks2, Goldilocks as B, Goldilocks2 as E};
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt};
use crate::logup_ftree_verify::{
    verify_ftree_shared, verify_ftree_virtual, FTreeSharedTableProof, FTreeSideProof,
    FTreeVirtualProof, SHARED_ALPHA_INSTANCES,
};
use crate::matmul::EvalClaim;
use crate::stark::wide_exp_ext::is_masked;
use crate::sumcheck_ext::{verify3_ext, Sumcheck3ExtProof};
use crate::transcript::Transcript;
use crate::wide::pow2;
use crate::wide_exp::{WideExpConfig, WideExpTables};
use ark_ff::{One, Zero};

/// **The allocation ceiling on the tabulated exp table** — the SAME constant the
/// digit tables are bounded by, because it answers the same question: how much
/// table may a prover-supplied `cfg` make an auditor build?
///
/// [`TabExp::new`] materialises `2^live_delta_bits` `u64`s, and `live_delta_bits`
/// is a function of a config that — at the LM-head sites — is sized from PRIVATE
/// data and therefore written by the prover. `frac_bits = 62` puts the underflow
/// point past `2^62`: a ~100-byte config asking an auditor for exabytes.
///
/// Read [`crate::wide_exp::WIDE_EXP_MAX_TABLE_ENTRIES`] for what the number is
/// and why 2^25 is where it sits. Two constants for one question is the sibling
/// divergence `GATE_DISCIPLINE.md` §6 is about, so this is an alias, not a second
/// decision — and the `d_head = 256` head shape, whose underflow point is 26
/// bits, is REFUSED here rather than silently sized.
pub use crate::wide_exp::WIDE_EXP_MAX_TABLE_ENTRIES as MAX_TABULATED_ENTRIES;

/// **Does this process run the COMMITTED wide-exp instead of the reveal?**
/// `ZKML_COMMITTED_WIDE_EXP`, **default off = the reveal everywhere**, i.e.
/// exactly what ships today.
///
/// Class `S` in `FLAGS.md`: it changes WHAT IS PROVEN. A prover and a verifier
/// that disagree produce and expect different proof SHAPES, and the arity
/// screens in `resident::attn::sound` refuse across the mismatch before any
/// arithmetic runs — the same contract [`crate::cast::committed_cast_version`]
/// has.
///
/// **VALUE-parsed, and it panics on anything else.** A presence-only read
/// (`var_os(..).is_some()`) would turn the argument ON at
/// `ZKML_COMMITTED_WIDE_EXP=0`, which is incident 1 of `FLAGS.md` and the reason
/// `a_presence_only_read_is_registered_in_the_table` exists. Reading an
/// unrecognised value as "off" would be the quieter version of the same defect:
/// a run believing it measured the committed arm when it measured the reveal.
pub fn committed_wide_exp_on() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(o) = CommittedWideExpOverride::get() {
        return o;
    }
    match crate::privacy_profile::var("ZKML_COMMITTED_WIDE_EXP") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "" | "0" => false,
            "1" => true,
            other => panic!(
                "ZKML_COMMITTED_WIDE_EXP={other:?} is not a known setting (expected 0 or 1)"
            ),
        },
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static CWEXP_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`committed_wide_exp_on`]. RAII —
/// dropping it restores the environment's answer.
///
/// Thread-local rather than `set_var` because the suite runs in parallel and an
/// environment mutation is process-global: two tests disagreeing about the
/// protocol would be a flake, not a failure. Same precedent as
/// `cast::CommittedCastOverride`.
#[cfg(any(test, feature = "test-support"))]
pub struct CommittedWideExpOverride(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl CommittedWideExpOverride {
    pub fn on(v: bool) -> Self {
        let prev = CWEXP_OVERRIDE.with(|c| c.replace(Some(v)));
        CommittedWideExpOverride(prev)
    }
    pub(crate) fn get() -> Option<bool> {
        CWEXP_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for CommittedWideExpOverride {
    fn drop(&mut self) {
        CWEXP_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// **Does the committed wide-exp discharge its merged lookup through the
/// FRACTION TREE instead of the committed-helper LogUp?** `ZKML_WEXP_FTREE`,
/// **default off = the LogUp arm**, i.e. exactly what `DISCHARGE_FLOOR.md`
/// §11.1 measured at 2 731× the reveal's bytes at the toy shape.
///
/// The THIRD and last of the reveal families to get a tree arm, and the one with
/// the most to gain: the LogUp arm publishes a `|table|`-row multiplicity vector
/// **per causal block per head per layer**, and `|table|` here is
/// `2^live_delta_bits + 2^hi_bits` — `2^25 + 2^hi` at the production attention
/// config, i.e. **268 MB of `u64` per block**. The cast's and the requant's
/// tables are `2^19`-`2^21` and model-wide; this one is six orders of magnitude
/// of wire per block. The tree ships a 32-byte root and one opening instead.
///
/// Class `S` in `FLAGS.md`, for the reason [`crate::committed_requant::
/// requant_ftree_on`] and [`crate::committed_cast_lean::cast_ftree_on`] are: it
/// changes the proof SHAPE, so a prover and a verifier that disagree are running
/// different protocols. [`verify_committed_wide_exp`] therefore REFUSES a proof
/// whose arm is not the one this flag selects, rather than accepting whichever
/// arm the prover shipped — a prover-chosen argument is a downgrade channel even
/// when both arms are sound. **Inert unless [`committed_wide_exp_on`]**: the
/// reveal arm has no lookup.
///
/// **VALUE-parsed, and it panics on anything else.** A presence-only read
/// (`var_os(..).is_some()`) would turn the tree ON at `ZKML_WEXP_FTREE=0`, which
/// is incident 1 of `FLAGS.md`.
///
/// **Read ONCE, on the calling thread, before any parallel work.** Rayon does
/// not propagate thread-locals — `TabExp::pair_table` is a `par_iter` two lines
/// from the read — so a read inside a parallel body would see the default and a
/// run could believe it measured the tree while it measured the helper.
/// `committed_wide_exp::tests::the_wexp_ftree_arm_survives_the_parallel_region`
/// is the gate.
pub fn wexp_ftree_on() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(o) = WexpFtreeOverride::get() {
        return o;
    }
    match crate::privacy_profile::var("ZKML_WEXP_FTREE") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "" | "0" => false,
            "1" => true,
            other => {
                panic!("ZKML_WEXP_FTREE={other:?} is not a known setting (expected 0 or 1)")
            }
        },
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static WEXP_FTREE_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`wexp_ftree_on`]. RAII, and
/// thread-local for the reason [`CommittedWideExpOverride`] records: the suite
/// runs in parallel and an environment mutation is process-global.
#[cfg(any(test, feature = "test-support"))]
pub struct WexpFtreeOverride(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl WexpFtreeOverride {
    pub fn on(v: bool) -> Self {
        let prev = WEXP_FTREE_OVERRIDE.with(|c| c.replace(Some(v)));
        WexpFtreeOverride(prev)
    }
    pub(crate) fn get() -> Option<bool> {
        WEXP_FTREE_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for WexpFtreeOverride {
    fn drop(&mut self) {
        WEXP_FTREE_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// **Does the layer share ONE α — and therefore ONE table side — across every
/// causal block of every head?** `ZKML_WEXP_SHARED_ALPHA`, **default off**.
///
/// Decision Q1 of `full_zkp_training@8ce4b36f:cpu/docs/findings/exp-chain-lookup.md` §5/§7, authorised
/// 2026-09-17. The fraction tree's table side is `O(|table|)` **per lookup
/// instance**, and there is one instance per causal block because α is squeezed
/// per block: `arg.ftree.gkr` 5.9 s + `arg.ftree.mcommit` 2.9 s over `2^26`
/// leaves, `2 048` times per reference proof (`DISCHARGE_FLOOR.md` §8.11.6).
/// LogUp/ftree is LINEAR in the witness multiset, so `B` blocks over the same
/// table are one identity with `B` witness sides and ONE table side — see
/// [`crate::logup_ftree_verify::verify_ftree_shared_with`] for the statement, the
/// soundness bound and why a block cannot borrow another's multiplicity.
///
/// **Scope: PER LAYER, i.e. per attention half.** `B = 4 blocks × 32 heads =
/// 128` at reference, so the table side is paid **16× per proof instead of
/// 2 048×**. Per-proof scope (`B = 2 048`) would need every layer's wide-exp
/// columns resident at once, which the checkpointed prover recomputes per layer;
/// it is priced in the finding, not built.
///
/// **What it costs is MEMORY, not a reveal.** α must be squeezed after EVERY
/// block's column roots, so the whole layer's committed columns (and their
/// Ligero prover states) exist at once — `≈ 43.0 GiB / 16 ≈ 2.7 GiB` of `rho`
/// per layer at reference. `DISCHARGE_FLOOR.md` §12's refusal read that
/// retention as "exactly the 43.0 GiB reveal"; it is not, and that conflation is
/// what Q1 settles: prover-side bytes are not `.zkp` bytes.
///
/// Class `S` in `FLAGS.md` for [`wexp_ftree_on`]'s reason, and **it only exists
/// on the tree arm** — there is no table side to share on the LogUp arm, whose
/// per-block cost is the multiplicity vector it publishes. Asking for it without
/// the tree is a PANIC, not a silent downgrade: a run believing it measured the
/// shared arm while it measured the per-block one is the comparability trap.
///
/// **VALUE-parsed, and it panics on anything else** ([`committed_wide_exp_on`]'s
/// reason). **Read ONCE on the calling thread before any parallel work**, for
/// [`wexp_ftree_on`]'s reason; `the_shared_alpha_arm_survives_the_parallel_region`
/// is the gate.
pub fn wexp_shared_alpha_on() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    let on = match WexpSharedAlphaOverride::get() {
        Some(o) => o,
        None => wexp_shared_alpha_var(),
    };
    #[cfg(not(any(test, feature = "test-support")))]
    let on = wexp_shared_alpha_var();
    assert!(
        !on || wexp_ftree_on(),
        "ZKML_WEXP_SHARED_ALPHA=1 needs ZKML_WEXP_FTREE=1: the shared arm shares the fraction \
         tree's TABLE SIDE, and the LogUp arm has none to share. Falling back to the per-block \
         arm here would be a silent arm swap, which is the comparability trap FLAGS.md exists for."
    );
    on
}

fn wexp_shared_alpha_var() -> bool {
    match crate::privacy_profile::var("ZKML_WEXP_SHARED_ALPHA") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "" | "0" => false,
            "1" => true,
            other => panic!(
                "ZKML_WEXP_SHARED_ALPHA={other:?} is not a known setting (expected 0 or 1)"
            ),
        },
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static WEXP_SHARED_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`wexp_shared_alpha_on`]. RAII, and
/// thread-local for the reason [`CommittedWideExpOverride`] records.
#[cfg(any(test, feature = "test-support"))]
pub struct WexpSharedAlphaOverride(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl WexpSharedAlphaOverride {
    pub fn on(v: bool) -> Self {
        let prev = WEXP_SHARED_OVERRIDE.with(|c| c.replace(Some(v)));
        WexpSharedAlphaOverride(prev)
    }
    pub(crate) fn get() -> Option<bool> {
        WEXP_SHARED_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for WexpSharedAlphaOverride {
    fn drop(&mut self) {
        WEXP_SHARED_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// **`ZKML_WEXP_FUSED` — ONE Ligero commitment per ARITY per block, and ONE
/// batched opening each.** Class `S`, default 0, needs
/// `ZKML_COMMITTED_WIDE_EXP=1`.
///
/// # What it buys, measured
///
/// `examples/ligero_aspect_probe -- layer` `[M]`, at `T = 342`, the real
/// `lc_split` and the real per-block opening census (24 element-arity openings
/// at 6 distinct points + 5 row-arity at 2): one reference layer's committed
/// wide-exp openings under a private profile are **2 713 859 840 B as built**
/// and **293 786 976 B fused — 9.24× SMALLER**. At `L = 16` that is the bucket
/// `full_zkp_training@8ce4b36f:cpu/docs/findings/polylog-pcs.md` §4 prices: **43.42 GB → 4.70 GB**.
///
/// # Why BOTH levers or neither
///
/// The same probe measures **fusing alone as a 3.6× REGRESSION**. A claim on
/// slot `s` at `z` is a claim on the fused column at `[z ‖ bin(s)]`
/// ([`fused_point`]), so two slots claimed at the SAME `z` are two DISTINCT
/// fused points and cannot share an opening: fusing without batching keeps all
/// 29 openings and pays each at the fused width. The `√M` Ligero gives for
/// fusing `M` columns is only collected once the opening COUNT drops to one,
/// which is [`crate::resident::reduce::verify_batch_claims`]'s job. There is no
/// intermediate increment worth landing, and this flag turns on both halves.
///
/// # Why TWO commitments and not one
///
/// The two arities are two HIDING CLASSES, and one Ligero matrix has one pad.
/// The `s_max` limbs are rebuilt `with_hiding` under any private profile
/// ([`sm_n_vars`]); the element-arity fusion hides only when
/// `ZKML_HIDE=activations` is asked for as well
/// ([`wexp_activations_hide_on`], [`fused_col_hides`]) — before 2026-09-21 it
/// was OPEN unconditionally, and this flag deliberately did not get to change
/// that. Fusing across the two would make the narrower decision the wider
/// one's hostage. Measured, the split is also SMALLER at this granularity
/// (9.24× against 8.05×): each arity pads to its own power of two.
///
/// # Scope: PER BLOCK
///
/// Per LAYER is 92.0× `[M]` and needs every block's columns resident and one
/// claim sink threaded through `resident::attn::sound`'s phase structure — the
/// same retention question [`wexp_shared_alpha_on`] raises, one order larger.
/// The per-block arm is the same layout, the same claim points and the same
/// batch, at a granularity that needs no cross-block plumbing.
///
/// **VALUE-parsed, and it panics on anything else** ([`committed_wide_exp_on`]'s
/// reason). **Read ONCE on the calling thread before any parallel work**, for
/// [`wexp_ftree_on`]'s reason;
/// `the_fused_arm_survives_the_parallel_region` is the gate.
pub fn wexp_fused_on() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    let on = match WexpFusedOverride::get() {
        Some(o) => o,
        None => wexp_fused_var(),
    };
    #[cfg(not(any(test, feature = "test-support")))]
    let on = wexp_fused_var();
    assert!(
        !on || committed_wide_exp_on(),
        "ZKML_WEXP_FUSED=1 needs ZKML_COMMITTED_WIDE_EXP=1: there is nothing to fuse on the \
         REVEAL arm, which commits no column at all. Falling back silently would be a run that \
         believes it measured the fused arm while it measured the reveal."
    );
    on
}

fn wexp_fused_var() -> bool {
    match crate::privacy_profile::var("ZKML_WEXP_FUSED") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "" | "0" => false,
            "1" => true,
            other => {
                panic!("ZKML_WEXP_FUSED={other:?} is not a known setting (expected 0 or 1)")
            }
        },
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static WEXP_FUSED_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`wexp_fused_on`]. RAII, and
/// thread-local for the reason [`CommittedWideExpOverride`] records.
#[cfg(any(test, feature = "test-support"))]
pub struct WexpFusedOverride(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl WexpFusedOverride {
    pub fn on(v: bool) -> Self {
        let prev = WEXP_FUSED_OVERRIDE.with(|c| c.replace(Some(v)));
        WexpFusedOverride(prev)
    }
    pub(crate) fn get() -> Option<bool> {
        WEXP_FUSED_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for WexpFusedOverride {
    fn drop(&mut self) {
        WEXP_FUSED_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// **`ZKML_HIDE=activations` — THE ACTIVATION HIDING CLASS, and it exists only
/// under the fusion.** Since 2026-10-02 (issue #99) the class is the STATEMENT
/// bit `HidingPolicy::ACTIVATIONS`, set by every private bundle and threaded on
/// `AttnPublic::hide_activations`; this function is now only the block-level
/// TEST hook (see its body). The history below is why the class exists.
///
/// # What it closes
///
/// The committed wide-exp's eight ELEMENT-ARITY columns (`col_comms`) are the
/// largest committed ACTIVATION family in the tree, and they are OPEN: every
/// opening ships `v = eq_rowᵀ·M` in the clear (channel B) and `T` queried
/// columns of `Enc(M)` (channel C), on a matrix whose rows are the exponent,
/// the two `rho` limbs, the mask and the multiplicity of one causal block —
/// activations of the PROMPT. `full_zkp_training@8ce4b36f:cpu/docs/findings/activation-commitment-hiding.md`
/// §2.2 prices the leak per proof and §6.2 leaves the decision open by name.
/// With this class set the fusion is committed `with_hiding`, so its ONE
/// batched opening carries the `K·T` pad and the fresh mask row every other
/// hiding opening carries.
///
/// # Why it REFUSES without [`wexp_fused_on`]
///
/// §6.2 declined the per-column version, and the reason is arithmetic rather
/// than taste: as built the family is EIGHT commitments serving 29 openings, so
/// hiding it is eight pads and 29 mask rows per block — the +13 % path. Fused it
/// is ONE pad on ONE matrix and ONE mask row per block. The two are not the same
/// decision at two granularities, they are different decisions, and only the
/// second was taken — so asking for the class without the fusion is refused BY
/// NAME rather than served at a price nobody approved.
///
/// # Why the `s_max` fusion stays a SEPARATE commitment
///
/// [`wexp_fused_on`]'s "why two commitments": one Ligero matrix has one pad, and
/// the `s_max` limbs hide off `private` ALONE ([`sm_n_vars`] — the one family
/// ONE honest proof over-determines) while these hide only when this class is
/// asked for as well. Fusing the two would make the narrower decision the wider
/// one's hostage, which is exactly the byte-flag coupling `wexp_fused_on`
/// refuses to make.
///
/// **Read ONCE, at stage time, and carried on the staged token** — for
/// [`wexp_ftree_on`]'s reason.
pub fn wexp_activations_hide_on() -> bool {
    // **NO LONGER READ FROM `ZKML_HIDE`** (issue #99, 2026-10-02). The class is
    // the statement bit `HidingPolicy::ACTIVATIONS`, threaded to the model path
    // on `AttnPublic::hide_activations`; an environment read here is exactly
    // what no `--expect` auditor could reproduce. What is left is the per-block
    // TEST hook the block-level entry points (`prove_from_witness` /
    // [`verify_committed_wide_exp`]) take their class from, and `false` in a
    // production build, where only the model path hides this column.
    #[cfg(any(test, feature = "test-support"))]
    return WexpActHideOverride::get().unwrap_or(false);
    #[cfg(not(any(test, feature = "test-support")))]
    false
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static WEXP_ACTHIDE_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`wexp_activations_hide_on`]. RAII,
/// and thread-local for the reason [`CommittedWideExpOverride`] records.
#[cfg(any(test, feature = "test-support"))]
pub struct WexpActHideOverride(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl WexpActHideOverride {
    pub fn on(v: bool) -> Self {
        let prev = WEXP_ACTHIDE_OVERRIDE.with(|c| c.replace(Some(v)));
        WexpActHideOverride(prev)
    }
    pub(crate) fn get() -> Option<bool> {
        WEXP_ACTHIDE_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for WexpActHideOverride {
    fn drop(&mut self) {
        WEXP_ACTHIDE_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// Which of the three lookup arms a PROCESS asked for, or a proof carries. The
/// screen in [`verify_committed_wide_exp`] is equality of the two: a
/// prover-chosen argument is a downgrade channel even when every arm is sound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WexpArm {
    Logup,
    FTree,
    /// The tree with ONE α per layer — [`wexp_shared_alpha_on`].
    FTreeShared,
}

/// The arm THIS PROCESS runs, from the flags and nothing else.
pub fn wexp_arm() -> WexpArm {
    match (wexp_ftree_on(), wexp_shared_alpha_on()) {
        (false, _) => WexpArm::Logup,
        (true, false) => WexpArm::FTree,
        (true, true) => WexpArm::FTreeShared,
    }
}

/// Which lookup argument discharges the ONE merged lookup. The two arms prove
/// the SAME statement — the `4 · 2^n_vars` virtual witness is covered by
/// [`merged_table`] — and hand back the same `(ζ, w(ζ))`, so everything
/// downstream of the lookup is arm-independent. What differs is the bill: the
/// LogUp arm materialises, commits and four-times-opens the helper
/// `h = 1/(α − w)` and REVEALS the `|table|`-long multiplicity vector; the tree
/// takes no inverse, commits no helper and COMMITS the multiplicities.
///
/// Selected by [`wexp_ftree_on`] on both sides. The twin of
/// [`crate::committed_cast_lean::CastLookup`] and
/// [`crate::committed_requant::RequantLookup`].
///
/// # THE ONE THING THE CAST NEEDED AND THIS DOES NOT
///
/// `CastLookup`'s doc spends a section on the `B → E` LIFT, because the cast's
/// merged table and virtual witness are base-field and the tree seam is GF(p²).
/// **The wide-exp needs none of it.** λ and μ here are
/// `challenge_goldilocks2(..)` WHOLE — a soundness requirement, not a taste:
/// [`merged_table`]'s doc derives `2^-103` from sampling them in GF(p²) and
/// `2^-39` from not. So [`merged_table`] already returns `Vec<E>`,
/// [`lookup_witness`] already returns `Vec<E>`, and both arms are handed the
/// same two vectors with no embedding step at all.
///
/// # THE TABLE SIDE IS PUBLIC AND ABSORBED, and that is not new spending
///
/// [`verify_ftree_virtual`] absorbs the `2^live_bits + 2^hi_bits` table as field
/// elements before α. That looks alarming at the production config — `2^25` ext
/// entries is 512 MB of transcript per block — until one reads what the arm it
/// replaces does: `verify_logup_virtual_ext` opens with
/// `absorb_logup_public_ext(transcript, table, multiplicities)`, which absorbs
/// **the same table AND a `|table|`-long multiplicity vector**, then spends
/// `|table|` field inversions in `rhs_sum_ext`. The tree's table-side absorb is
/// strictly less work than the arm it replaces, so no committed-table machinery
/// is bought here; [`crate::logup_ftree_verify::verify_ftree_virtual_with`] is
/// the seam if a future shape wants it, and `DISCHARGE_FLOOR.md` §8.11.6 prices
/// the option and says why it is not taken.
pub enum WexpLookup {
    Logup(LogupInstVirtual),
    FTree(FTreeVirtualProof),
    /// The SHARED-α tree: the block's WITNESS SIDES alone, **one per
    /// [`SHARED_ALPHA_INSTANCES`]**. The table sides and the aggregated
    /// multiplicity column live once on the layer
    /// ([`crate::logup_ftree_verify::FTreeSharedTableProof`]), which is the whole
    /// point of the arm.
    ///
    /// **TWO sides per instance since `wire::VERSION` 31** ([`SplitSides`]): the
    /// `s_max` limbs are looked up once per ROW, not broadcast to every column.
    FTreeShared([SplitSides; SHARED_ALPHA_INSTANCES]),
}

/// **ONE α-INSTANCE'S WITNESS SIDES FOR ONE BLOCK, SPLIT BY ARITY** —
/// `wire::VERSION` 31, issue #100 lever A.
///
/// The per-block arms prove ONE virtual witness of [`N_LK_SLOTS`]` · n` leaves
/// in which slots 2 and 3 are the row-arity `s_max` limbs BROADCAST over the
/// `2^n_col_vars` columns of their row ([`lookup_witness`]). Membership does
/// not care about multiplicity, so that broadcast proves nothing a single copy
/// per row does not — it only multiplies the leaf count by `2^n_col_vars` on
/// half of the slots. The shared arm therefore splits the witness by arity:
///
/// * `elem` — slots `{lo + λ·t0, hi + μ}`, `2n` leaves, `n_vars + 1` variables
///   ([`lookup_witness_elem`]);
/// * `row` — slots `{SM_LO + λ·SM_T0, SM_HI + μ}`, `2·rows` leaves,
///   `n_row_vars + 1` variables ([`lookup_witness_row`]).
///
/// Both go into the SAME layer identity against the SAME merged table and the
/// SAME aggregated `M` — LogUp is linear in the witness multiset, and
/// [`crate::logup_ftree_verify::verify_ftree_shared_with`] already takes sides
/// of differing arity. Each side's leaf claim is discharged against the block's
/// own commitments in [`verify_wexp_block_finish`]: `elem`'s against the eight
/// element-arity columns at `ζ_elem`, `row`'s against the three `s_max` limbs at
/// `ζ_row` — the same `N_COLS + N_SM_COLS` claims per instance as before, only
/// the row claims move from the row half of `ζ` to `ζ_row`.
///
/// Leaves per head-layer at the reference shape: `4n = 45 088 768` →
/// `2n + 2·rows = 22 552 576` (`src/redteam_sharedalpha.rs` asserts it).
#[derive(Clone, Debug)]
pub struct SplitSides {
    pub elem: FTreeSideProof,
    pub row: FTreeSideProof,
}

/// The two [`SplitSides`] arities — `[elem, row]` — as log2 leaf counts. ONE
/// body for the prover's floor screen, the verifier's, and the side list the
/// verifier hands the shared identity, so the three cannot disagree.
pub fn split_side_vars(p: &WexpParams) -> [usize; 2] {
    [p.n_vars() + 1, p.n_row_vars + 1]
}

/// **WHERE ONE α-INSTANCE'S LOOKUP LEFT ITS LEAF CLAIM(S)** — the input to
/// phase 3, generic over `P` = a point (prover) or `(point, w(point))`
/// (verifier).
///
/// `Broadcast` is the per-block arms' one `N_LK_SLOTS`-slot side. `Split` is the
/// shared arm's [`SplitSides`]. Which one a block may be finished with is
/// screened against the block's own `proof.lookup` arm in
/// [`verify_wexp_block_finish`], so a caller cannot finish a shared-arm proof
/// with a broadcast claim or the other way round.
#[derive(Clone, Debug)]
pub enum LkPoint<P> {
    Broadcast(P),
    Split { elem: P, row: P },
}

impl WexpLookup {
    pub fn is_ftree(&self) -> bool {
        matches!(self, WexpLookup::FTree(_) | WexpLookup::FTreeShared(_))
    }

    /// Which arm this proof carries — the left-hand side of the screen.
    pub fn arm(&self) -> WexpArm {
        match self {
            WexpLookup::Logup(_) => WexpArm::Logup,
            WexpLookup::FTree(_) => WexpArm::FTree,
            WexpLookup::FTreeShared(_) => WexpArm::FTreeShared,
        }
    }
}

/// Ligero query count. **`MIN_PCS_QUERIES`, not `committed_cast_lean::QUERIES`.**
///
/// A FOURTH sibling of the `T = 40 -> 241` sweep: `2b8e1fa` moved the constant,
/// `5cc4902` caught `FTREE_QUERIES` and the two `LOOKUP_QUERIES`, and
/// `committed_cast_lean::QUERIES` is STILL the literal 40. Everything this module
/// opens — 8 column commitments, the LogUp helper pair, 24 openings per block —
/// would have been proved at `2^-16.6` while the reveal arm it is measured
/// against runs at `2^-100`, and a 16.6-bit arm is not comparable to a 100-bit
/// one. Named here rather than by fixing the sibling because that one is a wired
/// path with Fiat-Shamir goldens; it is reported, not silently moved.
pub const QUERIES: usize = zkml_verifier::model_statement::MIN_PCS_QUERIES;

/// **DERIVED BOUND 1 — the width of the live exp table.**
///
/// `Some(b)` where `b` is the least width with
/// `exp_fixed_from_delta(delta) = 0` for every `delta ≥ 2^b`, computed from the
/// digit tables' own zero structure rather than searched for:
///
/// ```text
///   chain(delta) != 0  =>  every digit d_j is inside its table's nonzero
///                          prefix [0, c_j)
///                      =>  delta <= Σ_j (c_j − 1)·2^(j·digit_bits)
/// ```
///
/// The implication is exact because the chain multiplies EVERY position's factor
/// in (`acc = (acc·T_j[d_j]) >> F`), so a single zero factor makes the whole
/// product zero and no later factor can revive it.
///
/// `None` when the config is inadmissible, when the nonzero entries of some
/// table are not a prefix (the derivation's hypothesis — it holds because
/// `exp(−x)` is decreasing, and the caller must not assume it), or when the
/// resulting table would exceed [`MAX_TABULATED_ENTRIES`].
pub fn live_delta_bits(cfg: &WideExpConfig) -> Option<u32> {
    if !cfg.is_admissible() {
        return None;
    }
    let spec = WideExpTables::<B>::new(*cfg);
    let mut max_live: u128 = 0;
    for (j, tj) in spec.int_tables.iter().enumerate() {
        let c = tj.iter().take_while(|&&e| e != 0).count();
        // The prefix hypothesis, checked and not assumed.
        if c == 0 || tj[c..].iter().any(|&e| e != 0) {
            return None;
        }
        let shift = j as u32 * cfg.digit_bits;
        if shift >= 128 {
            return None;
        }
        max_live = max_live.checked_add(((c as u128) - 1) << shift)?;
    }
    let bits = 128 - max_live.leading_zeros();
    (bits <= 63 && (1u128 << bits) <= MAX_TABULATED_ENTRIES as u128).then_some(bits)
}

/// **DERIVED BOUND 2a — the residual's magnitude span, in bits.**
///
/// `|rho| = |s_max − score_int| < 2^(reachable_scaled_score_log2 + frac_bits + 1)`:
/// both terms are scaled scores, each below `2^reachable_scaled_score_log2` in
/// VALUE and therefore below `2^(reachable + frac)` as an integer at `frac_bits`,
/// and a difference of two such is below twice the larger.
///
/// This is a bound on the reachable set, not on any measurement. The residual
/// MEASURED at the production sites is ~16 bits; sizing the argument there would
/// refuse an honest prover that hit `2^17` — with nothing to fall back to.
pub fn rho_span_bits(n_dim_vars: usize, frac_bits: u32) -> u32 {
    crate::stark::layer_ext::reachable_scaled_score_log2(n_dim_vars) + frac_bits + 1
}

/// **DERIVED BOUND 2b — the width of the high (zero-test) position.**
///
/// The committed column is `u = rho + mm·2^rho_span_bits`, which spans
/// `[0, 2^(rho_span_bits + 1))`. Its low `live_delta_bits` go to the exp lookup;
/// what is left is this.
///
/// `None` if the span does not exceed the live width — then there is no second
/// position and the form is one slot, which no production shape reaches.
pub fn hi_bits(live_bits: u32, span_bits: u32) -> Option<u32> {
    (span_bits + 1 > live_bits).then(|| span_bits + 1 - live_bits)
}

// ---------------------------------------------------------------------------
// The tabulated exp
// ---------------------------------------------------------------------------

/// The deployed rescale chain, memoised over its whole live range.
///
/// **Never a proof field.** Both sides BUILD it from the public `cfg`; it is not
/// sent, not absorbed as a digest, and there is no `matches_spec` because there
/// is no prover-supplied object to compare against. That is a strict improvement
/// on [`WideExpTables`], whose contents travel and whose forged-flat-table
/// attack (RT7) `matches_spec` exists to refuse.
pub struct TabExp {
    pub cfg: WideExpConfig,
    pub live_bits: u32,
    /// `t[d] = WideExpTables::new(cfg).exp_fixed_from_delta(d)`.
    pub t: Vec<u64>,
}

impl TabExp {
    /// `None` on an inadmissible config or one whose live range exceeds
    /// [`MAX_TABULATED_ENTRIES`] — see [`live_delta_bits`].
    pub fn new(cfg: WideExpConfig) -> Option<Self> {
        let live_bits = live_delta_bits(&cfg)?;
        let spec = WideExpTables::<B>::new(cfg);
        let t = (0..1u64 << live_bits).map(|d| spec.exp_fixed_from_delta(d)).collect();
        Some(TabExp { cfg, live_bits, t })
    }

    /// The exp numerator at one position — the SAME public multiplexer
    /// [`crate::stark::wide_exp_ext`]'s reveal path evaluates, read out of the
    /// table instead of recomputed.
    ///
    /// Total over every `i64`: negative and over-range residuals return 0, which
    /// is what the chain returns there ([`live_delta_bits`]'s derivation for the
    /// upper end; a negative `rho` only occurs at a masked position, where the
    /// mask writes the zero).
    #[inline]
    pub fn exp_at(&self, rho: i64, masked: bool) -> u64 {
        if masked || rho < 0 || (rho as u64) >= (1u64 << self.live_bits) {
            0
        } else {
            self.t[rho as usize]
        }
    }

    /// The LogUp sub-table for the live position: `v + λ·t[v]`, one row per
    /// admissible `lo`.
    ///
    /// λ is GF(p²)-valued and that is a SOUNDNESS requirement, not a convenience:
    /// see [`merged_table`].
    ///
    /// PARALLEL because `live_bits` is 25 at the deployed config: `2^25` field
    /// multiply-adds is 0.24 s per block serially, which after the `O(|table|)`
    /// levers in `306384e` was 27 % of the whole committed argument. The map is
    /// elementwise, so the vector is bit-identical at any thread count.
    pub fn pair_table(&self, lambda: E) -> Vec<E> {
        use rayon::prelude::*;
        self.t
            .par_iter()
            .enumerate()
            .map(|(v, &e)| lift(B::from(v as u64)) + lambda * lift(B::from(e)))
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Parameters, columns, slots
// ---------------------------------------------------------------------------

/// Everything both sides derive the argument's shape from. Every field is
/// PUBLIC: the dims come from the model config and `mask` from
/// `resident::attn::sound::causal_blocks`, which is a function of `n_s_vars`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WexpParams {
    pub n_row_vars: usize,
    pub n_col_vars: usize,
    /// `Some(row_lo)` for a causal block, `None` for a site with no mask.
    pub mask: Option<usize>,
    pub n_dim_vars: usize,
    pub cfg: WideExpConfig,
}

impl WexpParams {
    pub fn n_vars(&self) -> usize {
        self.n_row_vars + self.n_col_vars
    }
    pub fn rows(&self) -> usize {
        1usize << self.n_row_vars
    }
    pub fn cols(&self) -> usize {
        1usize << self.n_col_vars
    }
    /// `2^rho_span_bits` — the offset a masked residual is carried by.
    pub fn off(&self) -> i128 {
        1i128 << rho_span_bits(self.n_dim_vars, self.cfg.frac_bits)
    }
}

pub const C_LO: usize = 0;
pub const C_HI: usize = 1;
pub const C_T0: usize = 2;
pub const C_ZM: usize = 3;
pub const C_HINV: usize = 4;
pub const C_E: usize = 5;
pub const C_ATT: usize = 6;
/// **SEVEN, not eight (#109 P6, wire v33).** The eighth column was `mm`, the
/// causal mask: a PUBLIC function of the block's position, so it is no longer
/// committed. The prover reads [`block_mask_column`]; the verifier evaluates
/// [`block_mask_mle`] at whatever point it needs `mm` — the zero-check point and
/// the emitted point. See [`slot_fg`] for why the constraint system is the same
/// one.
pub const N_COLS: usize = 7;

/// **The ROW-ARITY columns that replace the revealed `s_max`** — `2^n_row_vars`
/// entries each, against `2^n_vars` for the eight above.
///
/// `s_max` used to travel in the clear, and it was the last exact function of
/// `Q·Kᵀ` any committed arm published: the public mask makes `s_max[r]` the max
/// over CAUSAL keys and row 0 has exactly one, so `s_max[0] = scaled[0,0]` came
/// out of a fully committed proof bit-exactly, one entry per head per proof
/// (`full_zkp_training@8ce4b36f:cpu/docs/findings/complete-commitment.md` §2c).
///
/// It is committed here in the SAME two-position split the residual uses:
/// `sm = s_max·2^frac + OFF = SM_LO + 2^live_bits·SM_HI`, with `OFF = 2^span`
/// absorbing the sign exactly as it does for a masked `rho`. `SM_LO` is
/// range-checked by the merged table's PAIR sub-table (which is why `SM_T0`
/// exists — the pair's second component, `t[SM_LO]`, is never read for its
/// value) and `SM_HI` by the `μ`-tagged range sub-table. Two more LogUp slots,
/// no new zero-check constraint.
pub const SM_LO: usize = 0;
pub const SM_T0: usize = 1;
pub const SM_HI: usize = 2;
pub const N_SM_COLS: usize = 3;

/// **THE WIDTH THE `s_max` LIMB COLUMNS ARE COMMITTED AT** — `n_row_vars`, plus
/// whatever zero coordinates a HIDING commitment has to buy.
///
/// # Why they need any
///
/// `n_row_vars` is 9–11 at the reference shape and 3–5 at a gate fixture, and
/// [`crate::hash_pcs::lc_split`] has no legal split below 13 at `QUERIES = 342`:
/// [`crate::hash_pcs::hiding_pad_len`]'s `m_cols/2` cap truncates the pad to
/// 128–256 against the `K_MAX_OPENINGS·T = 2052` the promise needs, and
/// [`crate::hash_pcs::hiding_is_a_promise_here`] REFUSES. So at their natural
/// width these columns could not hide at all — and they are the one committed
/// activation family that ONE honest proof over-determines, because `m_rows` is
/// 2–4 there and channel B alone needs `⌈m_rows/2⌉ ≤ 2 ≤ k` openings
/// (`full_zkp_training@8ce4b36f:cpu/docs/findings/activation-commitment-hiding.md` §0.3–4, executed in
/// `zkml_proto::redteam_acthide`). **The one site provably leaked was the one
/// site the mechanism could not cover.**
///
/// # The idiom, and it is [`crate::committed_rowscale::n_pad_vars`]'s
///
/// The restriction of a multilinear extension to `x_j = 0` IS the extension of
/// the restriction, so committing the `2^n_row_vars` limbs zero-extended to
/// `2^(n_row_vars + npv)` and fixing the extra coordinates of every claim point
/// to `0` ([`sm_point`]) names the SAME polynomial on the original cube. Nothing
/// above that cube is ever read and the only cost is the filler.
///
/// **The filler is ZEROS, and the pad rows are EXCLUDED from the lookup rather
/// than made legal limb values.** `committed_rowscale` had to pad with ONES
/// because every entry of its column is looked up; here the LogUp/tree witness
/// is [`lookup_witness`], built from [`WexpWitness::sm`], which stays exactly
/// `2^n_row_vars` long — the lookup's arity is `n_vars + log2(N_LK_SLOTS)` and
/// does not move at all. The pad rows live in the committed MESSAGE only, and
/// both points the limbs are opened at (`pt_b`'s row half, `pt_s`'s) carry zeros
/// in the pad coordinates, so no pad entry contributes to any value a verifier
/// reads. Committing an unconstrained value that is never read is exactly the
/// situation of the hiding pad columns themselves.
///
/// # Zero when the run is not private, and that is deliberate
///
/// An open commitment keeps its natural width. Extending it unconditionally
/// would drive `lc_split` to 13 and therefore `m_rows` to **1** — at which point
/// `eq_row` is the constant `1` and channel B's `v` IS the committed message, in
/// the clear, from a SINGLE opening. On the `open` profile that would trade a
/// 50–100 % leak for a 100 % one, buy nothing, and cost ~7× the bytes on every
/// one of this family's five openings per block. The width moves exactly where
/// the mask row arrives to cover it.
pub fn sm_n_vars(n_row_vars: usize, private: bool) -> usize {
    n_row_vars + crate::committed_rowscale::n_pad_vars(n_row_vars, QUERIES, private)
}

/// A row-arity claim point extended to [`sm_n_vars`] with ZEROS — the lower
/// sub-cube, which is the message. One body, so prover and verifier cannot
/// disagree about the extension.
pub fn sm_point(row: &[E], n_row_vars: usize, private: bool) -> Vec<E> {
    let mut z = row.to_vec();
    z.resize(sm_n_vars(n_row_vars, private), E::zero());
    z
}

// ---------------------------------------------------------------------------
// The FUSED layout — `ZKML_WEXP_FUSED`
// ---------------------------------------------------------------------------

/// How many claims one block raises on each fusion — the census
/// `examples/ligero_aspect_probe -- layer` prices and the capacity the sink
/// reserves: 7 at the lookup point + 4 degree-1 + 7 at the zero-check point +
/// 1 exp + 2 emitted (`lo`, `hi`; `mm` is derived since v33) = 21
/// element-arity; 3 + 2 = 5 row-arity.
pub const COL_CLAIMS: usize = 2 * N_COLS + D1_OPENS.len() + 1 + 2;
pub const SM_CLAIMS: usize = N_SM_COLS + 2;

/// **THE ELEMENT FUSION'S EVALUATION BUDGET (#109 P2).** The slot-collapsed batch
/// publishes EVERY slot's value at every distinct claim point (the claims plus
/// `FusedWexpArm::col_extra`), so each block reveals `N_COLS · m` GF(p²)
/// evaluations of the element columns, plus `2·n_vars` sum-check functionals and
/// the opening's value. `m` is `SHARED_ALPHA_INSTANCES` lookup points + 2 degree-1
/// points + the zero-check point + the exp point + the emitted point: 7 on the
/// shared arm, 6 per block.
///
/// **Composed with v31's split sides (#108): unchanged.** The row side's own
/// `ζ_row` raises its claims through `sink.sm`, into the ROW-arity batch, which
/// is not collapsed; the element side's `ζ` is still one element point per α.
///
/// Under `ZKML_HIDE=activations` this column HIDES, and the pad does not absorb
/// evaluations: `K_MAX_OPENINGS` meters `open_ext` calls (`charge_open`), and
/// a mask-row opening "reveals exactly the value" (`hash_pcs`'s doc). So
/// this count is the whole linear leak of the column per proof. The bound it has
/// to keep is per slot: `2(m + 2·n_vars) < 2^n_vars` base equations against the
/// slot's `2^n_vars` unknowns, which is
/// `a_p2_hiding_column_yields_zero_entries_to_linear_extraction`. The verifier
/// REFUSES a block over the cap, so a change that adds a claim point (a third α,
/// one more opening point) is red until it is re-priced here.
pub const COL_POINTS_MAX: usize = crate::logup_ftree_verify::SHARED_ALPHA_INSTANCES + 5;
/// [`COL_POINTS_MAX`] in evaluations: 49 (`N_COLS` 7 × 7 points; 56 before
/// #109 P6 dropped the public `mm` column). The FILLER slot is not counted: it
/// is known zero to both sides ([`crate::stark::attn::ext::slot_layout`]'s
/// `n_live`), never claimed and never shipped as a hole.
pub const COL_EVALS_MAX: usize = N_COLS * COL_POINTS_MAX;

/// Slot variables of the fused ELEMENT-ARITY column: [`N_COLS`] = 7 slots padded
/// to 8, so 3. The eighth slot is ZERO filler since #109 P6 — the
/// [`N_SM_SLOT_VARS`] idiom — and no claim point selects it.
pub const N_COL_SLOT_VARS: usize = N_COLS.next_power_of_two().trailing_zeros() as usize;
/// Slot variables of the fused ROW-ARITY column: [`N_SM_COLS`] = 3 slots padded
/// to 4, so 2. The fourth slot is ZERO filler and no claim point ever selects it
/// — every point this arm builds has `slot < N_SM_COLS`.
pub const N_SM_SLOT_VARS: usize = 2;

/// Arity of the fused element-arity commitment: the 7 columns concatenated
/// slot-major, `msg[slot·2^n_vars + i] = cols[slot][i]`, then the zero filler
/// slot.
pub fn fused_col_n_vars(p: &WexpParams) -> usize {
    p.n_vars() + N_COL_SLOT_VARS
}

/// **THE HIDING CLASS OF THE FUSED ELEMENT-ARITY COMMITMENT**, DERIVED on both
/// sides and nowhere on the wire: the run's privacy bit (`AttnPublic::
/// private_run`, i.e. the statement's `HidingPolicy`) AND the process's
/// activation class ([`wexp_activations_hide_on`]).
///
/// The conjunction and not either alone: under `open` there is nothing to hide
/// from — the weights and the prompt are both published, so a pad on an
/// activation column would buy nothing and cost `K·T` per block — and without
/// the class the family is open, which is what every number taken before this
/// flag existed measured.
pub fn fused_col_hides(private: bool, acts: bool) -> bool {
    assert!(
        !acts || wexp_fused_on(),
        "HidingPolicy::ACTIVATIONS (`ZKML_HIDE=activations`) needs ZKML_WEXP_FUSED=1. The activation \
         hiding class is defined ONLY on the FUSED element-arity commitment: one pad on one matrix \
         and one mask row per causal block. Without the fusion the same words mean eight pads and 29 \
         mask rows per block — the +13 % path `docs/findings/activation-commitment-hiding.md` §6.2 \
         DECLINED — and serving it silently would be charging a price nobody approved."
    );
    private && acts
}

/// **THE WIDTH THE FUSED ELEMENT-ARITY COLUMN IS COMMITTED AT** —
/// [`fused_col_n_vars`], plus whatever zero coordinates a HIDING commitment has
/// to buy. [`sm_n_vars`]'s idiom and [`crate::committed_rowscale::n_pad_vars`]'s
/// helper, at the fusion: [`crate::hash_pcs::lc_split`] has no legal split below
/// 13 at `QUERIES = 342`, so a gate-fixture block (`fused_col_n_vars` 10-12)
/// could not keep a hiding promise at its natural width and
/// [`crate::hash_pcs::hiding_is_a_promise_here`] would refuse the opening.
///
/// The extension is at the TOP, ABOVE the slot bits, so it moves neither
/// [`fused_point`] nor which sub-cube a slot lives in: the extra slots are zero
/// filler, no claim point selects one ([`fused_col_claims`] resizes with
/// ZEROS), and the restriction of a multilinear extension to `x_j = 0` is the
/// extension of the restriction. The top `fused_col_n_vars_at − p.n_vars()`
/// coordinates of every claim point stay BOOLEAN, which is what
/// `stark_attn_ext::prove_batch_slots_ext` needs.
///
/// **ZERO when the class is off**, so the message `resize` is a no-op, the pad
/// is `Some(0)` and a flag-off run commits byte-identically. At the REFERENCE
/// block `fused_col_n_vars` is 26+, where `n_pad_vars` is 0 anyway — the
/// extension is a gate-fixture cost, not a shipped one.
pub fn fused_col_n_vars_at(p: &WexpParams, hide: bool) -> usize {
    let base = fused_col_n_vars(p);
    base + crate::committed_rowscale::n_pad_vars(base, QUERIES, hide)
}

/// Every element-arity claim point zero-extended to [`fused_col_n_vars_at`] —
/// one body, so prover and verifier cannot disagree about the extension. A
/// no-op when the class is off.
pub fn fused_col_claims(mut col: Vec<EvalClaim<E>>, nv: usize) -> Vec<EvalClaim<E>> {
    for c in col.iter_mut() {
        c.point.resize(nv, E::zero());
    }
    col
}

/// Arity of the fused row-arity commitment: the 3 `s_max` limbs, each already
/// zero-extended to [`sm_n_vars`], concatenated slot-major into 4 slots.
pub fn fused_sm_n_vars(n_row_vars: usize, private: bool) -> usize {
    sm_n_vars(n_row_vars, private) + N_SM_SLOT_VARS
}

/// **A CLAIM ON SLOT `s` AT `z` IS A CLAIM ON THE FUSION AT `[z ‖ bin(s)]`.**
/// [`crate::committed_rowscale`]'s idiom, and its
/// [`crate::committed_rowscale::slot_bits`] — the slot index little-endian in
/// the HIGH variables, which is what the row-major concatenation
/// `msg[slot·2^n + i]` makes a sub-cube. One body, so prover and verifier cannot
/// disagree about where a slot lives.
pub fn fused_point(z: &[E], slot: usize, n_slot_vars: usize) -> Vec<E> {
    let mut pt = z.to_vec();
    pt.extend(crate::committed_rowscale::slot_bits(slot, n_slot_vars));
    pt
}

/// **THE FUSED ARM'S DISCHARGE** — what replaces 11 roots and 29 openings.
///
/// Two commitments (one per arity/class, [`wexp_fused_on`]) and two batched
/// openings: every claim the per-block verifier used to discharge by opening
/// `col_comms[c]` / `sm_comms[c]` at its own point becomes an
/// [`EvalClaim`] on the fusion at [`fused_point`], and the whole list is reduced
/// to ONE point by [`crate::resident::reduce::verify_batch_claims`] and opened
/// once.
///
/// **`K_MAX_OPENINGS` is `1` here, trivially.** The hiding pad bounds an
/// attacker at `K·T` masked coefficients against `⌈m_rows/2⌉` openings for
/// recovery; one opening per commitment is the strongest point on that curve
/// the shipped parameters allow.
pub struct FusedWexpArm {
    pub col_batch: crate::resident::reduce::BatchClaimsProof,
    /// **THE SLOT-COLLAPSE HOLES (#109 P2, wire v32).** The element-arity batch
    /// runs over `n_vars`, not the fusion's width: these are the slot values at
    /// each claim point that no claim names (24 per block on both the per-block
    /// and the shared arm), absorbed before the slot point `ρ` is squeezed —
    /// [`crate::stark::attn::ext::verify_batch_slots_collapsed_ext`].
    pub col_extra: Vec<E>,
    pub col_open: LigeroProofExt,
    pub sm_batch: crate::resident::reduce::BatchClaimsProof,
    pub sm_open: LigeroProofExt,
}

/// Zero-check slots, padded to a power of two. The stacked sum-check runs over
/// `n_vars + log2(N_ZC_SLOTS)` variables, so the padding is not free — it is one
/// extra folding round per doubling, over vectors twice as long.
///
/// **Four, not eight.** Six constraint slots used to be padded to 8. The two
/// that were DEGREE 1 in the committed columns (`g = 1`) are now discharged by
/// PCS opening instead — see [`D1_OPENS`] — leaving four, which is already a
/// power of two and pads to nothing. `DISCHARGE_FLOOR.md` §9.4 priced the move.
pub const N_ZC_SLOTS: usize = 4;

/// LogUp slots, padded to a power of two: the residual's `(lo, t0)` pair and its
/// `hi` range, then the SAME two for `s_max`'s limbs. Four is already a power of
/// two, so `s_max`'s range check costs the LogUp witness a doubling
/// (`2n -> 4n`) and the merged TABLE — which is the expensive half at every
/// production shape — nothing at all.
///
/// **The PER-BLOCK arms only** (`Logup`, `FTree`). The shared-α arm — the one
/// every bundle ships — splits the same four slots into two sides by arity
/// ([`SplitSides`]), so its `s_max` slots cost `2·rows` leaves, not `2n`.
pub const N_LK_SLOTS: usize = 4;

/// The merged LogUp table: the live pair sub-table (tag 0) then the high-position
/// range sub-table (tag 1, offset by `μ`).
///
/// **λ and μ are drawn from GF(p²).** Slot 0 folds the PAIR `(lo, t0)`, so a
/// base-valued λ makes the whole argument a Schwartz–Zippel test over GF(p) and
/// its error `|table|/p` — at this module's `2^25` pair rows, **2^-39**, which
/// would be the binding soundness term of the entire proof (Ligero at T = 241 and
/// Fiat–Shamir are both 2^-100). Over GF(p²) the same `|table|` roots sit in a
/// field `p` times larger: **2^-103**. The forgery is executed both ways in
/// `zkml_proto::committed_cast::lambda_fold_gate`; the module doc's "do not wire
/// before the ext-valued twin lands" is discharged by that twin,
/// `prove_logup_virtual_ext`.
///
/// **2^-103 is the WHOLE-ARGUMENT bound, not a per-position one**, and it holds at
/// every `N`: forged positions are fixed before λ is squeezed
/// ([`verify_committed_wide_exp`] absorbs all eight column roots, then squeezes),
/// and the LogUp forces every position into the table, so K forgeries must collide
/// together. `committed_cast_logup.rs` carries the derivation and issue #20 the
/// refuted `N·|table|/p²` reading. `|table|` here is the MERGED length — the
/// `2^live_bits` pair rows plus the `2^hi_bits` range rows — and a slot-0 value
/// colliding with a μ-tagged range row is one linear relation in `(λ, μ)`, i.e.
/// `p²` of the `p⁴` pairs, so the merged form does not move the exponent while
/// both challenges are GF(p²)-valued.
pub fn merged_table(tab: &TabExp, hi_bits: u32, lambda: E, mu: E) -> Vec<E> {
    let mut tbl = tab.pair_table(lambda);
    tbl.extend((0u64..1u64 << hi_bits).map(|v| lift(B::from(v)) + mu));
    tbl
}

/// The MLE of the block's PUBLIC causal-mask INDICATOR `1{c > row_lo + r}`, in
/// closed form, at an arbitrary point.
///
/// Structurally [`crate::resident::attn::sound::causal_mask_mle`] — the same
/// prefix/greater-than recursion — restricted to one block and stripped of the
/// `−2^CAUSAL_MASK_MAGNITUDE_LOG2` factor, because here the mask is a SELECTOR
/// and not an addend. The query index's high bits are `row_lo`'s (constants);
/// its low `n_row_vars` bits are the point's row variables.
///
/// `point[0..n_col_vars]` are the key bits `c`, LSB first, then the row bits `r`.
pub fn block_mask_mle(p: &WexpParams, point: &[E]) -> E {
    let Some(row_lo) = p.mask else { return E::zero() };
    debug_assert_eq!(point.len(), p.n_vars());
    let one = E::one();
    let (mut prefix, mut acc) = (one, E::zero());
    // Bit k of the query index `i = row_lo + r`: a variable below n_row_vars,
    // a constant from `row_lo` at or above it. (`causal_blocks` always aligns
    // `row_lo` to `2^n_row_vars`, so the two never overlap.)
    for k in (0..p.n_col_vars).rev() {
        let y = point[k]; // key bit
        let x = if k < p.n_row_vars {
            point[p.n_col_vars + k]
        } else if (row_lo >> k) & 1 == 1 {
            one
        } else {
            E::zero()
        };
        acc += prefix * (one - x) * y;
        prefix *= x * y + (one - x) * (one - y);
    }
    acc
}

/// **THE MASK COLUMN THE PROVER READS** — `mm[i] = 1{c > row_lo + r}` at
/// `i = r·2^n_col_vars + c`, the vector whose multilinear extension
/// [`block_mask_mle`] is. PUBLIC (a function of [`WexpParams`] alone), so since
/// #109 P6 (wire v33) it is NOT committed: the prover reads it element by
/// element in the zero-check and the verifier evaluates [`block_mask_mle`] at
/// the point instead of opening a column.
pub fn block_mask_column(p: &WexpParams) -> Vec<B> {
    let cm = p.cols() - 1;
    (0..p.rows() * p.cols())
        .map(|i| B::from(u64::from(is_masked(p.mask, i >> p.n_col_vars, i & cm))))
        .collect()
}

// ---------------------------------------------------------------------------
// The proof
// ---------------------------------------------------------------------------

pub struct CommittedWideExpProof {
    pub col_comms: Vec<LigeroCommitment>,
    /// The three ROW-ARITY column roots — [`SM_LO`], [`SM_T0`], [`SM_HI`].
    /// **`s_max` itself is no longer a field of this struct**; see [`SM_LO`].
    pub sm_comms: Vec<LigeroCommitment>,
    /// `SM_LO`, `SM_T0`, `SM_HI` at the LogUp point's ROW half — what the two
    /// `s_max` lookup slots are checked against.
    pub open_sm_lk: Vec<E>,
    pub open_sm_lk_proof: Vec<LigeroProofExt>,
    /// `SM_LO`, `SM_HI` at the emitted scaled claim's row point — what
    /// [`scaled_claim`] rebuilds `s_max` out of.
    pub sm_at: Vec<E>,
    pub sm_at_proof: Vec<LigeroProofExt>,
    /// Per query row: the softmax denominator, tied to `Σ_c e` by the row slot of
    /// the zero-check. It used to be DERIVED by the verifier from the revealed
    /// exp matrix; with the matrix committed it has to travel, and the tie is
    /// what keeps it from being a free parameter (`BREAK3_RIDERS.md` rider 2).
    pub denom: Vec<u64>,
    /// The merged lookup, in whichever arm [`wexp_ftree_on`] selected — see
    /// [`WexpLookup`].
    pub lookup: WexpLookup,
    pub open_lk: Vec<E>,
    pub open_lk_proof: Vec<LigeroProofExt>,
    /// The two DEGREE-1 slots, discharged by opening — [`D1_OPENS`] order.
    pub open_d1: Vec<E>,
    pub open_d1_proof: Vec<LigeroProofExt>,
    pub zc: Sumcheck3ExtProof,
    pub zc_f: E,
    pub zc_g: E,
    pub open_zc: Vec<E>,
    pub open_zc_proof: Vec<LigeroProofExt>,
    /// `e` at the incoming exp claim's point.
    pub e_at: E,
    /// ONE opening on the as-built arm, NONE on the fused one — a `Vec` for
    /// exactly the reason every other `*_proof` field here is one, so that the
    /// fused arm's emptiness is spelled the same way at all eight sites.
    pub e_at_proof: Vec<LigeroProofExt>,
    /// `lo`, `hi` at the emitted scaled claim's point. `mm` there is
    /// [`block_mask_mle`], derived on both sides (#109 P6, wire v33).
    pub out_at: [E; 2],
    pub out_at_proof: Vec<LigeroProofExt>,
    /// **THE FUSED ARM** ([`wexp_fused_on`]), `wire::VERSION` 26. `Some` iff the
    /// proving process ran it, and then `col_comms` / `sm_comms` are ONE root
    /// each and every `*_proof` vector above is EMPTY — the VALUES stay, because
    /// the constraint arithmetic reads them; what leaves is the 29 separate
    /// Ligero openings. Which arm ran is a property of the PROCESS, screened for
    /// equality in [`verify_wexp_stage`] exactly as the lookup arm is.
    pub fused: Option<FusedWexpArm>,
}

pub const DOMAIN_TAG: &[u8] = b"zkml/committed-wide-exp/2pos/v1";

/// Absorb the public statement. Both sides call it identically, before any
/// challenge.
pub fn absorb_statement(
    transcript: &mut Transcript,
    p: &WexpParams,
    comms: &[LigeroCommitment],
    sm_comms: &[LigeroCommitment],
    denom: &[u64],
    pcs: &LigeroPcs,
) {
    transcript.absorb_bytes(DOMAIN_TAG);
    p.cfg.absorb(transcript);
    transcript.absorb_bytes(&(p.n_row_vars as u32).to_le_bytes());
    transcript.absorb_bytes(&(p.n_col_vars as u32).to_le_bytes());
    transcript.absorb_bytes(&(p.n_dim_vars as u32).to_le_bytes());
    transcript.absorb_bytes(&(p.mask.map_or(u64::MAX, |r| r as u64)).to_le_bytes());
    for cm in comms.iter().chain(sm_comms) {
        pcs.absorb_commitment_root(cm, transcript);
    }
    transcript.absorb_u64s(denom);
}

/// The RLC coefficients the constraint slots are folded with, and the two row
/// challenges. Squeezed AFTER the columns are bound.
struct Challenges {
    nu: [E; 8],
    tau: Vec<E>,
    theta: Vec<E>,
}

fn challenges(transcript: &mut Transcript, p: &WexpParams) -> Challenges {
    let nu0 = challenge_goldilocks2(transcript);
    let mut nu = [E::one(); 8];
    for k in 1..8 {
        nu[k] = nu[k - 1] * nu0;
    }
    let tau: Vec<E> = (0..p.n_vars()).map(|_| challenge_goldilocks2(transcript)).collect();
    let theta: Vec<E> = (0..p.n_row_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    Challenges { nu, tau, theta }
}

/// `(f, g)` of every zero-check slot, as functions of the seven committed column
/// values and the mask `mm` at one point. Shared by the prover (per element,
/// over `B` lifted to `E`, `mm` read off [`block_mask_column`]) and the verifier
/// (once, over the openings, `mm` = [`block_mask_mle`] at the point) — one body,
/// so a slot cannot be built one way and checked another.
///
/// Every slot's weight is `eq(τ,·)`; the one slot that used `eq(θ, row(·))` is
/// the row slot, which is now discharged by opening ([`D1_OPENS`]).
///
/// # `mm` is DERIVED, and the constraint system is the same one (#109 P6)
///
/// Each slot's `f` and `g` is AFFINE in the column values, so the stacked
/// sum-check's last claim `w̃(r)·f̃(r)·g̃(r)` is checked against the column
/// MLEs at `r` — and `mm`'s MLE at `r` is [`block_mask_mle`]`(r)` by
/// construction (`the_verifier_derived_block_mask_equals_the_committed_mm_column_at_every_point`).
/// Until v32 the verifier read `m̃m(r)` off an opening of a COMMITTED column
/// and pinned that column to the closed form with ONE more opening at the
/// emitted point (Schwartz–Zippel, `n_vars/p²`); now it computes the value the
/// tie was there to force. Same statement, one error term fewer. Slot 3 —
/// `mm·(mm−1) = 0` — said that a PROVER-CHOSEN column was boolean; a public
/// indicator is boolean by construction, so the slot is gone and [`SLOT_ACTIVE`]
/// pads it. A prover that uses any other mask — one more causal position, say —
/// now disagrees with the verifier's `mm` in slots 0 and 1 at that position and
/// the zero-check refuses it (`a_prover_that_unmasks_one_future_key_is_refused_by_the_derived_mask`).
fn slot_fg(c: &[E; N_COLS], mm: E, nu: &[E; 8], live_shift: E) -> [(E, E); N_ZC_SLOTS] {
    let u = c[C_LO] + live_shift * c[C_HI];
    let hm = c[C_HI] + mm;
    [
        // 0: zm·(hi+mm) = 0   and   hinv·(hi+mm) = 1 − zm
        (c[C_ZM] + nu[1] * c[C_HINV], hm),
        // 1: att·(att−1) = 0, att·mm = 0, att·u = 0
        (c[C_ATT], (c[C_ATT] - E::one()) + nu[2] * mm + nu[3] * u),
        // 2: −zm·t0   (pairs with the ν4·e term of the DISCHARGED slot, so that
        //    together they say e = zm·t0)
        (-nu[4] * c[C_ZM], c[C_T0]),
        // 3: the PAD — `mm·(mm−1) = 0` until v32; see above.
        (E::zero(), E::zero()),
    ]
}

/// Whether slot `j` carries a constraint. Three do since #109 P6 dropped the
/// mask's booleanity slot, and three pads to [`N_ZC_SLOTS`] = 4: slot 3 is the
/// pad, so round 0 skips it and its folds are zeros.
const SLOT_ACTIVE: [bool; N_ZC_SLOTS] = [true, true, true, false];

/// **The two DEGREE-1 slots, discharged by PCS opening** — `(column, at the row
/// point?)`, in the order the openings travel.
///
/// A slot whose `g` is the constant 1 contributes `Σ_i w(i)·f(i)` to the stacked
/// sum, and `f` is affine in the committed columns, so that sum IS a fixed
/// linear combination of MLE evaluations. Folding it through the sum-check buys
/// nothing the verifier cannot compute from openings at a point the transcript
/// already fixes:
///
/// * the **pointwise** slot `ν4·e + ν1·(zm − 1)` under `eq(τ,·)` is
///   `ν4·ẽ(τ) + ν1·(z̃m(τ) − 1)`, because `Σ_i eq(τ,i) = 1`;
/// * the **row** slot `att + ν6·e` under `eq(θ, row(i))` sums over the column
///   bits, and summing a multilinear over a variable is `2 ×` its value at
///   `½` — so it is `2^n_col_vars · (ãtt + ν6·ẽ)(½,…,½, θ)`.
///
/// The values are NOT handed to the verifier: each is checked by
/// `MultilinearPcsExt::verify_ext` against the column commitment that
/// [`absorb_statement`] bound before `τ` and `θ` were squeezed, and only then
/// does [`d1_value`] fold them into the sum-check's target. `τ`, `θ` and the
/// constant `½` are all derived, never read from the proof.
/// `a_forged_degree1_opening_at_tau_is_refused` and
/// `a_forged_degree1_row_opening_is_refused` execute the forgery that this
/// binding — and only this binding — refuses: one that leaves [`d1_value`], and
/// therefore the target, unchanged.
pub const D1_OPENS: [(usize, bool); 4] =
    [(C_E, false), (C_ZM, false), (C_ATT, true), (C_E, true)];

/// The two points [`D1_OPENS`] opens at: `τ`, and the ROW point
/// `(½,…,½, θ)` — column bits first, row bits after, the layout every other
/// point in this module uses.
pub fn d1_points(p: &WexpParams, tau: &[E], theta: &[E]) -> [Vec<E>; 2] {
    let half = lift(pow2::<B>(-1));
    let mut row = vec![half; p.n_col_vars];
    row.extend_from_slice(theta);
    [tau.to_vec(), row]
}

/// The stacked sum the two discharged slots would have contributed, from their
/// four openings in [`D1_OPENS`] order.
pub fn d1_value(p: &WexpParams, nu: &[E; 8], o: &[E]) -> E {
    let two_nc = lift(pow2::<B>(p.n_col_vars as i32));
    nu[4] * o[0] + nu[1] * (o[1] - E::one()) + two_nc * (o[2] + nu[6] * o[3])
}

/// The sum the stacked zero-check must equal: zero from every pointwise slot,
/// `1 + ν6·D(θ)` from the row slot.
fn zc_target(nu: &[E; 8], theta: &[E], denom: &[u64]) -> E {
    let eqr = eq_weights_ext(theta);
    let d: E = denom.iter().zip(&eqr).map(|(&d, &w)| w * lift(B::from(d))).sum();
    E::one() + nu[6] * d
}

// ---------------------------------------------------------------------------
// Verifier
// ---------------------------------------------------------------------------

/// **A BLOCK THAT HAS BEEN THROUGH PHASE 1 — and the ONLY way to get one.**
///
/// Every field is private and this module holds the only constructor
/// ([`verify_wexp_stage`]), so a `StagedBlock` cannot be built anywhere else in
/// the workspace. That is the point: [`verify_wexp_shared_lookup`] takes
/// `&[StagedBlock]` and therefore **cannot run over a block whose columns were
/// not absorbed before it**, and it cannot run at all unless it is handed the
/// public block count of them.
///
/// # What this replaces, and what the prose was worth
///
/// Until `wire::VERSION` 25 phase 1 returned a bare `u32` and the ordering was a
/// sentence in [`crate::logup_ftree_verify::verify_ftree_shared_with`]'s doc
/// ("the caller MUST have absorbed every block's committed columns before
/// calling"). `redteam_sharedalpha::a_side_chosen_after_alpha_cancels_an_
/// illegal_value_in_another_side` built the forgery that sentence was all that
/// stopped — an off-table `u` in one block and `v = 2α − u` in another, chosen
/// once α is known, summing to zero — and it is constructible the moment ONE
/// `verify_wexp_stage` call moves below the lookup. It cannot move below it now:
/// there is no way to produce the token phase 2 demands after phase 2 has run,
/// and phase 3 CONSUMES the token, so a block is staged exactly once.
///
/// # H3 is voided by the same ordering
///
/// The aggregated multiplicity column `M` is an unconstrained field vector —
/// nothing range-checks it and nothing ties it to a count — and an `M` fitted to
/// a KNOWN α pays for any witness value whatsoever
/// (`redteam_sharedalpha::a_multiplicity_fitted_to_a_known_alpha_pays_for_any_
/// witness_at_all` does the arithmetic). What refuses it is that `M`'s root is
/// absorbed BEFORE the first α, so a fitted column moves α and the fit
/// evaporates. `M` is sound because of an ORDER, and for no other reason —
/// which is why the order is a type.
pub struct StagedBlock<'a> {
    p: &'a WexpParams,
    proof: &'a CommittedWideExpProof,
    hib: u32,
    /// The run's privacy bit, from `AttnPublic::private_run` — see
    /// [`verify_wexp_block_finish`]. Carried so the width and hiding class the
    /// `s_max` limbs were STAGED under cannot differ from the ones they are
    /// OPENED under.
    private: bool,
    /// `HidingPolicy::ACTIVATIONS`, staged for the same reason.
    acts: bool,
}

impl<'a> StagedBlock<'a> {
    /// The DERIVED `hi_bits` phase 1 computed from the table's config.
    pub fn hi_bits(&self) -> u32 {
        self.hib
    }
    /// The run's privacy bit, as staged.
    pub fn is_private(&self) -> bool {
        self.private
    }
}

/// **PHASE 1 of the block verifier: every screen that runs before a challenge is
/// squeezed, then the statement absorb.** Split out for the SHARED-α arm, which
/// has to absorb EVERY block's columns before it may squeeze the layer's α's
/// ([`crate::logup_ftree_verify::verify_ftree_shared_with`]). The per-block arms
/// call it too, so there is one body and a screen cannot hold on one arm only.
///
/// Returns the [`StagedBlock`] token — read its doc for why this is not a `u32`.
pub fn verify_wexp_stage<'a>(
    p: &'a WexpParams,
    tab: &TabExp,
    transcript: &mut Transcript,
    proof: &'a CommittedWideExpProof,
    // **IS THIS RUN PRIVATE?** — `AttnPublic::private_run`, stored on the token
    // and read by phase 3. Nothing here branches on it: the `s_max` roots
    // [`absorb_statement`] binds are the same bytes either way, and the width
    // and hiding class it decides are phase 3's.
    private: bool,
    // `HidingPolicy::ACTIVATIONS` off the statement — `AttnPublic::
    // hide_activations`. Staged with `private`; see [`fused_col_hides`].
    acts: bool,
) -> Option<StagedBlock<'a>> {
    let (rows, cols) = (p.rows(), p.cols());
    if tab.cfg != p.cfg || tab.t.len() != 1usize << tab.live_bits {
        return None;
    }
    let span = rho_span_bits(p.n_dim_vars, p.cfg.frac_bits);
    let hib = hi_bits(tab.live_bits, span)?;
    // **THE FUSED-ARM SCREEN, and it is an EQUALITY like the lookup arm's.** The
    // arm is a property of the PROCESS, read from the same flag on both sides;
    // a proof that carries the other arm's shape is refused here, before a
    // single root is absorbed, rather than parsed into whichever argument its
    // own lengths suggest.
    let fused = wexp_fused_on();
    // **THE ACTIVATION CLASS'S PRECONDITION, ON THE AUDITOR'S SIDE TOO**
    // (`fix-one-grep-for-siblings`): `fused_col_hides` panics by name when
    // `ZKML_HIDE=activations` is set without the fusion, and an auditor
    // configured that way would otherwise derive an OPEN class and refuse an
    // honest hiding proof with a `v.len()` mismatch instead of the reason.
    // Read here, unconditionally, and discarded — phase 3 derives it again from
    // the same one function.
    let _ = fused_col_hides(private, acts);
    if proof.fused.is_some() != fused {
        return None;
    }
    let (n_col_roots, n_sm_roots) = if fused { (1, 1) } else { (N_COLS, N_SM_COLS) };
    if proof.col_comms.len() != n_col_roots
        || proof.sm_comms.len() != n_sm_roots
        || proof.denom.len() != rows
    {
        return None;
    }
    // **`s_max` IS STILL BOUNDED — the check moved, it did not go.** The reveal
    // path screened every published `s_max` with `smax_ok`: an exact dyadic at
    // `frac_bits` of magnitude below `2^MAX_SMAX_BITS`, so that a reconstructed
    // scaled score is an integer and field equality is integer equality. With the
    // value committed there is nothing to screen, so both halves are enforced by
    // CONSTRUCTION instead: `s_max` is only ever read as
    // `(SM_LO + 2^live·SM_HI − OFF)·2^-frac` ([`scaled_claim`]), which is exact at
    // `frac_bits` for any limbs at all, and the two lookup slots below bound the
    // limbs to `live_bits + hi_bits = span + 1` bits. This clause is what keeps
    // that width inside the old one — it is the SAME accept set, restricted.
    if tab.live_bits + hib > crate::stark::wide_exp_ext::MAX_SMAX_BITS {
        return None;
    }
    // The denominator is REVEALED now, so it needs the tight shape bound the
    // reveal path derived for it; the row slot below ties it to `Σ_c e`, and
    // this keeps that field tie an INTEGER tie (`d < p`).
    let ceiling = crate::stark::wide_exp_ext::denominator_ceiling(cols, &p.cfg)?;
    if proof.denom.iter().any(|&d| (d as u128) > ceiling) {
        return None;
    }
    // THE ARM SCREEN, and it runs HERE — before any lookup arithmetic and before
    // the shared arm's pre-pass can absorb a block whose arm this process did not
    // ask for. Which arm ran is a property of the PROCESS, read from the same
    // flags on both sides. Both (all three) arms are sound; accepting whichever
    // arrives makes the weakest of any future set reachable for free.
    if proof.lookup.arm() != wexp_arm() {
        return None;
    }
    let pcs = LigeroPcs { queries: QUERIES };
    absorb_statement(transcript, p, &proof.col_comms, &proof.sm_comms, &proof.denom, &pcs);
    Some(StagedBlock { p, proof, hib, private, acts })
}

/// **PHASE 2, SHARED-α: ONE λ, μ and [`SHARED_ALPHA_INSTANCES`] α's for a whole
/// layer's blocks.**
///
/// Every block arrives as a [`StagedBlock`], which is the type-level statement
/// that phase 1 ran over it before any of this function's challenges existed.
/// `n_blocks` is the layer's PUBLIC block count (`causal_blocks × n_q_heads`),
/// and a `staged` of any other length is refused: the lookup cannot run without
/// every block staged, which is the runtime half of the same obligation.
///
/// Returns `(λ, μ)` and, per block and in the same order, each instance's
/// `(ζ_b, w_b(ζ_b))` pair — the same pairs [`verify_wexp_block_finish`] gets out
/// of the per-block arms, so phase 3 is arm-independent.
pub fn verify_wexp_shared_lookup<'a, 'b>(
    tab: &TabExp,
    staged: &'b [StagedBlock<'a>],
    n_blocks: usize,
    shared: &FTreeSharedTableProof,
    transcript: &mut Transcript,
    // **IS THIS RUN PRIVATE?** — the statement's `hiding.weights() ||
    // hiding.x0()`, threaded from `AttnPublic::private_run`. It decides whether
    // this family's fraction-tree MULTIPLICITY COLUMN carries a hiding pad, via
    // `logup_ftree_verify::multiplicity_hides`, which is where the argument and
    // the `T`-ceiling live. Not a hiding bit itself.
    private: bool,
) -> Option<(E, E, Vec<[LkPoint<(Vec<E>, E)>; SHARED_ALPHA_INSTANCES]>)> {
    // THE PUBLIC BLOCK COUNT, and it is a screen and not an assertion: a layer
    // that staged `B − 1` blocks and then ran the lookup would be checking the
    // table side against a witness union that is missing one block's leaves.
    if staged.is_empty() || staged.len() != n_blocks {
        return None;
    }
    // One table for the layer, so one `hi_bits`: the blocks differ in arity,
    // never in the config the table is derived from. And ONE privacy bit: every
    // token must have been staged under the run this lookup is hiding for, or
    // the `s_max` limbs were committed at a width phase 3 will not open at.
    let hib = staged[0].hib;
    if staged.iter().any(|st| st.hib != hib || st.private != private) {
        return None;
    }
    let pcs = LigeroPcs { queries: QUERIES };
    // λ and μ are SHARED TOO, and they have to be: the table every block's
    // witness side is checked against is `merged_table(tab, hib, λ, μ)`, so a
    // per-block λ would be a per-block table and there would be nothing to share.
    let lambda = challenge_goldilocks2(transcript);
    let mu = challenge_goldilocks2(transcript);
    let table = merged_table(tab, hib, lambda, mu);
    // TWO sides per block, ELEMENT then ROW ([`SplitSides`]), with their arities
    // DERIVED from the block's public shape — never from the side's own layer
    // count, which `verify_side` screens against these.
    let mut sides = Vec::with_capacity(2 * staged.len());
    let mut n_vars = Vec::with_capacity(2 * staged.len());
    for st in staged {
        let WexpLookup::FTreeShared(insts) = &st.proof.lookup else { return None };
        sides.push(crate::logup_ftree_verify::SharedBlockSides(std::array::from_fn(
            |k| &insts[k].elem,
        )));
        sides.push(crate::logup_ftree_verify::SharedBlockSides(std::array::from_fn(
            |k| &insts[k].row,
        )));
        n_vars.extend(split_side_vars(st.p));
    }
    let n_t = table.len().next_power_of_two().trailing_zeros() as usize;
    // **THE FLOOR IS A GATE** — `wire::VERSION` 25. The one-α arm was `2^-97.5`
    // at the reference layer against a `2^-100` floor and nothing computed it;
    // this refuses the shape rather than proving over it. It is public-shape
    // arithmetic on both sides, so an honest prover never reaches it.
    if crate::logup_ftree_verify::shared_alpha_soundness_bits(&n_vars, n_t)
        < crate::hash_pcs::MIN_SOUNDNESS_BITS
    {
        return None;
    }
    let hide_m = crate::logup_ftree_verify::multiplicity_hides(n_t, pcs.queries, private);
    let out = verify_ftree_shared(&table, &n_vars, &sides, shared, &pcs, transcript, hide_m)?;
    // Re-pair the flat side list per block: entry `2b` is block `b`'s element
    // side, `2b + 1` its row side.
    let mut it = out.into_iter();
    let mut per_block = Vec::with_capacity(staged.len());
    while let (Some(e), Some(r)) = (it.next(), it.next()) {
        let [e0, e1] = e;
        let [r0, r1] = r;
        per_block.push([
            LkPoint::Split { elem: e0, row: r0 },
            LkPoint::Split { elem: e1, row: r1 },
        ]);
    }
    (per_block.len() == staged.len()).then_some((lambda, mu, per_block))
}

/// Verify one committed 2-position wide-exp block.
///
/// Returns the emitted scaled-scores claim and the per-row softmax denominators
/// as exact integers — the same pair
/// [`crate::stark::wide_exp_ext::verify_wide_exp_block_ext`] plus
/// [`crate::stark::wide_exp_ext::exp_denominators`] return, so the caller's
/// requant tie is unchanged.
///
/// The three phases are [`verify_wexp_stage`], the per-block lookup below, and
/// [`verify_wexp_block_finish`]. **The SHARED-α arm does not come through here**
/// — it runs phase 1 for every block of the layer, then one
/// [`verify_wexp_shared_lookup`], then phase 3 per block — so this function
/// refuses it outright (phase 1's arm screen does).
pub fn verify_committed_wide_exp(
    p: &WexpParams,
    tab: &TabExp,
    exp_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &CommittedWideExpProof,
    // **IS THIS RUN PRIVATE?** — the statement's `hiding.weights() ||
    // hiding.x0()`, threaded from `AttnPublic::private_run`. It decides whether
    // this family's fraction-tree MULTIPLICITY COLUMN carries a hiding pad, via
    // `logup_ftree_verify::multiplicity_hides`, which is where the argument and
    // the `T`-ceiling live. Not a hiding bit itself.
    private: bool,
) -> Option<(EvalClaim<E>, Vec<u128>)> {
    let staged = verify_wexp_stage(p, tab, transcript, proof, private, wexp_activations_hide_on())?;
    let hib = staged.hib;
    let n_vars = p.n_vars();
    let pcs = LigeroPcs { queries: QUERIES };

    // ---- the merged lookup (4 slots) --------------------------------------
    let lambda = challenge_goldilocks2(transcript);
    let mu = challenge_goldilocks2(transcript);
    let table = merged_table(tab, hib, lambda, mu);
    let lk_vars = n_vars + N_LK_SLOTS.trailing_zeros() as usize;
    // NO LIFT — see [`WexpLookup`]. `table` and the virtual witness are already
    // GF(p²)-valued on this argument, because λ and μ have to be.
    let (pt_b, want_w_b) = match &proof.lookup {
        WexpLookup::Logup(inst) => {
            verify_logup_virtual_ext(&table, lk_vars, &pcs, transcript, inst)?
        }
        WexpLookup::FTree(f) => {
            let n_t = table.len().next_power_of_two().trailing_zeros() as usize;
            let hide_m =
                crate::logup_ftree_verify::multiplicity_hides(n_t, pcs.queries, private);
            verify_ftree_virtual(&table, lk_vars, &pcs, transcript, f, hide_m)?
        }
        // Unreachable: the arm screen in `verify_wexp_stage` already refused it.
        WexpLookup::FTreeShared(_) => return None,
    };
    drop(table);
    let pts = [LkPoint::Broadcast((pt_b, want_w_b))];
    verify_wexp_block_finish(staged, tab, lambda, mu, &pts, exp_claim, transcript)
}

/// **WHERE A COLUMN CLAIM GOES** — the one seam between the as-built arm and the
/// fused one ([`wexp_fused_on`]).
///
/// On the as-built arm a claim is discharged where it is raised, by
/// `verify_ext` against that column's own root. On the fused arm the SAME call
/// records an [`EvalClaim`] on the fusion at [`fused_point`] and the whole list
/// is discharged once, at the end of the block. Routing both through one method
/// is what keeps the two arms raising the same claims in the same order: a
/// clause that held on one arm only would be a divergence of exactly the kind
/// `GATE_DISCIPLINE.md` §6 is about.
enum WexpSink<'a> {
    Direct(&'a LigeroPcs),
    Fused { col: Vec<EvalClaim<E>>, sm: Vec<EvalClaim<E>> },
}

impl WexpSink<'_> {
    /// One element-arity claim: `cols[slot]` at `z`, value `v`.
    #[allow(clippy::too_many_arguments)]
    fn col(
        &mut self,
        proof: &CommittedWideExpProof,
        slot: usize,
        z: &[E],
        v: E,
        pf: Option<&LigeroProofExt>,
        n_vars: usize,
        t: &mut Transcript,
    ) -> bool {
        match self {
            WexpSink::Direct(pcs) => match pf {
                Some(pf) => pcs.verify_ext(&proof.col_comms[slot], z, v, pf, n_vars, t),
                None => false,
            },
            WexpSink::Fused { col, .. } => {
                col.push(EvalClaim { point: fused_point(z, slot, N_COL_SLOT_VARS), value: v });
                true
            }
        }
    }

    /// One row-arity `s_max` limb claim. The commitment is REBUILT at the
    /// derived hiding class on both arms, for the reason [`sm_n_vars`] gives.
    #[allow(clippy::too_many_arguments)]
    fn sm(
        &mut self,
        proof: &CommittedWideExpProof,
        slot: usize,
        z: &[E],
        v: E,
        pf: Option<&LigeroProofExt>,
        sm_nv: usize,
        private: bool,
        t: &mut Transcript,
    ) -> bool {
        match self {
            WexpSink::Direct(pcs) => match pf {
                Some(pf) => pcs.verify_ext(
                    &LigeroCommitment::with_hiding(proof.sm_comms[slot].root, private),
                    z,
                    v,
                    pf,
                    sm_nv,
                    t,
                ),
                None => false,
            },
            WexpSink::Fused { sm, .. } => {
                sm.push(EvalClaim { point: fused_point(z, slot, N_SM_SLOT_VARS), value: v });
                true
            }
        }
    }

    /// **THE FUSED DISCHARGE.** Both claim lists reduced to one point each by
    /// [`crate::resident::reduce::verify_batch_claims`], then one `verify_ext`
    /// per commitment. No-op on the as-built arm, where every claim was already
    /// discharged where it was raised.
    ///
    /// ORDER: element-arity batch, element-arity opening, row-arity batch,
    /// row-arity opening. The prover's twin writes them in the same order, and
    /// each batch absorbs its whole claim list before squeezing its own `α`
    /// (`verify_batch_n_core_ext`), so no challenge here precedes the values it
    /// weighs.
    fn discharge(
        self,
        proof: &CommittedWideExpProof,
        p: &WexpParams,
        private: bool,
        acts: bool,
        t: &mut Transcript,
    ) -> Option<()> {
        let (col, sm) = match self {
            WexpSink::Direct(_) => return Some(()),
            WexpSink::Fused { col, sm } => (col, sm),
        };
        let f = proof.fused.as_ref()?;
        let pcs = LigeroPcs { queries: QUERIES };
        // **THE ACTIVATION HIDING CLASS IS DERIVED, EXACTLY LIKE `s_max`'s.**
        // `fused_col_hides` is `private` (off the statement) AND the process's
        // `ZKML_HIDE=activations`; nothing is decoded from the proof, and
        // `LigeroCommitment::get` ships only a root, so a prover cannot declare
        // a class. `verify_ext` then refuses in BOTH directions — an open
        // commitment where hiding is expected disagrees about `v.len()` and
        // about the mask row, and a hiding one where open is expected does the
        // same with the sign flipped.
        let hide_col = fused_col_hides(private, acts);
        let cnv = fused_col_n_vars_at(p, hide_col);
        let col = fused_col_claims(col, cnv);
        // THE EVALUATION BUDGET — [`COL_EVALS_MAX`]. Claims plus holes is
        // `N_COLS · m` on an honest block, so this caps `m`.
        if col.len() + f.col_extra.len() > COL_EVALS_MAX {
            return None;
        }
        // SLOT-COLLAPSED (#109 P2): over `n_vars`, with `ρ` squeezed after the
        // claims and the holes; the emitted point is `r ‖ ρ ‖ 0^pad`, a point of
        // the same fused multilinear, opened below exactly as before.
        let c = {
            let _g = crate::profile::scope("vfy.batch");
            crate::stark::attn::ext::verify_batch_slots_collapsed_ext(
                p.n_vars(),
                N_COL_SLOT_VARS,
                N_COLS,
                cnv,
                &col,
                &f.col_extra,
                &f.col_batch.sumcheck,
                f.col_batch.f_final,
                t,
            )?
        };
        if !pcs.verify_ext(
            &LigeroCommitment::with_hiding(proof.col_comms[0].root, hide_col),
            &c.point,
            c.value,
            &f.col_open,
            cnv,
            t,
        ) {
            return None;
        }
        let snv = fused_sm_n_vars(p.n_row_vars, private);
        let c = crate::resident::reduce::verify_batch_claims(snv, &sm, t, &f.sm_batch)?;
        if !pcs.verify_ext(
            &LigeroCommitment::with_hiding(proof.sm_comms[0].root, private),
            &c.point,
            c.value,
            &f.sm_open,
            snv,
            t,
        ) {
            return None;
        }
        Some(())
    }
}

/// **PHASE 3: everything after the lookup.** One body for all three arms — the
/// openings at each lookup point, the two degree-1 openings, the stacked
/// zero-check, the exp claim and the emitted scaled claim.
///
/// `pts` are the lookup's `(ζ, w(ζ))` pairs, from whichever arm ran: ONE for the
/// per-block arms, [`SHARED_ALPHA_INSTANCES`] for the shared one.
///
/// # WHY THE SHARED ARM PAYS A SET OF OPENINGS PER INSTANCE
///
/// A witness side's leaves are VIRTUAL — never committed, never absorbed — and
/// the ONLY thing that says instance `k`'s tree was built over THIS block's
/// columns is the clause below, which rebuilds the merged lookup witness at
/// `ζ_k` out of openings of those columns. Skip it for the second instance and
/// that instance is an argument about a multiset the prover may pick after
/// seeing α₂; the two α's would then be independent challenges on two DIFFERENT
/// polynomials and the bound would not square. See
/// [`crate::logup_ftree_verify::shared_alpha_soundness_bits`]'s closing section
/// — this is the hypothesis it names, and this loop is where it is paid.
///
/// Phase 3 CONSUMES the [`StagedBlock`], so a block is finished at most once and
/// against exactly the proof phase 1 absorbed — not a look-alike the caller
/// passed alongside it.
pub fn verify_wexp_block_finish(
    staged: StagedBlock<'_>,
    tab: &TabExp,
    lambda: E,
    mu: E,
    pts: &[LkPoint<(Vec<E>, E)>],
    exp_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> Option<(EvalClaim<E>, Vec<u128>)> {
    // **IS THIS RUN PRIVATE?** rides on the TOKEN — the statement's
    // `hiding.weights() || hiding.x0()`, threaded from `AttnPublic::private_run`
    // into `verify_wexp_stage` and carried here, exactly as the prover's
    // `StagedWexpBlock::private` is. It decides the `s_max` limb columns' WIDTH
    // and their hiding class at once ([`sm_n_vars`]): both are DERIVED, neither
    // is on the wire, and the commitment is REBUILT at the derived class below
    // rather than compared against a decoded bit. On the token rather than a
    // parameter so that the bit phase 1 staged with and the bit phase 3 opens
    // with cannot differ.
    let (p, proof, private, acts) = (staged.p, staged.proof, staged.private, staged.acts);
    let n_vars = p.n_vars();
    if pts.is_empty() || exp_claim.point.len() != n_vars {
        return None;
    }
    // **THE FORM SCREEN.** A shared-arm proof is finished with `Split` claims
    // and nothing else, a per-block one with `Broadcast`; every point has
    // exactly the arity its side was proven at. The caller derives `pts` from
    // the lookup it verified, so this refuses a wiring defect, not a forgery —
    // but a broadcast claim on a split proof would read the row slots off the
    // ELEMENT side, which never contained them.
    let shared = matches!(proof.lookup, WexpLookup::FTreeShared(_));
    let [ne, nr] = split_side_vars(p);
    let form_ok = |pt: &LkPoint<(Vec<E>, E)>| match pt {
        LkPoint::Broadcast((z, _)) => {
            !shared && z.len() == n_vars + N_LK_SLOTS.trailing_zeros() as usize
        }
        LkPoint::Split { elem, row } => shared && elem.0.len() == ne && row.0.len() == nr,
    };
    if !pts.iter().all(form_ok) {
        return None;
    }
    let pcs = LigeroPcs { queries: QUERIES };
    // **WHERE EVERY OPENING IN THIS BODY GOES.** One seam, chosen ONCE from the
    // shape `verify_wexp_stage` has already screened against the process's own
    // flag.
    let mut sink = if proof.fused.is_some() {
        WexpSink::Fused { col: Vec::with_capacity(COL_CLAIMS), sm: Vec::with_capacity(SM_CLAIMS) }
    } else {
        WexpSink::Direct(&pcs)
    };
    let opens = proof.fused.is_none();
    // **PER α-INSTANCE, ON BOTH ARMS.** Every instance raises its own set of
    // column and `s_max` claims (see the loop below for why that is soundness
    // and not overhead), so the counts are `ni` times the per-block ones. On the
    // FUSED arm the `*_proof` vectors are EMPTY — the claims are discharged
    // once, by `sink.discharge`, not opened here.
    let ni = pts.len();
    if proof.open_lk.len() != N_COLS * ni
        || proof.open_lk_proof.len() != if opens { N_COLS * ni } else { 0 }
    {
        return None;
    }
    if proof.open_sm_lk.len() != N_SM_COLS * ni
        || proof.open_sm_lk_proof.len() != if opens { N_SM_COLS * ni } else { 0 }
    {
        return None;
    }
    // The `s_max` limbs' committed width — `n_row_vars` on an open run, 13 under
    // a private one. See [`sm_n_vars`].
    let sm_nv = sm_n_vars(p.n_row_vars, private);
    for (k, lk) in pts.iter().enumerate() {
        let (elem, row) = match lk {
            LkPoint::Broadcast(e) => (e, None),
            LkPoint::Split { elem, row } => (elem, Some(row)),
        };
        let pt_b = &elem.0;
        let lk_lo = pt_b[..n_vars].to_vec();
        for c in 0..N_COLS {
            let i = k * N_COLS + c;
            if !sink.col(
                proof,
                c,
                &lk_lo,
                proof.open_lk[i],
                proof.open_lk_proof.get(i),
                n_vars,
                transcript,
            ) {
                return None;
            }
        }
        // The two `s_max` slots are the row-arity columns BROADCAST over the
        // column bits, and the multilinear extension of a broadcast is the row
        // column's own extension at the row half of the point —
        // `Σ_c eq(c, x_c) = 1`. So the opening is at `pt_b`'s row variables, and
        // it is a row-arity opening.
        //
        // **AND IT IS PER INSTANCE, not once.** Each α gives its own `ζ_k`, so
        // `slot2`/`slot3` below are `SM_LO`/`SM_T0`/`SM_HI` evaluated at THAT
        // instance's row point; one opening would leave the other instance's
        // `want_w_b` tied to nothing. The claim is a function of `ζ_k` and is
        // not instance-independent.
        //
        // **THE WIDTH AND THE CLASS ARE BOTH DERIVED.** [`sm_n_vars`]
        // zero-extends the limb columns to a width the hiding pad is legal at,
        // and the commitment is REBUILT with the derived bit — `proof_wire`'s
        // `LigeroCommitment::get` carries only the root, so an out-of-process
        // auditor's decoded `hide` is `false` unconditionally and comparing it
        // would refuse every honest hiding proof that crossed a file.
        // `verify_ext` then refuses in BOTH directions: an unpadded opening
        // against a derived `true` fails the `(true, Some(r))` arm, a padded one
        // against a derived `false` fails `(false, None)`.
        //
        // **SPLIT FORM** ([`SplitSides`]): the row slots were their own side, so
        // the row point is that side's `ζ_row` minus its slot bit, not the row
        // half of the element side's point.
        let row_pt = match row {
            None => &pt_b[p.n_col_vars..n_vars],
            Some((zr, _)) => &zr[..p.n_row_vars],
        };
        let lk_row = sm_point(row_pt, p.n_row_vars, private);
        for c in 0..N_SM_COLS {
            let i = k * N_SM_COLS + c;
            if !sink.sm(
                proof,
                c,
                &lk_row,
                proof.open_sm_lk[i],
                proof.open_sm_lk_proof.get(i),
                sm_nv,
                private,
                transcript,
            ) {
                return None;
            }
        }
        // Rebuild the (virtual) lookup witness at `pt_b` from the constituents.
        let (o, sm) = (&proof.open_lk[k * N_COLS..], &proof.open_sm_lk[k * N_SM_COLS..]);
        let eqhi = eq_weights_ext(&pt_b[n_vars..]);
        let slot0 = o[C_LO] + lambda * o[C_T0];
        let slot1 = o[C_HI] + mu;
        let slot2 = sm[SM_LO] + lambda * sm[SM_T0];
        let slot3 = sm[SM_HI] + mu;
        let ok = match row {
            None => eqhi[0] * slot0 + eqhi[1] * slot1 + eqhi[2] * slot2 + eqhi[3] * slot3 == elem.1,
            Some((zr, want_r)) => {
                let eqr = eq_weights_ext(&zr[p.n_row_vars..]);
                eqhi[0] * slot0 + eqhi[1] * slot1 == elem.1
                    && eqr[0] * slot2 + eqr[1] * slot3 == *want_r
            }
        };
        if !ok {
            return None;
        }
    }

    // ---- the two DEGREE-1 slots, by OPENING --------------------------------
    let ch = challenges(transcript, p);
    if proof.open_d1.len() != D1_OPENS.len()
        || proof.open_d1_proof.len() != if opens { D1_OPENS.len() } else { 0 }
    {
        return None;
    }
    let d1_pts = d1_points(p, &ch.tau, &ch.theta);
    for (k, &(col, at_row)) in D1_OPENS.iter().enumerate() {
        if !sink.col(
            proof,
            col,
            &d1_pts[usize::from(at_row)],
            proof.open_d1[k],
            proof.open_d1_proof.get(k),
            n_vars,
            transcript,
        ) {
            return None;
        }
    }

    // ---- the stacked zero-check -------------------------------------------
    // The discharged slots leave the sum-check and enter the TARGET. Same scalar
    // equation as when all six were stacked, so the claim is unchanged — but the
    // two summands now come from openings the clause above bound, not from a
    // field the proof carries.
    let target = zc_target(&ch.nu, &ch.theta, &proof.denom) - d1_value(p, &ch.nu, &proof.open_d1);
    let (zpt, zprod) =
        verify3_ext(target, n_vars + N_ZC_SLOTS.trailing_zeros() as usize, &proof.zc, transcript)?;
    let zlo = zpt[..n_vars].to_vec();
    if proof.open_zc.len() != N_COLS
        || proof.open_zc_proof.len() != if opens { N_COLS } else { 0 }
    {
        return None;
    }
    for c in 0..N_COLS {
        if !sink.col(
            proof,
            c,
            &zlo,
            proof.open_zc[c],
            proof.open_zc_proof.get(c),
            n_vars,
            transcript,
        ) {
            return None;
        }
    }
    let mut cols_at = [E::zero(); N_COLS];
    cols_at.copy_from_slice(&proof.open_zc);
    let live_shift = lift(B::from(1u64 << tab.live_bits));
    // `mm` at the zero-check point is DERIVED, never read off the proof — see
    // [`slot_fg`].
    let fg = slot_fg(&cols_at, block_mask_mle(p, &zlo), &ch.nu, live_shift);
    let zeqhi = eq_weights_ext(&zpt[n_vars..]);
    // Every remaining slot weighs `eq(τ,·)`, closed-form here.
    let eq_tau = eq_point(&ch.tau, &zlo);
    let (mut fv, mut gv, mut wv) = (E::zero(), E::zero(), E::zero());
    for j in 0..N_ZC_SLOTS {
        if !SLOT_ACTIVE[j] {
            continue;
        }
        wv += zeqhi[j] * eq_tau;
        fv += zeqhi[j] * fg[j].0;
        gv += zeqhi[j] * fg[j].1;
    }
    if fv != proof.zc_f || gv != proof.zc_g || zprod != wv * fv * gv {
        return None;
    }

    // ---- the exp claim ------------------------------------------------------
    if proof.e_at_proof.len() != usize::from(opens) {
        return None;
    }
    if !sink.col(
        proof,
        C_E,
        &exp_claim.point,
        proof.e_at,
        proof.e_at_proof.first(),
        n_vars,
        transcript,
    ) {
        return None;
    }
    if proof.e_at != exp_claim.value {
        return None;
    }

    // ---- the emitted scaled claim -------------------------------------------
    let pt_s = crate::stark::wide_exp_ext::post_reveal_point(transcript, n_vars);
    if proof.out_at_proof.len() != if opens { 2 } else { 0 } {
        return None;
    }
    for (k, &col) in [C_LO, C_HI].iter().enumerate() {
        if !sink.col(
            proof,
            col,
            &pt_s,
            proof.out_at[k],
            proof.out_at_proof.get(k),
            n_vars,
            transcript,
        ) {
            return None;
        }
    }
    // **NO MASK TIE SINCE v33.** It pinned a committed `mm` column to
    // [`block_mask_mle`] by one opening here; `mm` is no longer committed, and
    // [`scaled_claim`] evaluates the closed form at `pt_s` itself.
    // **`s_max` AT THE EMITTED POINT IS OPENED, NOT HANDED.** The claim the
    // caller chains is `s̃max(ρ) − …`, and `ρ` is `pt_s`'s row half. Two
    // openings against the roots `absorb_statement` bound before a single
    // challenge was squeezed; the LogUp above is what bounds the same two
    // columns' limbs.
    let out_row = sm_point(&pt_s[p.n_col_vars..], p.n_row_vars, private);
    if proof.sm_at.len() != 2 || proof.sm_at_proof.len() != if opens { 2 } else { 0 } {
        return None;
    }
    for (k, &col) in [SM_LO, SM_HI].iter().enumerate() {
        if !sink.sm(
            proof,
            col,
            &out_row,
            proof.sm_at[k],
            proof.sm_at_proof.get(k),
            sm_nv,
            private,
            transcript,
        ) {
            return None;
        }
    }
    // **AND THE FUSED ARM'S ONE DISCHARGE** — after every claim is raised, and
    // after `pt_s`, which is the last point any of them lives at. On the
    // as-built arm this is a no-op and no byte of the transcript moves.
    let claim = scaled_claim(p, tab, &proof.sm_at, &proof.out_at, pt_s);
    sink.discharge(proof, p, private, acts, transcript)?;
    let d_int: Vec<u128> = proof.denom.iter().map(|&d| d as u128).collect();
    Some((claim, d_int))
}

/// The emitted scaled-scores claim, from FOUR openings — two of the
/// element-arity columns and two of the row-arity `s_max` limbs — and the
/// closed-form mask [`block_mask_mle`]`(pt_s)` (an opening of a committed `mm`
/// column until #109 P6).
///
/// **Byte-for-byte the reveal path's own reconstruction**
/// (`scaled = s_max − rho·2^-frac − 2^CAUSAL_MASK_MAGNITUDE_LOG2·1{masked}`),
/// re-expressed at a point: `rho = u − OFF·mm` and `u = lo + 2^live·hi` are both
/// LINEAR in committed columns, and the mask term is the public closed form.
/// So the claim the caller chains is the same
/// object it was before, and no sum-check is needed to produce it.
///
/// `s_max` is now the SAME shape: `s_max = (SM_LO + 2^live·SM_HI − OFF)·2^-frac`,
/// linear in two committed row-arity columns, so its evaluation at `pt_s`'s row
/// half comes out of two openings rather than out of a published vector.
pub fn scaled_claim(
    p: &WexpParams,
    tab: &TabExp,
    sm_at: &[E],
    out_at: &[E; 2],
    pt_s: Vec<E>,
) -> EvalClaim<E> {
    let live_shift = lift(B::from(1u64 << tab.live_bits));
    let u_at = out_at[0] + live_shift * out_at[1];
    let off = lift(embed_i128(p.off()));
    let mm_at = block_mask_mle(p, &pt_s);
    let rho_at = u_at - off * mm_at;
    let inv = lift(pow2::<B>(-(p.cfg.frac_bits as i32)));
    let mask_off = lift(crate::stark::wide_exp_ext::mask_offset());
    let smax_at = (sm_at[0] + live_shift * sm_at[1] - off) * inv;
    let value = smax_at - rho_at * inv - mask_off * mm_at;
    EvalClaim { point: pt_s, value }
}

fn eq_point(tau: &[E], p: &[E]) -> E {
    tau.iter()
        .zip(p)
        .map(|(&t, &x)| t * x + (E::one() - t) * (E::one() - x))
        .fold(E::one(), |a, b| a * b)
}

#[inline]
pub fn embed_i128(v: i128) -> B {
    if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) }
}

// ---------------------------------------------------------------------------
// The honest witness — shared, so the prover cannot build a different object
// from the one the gates check.
// ---------------------------------------------------------------------------

/// The seven element-arity committed columns of one block, the three row-arity
/// `s_max` limb columns, and the one revealed row vector left (`denom`).
///
/// `mm` is the PROVER's mask column — [`block_mask_column`] on an honest
/// witness. It is never committed and never on the wire (#109 P6): the
/// zero-check reads it, and the verifier evaluates [`block_mask_mle`] in its
/// place, so a witness carrying any other mask is refused.
pub struct WexpWitness {
    pub cols: Vec<Vec<B>>,
    pub mm: Vec<B>,
    pub sm: Vec<Vec<B>>,
    pub denom: Vec<u64>,
}

/// The three row-arity `s_max` limb columns — [`SM_LO`], [`SM_T0`], [`SM_HI`].
///
/// `None` exactly where the reveal path's `smax_ok` would have refused, and no
/// wider: the value must be an exact dyadic at `frac_bits` (else
/// [`crate::wide::decompose_exact_dyadic`] refuses) whose offset form
/// `s_max·2^frac + OFF` fits `live_bits + hi_bits = span + 1` bits. An honest
/// `s_max` is a scaled score, so `|s_max·2^frac| < 2^(span−1)` and the offset
/// form sits in the middle half of the range.
pub fn smax_columns(p: &WexpParams, tab: &TabExp, s_max: &[B]) -> Option<Vec<Vec<B>>> {
    let span = rho_span_bits(p.n_dim_vars, p.cfg.frac_bits);
    let hib = hi_bits(tab.live_bits, span)?;
    if s_max.len() != p.rows() || tab.live_bits + hib > crate::stark::wide_exp_ext::MAX_SMAX_BITS {
        return None;
    }
    let live_mask = (1u64 << tab.live_bits) - 1;
    let mut sm: Vec<Vec<B>> = vec![Vec::with_capacity(p.rows()); N_SM_COLS];
    for &m in s_max {
        let (neg, mag) = crate::wide::decompose_exact_dyadic::<B>(
            m,
            p.cfg.frac_bits,
            crate::stark::wide_exp_ext::MAX_SMAX_BITS,
        )?;
        let signed = if neg { -(mag as i128) } else { mag as i128 };
        let v = signed + p.off();
        if v < 0 || v >= (1i128 << (tab.live_bits + hib)) {
            return None;
        }
        let (lo, hi) = ((v as u64) & live_mask, (v as u64) >> tab.live_bits);
        sm[SM_LO].push(B::from(lo));
        sm[SM_T0].push(B::from(tab.t[lo as usize]));
        sm[SM_HI].push(B::from(hi));
    }
    Some(sm)
}

/// Build the honest witness from the SAME `(s_max, rho)` the reveal path
/// produces. `None` exactly where an honest prover cannot proceed: a residual
/// outside the DERIVED span, or a row with no causal zero.
pub fn build_witness(
    p: &WexpParams,
    tab: &TabExp,
    s_max: &[B],
    rho: &[i64],
) -> Option<WexpWitness> {
    let (rows, cols) = (p.rows(), p.cols());
    if s_max.len() != rows || rho.len() != rows * cols {
        return None;
    }
    let span = rho_span_bits(p.n_dim_vars, p.cfg.frac_bits);
    let hib = hi_bits(tab.live_bits, span)?;
    let off = p.off();
    let live_mask = (1u64 << tab.live_bits) - 1;
    let mut cs: Vec<Vec<B>> = vec![Vec::with_capacity(rows * cols); N_COLS];
    let mut denom = Vec::with_capacity(rows);
    let mm = block_mask_column(p);

    for r in 0..rows {
        let mut attained = None;
        let mut d: u128 = 0;
        for c in 0..cols {
            let i = r * cols + c;
            let m = !mm[i].is_zero();
            let u_int: i128 = rho[i] as i128 + if m { off } else { 0 };
            // The DERIVED span, enforced on the honest side too: over it, the
            // limbs would silently truncate and the verifier would refuse a
            // proof the prover thought it had built.
            if u_int < 0 || u_int >= (1i128 << (tab.live_bits + hib)) {
                return None;
            }
            let u = u_int as u64;
            let (lo, hi) = (u & live_mask, u >> tab.live_bits);
            let t0 = tab.t[lo as usize];
            let zm = u64::from(hi == 0 && !m);
            let e = zm * t0;
            let att = u64::from(!m && rho[i] == 0 && attained.is_none());
            if att == 1 {
                attained = Some(c);
            }
            d += e as u128;
            cs[C_LO].push(B::from(lo));
            cs[C_HI].push(B::from(hi));
            cs[C_T0].push(B::from(t0));
            cs[C_ZM].push(B::from(zm));
            let hm = B::from(hi) + B::from(u64::from(m));
            cs[C_HINV].push(if hm.is_zero() { B::zero() } else { inv_of(hm) });
            cs[C_E].push(B::from(e));
            cs[C_ATT].push(B::from(att));
        }
        attained?; // no causal zero in this row: `s_max` is not attained
        denom.push(u64::try_from(d).ok()?);
    }
    Some(WexpWitness { cols: cs, mm, sm: smax_columns(p, tab, s_max)?, denom })
}

fn inv_of(b: B) -> B {
    use ark_ff::Field;
    b.inverse().expect("non-zero")
}

/// The stacked `(w, f, g)` columns of the zero-check, over `N_ZC_SLOTS · n`.
/// Prover-side, but it lives here so it is built from [`slot_fg`] — the same
/// body the verifier folds the openings through.
///
/// **PARALLEL, and the correctness argument is about ORDER, not arithmetic.**
/// Every output element is an independent function of its own `(j, i)` —
/// nothing is contracted across either axis — so the only way a parallel map
/// can differ from the serial loop is by permuting the output. Writing through
/// `par_iter_mut` into three preallocated `N_ZC_SLOTS · n` vectors pins each
/// element to its index, so the order is structural rather than a property of
/// the scheduler, and the result is bit-identical at any thread count.
/// `zc_columns_is_the_serial_body_element_for_element` is the gate.
///
/// **No longer on the prove path (#109 P3):** the prover reads the same values
/// through [`zc_rows`] inside the zero-check's round 0 and never stores these
/// `3·N_ZC_SLOTS·n` elements. Kept verbatim as the positional reference and
/// the A/B baseline.
pub fn zc_columns_materialized(
    p: &WexpParams,
    tab: &TabExp,
    cols: &[Vec<B>],
    mm: &[B],
    nu: &[E; 8],
    tau: &[E],
) -> (Vec<E>, Vec<E>, Vec<E>) {
    use rayon::prelude::*;
    let n = p.rows() * p.cols();
    let eq_tau = eq_weights_ext(tau);
    let live_shift = lift(B::from(1u64 << tab.live_bits));
    // An inactive slot's three entries are zero, which is what the preallocation
    // already holds — so the pad costs a branch and no write.
    let mut w = vec![E::zero(); N_ZC_SLOTS * n];
    let mut f = vec![E::zero(); N_ZC_SLOTS * n];
    let mut g = vec![E::zero(); N_ZC_SLOTS * n];
    w.par_iter_mut().zip(f.par_iter_mut()).zip(g.par_iter_mut()).enumerate().for_each(
        |(t, ((wt, ft), gt))| {
            let (j, i) = (t / n, t % n);
            if !SLOT_ACTIVE[j] {
                return;
            }
            let mut cv = [E::zero(); N_COLS];
            for (k, item) in cv.iter_mut().enumerate() {
                *item = lift(cols[k][i]);
            }
            let fg = slot_fg(&cv, lift(mm[i]), nu, live_shift);
            *wt = eq_tau[i];
            *ft = fg[j].0;
            *gt = fg[j].1;
        },
    );
    (w, f, g)
}

/// [`zc_columns_materialized`] read one element at a time, for the prover's
/// `prove3_ext_stacked` (#109 P3): `(live, at)` with `at(i) = (w, [(f, g); slot])`
/// at stacked index `j·n + i`; a slot with `!live[j]` is all-zero in the
/// materialised columns and the consumer zeroes it. Same `slot_fg`, same
/// `eq(τ,·)`. `zc_rows_is_zc_columns_element_for_element` is the gate.
pub fn zc_rows<'a>(
    tab: &TabExp,
    cols: &'a [Vec<B>],
    mm: &'a [B],
    nu: &'a [E; 8],
    tau: &[E],
) -> ([bool; N_ZC_SLOTS], impl Fn(usize) -> (E, [[E; 2]; N_ZC_SLOTS]) + Sync + 'a) {
    let eq_tau = eq_weights_ext(tau);
    let live_shift = lift(B::from(1u64 << tab.live_bits));
    let at = move |i: usize| {
        let mut cv = [E::zero(); N_COLS];
        for (k, item) in cv.iter_mut().enumerate() {
            *item = lift(cols[k][i]);
        }
        let fg = slot_fg(&cv, lift(mm[i]), nu, live_shift);
        (eq_tau[i], fg.map(|(f, g)| [f, g]))
    };
    (SLOT_ACTIVE, at)
}

/// The (virtual) LogUp witness, [`N_LK_SLOTS`] slots of `n` each: slot 0 is
/// `lo + λ·t0`, slot 1 is `hi + μ`, and slots 2 and 3 are the same two folds over
/// `s_max`'s limbs, BROADCAST across each row's columns.
///
/// The broadcast is what makes the row-arity columns nameable at an
/// element-arity point: `g(c, r) = f(r)` extends to `f̃(x_r)`, so the verifier's
/// opening is at the row half of the LogUp point and the padding costs no extra
/// column. GF(p²)-valued — see [`merged_table`].
///
/// The PER-BLOCK arms' witness. It is [`lookup_witness_elem`] followed by
/// [`lookup_witness_row`] broadcast, so the shared arm's [`SplitSides`] are the
/// same leaf values with the broadcast copies removed — one body for both.
pub fn lookup_witness(p: &WexpParams, cols: &[Vec<B>], sm: &[Vec<B>], lambda: E, mu: E) -> Vec<E> {
    let n = cols[C_LO].len();
    let mut w = Vec::with_capacity(N_LK_SLOTS * n);
    w.extend(lookup_witness_elem(cols, lambda, mu));
    let row_w = lookup_witness_row(sm, lambda, mu);
    let rows = row_w.len() / 2;
    for slot in 0..2 {
        w.extend((0..n).map(|i| row_w[slot * rows + (i >> p.n_col_vars)]));
    }
    w
}

/// Slots 0 and 1 — `lo + λ·t0` then `hi + μ` — over the `n` element positions:
/// the shared arm's ELEMENT side ([`SplitSides::elem`]).
pub fn lookup_witness_elem(cols: &[Vec<B>], lambda: E, mu: E) -> Vec<E> {
    let n = cols[C_LO].len();
    let mut w = Vec::with_capacity(2 * n);
    w.extend((0..n).map(|i| lift(cols[C_LO][i]) + lambda * lift(cols[C_T0][i])));
    w.extend((0..n).map(|i| lift(cols[C_HI][i]) + mu));
    w
}

/// Slots 2 and 3 — `SM_LO + λ·SM_T0` then `SM_HI + μ` — ONCE PER ROW: the
/// shared arm's ROW side ([`SplitSides::row`]). `s_max` is a per-row value, so
/// this is every value the broadcast slots held, each once.
pub fn lookup_witness_row(sm: &[Vec<B>], lambda: E, mu: E) -> Vec<E> {
    let rows = sm[SM_LO].len();
    let mut w = Vec::with_capacity(2 * rows);
    w.extend((0..rows).map(|r| lift(sm[SM_LO][r]) + lambda * lift(sm[SM_T0][r])));
    w.extend((0..rows).map(|r| lift(sm[SM_HI][r]) + mu));
    w
}

/// The challenge squeeze, exposed so the prover half draws exactly what the
/// verifier does.
pub fn prover_challenges(
    transcript: &mut Transcript,
    p: &WexpParams,
) -> ([E; 8], Vec<E>, Vec<E>) {
    let c = challenges(transcript, p);
    (c.nu, c.tau, c.theta)
}

pub fn prover_zc_target(nu: &[E; 8], theta: &[E], denom: &[u64]) -> E {
    zc_target(nu, theta, denom)
}

#[cfg(test)]
mod tests;
