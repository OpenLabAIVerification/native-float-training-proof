This pre-implementation study records the original design estimates. The [follow-up probe](kill_test_report.md) found work on a step-level `RowMaxSum` floor gate and a joint opening, estimated about `3,750` lines of implementation, and projected `860.7 s/step` on one GPU before the added proof checks. It also measured the historical two-step peak during `opt19` at about `67.3 GiB`. Full-batch proving and 8-GPU cost projections still need end-to-end measurements.

# Scaling `0xF9` to `S = 8,192` (`32 x 256`) for a `488`-Step Epoch

Date: 2026-12-02 | Model: Llama Nano 8M (`8,655,104` params, `L=8`, `d=256`, `4q/1kv`, `d_h=64`, `ffn=1,024`, tied `V=4,096` `[M]`). Target: PLAN `S=8,192` tok/step, `488`-step (`4.0M`-tok) short epoch (`K1-8` val loss `3.04` vs BF16 `2.99` `[M]`).
Tags: `[M]` measured (see the [historical H100 results](../02_proved_training_h100_sxm/README.md)), `[D]` arithmetic, `[E]` estimate, `[C]` paper/vendor.

## 1. Measured `S = 256` Baseline (`0xF9`, H100 SXM `[M]`)

Step 2 steady state (`fd_check=0/8`) recorded `B9_PROVE_MS=27.097s` (`0xB9` main `~16.71s` estimated by subtraction `[D]`, `B3L` `10.022s`, `B3H` `0.361s`), `OPT19_PROVE_S=8.000s` (`7.982s` step 1), and `STEP_WALL_MS=44.648s` (including `7.05s` of debug checks `[D]`). Verification took `2.830s` (`b8=2.348s`, `opt19=0.335s`). The archive was `51,437,852 B` (`49.05 MiB` `[D]`), including `26,716,747 B` (`25.48 MiB` `[D]`) for the main, layer and head proofs and `24,715,769 B` (`23.57 MiB` `[D]`) for `opt19`. Oracle counts were `O1_NANO_3L=65,794,048/66,060,288` (`LAYER_DATA_CEIL_NANO=2^26-2^20`, `99.60%` full `[D]`), `O2=1,626,624` (`(21,3)`, code-indexed, `S`-invariant), and `O_head=63,011,616` (`34.60M` fixed `Mr+g_emb`, `28.41M` `S`-scaling `[D]`).

The original VRAM readings were `36,807 MiB` during `B9`, `68,559 MiB` during the optimizer phase on step 1, and `30,489 MiB` during optimizer pass 1. The [follow-up probe](kill_test_report.md) measured device-wide step-2 peaks during `opt19` of `68,951 MiB` in the untrimmed run and `68,949 MiB` in the run that trimmed memory between B9 and `opt19`. The near-identical peaks rule out a large retained B9 pool as the explanation tested in the original study.

## 2. Three Architectures for `S = 8,192` (`32 x 256` Tokens/Step)

| Metric | Opt 1: `32x(B=1,S=256)` | Opt 2: `4x(B=8,S=2,048)` | Opt 3: `1x(B=32,S=8,192)` |
| --- | --- | --- | --- |
| `O1` shape, `ell<=25`, raw/layer | `(26,6)`, `ell=20`, `0.50 GiB` `[M]` | `(29,6)`, `ell=23`, `4.00 GiB` `[D]` | `(31,6)`, `ell=25`, `16.00 GiB` `[D]` |
| `O2` / `O_head` shapes | `(21,3)`/`(26,6)` `[M]` | `(21,3)`/`(28,6)` `[D]` | `(21,3)`/`(30,6)` `[D]` |
| `O1` cells (free vs `2^n-2^20`) | `65.79M` (`0.40%`) `[M]` | `526.4M` (`1.77%`) `[D]` | `2,105.4M` (`1.91%`, cliff) `[D]` |
| Peak VRAM (`K2<=73 GiB`) | Full-batch peak unmeasured. Historical two-step phase peak was `67.3 GiB` `[M]`. | Original `48–62 GiB` estimate relied on the superseded trim assumption `[E]`. | `85–120 GiB` (**FAILS `K2`**) `[E]` |
| Proof / step | `838.9 MiB` `[D]` | `150-160 MiB` `[E]` | `48-55 MiB` `[E]` |
| Core prove / step (1x SXM) | `875.1s` (`14.59m`) `[D]` | `390-450s` `[E]` | OOM without stream rewrite `[E]` |
| 1-core verify / step | `75.5s` `[D]` | `12-15s` `[E]` | `4-6s` `[E]` |
| `MR14` openings (`Z-L0<=341`) | `33` (`9.66%` `A'`) or `1` joint `[D]` | `5` (`1.46%` `A'`) or `1` joint `[D]` | `2` (`0.58%` `A'`) `[D]` |
| 8x H100 parallelism | Embarrassing (`7.52x`, `94.0%`) `[D]` | Max `4`-way (`<=4` GPUs) `[D]` | `1`-way `[E]` |
| Engineering effort | `350-500` LoC, `8-14h` `[E]` | `1.8-2.5k` LoC, `50-75h` `[E]` | `4-6k` LoC, `140-200h` `[E]` |

### Technical Analysis

- **Option 1 (`M=32` micro-batches -> `1` `BR14` -> `1` `opt19`):** Reuses the micro-batch oracle layouts. The follow-up found that the proof also needs step-wide checks and a phased transcript.
  - *Exact `i64` sum & `BR14` tie:* Step-wide floor `e_floor=max_k-6` (`K1-8` 12-binade floor clamp) keeps spread `<=12` over `K=8,192`, bounding `|sum N_m|<=8,192*229,376^2*2^12=2^{60.61}<2^62` (`2.61x` margin, `0` wrap `[D]`; `K1-8` max `2^{60.47}` `[M]`). A `32`-term linear tie `BR14_step(rho)=sum_m 2^{e_{G,m}-e_{G,step}} g_m(rho)` binds all `57` `WgradDeg4` tensors into one `BR14_step`, opened once by `opt19` `[D]`.
  - *`MR14` `Z-L0` & `H1-ZK-E`:* `MR14` `(26,6)` has `P_R=2^19` pads/row (`A'=65,536`, `t_0=189` `[M]`). `Z-L0` (`192Q-2<=65,536`) allows `Q_max=341` `[D]`. `32+1=33` separate openings use `6,334/65,536` (`9.66%`, `10.3x` headroom `[D]`) and `o<=0xFF` (`pcs.rs:288` `[M]`), but widen open `H1-ZK-E` (`TV-C11`) from `2` to `33`. Folding all `33` claims into **1** joint `C2'` opening (`+200` LoC, `+6h` `[E]`) collapses `Q=1` (`190/65,536=0.29%` `[D]`), closing that expansion.
- **Option 2 (`4xB=8`, `S=2,048`):** `O1=(29,6)` (`ell=23<=25` `[D]`), `O2=(21,3)` `[M]`, `MR14` `5` openings (`958/65,536` `[D]`), `~5.4x` smaller wire `[E]`. Needs block-diagonal `256`-tok attention (`causal_blocks`, `causal_mask_mle`), RoPE reset (`pos%256`), `O1`/`O_head` relayout, `b3_bwd_wit.cu` resize, and SASS taint/red-team (`50-75h` `[E]`, misses 4 Dec); caps scaling at `4` GPUs `[D]`.
- **Option 3 (`1xB=32`, `S=8,192`):** `K=8,192<2^17` avoids Ozaki `int32` split-K `[D]`, but `O1=(31,6)` (`2.105B` cells, `16.0 GiB`/`17.18 GB` per layer `[D]`) sits **exact on** `ZK_MAX_ELL=25` (`pcs.rs:64` `[M]`): any `>=2%` growth hits `(32,6)` (`ell=26`, hard-refused `pcs.rs:1259` `[M]`). `LayerCastShape::check` (`layer_bwd_oracle.rs:395` `[M]`) caps `k<=24`, breaking head `H2/H3` (`S*V=2^25` `[D]`), and `O1` + rate-`1/4` C2' LDE + `O_head` `(30,6)` (`8.0 GiB` `[D]`) + the `opt19` pass-1 footprint (`30.5 GiB` `[M]`, one phase of the optimizer) breach `K2<=73 GiB` `[M]` without an end-to-end streaming rewrite `[E]`.

## 3. Full-Training Cost Table (Option 1, RunPod H100 SXM `$4.39/h` `[M]`/`[D]`)

The [historical profile](../02_proved_training_h100_sxm/nsys/NSYS_BUSY.txt) recorded `23.44%` `nsys` GPU busy for the sealed `0xF9` run. The original analysis used `22.44%` from an earlier `0xF8` run and cited separate readings of `13.14%` for `0xB8` and `71.47%` for GPU-resident `opt17/19`. The projections assume B9 speeds up `3–4x` (`27.10` to `9.03–6.77 s` `[D]`) and `opt19` stays at `8.00 s` `[M]`.

| Regime (Option 1) | Steps (Tokens) | Today `875.1s/st` 1x H100-h / USD | Today 8x Wall / USD | `3-4x` `B9` Lift 1x H100-h / USD | `3-4x` Lift 8x Wall / USD |
| --- | --- | --- | --- | --- | --- |
| **1 short epoch (MVP)** | `488` (`4.0M`) `[D]` | `118.6h`/`$521` `[D]` | `15.8h`/`$554` `[D]` | `40.3-30.5h`/`$177-$134` `[D]` | `6.0-4.8h`/`$210-$167` `[D]` |
| **5 epochs** | `2,440` (`20.0M`) `[D]` | `593.1h`/`$2,604` `[D]` | `78.9h`/`$2,770` `[D]` | `201.3-152.3h`/`$884-$669` `[D]` | `29.9-23.8h`/`$1,050-$835` `[D]` |
| **Chinchilla `20x` (`43.3` ep)** | `21,131` (`173.1M`) `[D]` | `5,137h`/`$22,550` `[D]` | `683.2h`/`$23,993` `[D]` | `1,744-1,319h`/`$7,654-$5,792` `[D]` | `259.0-206.0h`/`$9,097-$7,235` `[D]` |

## 4. Candidate and follow-up probe

Option 1 was selected for the probe. The original `350–500`-line implementation estimate and `35.9 GiB` peak projection were superseded. See the [revised implementation plan](kill_test_report.md) for the step-level gate and transcript changes. The epoch costs in Section 3 remain projections based on the original assumptions.

The probe checked integer wraps and FP32 agreement, separate and joint openings, and device-memory use after trimming B9. The `50 GiB` cutoff was exceeded in the two-step trim comparison. The joint-opening result and micro-batch checks motivated the revised design.
