# Experiment 01: Training Baselines Without Proving (K1 and K1-8)

This experiment measures how closely our declared exact FP8 training recipe matches standard BF16 pretraining over a full short epoch (`488` steps x `8,192` tokens = `4.0M` tokens, 3 random seeds per arm) without any proof generation overhead. The kill threshold is final validation loss worse than the BF16 baseline (`K1-0`) by more than `+2.0%`.

## Navigating this folder

- `k1_tinystories_summary.json`: 3-seed summary for all 8 `K1` recipe arms (`K1-0` through `K1-7`, `24` runs) on our 4,096-vocab TinyStories shard.
- `k1_fineweb_summary.json`: 3-seed stress test (`12` runs: `K1-0`, `K1-1`, `K1-6`, `K1-7`) on FineWeb-Edu.
- `k1_8_exact_backward_summary.json`: 3-seed summaries on both datasets for `K1-8` (exact prover-forward plus exact integer E4M3 backward emulation, v2.2 and v2.7).

To reproduce these runs on a GPU or run the fast CPU smoke check, use `bash experimental_setup/baseline/run_baseline.sh` (details in [`../../experimental_setup/README.md`](../../experimental_setup/README.md)).

## What the K1 co-design matrix showed (`36` runs)

Unclamped online E4M3 scales (`K1-1`) match BF16 validation loss, but their tile scale spread hits `72` binades on TinyStories (`2.36B` over-13 events) and `54` binades on FineWeb-Edu (`390.7M` events), which would overflow the 62-bit integer accumulator required for exact Ozaki-I proofs. Static tensor-wide scales (`K1-6`) avoid spread entirely but cause over `338k` FP8 saturations and degrade loss by `+1.57%`. Clamping each operand's tile floor to `max_k - 6` (`K1-7`) holds spread at `<= 12` binades with `0` saturations and `0` wraps while matching BF16 within seed noise (`-0.26%` TinyStories, `-0.01%` FineWeb-Edu).

| Arm | Recipe Variant | Dataset | Val Loss (`mean +- std`) | Delta vs BF16 | Peak Spread | Over-13 Events | Saturations | Verdict |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `K1-0` | BF16 baseline | TinyStories | `2.9853 +- 0.0050` | `0.00%` | `0` | `0` | `0` | BASELINE |
| `K1-1` | Unclamped E4M3 online scales | TinyStories | `2.9799 +- 0.0220` | `-0.18%` | `72` | `2,359,896,668` | `0` | loss PASS; fails 62-bit bound |
| `K1-2` | BF16 attention + tied head | TinyStories | `2.9662 +- 0.0137` | `-0.64%` | `39` | `1,392,595` | `0` | PASS |
| `K1-3` | E4M3 + Hadamard `q/k` | TinyStories | `2.9778 +- 0.0227` | `-0.25%` | `66` | `2,378,483,933` | `0` | PASS |
| `K1-4` | E4M3 + BF16 wgrad | TinyStories | `2.9790 +- 0.0308` | `-0.21%` | `67` | `2,314,623,678` | `0` | PASS |
| `K1-5` | Int8 mantissa + pow2 scales | TinyStories | `3.0019 +- 0.0078` | `+0.56%` | `64` | `2,293,982,965` | `0` | PASS |
| `K1-6` | Static tensor-wide scales | TinyStories | `3.0320 +- 0.0152` | `+1.57%` | `0` | `0` | `338,036` | PASS (heavy saturation) |
| **`K1-7`** | **E4M3 + 12-binade floor clamp** | **TinyStories** | **`2.9775 +- 0.0151`** | **`-0.26%`** | **`12`** | **`0`** | **`0`** | **PASS (selected recipe)** |
| `K1-0` | BF16 baseline | FineWeb-Edu | `4.1710 +- 0.0008` | `0.00%` | `0` | `0` | `0` | BASELINE |
| `K1-1` | Unclamped E4M3 online scales | FineWeb-Edu | `4.1801 +- 0.0131` | `+0.22%` | `54` | `390,673,618` | `0` | loss PASS; fails 62-bit bound |
| `K1-6` | Static tensor-wide scales | FineWeb-Edu | `4.2121 +- 0.0082` | `+0.99%` | `0` | `0` | `350,628` | PASS (heavy saturation) |
| **`K1-7`** | **E4M3 + 12-binade floor clamp** | **FineWeb-Edu** | **`4.1704 +- 0.0103`** | **`-0.01%`** | **`12`** | **`0`** | **`0`** | **PASS (selected recipe)** |

## Exact integer backward emulation (`K1-8`, `12` runs: `6` per revision)

`K1-8` emulates the exact integer forward and backward cast/norm pipeline that runs inside our GPU prover (`0`-ulp parity verified against the clean-room Rust reference on `28,119,883` values).

| Revision | Dataset | Val Loss (`mean +- std`) | Delta vs BF16 | Delta vs `K1-7` | Key Telemetry | Verdict |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `K1-8` v2.2/v2.4 | TinyStories | `3.0011 +- 0.0221` | `+0.53%` | `+0.79%` | `spread = 12`, `0` sat, `0` wraps | PASS |
| `K1-8` v2.2/v2.4 | FineWeb-Edu | `4.1719 +- 0.0126` | `+0.02%` | `+0.04%` | `spread = 12`, `0` sat, `0` wraps | PASS |
| `K1-8` v2.7 (3-limb `N9-N11` + `62-sh` norm cap) | FineWeb-Edu | `4.2137 +- 0.0107` | `+1.025%` | `+1.038%` | `0` `NORM_QCAP` aborts, `0` `flush2l` | PASS |
| `K1-8` v2.7 (3-limb `N9-N11` + `62-sh` norm cap) | TinyStories | `3.0373 +- 0.0247` | `+1.743%` | `+2.009%` (caveat) | `0` `NORM_QCAP` aborts, `0` `flush2l` | PASS vs BF16 |
