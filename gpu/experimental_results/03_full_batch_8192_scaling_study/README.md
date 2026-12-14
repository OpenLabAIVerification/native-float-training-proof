# Experiment 03: Scaling to Full Batch Size `S = 8,192` (`32 x 256` Micro-Batches)

The registered Nano proofs cover `S = 256` tokens per step. The full-epoch training recipe uses `S = 8,192` tokens per step (`488` steps = `4.0M` tokens). We compared three scaling architectures and ran an H100 probe of `32 x 256` micro-batches. The measurements cover proof components and a baseline two-step run. Full-batch proof wiring and 8-GPU dispatch remain design work.

## Navigating this folder

- [Scaling study](scaling_study.md) compares three architectures and projects full-epoch costs. The pre-implementation estimates are historical.
- [Probe report](kill_test_report.md) records wrap checks across 32 micro-batches, exact parity with one `K = 8,192` pass, the `MR14` opening study, and VRAM measurements.
- `logs/run_m32.out`, `logs/run_obj2.out`, `logs/run_obj3.out`: Compact raw summaries from the three H100 kill-test probes.

## Key measured results

- **Exact 32-micro-batch integer accumulation.** The historical probe's `--b8-facts` child accepted `32/32` TinyStories `S = 256` component proofs (`855.7 s` total, `26.6 s` per micro-batch, plateau at `32,995 MiB` VRAM). Under one shared step floor (`max_k - 6`), all `9,699,328` gradient cells had `0` wraps (`max log2|sum N| = 55.920`, `6.08` bits below `2^62`) and `0` FP32 differences against one `K = 8,192` pass. Directly summing FP32 gradients differed on `65.4%` of parameters (`5,659,119 / 8,650,752`).
- **One joint `O_end` opening works today:** opening `MR14` `33` separate times trips four current guards (`open_cap = 2`, `SeedBook`, single seed per proof, and hiding budgets), while `1` joint `O_end` opening carrying all `32` micro-batch claims plus `opt19` verified in `62 ms` open / `5 ms` verify (`1.11 MB`) with `4/4` negative controls refused (including flipping a single cell in micro-batch `#31`).
- **Historical step peak during `opt19`.** On step 2, trimming before `opt19` reduced the measured device-wide peak from `68,951` to `68,949 MiB` (both `67.3 GiB`). The pass-1 reading was `30,597 MiB` after trimming. The trimmed peak left `12.3 GiB` headroom on the `81,559 MiB` card. The probe measured the `74 MiB` `i64`-accumulator allocation separately.
- **Engineering scope and `8x` H100 epoch cost:** moving the per-cast `RowMaxSum` floor gate to step level, wiring the joint opening, and adding 8-GPU dispatch takes roughly `3,750` LoC. Once built, a full 488-step (`4.0M`-token) epoch on `8x` H100 SXM (`$35.12/hr`) takes `~15.5-15.8 h` (`~$550`) today, or `~4.8-6.0 h` (`~$167-$210`) after cutting `0xB9` host-idle time `3-4x`.
