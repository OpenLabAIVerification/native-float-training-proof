# Experiment 02: H100 SXM development proof and stability measurements

These historical Llama Nano 8M measurements used a single NVIDIA H100 80 GB SXM (CUDA `12.8.93`, `nsys 2026.5.2`). The bundle contains logs and recorded binary and input digests. Run `python3 scripts/lint_results_bundle.py --bundle-dir experimental_results/02_proved_training_h100_sxm` from `gpu/` to check agreement within the logs. Use the [standalone verifier's historical replay mode](../../verifier/README.md#registered-verification-and-historical-replay) for supported older archives with the corresponding statements and pins. See the [registered M1/M2 results](../04_registered_nano_m1_m2/README.md) for the current coverage.

The recorded verifier build included test support, and the launcher took its expectations from the prover. The timings describe that build. The 25-step stability run recorded 25 prover-launched step checks and retained four archives. Only a retained archive can be replayed at proof level, so the saved run cannot be independently verified as a complete 25-step chain.

The historical chain reported `closed weights, masked, conditions open (13), from a committed start [DEV 0xf4, not of record]`. See [`../../README.md#terms`](../../README.md#terms) for term definitions (`OC6`, `Arm P`, `B3-L`, `B3-H`, `TV-C01`, `TV-C04`, `TV-C11`, `H_D`).

## Navigating this folder

```text
02_proved_training_h100_sxm/
├── README.md                  This guide, binary pins, measured tables, and 13 open conditions
├── SHA256SUMS.txt             SHA-256 digests of the 4 binaries, model template/manifest, and train.bin
├── prove.out                  Quiet 2-step M2 prover stdout (44.403 s + 44.176 s; 95.439 s total)
├── v_chain.out                Historical chain check (5.680 s, 6/6 reported handoff obligations)
├── vram.csv                   200 ms nvidia-smi sample during M2 (61,113 MiB / 59.7 GiB; prover-sampled device peak 68,951 MiB / 67.3 GiB)
├── controls.log               Historical control results
├── epoch_stab.out             25-step stability measurements and per-step checks
├── lint_prove.out             Stdout privacy allow-list and recipe-diff lint on prove.out (0 denied)
├── lint_verify.out            Stdout privacy allow-list and recipe-diff lint on v_chain.out (0 denied)
├── nsys/
│   ├── NSYS_BUSY.txt          Merged kernel-union GPU busy on 1 step (23.44%, 252,486 kernels)
│   └── stats.out              nsys stats export summary
├── taint/
│   ├── SUMMARY_TAINT.txt      16/16 cuda/tv/*.cu lib + prod --strict SASS taint (1,392 kernels, 0 spills)
│   └── PINS.sha256            SHA-256 pins of every CUDA source and taint script input
├── sanitizer/
│   ├── SUMMARY_SAN.txt        16/16 standalone KAT harnesses x 4 sanitizer tools (64/64 PASS, 0 errors)
│   ├── COMPOSED_SAN.txt       Composed --release binary memcheck (0 errors), synccheck (0 errors), Arm P
│   ├── ARM_P_SUM.txt          0xa5 and 0x3c poison-fill runs across OZAKI, AK3, and DEVPOOL (exit 0)
│   └── PINS.sha256            SHA-256 pins of every CUDA input
└── audits/
    └── whole_system_audit.md  Independent cross-model whole-system audit (0 P0, 3 P1 closed & re-pinned)
```

## Pinned binaries and inputs (`SHA256SUMS.txt`)

- `tv_f8_m2_prove` (`--release`): `efcba7c48a41935d5a066e9e731bae3582b7a74a8aec145be2b457f4a42dbeb0`
- `tv_m2_verify` (`--release`): `ce472b5aca52afcfc6ac1341ebbd88f27a8e64890eaf9548d1011a79009e7a77` (byte-identical on two independent H100 SXM hosts)
- `tv_opt19_verify` (`--release`): `09dc4380b0cb2b93b4afd07beab4c02d09f1763f29b0eef3e43246309c2b3fc8`
- `zkml_verify_file` (`--release`): `77b7191c62c6a62de062124142439dc37eddd429267cd25babe812c8da331ef9`
- `nano8m.zkll` / `nano8m.manifest`: `e5de43d37f26fbd6...` / `3521f71d43152fe7...`
- `train.bin` (TinyStories, 4,096 vocab): `6202c8931613cf8219d919a213a01d32172be1d0fd91458d1e798aa5f3c43e17`

## Measured timings, VRAM, and proof sizes

| Run / Metric | Measured Value | Log File |
| --- | --- | --- |
| Step 1 (`M1`, `adam_t = 1`, `train[0:256]`) | `44.403 s` prove, `2.680 s` oop verify, `~51.65 MB` archive (`0xB9` `14.54`, `B3-L` `11.34`, `B3-H` `0.95`, `opt19` `24.83 MB`) | `prove.out` |
| Step 2 (`M2`, `adam_t = 2`, `train[8192:8448]`) | `44.176 s` prove, `2.651 s` oop verify, `~51.66 MB` archive | `prove.out` |
| 2-step `M2` with historical `--f8-chain` check | `95.439 s` prove wall, `68,951 MiB` (`67.3 GiB`) device peak sampled in the prover (`12.3 GiB` headroom on the `81,559 MiB` card, with a `200 ms` `nvidia-smi` sample of `61,113 MiB` / `59.7 GiB`), `5.680 s` verify (`6/6` obligations, pinned `H_D` slots `0, 32`) | `prove.out`, `v_chain.out`, `vram.csv` |
| `25`-step consecutive chain (`6,400` tokens) | `1,158.8 s` total (`42.05..44.78 s/step`), 25 prover-launched step checks, 4 archives retained, `0 MiB` steady-state creep (`t=4..25` flat `38,199 MiB`, `live_commitments = 1`) | `epoch_stab.out` |
| `nsys` kernel-union GPU busy (`1` step) | `23.44%` (`11.393 s` union / `48.615 s` span, `252,486` kernels; `~76.6%` host idle) | `nsys/NSYS_BUSY.txt` |
| Stdout allow-list & recipe-diff lint | `prove.out` (`30` lines) and `v_chain.out` (`221` lines) both PASS (`0` denied, `0` unknown, `3` named dev cuts) | `lint_prove.out`, `lint_verify.out` |

## Historical control, CUDA taint and sanitizer results

- **Recorded controls (`controls.log`).** The historical summary reports two accepted honest controls and nine refusals. The legacy harness can classify an error or a successful exit with a mismatched receipt as a refusal. A logged verifier refusal is the relevant evidence. The historical gradient control covered consistency between the optimizer inputs and the committed gradient region. The later registered checks require the backward-to-optimizer link for every step.
- **Whole-system cross-model audit (`audits/whole_system_audit.md`):** verdict `APPROVE_FREEZE_WITH_P1_FIXES` (`0` P0 findings; all `3` P1 findings fixed and re-pinned prior to freeze).
- **CUDA `--strict` SASS taint (`taint/SUMMARY_TAINT.txt`):** `16/16` `cuda/tv/*.cu` files (`lib` + `prod --device-c`, `1,392` kernels, `3,626,512` SASS instructions) report `0` spills, `0` stack, `0` local, and `0` LDL/STL; `15/16` report `0/0/0/0/0/0/0`, with only the documented `OC6` atomic multiplicity index (`index = 2`) in `rg_table.cu`.
- **`4/4` `compute-sanitizer` (`sanitizer/`):** all `16/16` runnable standalone KAT harnesses pass `memcheck`, `synccheck`, `racecheck`, and `initcheck` (`64/64` runs, `0` errors, `TV_SAN_SWEEP PASS`). On the composed `--release` binary, `memcheck` (`334.8 s`) and `synccheck` (`127.3 s`) exit `0` with `0` errors, and the `0xa5` / `0x3c` poison fills across `OZAKI`, `AK3`, and `DEVPOOL` exit `0` with out-of-process verification passing (`50.7 s` / `50.6 s`).

## Open conditions in the historical run

Each single-step banner (`v_chain.out:212`) lists `12` open conditions; the 2-step chain banner (`v_chain.out:220`) adds item `13` for the cross-step `OR14` handoff opening. Item `7` is closed on `0xF9` (`57/57` declared weight fractions verified) and stays printed on the banner only because the same verifier also checks legacy `0xF8` proofs. Items `6` and `13` both belong to the 2-opening ZK simulator work (`TV-C11`): item `6` covers `MR14` and `BR14` opened twice inside one step (by `0xB9` and `opt19`), while item `13` covers `OR14_out(1) == OR14_in(2)` opened across two consecutive steps.

1. DEV statement byte `0xf4` (record builds refuse `0xf8`/`0xf9`).
2. `B3-L` layers section (`8` named conditions; cross-layer and forward consumption ties await full join).
3. `B3-H` head section (`6` named conditions; `HN1`/`HN2` upstream ties and `HeadH6GridTie` Layer-0 `O1` opening unwired).
4. `0xB9` exact-field backward (`7` named conditions; `CLEAR_AT_C1B`, `d_rows`, public `D_pub`, untied `ce_probs`, non-LogUp `SiLU'`).
5. `0/342` `Br14TieUnit` GEMM-to-`BR14`/`FLOOR` claims authenticated in the composed step. AdamW inputs are bound to the committed B3 gradient region. Binding that region to the backward GEMMs remains open.
6. `TV-C11` 2-opening `H1-ZK-E` amendment and simulator for `MR14`/`BR14` (`BR14` pads raised to `4,096`).
7. Legacy `0xf8` `PubST` note (closed `57/57` on `0xf9`).
8. Backward and activation `A17` scale rule prover-only (`TV-C04`; weight `A17` in `[-9, 126]` is proved in-proof on `0xf9`).
9. Optimizer `OC6` GPU atomic multiplicities (`rg_table` `index = 2`), host-drawn masks, and `19` per-chunk `C2'` openings.
10. Scrubbed D2H host buffers for in-process model build and B3 gradient packing (`0` secret files written).
11. Development recipe cuts (`S = 256` tokens/step, `17` frozen RMSNorm gains, tensor-wide weight scales, FP8-grid RoPE).
12. `TV-C01` legacy v4 header query word (`342`) reconciliation with settled `C2'` counts (`654` / `809`).
13. Cross-step `OR14` 2-opening simulator test (`TV-C11`).
