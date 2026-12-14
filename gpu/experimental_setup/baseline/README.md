# K1 Exact-Recipe PyTorch Training Baseline

Clean-room PyTorch emulation of our declared exact training recipe. This suite runs matched co-design arms against a BF16 baseline at identical initialization and batch order, with zero prover overhead.

## Terminology and Scope

- Tile quantization uses DeepSeek-V3 tile geometry with power-of-2 scales (`1x128` activation tiles, `128x128` weight blocks, `128x1` backward activation tiles). This differs from DeepSeek-V3's full mixed-precision training setup and is not bit-exact Marin replay.
- Departures from DeepSeek-V3: power-of-2 scales at every site, exact integer accumulation (Ozaki-I 3-limb base-256 with `K < 2^17` guard and 62-bit uniqueness budget), FP8 at attention and the tied output head, and FP32 AdamW moments.
- Kill threshold: final validation loss worse than `K1-0` (BF16 baseline) by more than `2.0%` (`KILL_THRESHOLD_REL_VAL_LOSS = 0.02`).

## Model Shapes (Llama 3.2 Conventions)

All shapes share Llama 3.2 conventions: pre-norm FP32 RMSNorm (`eps=1e-5`), Llama 3.2 RoPE (`theta=500,000` with smooth frequency scaling), grouped-query attention (`head_dim=64`), SwiGLU, no biases, and tied embedding and output head.

| Shape | Layers | `d_model` | Heads (Q/KV) | `d_ff` | Vocab | Context | Batch (tok/step) | Exact Params [D] | Role |
|---|---:|---:|---|---:|---:|---:|---|---:|---|
| `t0_smoke` | 2 | 128 | 2 / 1 (dim 64) | 512 | 512 | 128 | `2 x 128 = 256` | `557,696` | Mac CPU smoke test |
| `nano8m` (`Llama Nano 8M`) | 8 | 256 | 4 / 1 (dim 64) | 1,024 | 4,096 | 256 | `32 x 256 = 8,192` | `8,655,104` (~8.66M) | MVP rung (NOT Marin `llama_nano`) |
| `micro150m` (`Llama Micro 150M`) | 16 | 768 | 12 / 3 (dim 64) | 3,072 | 16,384 | 512 | `32 x 512 = 16,384` | `149,447,424` (149.4M) | Scale rung |

Note: `Llama Nano 8M` is our 8-layer, width-256 dense model (12.1% of GEMM weights in the tied 4,096 vocab head). It is not Marin's `llama_nano` (2 layers, width 32, 128,256 vocab, untied).

## K1 Arms (`K1-0..K1-8`)

All arms use FP32 master weights, FP32 AdamW moments (`lr=6e-4`, `betas=(0.9, 0.95)`, `eps=1e-8`, `wd=0.1` excluding embeddings and RMSNorm gains), and deterministic FP32 global-norm clipping (`clip=1.0`).

| Arm | Description |
|---|---|
| `K1-0` | BF16 baseline (Llama 3.2 conventions, exact FP32 AdamW and clipping). |
| `K1-1` | Declared exact recipe: OCP E4M3FN (max 448, RNE saturate) everywhere (linear fwd/dgrad/wgrad, attention `QK^T`/`PV`, tied head), DeepSeek-V3 tile geometry with power-of-2 online max-abs scales, exact integer Ozaki-I accumulation, FP32 masters and moments. |
| `K1-2` | `K1-1` with attention (`QK^T`, `PV`) and tied output head in BF16 on a per-row power-of-2 grid with a bounded exponent window (fallback ablation). |
| `K1-3` | `K1-1` plus a declared normalized Walsh-Hadamard orthogonal rotation on `q` and `k` before E4M3 quantization (FlashAttention-3 Table 3 mitigation). |
| `K1-4` | `K1-1` with weight gradients (`wgrad`) in BF16 with FP32 accumulation (SwitchBack mitigation). |
| `K1-5` | Symmetric int8 mantissa `[-127, 127]` with power-of-2 tile exponents (1 int8 limb, no Ozaki split) and exact accumulation. |
| `K1-6` | Scale-rule ablation: E4M3 everywhere with static public tensor-wide power-of-2 scales against `K1-1` online max-abs tile scales. |
| `K1-7` | Selected recipe: E4M3 everywhere with online tile scales clamped to a 12-binade spread (`max_k - 6` floor) clearing the 62-bit exact integer budget. |
| `K1-8` | Full prover-forward plus exact integer E4M3 backward emulation (`b3_core_emul.py` / `run_k1_8.py`), verified at 0-ulp parity against the Rust backward reference. |

## Telemetry Collected Every Step

Each step records `max_swiglu`, per-site E4M3/int8 saturation counts, `grad_norm`, `clip_fired`, `adamw_update_rms`, `adamw_update_ratio_rms`, `max_scale_spread_binades`, and `spread_over_13_events`.

## Commands

Use `bash experimental_setup/baseline/run_baseline.sh` (recommended) or invoke the scripts under `k1/` directly with `PYTHONPATH=experimental_setup/baseline`:

### 1. Laptop CPU Unit Tests and Smoke Run (Offline)

```bash
bash experimental_setup/baseline/run_baseline.sh --mode unit-tests
bash experimental_setup/baseline/run_baseline.sh --mode smoke-cpu --out ./artifacts/baseline_smoke
```

### 2. Prepare Registered TinyStories Data on a GPU Host

```bash
# First: uv sync --locked && source .venv/bin/activate (see ../../README.md#install)
python3 experimental_setup/setup_data.py \
  --dataset tinystories \
  --out-dir ./artifacts/data
```

This writes `train.bin`, `val.bin`, `tokenizer.model`, `tokenizer.vocab`, and `registry.json` with SHA-256 digests for the tokenizer, shards, every step slot, and the chained slot root.

### 3. Full K1 Matrix on a CUDA GPU

```bash
bash experimental_setup/baseline/run_baseline.sh \
  --mode k1-full \
  --data ./artifacts/data \
  --device cuda --seeds "0 1 2" --steps 488 \
  --out ./artifacts/baseline_k1
```

Run summaries write to `<out>/<run_id>.json` and aggregate into `<out>/scoreboard.json` with `PASS`, `KILL`, `BASELINE`, or `PENDING_BASELINE` verdicts.
