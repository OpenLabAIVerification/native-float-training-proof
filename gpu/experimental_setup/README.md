# Model Specification, Data Generation, and Training Baseline

This folder holds the model specification, numeric recipe constraints, deterministic dataset and weight generators, and the clean-room PyTorch training baseline that runs the exact recipe without any proof generation.

## Navigating this directory

```text
experimental_setup/
├── README.md              This guide
├── model_config.json      Machine-readable Llama Nano 8M shape, recipe constants, and freeze pins
├── setup_data.py          Builds registered TinyStories, FineWeb-Edu, or offline synthetic shards
├── setup_model.py         Exports deterministic Llama Nano 8M ZKLL3C weights + nano8m.manifest
└── baseline/
    ├── README.md          Detailed arm definitions (K1-0..K1-8) and telemetry fields
    ├── run_baseline.sh    One-command runner (--mode unit-tests | smoke-cpu | k1-full | k1-8)
    └── k1/                Clean-room PyTorch exact-recipe implementation and 28 unit tests
```

## Model architecture: Llama Nano 8M

We train **Llama Nano 8M** using Llama 3.2 conventions (`L = 8` layers, `d = 256`, `4` query heads and `1` KV head at `head_dim = 64`, SwiGLU `ffn = 1,024`, pre-norm FP32 RMSNorm with `eps = 1e-5`, Llama 3.2 RoPE with `theta = 500,000` and `factor = 32`, tied `4,096` vocab, no biases). Exact parameter count is `8,655,104` total (`8,650,752` trainable matrix weights plus `4,352` RMSNorm gain parameters across `17` gain vectors). This dense 8-layer model differs from Marin's 2-layer width-32 `llama_nano`.

## Exact numeric recipe and current development cuts

The full target training recipe uses OCP E4M3FN (`max = 448`, round-to-nearest-even, saturate) with DeepSeek-V3 tile geometry (`1x128` activation tiles, `128x128` weight blocks, `128x1` backward activation tiles) and power-of-2 scales clamped to a 12-binade spread (`e_tile = max(e_tile, max_k - 6)`). That 12-binade clamp keeps exact Ozaki-I integer accumulation strictly below `2^62` for `K <= 8,192` (`K < 2^17` guard) with zero floating-point fallback. Master weights and AdamW moments stay in FP32 (`lr = 6e-4`, `betas = (0.9, 0.95)`, `eps = 1e-8`, `wd = 0.1` excluding embeddings and RMSNorm gains, global L2 clip `1.0`).

The current proved `0xF9` circuit matches every AdamW hyperparameter and dynamic step counter `STEP_T`, and declares four development cuts checked mechanically by `scripts/lint_stdout_recipe.py`: sequence batch size `S = 256` tokens per step instead of `8,192` (scaling to `8,192` via 32-micro-batch accumulation is tested in `../experimental_results/03_full_batch_8192_scaling_study/`), all `17` RMSNorm gains frozen at `1.0` (proved in-circuit by `GainFrozen`), tensor-wide weight scales in `[-9, 126]` (proved in-proof by `A17`), and FP8-grid RoPE tables. See [`../README.md#terms`](../README.md#terms) for definitions of all protocol terms.

## Generating data and initial weights

No multi-megabyte binary datasets or checkpoints live in git. Both scripts below are deterministic and check their outputs before exiting:

```bash
# Real 4M-token TinyStories dataset + 4,096-vocab SentencePiece tokenizer + SHA-256 registry
# First: uv sync --locked && source .venv/bin/activate (see ../README.md#install)
python3 experimental_setup/setup_data.py \
  --dataset tinystories --out-dir ./artifacts/data

# Fast offline synthetic shard (for smoke tests without internet)
python3 experimental_setup/setup_data.py \
  --dataset synthetic --smoke --out-dir ./artifacts/data_smoke

# Deterministic seeded Llama Nano 8M ZKLL3C container + nano8m.manifest
python3 experimental_setup/setup_model.py \
  --out-dir ./artifacts/model \
  --tokenizer ./artifacts/data/tokenizer.model \
  --verify
```

## Running the training baseline without proving (`baseline/`)

Use `baseline/run_baseline.sh` to run the exact recipe in PyTorch without any prover overhead, comparing BF16 (`K1-0`), clamped E4M3 (`K1-7`), and full integer backward emulation (`K1-8`):

```bash
# Unit tests on CPU (28 tests, ~5 s)
bash experimental_setup/baseline/run_baseline.sh --mode unit-tests

# 4-step CPU smoke run across all 8 K1 arms (~13 s)
bash experimental_setup/baseline/run_baseline.sh --mode smoke-cpu --out ./artifacts/baseline_smoke

# Full 488-step (4.0M-token) GPU K1 comparison (3 seeds)
bash experimental_setup/baseline/run_baseline.sh \
  --mode k1-full --data ./artifacts/data --device cuda --seeds "0 1 2" --steps 488 --out ./artifacts/baseline_k1

# Full 488-step GPU K1-8 exact backward run (3 seeds)
bash experimental_setup/baseline/run_baseline.sh \
  --mode k1-8 --data ./artifacts/data --device cuda --seeds "0 1 2" --steps 488 --out ./artifacts/baseline_k1_8
```

Recorded baseline and proved metrics live in [`../experimental_results/README.md`](../experimental_results/README.md).
