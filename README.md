# Towards zero-knowledge verification of frontier AI training

[![Paper on arXiv](https://img.shields.io/badge/Paper-arXiv-B31B1B?style=for-the-badge)](https://arxiv.org/html/2606.05433v3)
[![CPU quick start](https://img.shields.io/badge/CPU-Quick_Start-285943?style=for-the-badge)](cpu/docs/training/full_quickstart.md)
[![GPU quick start](https://img.shields.io/badge/GPU-Quick_Start-76B900?style=for-the-badge)](gpu/README.md#exact-run-sequence)
[![Model — Llama Nano 8M](https://img.shields.io/badge/Model-Llama_Nano_8M-375A7F?style=for-the-badge)](#21-gpu-training-setup)
[![M1 and M2 results](https://img.shields.io/badge/Results-M1_%26_M2-94680F?style=for-the-badge)](gpu/experimental_results/README.md)

Can an independent verifier check that a model was trained according to a
declared recipe without exposing the weights or training data?

We are working toward that goal with two research prototypes in this repository. They check
batches against committed data, verify how training updates are computed,
and link the training state from one step to the next. One trains, proves,
and verifies on CPU against a pinned reference. The other trains and proves
on an NVIDIA H100 and runs its standalone verifier on CPU. Our implementations broadly follow the protocol
proposed in [*Proposals and challenges for zero-knowledge verification of frontier AI training*](https://arxiv.org/html/2606.05433v3).

Our goal is to open-source a full training verification protocol that provides
end-to-end zero knowledge and bit-exact verification of frontier-scale
pre-training against a declared numerical recipe.

## Table of contents

- [0. Quick start](#0-quick-start)
- [1. Overview](#1-overview)
  - [1.1. CPU implementation](#11-cpu-implementation)
  - [1.2. GPU implementation](#12-gpu-implementation)
- [2. Our approach](#2-our-approach)
  - [2.1. GPU training setup](#21-gpu-training-setup)
  - [2.2. Mixed precision](#22-mixed-precision)
  - [2.3. Proof architecture](#23-proof-architecture)
- [3. Repo structure](#3-repo-structure)
- [4. Checking a change](#4-checking-a-change)
- [5. Limitations and open questions](#5-limitations-and-open-questions)
- [6. Contributing](#6-contributing)

## 0. Quick start

| What you want to do | Start here |
| --- | --- |
| Generate and verify one proof component locally | [CPU component quickstart](cpu/docs/training/quickstart.md). Start here for a proof of the token and label component with synthetic inputs. |
| Train, prove, and verify two CPU updates | [Full CPU quickstart](cpu/docs/training/full_quickstart.md). This uses a 792-parameter Transformer and the pinned Apple Silicon macOS reference environment. |
| Train and prove Llama Nano 8M on H100 | [GPU setup](gpu/README.md#requirements-and-setup) and [run sequence](gpu/README.md#exact-run-sequence). **M1** is one step. **M2** is two steps with a verified state handoff. Both use the standalone CPU verifier. |
| Read the measurements | [CPU results](cpu/experimental_results/README.md) and [GPU results](gpu/experimental_results/README.md), including the [registered Nano M2 run](gpu/experimental_results/05_registered_nano_m2_stpc/README.md) and [earlier M1 numerical comparison](gpu/experimental_results/04_registered_nano_m1_m2/README.md). |

## 1. Overview

A **Prover** generates evidence for a training update under the declared
numerical recipe. A **Verifier** checks the proof against the expected
commitments. The handoff check links the outgoing training state from one step
to the incoming state of the next.

### 1.1. CPU implementation

Panel 1 shows the CPU prototype. The recorder receives the initial commitments
before training and records each step before the next one. After both updates,
the prover streams the component proofs to a standalone verifier. The CPU
quickstart keeps verification receipts and discards the proof stream.

Panel 2 shows a separate check. The GPU prototype’s standalone CPU verifier
checks the saved **Nano M2** proofs and the checkpoint handoff between them.

![Panel 1 shows two CPU updates followed by streamed verification. Panel 2 shows the CPU verifier checking the saved GPU M2 proofs and matching the two checkpoint commitments.](docs/figures/cpu-pipeline.svg)

The recorded CPU run passed checks for batch derivation, forward and loss,
backward, clipping, AdamW, and the state handoff. The numerical checks are
scoped to the pinned compiled CPU recipe. The current verifier also requires
a positive, normal FP32 learning rate at most 1. The recorded run predates
this policy change.
[CPU verification and retained files](cpu/docs/training/full_quickstart.md#verification-and-retained-files)

### 1.2. GPU implementation

The H100 prover generates and saves a development proof for each step.
The standalone CPU verifier checks each proof before training continues.
After training, it checks the full run against the registration.

![The H100 prover registers the starting state, trains and proves one step for M1 or two for M2. The CPU verifier checks each step and the registered run, including the M2 checkpoint handoff.](docs/figures/gpu-pipeline.svg)

On 15 December 2026, the H100 prover generated two `TVF8STPC` proofs for
the [registered Nano M2 run](gpu/experimental_results/05_registered_nano_m2_stpc/README.md).
The standalone CPU verifier, built without test support, accepted both
steps and all six checkpoint handoff checks. For each step it checked that
the last token contributes zero loss gradient, derived five backward
precision settings, and checked all 342 claims linking the weight-gradient
matrix products to the gradients used by AdamW.

The [earlier M1 comparison](gpu/experimental_results/04_registered_nano_m1_m2/README.md)
found zero differences across 139,942,987 words at 859 recorded boundaries
of one 256-token `TVF8STPB` step. It used a separately implemented Python
forward pass and the project's CPU backward and AdamW references. The
15 December M2 run did not repeat this numerical comparison.

## 2. Our approach

### 2.1. GPU training setup

We use **Llama Nano 8M**, a dense, decoder-only Transformer that follows
Llama 3.2 conventions. We train and prove on one NVIDIA H100 (80 GB HBM3),
with CPU support for preparing the proof inputs. A standalone CPU verifier
checks each step and the complete registered run.

| Term | Llama Nano 8M |
| --- | --- |
| Architecture | 8 layers, width 256, SwiGLU width 1,024, RMSNorm and Llama 3 RoPE. Four query heads share one key/value head, with 64 dimensions per head. |
| Parameters | 8,655,104 total. We update 8,650,752 weights and freeze all 4,352 RMSNorm gains at 1. |
| Tokenizer and vocabulary | We train a 4,096-piece SentencePiece BPE tokenizer on TinyStories and separate stories with an end-of-sequence token. |
| Embedding and output head | Both use the same 4,096 × 256 weight matrix, counted once. |
| Dataset | We register a Merkle root over the packed TinyStories data (~4 million tokens) and fix the sequence for each step. Verification starts from the approved token file. |
| Starting state | The setup script defaults to seed 42. The verifier checks the starting commitment supplied by the prover. Derivation from the seed remains unproved. |
| Batch | 1 sequence of 256 tokens with 255 next-token targets. M2 uses two distinct sequences at registered slots 0 and 32. |
| Step | **M1** proves one step. **M2** proves two consecutive steps, covering 512 input tokens and 510 targets. |
| Optimizer | AdamW with learning rate 0.0006, betas (0.9, 0.95), epsilon 1e-8 and global gradient norm capped at 1.0. The [proved update](gpu/prover/src/tv/adamw_gpu.rs) applies weight decay of 0.1 to all trainable matrices, including the tied embedding. |
| Handoff | M2 checks that step 2 starts with exactly the master weights and both AdamW moments committed at the end of step 1. |

For comparison, the [K1 training baseline](gpu/experimental_results/01_baseline_without_proving/README.md)
runs a short epoch **without proofs**. Its batches contain 32 sequences of
256 tokens, giving 8,192 tokens × 488 updates = 3,997,696 input tokens.

### 2.2. Mixed precision

Our recipe takes inspiration from [DeepSeek-V3](https://arxiv.org/html/2412.19437v2#S3.SS3).
We use FP8 for selected matrix inputs and keep FP32 master weights so small
updates can accumulate. For bit-exact verification, we represent the quantized
operands as integers with power-of-two scales. This Ozaki-style approach lets
us sum their products exactly and check rounding where the recipe specifies it.

| Component | Precision in the proved GPU step |
| --- | --- |
| Model weights | Round FP32 master weights to E4M3FN (FP8) with one power-of-two scale per weight tensor, chosen from its largest absolute value. |
| Embeddings and residuals | Read the shared FP8 table. The selected embeddings are exactly representable in BF16. Round residuals to BF16 at the declared boundaries. |
| Normalization and MLP | RMSNorm uses a scale per row. SiLU and its derivative use FP8 lookup tables. The down projection scales its FP8 input in blocks of 128 channels per token. |
| Attention | Use FP8 rotary tables and FP8 query, key and value operands. Compute scores with exact sums, then use an exponential lookup and rounded division for the context. |
| Output head and loss | Multiply the normalized hidden states by the shared FP8 weights, keeping the full sum for each logit. The loss uses a lookup for exponentials. |
| Backward pass | Gradient matrix products use scaled FP8 operands and exact sums. For attention and loss probabilities, the proof checks both exact field division and the integer path's rounding to 24 fractional bits. |
| Clipping and AdamW | Convert integer gradients and their scales to FP32. Clip globally and update FP32 master weights and both FP32 moments using round-to-nearest, ties-to-even. |

The diagram follows one **MLP down projection**. It maps 1,024 channels
back to 256. The backward pass reuses the weights to compute the input
gradient and the saved input to compute the weight gradient. Each matrix
product uses its own FP8 casts and an exact sum. The superscript ᵀ means transpose.

![MLP down projection with FP8 operands and exact sums for the forward pass and both gradients. AdamW updates the master weights and moments in FP32.](docs/figures/fp8-linear-layer.svg)

See the [numerical boundaries](gpu/docs/specs/nano_m1_boundaries.md) for
the exact comparison points and the [forward reference](gpu/experimental_setup/nano_m1_reference/reference.py)
for the rounding rules.

### 2.3. Proof architecture

The GPU prover encodes the numerical rules above as equations over the
Goldilocks finite field and combines the checks for one update into a single
step proof. The verifier also checks that the stages use the same committed
values. For example, AdamW must use the gradients the backward pass produced.

| Mechanism | What it checks or binds |
| --- | --- |
| Dataset Merkle tree (`H_D`) | Each step uses the token sequence at its registered position in the dataset. |
| Numerical constraints | The casts, scales, integer sums, rounding decisions and FP32 optimizer operations follow the declared recipe. |
| Masked sum-check | Reduces large arithmetic checks, including matrix products, to a small set of evaluations that the verifier checks against commitments. |
| LogUp–GKR | Checks lookup and range constraints, including whether values belong to the prescribed numerical tables. |
| WHIR-family polynomial commitments (`C2'`) | Bind the FP8 model weights (`MR14`), gradients and their scales (`BR14`), and FP32 training state (`OR14`). Openings link the values used by different proof stages. |
| Fiat–Shamir transcript | Lets the prover and verifier derive the same challenges by hashing the statement, commitments and preceding proof messages. |
| Checkpoint handoff | The verifier checks that the outgoing `OR14` commitment from step 1 equals the incoming `OR14` commitment for step 2. |

The [GPU proof architecture](gpu/docs/ARCHITECTURE.md) describes the
commitments in detail. The [gradient checks](gpu/docs/specs/b3_gradient_binding.md)
show how the verifier connects the backward pass to AdamW.

## 3. Repo structure

The CPU and GPU implementations each have their own Cargo workspace and
proof format. Run the commands in the [CPU quickstart](cpu/docs/training/full_quickstart.md)
from `cpu/` and those in the [GPU quickstart](gpu/README.md#exact-run-sequence)
from `gpu/`.

This repository focuses on training verification. The CPU workspace excludes
the older inference entry points and their CI checks.

| Look here for | CPU | GPU |
| --- | --- | --- |
| Workspace guide | [`cpu/`](cpu/README.md) | [`gpu/`](gpu/README.md) |
| Training recipe, data, and setup | [Pinned reference and recorder](cpu/python/marin_fp8_cpu/deepseek_cpu/) · [Setup guide](cpu/experimental_setup/README.md) | [Model and data setup](gpu/experimental_setup/README.md) · [Deployment](gpu/deploy/README.md) |
| Proof generation | [Training prover](cpu/prover/src/private_training/) | [Prover guide](gpu/prover/README.md) · [CUDA training kernels](gpu/prover/cuda/tv/README.md) |
| Standalone verification | [`deepseek_private_training_verify`](cpu/verifier/zkml-reduction/src/bin/deepseek_private_training_verify.rs) | [`tv_m2_verify`](gpu/verifier/zkml-reduction/src/bin/tv_m2_verify.rs) · [Verifier guide](gpu/verifier/README.md) |
| Statements and wire formats | [CPU statement and wire crate](cpu/verifier/zkml-verifier/) | [GPU statement and wire crate](gpu/verifier/zkml-verifier/) |
| Tests and reproduction commands | [CPU test guide](cpu/docs/CI.md) | [GPU scripts and test suites](gpu/scripts/README.md) |

## 4. Checking a change

These small checks run from the repository root with Python 3. The first tests
CPU dataset, batch, and loader encoding. The second checks the saved H100
measurement logs for consistency. To generate and verify new proofs, use the
quickstarts above.

```sh
PYTHONPATH=cpu/python python3 -m unittest discover -s cpu/python/tests
python3 gpu/scripts/lint_results_bundle.py \
  --bundle-dir gpu/experimental_results/02_proved_training_h100_sxm
```

When changing a proof claim, start with the statement and standalone verifier
for that workspace. The workspace guides link to the relevant tests and
recorded results.

## 5. Limitations and open questions

- **No random sampling of training steps**
  - In the current setup, the prover generates proofs for every training step
    in the run. To reduce overhead in production, we expect the verifier to
    challenge the prover on randomly selected steps. The prover would then
    reconstruct the intermediate values it committed to during training and
    generate proofs for those steps.

- **We assume a trusted recorder** to register the run and record the
  prover’s commitments.
  - In production, the verifier should control the recorder and issue a fresh
    sampling challenge only **after** the prover has committed to the values
    for all steps.

- **The model architecture remains public** in the current setup.
  - An improved
  version of the prototype could also keep the architecture private, as
  originally proposed in [the paper](https://arxiv.org/html/2606.05433v3).

- **Privacy-preserving components vs. end-to-end ZKP**
  - We already have several privacy-preserving mechanisms in place.
    - In the [CPU prototype](cpu/README.md#cpu-prototype-status), the prover
      uses fresh secret randomness to commit to the dataset, weights, training
      state and execution trace. The verifier receives the commitment roots
      and public metadata.
    - Masked proof checks let the verifier check arithmetic and lookups
      through masked claims and authenticated openings.
  - Given the unit test coverage and the cryptographic arguments, we have
    high confidence that these individual components work as intended.
  - However, we are not yet confident enough to claim end-to-end zero
    knowledge. The [GPU prototype](gpu/FUTURE_WORK.md#1-closing-the-remaining-soundness-and-zero-knowledge-conditions)
    exposes batch token IDs, scales, attention denominators (`d_rows` and
    `D_pub`), 11 of 13 forward proof parts at `C1b` and, when present, a
    normalization value and its index (`normed_exhibit`). We still need to
    establish what the verifier can learn from repeated openings of the
    same commitment.
  - We would like to build a simulator and run more thorough integration
    tests to check what the full transcript reveals. Separately, we would
    like to build a knowledge extractor to establish knowledge soundness.

- **GPU residency**
  - Our GPU prototype still relies on the CPU to prepare some intermediate
    values required for proof generation (witness extraction). As we scale
    to larger models, we would like to run training and proof generation
    entirely on the GPU to reduce data transfers and computational overhead.
    Standalone verification can remain on the CPU.

- **We assume a trusted verifier.**
  - We rely on the verifier to carry out
  the checks correctly. A machine-checked proof of the verifier’s correctness
  should be part of our roadmap to production.

For more details, see the [CPU verifier limitations](cpu/verifier/README.md#scope-and-maintenance)
and [GPU verification and historical replay](gpu/verifier/README.md#registered-verification-and-historical-replay).

## 6. Contributing

We welcome contributions to this repository and to our wider efforts to make
frontier AI development verifiable. Visit the
[issue tracker](https://github.com/OpenLabAIVerification/native-float-training-proof/issues)
to find open tasks, report a problem, or propose a change.
