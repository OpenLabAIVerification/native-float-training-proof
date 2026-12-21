# Verifiable CPU Training for a 792-Parameter Transformer

This workspace trains, proves, and verifies two consecutive updates of a
792-parameter Transformer on CPU against a pinned compiled reference. The
[GPU workspace](../gpu/README.md) covers Llama Nano on H100.

Start with the [component quickstart](docs/training/quickstart.md) for a single
proof using synthetic inputs, or the [full CPU quickstart](docs/training/full_quickstart.md)
to train and prove both steps.

## Terms

| Term | Meaning |
| --- | --- |
| Run registration | The record of the run ID, public architecture, and commitments to the dataset, recipe, and initial training state. |
| Recorder | The local process that validates and logs the registration and step commitments. |
| State handoff | The check that the second step starts from the committed state produced by the first. |
| Standalone verifier | The CPU program that checks the proof stream against the approved run records in a separate process. |

## Layout

```text
cpu/
├── Cargo.toml             Rust workspace and build profiles
├── Cargo.lock             Pinned Rust dependencies
├── docs/                  Quickstarts, proof workflow, and CI guide
├── experimental_results/  Recorded CPU results and earlier evidence
├── experimental_setup/    Model, numerical recipe, and input setup
├── prover/                zkml-proto crate and proof generation helpers
├── python/                Pinned Marin reference, input tools, and recorder
├── scripts/               Run launcher, timing wrapper, and validation tools
├── vendor/                Local ark-ec dependency patch
└── verifier/              Standalone verifier and statement crates
```

| Look here for | Where |
| --- | --- |
| Quickstarts, proof lifecycle, and test documents | [CPU docs](docs/README.md) |
| Model, runtime, and input setup | [Experimental setup](experimental_setup/README.md) |
| Pinned training reference and recorder | [Python guide](python/README.md) |
| Full-run entry point and test scripts | [CPU scripts](scripts/README.md) |
| Rust proof generation | [CPU prover](prover/README.md) |
| Standalone verification, statements, and wire formats | [CPU verifier](verifier/README.md) |
| Recorded results | [CPU experimental results](experimental_results/README.md) |
| Local Cargo dependency patch | [Vendored dependency](vendor/README.md) |

## How the two-step proof works

1. The prover commits to the dataset, recipe, and initial state. The recorder
   logs the registration before the first training update.
2. The prover trains against the pinned CPU reference, retains the private
   intermediate values, and commits each step’s batch, trace, and outgoing
   state before the next update.
3. After both updates, the prover streams the component proofs to the
   standalone verifier. The verifier checks them against the recorded
   commitments and checks the handoff between steps.

## CPU prototype status

The [8 December 2026 run](experimental_results/README.md#recorded-two-step-run)
passed all 126 required proof components, including batch derivation, the
forward pass and loss, backpropagation, clipping, AdamW, and the state handoff.
The standalone verifier checked the stream through its end and accepted the
final committed training state.

Since that run, the private-state circuit has tightened the learning-rate
check to require a positive normal FP32 value no greater than 1. Targeted
tests cover this change. A full two-step proof under the updated policy is
still pending. [Verification and retained files](docs/training/full_quickstart.md#verification-and-retained-files)

The prototype trusts the local recorder to supply the approved history. The
training relation starts from the given committed FP32 weights. Deriving them
from a seed is outside that relation. The public statement includes the
architecture and commitments. The proof uses hiding commitments and masked
checks for specific components. The legacy `private-weights` benchmark profile
leaves weights open. End-to-end zero knowledge remains open.
[Verifier scope and remaining checks](verifier/README.md#scope-and-maintenance)

## Requirements and setup

Run the commands in the linked guides from `cpu/`.

| Workflow | Requirements |
| --- | --- |
| Component proof | Rust 1.97.0 and system build tools. The synthetic token and label fixture is built into the test. [Component setup](docs/training/quickstart.md#setup) |
| Full two-step run | Rust 1.97.0, the pinned compiled Python environment, and a local input vault outside Git. The recorded runtime uses Python 3.12.7 on Apple Silicon macOS. [Full setup](docs/training/full_quickstart.md#prerequisites) |

## Run sequence

For the component demo, [generate the token and label proof](docs/training/quickstart.md#generate-the-proof)
and [verify the saved proof](docs/training/quickstart.md#verify-the-saved-proof)
in a separate process.

For the full CPU run:

1. [Set up the pinned runtime and build the Rust helpers](docs/training/full_quickstart.md#prerequisites).
2. [Prepare the private input vault](docs/training/full_quickstart.md#prepare-private-inputs).
3. [Run the preflight and launch the two-step run](docs/training/full_quickstart.md#check-readiness-then-run).
4. [Check the standalone verifier receipt](docs/training/full_quickstart.md#verification-and-retained-files).
