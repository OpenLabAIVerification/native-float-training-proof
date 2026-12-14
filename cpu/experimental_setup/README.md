# CPU experimental setup

The full CPU run uses a pinned compiled Marin reference and a prepared private
input vault. The component demo builds its synthetic inputs directly in a
Rust test.

## Layout

The setup guide, configuration, and input preparation code live in these
parts of the CPU workspace.

```text
cpu/
├── docs/training/
│   ├── full_quickstart.md              Pinned runtime and private input setup
│   └── quickstart.md                   Synthetic token and label proof setup
├── experimental_setup/
│   └── README.md                       CPU model and numerical recipe
└── python/marin_fp8_cpu/
    ├── deepseek_cpu/
    │   └── private_fixture_prepare.py  Private input vault preparation
    └── tiny_transformer/
        ├── CPU_REFERENCE.json          Reference identity and source pins
        └── requirements.lock           Pinned Python dependencies
```

## Model and numerical recipe

| Item | CPU configuration |
| --- | --- |
| Architecture | One dense Llama-style layer with width 8, MLP width 16, vocabulary size 8, and 792 parameters |
| Workload | Two consecutive updates with a sequence length of 8 |
| Projection arithmetic | E4M3FN operands and exact integer Ozaki products within a pinned BF16/FP32 recipe |
| Optimizer | FP32 master weights and AdamW moments |

The [CPU reference identity](../python/marin_fp8_cpu/tiny_transformer/CPU_REFERENCE.json)
records the runtime and source pins. The
[Python guide](../python/README.md) maps those pins to the trainer and recorder.

## Prepare a run

1. Set up the [pinned runtime and Rust helpers](../docs/training/full_quickstart.md#prerequisites).
   The recorded environment uses Python 3.12.7 on Apple Silicon macOS.
2. [Prepare the private input vault](../docs/training/full_quickstart.md#prepare-private-inputs).
   Keep the source shard, vault, and output directories outside Git.
3. [Run preflight](../docs/training/full_quickstart.md#check-readiness-then-run)
   to check the runtime, inputs, and binaries before launching the full run.

Use the [component quickstart](../docs/training/quickstart.md) for a smaller
first proof of the token and label relation. The Nano training setup and K1
baseline live in the [GPU experimental setup](../../gpu/experimental_setup/README.md).
