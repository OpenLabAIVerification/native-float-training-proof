# Two-step CPU training quickstart

Run two actual updates of the bounded 792-parameter CPU model, then prove the
declared training relation and verify the streamed proof in a separate process.
This guide covers the complete tiny-model path. The
[component quickstart](quickstart.md) proves the token/label input component.

The model has one dense Llama layer, width 8, MLP width 16, vocabulary 8 and
sequence length 8. Its DeepSeek-inspired CPU recipe uses E4M3FN projection
operands, exact integer Ozaki products, pinned BF16/FP32 model arithmetic, and
FP32 masters and AdamW moments. Its verified scope is this CPU recipe. H100
execution and equivalence to the DeepSeek-V3 training system remain separate
work.

## Prerequisites

Use a POSIX shell, system build tools, Rust 1.97.0 and the approved Python CPU
environment. Run the remaining commands from the `cpu/` workspace.

```sh
cd cpu
rustup toolchain install 1.97.0 --profile minimal
export PYTHON=/absolute/path/to/pinned-venv/bin/python
```

Keep the approved environment's Marin/Haliax/Levanter and source-dependency
`PYTHONPATH` entries. The wrapper prepends this checkout's `cpu/python` entry
and sets the required CPU, four-thread and cache policy. Use the recorded
package versions and runtime files. The
[provenance guard](../../python/marin_fp8_cpu/deepseek_cpu/provenance.py)
checks the source, installed packages and numerical runtime against the
[checked-in reference identity](../../python/marin_fp8_cpu/tiny_transformer/CPU_REFERENCE.json).
Prepare that approved environment before invoking the launcher.

The recorded runtime uses Python 3.12.7 on little-endian Apple Silicon macOS.
The guard also compares native runtime files and the installed distribution
inventory. A different host or runtime needs a separately reviewed profile.

For a fresh environment on the recorded host class, the setup below reconstructs
the pinned source layout and package inventory. The sparse source layout has
been checked against all 1,577 pinned source hashes. A fresh package installation
must still pass the runtime identity guard. Choose a new absolute `runtime_dir`
outside Git first, with `git`, `uv` and `tar` available.

```sh
runtime_dir=/absolute/path/to/new-cpu-runtime
MARIN="$runtime_dir/marin"
SOURCE_DEPS="$runtime_dir/source-dependencies"
mkdir -p "$SOURCE_DEPS"
git clone --filter=blob:none --sparse https://github.com/marin-community/marin.git "$MARIN"
git -C "$MARIN" sparse-checkout set experiments/tutorials lib/haliax lib/levanter lib/marin
git -C "$MARIN" checkout --detach a94af9be66ea7ed6134851fb79fd12f683c21808
git -C "$MARIN" archive HEAD \
  lib/rigging lib/finelog lib/finestore lib/fray lib/iris lib/zephyr \
  | tar -xf - -C "$SOURCE_DEPS"
uv venv --python 3.12.7 "$runtime_dir/venv"
export PYTHON="$runtime_dir/venv/bin/python"
uv pip sync --python "$PYTHON" python/marin_fp8_cpu/tiny_transformer/requirements.lock
uv pip install --python "$PYTHON" --no-deps -e "$MARIN/lib/haliax"
export PYTHONPATH="$MARIN/lib/haliax/src:$MARIN/lib/levanter/src:$SOURCE_DEPS/lib/rigging/src:$SOURCE_DEPS/lib/finelog/src:$SOURCE_DEPS/lib/finestore/src:$SOURCE_DEPS/lib/fray/src:$SOURCE_DEPS/lib/iris/src:$SOURCE_DEPS/lib/zephyr/src"
```

Keep the sparse source selection. The reference hashes Python files under the
available upstream libraries. Preflight below determines whether this local
environment actually satisfies the recorded identity.

Build the three prover-side helpers and the standalone verifier with default
CPU features and the checked-in lockfile. Build all four from the same
revision. The current private-state policy changes the circuit and its digest,
so a proof generated under the earlier policy is incompatible with this verifier.
The private learning rate must be a normal FP32 value from `2^-126` to `1`,
inclusive. The reference value of `0.0006` remains valid.

```sh
cargo +1.97.0 build --locked --release -p zkml-proto \
  --example deepseek_ozaki_server \
  --example deepseek_private_trace_pcs \
  --example deepseek_private_training_check
cargo +1.97.0 build --locked --release -p zkml-reduction \
  --bin deepseek_private_training_verify
```

These commands place helpers under `target/release/examples/` and the verifier
under `target/release/`. If you set `CARGO_TARGET_DIR`, use its corresponding
`release` directory for `--bin-dir` below.

## Prepare private inputs

Use an existing prepared vault, or prepare a new one using the existing input
helper. Vaults, source configuration and output directories must have absolute,
non-symlink paths outside every Git checkout. The path policy checks every Git
ancestor, including paths listed in `.gitignore`.

Create an owner-only parent outside the repository. On macOS, use the following
commands.

```sh
umask 077
private_dir=$(mktemp -d /private/tmp/tiny792.XXXXXXXX)
```

You can also use an existing owned `0700` directory outside Git and assign its
absolute path to `private_dir`. Keep this directory with its private data and
diagnostics.

The source configuration is an owned `0600` JSON file. It specifies an absolute
local `source_shard`, its approved `expected_source_sha256` and
`expected_decoded_sha256`, a `source_metadata` object with `repository`,
`revision` and `shard`, and an `excluded_source_rows` list. Obtain these from the
approved source record and provide the shard as a local file. See the
[configuration reader](../../python/marin_fp8_cpu/deepseek_cpu/private_fixture_prepare.py)
for the exact field and file-policy checks. The pinned example source is the
WikiText [data/train/train.jsonl.zst shard](https://huggingface.co/datasets/dlwh/wikitext_2_detokenized/resolve/87a6c77d244175cbc883de2afae02f7d894e0ac5/data/train/train.jsonl.zst).
It contains JSONL records with a `text` field and requires the `zstd` command on
`PATH`. Store the full source shard outside this repository.

For that approved shard, use this configuration and replace `source_shard` with
its actual absolute local path. These are the public identities in
[dataset.py](../../python/marin_fp8_cpu/deepseek_cpu/dataset.py). The
`excluded_source_rows` value `[1, 2, 3]` excludes the legacy public fixture
rows. These hashes identify the full source shard and its decoded bytes.

```json
{
  "source_shard": "/absolute/path/to/train.jsonl.zst",
  "expected_source_sha256": "125822821c01eab076d83f2960ea29e08435564a84a9b73feb18129af617e609",
  "expected_decoded_sha256": "e50954c8979850153c4d27d91a5f4b4de3aa030af6980e20e67988308f115fa3",
  "source_metadata": {
    "repository": "dlwh/wikitext_2_detokenized",
    "revision": "87a6c77d244175cbc883de2afae02f7d894e0ac5",
    "shard": "data/train/train.jsonl.zst"
  },
  "excluded_source_rows": [1, 2, 3]
}
```

With that configuration saved as `$private_dir/source.json`, create the vault.

```sh
bash scripts/run_full_training.sh prepare-fixture \
  --vault "$private_dir/vault" \
  --private-source-config "$private_dir/source.json"
```

Preparation creates the vault once, including `fixture.private.json`, without
training, registering commitments or proving. The fixture contains the selected
private records, two eight-token batches, initial FP32 weights and optimizer,
RNG and loader state. The statement begins from given initial weights.
Seed-to-weight initialization correctness remains outside its proof scope.

Preparation can refuse an invalid configuration, permissions or shard identity,
or a sampled record selection that cannot supply both admitted token windows.
It reports a fixed refusal message to keep private details out of terminal
output.

For an existing vault, use its absolute path instead of `$private_dir/vault` in
both commands below. Keep its contents in the private parent directory.

## Check readiness, then run

Start with the read-only preflight.

```sh
bash scripts/run_full_training.sh \
  --bin-dir target/release \
  --vault "$private_dir/vault" \
  --output "$private_dir/run-001" \
  --preflight
```

Preflight checks the private input policy, reference/runtime identity, binary
files and layout. It launches no helper binaries, training, model compilation
or proofs and creates no output directory. Preflight reports readiness only.
Use the same fresh output path for the real run.

```sh
bash scripts/run_full_training.sh \
  --bin-dir target/release \
  --vault "$private_dir/vault" \
  --output "$private_dir/run-001"
```

The full run requires a new output directory. Use another name for any later
attempt. Existing or failed runs are preserved. The wrapper sets the pinned
four-thread policy. Allow substantial CPU time for proof generation.

## Verification and retained files

The run registers hiding commitments before training, records each update
before the next one, and retains the original commitment owners for proving.
After both updates, it sends the complete required component sequence through
a dedicated pipe to the recorder-owned standalone verifier. Acceptance requires
the approved history, all 126 required components and interfaces, opening budgets,
stream digests and byte counts, and physical end-of-file. Complete training
acceptance comes from that final independent verification.

The output contains `control/` for status, private run identities and diagnostics,
and `private-output/` for captures and the recorder's evidence. Treat this whole
directory as private, including files whose names contain `public`.

A successful full run exits with code 0 and prints
`Complete private CPU training proof independently verified.` Check these files
inside the private output bundle.

| File | Meaning |
| --- | --- |
| `control/status.json` | Final phase `complete`, with top-level `whole_training_verified` and `whole_chain_verified` both `true`. |
| `control/result.private.json` | Successful run summary with the declared relation, component counts and proof byte count. |
| `private-output/full-reader-summary.private.json` | Separate verifier receipt, including `actual_stream_bytes_verified`, `physical_EOF_verified` and `declared_training_relation_verified`. |
| `private-output/full-original-opening-status.private.json` | Final opening counts for the original retained commitments. |
| `control/diagnostics.private.log` | Private diagnostics for progress or refusal. |

The nested recording status and producer self-check summary intentionally keep
their acceptance flags `false`. Their scope is recording or producer checks.
Use the final independent verifier receipt and complete launcher status for
training acceptance. An argument error exits with code 2. Other refusals exit
with code 1 and preserve diagnostics when an output bundle has been created.

The launcher streams proof bytes without retaining a replayable proof archive.
The saved receipts record the earlier result. A new cryptographic verification
requires regenerating the proof stream.

The verifier's acceptance covers the bounded, declared two-step training
relation. It does not establish a formal refinement of native instructions,
every captured trace representation, seed-to-initial-weight correctness,
GPU equivalence or an end-to-end zero-knowledge theorem. Those limits remain
explicit in the verifier receipt.

For implementation details, see the
[private CPU trainer](../../python/marin_fp8_cpu/deepseek_cpu/private_runner.py),
[private output policy](../../python/marin_fp8_cpu/deepseek_cpu/private_output.py)
and [standalone verifier](../../verifier/zkml-reduction/src/bin/deepseek_private_training_verify.rs).
