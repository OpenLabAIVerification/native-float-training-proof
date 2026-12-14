# Training verification quickstart

Generate a real CPU proof for one training input component, then check the
serialized proof in a separate verifier process. The synthetic fixture uses
tokens `[1, 1, 3, 1]` and labels `[1, 3, 1, 1]`. The test creates fresh hiding
Ligero commitments to both vectors and proves the label shift. The final label
wraps to the first token and the training recipe masks that slot in the loss.
This quickstart covers the token and label input component.
See the [full CPU quickstart](full_quickstart.md) for two native training
updates and their complete proof stream.

## Setup

Use a POSIX shell with Git, system build tools, and
[rustup](https://rustup.rs/). From the repository root, enter the CPU workspace;
run the remaining commands in this guide from `cpu/`.
This guide uses Rust 1.97.0 and the checked-in Cargo lockfile. A fresh Cargo
cache needs network access to fetch dependencies.

```sh
cd cpu
rustup toolchain install 1.97.0 --profile minimal
```

The fixture is built into the Rust test.

## Generate the proof

The test is opt-in because it builds a real proof. The exact test filter selects
one component. The temporary directory receives the proof and its expected
statement.

```sh
proof_dir=$(mktemp -d /tmp/training-proof.XXXXXX)
TINY_TRANSFORMER_TOKEN_EVIDENCE="$proof_dir" RAYON_NUM_THREADS=4 \
  cargo +1.97.0 test --locked --release -p zkml-proto --test tiny_transformer_inputs \
  native_token_real_private_proof_roundtrip_and_statement_tampering \
  -- --exact --ignored --nocapture
```

A successful run reports one passing test. It writes `token.proof`,
`statement.bin`, and `RESULT.json` under `$proof_dir`. The test verifies the
proof and checks rejection when the run ID, a bound commitment root, or the
proof context changes. Allow around 0.6 GB in the temporary directory for
the serialized proof, plus space for the Cargo build cache. The first build
can take several minutes.

## Verify the saved proof

Use the same shell, so `$proof_dir` still points to the generated files.

```sh
RAYON_NUM_THREADS=4 cargo +1.97.0 run --locked --release -p zkml-reduction \
  --bin tiny_transformer_input_verify -- \
  tokens "$proof_dir/statement.bin" "$proof_dir/token.proof"
```

The verifier prints a JSON receipt with `"accepted_component":"tokens"`. It
uses the supplied statement as the expected context. The quickstart test
provides that context for the synthetic fixture. In a training run, the
verifier obtains the expected context independently from the approved run
record.

## Where to look next

- [Fixture and proof test](../../prover/tests/tiny_transformer_inputs.rs) shows the
  synthetic values, fresh commitments, prover call, and verification checks.
- [Component verifier](../../verifier/zkml-reduction/src/bin/tiny_transformer_input_verify.rs)
  reads the expected statement and checks the submitted proof.
- [CPU trainer and recorder](../../python/marin_fp8_cpu/deepseek_cpu/private_runner.py)
  shows how the 792-parameter prototype records two updates before proving.
- [Verifier crate](../../verifier/zkml-verifier/) defines the public statement
  and wire format. The [reduction crate](../../verifier/zkml-reduction/) contains
  the component verification code.
