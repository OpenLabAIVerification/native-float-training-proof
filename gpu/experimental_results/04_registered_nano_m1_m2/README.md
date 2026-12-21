# Llama Nano M1 comparison and M2 verification under TVF8STPB

On 11 December 2026, we captured one declared 256-token FP8 training step on an NVIDIA H100 for M1 and generated proofs for two linked 256-token steps for M2. On 12 December, the standalone CPU verifier checked those same archives under the registered policy in effect then. The numerical comparison is from the saved M1 run. The 12 December results are CPU archive checks.

| Run | Numerical comparison | Standalone verification on 12 December |
| --- | --- | --- |
| M1 | 859/859 required boundaries compared, 139,942,987 words checked, 0 differences | 1/1 step verified |
| M2 | — | 2/2 steps verified at slots 0 and 32, 1/1 checkpoint handoff and 6/6 handoff obligations checked |

The M1 comparison validates the archive digest and exact words at the [declared boundaries](../../docs/specs/nano_m1_boundaries.md). It uses a separately implemented Python forward reference and the project's CPU backward and AdamW references. Shared arithmetic between the GPU workflow and CPU references limits the independence of the comparison. M2 verifies the declared proof relations and the checkpoint link.

The saved `TVF8STPB` proofs predate the final masked-row and derived-grid
checks. The current verifier accepts this format for retrospective replay
only. The [15 December H100 M2 run](../05_registered_nano_m2_stpc/README.md)
passed registered verification with new `TVF8STPC` proofs. The numerical
comparison above applies only to the earlier M1 capture.

## Layout

```text
04_registered_nano_m1_m2/
├── README.md                 Results, provenance and replay instructions
├── m1_boundary_counts.csv    Compared and differing word counts per boundary
├── run_evidence.json         Comparison summary, verifier checks and pins
└── private_artifacts.sha256  Hashes for files retained in private storage
```

[Per-boundary counts](m1_boundary_counts.csv) and [structured evidence](run_evidence.json) contain counts, public statement metadata and hashes. The training captures, reference tensors, model files, proof archives and full logs stay in private storage.

## Provenance

The saved run manifests record the digest of a private GPU source tar from before this migration, plus the digest of a replacement Python reference file that corrects the SiLU table index in the comparison. The staged reference file matches the recorded overlay. The recorded 1,136-file set digest comes from the run manifest and did not match the file-set digest reconstructed from either of the reviewed PR snapshots. The private tar is required to audit the exact producer source. CPU verification checks the saved proof archives against the registration and leaves that source provenance unresolved.

The run manifests record matching compiled binary hashes for M1 and M2. The updated standalone CPU verifier has a separate binary hash. The original and refreshed checks both use the Nano development statement policy (`0xf4`).

The pinned TinyStories `train.bin` digest comes from the [model configuration](../../experimental_setup/model_config.json). Each saved registration records this digest, the prover-supplied starting OR14 commitment, the dataset root and the ordered batch slots and digests. The proof checks that the run starts at the recorded commitment. There is no check that it opens to the public seed-42 weights. For an independent run, the verifier or registrar must hold the approved data digest and record the registration before the first update. Replay demonstrates consistency with the supplied registrations.

## Replay on CPU

Permitted reviewers can obtain the retained proof archives, statement files and saved registrations from the project maintainers through private storage. Use the layout below when placing the retained files. The evidence bundle alone cannot run the standalone verifier.

```text
private replay directory/
├── m1.registration
├── m1/
│   ├── step0001.f8stm
│   └── step0001.tvf8
├── m2.registration
└── m2/
    ├── step0001.f8stm
    ├── step0001.tvf8
    ├── step0002.f8stm
    └── step0002.tvf8
```

The retained M1 archive contains its statement. If the M1 sidecar is absent, extract the 329-byte statement after the 12-byte `TVF8STPB` header using the optional command below. Both M2 sidecars also match their embedded statements.

From the repository's `gpu/` directory, build the [standalone CPU verifier](../../README.md#build-configuration). Set `REPLAY_DIR` to the absolute path of the private replay directory.

```bash
set -eu
umask 077
: "${REPLAY_DIR:?Set REPLAY_DIR to the private replay directory}"
bundle="$PWD/experimental_results/04_registered_nano_m1_m2"
verifier="${CARGO_TARGET_DIR:-target}/release/tv_m2_verify"

cargo build --release -p zkml-reduction --features field_k3,stmt_dev --bin tv_m2_verify

if [ ! -f "$REPLAY_DIR/m1/step0001.f8stm" ]; then
  dd if="$REPLAY_DIR/m1/step0001.tvf8" of="$REPLAY_DIR/m1/step0001.f8stm" bs=1 skip=12 count=329
fi
(cd "$REPLAY_DIR" && shasum -a 256 -c "$bundle/private_artifacts.sha256")

for n in 1 2; do
  read -r start dataset < <(python3 -c '
import json, sys
with open(sys.argv[1]) as f:
    pins = json.load(f)["registration"]["M" + sys.argv[2]]
print(pins["start_or14"], pins["dataset_root"])
' "$bundle/run_evidence.json" "$n")
  "$verifier" --f8-replay-epoch "$REPLAY_DIR/m$n" --steps "$n" \
    --expect-start-or14 "$start" --expect-dataset-root "$dataset"
done
```

Check the exit code and look for `TV_F8_EPOCH RETROSPECTIVE REPLAY` after
the step receipts. These commands use the public pins in the evidence
bundle. They do not establish when the supplied registration was recorded.
[Current registered run instructions](../../README.md#exact-run-sequence)
