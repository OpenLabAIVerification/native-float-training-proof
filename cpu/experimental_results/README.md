# CPU experimental results

## Layout

```text
cpu/experimental_results/
└── README.md                                      Recorded results and evidence links

run-directory/                                     Private output outside the checkout
├── control/
│   ├── status.json                                Launcher status and acceptance flags
│   ├── result.private.json                        Run summary and proof byte count
│   └── diagnostics.private.log                    Progress and refusal diagnostics
└── private-output/
    ├── full-reader-summary.private.json           Standalone verifier receipt
    └── full-original-opening-status.private.json  Opening counts for retained commitments
```

## Recorded two-step run

The 8 December 2026 run used the [full CPU quickstart](../docs/training/full_quickstart.md)
to train and prove two linked updates of the 792-parameter Transformer.

| Measurement | Recorded result |
| --- | --- |
| Standalone verifier | Accepted all 126 required proof components and checked 9,978 arithmetic packets |
| State handoff | The second update starts from the first update's committed output state |
| Proof stream | 708.08 GB of serialized proof bytes, streamed to the verifier |
| Elapsed time | About 8 h 16 min from the launcher’s clock |

The elapsed time covers training, proving, and standalone verification in
one run. The timing wrapper reported a resource collection error after
verification. The standalone verifier receipt confirmed acceptance and
physical end-of-file. The
[quickstart](../docs/training/full_quickstart.md#verification-and-retained-files)
describes which local status and receipt fields identify a successful run.

The launcher retains receipts and streams the proofs without saving a
replayable proof archive. The [CPU prototype status](../README.md#cpu-prototype-status)
describes the verified relation and its privacy scope.

## Earlier results

- [Tiny792 carried-state evidence](https://github.com/General-Purpose-AI-Policy-Lab/full_zkp_training/blob/1574b85943ecf018fde41e7573d2f1f0f93c9c61/cpu/docs/tiny792-carried-state/README.txt)
  and [resource breakdown](https://github.com/General-Purpose-AI-Policy-Lab/full_zkp_training/blob/1574b85943ecf018fde41e7573d2f1f0f93c9c61/cpu/docs/tiny792-carried-state/RESOURCE_BREAKDOWN.md)
  record an earlier handoff experiment.
- The [Tiny792 CPU audit](https://github.com/General-Purpose-AI-Policy-Lab/full_zkp_training/blob/1574b85943ecf018fde41e7573d2f1f0f93c9c61/cpu/docs/tiny792-cpu-audit/README.txt)
  records the earlier one-step review and its assumptions.
