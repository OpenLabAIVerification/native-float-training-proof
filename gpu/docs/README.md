# Architecture Guide, Diagrams, and Protocol Specifications

This folder holds the architecture guide, diagrams, and protocol specs for the `0xF9` prover. The reading order gives the current registered proof scope before the original design notes.

## Navigating this directory

```text
docs/
├── README.md                              This guide
├── ARCHITECTURE.md                        Commitments, two-crate verifier boundary, and claim flow
├── figures/
│   ├── step_proof_0xf9.svg                Single 0xF9 training step commitments, prover stages, and verifier
│   └── workflow_deploy_to_verify.svg      7-step operator flow from laptop CPU check to H100 profile
└── specs/
    ├── b2_backward_chaining.md            Backward chaining and view-closing protocol
    ├── b3_e4m3_backward.md                Exact integer E4M3 backward arithmetization (B3-H, B3-L, BR14)
    ├── b3_gradient_binding.md            Backward-to-optimizer binding and archive version history
    ├── nano_head_operand_bindings.md     Nano head and layer proof joins
    ├── nano_m1_boundaries.md             Exact numerical comparison and its proof coverage
    ├── step_composition_and_handoff.md    Unified step composition, statement layout, and OR14 handoff
    └── opt19_chunk_kill_test_design.md    Stage C.2 one-chunk (28, 6) optimizer kill-test design
```

## Reading order

1. Start with [`ARCHITECTURE.md`](ARCHITECTURE.md) and the two diagrams below for how `MR14`, `BR14`, `OR14`, and `H_D` connect across steps and how the two-crate verifier boundary works (see [`../README.md#terms`](../README.md#terms) for term definitions).
2. Read [`specs/step_composition_and_handoff.md`](specs/step_composition_and_handoff.md) for the step statement, transcript binding, and cross-step checkpoint handoff.
3. Read [`specs/b2_backward_chaining.md`](specs/b2_backward_chaining.md) and [`specs/b3_e4m3_backward.md`](specs/b3_e4m3_backward.md) for the backward pass and integer gradient layout. The [gradient binding interface](specs/b3_gradient_binding.md) describes the registered proof requirements and current coverage. The [Nano M1 boundary list](specs/nano_m1_boundaries.md) gives the numerical comparison scope.
4. Read [`specs/opt19_chunk_kill_test_design.md`](specs/opt19_chunk_kill_test_design.md) for the chunked GPU optimizer circuit foundation (`CastIn`, global clip, FP32 AdamW, `A11` recast).
5. Read the [registered M2 results](../experimental_results/05_registered_nano_m2_stpc/README.md) for `TVF8STPC` and the [earlier M1 comparison](../experimental_results/04_registered_nano_m1_m2/README.md) for `TVF8STPB`. The [original cross-model audit](../experimental_results/02_proved_training_h100_sxm/audits/whole_system_audit.md) applies to the earlier H100 measurement bundle.
6. Read [`../FUTURE_WORK.md`](../FUTURE_WORK.md) for the engineering roadmap covering soundness closure, host-idle optimization, full `S = 8,192` epochs on `8x` H100, and scaling to Llama Micro 150M / 1B / 8B.

## System diagrams

### Single step and cross-step handoff (`0xF9`)

![One proved 0xF9 training step and cross-step handoff](figures/step_proof_0xf9.svg)

### Operator workflow (laptop to H100)

![End-to-end run sequence from laptop CPU checks to H100 proving and profiling](figures/workflow_deploy_to_verify.svg)

## Source paths in preserved specifications

The protocol specifications retain their original source paths and line references. In the current GPU workspace, legacy `src/` and `cuda/` paths belong under `prover/`; legacy `zkml-reduction/` and `zkml-verifier/` paths belong under `verifier/`. The archived run logs and hash manifests remain unchanged and describe their original builds. Directory relocation does not establish a new numerical or proof validation result.
