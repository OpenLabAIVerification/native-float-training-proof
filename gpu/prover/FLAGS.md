# GPU workspace environment flags

This reference covers the shared Rust library and its benchmarks. Individual
training commands use a subset. For the Nano training recipe, see the
[run instructions](../scripts/README.md).

## PROFILES

The [profile definitions](../verifier/zkml-verifier/src/profile.rs) set these
defaults. A dash leaves a flag unset by the profile. Record any overrides.

| Flag | open | private-weights | private-prompt | private-prompt-open |
| --- | --- | --- | --- | --- |
| `ZKML_COMMITTED_CAST` | — | `2` | `2` | `2` |
| `ZKML_COMMITTED_WIDE_EXP` | — | `1` | `1` | `1` |
| `ZKML_COMMITTED_REQUANT` | — | `1` | `1` | `1` |
| `ZKML_COMMITTED_MLP_LOOKUP` | — | `2` | `2` | `2` |
| `ZKML_COMMITTED_MLP_H` | — | `1` | `1` | `1` |
| `ZKML_COMMITTED_BF16` | — | `1` | `1` | `1` |
| `ZKML_CAST_FTREE` | — | `1` | `1` | `1` |
| `ZKML_REQUANT_FTREE` | — | `1` | `1` | `1` |
| `ZKML_WEXP_FTREE` | — | `1` | `1` | `1` |
| `ZKML_WEXP_SHARED_ALPHA` | — | `1` | `1` | `1` |
| `ZKML_WEXP_FUSED` | — | `1` | `1` | `1` |
| `ZKML_HIDE` | — | `weights,x0,activations` | `weights,x0,activations` | `x0,activations` |
| `ZKML_COMMITTED_ROWSCALE` | — | `1` | `1` | `1` |
| `ZKML_COMMITTED_LOGIT_ROW` | — | `1` | `1` | `1` |
| `ZKML_PRIVATE_PROMPT` | — | — | `1` | `1` |

The [environment report](../verifier/zkml-reduction/src/runtime.rs) classifies
the remaining settings as well. Keep the exact values and any warnings with
each result. An unset variable can differ from a value of zero.

## S · Statement and disclosure

Compare proof claims only when these settings agree. Treat a change as a
different statement or proof mode until you establish equivalence.

| Flag | What to compare |
| --- | --- |
| `ZKML_GPURES` | GPU-resident proving |
| `ZKML_GPURES_COMPARE` | GPU-resident proving |
| `ZKML_LAYERS` | Model dimensions |
| `ZKML_SEQ_VARS` | Model dimensions |
| `ZKML_D_MODEL_VARS` | Model dimensions |
| `ZKML_D_FF_VARS` | Model dimensions |
| `ZKML_FF_VARS` | Model dimensions |
| `ZKML_HEAD_VARS` | Model dimensions |
| `ZKML_Q_HEADS` | Model dimensions |
| `ZKML_KV_HEADS` | Model dimensions |
| `ZKML_VOCAB_VARS` | Model dimensions |
| `ZKML_PROMPT_LEN` | Prompt and generation |
| `ZKML_EOS_IDS` | Prompt and generation |
| `ZKML_GENERATE` | Prompt and generation |
| `ZKML_ACCEPT_ONLY` | Prompt and generation |
| `ZKML_DRAFT_IDS` | Prompt and generation |
| `ZKML_RIW` | Prompt and generation |
| `ZKML_TOKEN_IDS` | Prompt and generation |
| `ZKML_R_FRAC` | Numerical representation |
| `ZKML_LLAMA_ZKLL` | Input format |
| `ZKML_PRIVACY_PROFILE` | Profile defaults |
| `ZKML_STMT_VERSION` | Statement and policy |
| `ZKML_STMT_MANIFEST` | Statement manifest, any value including 0 counts as present |
| `ZKML_STMT_ROPE_GRID` | Statement and policy |
| `ZKML_STMT_DESIGN` | Statement and policy |
| `ZKML_AUDIT_DESIGN` | Statement and policy |
| `ZKML_STMT_NG` | Statement and policy |
| `ZKML_MSC_ATOMS_FORCE0` | Masking control, any value including 0 activates it |
| `ZKML_MSC_ATOMS_ZERO_SITES` | Masking control |
| `ZKML_MSC_EFFS_HOST` | Host masks, any value including 0 activates them |
| `ZKML_HIDE` | Privacy and masking |
| `ZKML_HIDE_SEEDS` | Privacy and masking |
| `ZKML_MASK_CLASS_OFF` | Privacy and masking |
| `ZKML_HIDE_LEDGER` | Privacy and masking |
| `ZKML_OPERAND_GROUPS` | Operand grouping |
| `ZKML_ATTN_BATCH` | Attention batching |
| `ZKML_LOGUP_CAST` | Cast lookup |
| `ZKML_COMMITTED_LOGIT_ROW` | Output commitment |
| `ZKML_COMMITTED_ROWSCALE` | Scale commitment |
| `ZKML_REQUANT_ITERS` | Requantization |
| `ZKML_REQUANT_HEAD_DOMAIN` | Requantization |
| `ZKML_OZAKI` | Matrix multiplication |
| `ZKML_OZAKI_GRAD` | Matrix multiplication |
| `ZKML_OZAKI_GPU` | Matrix multiplication |
| `ZKML_INFERENCE_FOLD_HEAD` | Output folding |
| `ZKML_BATCH_REVEAL` | Batch disclosure |
| `ZKML_TIMING_ONLY` | Timing-only mode |
| `ZKML_COMMITTED_CAST` | Commitment and lookup rules |
| `ZKML_ROWSCALE_CERT` | Commitment and lookup rules |
| `ZKML_COMMITTED_WIDE_EXP` | Commitment and lookup rules |
| `ZKML_COMMITTED_REQUANT` | Commitment and lookup rules |
| `ZKML_REQUANT_FTREE` | Commitment and lookup rules |
| `ZKML_CAST_FTREE` | Commitment and lookup rules |
| `ZKML_WEXP_FTREE` | Commitment and lookup rules |
| `ZKML_WEXP_SHARED_ALPHA` | Commitment and lookup rules |
| `ZKML_WEXP_FUSED` | Commitment and lookup rules |
| `ZKML_COMMITTED_MLP_LOOKUP` | Commitment and lookup rules |
| `ZKML_COMMITTED_MLP_H` | Commitment and lookup rules |
| `ZKML_COMMITTED_BF16` | Commitment and lookup rules |
| `ZKML_PRIVATE_PROMPT` | Prompt disclosure |
| `ZKML_MIN_PCS_QUERIES` | Minimum verification policy |
| `ZKML_MIN_SOUNDNESS_EPOCH` | Minimum verification policy |
| `ZKML_STEPS` | Training step count |
| `ZKML_M1_CHAIN` | Backward chain |
| `ZKML_TRAINING_MODE` | Training statement |
| `ZKML_HEAD_B3` | Head and layer proof sections |
| `ZKML_LAYERS_B3` | Head and layer proof sections |
| `ZKML_FWD_TIE_MUTANT` | Negative controls, exclude from production results |
| `ZKML_HEAD_B3_TAMPER` | Negative controls, exclude from production results |
| `ZKML_LAYERS_B3_TAMPER` | Negative controls, exclude from production results |
| `ZKML_SKEL` | Proof mode |

## C · Cost and execution

Match these settings before comparing performance. In an experiment that
varies a setting, report the change explicitly.

| Flag | What to compare |
| --- | --- |
| `ZKML_RIW_CHECK` | Witness cross-check |
| `ZKML_C2P_VBF` | Opening rounds |
| `ZKML_KV_GEN` | Generation and caching |
| `ZKML_GEN_ONLY` | Generation and caching |
| `ZKML_LAZY_MIRROR` | Memory mirroring |
| `ZKML_POISON_ABSENT` | Diagnostics |
| `ZKML_CKPT` | Checkpointing and spilling |
| `ZKML_SPILL_LAYERS` | Checkpointing and spilling |
| `ZKML_PROFILE` | Instrumentation |
| `ZKML_RSS_MS` | Instrumentation |
| `ZKML_FS_TRACE` | Instrumentation |
| `ZKML_NVTX` | Instrumentation |
| `ZKML_WITNESS_FIELD_GEMM` | Witness computation |
| `ZKML_OZAKI_CUBLAS` | Matrix multiplication |
| `ZKML_OZAKI_CHUNK` | Matrix multiplication |
| `ZKML_OZAKI_SCALES` | Matrix multiplication |
| `ZKML_OZAKI_STATS` | Matrix multiplication |
| `ZKML_OZAKI_HEAD` | Matrix multiplication |
| `ZKML_WEXP_SKIP_DEAD_FOLD` | Exponentiation |
| `ZKML_CCL_WVALS_PAR` | Parallel commitments |
| `ZKML_FWD_MAP_PAR` | Forward computation |
| `ZKML_FWD_LAZY_EXP` | Forward computation |
| `ZKML_1TO1_A8_WEXP_CF` | Forward computation |
| `ZKML_FWD5_REQ` | Forward computation |
| `ZKML_FWD5_LEAN` | Forward computation |
| `ZKML_FWD5_MARGINS` | Forward computation |
| `ZKML_WF_ACC_PRIV` | Forward computation |
| `ZKML_FWD_HEDGE_CF` | Forward computation |
| `ZKML_OZAKI_POOL_MIB` | Matrix multiplication memory pool |
| `ZKML_OZAKI_POOL_MAX_BLOCK_MIB` | Matrix multiplication memory pool |
| `ZKML_OZAKI_POOL_MIN_FREE_MIB` | Matrix multiplication memory pool |
| `ZKML_GPU_RESIDENT` | Device residency and batching |
| `ZKML_GPU_XFER_PINNED` | Device residency and batching |
| `ZKML_GPU_BATCH_SUMCHECK` | Device residency and batching |
| `ZKML_GPU_OPERAND_BUILD` | Device residency and batching |
| `ZKML_GPU_RESTRICT_BATCH` | Device residency and batching |
| `ZKML_GPU_REVEAL` | Device residency and batching |
| `ZKML_GPU_PAR_FLAT` | Device residency and batching |
| `ZKML_GPU_MIN_SCALARS` | Device residency and batching |
| `ZKML_FTREE_GPU` | Product trees |
| `ZKML_FTREE_GPU_MIN` | Product trees |
| `ZKML_FTREE_ZEROCOPY` | Product trees |
| `ZKML_WEXP_COMMIT_GPU` | Device commitments |
| `ZKML_CAST_COMMIT_GPU` | Device commitments |
| `ZKML_REQUANT_COMMIT_GPU` | Device commitments |
| `ZKML_GPU_ZC_TAIL` | Zero checks |
| `ZKML_GPU_ZC_TAIL_MIN` | Zero checks |
| `ZKML_OZAKI_FIXED` | Matrix multiplication |
| `ZKML_KERNEL_GEOM` | Kernel geometry |
| `ZKML_NTT16` | Transform selection |
| `ZKML_1TO1_K2` | GPU execution |
| `ZKML_1TO1_K3` | GPU execution |
| `ZKML_1TO1_K4` | GPU execution |
| `ZKML_1TO1_K5` | GPU execution |
| `ZKML_1TO1_A1A` | GPU execution |
| `ZKML_1TO1_A1B` | GPU execution |
| `ZKML_1TO1_A1C` | GPU execution |
| `ZKML_1TO1_A2A` | GPU execution |
| `ZKML_1TO1_A2B` | GPU execution |
| `ZKML_1TO1_A2C` | GPU execution |
| `ZKML_1TO1_A3` | GPU execution |
| `ZKML_1TO1_A4` | GPU execution |
| `ZKML_1TO1_A5` | GPU execution |
| `ZKML_1TO1_A6` | GPU execution |
| `ZKML_1TO1_A7` | GPU execution |
| `ZKML_1TO1_A8` | GPU execution |
| `ZKML_1TO1_WF` | GPU execution |
| `ZKML_1TO1_WFA` | GPU execution |
| `ZKML_FWDMOD` | GPU execution |
| `ZKML_FWDMOD_COMPARE` | GPU execution |
| `ZKML_1TO1_ALL` | GPU execution |
| `ZKML_1TO1_GATE` | GPU execution |
| `ZKML_1TO1_SLAB` | Device buffers |
| `ZKML_1TO1_SLAB_BYTES` | Device buffers |
| `ZKML_S2_A1` | Device execution |
| `ZKML_S2_A2` | Device execution |
| `ZKML_S2_A3` | Device execution |
| `ZKML_ARENA_MAX_BYTES` | Memory limits |
| `ZKML_REQUIRE_RESIDENCY` | Device residency |
| `ZKML_CUDA_ARCH` | CUDA target at build time |
| `ZKML_GEMM_BLOCK` | Matrix tiling, even 0 overrides the default |
| `ZKML_HOST_PAR_CONV` | Host parallelism |
| `ZKML_PAR_MIN` | Host parallelism |
| `ZKML_SC_PAR_MIN` | Host parallelism |
| `ZKML_WEXP_WITNESS_PAR` | Host parallelism |
| `ZKML_CREQ_WITNESS_PAR` | Host parallelism |
| `ZKML_ABSORB_BLOCK` | Transcript batching |
| `ZKML_COMMIT_BATCH_MB` | Memory and preflight settings |
| `ZKML_BWD_SELFCHECK` | Extra consistency checks |
| `ZKML_FWD_TIE_CHECK` | Extra consistency checks |
| `ZKML_HEAD_B3_PARITY` | Extra consistency checks |
| `ZKML_HEAD_B3_SELFCHECK` | Extra consistency checks |
| `ZKML_LAYERS_B3_PARITY` | Extra consistency checks |
| `ZKML_LAYERS_B3_PAR_ARMS` | Host parallelism |
| `ZKML_LAYERS_B3_PINNED` | Pinned transfers |
| `ZKML_LAYERS_B3_PREP` | Host witness scheduling |
| `ZKML_LAYERS_B3_SELFCHECK` | Extra consistency checks |
| `ZKML_C3_DEV` | Device execution |
| `ZKML_WIT_DEV` | Device execution |
| `ZKML_C3_FT_LAZY_MIN` | Device execution |
| `ZKML_V4STAGE` | Device execution |
| `ZKML_REQDEV` | Device execution |
| `ZKML_P2GPU` | Device execution |
| `ZKML_WITDEV` | Device execution |
| `ZKML_DEVPOOL` | Device memory pool |
| `ZKML_DEVPOOL_ARENA` | Device memory pool |
| `ZKML_DEVPOOL_ARENA_MIN_MIB` | Device memory pool |
| `ZKML_DEVPOOL_BT4` | Device memory pool |
| `ZKML_DEVPOOL_FENCE` | Device memory pool |
| `ZKML_DEVPOOL_KEEP_SEGS` | Device memory pool |
| `ZKML_DEVPOOL_MAX_MIB` | Device memory pool |
| `ZKML_DEVPOOL_POISON` | Device memory pool |
| `ZKML_DEVPOOL_RESERVE_MIB` | Device memory pool |
| `ZKML_DEVPOOL_SCRUB_FREE` | Device memory pool |
| `ZKML_DEVPOOL_SEG_MIB` | Device memory pool |
| `ZKML_DEVPOOL_TRACE` | Device memory pool |
| `ZKML_AK3_POISON` | Memory diagnostics |
| `ZKML_OZAKI_POISON` | Memory diagnostics |
| `ZKML_WITDEV_B1SKIP` | Device witness computation |
| `ZKML_WITDEV_HOLD` | Device witness computation |
| `ZKML_MEMP_FREE` | Device memory management |
| `ZKML_SMAXDEV` | Device execution |
| `ZKML_B1_DEV` | Device execution |
| `ZKML_P2C_DEV` | Device execution |
| `ZKML_VERIFY_THREADS` | Verifier thread count |
