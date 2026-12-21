//! **MOVED to `zkml_reduction::runtime`** (TCB_SPLIT_MAP.md step 8).
//!
//! `src/bin/zkml_verify_file` is a binary of `zkml-reduction` now, and its very
//! first statement is `init_rayon_pool()`. A binary that cannot name
//! `zkml-proto` cannot call a `zkml-proto` function, so this file had to cross
//! for the link-level property to be reachable at all.
//!
//! The whole file moved, tests included: it has ZERO crate-internal edges (std +
//! rayon only), so there was nothing to split and no impl tax — `CpuBudget`'s
//! impl is entirely policy and reporting.
//!
//! The re-export preserves existing `crate::runtime::` call sites. The
//! verifier crate contains the shared `init_rayon_pool` and the diagnostic
//! `print_zkml_env`. The latter lists prover settings and makes no verification
//! decisions.

pub use zkml_reduction::runtime::*;
