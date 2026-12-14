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
//! **OWNERSHIP COLLISION, stated rather than discovered in a merge.** A
//! concurrent workstream (residency diagnosis) owns this file. Its edits apply
//! to `zkml-reduction/src/runtime.rs` unchanged; only the path moved, and this
//! re-export keeps every `crate::runtime::` call site resolving.
//!
//! **TCB SURFACE, noted for the next pass.** `print_zkml_env` is a 60-variable
//! census of `ZKML_*` PROVER knobs, and it is now inside the auditor's crate. It
//! is diagnostics and it decides nothing, but the honest two-way split here is
//! `init_rayon_pool` (shared) / `print_zkml_env` (prover), and this pass moved
//! both rather than reopen a file another agent is editing twice.

pub use zkml_reduction::runtime::*;
