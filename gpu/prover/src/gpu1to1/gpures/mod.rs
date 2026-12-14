//! GPURES interfaces (GR-1): the host-only types, traits and refusing stubs of
//! the GPU-resident layer prover. No kernel, no device call, nothing wired.
//!
//! Every stub refuses by name: `gpures: <op> not built`. Shared types of the
//! forward module (`Alloc`, `Region`, `Site`) are stand-ins in `alloc.rs`
//! until `fwdmod` merges; then they become a re-export.

pub mod alloc;
pub mod chain;
pub mod claimlog;
pub mod exec;
pub mod key;
pub mod op;
pub mod plan;
pub mod plan_set;
pub mod prooflog;
pub mod region;
pub mod words;

#[cfg(test)]
#[path = "../tests/gpures_tests.rs"]
mod tests;

pub use alloc::{arena_bytes, assert_fits, Alloc, ArenaErr, ClaimSlot, Declared, Elem, GAlloc, GSizer, Region, Site, WordId};
pub use chain::*;
pub use claimlog::*;
pub use exec::*;
pub use key::*;
pub use op::*;
pub use plan::*;
pub use plan_set::*;
pub use prooflog::*;
pub use region::*;
pub use words::*;

/// Flag names, class C in `runtime.rs` once registered (default off).
pub const FLAG_GPURES: &str = "ZKML_GPURES";
pub const FLAG_GPURES_STEPS: [&str; 10] = [
    "ZKML_GPURES_T",
    "ZKML_GPURES_TXC",
    "ZKML_GPURES_CLOG",
    "ZKML_GPURES_SEAL",
    "ZKML_GPURES_C2PD",
    "ZKML_GPURES_PORT",
    "ZKML_GPURES_P2",
    "ZKML_GPURES_HEAD",
    "ZKML_GPURES_P4",
    "ZKML_GPURES_END",
];

/// A refusal at plan-build time. The text is the refusal name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanErr(pub String);

impl std::fmt::Display for PlanErr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for PlanErr {}

impl From<ArenaErr> for PlanErr {
    fn from(e: ArenaErr) -> Self {
        PlanErr(format!("{e:?}"))
    }
}

/// The text of a stub that is not built.
pub fn not_built_text(op: &str) -> String {
    format!("gpures: {op} not built")
}
