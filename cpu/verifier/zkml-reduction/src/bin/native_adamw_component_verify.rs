//! Default AdamW component verifier: direct typed SSA, private LogUp wiring,
//! masked arithmetic kernels and the shared native PCS. Legacy proof schemas
//! are deliberately rejected; legacy controls have a separate opt-in binary.
#[path = "ssa_adamw_verify.rs"]
mod direct_ssa;
fn main() {
    direct_ssa::main();
}
