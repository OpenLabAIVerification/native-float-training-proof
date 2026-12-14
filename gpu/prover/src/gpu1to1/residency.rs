//! R-12 (a), (g) and the slab verdict at the proof boundary, ungated: the
//! prover makes the Secret slab from its plan before proving (or refuses),
//! and asks for the residency verdict before it writes the proof file. The
//! port's plan keeps `OverPlan::Fallback`; v1 sets the slab up with `Fault`.
//! Without the `cuda_kernels` feature, or with the slab flag off, both are
//! `Ok` and do nothing. A v1 run is different: with no slab it refuses to
//! prove (`setup_for_v1`, `v1_before_first_commit`).

pub use crate::gpu1to1::model::slab::ProofShape;

/// The plan of `shape`, checked, then the slab at its high-water mark.
/// `Err`: the run must stop before proving.
pub fn setup_for_proof(shape: &ProofShape) -> Result<(), String> {
    if !crate::gpu1to1::flags::slab_on() {
        return Ok(());
    }
    let plan = crate::gpu1to1::model::slab::port_plan(shape);
    let hw = plan.high_water().map_err(|e| format!("[1TO1-SLAB-PLAN] refused: {e}"))?;
    setup_dev(shape, hw)
}

#[cfg(feature = "cuda_kernels")]
fn setup_dev(shape: &ProofShape, hw: usize) -> Result<(), String> {
    let bytes = crate::gpu1to1::k2::slab::setup_planned(hw)?;
    let nv = crate::gpu1to1::model::slab::port_max_commit_vars(shape);
    let note = if bytes == hw { "" } else { " (ZKML_1TO1_SLAB_BYTES test override)" };
    eprintln!("[1TO1-SLAB-PLAN] plan={hw} cap={bytes} max_commit_vars={nv} hiding={}{note}", shape.hiding);
    Ok(())
}

#[cfg(not(feature = "cuda_kernels"))]
fn setup_dev(_shape: &ProofShape, _hw: usize) -> Result<(), String> {
    Ok(())
}

/// v1 (R-12 (a)): the slab at the v1 plan's high-water mark `hw`, under
/// `OverPlan::Fault`. `Err` with the slab flag off, a refused plan or no
/// device: the run must stop before proving, and the fault stays counted.
pub fn setup_for_v1(hw: usize) -> Result<(), String> {
    if !crate::gpu1to1::flags::slab_on() {
        let _ = v1_before_first_commit();
        return Err("[1TO1-SLAB-PLAN] refused: a v1 run needs ZKML_1TO1_SLAB".into());
    }
    setup_v1_dev(hw)?;
    v1_before_first_commit()
}

#[cfg(feature = "cuda_kernels")]
fn setup_v1_dev(hw: usize) -> Result<(), String> {
    use crate::gpu1to1::k2::slab;
    let bytes = slab::setup_planned_as(hw, slab::OverPlan::Fault)?;
    eprintln!("[1TO1-SLAB-PLAN] v1 plan={hw} cap={bytes} over_plan=fault");
    Ok(())
}

#[cfg(not(feature = "cuda_kernels"))]
fn setup_v1_dev(_hw: usize) -> Result<(), String> {
    Err("[1TO1-SLAB-PLAN] refused: a v1 run needs the cuda_kernels build".into())
}

/// The check a v1 run makes before its first commitment: `Err` (and a
/// counted fault, so `verdict` fails too) unless the v1 slab is set up.
pub fn v1_before_first_commit() -> Result<(), String> {
    #[cfg(feature = "cuda_kernels")]
    {
        crate::gpu1to1::k2::slab::require_v1()
            .map_err(|e| format!("[1TO1-SLAB] proof refused before the first commit: {e:?}"))
    }
    #[cfg(not(feature = "cuda_kernels"))]
    {
        Err("[1TO1-SLAB] proof refused before the first commit: no device build".into())
    }
}

/// Test builds only: one real `release_to` refusal (a buffer outlives its
/// region), then a clean release, so the proof bytes do not change.
#[cfg(feature = "gk_test")]
pub fn force_refusal_for_tests() -> Result<(), String> {
    use crate::gpu1to1::k2::{SecretBuf, Stream, slab};
    let s = Stream::compute();
    let e = |e| format!("{e:?}");
    let m0 = slab::mark().map_err(e)?;
    let region = slab::Region::open(s).map_err(e)?;
    let held = SecretBuf::<u64>::alloc_on(1024, s).map_err(e)?;
    let refused = region.close().is_err();
    held.release(s);
    slab::release_to(m0, s).map_err(e)?;
    eprintln!("[1TO1-SLAB-TEST] forced release_to refusal refused={refused}");
    if refused { Ok(()) } else { Err("[1TO1-SLAB-TEST] release_to below a live buffer passed".into()) }
}

/// `Err` after any slab fault since setup: the prover writes no proof.
pub fn verdict() -> Result<(), String> {
    #[cfg(feature = "cuda_kernels")]
    {
        crate::gpu1to1::k2::slab::verdict()
    }
    #[cfg(not(feature = "cuda_kernels"))]
    {
        Ok(())
    }
}
