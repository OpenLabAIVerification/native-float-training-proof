//! PORTMM: masked port core of the matmul units av_mm and scores_mm (Part F).
use super::*;

/// PORTMM: degree table of a masked matmul unit (scores_mm, av_mm): d = 2, 2 atoms, each its
/// own group, rounds n-2 and n-1 raised to 3 (d0 v8 :137, D10). Refused by name below 2 rounds.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub fn matmul_masked_degs(n_k_vars: usize) -> Result<Vec<usize>, String> {
    if n_k_vars < 2 {
        return Err("masked matmul: needs n >= 2 (2 raised rounds)".to_string());
    }
    Ok(degs_with_raise(n_k_vars, 2, &[n_k_vars - 2, n_k_vars - 1]))
}

/// Calls of the masked matmul core (test counter: Part F reaches it, Part F off never).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub static MATMUL_MASKED_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A masked matmul unit as proved: the two operand claims, the masked wire body, and the
/// clear-form proof shell (rounds empty, finals zero; `MatmulReduceProof` has no masked field yet).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub struct MatmulMasked {
    pub a_claim: EvalClaim<E>,
    pub b_claim: EvalClaim<E>,
    pub masked: zkml_reduction::resident::reduce::masked_port::MaskedPort,
    /// C1a class A: the clear value of final 0 at a listed site (the wire a_final).
    pub vf: Option<E>,
}

/// Matmul dispatcher of an activation x activation port site: Part F runs the masked core at
/// `site` ("av_mm", "scores_mm"); else the clear [`matmul_reduce`] (unchanged). Returns the
/// masked body beside the claims when it ran.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn matmul_dispatch_port(
    p: &mut GpuPipeline,
    a: &DeviceResident<B>,
    b: &DeviceResident<B>,
    n_a_row_vars: usize,
    n_k_vars: usize,
    n_b_col_vars: usize,
    c_claim: &EvalClaim<E>,
    t: &mut Transcript,
    site: &'static str,
    part_f: bool,
) -> (EvalClaim<E>, EvalClaim<E>, MatmulReduceProof, Option<zkml_reduction::resident::reduce::masked_port::MaskedPort>) {
    if part_f {
        let layer = port_layer().unwrap_or_else(|e| panic!("{e}"));
        let m = matmul_reduce_masked_core(p, a, b, n_a_row_vars, n_k_vars, n_b_col_vars, c_claim, t, site, layer)
            .unwrap_or_else(|e| panic!("{e}"));
        let proof = MatmulReduceProof {
            sumcheck: zkml_reduction::sumcheck_ext::SumcheckExtProof { round_polys: Vec::new() },
            a_final: m.vf.unwrap_or(E::zero()),
            b_final: E::zero(),
            mu_t: None,
            masked: None,
        };
        return (m.a_claim, m.b_claim, proof, Some(m.masked));
    }
    let (ac, bc, pr) = matmul_reduce(p, a, b, n_a_row_vars, n_k_vars, n_b_col_vars, c_claim, t);
    (ac, bc, pr, None)
}

/// PORTMM (DEV, Part F): masked matmul reduction of an activation x activation unit
/// (d = 2, 2 masked finals A_f(r), A_g(r)). Schedule (`port_next`), the device two-operand
/// masked round with both closing values opened and the device atoms A = V + m kappa(r_t) (atom 0
/// at t = n-1, atom 1 at t = n-2, as the hadamard unit). No host mask add. `site` is "av_mm" or
/// "scores_mm" (2 atoms); another site is refused by name by `port_next`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn matmul_reduce_masked_core(
    p: &mut GpuPipeline,
    a: &DeviceResident<B>,
    b: &DeviceResident<B>,
    n_a_row_vars: usize,
    n_k_vars: usize,
    n_b_col_vars: usize,
    c_claim: &EvalClaim<E>,
    t: &mut Transcript,
    site: &'static str,
    layer: u32,
) -> Result<MatmulMasked, String> {
    let (a_rows, k, b_cols) = (1usize << n_a_row_vars, 1usize << n_k_vars, 1usize << n_b_col_vars);
    if a.len() != a_rows * k || b.len() != k * b_cols || c_claim.point.len() != n_b_col_vars + n_a_row_vars {
        return Err("masked matmul: shape".to_string());
    }
    MATMUL_MASKED_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let degs = matmul_masked_degs(n_k_vars)?;
    let mut it = crate::skel::msc_route::port_next(site, layer, n_k_vars, &degs)?;
    crate::skel::msc_route::register_port_unit(&it, &degs)?;
    let effs = std::mem::take(&mut it.effs);
    let m0 = port_home_scalar(&it, 0)?;
    let m1 = port_home_scalar(&it, 1)?;
    let (mut m, run) = matmul_reduce_masked_with(p, a, b, n_a_row_vars, n_k_vars, n_b_col_vars, c_claim, t, effs, m0, m1)?;
    crate::skel::msc_route::port_finish(&it, run.eps, run.mu_t, &run.point, &m.masked.finals, run.v)?;
    crate::skel::msc_route::port_phi_set(&it, m.masked.finals[0] * m.masked.finals[1]);
    if let Some(&(_, vf)) = crate::resident::reduce::port_clear_fold(&it, site, t, &[Some(crate::resident::reduce::clear_of_final("matmul", run.f_final, m0, run.point[n_k_vars - 1]))])?.first() {
        m.vf = Some(vf);
        m.a_claim.value = vf;
    }
    Ok(m)
}

/// The prover math of [`matmul_reduce_masked_core`] for given masks (`effs[j]` has `d'_j + 1`
/// coefficients: 3, and 4 at rounds n-2 and n-1) and home scalars `m0`, `m1`. No schedule call.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn matmul_reduce_masked_with(
    p: &mut GpuPipeline,
    a: &DeviceResident<B>,
    b: &DeviceResident<B>,
    n_a_row_vars: usize,
    n_k_vars: usize,
    n_b_col_vars: usize,
    c_claim: &EvalClaim<E>,
    t: &mut Transcript,
    effs: impl Into<crate::skel::msc_route::MaskEffs>,
    m0: E,
    m1: E,
) -> Result<(MatmulMasked, crate::gpu_ntt::MaskedRunD), String> {
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;
    let n = n_k_vars;
    let want = matmul_masked_degs(n)?;
    let effs: crate::skel::msc_route::MaskEffs = effs.into();
    if effs.degs() != want {
        return Err("masked matmul: mask degree table off (d' 2..2,3,3)".to_string());
    }
    let (a_rows, k, b_cols) = (1usize << n_a_row_vars, 1usize << n, 1usize << n_b_col_vars);
    if a.len() != a_rows * k || b.len() != k * b_cols || c_claim.point.len() != n_b_col_vars + n_a_row_vars {
        return Err("masked matmul: shape".to_string());
    }
    let (r_j, r_i) = c_claim.point.split_at(n_b_col_vars);
    let f = p.restrict_dev_point(a, r_i, a_rows, k, true);
    let g = p.restrict_dev_point(b, r_j, k, b_cols, false);
    // Z-L7: device atoms on f (op 0, t = n-1) and g (op 1, t = n-2).
    // ZKML-DISPATCH-UNREGISTERED: host thread-local state only; no launch.
    // Its run is probed: res.sumcheck_masked (gpu_pipeline.rs:2638).
    crate::gpu_ntt::set_msc_atoms_at("matmul", vec![
        crate::gpu_ntt::MscAtom { t: (n - 1) as u32, op: 0, m: m0 },
        crate::gpu_ntt::MscAtom { t: (n - 2) as u32, op: 1, m: m1 },
    ]);
    let run = p
        .sumcheck_resident_masked_open_d(&f, &g, t, effs, &mut |t, mu_t| {
            zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
        })
        .inspect_err(|_| crate::gpu_ntt::clear_msc_atoms())?;
    let (vf, vg) = match (run.f_final, run.b_final) {
        (vf, Some(vg)) => (vf, vg),
        _ => return Err("masked matmul: closing values not opened".to_string()),
    };
    // The device finals already hold A = V + m kappa(r_t); no host add (it would count m twice).
    let (fa, fb) = (vf, vg);
    absorb_ext(&mut TView::new(t), SC_FINALS, &[fa, fb]);
    debug_assert_eq!(run.mu, c_claim.value, "masked matmul must discharge the C claim");
    let a_point: Vec<E> = run.point.iter().chain(r_i).copied().collect();
    let b_point: Vec<E> = r_j.iter().chain(&run.point).copied().collect();
    let masked = zkml_reduction::resident::reduce::masked_port::MaskedPort {
        mu_t: run.mu_t,
        rounds: run.rounds.clone(),
        finals: vec![fa, fb],
    };
    Ok((
        MatmulMasked {
            a_claim: EvalClaim { point: a_point, value: fa },
            b_claim: EvalClaim { point: b_point, value: fb },
            masked,
            vf: None,
        },
        run,
    ))
}
