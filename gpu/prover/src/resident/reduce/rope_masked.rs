//! PORTROPE (DEV, Part F, C1a): masked port unit for q_rope and k_rope.
//! DRAFT FORM (not in d0 v8 or E-25; see PORTROPE/STATE.txt): sum_i w_i X_i = y,
//! w public (gen_rope_weights), d = 2, 1 atom, raised round t = k - 1 to d' = 3.
use super::*;
use zkml_reduction::resident::reduce::masked_port::MaskedPort;

/// Rope sites of PORT_ATOMS (1 atom each).
pub const SITES: [&str; 2] = ["q_rope", "k_rope"];

/// Names of the refusals of this unit.
pub const NAME_SITE: &str = "masked rope: site is not q_rope or k_rope";
pub const NAME_CLAIM: &str = "masked rope: claim not discharged by the weights";

/// Calls of the masked rope core (test counter; Part F off never reaches it).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub static ROPE_MASKED_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Degree table of the unit: 2 everywhere, 3 at the raised round k - 1.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub fn rope_masked_degs(k: usize) -> Vec<usize> {
    degs_with_raise(k, 2, &[k.saturating_sub(1)])
}

/// Result of a masked rope unit: the X claim (value masked A(r)) and the wire part.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub struct RopeMasked {
    pub claim: EvalClaim<E>,
    pub masked: MaskedPort,
    /// The clear x_final at a listed class C site ([D22] scratch), else None.
    pub vf: Option<E>,
}

/// Schedule (`port_next`), home scalar, device masked round, closing record.
/// `x` stays on the device; `c`, `s` are the public tables.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn rope_masked_core(
    p: &mut GpuPipeline,
    x: &DeviceResident<B>,
    c: &[B],
    s: &[B],
    n_vars: usize,
    y_claim: &EvalClaim<E>,
    t: &mut Transcript,
    layer: u32,
    site: &'static str,
) -> Result<RopeMasked, String> {
    if !SITES.contains(&site) {
        return Err(format!("{NAME_SITE}: {site}"));
    }
    if x.len() != 1usize << n_vars || y_claim.point.len() != n_vars || n_vars == 0 {
        return Err("masked rope: shape".to_string());
    }
    ROPE_MASKED_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let degs = rope_masked_degs(n_vars);
    let mut it = crate::skel::msc_route::port_next(site, layer, n_vars, &degs)?;
    crate::skel::msc_route::register_port_unit(&it, &degs)?;
    let effs = std::mem::take(&mut it.effs);
    let m = port_home_scalar(&it, 0)?;
    let (mut out, run) = rope_masked_with(p, x, c, s, n_vars, y_claim, t, effs, m)?;
    crate::skel::msc_route::port_finish(&it, run.eps, run.mu_t, &run.point, &[out.claim.value], run.v)?;
    let w = run.b_final.ok_or("masked rope: weight final")?;
    crate::skel::msc_route::port_phi_set(&it, w * out.claim.value);
    if let Some(&(_, vf)) = crate::resident::reduce::port_clear_fold(&it, site, t, &[Some(crate::resident::reduce::clear_of_final("rope", run.f_final, m, run.point[n_vars - 1]))])?.first() {
        (out.vf, out.claim.value) = (Some(vf), vf);
    }
    Ok(out)
}

/// Call-site arm (q_rope, k_rope): the clear rope when the masked-port statement is
/// off (bytes unchanged), else the masked core with the proof in the verifier's shape
/// (empty clear rounds, zero x_final, `masked` block). Layer from `cur_layer`.
#[allow(clippy::too_many_arguments)]
pub fn rope_port_arm(
    p: &mut GpuPipeline,
    x: &DeviceResident<B>,
    c: &[B],
    s: &[B],
    n_row_vars: usize,
    n_col_vars: usize,
    y_claim: &EvalClaim<E>,
    t: &mut Transcript,
    site: &'static str,
) -> Result<(EvalClaim<E>, zkml_reduction::stark::attn::ext::GenRopeProofExt), String> {
    #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
    let on = super::part_f_now();
    #[cfg(not(all(feature = "cuda_kernels", feature = "skel")))]
    let on = zkml_reduction::resident::reduce::masked_port::statement();
    if !on {
        let mat = crate::matmul::Matrix::new(p.materialize(x), n_row_vars, n_col_vars);
        return Ok(crate::stark::attn::ext::prove_gen_rope_chained_ext(&mat, c, s, y_claim, t));
    }
    #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
    {
        let layer = crate::skel::msc_route::cur_layer()?;
        let out = rope_masked_core(p, x, c, s, n_row_vars + n_col_vars, y_claim, t, layer, site)?;
        Ok(into_proof(out))
    }
    #[cfg(not(all(feature = "cuda_kernels", feature = "skel")))]
    {
        let _ = site;
        Err("masked rope: needs cuda_kernels + skel".to_string())
    }
}

/// The wire form the verifier arm reads: empty clear rounds, zero x_final, masked block.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
pub fn into_proof(out: RopeMasked) -> (EvalClaim<E>, zkml_reduction::stark::attn::ext::GenRopeProofExt) {
    let proof = zkml_reduction::stark::attn::ext::GenRopeProofExt {
        sumcheck: zkml_reduction::sumcheck_ext::SumcheckExtProof { round_polys: Vec::new() },
        x_final: out.vf.unwrap_or_else(<E as ark_ff::Zero>::zero),
        masked: Some(out.masked),
    };
    (out.claim, proof)
}

/// The weight vector on the device (public data, no host copy, no upload).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
fn rope_w_resident(p: &mut GpuPipeline, point: &[E], c: &[B], s: &[B]) -> Result<DeviceResident<E>, String> {
    let _g = crate::profile::scope("port.rope.w_dev");
    let buf = crate::gpu1to1::a6::rope_w_dev_masked(point, c, s).map_err(|e| format!("masked rope: device weight: {e:?}"))?;
    let (ptr, len) = (buf.ptr() as usize, buf.len() * crate::gpu1to1::core::EXT_D);
    let owner: std::sync::Arc<dyn std::any::Any + Send + Sync> = std::sync::Arc::new(buf);
    Ok(p.adopt_device_ext(crate::gpu_ntt::GpuMatrix::borrowed(ptr, len, owner), Vec::new()))
}

/// The prover math for given masks (`effs[j]` has `d'_j + 1` words: 3, and 4 at round k-1).
/// The weight vector is built on the device (public tables, no host copy).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn rope_masked_with(
    p: &mut GpuPipeline,
    x: &DeviceResident<B>,
    c: &[B],
    s: &[B],
    n_vars: usize,
    y_claim: &EvalClaim<E>,
    t: &mut Transcript,
    effs: impl Into<crate::skel::msc_route::MaskEffs>,
    m: E,
) -> Result<(RopeMasked, crate::gpu_ntt::MaskedRunD), String> {
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;
    let n = 1usize << n_vars;
    if c.len() != n || s.len() != n || x.len() != n || y_claim.point.len() != n_vars {
        return Err("masked rope: shape".to_string());
    }
    let want = rope_masked_degs(n_vars);
    let effs: crate::skel::msc_route::MaskEffs = effs.into();
    if effs.degs() != want {
        return Err("masked rope: mask degree table off (d' 2..2,3)".to_string());
    }
    let w = rope_w_resident(p, &y_claim.point, c, s)?;
    let fe = p.lift_ext_resident(x);
    // Z-L7: the device atom on x (op 0, t = n-1).
    // ZKML-DISPATCH-UNREGISTERED: host thread-local state only; no launch.
    // Its run is probed: res.sumcheck_masked (gpu_pipeline.rs:2638).
    crate::gpu_ntt::set_msc_atoms_at("rope", vec![crate::gpu_ntt::MscAtom { t: (n_vars - 1) as u32, op: 0, m }]);
    // `w` is public (`gen_rope_weights`); reading folded `w(r)` avoids host `rope_weights_at`.
    let run = p
        .sumcheck_resident_masked_open_d(&fe, &w, t, effs, &mut |t, mu_t| {
            zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
        })
        .inspect_err(|_| crate::gpu_ntt::clear_msc_atoms())?;
    if run.mu != y_claim.value {
        return Err(NAME_CLAIM.to_string());
    }
    // The device final already holds A = V + m kappa(r_t); no host add (it would count m twice).
    let a_r = run.f_final;
    absorb_ext(&mut TView::new(t), SC_FINALS, &[a_r]);
    let masked = MaskedPort { mu_t: run.mu_t, rounds: run.rounds.clone(), finals: vec![a_r] };
    Ok((RopeMasked { claim: EvalClaim { point: run.point.clone(), value: a_r }, masked, vf: None }, run))
}

#[cfg(all(test, feature = "cuda_kernels", feature = "skel"))]
mod tests {
    use super::*;
    use crate::sumcheck_ext::eval_base_at_ext;
    use ark_std::test_rng;
    use zkml_reduction::skel::msc_prove::{masked_final, scalar_from_words};

    fn rv(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<B> {
        use ark_ff::UniformRand;
        (0..n).map(|_| B::rand(rng)).collect()
    }
    fn rp(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<E> {
        use ark_ff::UniformRand;
        (0..n).map(|_| E::rand(rng)).collect()
    }
    /// Y = C.X + S.Xsw (swap adjacent entries), the CPU reference of the relation.
    fn rope_ref(x: &[B], c: &[B], s: &[B]) -> Vec<B> {
        (0..x.len()).map(|i| c[i] * x[i] + s[i] * x[i ^ 1]).collect()
    }
    fn effs_for(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<Vec<E>> {
        rope_masked_degs(n).iter().map(|d| (0..d + 1).map(|_| rp(1, rng)[0]).collect()).collect()
    }
    static ROPE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    const WORDS: [u64; 3] = [0x1234_5678_9abc_def1, 0x0fed_cba9_8765_4321, 0x1111_2222_3333_4444];

    #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
    #[test]
    fn rope_masked_final_is_v_plus_m_kappa_and_discharges_claim() {
        let _g = ROPE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut rng = test_rng();
        for &n in &[3usize, 4, 6] {
            let (x, c, s) = (rv(1 << n, &mut rng), rv(1 << n, &mut rng), rv(1 << n, &mut rng));
            let y = rope_ref(&x, &c, &s);
            let point = rp(n, &mut rng);
            let yc = EvalClaim { value: eval_base_at_ext(&y, &point), point };
            let mut p = GpuPipeline::new();
            let xd = p.upload_base(&x);
            let m: E = scalar_from_words::<E>(&WORDS);
            let (out, run) = rope_masked_with(&mut p, &xd, &c, &s, n, &yc, &mut Transcript::new(b"rope"), effs_for(n, &mut rng), m)
                .expect("masked rope");
            let v = eval_base_at_ext(&x, &out.claim.point);
            let w_ref = zkml_reduction::stark::attn::ext::rope_weights_at(&yc.point, &out.claim.point, &c, &s);
            assert_eq!(run.b_final, w_ref, "device folded public weight matches CPU rope_weights_at");
            assert_eq!(run.f_final, masked_final::<E>(v, m, out.claim.point[n - 1]), "device final is X(r) + m kappa");
            assert_eq!(out.claim.value, masked_final::<E>(v, m, out.claim.point[n - 1]));
            assert!(out.claim.value != v, "mask moves the final");
            assert_eq!(out.masked.finals, vec![out.claim.value]);
            assert_eq!(out.masked.rounds.len(), n);
            assert_eq!(run.mu, yc.value);
        }
    }

    #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
    #[test]
    fn rope_masked_refuses_wrong_claim_wrong_table_and_bad_degs() {
        let _g = ROPE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut rng = test_rng();
        let n = 4usize;
        let (x, c, s) = (rv(1 << n, &mut rng), rv(1 << n, &mut rng), rv(1 << n, &mut rng));
        let y = rope_ref(&x, &c, &s);
        let point = rp(n, &mut rng);
        let yc = EvalClaim { value: eval_base_at_ext(&y, &point), point };
        let mut p = GpuPipeline::new();
        let xd = p.upload_base(&x);
        let m: E = scalar_from_words::<E>(&WORDS);
        let run = |p: &mut GpuPipeline, c: &[B], s: &[B], yc: &EvalClaim<E>, effs: Vec<Vec<E>>| {
            rope_masked_with(p, &xd, c, s, n, yc, &mut Transcript::new(b"rope"), effs, m).err()
        };
        // Mutant: tables exchanged must FAIL by name.
        assert_eq!(run(&mut p, &s, &c, &yc, effs_for(n, &mut rng)).as_deref(), Some(NAME_CLAIM));
        // Mutant: claim off by one.
        let bad = EvalClaim { point: yc.point.clone(), value: yc.value + E::from(1u64) };
        assert_eq!(run(&mut p, &c, &s, &bad, effs_for(n, &mut rng)).as_deref(), Some(NAME_CLAIM));
        // Mutant: unraised degree table refused.
        let flat: Vec<Vec<E>> = (0..n).map(|_| rp(3, &mut rng)).collect();
        assert!(run(&mut p, &c, &s, &yc, flat).unwrap().contains("degree table"));
        // Control: honest passes.
        assert!(run(&mut p, &c, &s, &yc, effs_for(n, &mut rng)).is_none());
    }

    #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
    #[test]
    fn rope_masked_core_site_is_checked_by_name() {
        let _g = ROPE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _s = crate::skel::attempt::test_serial();
        let _ = crate::skel::attempt::wipe();
        crate::skel::attempt::new_attempt();
        let mut rng = test_rng();
        let n = 3usize;
        let (x, c, s) = (rv(1 << n, &mut rng), rv(1 << n, &mut rng), rv(1 << n, &mut rng));
        let point = rp(n, &mut rng);
        let yc = EvalClaim { value: eval_base_at_ext(&rope_ref(&x, &c, &s), &point), point };
        let mut p = GpuPipeline::new();
        let xd = p.upload_base(&x);
        let e = rope_masked_core(&mut p, &xd, &c, &s, n, &yc, &mut Transcript::new(b"r"), 910, "batch").err().unwrap();
        assert!(e.contains(NAME_SITE), "{e}");
        let e = rope_masked_core(&mut p, &xd, &c, &s, n, &yc, &mut Transcript::new(b"r"), 911, "q_rope").err().unwrap();
        assert!(e.contains("port schedule order") && e.contains("called q_rope"), "{e}");
    }

    /// Device w equals the host `gen_rope_weights`; a changed table moves w.
    #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
    #[test]
    fn rope_masked_device_weight_equals_host_reference_with_control() {
        let _g = ROPE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut rng = test_rng();
        for &n in &[2usize, 3, 6, 18] {
            let (c, s) = (rv(1 << n, &mut rng), rv(1 << n, &mut rng));
            let point = rp(n, &mut rng);
            let host = zkml_reduction::stark::attn::ext::gen_rope_weights(&point, &c, &s);
            let dev = crate::gpu1to1::a6::rope_w_dev_masked(&point, &c, &s).and_then(|d| d.download_on(crate::gpu1to1::k2::Stream::main())).expect("device w");
            assert_eq!(dev, host, "n={n}: device w equals gen_rope_weights");
            // Control: a changed s table (new buffer) gives a different w.
            let mut s2 = s.clone();
            s2[1] += B::from(1u64);
            let dev2 = crate::gpu1to1::a6::rope_w_dev_masked(&point, &c, &s2).and_then(|d| d.download_on(crate::gpu1to1::k2::Stream::main())).expect("device w2");
            assert_ne!(dev2, host, "n={n}: control, changed table moves w");
        }
    }

    #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
    #[test]
    fn rope_masked_weights_host_form_seconds_log() {
        let mut rng = test_rng();
        let n = 16usize;
        let (c, s) = (rv(1 << n, &mut rng), rv(1 << n, &mut rng));
        let point = rp(n, &mut rng);
        let t0 = std::time::Instant::now();
        let w = zkml_reduction::stark::attn::ext::gen_rope_weights(&point, &c, &s);
        let dt = t0.elapsed().as_secs_f64();
        assert_eq!(w.len(), 1 << n);
        eprintln!("PORTROPE rope w_host: {dt:.4} s per unit at 2^{n}, {:.3} s per layer (40 units)", dt * 40.0);
    }

    /// Part F off control: the clear rope still proves and verifies, and the masked core is not entered.
    #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
    #[test]
    fn rope_part_f_off_is_the_clear_rope_and_does_not_enter_the_core() {
        let _g = ROPE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use std::sync::atomic::Ordering::Relaxed;
        let before = ROPE_MASKED_CALLS.load(Relaxed);
        let mut rng = test_rng();
        for &(nr, nc) in &[(2usize, 2usize), (3, 3)] {
            let n = nr + nc;
            let (x, c, s) = (rv(1 << n, &mut rng), rv(1 << n, &mut rng), rv(1 << n, &mut rng));
            let y = rope_ref(&x, &c, &s);
            let point = rp(n, &mut rng);
            let yc = EvalClaim { value: eval_base_at_ext(&y, &point), point };
            let xm = crate::matmul::Matrix { evals: x, n_row_vars: nr, n_col_vars: nc };
            let (xc, pf) = crate::stark::attn::ext::prove_gen_rope_chained_ext(&xm, &c, &s, &yc, &mut Transcript::new(b"rope-off"));
            assert!(!pf.sumcheck.round_polys.is_empty(), "clear rounds present");
            let v = zkml_reduction::stark::attn::ext::verify_gen_rope_chained_ext(n, &c, &s, &yc, &mut Transcript::new(b"rope-off"), &pf)
                .expect("clear rope verifies");
            assert_eq!(v.value, xc.value);
        }
        assert_eq!(ROPE_MASKED_CALLS.load(Relaxed), before, "masked core not entered on the clear path");
    }

    /// Lane test: a masked rope unit in the site wire form verifies under MPORTV's arm;
    /// clear-final and clear-form controls are refused by name.
    #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
    #[test]
    fn rope_masked_site_unit_verifies_under_the_mportv_arm_and_clear_forms_refused() {
        use zkml_reduction::resident::reduce::masked_port::{rope as vrope, set_statement, take_closings};
        let _g = ROPE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut rng = test_rng();
        let (nr, nc) = (2usize, 3usize);
        let n = nr + nc;
        let (x, c, s) = (rv(1 << n, &mut rng), rv(1 << n, &mut rng), rv(1 << n, &mut rng));
        let point = rp(n, &mut rng);
        let yc = EvalClaim { value: eval_base_at_ext(&rope_ref(&x, &c, &s), &point), point };
        let mut p = GpuPipeline::new();
        let xd = p.upload_base(&x);
        let m: E = scalar_from_words::<E>(&WORDS);
        let (out, _run) = rope_masked_with(&mut p, &xd, &c, &s, n, &yc, &mut Transcript::new(b"rope-site"), effs_for(n, &mut rng), m)
            .expect("masked rope");
        let (claim, proof) = into_proof(out);
        assert!(proof.sumcheck.round_polys.is_empty() && proof.masked.is_some());
        set_statement(true);
        take_closings();
        let v = vrope::verify(n, &c, &s, &yc, &mut Transcript::new(b"rope-site"), &proof).expect("MPORTV arm accepts");
        assert_eq!(v.point, claim.point);
        assert_eq!(v.value, claim.value);
        let honest = take_closings();
        assert_eq!(honest.len(), 1, "one closing recorded");
        let honest_sigma = honest[0].sigma;
        // Stand-in for the opened mask block value: the closing check is sigma == opened.
        let closing_ok = |cl: &[zkml_reduction::resident::reduce::masked_port::Closing]| cl.len() == 1 && cl[0].sigma == honest_sigma;
        assert!(closing_ok(&honest), "closing accepts the honest claim");
        // Control: a clear final in the masked unit is refused.
        let mut bad = proof.clone();
        bad.x_final = E::from(1u64);
        assert!(vrope::verify(n, &c, &s, &yc, &mut Transcript::new(b"rope-site"), &bad).is_none());
        // Control: the clear proof under the Part F statement is refused.
        let xm = crate::matmul::Matrix { evals: x.clone(), n_row_vars: nr, n_col_vars: nc };
        let (_, clear) = crate::stark::attn::ext::prove_gen_rope_chained_ext(&xm, &c, &s, &yc, &mut Transcript::new(b"rope-site"));
        assert!(vrope::verify(n, &c, &s, &yc, &mut Transcript::new(b"rope-site"), &clear).is_none());
        // Control: a wrong claim value is refused.
        let wrong = EvalClaim { point: yc.point.clone(), value: yc.value + E::from(1u64) };
        // The unit defers the claim check to the closing (masked_arm.rs:133,:143,:155).
        let _ = vrope::verify(n, &c, &s, &wrong, &mut Transcript::new(b"rope-site"), &proof);
        let wrong_cl = take_closings();
        assert_eq!(wrong_cl.len(), 1);
        assert_ne!(wrong_cl[0].sigma, honest_sigma, "wrong claim sigma differs from the honest sigma");
        assert!(!closing_ok(&wrong_cl), "closing refuses the wrong claim");
        set_statement(false);
    }

    #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
    #[test]
    fn clear_of_final_takes_the_atom_term_off_and_a_wrong_m_does_not() {
        let mut rng = test_rng();
        let v = rp(3, &mut rng);
        let (m, r) = (v[0], v[1]);
        let a = masked_final::<E>(v[2], m, r);
        assert_ne!(a, v[2], "the atom term moves the final");
        assert_eq!(crate::resident::reduce::clear_of_final("rope", a, m, r), v[2]);
        assert_ne!(crate::resident::reduce::clear_of_final("rope", a, v[2], r), v[2], "wrong m is caught");
    }
}
