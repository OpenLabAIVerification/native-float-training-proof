//! Stop 12 gate (a): per masked arm kind, 1 claim run on the device prover core with
//! nonzero m, then the verifier claim check on the SAME transcript. Checks: sigma equals
//! S(g) = sum_j ev(effs_j, g_j); each final equals V + kappa m (check_final_scalars).
//! Controls: m = 0 passes with no nonzero atom; a dropped kappa term (reference side, and
//! device side by ZKML_MSC_ATOMS_FORCE0) is refused by name; a flipped round cell fails.
#![cfg(all(test, feature = "cuda_kernels", feature = "skel", feature = "stmt_dev"))]
#![allow(unused_imports, dead_code)]
use super::*;
use crate::sumcheck_ext::eval_base_at_ext;
use ark_ff::{Field, One, UniformRand, Zero};
use ark_std::test_rng;
use std::sync::atomic::Ordering::Relaxed;
use zkml_reduction::resident::reduce::masked_arm::MaskedUnit;
use zkml_reduction::resident::reduce::masked_port::{self as mp, ClosingClaims, FinalScalar};

const LOG_N: u32 = 22;

fn rand_vec(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<B> {
    (0..n).map(|_| B::rand(rng)).collect()
}
fn rand_point(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<E> {
    (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect()
}
fn words(w: [u64; 3]) -> E {
    zkml_reduction::skel::msc_prove::scalar_from_words::<E>(&w)
}
fn ev(s: &[E], t: E) -> E {
    s.iter().rev().fold(E::zero(), |a, &c| a * t + c)
}
fn sg_of(effs: &[Vec<E>], g: &[E]) -> E {
    g.iter().zip(effs).fold(E::zero(), |s, (&gj, e)| s + ev(e, gj))
}
fn effs_for(degs: &[usize], rng: &mut impl ark_std::rand::Rng) -> Vec<Vec<E>> {
    degs.iter().map(|d| (0..d + 1).map(|_| rand_point(1, rng)[0]).collect()).collect()
}

/// Home scalars m_q of the production frame, set by scalar_part::Prod while a scalar test runs.
static PROD_MS: std::sync::Mutex<Option<Vec<E>>> = std::sync::Mutex::new(None);
fn pick_m(q: usize, dflt: E) -> E {
    PROD_MS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(dflt, |v| v[q])
}

struct Force0;
impl Force0 {
    fn on() -> Self {
        unsafe { std::env::set_var("ZKML_MSC_ATOMS_FORCE0", "1") };
        Force0
    }
}
impl Drop for Force0 {
    fn drop(&mut self) {
        unsafe { std::env::remove_var("ZKML_MSC_ATOMS_FORCE0") };
    }
}

struct Out {
    refused: Option<String>,
    sigma: E,
    sg: E,
    finals: Vec<E>,
    v_true: Vec<E>,
    ms: Vec<E>,
    kappas: Vec<E>,
    nz: u64,
    chains_equal: Option<bool>,
    point: Vec<E>,
    eps: E,
    degs: Vec<usize>,
}

fn nz_since(n0: u64) -> u64 {
    crate::gpu_ntt::MSC_ATOMS_NONZERO.load(Relaxed) - n0
}

fn refused_out(why: String, nz: u64) -> Out {
    Out { refused: Some(why), sigma: E::zero(), sg: E::zero(), finals: vec![], v_true: vec![], ms: vec![], kappas: vec![], nz, chains_equal: None, point: vec![], eps: E::zero(), degs: vec![] }
}

fn scalars(o: &Out, kappas: &[E]) -> ClosingClaims {
    let finals = (0..o.finals.len())
        .map(|q| FinalScalar { layer: 0, q: q as u64, cell: zkml_reduction::skel::mask_slot::scal_group_cell(LOG_N, q as u64), kappa: kappas[q], value: o.finals[q] })
        .collect();
    ClosingClaims { lin: Vec::new(), finals, bound: Vec::new(), folded: Vec::new() }
}

/// The verifier's final check (Z-L7) with the true V and the true m.
fn final_check(o: &Out, kappas: &[E]) -> Result<usize, String> {
    let cc = scalars(o, kappas);
    let cells: Vec<u64> = (0..o.finals.len() as u64).map(|q| zkml_reduction::skel::mask_slot::scal_group_cell(LOG_N, q)).collect();
    mp::check_final_scalars(
        &cc,
        LOG_N,
        |f| Some(o.v_true[f.q as usize]),
        |_l, cell| cells.iter().position(|&c| c == cell).map(|q| o.ms[q]),
    )
}

fn flip_cell(m: &mut zkml_reduction::resident::reduce::masked_port::MaskedPort) {
    m.rounds[0][0] += E::one();
}

fn run_rowscale(mzero: bool, flip: bool) -> Out {
    let mut rng = test_rng();
    let (nr, nc) = (3usize, 2usize);
    let (rows, cols) = (1usize << nr, 1usize << nc);
    let x = rand_vec(rows * cols, &mut rng);
    let scale = rand_vec(rows, &mut rng);
    let n: Vec<B> = (0..rows * cols).map(|i| x[i] * scale[i / cols]).collect();
    let point = rand_point(nr + nc, &mut rng);
    let n_claim = EvalClaim { value: eval_base_at_ext(&n, &point), point };
    let effs: Vec<Vec<E>> = (0..nr).map(|j| (0..if j + 1 == nr { 4 } else { 3 }).map(|_| rand_point(1, &mut rng)[0]).collect()).collect();
    let m = if mzero { E::zero() } else { pick_m(0, words([0x1234_5678_9abc, 0x0fed_cba9_8765, 0x1111_2222_3333])) };
    let mut p = GpuPipeline::new();
    let x_dev = p.upload_base(&x);
    let mut pt = Transcript::new(b"msc1cl-rs");
    let n0 = crate::gpu_ntt::MSC_ATOMS_NONZERO.load(Relaxed);
    let (claim, mut proof, _r) = rowscale_masked_core(&mut p, &x_dev, &scale, nr, nc, &n_claim, &mut pt, effs.clone(), m).expect("masked core");
    let nz = nz_since(n0);
    if flip {
        flip_cell(proof.masked.as_mut().unwrap());
    }
    mp::set_statement(true);
    mp::take_closings();
    let mut vt = Transcript::new(b"msc1cl-rs");
    let r = mp::rowscale(&scale, None, nr, nc, &n_claim, &mut vt, &proof);
    let cl = mp::take_closings();
    mp::set_statement(false);
    if let Err(e) = r {
        return refused_out(e.why, nz);
    }
    assert_eq!(cl.len(), 1, "one closing");
    let c = &cl[0];
    Out {
        refused: None,
        sigma: c.sigma,
        sg: sg_of(&effs, &c.point),
        finals: c.finals.clone(),
        v_true: vec![eval_base_at_ext(&x, &claim.point)],
        ms: vec![m],
        kappas: c.kappas.clone(),
        nz,
        point: c.point.clone(),
        eps: c.eps,
        degs: effs.iter().map(|e| e.len() - 1).collect(),
        chains_equal: Some(pt.digest() == vt.digest()),
    }
}

fn run_batch(mzero: bool, flip: bool) -> Out {
    let mut rng = test_rng();
    let n = 4usize;
    let buf = rand_vec(1 << n, &mut rng);
    let claims: Vec<EvalClaim<E>> = (0..3)
        .map(|_| {
            let point = rand_point(n, &mut rng);
            EvalClaim { value: eval_base_at_ext(&buf, &point), point }
        })
        .collect();
    let effs: Vec<Vec<E>> = (0..n).map(|j| (0..if j + 1 == n { 4 } else { 3 }).map(|_| rand_point(1, &mut rng)[0]).collect()).collect();
    let m = if mzero { E::zero() } else { pick_m(0, words([0x1234_5678_9abc, 0x0fed_cba9_8765, 0x1111_2222_3333])) };
    let mut p = GpuPipeline::new();
    let dev = p.upload_base(&buf);
    let mut pt = Transcript::new(b"msc1cl-hb");
    let n0 = crate::gpu_ntt::MSC_ATOMS_NONZERO.load(Relaxed);
    let (claim, mut proof, _r) = batch_claims_masked_with(&mut p, &dev, n, &claims, &mut pt, effs.clone(), m).expect("masked round");
    let nz = nz_since(n0);
    if flip {
        flip_cell(proof.masked.as_mut().unwrap());
    }
    mp::set_statement(true);
    mp::take_closings();
    let mut vt = Transcript::new(b"msc1cl-hb");
    let r = mp::batch(n, &claims, &mut vt, &proof);
    let cl = mp::take_closings();
    mp::set_statement(false);
    if let Err(e) = r {
        return refused_out(e.why, nz);
    }
    assert_eq!(cl.len(), 1, "one closing");
    let c = &cl[0];
    Out {
        refused: None,
        sigma: c.sigma,
        sg: sg_of(&effs, &c.point),
        finals: c.finals.clone(),
        v_true: vec![eval_base_at_ext(&buf, &claim.point)],
        ms: vec![m],
        kappas: c.kappas.clone(),
        nz,
        point: c.point.clone(),
        eps: c.eps,
        degs: effs.iter().map(|e| e.len() - 1).collect(),
        chains_equal: Some(pt.digest() == vt.digest()),
    }
}

fn run_hadamard(mzero: bool, flip: bool) -> Out {
    let mut rng = test_rng();
    let n = 4usize;
    let av = rand_vec(1 << n, &mut rng);
    let bv = rand_vec(1 << n, &mut rng);
    let h: Vec<B> = av.iter().zip(&bv).map(|(x, y)| *x * *y).collect();
    let point = rand_point(n, &mut rng);
    let h_claim = EvalClaim { value: eval_base_at_ext(&h, &point), point };
    let mut p = GpuPipeline::new();
    let (ad, bd) = (p.upload_base(&av), p.upload_base(&bv));
    let effs = effs_for(&hadamard_masked_degs(n).unwrap(), &mut rng);
    let (m0, m1) = if mzero {
        (E::zero(), E::zero())
    } else {
        (pick_m(0, words([0x1234_5678_9abc, 0x0fed_cba9_8765, 0x1111_2222_3333])), pick_m(1, words([0x2222_3333_4444, 0x6666_7777_8888, 0x0abc_def0_1234])))
    };
    let mut pt = Transcript::new(b"msc1cl-had");
    let n0 = crate::gpu_ntt::MSC_ATOMS_NONZERO.load(Relaxed);
    let (ca, cb, mut proof, _r) = hadamard_reduce_masked_with(&mut p, &ad, &bd, n, &h_claim, &mut pt, effs.clone(), m0, m1).expect("masked round");
    let nz = nz_since(n0);
    if flip {
        flip_cell(proof.masked.as_mut().unwrap());
    }
    mp::set_statement(true);
    mp::take_closings();
    let mut vt = Transcript::new(b"msc1cl-had");
    let r = mp::hadamard(n, &h_claim, &mut vt, &proof);
    let cl = mp::take_closings();
    mp::set_statement(false);
    if let Err(e) = r {
        return refused_out(e.why, nz);
    }
    assert_eq!(cl.len(), 1, "one closing");
    let c = &cl[0];
    Out {
        refused: None,
        sigma: c.sigma,
        sg: sg_of(&effs, &c.point),
        finals: c.finals.clone(),
        v_true: vec![eval_base_at_ext(&av, &ca.point), eval_base_at_ext(&bv, &cb.point)],
        ms: vec![m0, m1],
        kappas: c.kappas.clone(),
        nz,
        point: c.point.clone(),
        eps: c.eps,
        degs: effs.iter().map(|e| e.len() - 1).collect(),
        chains_equal: Some(pt.digest() == vt.digest()),
    }
}

fn run_mm(mzero: bool, flip: bool) -> Out {
    use zkml_reduction::skel::v4v::masked_arm::verify_unit;
    let mut rng = test_rng();
    let (nar, nk, nbc) = (2usize, 3usize, 2usize);
    let (ar, k, bc) = (1usize << nar, 1usize << nk, 1usize << nbc);
    let a = rand_vec(ar * k, &mut rng);
    let b = rand_vec(k * bc, &mut rng);
    let mut c = vec![B::zero(); ar * bc];
    for i in 0..ar {
        for j in 0..bc {
            c[i * bc + j] = (0..k).fold(B::zero(), |s, x| s + a[i * k + x] * b[x * bc + j]);
        }
    }
    let point = rand_point(nbc + nar, &mut rng);
    let c_claim = EvalClaim { value: eval_base_at_ext(&c, &point), point };
    let mut p = GpuPipeline::new();
    let (ad, bd) = (p.upload_base(&a), p.upload_base(&b));
    let degs = matmul_masked_degs(nk).unwrap();
    let effs = effs_for(&degs, &mut rng);
    let (m0, m1) = if mzero {
        (E::zero(), E::zero())
    } else {
        (pick_m(0, words([0x1234_5678_9abc, 0x0fed_cba9_8765, 0x1111_2222_3333])), pick_m(1, words([0x2222_3333_4444, 0x6666_7777_8888, 0x0abc_def0_1234])))
    };
    let mut pt = Transcript::new(b"msc1cl-mm");
    let n0 = crate::gpu_ntt::MSC_ATOMS_NONZERO.load(Relaxed);
    let (mm, run) = matmul_reduce_masked_with(&mut p, &ad, &bd, nar, nk, nbc, &c_claim, &mut pt, effs.clone(), m0, m1).expect("masked round");
    let nz = nz_since(n0);
    let mut masked = mm.masked.clone();
    if flip {
        flip_cell(&mut masked);
    }
    let ts = vec![nk - 1, nk - 2];
    let unit = MaskedUnit { mu_t: Some(masked.mu_t), rounds: &masked.rounds, finals: &masked.finals };
    let mut t = Transcript::new(b"msc1cl-mm");
    let mut view = zkml_reduction::fasr_next::tview::TView::new(&mut t);
    let out = match verify_unit(&mut view, true, c_claim.value, &degs, &ts, &unit, |_pt, f| f[0] * f[1]) {
        Ok(o) => o,
        Err(e) => return refused_out(e.why, nz),
    };
    let chains_equal = (!flip).then(|| out.point == run.point && out.eps == run.eps);
    Out {
        refused: None,
        sigma: out.sigma,
        sg: sg_of(&effs, &out.point),
        finals: masked.finals.clone(),
        v_true: vec![eval_base_at_ext(&a, &mm.a_claim.point), eval_base_at_ext(&b, &mm.b_claim.point)],
        ms: vec![m0, m1],
        kappas: out.kappas.clone(),
        nz,
        point: out.point.clone(),
        eps: out.eps,
        degs: effs.iter().map(|e| e.len() - 1).collect(),
        chains_equal,
    }
}

fn run_rope(mzero: bool, flip: bool) -> Out {
    use zkml_reduction::skel::v4v::masked_arm::verify_unit;
    let mut rng = test_rng();
    let n = 4usize;
    let (x, c, s) = (rand_vec(1 << n, &mut rng), rand_vec(1 << n, &mut rng), rand_vec(1 << n, &mut rng));
    let y: Vec<B> = (0..x.len()).map(|i| c[i] * x[i] + s[i] * x[i ^ 1]).collect();
    let point = rand_point(n, &mut rng);
    let yc = EvalClaim { value: eval_base_at_ext(&y, &point), point };
    let mut p = GpuPipeline::new();
    let xd = p.upload_base(&x);
    let degs = rope_masked::rope_masked_degs(n);
    let effs = effs_for(&degs, &mut rng);
    let m = if mzero { E::zero() } else { pick_m(0, words([0x1234_5678_9abc, 0x0fed_cba9_8765, 0x1111_2222_3333])) };
    let mut pt = Transcript::new(b"msc1cl-rope");
    let n0 = crate::gpu_ntt::MSC_ATOMS_NONZERO.load(Relaxed);
    let (out, run) = rope_masked::rope_masked_with(&mut p, &xd, &c, &s, n, &yc, &mut pt, effs.clone(), m).expect("masked rope");
    let nz = nz_since(n0);
    let mut masked = out.masked.clone();
    if flip {
        flip_cell(&mut masked);
    }
    let w = zkml_reduction::stark::attn::ext::gen_rope_weights(&yc.point, &c, &s);
    let unit = MaskedUnit { mu_t: Some(masked.mu_t), rounds: &masked.rounds, finals: &masked.finals };
    let mut t = Transcript::new(b"msc1cl-rope");
    let mut view = zkml_reduction::fasr_next::tview::TView::new(&mut t);
    let phi = |pt: &[E], f: &[E]| zkml_reduction::sumcheck_ext::eval_ext_mle(&w, pt) * f[0];
    let vo = match verify_unit(&mut view, true, yc.value, &degs, &[n - 1], &unit, phi) {
        Ok(o) => o,
        Err(e) => return refused_out(e.why, nz),
    };
    let chains_equal = (!flip).then(|| vo.point == run.point && vo.eps == run.eps);
    Out {
        refused: None,
        sigma: vo.sigma,
        sg: sg_of(&effs, &vo.point),
        finals: masked.finals.clone(),
        v_true: vec![eval_base_at_ext(&x, &out.claim.point)],
        ms: vec![m],
        kappas: vo.kappas.clone(),
        nz,
        point: vo.point.clone(),
        eps: vo.eps,
        degs: effs.iter().map(|e| e.len() - 1).collect(),
        chains_equal,
    }
}

fn pass_case(o: &Out) {
    assert!(o.refused.is_none(), "arm accepts: {:?}", o.refused);
    assert_eq!(o.sigma, o.sg, "sigma equals S(g)");
    assert_eq!(o.chains_equal, Some(true), "same transcript");
    assert_eq!(o.nz as usize, o.finals.len(), "one nonzero atom per final");
    for q in 0..o.finals.len() {
        assert!(!o.kappas[q].is_zero() && !o.ms[q].is_zero());
        assert_eq!(o.finals[q], o.v_true[q] + o.kappas[q] * o.ms[q], "final {q} is V + kappa m");
        assert_ne!(o.finals[q], o.v_true[q], "the mask moves final {q}");
    }
    assert_eq!(final_check(o, &o.kappas), Ok(o.finals.len()));
}

fn m0_case(o: &Out) {
    assert!(o.refused.is_none(), "arm accepts: {:?}", o.refused);
    assert_eq!(o.sigma, o.sg, "sigma equals S(g)");
    assert_eq!(o.chains_equal, Some(true), "same transcript");
    assert_eq!(o.nz, 0, "m = 0: no nonzero atom");
    assert_eq!(o.finals, o.v_true, "m = 0: finals are V");
    assert_eq!(final_check(o, &o.kappas), Ok(o.finals.len()));
}

fn kappa_dropped_ref_case(o: &Out) {
    assert_eq!(final_check(o, &o.kappas), Ok(o.finals.len()), "control: honest check passes");
    let zero = vec![E::zero(); o.kappas.len()];
    let e = final_check(o, &zero).expect_err("a reference that drops kappa must refuse");
    assert!(e.starts_with(mp::NAME_FINAL_MISMATCH), "refused by name: {e}");
}

fn kappa_dropped_dev_case(o: &Out) {
    assert!(o.refused.is_none(), "arm accepts: {:?}", o.refused);
    assert_eq!(o.nz, 0, "FORCE0 hook fired: the device dropped every atom");
    assert_eq!(o.sigma, o.sg, "sigma still equals S(g)");
    assert!(o.ms.iter().all(|m| !m.is_zero()), "the claim keeps m != 0");
    assert_eq!(o.finals, o.v_true, "device final holds V only");
    match final_check(o, &o.kappas) {
        Err(e) => assert!(e.starts_with(mp::NAME_FINAL_MISMATCH), "refused by name: {e}"),
        Ok(n) => panic!("STOP 12 FINDING: verifier accepted {n} finals with the kappa term dropped on the device"),
    }
}

fn cell_flip_case(o: &Out) {
    assert!(o.refused.is_some() || o.sigma != o.sg, "a flipped round cell must be refused or break sigma = S(g)");
}

macro_rules! arm_tests {
    ($arm:ident, $run:ident) => {
        mod $arm {
            use super::*;
            fn guard() -> std::sync::MutexGuard<'static, ()> {
                crate::skel::attempt::test_serial()
            }
            #[test]
            fn msc1cl_pass() {
                let _g = guard();
                pass_case(&$run(false, false));
            }
            #[test]
            fn msc1cl_m0() {
                let _g = guard();
                m0_case(&$run(true, false));
            }
            #[test]
            fn msc1cl_kappa_dropped_ref() {
                let _g = guard();
                kappa_dropped_ref_case(&$run(false, false));
            }
            #[test]
            fn msc1cl_kappa_dropped_dev() {
                let _g = guard();
                let _f = Force0::on();
                kappa_dropped_dev_case(&$run(false, false));
            }
            #[test]
            fn msc1cl_cell_flip() {
                let _g = guard();
                cell_flip_case(&$run(false, true));
            }
        }
    };
}

arm_tests!(msc1cl_mm, run_mm);
arm_tests!(msc1cl_hadamard, run_hadamard);
arm_tests!(msc1cl_batch, run_batch);
arm_tests!(msc1cl_rowscale, run_rowscale);
arm_tests!(msc1cl_rope, run_rope);

// ---- Stop 12 cycle 3: the scalar-cell part of a claim (edge and fold terms) ----
// Per arm kind (real device core, nonzero m, same transcript), the verifier claim builder
// (`mp::closing_claims`) and the prover claim builder (`layer_lin_claims_formb`) are run on the
// same closing. The claim identity is value == block part + scalar part, with the block part
// S(g) of the honest rounds and the scalar part read from the PRODUCTION frame (Prod::enter):
// register_layer_schedule (sound.rs:2478), scatter_layer_guarded (production scatter), window
// read back, and m_q = home_scalar_from(seed, layer_space, q) fed to the arm as its m (pick_m),
// the same calls as edge_fold below. Controls: a left-out scalar term, a flipped frame cell,
// and the m = 0 run (frame scalar cells zeroed) must fail or hold as named in each test.
// Values are test constants (public). A mismatch panics with STOP 12 FINDING and both parts.
#[cfg(feature = "c2p_test_seed")]
mod scalar_part {
    use super::*;
    use crate::c2p_gpu::{MaskSlot, TestDeviceCells};
    use crate::skel::msc_route::{
        clear_layer, drop_all, drop_layer, layer_lin_claims_formb, register_layer_schedule, scatter_layer_guarded, LayerDims, PortClosing, PortEdges, PortPlace,
        PORT_UNITS_PER_LAYER, SLOT_WINDOW,
    };
    use zkml_reduction::fasr_next::field::ChallengeField;
    use zkml_reduction::fasr_next::msc::{eval_term, CellSource, LinClaim, LinTerm};
    use zkml_reduction::skel::mask_slot::{layer_space, scal_group_cell};

    const LN: u32 = 20;
    const LAYER: u32 = 3;

    pub struct Frame(Vec<B>);
    impl CellSource for Frame {
        fn cell(&self, _oracle: u32, idx: u64) -> B {
            self.0.get(idx as usize).copied().unwrap_or_else(B::zero)
        }
    }

    /// The production frame of layer 3: scattered by the production slot scatter.
    pub struct Prod {
        win: Vec<B>,
        cells: *mut u64,
        _dev: TestDeviceCells,
    }
    impl Prod {
        /// `zero_m`: the m = 0 control (scalar group cells zeroed, arms run with m = 0).
        pub fn enter(zero_m: bool) -> Prod {
            let key: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(11).wrapping_add(5));
            let _ = crate::skel::attempt::wipe();
            crate::skel::attempt::new_attempt();
            crate::skel::attempt::set_test_seed(key);
            let host = vec![0u64; 1 << LN];
            let dev = TestDeviceCells::new(&host).expect("device cells");
            let cells = dev.ptr() as *mut u64;
            drop_all();
            drop_layer(LAYER);
            let dims = LayerDims { ns: 3, nm: 2, nd: 3, nf: 2 };
            let n_reg = register_layer_schedule(LAYER, dims).expect("register_layer_schedule");
            assert_eq!(n_reg, PORT_UNITS_PER_LAYER as usize, "all port units registered");
            let n = unsafe { scatter_layer_guarded(LAYER, cells, LN, 0) }.expect("production scatter");
            assert_eq!(n, PORT_UNITS_PER_LAYER as usize, "units scattered");
            let raw = unsafe { MaskSlot::borrowed(cells, SLOT_WINDOW) }.expect("window").read_for_test().expect("read");
            assert!(raw.iter().any(|&w| w != 0), "the production scatter wrote the round cells");
            let seed = crate::skel::attempt::seed().expect("seed");
            let mut buf = Vec::new();
            let ms: Vec<E> = (0..2u32).map(|q| crate::resident::reduce::home_scalar_from(seed, layer_space(LAYER), q, &mut buf).expect("home scalar")).collect();
            let mut win: Vec<B> = raw.iter().map(|&w| B::from(w)).collect();
            if !zero_m {
                // the frame scalar cells are the production home scalars of the seed, limb for limb
                for (q, m) in ms.iter().enumerate() {
                    assert!(!m.is_zero(), "nonzero m");
                    for (t, w) in <E as ChallengeField>::coords(m).into_iter().enumerate() {
                        assert_eq!(win[(scal_group_cell(LN, q as u64) + t as u64) as usize], w, "frame cell of group {q} limb {t} is the seeded home scalar");
                    }
                }
                *PROD_MS.lock().unwrap_or_else(|e| e.into_inner()) = Some(ms);
            } else {
                for q in 0..2u64 {
                    for t in 0..4 {
                        win[(scal_group_cell(LN, q) + t) as usize] = B::zero();
                    }
                }
            }
            Prod { win, cells, _dev: dev }
        }
        pub fn frame(&self) -> Frame {
            Frame(self.win.clone())
        }
        /// Control: the same frame with limb 0 of scalar group q changed.
        pub fn frame_wrong(&self, q: usize) -> Frame {
            let mut w = self.win.clone();
            w[scal_group_cell(LN, q as u64) as usize] += B::one();
            Frame(w)
        }
    }
    impl Drop for Prod {
        fn drop(&mut self) {
            *PROD_MS.lock().unwrap_or_else(|e| e.into_inner()) = None;
            let _ = unsafe { clear_layer(LAYER, self.cells, LN) };
            drop_all();
            let _ = crate::skel::attempt::wipe();
        }
    }

    fn scalar_part(cl: &LinClaim<E>, fr: &Frame) -> E {
        cl.terms.iter().filter(|t| t.offset >= scal_group_cell(LN, 0)).fold(E::zero(), |s, t| s + eval_term(fr, t).expect("scalar term evaluates"))
    }

    fn n_scalar(cl: &LinClaim<E>) -> usize {
        cl.terms.iter().filter(|t| t.offset >= scal_group_cell(LN, 0)).count()
    }

    fn closing_of(o: &Out, n: usize, clear: &[Option<E>], alpha: E, eps: E, sigma: E, edges: Vec<(usize, usize, E)>) -> mp::Closing {
        mp::Closing {
            site: "hadamard",
            eps,
            point: o.point.clone(),
            v: E::zero(),
            sigma,
            kappas: o.kappas[..n].to_vec(),
            finals: o.finals[..n].to_vec(),
            layer: Some(LAYER),
            edges,
            bound: vec![false; n],
            edge_err: None,
            call: "",
            clear: clear.to_vec(),
            fold: alpha,
            degs: o.degs.clone(),
        }
    }

    fn port_of(o: &Out, n: usize, inst: u32, first_q: u32, fr: usize, eps: E, v: E) -> PortClosing {
        PortClosing {
            layer: LAYER,
            place: PortPlace { inst, first_round: fr as _, first_q },
            k: o.point.len(),
            eps,
            point: o.point.clone(),
            finals: o.finals[..n].to_vec(),
            v,
            degs: o.degs.clone(),
        }
    }

    fn col(_c: &PortClosing, _a: usize) -> Result<Vec<LinTerm<E>>, String> {
        Ok(vec![LinTerm { oracle: 2, offset: 0, log_size: 0, point: vec![], coef: E::one() }])
    }

    fn phi(c: &PortClosing) -> E {
        c.finals.iter().fold(E::zero(), |s, x| s + *x)
    }

    fn alpha() -> E {
        words([5, 7, 11])
    }

    /// Fold (clear final) at the atoms `which`: vf = the true V. Returns the verifier and prover claims.
    fn fold_claims(o: &Out, which: &[usize]) -> (LinClaim<E>, LinClaim<E>) {
        assert!(o.refused.is_none(), "arm accepts: {:?}", o.refused);
        let n = o.finals.len();
        let mut clear = vec![None; n];
        for &a in which {
            clear[a] = Some(o.v_true[a]);
        }
        let eps = o.eps;
        let cc = mp::closing_claims(LN, &[closing_of(o, n, &clear, alpha(), eps, o.sigma, vec![])]).expect("verifier claims");
        let mut pe = PortEdges::default();
        pe.clear = which.iter().map(|&a| (0u32, a, o.v_true[a], mp::fold_weight(alpha(), a))).collect();
        let pc = port_of(o, n, 0, 0, 0, eps, o.sigma + eps * phi(&port_of(o, n, 0, 0, 0, eps, E::zero())));
        let pl = layer_lin_claims_formb(&[pc], &pe, LN, &phi, &col).expect("prover claims");
        (cc.lin[0].1.clone(), pl[0].clone())
    }

    fn identity(who: &str, o: &Out, which: &[usize], cl: &LinClaim<E>, fr: &Frame) {
        let sc = scalar_part(cl, fr);
        let want = which.iter().fold(E::zero(), |s, &a| s + mp::fold_weight(alpha(), a) * o.kappas[a] * o.ms[a]);
        assert_eq!(n_scalar(cl), which.len(), "{who}: one scalar term per clear final");
        if cl.value != o.sg + sc || sc != want {
            panic!(
                "STOP 12 FINDING: {who} fold claim, atoms {which:?}: scalar part from the frame {sc:?}, expected w*kappa*m {want:?}, value minus block part {:?}",
                cl.value - o.sg
            );
        }
    }

    pub fn fold_all_and_each(o: &Out, pf: &Prod) {
        assert!(o.nz as usize == o.finals.len() && o.ms.iter().all(|m| !m.is_zero()), "nonzero m on every atom");
        let n = o.finals.len();
        let fr = pf.frame();
        let mut sets: Vec<Vec<usize>> = (0..n).map(|a| vec![a]).collect();
        if n > 1 {
            sets.push((0..n).collect());
        }
        for which in &sets {
            let (v, p) = fold_claims(o, which);
            identity("verifier", o, which, &v, &fr);
            identity("prover", o, which, &p, &fr);
            assert_eq!(v, p, "prover and verifier build the same claim, atoms {which:?}");
            // Control: the scalar term left out breaks the identity (m != 0).
            let mut cut = v.clone();
            cut.terms.retain(|t| t.offset < scal_group_cell(LN, 0));
            assert_ne!(cut.value, o.sg + scalar_part(&cut, &fr), "left-out scalar term must fail the identity");
        }
        // Control: a frame with a wrong m at group 0 fails the identity (the frame is read).
        let (v, _) = fold_claims(o, &[0]);
        assert_ne!(v.value, o.sg + scalar_part(&v, &pf.frame_wrong(0)), "wrong frame cell must fail");
    }

    pub fn fold_m0(o: &Out, pf: &Prod) {
        assert!(o.nz == 0 && o.ms.iter().all(|m| m.is_zero()), "m = 0 run");
        let n = o.finals.len();
        let fr = pf.frame();
        let all: Vec<usize> = (0..n).collect();
        let (v, p) = fold_claims(o, &all);
        identity("verifier", o, &all, &v, &fr);
        identity("prover", o, &all, &p, &fr);
        assert_eq!(v, p);
    }

    /// Edge: unit 0 (the arm) is the source of final a, bound into receiver unit 1. The edge term
    /// of both builders sits on the group cell of the source final and its scalar part from the
    /// frame is eps_P w / 2^k_P * kappa * m.
    pub fn edge_term(o: &Out, pf: &Prod) {
        assert!(o.refused.is_none(), "arm accepts: {:?}", o.refused);
        let n = o.finals.len();
        let fr = pf.frame();
        let (eps_p, w, sg_p) = (words([3, 9, 27]), words([2, 4, 8]), words([13, 17, 19]));
        let inv2k = E::from(1u64 << o.point.len()).inverse().unwrap();
        for a in 0..n {
            let src_c = closing_of(o, n, &vec![None; n], E::zero(), o.eps, o.sigma, vec![]);
            let rcv_c = closing_of(o, 1, &[None], E::zero(), eps_p, sg_p, vec![(0, a, w)]);
            let cc = mp::closing_claims(LN, &[src_c, rcv_c]).expect("verifier claims");
            let vcl = &cc.lin[1].1;
            let mut pe = PortEdges::default();
            pe.bound.push((0, a));
            pe.into.insert(1, vec![(0, a, w)]);
            let src_p = port_of(o, n, 0, 0, 0, o.eps, o.sigma + o.eps * phi(&port_of(o, n, 0, 0, 0, o.eps, E::zero())));
            let rcv_p = port_of(o, 1, 1, n as u32, o.point.len(), eps_p, sg_p + eps_p * phi(&port_of(o, 1, 1, n as u32, o.point.len(), eps_p, E::zero())));
            let pl = layer_lin_claims_formb(&[src_p, rcv_p], &pe, LN, &phi, &col).expect("prover claims");
            // sigma of the source, then of the receiver (the source has no residual claim for a)
            let pcl = &pl[1 + (0..n).filter(|&b| b != a).count()];
            assert_eq!(n_scalar(vcl), 1, "verifier: 1 edge term");
            assert_eq!(n_scalar(pcl), 1, "prover: 1 edge term");
            let want = eps_p * w * inv2k * o.kappas[a] * o.ms[a];
            for (who, cl) in [("verifier", vcl), ("prover", pcl)] {
                let sc = scalar_part(cl, &fr);
                if sc != want || cl.value != sg_p {
                    panic!("STOP 12 FINDING: {who} edge term, source final {a}: scalar part from the frame {sc:?}, expected eps*w/2^k*kappa*m {want:?}");
                }
            }
            assert_eq!(vcl, pcl, "prover and verifier build the same receiver claim, final {a}");
            // Control: a frame with a wrong m at the source group fails.
            assert_ne!(scalar_part(vcl, &pf.frame_wrong(a)), want, "wrong frame cell must fail");
            assert!(!o.ms[a].is_zero() || want.is_zero());
        }
    }
}

#[cfg(feature = "c2p_test_seed")]
macro_rules! scalar_tests {
    ($arm:ident, $run:ident) => {
        mod $arm {
            use super::*;
            fn guard() -> std::sync::MutexGuard<'static, ()> {
                crate::skel::attempt::test_serial()
            }
            #[test]
            fn msc1cl_scalar_fold() {
                let _g = guard();
                let pf = scalar_part::Prod::enter(false);
                scalar_part::fold_all_and_each(&$run(false, false), &pf);
            }
            #[test]
            fn msc1cl_scalar_edge() {
                let _g = guard();
                let pf = scalar_part::Prod::enter(false);
                scalar_part::edge_term(&$run(false, false), &pf);
            }
            #[test]
            fn msc1cl_scalar_m0() {
                let _g = guard();
                let pf = scalar_part::Prod::enter(true);
                scalar_part::fold_m0(&$run(true, false), &pf);
            }
        }
    };
}

#[cfg(feature = "c2p_test_seed")]
mod scalar_arms {
    use super::*;
    scalar_tests!(sc_mm, run_mm);
    scalar_tests!(sc_hadamard, run_hadamard);
    scalar_tests!(sc_batch, run_batch);
    scalar_tests!(sc_rowscale, run_rowscale);
    scalar_tests!(sc_rope, run_rope);
}

// ---- Stop 12 cycle 4 (ii): 1 claim with an edge term AND a fold term, on the frame that the
// production mask slot scatter wrote (msc_route::scatter_layer_guarded). Needs c2p_test_seed. ----
#[cfg(feature = "c2p_test_seed")]
mod edge_fold {
    use super::*;
    use crate::c2p_gpu::{MaskSlot, TestDeviceCells};
    use crate::skel::msc_route::{
        clear_layer, drop_all, drop_layer, layer_lin_claims_formb, register_layer_schedule, scatter_layer_guarded, LayerDims, PortClosing, PortEdges, PortPlace,
        PORT_UNITS_PER_LAYER, SLOT_WINDOW,
    };
    use zkml_reduction::fasr_next::msc::{eval_term, CellSource, LinClaim, LinTerm};
    use zkml_reduction::skel::mask_slot::{layer_space, scal_group_cell};

    const LN: u32 = 20;
    const LAYER: u32 = 7;
    const K: usize = 4;

    struct Win(Vec<u64>);
    impl CellSource for Win {
        fn cell(&self, _o: u32, idx: u64) -> B {
            B::from(self.0.get(idx as usize).copied().unwrap_or(0))
        }
    }

    fn col(_c: &PortClosing, _a: usize) -> Result<Vec<LinTerm<E>>, String> {
        Ok(vec![LinTerm { oracle: 2, offset: 0, log_size: 0, point: vec![], coef: E::one() }])
    }
    fn phi(c: &PortClosing) -> E {
        c.finals.iter().fold(E::zero(), |s, x| s + *x)
    }
    fn kappa(y: E) -> E {
        y * (E::one() - y)
    }
    fn split(cl: &LinClaim<E>, fr: &Win) -> (E, E) {
        let (mut b, mut s) = (E::zero(), E::zero());
        for t in &cl.terms {
            let v = eval_term(fr, t).expect("term evaluates");
            if t.offset >= scal_group_cell(LN, 0) {
                s += v
            } else {
                b += v
            }
        }
        (b, s)
    }

    /// `zero_m`: the control with m = 0 (frame scalar cells and values zero).
    fn run(zero_m: bool) -> (E, E, E, E, usize, usize) {
        let key: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(11).wrapping_add(5));
        let _ = crate::skel::attempt::wipe();
        crate::skel::attempt::new_attempt();
        crate::skel::attempt::set_test_seed(key);
        let host = vec![0u64; 1 << LN];
        let dev = TestDeviceCells::new(&host).expect("device cells");
        let cells = dev.ptr() as *mut u64;
        // the frame as the prover row builds it: sound.rs register_layer_schedule, all units
        crate::skel::msc_route::drop_all();
        // Order: test_serial, then the audit hold (a reset of another proof waits).
        let audit = crate::skel::mask_audit::audit_iso::hold();
        crate::skel::mask_audit::reset();
        drop_layer(LAYER);
        let degs = vec![2usize, 3, 4, 2];
        let dims = LayerDims { ns: 3, nm: 2, nd: 3, nf: 2 };
        let n_reg = register_layer_schedule(LAYER, dims).expect("register_layer_schedule");
        assert_eq!(n_reg, PORT_UNITS_PER_LAYER as usize, "all port units registered");
        // the production scatter, with the production data end (0: nothing below the slot)
        let n = unsafe { scatter_layer_guarded(LAYER, cells, LN, 0) }.expect("production scatter");
        assert_eq!(n, PORT_UNITS_PER_LAYER as usize, "units scattered");
        assert_eq!(crate::skel::msc_route::layer_home_scalars(LAYER), Some(417), "schedule nq 417");
        assert!(crate::skel::mask_audit::scalar_groups_written_total() >= 417, "MASK-AUDIT scalar_groups_written nonzero after the scatter");
        drop(audit);
        let mut win = unsafe { MaskSlot::borrowed(cells, SLOT_WINDOW) }.expect("window").read_for_test().expect("read");
        let round_nz = win.iter().filter(|&&w| w != 0).count();
        assert!(round_nz > 0, "the production scatter wrote the round cells");
        // m of the home scalars as the prover reads them (seed words), source q 0, receiver q 1
        let seed = crate::skel::attempt::seed().expect("seed");
        let mut buf = Vec::new();
        let mut m_s = crate::resident::reduce::home_scalar_from(seed, layer_space(LAYER), 0, &mut buf).expect("m src");
        let mut m_r = crate::resident::reduce::home_scalar_from(seed, layer_space(LAYER), 1, &mut buf).expect("m rcv");
        let scal_nz = (0..2u64).map(|q| (0..3).filter(|t| win[(scal_group_cell(LN, q) + t) as usize] != 0).count()).sum::<usize>();
        if zero_m {
            for q in 0..2u64 {
                for t in 0..4 {
                    win[(scal_group_cell(LN, q) + t) as usize] = 0;
                }
            }
            (m_s, m_r) = (E::zero(), E::zero());
        } else {
            assert!(!m_s.is_zero() && !m_r.is_zero(), "nonzero m");
        }
        let fr = Win(win);
        let mut rng = test_rng();
        let pt_s = rand_point(K, &mut rng);
        let pt_r = rand_point(K, &mut rng);
        let (eps_s, eps_r, w_e, alpha, vf, fin_s) = (words([3, 9, 27]), words([4, 6, 8]), words([2, 4, 8]), words([5, 7, 11]), words([21, 22, 23]), words([31, 32, 33]));
        let (kap_s, kap_r) = (kappa(pt_s[K - 1]), kappa(pt_r[K - 1]));
        let w_f = mp::fold_weight(alpha, 0);
        let inv2k = E::from(1u64 << K).inverse().unwrap();
        let f_r = vf + kap_r * m_r;
        let mk = |sigma_r: E| -> (LinClaim<E>, LinClaim<E>) {
            let src = mp::Closing {
                site: "hadamard", eps: eps_s, point: pt_s.clone(), v: E::zero(), sigma: words([40, 41, 42]), kappas: vec![kap_s], finals: vec![fin_s], layer: Some(LAYER),
                edges: vec![], bound: vec![true], edge_err: None, call: "", clear: vec![None], fold: E::zero(), degs: degs.clone(),
            };
            let rcv = mp::Closing {
                site: "hadamard", eps: eps_r, point: pt_r.clone(), v: E::zero(), sigma: sigma_r, kappas: vec![kap_r], finals: vec![f_r], layer: Some(LAYER),
                edges: vec![(0, 0, w_e)], bound: vec![false], edge_err: None, call: "", clear: vec![Some(vf)], fold: alpha, degs: degs.clone(),
            };
            let cc = mp::closing_claims(LN, &[src, rcv]).expect("verifier claims");
            let pc = |inst: u32, first_q: u32, fr_: usize, eps: E, pt: &Vec<E>, fin: E, sg: E| {
                let mut c = PortClosing { layer: LAYER, place: PortPlace { inst, first_round: fr_ as u64, first_q }, k: K, eps, point: pt.clone(), finals: vec![fin], v: E::zero(), degs: degs.clone() };
                c.v = sg + eps * phi(&c);
                c
            };
            let mut pe = PortEdges::default();
            pe.bound.push((0, 0));
            pe.into.insert(1, vec![(0, 0, w_e)]);
            pe.clear.push((1, 0, vf, w_f));
            let pl = layer_lin_claims_formb(&[pc(0, 0, 0, eps_s, &pt_s, fin_s, words([40, 41, 42])), pc(1, 1, K, eps_r, &pt_r, f_r, sigma_r)], &pe, LN, &phi, &col).expect("prover claims");
            (cc.lin[1].1.clone(), pl[1].clone())
        };
        // block part from the frame, then the honest sigma = block part + edge scalar part
        let (probe, _) = mk(E::zero());
        let (b_frame, _) = split(&probe, &fr);
        let edge_exp = eps_r * w_e * inv2k * kap_s * m_s;
        let (v, p) = mk(b_frame + edge_exp);
        assert_eq!(v, p, "prover and verifier build the same claim");
        let n_sc = v.terms.iter().filter(|t| t.offset >= scal_group_cell(LN, 0)).count();
        assert_eq!(n_sc, 2, "1 edge term and 1 fold term");
        let (b, s) = split(&v, &fr);
        // control: the scalar terms dropped fail (m != 0); with m = 0 the cut claim is equal
        let mut cut = v.clone();
        cut.terms.retain(|t| t.offset < scal_group_cell(LN, 0));
        let (cb, cs) = split(&cut, &fr);
        if zero_m {
            assert_eq!(cut.value, cb + cs, "m = 0: dropped scalar term changes nothing");
        } else {
            assert_ne!(cut.value, cb + cs, "dropped scalar term must fail");
        }
        unsafe { clear_layer(LAYER, cells, LN) }.expect("clear");
        drop_all();
        let _ = crate::skel::attempt::wipe();
        (v.value, b + s, s, edge_exp + w_f * kap_r * m_r, round_nz, scal_nz)
    }

    #[test]
    fn edge_fold_one_claim_m0() {
        let _g = crate::skel::attempt::test_serial();
        let (val, rhs, s, want, _, scal_nz) = run(true);
        assert!(s.is_zero() && want.is_zero(), "m = 0 has no scalar part");
        assert_eq!(val, rhs, "m = 0: value == block part + scalar part");
        let _ = scal_nz;
    }

    #[test]
    fn edge_fold_one_claim() {
        let _g = crate::skel::attempt::test_serial();
        let (val, rhs, s, want, round_nz, scal_nz) = run(false);
        if val != rhs || s != want {
            panic!(
                "STOP 12 FINDING edge_fold_one_claim: scalar part read from the production frame {s:?}, expected eps*w/2^k*kappa*m_src + w*kappa*m_rcv {want:?}; value {val:?}, block + frame scalar {rhs:?}; nonzero frame cells: round {round_nz}, scalar-group limbs of q 0..1 {scal_nz} of 6"
            );
        }
    }
}
