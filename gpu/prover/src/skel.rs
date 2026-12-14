//! Walking skeleton, prover half (`ZKML_SKEL`, `skel` feature). Glue only:
//! the witness comes from the port's tensors and D1's reference quantizer,
//! the messages from `fasr_next`'s harness prover, the commitments and
//! openings from the port's Ligero. See `zkml_reduction::skel`.

pub mod attempt;
pub mod mask_audit;
pub mod full;
pub mod msc_route;
pub mod v4;

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Mutex;

use zkml_reduction::cast_exact_ref::{quantize_ref, CastSpec};
use zkml_reduction::fasr_next::cast_exact::{verify_layer, zero_ext, CastClaim, CommitId, Pcs};
use zkml_reduction::fasr_next::field::lift_centred;
use zkml_reduction::fasr_next::fs::FsChain;
use zkml_reduction::fasr_next::harness::{
    self, CastWitness, Cheat, ExpBlockWit, ExpHeadWit, ExpWitness,
};
use zkml_reduction::fasr_next::requant::pow2;
use zkml_reduction::fasr_next::site;
use zkml_reduction::fp8::Fp8;
use zkml_reduction::skel::{self as sk, SiteProof};

use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use crate::hash_pcs::{LigeroPcs, LigeroProverState, MultilinearPcs, MultilinearPcsProve};
use crate::matmul::EvalClaim;
use crate::transcript::Transcript;

type B = zkml_reduction::goldilocks::Goldilocks;
type E = zkml_reduction::goldilocks::Ext;
type States = Rc<RefCell<HashMap<CommitId, LigeroProverState<B>>>>;

static SITES: Mutex<Vec<SiteProof>> = Mutex::new(Vec::new());

/// Every site proof made so far, in order (the binary appends them).
pub fn take_sites() -> Vec<SiteProof> {
    std::mem::take(&mut *SITES.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Hand the site proofs made so far to the in-process check, through the
/// wire codec (so the check also reads what the file will carry).
pub fn install_for_self_check(s_vars: usize, private: bool) {
    if sk::stages().full && sk::silu_swap_on() {
        install_v4_self_check(s_vars, private);
        return;
    }
    if sk::stages().full {
        let b = full::section_bytes().expect("skel full: the layer sections");
        let v = sk::full::decode_sections(&b[..b.len() - 16]).unwrap_or_else(|e| panic!("skel full section round trip: {e}"));
        sk::full::install_sections(v);
        return;
    }
    let b = sk::section_bytes(&SITES.lock().unwrap_or_else(|e| e.into_inner()));
    let sites = sk::decode_section(&b[..b.len() - 16]).expect("skel section round trip");
    sk::install_sites(sites);
}

/// Version 4: the in-process check reads container 8 through the file
/// route's verifier. The pins are the prover's own heads (`MR14`, `BR14`), so
/// this check does not bind the model: the auditor's out-of-process verify does.
fn install_v4_self_check(s_vars: usize, private: bool) {
    use zkml_reduction::skel::v4v::{pe_layout, Doors, V4Stmt, V4Verifier};
    use zkml_verifier::statement_v14::{RootKind, RootRecord};
    let b = full::section_bytes().expect("skel full: the layer sections");
    let sb14 = sk::sb13().expect("version 4: SB14 adopted");
    let (blk, n_g) = zkml_verifier::statement_v14::sb14_from_bytes_for(sb14, sk::stmt_version()).expect("SB14 round trip");
    let sv = zkml_verifier::statement_v13::StatementVersion {
        stmt_version: sk::stmt_version(),
        field_id: zkml_verifier::statement_v13::FIELD_GL3,
        sb13: Some(blk),
        n_g: Some(n_g),
    };
    let (mr, br, _) = crate::skel::v4::end::out_parts().expect("version 4: O_end ran");
    let hiding = crate::resident::model::sound::hiding_from_env();
    let shape = (1u32, 1u32 << s_vars, full::section_layers() as u32);
    let (m_lay, b_lay) = pe_layout(shape).expect("a registered proof-end layout");
    let mode = zkml_proto_mode(hiding);
    let rec = |kind, root, (log_n, log_m): (u32, u32)| RootRecord { kind, root, log_n, log_m, mode };
    let pins = zkml_verifier::expectation::V4Pins {
        mode,
        shape,
        model: rec(RootKind::Model, mr, m_lay),
        boundary: rec(RootKind::Boundary, br, b_lay),
    };
    let open = mode == 0;
    let st = V4Stmt {
        sv,
        design: Some(zkml_verifier::statement_v13::LayerDesign(zkml_verifier::statement_v14::DESIGN_V14)),
        shape,
        mode,
        hiding,
        token_ids: !private,
        model_root: open.then_some(mr),
        boundary_root: open.then_some(br),
        pins: Some(pins),
    };
    // Only a 1 x 4096 layer has the settled layouts of record; the smaller
    // shapes are test shapes (the verifier of record refuses them by name).
    let doors = if s_vars == 12 { Doors::Record } else { Doors::TestShapes };
    let mut v = V4Verifier::new(st, &b[..b.len() - 16], doors)
        .unwrap_or_else(|r| panic!("[V4] in-process check: {}", r.line()));
    sk::full::install_sections(v.take_entries());
    zkml_reduction::skel::v4port::set_in_process(true);
    zkml_reduction::skel::v4drv::install(v);
}

fn zkml_proto_mode(h: zkml_verifier::sound_inference::HidingPolicy) -> u8 {
    if h.weights() { 7 } else { 0 }
}

/// Append the skeleton section to a written `.zkp`; returns its bytes.
pub fn append_section(path: &str) -> std::io::Result<usize> {
    use std::io::Write;
    let b = if sk::stages().full {
        full::take_section_bytes().expect("skel full: the layer section")
    } else {
        sk::section_bytes(&take_sites())
    };
    let mut f = std::fs::OpenOptions::new().append(true).open(path)?;
    f.write_all(&b)?;
    Ok(b.len())
}

/// The fp8 value at frac `f` as an integer (`m 2^(k + f)`, signed).
pub(crate) fn port_val(q: Fp8, f: u32) -> Option<i64> {
    let (neg, m, k) = q.dyadic();
    let s = k + f as i32;
    if !(0..=62).contains(&s) {
        return None;
    }
    let v = (m as i64) << s;
    Some(if neg { -v } else { v })
}

/// Openings made with the port's `open_ext` on the port transcript, at the
/// exact points and in the exact order of the slice verifier.
struct ProveBridge<'a> {
    pcs: &'a LigeroPcs,
    t: &'a mut Transcript,
    states: States,
    opens: Vec<crate::hash_pcs::LigeroProofExt>,
    nv: Vec<(CommitId, usize)>,
}

impl Pcs<E> for ProveBridge<'_> {
    fn open(&mut self, id: CommitId, hiding: bool, point: &[E], value: E) -> bool {
        if hiding || !sk::same_arity(&mut self.nv, id, point.len()) {
            return false;
        }
        let st = self.states.borrow();
        let Some(ps) = st.get(&id) else {
            return false;
        };
        sk::absorb_open_frame(self.t, 0, id, point, value);
        let (v, pf) = self.pcs.open_ext(ps, point, self.t);
        self.opens.push(pf);
        v == value
    }
}

/// The quantizer of the statement's fp8 grid: OCP E4M3 rounds ties to even
/// (statement version 3), PIERRE480 ties away.
pub(crate) fn cast_spec(grid: u8) -> CastSpec {
    if grid == zkml_verifier::fasr_next::GRID_OCP448 { CastSpec::OCP448 } else { CastSpec::PIERRE }
}

/// D1's codes of a site's `w` on the statement grid, and the number of cells
/// whose table value differs from the port's fp8 value.
pub(crate) fn site_codes(
    inst: &zkml_reduction::fasr_next::cast_exact::CastInst,
    w: &[B],
    out: &[Fp8],
    mut note: impl FnMut(usize, usize, Fp8),
) -> (Vec<usize>, usize) {
    let (f, spec) = (inst.p.q.f, cast_spec(inst.p.q.grid));
    use rayon::prelude::*;
    let codes: Vec<usize> = w.par_iter().map(|&wx| quantize_ref(spec, lift_centred(wx), f) as usize).collect();
    let miss = |x: usize| Some(inst.table.rows[codes[x]].val) != port_val(out[x], f);
    let bad = (0..w.len()).into_par_iter().filter(|&x| miss(x)).count();
    for x in (0..w.len()).filter(|&x| miss(x)).take(4) {
        note(x, codes[x], out[x]);
    }
    (codes, bad)
}

#[cfg(test)]
mod tie_tests {
    use super::*;

    fn site(grid: u8, tie: u8, f: u32) -> zkml_reduction::fasr_next::cast_exact::CastInst {
        use zkml_reduction::fasr_next::cast_exact::CastInst;
        use zkml_verifier::fasr_next::CastParams;
        let mut q = sk::fp8_quantizer(f, true);
        (q.grid, q.tie) = (grid, tie);
        let p = CastParams {
            kind: zkml_verifier::fasr_next::cast_kind::N1_WIDE,
            instance: 0,
            q,
            wide_frac: f,
            w_mode: zkml_verifier::fasr_next::WMODE_COMMITTED,
            n_vars: 4,
        };
        CastInst::new(p).expect("a site")
    }

    #[test]
    fn an_exact_tie_follows_the_statement_grid() {
        // 1088 / 2^10 = 1.0625: halfway between 1.0 and 1.125 (exp field 7).
        let (f, w) = (10u32, [B::from(1088u64)]);
        let lo = Fp8 { sign: false, exp: 7, mantissa: 0 };
        let hi = Fp8 { sign: false, exp: 7, mantissa: 1 };
        let v3 = site(zkml_verifier::fasr_next::GRID_OCP448, zkml_verifier::fasr_next::TIE_EVEN, f);
        let v2 = site(zkml_verifier::fasr_next::GRID_PIERRE480, zkml_verifier::fasr_next::TIE_AWAY, f);
        // Version 3 (OCP448): the even mantissa; version 2: away from zero.
        assert_eq!(site_codes(&v3, &w, &[lo], |_, _, _| {}).1, 0);
        assert_eq!(site_codes(&v3, &w, &[hi], |_, _, _| {}).1, 1);
        assert_eq!(site_codes(&v2, &w, &[hi], |_, _, _| {}).1, 0);
        assert_eq!(site_codes(&v2, &w, &[lo], |_, _, _| {}).1, 1);
    }
}

/// Prove a cast plug point with the exact cast; returns the port's wide claim
/// (real values: the slice's integer `w~(rho_D)` times `2^-f`). `wide` holds
/// `w 2^-f` in the field, `out` its fp8 codes.
#[allow(clippy::too_many_arguments)]
pub fn prove_cast_site(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    kind: u8,
    instance: u16,
    wide: &DeviceResident<B>,
    out: &[Fp8],
    n_vars: usize,
    f: u32,
    out_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> EvalClaim<E> {
    sk::layer_profile_ok().unwrap_or_else(|e| panic!("{e}"));
    let st = sk::cast_stmt(kind, instance, n_vars, f)
        .unwrap_or_else(|| panic!("skel: no cast slice for kind {kind:#x} at n {n_vars}, f {f}"));
    let two_f = B::from(1u64 << f);
    let w: Vec<B> = p.download_base(wide).into_iter().map(|x| x * two_f).collect();
    assert_eq!(w.len(), 1usize << n_vars, "skel: wide shape");
    assert_eq!(out.len(), w.len(), "skel: fp8 shape");
    let (codes, bad) = site_codes(&st.casts[0], &w, out, |x, c, q| {
        eprintln!("[SKEL] code mismatch at {x}: ref code {c:#04x}, port {q:?}");
    });
    assert_eq!(bad, 0, "skel: D1 codes and the port's fp8 disagree at {bad} elements");
    let wit = CastWitness { w, codes, leg_codes: None };

    let states: States = Rc::new(RefCell::new(HashMap::new()));
    let hook: harness::CommitHook = {
        let (states, queries) = (states.clone(), pcs.queries);
        Rc::new(move |id, msg: &[B], nv: usize| {
            let nvt = nv + zero_ext(nv);
            let mut ev = msg.to_vec();
            ev.resize(1usize << nvt, B::from(0u64));
            let lp = LigeroPcs { queries };
            let (ps, c) = <LigeroPcs as MultilinearPcs<B>>::commit_with_pad(&lp, &ev, nvt, 0);
            assert!(!c.hide, "skel: open profile commits carry no pad");
            states.borrow_mut().insert(id, ps);
            c.root
        })
    };
    let seed = t.digest();
    let claim = CastClaim { r_out: out_claim.point.clone(), y: out_claim.value };
    harness::set_commit_hook(Some(hook));
    let mut ph = harness::phase1(&st, std::slice::from_ref(&wit), &[]);
    let mut ch = sk::site_chain(&seed, kind, instance);
    sk::absorb_p2(&st, &ph.roots, &mut ch);
    let proof = harness::prove_layer(
        &st,
        &mut ph,
        std::slice::from_ref(&wit),
        &[],
        std::slice::from_ref(&claim),
        &[],
        Cheat::default(),
        &mut ch,
    );
    harness::set_commit_hook(None);

    // The openings: run the slice verifier with a proving bridge.
    let ids: Vec<u32> = sk::p2_ids(&st).iter().map(|x| x.0).collect();
    let got: Vec<u32> = ph.roots.iter().map(|x| x.0).collect();
    assert_eq!(ids, got, "skel: phase-1 ids");
    let mut ch2 = sk::site_chain(&seed, kind, instance);
    sk::absorb_p2(&st, &ph.roots, &mut ch2);
    let mut br = ProveBridge { pcs, t, states, opens: Vec::new(), nv: Vec::new() };
    site::clear_reject();
    let out = verify_layer(&st, &[claim], &[], &[], &proof, &mut ch2, &mut br)
        .unwrap_or_else(|| panic!("skel: slice self-check refused at {:?}", site::last_reject()));
    assert_eq!(ch.digest(), ch2.digest(), "skel: prover and replay chains differ");
    let opens = br.opens;
    sk::absorb_chain_end(t, &ch2);
    let c = out.casts.into_iter().next().expect("one cast claim");
    eprintln!(
        "[SKEL] cast site kind {kind:#x} inst {instance}: n {n_vars}, f {f}, {} openings",
        opens.len()
    );
    SITES.lock().unwrap_or_else(|e| e.into_inner()).push(SiteProof {
        kind,
        instance,
        roots: ph.roots.clone(),
        proof,
        opens,
        denoms: Vec::new(),
    });
    EvalClaim { point: c.point, value: c.value * pow2::<E>(-(f as i64)) }
}

/// The skeleton's exp witness of one head from the port's tensors: D1's
/// reference on the unmasked integer scores, checked against the port's own
/// exp matrix and denominators. Returns the witness, `D_b` per block.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exp_witness(
    p: &mut GpuPipeline,
    ns: usize,
    nd: usize,
    cfg: &zkml_reduction::wide_exp::WideExpConfig,
    scaled: &DeviceResident<B>,
    mask: &[B],
    exp: &DeviceResident<B>,
    denom: &[u128],
) -> (ExpWitness, Vec<Vec<u64>>) {
    let scaled = p.download_base(scaled);
    let e_port = p.download_base(exp);
    exp_witness_from(ns, nd, cfg, &scaled, mask, &e_port, denom)
}

/// [`exp_witness`] on downloaded `scaled` and `exp` (host only, no pipeline).
pub(crate) fn exp_witness_from(
    ns: usize,
    nd: usize,
    cfg: &zkml_reduction::wide_exp::WideExpConfig,
    scaled: &[B],
    mask: &[B],
    e_port: &[B],
    denom: &[u128],
) -> (ExpWitness, Vec<Vec<u64>>) {
    use rayon::prelude::*;
    use zkml_reduction::cast_exact_ref::{exp as d1, to_field};
    let c = sk::exp_cfg(cfg);
    let tab = sk::tab_exp(c).expect("skel: TabExp of the port's exp config");
    let sh = d1::ExpShape::new(c, nd, tab.lb).expect("skel: exp shape");
    let s = 1usize << ns;
    let two_f = B::from(1u64 << cfg.frac_bits);
    assert_eq!((scaled.len(), mask.len()), (s * s, s * s), "skel: scaled and mask shapes");
    let score: Vec<i64> = scaled
        .par_iter()
        .zip(mask.par_iter())
        .map(|(&x, &m)| lift_centred((x - m) * two_f) as i64)
        .collect();
    let hw = d1::build_head(&sh, &tab, ns, &score)
        .unwrap_or_else(|e| panic!("skel: D1 exp witness refused: {e:?}"));
    // The port's exp matrix and row sums must be D1's (R-h chain).
    let bad: usize = hw
        .blocks
        .par_iter()
        .map(|w| {
            let (rows, cols) = (1usize << w.blk.nr, 1usize << w.blk.nc);
            (0..rows)
                .into_par_iter()
                .map(|r| {
                    let i = w.blk.row_lo + r;
                    let mut bad = (0..cols).filter(|&col| e_port[i * s + col] != B::from(w.e[w.blk.x(r, col)])).count();
                    if denom[i] != w.denom[r] as u128 {
                        bad += 1;
                    }
                    bad
                })
                .sum::<usize>()
        })
        .sum();
    assert_eq!(bad, 0, "skel: D1 exp or denominators disagree with the port at {bad} entries");
    let to_b = |m: i64| B::from(to_field(m as i128));
    let mut d: Vec<Vec<u64>> = Vec::with_capacity(hw.blocks.len());
    let ew = ExpWitness {
        heads: vec![ExpHeadWit {
            smax: hw.smax.par_iter().map(|&m| to_b(m)).collect(),
            blocks: hw
                .blocks
                .into_iter()
                .map(|w| {
                    d.push(w.denom);
                    ExpBlockWit {
                        a: w.lo.par_iter().map(|&i| B::from(tab.t[i as usize])).collect(),
                        bz: w.hi.par_iter().map(|&i| B::from((i == 0) as u64)).collect(),
                        lo: w.lo,
                        hi: w.hi,
                        att: w.att,
                    }
                })
                .collect(),
        }],
    };
    (ew, d)
}

/// An exp site between its `D_b` absorb and its proof.
pub struct ExpPrep {
    ew: ExpWitness,
    d: Vec<Vec<u64>>,
}

/// Build the exp witness of head `h` and bind its `D_b` in the port
/// transcript (before the port's requant uses them).
#[allow(clippy::too_many_arguments)]
pub fn prepare_exp_site(
    p: &mut GpuPipeline,
    h: usize,
    ns: usize,
    nd: usize,
    cfg: &zkml_reduction::wide_exp::WideExpConfig,
    scaled: &DeviceResident<B>,
    mask: &[B],
    exp: &DeviceResident<B>,
    denom: &[u128],
    t: &mut Transcript,
) -> ExpPrep {
    sk::layer_profile_ok().unwrap_or_else(|e| panic!("{e}"));
    let (ew, d) = exp_witness(p, ns, nd, cfg, scaled, mask, exp, denom);
    sk::absorb_exp_denoms(t, h, &d);
    ExpPrep { ew, d }
}

/// Prove the exp plug point of head `h` with the LogUp* exp; returns the
/// per-block score claims in the port's block-claim convention.
#[allow(clippy::too_many_arguments)]
pub fn prove_exp_site(
    pcs: &LigeroPcs,
    prep: ExpPrep,
    h: usize,
    ns: usize,
    nd: usize,
    cfg: &zkml_reduction::wide_exp::WideExpConfig,
    max_d: u64,
    exp_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> Vec<EvalClaim<E>> {
    let ExpPrep { ew, d } = prep;
    let st = sk::exp_stmt(ns, nd, cfg, max_d, d.clone()).expect("skel: exp slice statement");
    let states: States = Rc::new(RefCell::new(HashMap::new()));
    let hook: harness::CommitHook = {
        let (states, queries) = (states.clone(), pcs.queries);
        Rc::new(move |id, msg: &[B], nv: usize| {
            let nvt = nv + zero_ext(nv);
            let mut ev = msg.to_vec();
            ev.resize(1usize << nvt, B::from(0u64));
            let lp = LigeroPcs { queries };
            let (ps, c) = <LigeroPcs as MultilinearPcs<B>>::commit_with_pad(&lp, &ev, nvt, 0);
            assert!(!c.hide, "skel: open profile commits carry no pad");
            states.borrow_mut().insert(id, ps);
            c.root
        })
    };
    let seed = t.digest();
    let kind = sk::EXP_KIND;
    let claim = CastClaim { r_out: exp_claim.point.clone(), y: exp_claim.value };
    harness::set_commit_hook(Some(hook));
    let mut ph = harness::phase1_x(&st, &[], &[], Some(&ew));
    let mut ch = sk::site_chain(&seed, kind, h as u16);
    sk::absorb_p2(&st, &ph.roots, &mut ch);
    let proof = harness::prove_layer_x(
        &st,
        &mut ph,
        &[],
        &[],
        Some(&ew),
        &[],
        &[],
        std::slice::from_ref(&claim),
        Cheat::default(),
        &mut ch,
    );
    harness::set_commit_hook(None);
    let ids: Vec<u32> = sk::p2_ids(&st).iter().map(|x| x.0).collect();
    let got: Vec<u32> = ph.roots.iter().map(|x| x.0).collect();
    assert_eq!(ids, got, "skel: exp phase-1 ids");
    let mut ch2 = sk::site_chain(&seed, kind, h as u16);
    sk::absorb_p2(&st, &ph.roots, &mut ch2);
    let mut br = ProveBridge { pcs, t, states, opens: Vec::new(), nv: Vec::new() };
    site::clear_reject();
    let out = verify_layer(&st, &[], &[], &[claim], &proof, &mut ch2, &mut br)
        .unwrap_or_else(|| panic!("skel: exp slice self-check refused at {:?}", site::last_reject()));
    assert_eq!(ch.digest(), ch2.digest(), "skel: prover and replay chains differ");
    let opens = br.opens;
    sk::absorb_chain_end(t, &ch2);
    eprintln!(
        "[SKEL] exp site head {h}: ns {ns}, {} blocks, {} openings",
        out.scores.len(),
        opens.len()
    );
    SITES.lock().unwrap_or_else(|e| e.into_inner()).push(SiteProof {
        kind,
        instance: h as u16,
        roots: ph.roots.clone(),
        proof,
        opens,
        denoms: d,
    });
    out.scores
}

/// Prove the requant plug point of head `h` with form H; returns the claim
/// on the numerator (real values at `num_frac`). `num_int` are the integer
/// numerators at `num_frac`, `d_int` the row denominators.
#[allow(clippy::too_many_arguments)]
pub fn prove_req_site(
    pcs: &LigeroPcs,
    h: usize,
    num_int: &[i128],
    d_int: &[u128],
    out_frac: u32,
    num_frac: u32,
    ns: usize,
    nc: usize,
    order: u8,
    claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> EvalClaim<E> {
    sk::layer_profile_ok().unwrap_or_else(|e| panic!("{e}"));
    let d: Vec<u64> = d_int.iter().map(|&x| u64::try_from(x).expect("skel: D fits u64")).collect();
    let st = sk::req_stmt(out_frac, num_frac, ns, nc, order, d.clone())
        .expect("skel: requant slice statement");
    let up = out_frac.checked_sub(num_frac).expect("skel: out_frac >= num_frac");
    let z: Vec<i128> =
        num_int.iter().map(|&n| n.checked_shl(up).expect("skel: numerator scaling")).collect();
    let rw = harness::req_witness(&st.reqs[0], st.rt, &z, &d, &|_, z, dd| {
        harness::honest_sigma_m(z, dd)
    });
    let states: States = Rc::new(RefCell::new(HashMap::new()));
    let hook: harness::CommitHook = {
        let (states, queries) = (states.clone(), pcs.queries);
        Rc::new(move |id, msg: &[B], nv: usize| {
            let nvt = nv + zero_ext(nv);
            let mut ev = msg.to_vec();
            ev.resize(1usize << nvt, B::from(0u64));
            let lp = LigeroPcs { queries };
            let (ps, c) = <LigeroPcs as MultilinearPcs<B>>::commit_with_pad(&lp, &ev, nvt, 0);
            assert!(!c.hide, "skel: open profile commits carry no pad");
            states.borrow_mut().insert(id, ps);
            c.root
        })
    };
    let seed = t.digest();
    let kind = sk::REQ_KIND;
    let rc = CastClaim { r_out: claim.point.clone(), y: claim.value };
    harness::set_commit_hook(Some(hook));
    let mut ph = harness::phase1(&st, &[], std::slice::from_ref(&rw));
    let mut ch = sk::site_chain(&seed, kind, h as u16);
    sk::absorb_p2(&st, &ph.roots, &mut ch);
    let proof = harness::prove_layer(
        &st,
        &mut ph,
        &[],
        std::slice::from_ref(&rw),
        &[],
        std::slice::from_ref(&rc),
        Cheat::default(),
        &mut ch,
    );
    harness::set_commit_hook(None);
    let mut ch2 = sk::site_chain(&seed, kind, h as u16);
    sk::absorb_p2(&st, &ph.roots, &mut ch2);
    let mut br = ProveBridge { pcs, t, states, opens: Vec::new(), nv: Vec::new() };
    site::clear_reject();
    let out = verify_layer(&st, &[], &[rc], &[], &proof, &mut ch2, &mut br).unwrap_or_else(|| {
        panic!("skel: requant slice self-check refused at {:?}", site::last_reject())
    });
    assert_eq!(ch.digest(), ch2.digest(), "skel: prover and replay chains differ");
    let opens = br.opens;
    sk::absorb_chain_end(t, &ch2);
    let c = out.reqs.into_iter().next().expect("one requant claim");
    eprintln!("[SKEL] requant site head {h}: n {}, {} openings", ns + nc, opens.len());
    SITES.lock().unwrap_or_else(|e| e.into_inner()).push(SiteProof {
        kind,
        instance: h as u16,
        roots: ph.roots.clone(),
        proof,
        opens,
        denoms: Vec::new(),
    });
    EvalClaim { point: c.point, value: c.value * pow2::<E>(-(num_frac as i64)) }
}
