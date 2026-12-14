//! The 55-site version-4 layer (1 `n1_wide`, 32 `q_roped`, 8 `k`, 8 `v`, then
//! `x2`, `normed`, `mlp.h` form B1, `gate`, `mlp_out`, `x3`) proved by this
//! harness and verified by `LayerV` on the composed layer. Cast half only:
//! no exp and no requant units. Cells are small (2^5 per site, 4 blocks of 8
//! at `mlp.h`) and synthetic; the B1 witness comes from `skel::b1p`. Needs
//! `RT = 24`: run on a box, release build.

use super::*;
use crate::cast_exact_ref::CastSpec;
use crate::fasr_next::field::{gl3::Gl3, lift_centred};
use crate::fasr_next::mlph::MlpH;
use crate::fasr_next::site::set_b1_term_off;
use crate::skel::b1p::B1Layer;
use crate::skel::v4sites::{site_inst, site_witness};

const NV: usize = 5;
const NC: usize = 3;
const H_AN: u32 = 37;
const NQ: usize = 32;
const NKV: usize = 8;

struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        set_b1_term_off(0);
    }
}

/// Wide field values with integer image `m` at the site's wide frac.
fn wide(i: &CastInst, m: &[i128]) -> Vec<B> {
    use ark_ff::Field;
    let inv = B::from(2u64).pow([i.p.wide_frac as u64]).inverse().unwrap();
    m.iter().map(|&v| embed_i128(v) * inv).collect()
}

/// Honest integer images inside `T` of the site (edge values first).
fn honest_ints(i: &CastInst) -> Vec<i128> {
    let (n, f) = (1usize << i.n(), i.p.q.f);
    let fp8 = i.p.q.ty == TYPE_FP8;
    let t = if fp8 { 448i128 << f } else { 1i128 << 40 };
    let edge = [0, 1, -1, t / 3, -t / 5, if fp8 { t } else { 255 }];
    (0..n).map(|x| edge.get(x).copied().unwrap_or(((x as i128 * 7919) % 8191 - 4095) * (t / 4096).max(1))).collect()
}

fn plain(kind: u8, instance: u16, f: u32, wide_frac: u32) -> (CastInst, CastWitness) {
    let c = site_inst(4, kind, instance, NV, f, wide_frac).expect("a version-4 site");
    // the gate carries the SiLU table at version 4 (11.2)
    let c = if kind == cast_kind::GATE {
        c.with_silu(crate::fasr_next::cast_exact::SiluTab::new(crate::fasr_next::silu::silu_rank_table()))
    } else {
        c
    };
    let w = site_witness(&c, &wide(&c, &honest_ints(&c)), 4).expect("honest site");
    (c, w)
}

/// 4 blocks of 8 cells, block maxima `400 2^f_b`, 2 equal maxima per block.
fn h_ints() -> Vec<i128> {
    let (fb, neg) = ([10u32, 12, 12, 11], [false, true, false, true]);
    let mut v = vec![0i128; 4 << NC];
    for (b, (&f, &n)) in fb.iter().zip(&neg).enumerate() {
        let m = 400i128 << f;
        let s = if n { -1 } else { 1 };
        let cells = [m, m, 7, -(m / 3), 3, 0, -5, (1i128 << (f - 8)) + 1];
        for (i, c) in cells.iter().enumerate() {
            v[(b << NC) + i] = if i < 2 { s * c } else { *c };
        }
    }
    v
}

/// The 55 sites with honest witnesses; the B1 layer is returned for tampers.
fn layer55() -> (LayerStmt, Vec<CastWitness>, B1Layer) {
    let mut sites: Vec<(CastInst, CastWitness)> = Vec::new();
    sites.push(plain(cast_kind::N1_WIDE, 0, 20, 22));
    for h in 0..NQ {
        sites.push(plain(cast_kind::Q_ROPED, h as u16, 20, 22));
    }
    for g in 0..NKV {
        sites.push(plain(cast_kind::K, g as u16, 20, 22));
    }
    for g in 0..NKV {
        sites.push(plain(cast_kind::V, g as u16, 20, 24));
    }
    sites.push(plain(cast_kind::X2, 0, 21, 21));
    sites.push(plain(cast_kind::NORMED, 0, 22, 22));
    let b1 = B1Layer::build(CastSpec::OCP448, NC, &h_ints()).expect("honest B1");
    let (f_lo, f) = (b1.f_lo(), b1.f());
    let h = CastInst::mlp_h_v4(0, NV as u32, H_AN, f_lo, f, MlpH::for_b1(H_AN, NC as u32, f_lo, f).unwrap());
    let hw = CastWitness {
        w: h_ints().iter().map(|&x| embed_i128(x)).collect(),
        codes: b1.index_column().iter().map(|&i| i as usize).collect(),
        leg_codes: None,
    };
    sites.push(plain(cast_kind::GATE, 0, 33, 30));
    sites.push((h, hw));
    sites.push(plain(cast_kind::MLP_OUT, 0, 21, 40));
    sites.push(plain(cast_kind::X3, 0, 21, 21));
    let (casts, wits): (Vec<_>, Vec<_>) = sites.into_iter().unzip();
    assert_eq!(casts.len(), 55);
    let st = LayerStmt { layer: 3, rt: range::RT, policy: 0, casts, reqs: Vec::new(), exp: None, c2p: false, version: 4 };
    assert_eq!(st.stmt_version(), 4);
    (st, wits, b1)
}

fn go<C: ChallengeField>(st: &LayerStmt, w: &[CastWitness], b1: &B1Layer) -> Result<(), Option<Site>> {
    set_b1_sim(Some(b1.sim()));
    run_full::<C>(st, w, &[], Cheat::default(), None).0
}

/// R-SC3: the B1 columns phase 1 copies as field cells (`OH`, the block
/// columns, the limbs) are zeroed: the temporaries when it returns, the kept
/// limbs when `Phase1` drops or is scrubbed.
#[test]
fn phase1_scrubs_its_b1_copies() {
    let (st, w, b1) = layer55();
    set_b1_sim(Some(b1.sim()));
    let (c0, d0) = crate::wipe::readback();
    let mut ph = phase1(&st, &w, &[]);
    let (c1, d1) = crate::wipe::readback();
    assert!(c1 > c0 && d1 == d0, "phase 1 temporaries: {} read-backs, {} dirty", c1 - c0, d1 - d0);
    assert!(ph.b1_limbs.iter().flatten().flatten().any(|&x| canon(x) != 0), "planted");
    ph.scrub();
    assert!(ph.b1_limbs.iter().flatten().flatten().all(|&x| canon(x) == 0), "b1_limbs read back nonzero");
    let (c2, d2) = crate::wipe::readback();
    assert!(c2 > c1 && d2 == d1, "scrub: {} read-backs, {} dirty", c2 - c1, d2 - d1);
    clear_b1_sim();
}

fn show(r: &Result<(), Option<Site>>) -> String {
    match r {
        Ok(()) => "ACCEPTED".into(),
        Err(s) => format!("REJECTED at {s:?}"),
    }
}

#[test]
fn the_55_site_version_4_layer_proves_and_verifies_with_layerv_k3() {
    let (st, w, b1) = layer55();
    assert!(st.casts.iter().filter(|c| c.b1.is_some()).count() == 1);
    for (k, r) in [(3, go::<Gl3>(&st, &w, &b1))] {
        println!("HONEST 55-site version-4 layer (k = {k}): {}", show(&r));
        assert_eq!(r, Ok(()));
    }
}

#[test]
fn the_55_site_layer_refuses_a_b1_column_and_a_plain_site_at_their_sites() {
    let _r = Reset;
    let (st, w, b1) = layer55();
    // Tamper 1: l0 + 1 in a block of the B1 columns (term T5 of the DS).
    let mut bad = b1.sim();
    bad.cols.l0[3] += 1;
    set_b1_sim(Some(bad.clone()));
    let r = run_full::<Gl3>(&st, &w, &[], Cheat::default(), None).0;
    println!("FORGERY 55 sites, B1 l0 + 1 at mlp.h (k = 3): {} (expected: CastFinal)", show(&r));
    assert_eq!(r, Err(Some(Site::CastFinal)));
    set_b1_term_off(5);
    let k = run_full::<Gl3>(&st, &w, &[], Cheat::default(), None).0;
    set_b1_term_off(0);
    println!("KILL 55 sites, B1 l0 + 1, term T5 off: {}", show(&k));
    assert_eq!(k, Ok(()));
    // Tamper 2: gate (statement order) element T + 1 claimed with the top code.
    let gi = st.casts.iter().position(|c| c.p.kind == cast_kind::GATE).unwrap();
    let t = 448i128 << st.casts[gi].p.q.f;
    let mut w2 = w.clone();
    w2[gi].w[7] = embed_i128(t + 1);
    w2[gi].codes[7] = 0x7E;
    set_b1_sim(Some(b1.sim()));
    let r = run_full::<Gl3>(&st, &w2, &[], Cheat::default(), None).0;
    println!("FORGERY 55 sites, gate T + 1 with the top code (k = 3): {} (expected: RangeIdentity)", show(&r));
    assert_eq!(r, Err(Some(Site::RangeIdentity)));
    let k = {
        let _off = mutate(Site::RangeIdentity);
        run_full::<Gl3>(&st, &w2, &[], Cheat::default(), None).0
    };
    println!("KILL 55 sites, gate T + 1, RangeIdentity off: {}", show(&k));
    assert_eq!(k, Ok(()));
    let _ = lift_centred;
}

/// The stacks cross the wire: the prover's writer, then the reader of
/// `skel::stack_wire`, then `LayerV` on what was read (GF(p^3) build only).
#[cfg(feature = "field_k3")]
#[test]
fn the_55_site_layer_verifies_after_the_wire_and_a_dropped_unstack_value_is_refused() {
    use crate::goldilocks::Ext;
    let _r = Reset;
    let (st, w, b1) = layer55();
    let trip = |edit: fn(&mut LayerProof<Ext>)| {
        move |p: &mut LayerProof<Ext>, _: &mut Vec<CastClaim<Ext>>, _: &mut LayerStmt| {
            edit(p);
            let mut bytes = Vec::new();
            crate::skel::put_layer_v4(&mut bytes, p);
            let mut r = zkml_verifier::wire::Reader::new(&bytes);
            *p = crate::skel::stack_wire::get_layer_v4(&mut r).expect("decode");
            assert_eq!(r.remaining(), 0);
        }
    };
    let run = |f: &dyn Fn(&mut LayerProof<Ext>, &mut Vec<CastClaim<Ext>>, &mut LayerStmt)| {
        set_b1_sim(Some(b1.sim()));
        run_full::<Ext>(&st, &w, &[], Cheat::default(), Some(f)).0
    };
    let r = run(&trip(|p| assert!(!p.stacks.is_empty())));
    println!("WIRE 55-site version-4 layer through put_layer_v4 and the reader: {}", show(&r));
    assert_eq!(r, Ok(()));
    let r = run(&trip(|p| {
        p.stacks[0].unstack.pop();
    }));
    println!("FORGERY 55 sites, dropped un-stack value on the wire: {} (expected: ProofShape)", show(&r));
    assert_eq!(r, Err(Some(Site::ProofShape)));
    let r = run(&trip(|p| {
        let u = &mut p.stacks[0].unstack[0];
        *u += <Ext as ark_ff::One>::one();
    }));
    println!("FORGERY 55 sites, un-stack value + 1 on the wire: {} (expected: FtUnstack)", show(&r));
    assert_eq!(r, Err(Some(Site::FtUnstack)));
}
