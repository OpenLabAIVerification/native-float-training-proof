//! The 5 MLP-half sites at statement version 4 (spec 11.3, 10.18 L6), built
//! by `skel::v4sites` and proved by this harness with a form B1 `mlp.h`
//! (the only version-4 form). Each run is composed.

use super::*;
use crate::cast_exact_ref::CastSpec;
use crate::fasr_next::field::gl3::Gl3;
use crate::skel::b1p::B1Layer;
use crate::fasr_next::mlph::MlpH;
use crate::skel::v4sites::{mlp_half_insts, site_witness, MlpHalfIn};

const NS: usize = 2;
const NM: usize = 3;
const NC_H: usize = 3;

fn half() -> MlpHalfIn {
    MlpHalfIn { n_ff: 4, x2: 21, normed: (22, 18), gate: (30, 33), out: (40, 21), x3: 21 }
}

/// Wide field values with integer image `m` at the site's wide frac.
fn wide(i: &CastInst, m: &[i128]) -> Vec<B> {
    use ark_ff::Field;
    let inv = B::from(2u64).pow([i.p.wide_frac as u64]).inverse().unwrap();
    m.iter().map(|&v| embed_i128(v) * inv).collect()
}

/// Honest integer images inside `T` of the site (a few edge values first).
fn honest_ints(i: &CastInst) -> Vec<i128> {
    let (n, f) = (1usize << i.n(), i.p.q.f);
    let t = if i.p.q.ty == TYPE_FP8 { 448i128 << f } else { 1i128 << 40 };
    let edge = [0, 1, -1, t / 3, -t / 5, if i.p.q.ty == TYPE_FP8 { t } else { 255 }];
    (0..n).map(|x| edge.get(x).copied().unwrap_or(((x as i128 * 7919) % 8191 - 4095) * (t / 4096).max(1))).collect()
}

/// 4 blocks of 8 cells, block maxima `400 2^f_b`, 2 equal maxima per block.
fn h_ints() -> Vec<i128> {
    let (fb, neg) = ([10u32, 12, 12, 11], [false, true, false, true]);
    let mut v = vec![0i128; 4 << NC_H];
    for (b, (&f, &n)) in fb.iter().zip(&neg).enumerate() {
        let m = 400i128 << f;
        let s = if n { -1 } else { 1 };
        let cells = [m, m, 7, -(m / 3), 3, 0, -5, (1i128 << (f - 8)) + 1];
        for (i, c) in cells.iter().enumerate() {
            v[(b << NC_H) + i] = if i < 2 { s * c } else { *c };
        }
    }
    v
}

/// The 5 sites and a form B1 mlp.h `mlp.h` of 2 blocks, with honest witnesses.
fn honest_layer() -> (LayerStmt, Vec<CastWitness>, B1Sim) {
    let sites = mlp_half_insts(4, NS, NM, &half()).expect("the 5 sites");
    let mut casts: Vec<CastInst> = Vec::new();
    let mut wits: Vec<CastWitness> = Vec::new();
    for c in &sites {
        // the gate carries the SiLU table at version 4 (11.2)
        let c = if c.p.kind == cast_kind::GATE {
            c.clone().with_silu(crate::fasr_next::cast_exact::SiluTab::new(crate::fasr_next::silu::silu_rank_table()))
        } else {
            c.clone()
        };
        wits.push(site_witness(&c, &wide(&c, &honest_ints(&c)), 4).expect("honest site"));
        casts.push(c);
    }
    // mlp.h in form B1 (11.3 (e), the only version-4 form): 4 blocks of 8.
    let b1 = B1Layer::build(CastSpec::OCP448, NC_H, &h_ints()).expect("honest B1");
    let (f_lo, f) = (b1.f_lo(), b1.f());
    let h = CastInst::mlp_h_v4(0, 5, 37, f_lo, f, MlpH::for_b1(37, NC_H as u32, f_lo, f).unwrap());
    let hw = CastWitness {
        w: h_ints().iter().map(|&x| embed_i128(x)).collect(),
        codes: b1.index_column().iter().map(|&i| i as usize).collect(),
        leg_codes: None,
    };
    // statement order of 11.3: x2, normed, gate, h, mlp_out, x3
    wits.insert(3, hw);
    casts.insert(3, h);
    set_b1_sim(Some(b1.sim()));
    (LayerStmt { version: 4, rt: range::RT, ..layer(casts) }, wits, b1.sim())
}

#[test]
fn the_5_mlp_half_sites_prove_and_verify_at_version_4_k2_and_k3() {
    let (st, w, sim) = honest_layer();
    assert_eq!(st.version, 4);
    assert!(st.casts.iter().filter(|c| c.mlph.is_none()).all(|c| !c.sat()));
    for k in [2, 3] {
        set_b1_sim(Some(sim.clone()));
        let r = if k == 2 { run_g::<E>(&st, &w, Cheat::default(), None) } else { run_g::<Gl3>(&st, &w, Cheat::default(), None) };
        println!("HONEST 5 MLP-half sites at version 4 (k = {k}): {r:?}");
        assert_eq!(r, Ok(()));
    }
}

#[test]
fn an_element_above_t_has_no_witness_and_a_forged_top_code_is_refused() {
    let sites = mlp_half_insts(4, NS, NM, &half()).unwrap();
    let g = &sites[2];
    let t = 448i128 << g.p.q.f;
    let mut m = honest_ints(g);
    m[7] = t + 1;
    assert_eq!(
        site_witness(g, &wide(g, &m), 4).unwrap_err(),
        "cast value above the non-saturable bound at mlp.gate"
    );
    // A prover that skips the scan and claims the top code at T + 1 is
    // refused by the verifier: no table row admits the element.
    let (st, mut w, _sim) = honest_layer();
    let mut forged = w[2].clone();
    forged.w[7] = embed_i128(t + 1);
    forged.codes[7] = 0x7E;
    w[2] = forged;
    let r = run_g::<E>(&st, &w, Cheat::default(), None);
    println!("FORGERY gate T + 1 with the top code (k = 2): {r:?}");
    assert_eq!(r, Err(Some(Site::RangeIdentity)));
}
