//! Each public layer entry refuses a false final claim at GF(p^3), by site.

use super::b1v4::{Forged, honest};
use super::*;
use crate::fasr_next::field::gl3::Gl3;

#[derive(Clone, Copy, Debug)]
enum Entry {
    CastLayer,
    Layer,
    Hooked,
    Staged,
}
const ENTRIES: [Entry; 4] = [Entry::CastLayer, Entry::Layer, Entry::Hooked, Entry::Staged];

type Tamper = dyn Fn(&mut LayerProof<Gl3>, &mut Vec<CastClaim<Gl3>>);

struct Proved<'a> {
    f: &'a Forged,
    ph: Phase1,
    claims: Vec<CastClaim<Gl3>>,
    proof: LayerProof<Gl3>,
}

fn proved(f: &Forged) -> Proved<'_> {
    set_b1_sim(Some(f.sim.clone()));
    let (st, wits) = (&f.st, &f.w);
    let mut ph = phase1_c(st, wits, &[], None, &Cheat::default());
    let claims = claims_for::<Gl3>(st, wits);
    let mut pch = chain_for(Gl3::FIELD_ID, st.policy);
    absorb_p2(st, &ph, &mut pch);
    let mut nohook = |_: BodyEvent<'_, Gl3>, _: &mut dyn FsChain| {};
    let proof = prove_layer_hooked(
        st, &mut ph, wits, &[], None, &claims, &[], &[], Cheat::default(), &mut pch, &mut nohook,
    );
    Proved { f, ph, claims, proof }
}

fn run(p: &Proved, e: Entry, t: Option<&Tamper>) -> Result<(), Option<Site>> {
    set_b1_sim(Some(p.f.sim.clone()));
    let st = &p.f.st;
    let (mut proof, mut vclaims, mut oracle) = (p.proof.clone(), p.claims.clone(), p.ph.oracle.clone());
    if let Some(t) = t {
        t(&mut proof, &mut vclaims);
    }
    let mut vch = chain_for(Gl3::FIELD_ID, st.policy);
    absorb_p2(st, &p.ph, &mut vch);
    clear_reject();
    let out = match e {
        Entry::CastLayer => verify_cast_layer(st, &vclaims, &[], &proof, &mut vch, &mut oracle),
        Entry::Layer => verify_layer(st, &vclaims, &[], &[], &proof, &mut vch, &mut oracle),
        Entry::Hooked => {
            let mut h = |_: BodyEvent<'_, Gl3>, _: &mut dyn FsChain| Some(());
            verify_layer_hooked(st, &vclaims, &[], &[], &proof, &mut vch, &mut oracle, &mut h)
        }
        Entry::Staged => (|| {
            let mut v = LayerV::begin(st, &proof, &mut vch)?;
            for u in st.units() {
                match u {
                    Unit::Cast(i) => {
                        v.cast(i, &vclaims[i], &mut oracle)?;
                    }
                    _ => return None,
                }
            }
            v.finish(&mut oracle)
        })(),
    };
    match out {
        Some(_) => Ok(()),
        None => Err(last_reject()),
    }
}

fn layer() -> Forged {
    honest(&[10, 12, 12, 11], &[false, true, true, false])
}

#[test]
fn r16_honest_layer_is_accepted_at_every_public_layer_entry_at_gf_p3() {
    let f = layer();
    let pr = proved(&f);
    let mut n = 0;
    for e in ENTRIES {
        let r = run(&pr, e, None);
        println!("R16 HONEST {e:?} (k = 3): {r:?}");
        assert_eq!(r, Ok(()), "{e:?}");
        n += 1;
    }
    assert_eq!(n, 4);
}

#[test]
fn r16_false_final_claims_are_refused_at_every_public_layer_entry_at_gf_p3() {
    let f = layer();
    let pr = proved(&f);
    let one = Gl3::one();
    let tampers: Vec<(&str, Site, Box<Tamper>)> = vec![
        ("incoming claim y + 1", Site::CastFinal, Box::new(move |_, c| c[0].y += one)),
        ("body final 0 + 1", Site::CastFinal, Box::new(move |p, _| p.casts[0].finals[0] += one)),
        ("body last final + 1", Site::CastFinal, Box::new(move |p, _| *p.casts[0].finals.last_mut().unwrap() += one)),
        ("body round 0 coeff 0 + 1", Site::CastFinal, Box::new(move |p, _| p.casts[0].rounds[0][0] += one)),
        ("y slot value at zeta + 1", Site::YTabLeafP, Box::new(move |p, _| p.y_vals_zeta[0][0] += one)),
    ];
    let mut n = 0;
    for (name, site, t) in &tampers {
        for e in ENTRIES {
            let r = run(&pr, e, Some(&**t));
            println!("R16 FORGERY {name} at {e:?} (k = 3): {r:?}");
            assert_eq!(r, Err(Some(*site)), "{name} at {e:?}");
            n += 1;
        }
    }
    assert_eq!(n, tampers.len() * ENTRIES.len());
}
