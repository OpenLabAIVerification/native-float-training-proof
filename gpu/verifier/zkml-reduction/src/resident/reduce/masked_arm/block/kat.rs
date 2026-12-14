//! First honest ACCEPT: MREF KAT block v1 (DEV, d0 v2 text), read as text.
use super::super::E;
use super::*;
use crate::goldilocks::Goldilocks3;

fn kat_path() -> String {
    std::env::var("MV2_KAT_DIR")
        .expect("Set MV2_KAT_DIR to the reviewed MREF KAT fixture directory")
        + "/mref_kat_block_v1.txt"
}

fn e3(s: &str) -> E {
    let v: Vec<u64> = s.trim_matches(|c| c == '(' || c == ')').split(',').map(|h| u64::from_str_radix(h, 16).unwrap()).collect();
    assert_eq!(v.len(), 3);
    Goldilocks3::new(Goldilocks::from(v[0]), Goldilocks::from(v[1]), Goldilocks::from(v[2]))
}

fn field<'a>(line: &'a str, k: &str) -> &'a str {
    let pat = format!(" {}=", k);
    let i = line.find(&pat).unwrap_or_else(|| panic!("no field {} in {}", k, line)) + pat.len();
    let rest = &line[i..];
    let end = if rest.starts_with('[') { rest.find(']').unwrap() + 1 } else { rest.find(' ').unwrap_or(rest.len()) };
    &rest[..end]
}

struct Group {
    class: String,
    name: String,
    g: E,
    terms: Vec<Term>,
    w: Vec<E>,
}

fn load() -> (Vec<Group>, String) {
    let txt = std::fs::read_to_string(kat_path()).expect("KAT file must exist (R-295)");
    let mut gs: Vec<Group> = vec![];
    let mut count = String::new();
    for l in txt.lines() {
        match l.split(' ').next().unwrap() {
            "G" => gs.push(Group { class: field(l, "class").into(), name: field(l, "name").into(), g: e3(field(l, "g")), terms: vec![], w: vec![] }),
            "TERM" => {
                let g = gs.last_mut().unwrap();
                assert_eq!(field(l, "name"), g.name);
                let pt = field(l, "point").trim_matches(|c| c == '[' || c == ']');
                let p: Vec<E> = pt.split(';').map(e3).collect();
                g.terms.push((p, e3(field(l, "coef"))));
            }
            "W" => {
                let g = gs.last_mut().unwrap();
                assert_eq!(field(l, "i").parse::<usize>().unwrap(), g.w.len());
                g.w.push(e3(field(l, "w")));
            }
            "COUNT" => count = l.into(),
            _ => {}
        }
    }
    (gs, count)
}

fn dprime(class: &str) -> usize {
    if class == "d3" { 3 } else { 4 }
}

#[test]
fn block_kat_honest_accept() {
    let (gs, count) = load();
    let (mut nt, mut nw) = (0, 0);
    for g in &gs {
        let (ne, nc) = block_shape(dprime(&g.class)).unwrap();
        // my terms from g equal the KAT terms, in order
        assert_eq!(block_terms(g.g, ne), g.terms, "terms {} {}", g.class, g.name);
        // my direct weights equal the KAT weights
        assert_eq!(g.w.len(), nc);
        for i in 0..nc {
            assert_eq!(cell_weight(g.g, ne, i), g.w[i], "w {} {} {}", g.class, g.name, i);
        }
        // the KAT terms expand to the KAT weights
        assert_eq!(expand(&g.terms, nc), g.w);
        assert_eq!(check_block_terms(g.g, dprime(&g.class), &g.terms), Ok(nc));
        nt += g.terms.len();
        nw += g.w.len();
    }
    assert!(nt > 0 && nw > 0);
    assert_eq!(count.split(' ').filter(|x| x.starts_with("groups=")).next(), Some(&*format!("groups={}", gs.len())));
    assert!(count.contains(&format!("terms={}", nt)) && count.contains(&format!("weights={}", nw)), "{} vs {} {}", count, nt, nw);
}

#[test]
fn block_kat_mutants_die() {
    let (gs, _) = load();
    let mut killed = 0;
    for g in &gs {
        let d = dprime(&g.class);
        let mut t = g.terms.clone();
        t[0].1 += E::one();
        assert!(check_block_terms(g.g, d, &t).is_err());
        let mut t = g.terms.clone();
        t[0].0[0] += E::one();
        assert!(check_block_terms(g.g, d, &t).is_err());
        assert!(check_block_terms(g.g + E::one(), d, &g.terms).is_err());
        killed += 3;
    }
    assert_eq!(killed, 3 * gs.len());
    assert!(!gs.is_empty());
}

// expand (eq tables by doubling) against the first form; round_block_with against round_block.
#[cfg(test)]
mod equiv_tests {

    use super::super::E;
    use super::*;
    use crate::goldilocks::Goldilocks3;

    fn xs(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    fn base(v: u64) -> E {
        crate::goldilocks::lift(Goldilocks::from(v))
    }

    fn rnd(s: &mut u64) -> E {
        Goldilocks3::new(Goldilocks::from(xs(s)), Goldilocks::from(xs(s)), Goldilocks::from(xs(s)))
    }

    /// The first form of `expand`: every cell, every term, `eq_at`.
    fn old_expand(terms: &[Term], ncells: usize) -> Vec<E> {
        (0..ncells).map(|i| terms.iter().fold(E::zero(), |a, (p, c)| a + *c * eq_at(p, i))).collect()
    }

    /// The first form of `check_block_terms`: `cell_weight` per cell.
    fn old_check(g: E, dprime: usize, terms: &[Term]) -> Result<usize, &'static str> {
        let (ne, nc) = block_shape(dprime)?;
        if terms.iter().any(|(p, _)| p.len() != ne + 2) {
            return Err(NAME_BLOCK_EXPANSION);
        }
        let w = old_expand(terms, nc);
        for (i, wi) in w.iter().enumerate() {
            if *wi != cell_weight(g, ne, i) {
                return Err(NAME_BLOCK_EXPANSION);
            }
        }
        Ok(nc)
    }

    /// Random points and the exceptional ones: `1 + g^(2^i) = 0` for i = 0, 1, 2
    /// (g = -1; g = 2^48, g^2 = -1; g = 2^24, g^4 = -1), 0, 1, X.
    fn points() -> Vec<E> {
        let mut s = 0x2545_F491_4F6C_DD1Du64;
        let mut v: Vec<E> = (0..60).map(|_| rnd(&mut s)).collect();
        v.extend([E::zero(), E::one(), -E::one(), base(1 << 48), -base(1 << 48), base(1 << 24), -base(1 << 24), gen_x(), base(2)]);
        v
    }

    #[test]
    fn the_exceptional_points_are_there() {
        for i in 0..3 {
            let hit = points().iter().filter(|g| (E::one() + (0..i).fold(**g, |a, _| a * a)).is_zero()).count();
            assert!(hit >= 1, "level {i}");
        }
    }

    fn rnd_terms(s: &mut u64, n: usize, len: usize) -> Vec<Term> {
        (0..n).map(|_| ((0..len).map(|_| rnd(s)).collect(), rnd(s))).collect()
    }

    #[test]
    fn expand_equals_the_first_form_for_every_term_shape() {
        let mut s = 0xD1B5_4A32_D192_ED03u64;
        for ncells in [1usize, 2, 4, 16, 32, 64, 3, 5, 12, 20] {
            // points of log2(ncells) coordinates (eq table), shorter and longer (cell by cell), 0 terms
            let lg = ncells.trailing_zeros() as usize;
            for len in [lg, lg + 1, lg.saturating_sub(1), 0, 7] {
                for n in [0usize, 1, 3, 8] {
                    let terms = rnd_terms(&mut s, n, len);
                    assert_eq!(expand(&terms, ncells), old_expand(&terms, ncells), "ncells {ncells} len {len} n {n}");
                }
            }
        }
        // honest block terms
        for ne in [2usize, 3] {
            for g in points() {
                let t = block_terms(g, ne);
                assert_eq!(expand(&t, 1 << (ne + 2)), old_expand(&t, 1 << (ne + 2)));
            }
        }
        // a mixed list: a term of the right length and one of another
        let mut t = rnd_terms(&mut s, 3, 4);
        t.extend(rnd_terms(&mut s, 2, 5));
        assert_eq!(expand(&t, 16), old_expand(&t, 16));
        // control: the comparison fails for a changed term
        let t = rnd_terms(&mut s, 4, 4);
        let mut u = t.clone();
        u[1].1 += E::one();
        assert_ne!(expand(&u, 16), old_expand(&t, 16));
    }

    #[test]
    fn check_block_terms_has_the_verdict_of_the_first_form() {
        let (mut ok, mut err) = (0, 0);
        let mut s = 0x1234_5678_9ABC_DEF1u64;
        for dprime in 0..=9usize {
            for g in points() {
                let ne = block_shape(dprime).map(|x| x.0).unwrap_or(2);
                let honest = block_terms(g, ne);
                let mut cases: Vec<Vec<Term>> = vec![honest.clone()];
                let mut t = honest.clone();
                t[0].1 += E::one();
                cases.push(t);
                let mut t = honest.clone();
                t[0].0[0] += E::one();
                cases.push(t);
                let mut t = honest.clone();
                let last = t.len() - 1;
                t[last].0[ne + 1] += E::one();
                cases.push(t);
                cases.push(honest[1..].to_vec());
                let mut t = honest.clone();
                t.push(honest[0].clone());
                cases.push(t);
                if honest.len() > 1 {
                    let mut t = honest.clone();
                    t.swap(0, 1);
                    cases.push(t);
                }
                // terms in another order: the sum is the same
                let mut t = honest.clone();
                t.reverse();
                cases.push(t);
                let mut t = honest.clone();
                t[0].0.push(rnd(&mut s));
                cases.push(t);
                cases.push(rnd_terms(&mut s, honest.len(), ne + 2));
                cases.push(vec![]);
                for t in cases {
                    let want = old_check(g, dprime, &t);
                    assert_eq!(check_block_terms(g, dprime, &t), want, "d' {dprime} g {g:?}");
                    match want {
                        Ok(_) => ok += 1,
                        Err(_) => err += 1,
                    }
                }
                // the same terms at another g
                assert_eq!(check_block_terms(g + E::one(), dprime, &honest), old_check(g + E::one(), dprime, &honest));
            }
        }
        assert!(ok >= 100 && err >= 1000, "ok {ok} err {err}");
    }

    #[test]
    fn round_block_with_equals_round_block_over_a_sequence_of_rounds() {
        use crate::resident::reduce::masked_port::{round_block, round_block_with};
        let mut kc = None;
        let mut s = 0xA076_1D64_78BD_642Fu64;
        let mut n_ok = 0;
        for step in 0..400u64 {
            let g = if step % 7 == 0 { points()[(step as usize) % points().len()] } else { rnd(&mut s) };
            let d = (xs(&mut s) % 11) as usize; // 0, 1 and 8..=10 have no form
            let at = 16 * step;
            let want = round_block(g, d, at);
            assert_eq!(round_block_with(&mut kc, g, d, at), want, "step {step} d {d}");
            n_ok += usize::from(want.is_ok());
        }
        assert!(n_ok > 150 && n_ok < 400, "n_ok {n_ok}");
        assert!(kc.is_some(), "a degree 2 round made the constants");
    }
}
