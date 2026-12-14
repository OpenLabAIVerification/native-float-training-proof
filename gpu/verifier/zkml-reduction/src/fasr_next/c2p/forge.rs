//! Forgery F-C2P-1 (spec v1.3.1 10.7, RT RED-1): the interpolation forgery.
//!
//! The prover commits honest rows, runs the reduction to a false reduced
//! claim, and sends `g_1 = Enc(h + delta)` with `(h + delta)~(r)` equal to the
//! false claim. It picks `delta = c Z_S`, with `Z_S` zero on the round-0 query
//! points it can predict: it squeezes them from a copy of the transcript right
//! after `alpha`, as the v1.3 order would draw them. In the shipped order the
//! root of `g_1` enters first, so the real points differ and `delta` shows.
//!
//! F-C2P-2: with a false data claim, set mask value `v_k` from a `gamma`
//! drawn on a transcript copy; T2 binds `v_k`, so the real `gamma` moves.

use super::*;

/// What the forger does after round 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Cont {
    /// Honest sum-checks on `h + delta`: the first tail sum is off.
    Honest,
    /// Shift each round so `s(0) + s(1)` matches the verifier's sum.
    Adaptive,
    /// All messages from the true tables, the reduction too.
    Truthful,
}

/// `s + off (1 - X)` at 0, 1, 2: moves `s(0) + s(1)` by `off`.
fn shift<E: ChallengeField>(s: [E; 3], off: E) -> [E; 3] {
    [s[0] + off, s[1], s[2] - off]
}

/// The malicious prover. `claims` may be false; `ood` must be 0.
pub(super) fn forge<E: ChallengeField, F: FsChain + Clone>(
    coms: &[&Committed],
    claims: &[Vec<Claim<E>>],
    p: &Params,
    tr: &mut F,
    cont: Cont,
) -> Opening<E> {
    let (full, zk_vals) = zk_prover_claims(coms, claims).expect("inputs");
    forge_full(coms, &full, zk_vals, p, tr, cont)
}

/// `sum_x <true value - claimed value> coef` over the full claim lists.
pub(super) fn batched_gap<E: ChallengeField>(coms: &[&Committed], full: &[Vec<Claim<E>>], coefs: &[Vec<E>]) -> E {
    let mut gap = E::zero();
    for ((c, cs), cv) in coms.iter().zip(full).zip(coefs) {
        for (cl, &g) in cs.iter().zip(cv) {
            let eq = eq_weights_serial(&cl.point);
            let off = cl.slot.offset as usize;
            let truth: E = eq.iter().enumerate().map(|(i, e)| *e * c.cell::<E>(off + i)).sum();
            gap += g * (truth - cl.value);
        }
    }
    gap
}

/// F-C2P-2: the full claim lists and mask values with `v_k` moved so that
/// the batched claim is true at the `gamma` of a transcript copy.
pub(super) fn mask_after_gamma<E: ChallengeField, F: FsChain + Clone>(
    coms: &[&Committed],
    claims: &[Vec<Claim<E>>],
    p: &Params,
    tr: &F,
    k: usize,
) -> (Vec<Vec<Claim<E>>>, Vec<E>) {
    let refs: Vec<CommitmentRef> = coms.iter().map(|c| c.public()).collect();
    let (mut full, mut zk_vals) = zk_prover_claims(coms, claims).expect("inputs");
    let x = refs.iter().position(|r| r.cfg.oracle == ORACLE_ZK_MASK).expect("an H1 opening");
    let (_, coefs, _, _) = preamble_t(&refs, &full, p, &mut tr.clone()).expect("inputs");
    let fix = batched_gap(coms, &full, &coefs) * coefs[x][k].inverse().expect("gamma power != 0");
    full[x][k].value += fix;
    zk_vals[k] += fix;
    (full, zk_vals)
}

/// [`forge`] on full claim lists (mask claims included) and mask values.
pub(super) fn forge_full<E: ChallengeField, F: FsChain + Clone>(
    coms: &[&Committed],
    full: &[Vec<Claim<E>>],
    zk_vals: Vec<E>,
    p: &Params,
    tr: &mut F,
    cont: Cont,
) -> Opening<E> {
    assert_eq!(p.ood(), 0);
    let refs: Vec<CommitmentRef> = coms.iter().map(|c| c.public()).collect();
    let claims = full;
    let (sched, coefs, target, _) = preamble_t(&refs, claims, p, tr).expect("inputs");
    let ell_max = sched.ell as usize;
    let layer = refs[0].cfg.layer;
    let seed = refs[0].cfg.salted.then_some(&coms[0].seed);
    let stretch: Vec<usize> = coms.iter().map(|c| ell_max - c.shape.ell() as usize).collect();

    // Reduction on the true tables, each round shifted by the running offset.
    let mut ft: Vec<Vec<E>> = Vec::new();
    let mut wt: Vec<Vec<E>> = Vec::new();
    for (x, c) in coms.iter().enumerate() {
        let (m, len) = (c.shape.m(), 1usize << c.shape.ell());
        let w = weight_table(c.shape, &claims[x], &coefs[x]);
        let mut f = vec![E::zero(); m * len];
        let mut wr = vec![E::zero(); m * len];
        for j in 0..m {
            for i in 0..len {
                f[j * len + i] = c.cell(j + m * i);
                wr[j * len + i] = w[j + m * i];
            }
        }
        ft.push(f);
        wt.push(wr);
    }
    let truth: E = ft.iter().zip(&wt).flat_map(|(f, w)| f.iter().zip(w).map(|(a, b)| *a * b)).sum();
    let mut off = if cont == Cont::Truthful { E::zero() } else { target - truth };
    let mut kappa: Vec<E> = vec![E::one(); coms.len()];
    let mut sc_reduce = Vec::with_capacity(ell_max);
    let mut r_red = Vec::with_capacity(ell_max);
    for b in 0..ell_max {
        let mut s = [E::zero(); 3];
        for x in 0..coms.len() {
            if b < stretch[x] {
                let tot: E = ft[x].iter().zip(&wt[x]).map(|(a, w)| *a * w).sum();
                s[0] += kappa[x] * tot;
                s[2] -= kappa[x] * tot;
            } else {
                let len = ft[x].len() / coms[x].shape.m();
                for j in 0..coms[x].shape.m() {
                    let rp = round_poly(&ft[x][j * len..(j + 1) * len], &wt[x][j * len..(j + 1) * len]);
                    for t in 0..3 {
                        s[t] += kappa[x] * rp[t];
                    }
                }
            }
        }
        let s = shift(s, off);
        tr.absorb(tags::RED_ROUND, &e_bytes(&s));
        let r = E::challenge(tr, tags::RED_CH);
        off *= E::one() - r;
        for x in 0..coms.len() {
            if b < stretch[x] {
                kappa[x] *= E::one() - r;
            } else {
                let m = coms[x].shape.m();
                let len = ft[x].len() / m;
                let mut nf = Vec::with_capacity(ft[x].len() / 2);
                let mut nw = Vec::with_capacity(ft[x].len() / 2);
                for j in 0..m {
                    let mut a = ft[x][j * len..(j + 1) * len].to_vec();
                    let mut w = wt[x][j * len..(j + 1) * len].to_vec();
                    fold_lowest(&mut a, r);
                    fold_lowest(&mut w, r);
                    nf.extend(a);
                    nw.extend(w);
                }
                ft[x] = nf;
                wt[x] = nw;
            }
        }
        sc_reduce.push(s);
        r_red.push(r);
    }
    // False row values: move row 0 of commitment 0 so V3 holds.
    let mut row_vals: Vec<E> = ft.iter().flatten().copied().collect();
    if off != E::zero() {
        let w00 = weight_rows(refs[0].shape, &claims[0], &coefs[0], &r_red[stretch[0]..])[0];
        row_vals[0] += off * (kappa[0] * w00).inverse().expect("w00 != 0");
    }
    tr.absorb(tags::ROW_VALS, &e_bytes(&row_vals));

    let alpha = E::challenge(tr, tags::ALPHA);
    let m_tot: usize = coms.iter().map(|c| c.shape.m()).sum();
    let ap = gamma_powers(alpha, m_tot);
    let mut h = vec![E::zero(); 1usize << ell_max];
    let mut sigma_claimed = E::zero();
    let mut k = 0usize;
    for (x, c) in coms.iter().enumerate() {
        let m = c.shape.m();
        for j in 0..m {
            for i in 0..1usize << c.shape.ell() {
                h[i << stretch[x]] += ap[k] * c.cell::<E>(j + m * i);
            }
            sigma_claimed += ap[k] * kappa[x] * row_vals[k];
            k += 1;
        }
    }
    let h_true = h.clone();
    let mut w_cur = eq_weights_serial(&r_red);

    // delta = c Z_S, zero on the predicted query points, delta~(r) = D.
    let n0 = 1u64 << sched.base_leaf_log;
    let mut guess = tr.clone();
    let pts = sorted_unique(
        &(0..sched.t0).map(|_| gl::point(sched.base_leaf_log, guess.index(tags::QUERY, n0))).collect::<Vec<_>>(),
    );
    assert!(pts.len() < h.len(), "Z_S must fit the message");
    let mut z = vec![E::one()];
    for &y in &pts {
        let mut nz = vec![E::zero(); z.len() + 1];
        for (i, &c) in z.iter().enumerate() {
            nz[i + 1] += c;
            nz[i] -= ef::<E>(y) * c;
        }
        z = nz;
    }
    z.resize(h.len(), E::zero());
    let dot = |t: &[E]| -> E { t.iter().zip(&w_cur).map(|(a, b)| *a * b).sum() };
    let d = sigma_claimed - dot(&h);
    let c = if cont == Cont::Truthful { E::zero() } else { d * dot(&z).inverse().expect("Z_S~(r) != 0") };
    for (hi, zi) in h.iter_mut().zip(&z) {
        *hi += c * zi;
    }

    // From here the shipped order of `open`, on h + delta.
    let mut tails: Vec<TailCommit<E>> = Vec::new();
    let mut tail_roots = Vec::new();
    let mut ood_ans = Vec::new();
    let mut final_msg = Vec::new();
    let n_tail = sched.tails.len();
    let mut next_oracle = |h: &[E], i: usize, tr: &mut F, tails: &mut Vec<TailCommit<E>>| {
        if i < n_tail {
            let tc = commit_tail(h, p.fold(), sched.tails[i].leaf_log, i as u32 + 1, layer, seed);
            tr.absorb(tags::ROOT, &tc.tree.root());
            tail_roots.push(tc.tree.root());
            tails.push(tc);
            ood_ans.push(Vec::new());
        } else {
            tr.absorb(tags::FINAL, &e_bytes(h));
            final_msg = h.to_vec();
        }
    };
    next_oracle(&h, 0, tr, &mut tails);
    let q0: Vec<u64> = (0..sched.t0).map(|_| tr.index(tags::QUERY, n0)).collect();
    let mut base_open = Vec::with_capacity(coms.len());
    for (x, c) in coms.iter().enumerate() {
        let idx = sorted_unique(&q0.iter().map(|q| q >> stretch[x]).collect::<Vec<_>>());
        base_open.push(
            idx.into_iter()
                .map(|q| LeafOpen { index: q, salt: c.salt(q), body: c.leaf_body(q), path: c.tree.path(q) })
                .collect(),
        );
    }
    // The verifier's sum after round 0 uses the honest columns, h^(y_q).
    let mut sigma_v = sigma_claimed;
    if n_tail > 0 {
        let g = E::challenge(tr, tags::COMB);
        let mut gp = g;
        for &q in &q0 {
            let y = ef::<E>(gl::point(sched.base_leaf_log, q));
            add_pow(&mut w_cur, y, gp, ell_max);
            sigma_v += gp * horner_e(&h_true, y);
            gp *= g;
        }
    }
    let mut off = sigma_v - dot_all(&h, &w_cur);
    if cont != Cont::Adaptive {
        off = E::zero();
    }
    let mut sc_tail = Vec::new();
    let mut tail_open = Vec::with_capacity(n_tail);
    for i in 0..n_tail {
        for _ in 0..p.fold() {
            let s = shift(round_poly(&h, &w_cur), off);
            tr.absorb(tags::SC_ROUND, &e_bytes(&s));
            let r = E::challenge(tr, tags::SC_CH);
            off *= E::one() - r;
            fold_lowest(&mut h, r);
            fold_lowest(&mut w_cur, r);
            sc_tail.push(s);
        }
        next_oracle(&h, i + 1, tr, &mut tails);
        let tc = &tails[i];
        let qs: Vec<u64> = (0..sched.t_tail).map(|_| tr.index(tags::QUERY, 1u64 << tc.leaf_log)).collect();
        tail_open.push(
            sorted_unique(&qs)
                .into_iter()
                .map(|q| LeafOpen {
                    index: q,
                    salt: tc.salts[q as usize],
                    body: tail_body(&tc.rows, q as usize),
                    path: tc.tree.path(q),
                })
                .collect::<Vec<_>>(),
        );
        if i + 1 < n_tail {
            let g = E::challenge(tr, tags::COMB);
            let mut gp = g;
            let nv = h.len().trailing_zeros() as usize;
            for &q in &qs {
                add_pow(&mut w_cur, ef(gl::point(tc.leaf_log, q)), gp, nv);
                gp *= g;
            }
        }
    }
    for _ in 0..sched.final_msg {
        let s = shift(round_poly(&h, &w_cur), off);
        tr.absorb(tags::SC_ROUND, &e_bytes(&s));
        let r = E::challenge(tr, tags::SC_CH);
        off *= E::one() - r;
        fold_lowest(&mut h, r);
        fold_lowest(&mut w_cur, r);
        sc_tail.push(s);
    }
    Opening { zk_vals, sc_reduce, row_vals, tail_roots, ood_ans, final_msg, sc_tail, base_open, tail_open }
}

fn dot_all<E: ChallengeField>(a: &[E], b: &[E]) -> E {
    a.iter().zip(b).map(|(x, y)| *x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::super::super::tests::{chain, three};
    use super::super::super::tests_h1::{seed_of, zk_three};
    use super::super::super::tests_h1k3e::zk_three_e;
    use super::super::{C2pError, CommitmentRef, Committed, ZK_MASK_CLAIMS, preamble_t, verify, zk_prover_claims};
    use super::{Cont, batched_gap, forge, forge_full, mask_after_gamma};
    use crate::fasr_next::field::gl3::Gl3 as E;
    use crate::fasr_next::fs::RecordingChain;
    use ark_ff::{One, Zero};

    /// F-C2P-1 on the 3-commitment case with a false main claim.
    fn run(false_claim: bool, cont: Cont) -> Result<(), C2pError> {
        let mut c = three();
        if false_claim {
            c.claims[0][0].value += E::one();
        }
        let refs: Vec<&Committed> = c.coms.iter().collect();
        let pf = forge(&refs, &c.claims, &c.p, &mut chain(), cont);
        c.check(&pf).map(|_| ())
    }

    /// Shipped order (WHIR): REJECT at `sc_tail` (honest continuation) and at
    /// `final_check` (adaptive continuation), per v1.3.1 10.7 (a).
    #[test]
    fn f_c2p_1_interpolation_forgery_is_refused_in_the_shipped_order() {
        let r = |s| Err(C2pError::Refused(s));
        assert_eq!(run(true, Cont::Honest), r("sc_tail"), "F-C2P-1 honest continuation");
        assert_eq!(run(true, Cont::Adaptive), r("final_check"), "F-C2P-1 adaptive continuation");
    }

    /// With a true claim the forger's delta is 0, so it is an honest prover:
    /// the refusals above come from the forgery, not from a forger bug.
    #[test]
    fn the_forger_with_a_true_claim_is_accepted() {
        assert_eq!(run(false, Cont::Honest), Ok(()));
        assert_eq!(run(false, Cont::Adaptive), Ok(()));
    }

    /// F-C2P-1 under H1 (pads, ZK mask, 4 commitments) with a false main claim.
    fn run_h1(false_claim: bool, cont: Cont) -> Result<(), C2pError> {
        let mut c = super::super::super::tests_h1::zk_three(&super::super::super::tests_h1::seed_of(50));
        if false_claim {
            c.claims[0][0].value += E::one();
        }
        let refs: Vec<&Committed> = c.coms.iter().collect();
        let pf = forge(&refs, &c.claims, &c.p, &mut chain(), cont);
        c.check(&pf).map(|_| ())
    }

    #[test]
    fn f_c2p_1_is_refused_under_h1k3e_and_the_true_claim_passes() {
        let run = |false_claim: bool, cont: Cont| {
            let mut c = zk_three_e(&seed_of(50));
            if false_claim {
                c.claims[0][0].value += E::one();
            }
            let refs: Vec<&Committed> = c.coms.iter().collect();
            let pf = forge(&refs, &c.claims, &c.p, &mut chain(), cont);
            c.check(&pf).map(|_| ())
        };
        let r = |s| Err(C2pError::Refused(s));
        assert_eq!(run(true, Cont::Honest), r("sc_tail"), "H1-K3E F-C2P-1 honest continuation");
        assert_eq!(run(true, Cont::Adaptive), r("final_check"), "H1-K3E F-C2P-1 adaptive continuation");
        assert_eq!(run(false, Cont::Honest), Ok(()));
        assert_eq!(run(false, Cont::Adaptive), Ok(()));
    }

    #[test]
    fn f_c2p_1_is_refused_under_h1_and_the_true_claim_passes() {
        let r = |s| Err(C2pError::Refused(s));
        assert_eq!(run_h1(true, Cont::Honest), r("sc_tail"), "H1 F-C2P-1 honest continuation");
        assert_eq!(run_h1(true, Cont::Adaptive), r("final_check"), "H1 F-C2P-1 adaptive continuation");
        assert_eq!(run_h1(false, Cont::Honest), Ok(()));
        assert_eq!(run_h1(false, Cont::Adaptive), Ok(()));
    }

    type Build = fn(&[u8; 32]) -> super::super::super::tests::Case;

    /// F-C2P-2, main claim 0 off by 1: (verdict, verifier event count).
    fn run_f2_on(build: Build, false_claim: bool, k: usize, cont: Cont) -> (Result<(), C2pError>, usize) {
        let mut c = build(&seed_of(51));
        if false_claim {
            c.claims[0][0].value += E::one();
        }
        let refs: Vec<&Committed> = c.coms.iter().collect();
        let (full, vals) = mask_after_gamma(&refs, &c.claims, &c.p, &chain(), k);
        let pf = forge_full(&refs, &full, vals, &c.p, &mut chain(), cont);
        let pubs: Vec<CommitmentRef> = c.coms.iter().map(|x| x.public()).collect();
        let mut rec = RecordingChain::new(chain());
        let r = verify(&pubs, &c.claims, &c.p, &pf, &mut rec);
        (r, rec.events.len())
    }

    /// If T2 dropped the mask claims, all 3 continuations would accept.
    #[test]
    fn f_c2p_2_a_mask_value_chosen_after_gamma_is_refused() {
        f_c2p_2_on(zk_three, "H1-K3");
    }

    /// The same at H1-K3E (E mask cells, 512 pads, mode 7).
    #[test]
    fn f_c2p_2_a_mask_value_chosen_after_gamma_is_refused_under_h1k3e() {
        f_c2p_2_on(zk_three_e, "H1-K3E");
    }

    fn f_c2p_2_on(build: Build, mode: &str) {
        let r = |s| Err(C2pError::Refused(s));
        for k in 0..ZK_MASK_CLAIMS {
            let got = [Cont::Truthful, Cont::Honest, Cont::Adaptive].map(|cont| run_f2_on(build, true, k, cont));
            println!("F_C2P_2 {mode} v_{k}: truthful {:?}, honest {:?}, adaptive {:?}", got[0], got[1], got[2]);
            assert_eq!(got[0], (r("sc_reduce"), 3), "v_{k} truthful: reduction round 0 after T1-T3");
            assert_eq!(got[1].0, r("sc_tail"), "v_{k} honest continuation");
            assert_eq!(got[2].0, r("final_check"), "v_{k} adaptive continuation");
            // The forger is competent: at its own gamma the claims batch true.
            let mut c = build(&seed_of(51));
            c.claims[0][0].value += E::one();
            let refs: Vec<&Committed> = c.coms.iter().collect();
            let pubs: Vec<CommitmentRef> = c.coms.iter().map(|x| x.public()).collect();
            let (honest, _) = zk_prover_claims(&refs, &c.claims).unwrap();
            let (full, vals) = mask_after_gamma(&refs, &c.claims, &c.p, &chain(), k);
            assert_ne!(vals[k], honest[3][k].value, "v_{k} moved");
            let (_, guess, _, _) = preamble_t(&pubs, &honest, &c.p, &mut chain()).unwrap();
            let (_, real, _, _) = preamble_t(&pubs, &full, &c.p, &mut chain()).unwrap();
            assert_eq!(batched_gap(&refs, &full, &guess), E::zero(), "v_{k} cancels the false claim at its gamma");
            assert_ne!(real, guess, "v_{k} is in T2, so gamma moves");
            assert_ne!(batched_gap(&refs, &full, &real), E::zero());
            // Honest twin: with a true claim the forger sends the honest proof.
            assert_eq!(run_f2_on(build, false, k, Cont::Truthful).0, Ok(()), "v_{k} true claim");
        }
    }
}
