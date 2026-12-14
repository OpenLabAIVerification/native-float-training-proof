//! Composed cast and requant tests (fasr-arith 2, RT b5pre Y4): a virtual
//! or committed cast `w` and the virtual requant `z` are bound only through
//! the C6 and Q5 claims into their producers. Each claim goes through the
//! call-site consumer to its producer matmul at once, on the same chain
//! (`verify_layer_hooked`). A `w` or `z` tamper with the legs refit passes
//! the slice; the producer must refuse it.

use super::*;
use crate::fasr_next::field::{gl3::Gl3, interp_at};
use crate::fasr_next::site::suspend;
use crate::fasr_next::sumcheck::verify_rounds;
use crate::resident::reduce::{MatmulReduceProof, verify_matmul_reduce};
use crate::sumcheck_ext::SumcheckExtProof;
use crate::transcript::Transcript;
use ark_ff::Field;

/// The port field: GF(p^2) by default, GF(p^3) under field_k3.
type Ext = crate::goldilocks::Ext;

thread_local! {
    /// Planted fault (D-2 control): `port_prod` sends `a_final + 1`.
    static PLANT_PORT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The producer `W = X M`: `X` is `2^nr x 2^kv` (element `k + 2^kv i`), `M`
/// is `2^kv x 2^nc` (element `j + 2^nc k`), with the public scale already
/// in `M`. A claim point is `(col bits, row bits)`: the element order
/// `j + 2^nc i` of the cast and requant columns.
pub(in crate::fasr_next::harness) struct Prod<C> {
    nr: usize,
    nc: usize,
    kv: usize,
    x: Vec<C>,
    m: Vec<C>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::fasr_next::harness) enum Mm {
    /// Rounds from the true `X`, `M`.
    Honest,
    /// Each round shifted so its sum meets the running claim.
    Shift,
    /// `Shift`, and the `X` final fitted so the product check passes.
    ShiftFinal,
}

const MODES: [Mm; 3] = [Mm::Honest, Mm::Shift, Mm::ShiftFinal];

pub(in crate::fasr_next::harness) struct ProdProof<C> {
    rounds: Vec<Vec<C>>,
    a_final: C,
    b_final: C,
}

/// Integer `X`, `M` with entries in `[-lim, lim]`, and `X M`.
pub(in crate::fasr_next::harness) fn prod_ints(
    seed: u64,
    nr: usize,
    nc: usize,
    kv: usize,
    lim: i64,
) -> (Vec<i64>, Vec<i64>, Vec<i128>) {
    let draw = |o: u64, n: usize| -> Vec<i64> {
        (0..n as u64)
            .map(|i| {
                let v = seed
                    .wrapping_add(o + i)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .rotate_left(29);
                ((v ^ (v >> 31)) % (2 * lim as u64 + 1)) as i64 - lim
            })
            .collect()
    };
    let (x, m) = (draw(0, (1 << nr) << kv), draw(1 << 20, (1 << kv) << nc));
    let w = (0..1usize << (nr + nc))
        .map(|e| {
            let (i, j) = (e >> nc, e & ((1 << nc) - 1));
            (0..1usize << kv)
                .map(|k| x[k + (i << kv)] as i128 * m[j + (k << nc)] as i128)
                .sum()
        })
        .collect();
    (x, m, w)
}

pub(in crate::fasr_next::harness) fn prod_of<C: ChallengeField>(n: (usize, usize, usize), x: &[i64], m: &[i64], unit: C) -> Prod<C> {
    Prod {
        nr: n.0,
        nc: n.1,
        kv: n.2,
        x: x.iter().map(|&v| embed::<C>(v as i128)).collect(),
        m: m.iter().map(|&v| embed::<C>(v as i128) * unit).collect(),
    }
}

fn fold<C: ChallengeField>(p: &Prod<C>, pt: &[C]) -> (Vec<C>, Vec<C>) {
    let w = 1usize << p.kv;
    let (ej, ei) = (eq_table(&pt[..p.nc]), eq_table(&pt[p.nc..]));
    let mut a = vec![C::zero(); w];
    let mut b = vec![C::zero(); w];
    for k in 0..w {
        for (i, &e) in ei.iter().enumerate() {
            a[k] += e * p.x[k + (i << p.kv)];
        }
        for (j, &e) in ej.iter().enumerate() {
            b[k] += e * p.m[j + (k << p.nc)];
        }
    }
    (a, b)
}

/// The producer prover on the chain: `kv` degree-2 rounds.
pub(in crate::fasr_next::harness) fn prove_prod<C: ChallengeField, F: FsChain>(
    p: &Prod<C>,
    cl: &EvalClaim<C>,
    how: Mm,
    ch: &mut F,
) -> ProdProof<C> {
    let (a, b) = fold(p, &cl.point);
    let f = |v: &[C]| v[0] * v[1];
    let (rounds, pt, fin) = if how == Mm::Honest {
        prove_rounds(vec![a, b], 2, &f, ch)
    } else {
        prove_rounds_fit(vec![a, b], 2, &f, cl.value, ch)
    };
    let a_final = if how == Mm::ShiftFinal {
        let last = interp_at(rounds.last().unwrap(), *pt.last().unwrap()).unwrap();
        last * fin[1].inverse().unwrap()
    } else {
        fin[0]
    };
    ProdProof {
        rounds,
        a_final,
        b_final: fin[1],
    }
}

/// `X~`, `M~` at the operand points: the oracle PCS opening of the operands
/// (as every opening of this harness).
fn operands<C: ChallengeField>(
    p: &Prod<C>,
    cl: &EvalClaim<C>,
    kpt: &[C],
    a: C,
    b: C,
) -> Result<(), String> {
    let (r_j, r_i) = cl.point.split_at(p.nc);
    let pa: Vec<C> = kpt.iter().chain(r_i).copied().collect();
    let pb: Vec<C> = r_j.iter().chain(kpt).copied().collect();
    if mle(&p.x, &pa) != a {
        return Err("X claim (operand oracle)".into());
    }
    if mle(&p.m, &pb) != b {
        return Err("M claim (operand oracle)".into());
    }
    Ok(())
}

/// The producer verifier on the chain.
pub(in crate::fasr_next::harness) fn verify_prod<C: ChallengeField, F: FsChain>(
    p: &Prod<C>,
    cl: &EvalClaim<C>,
    pr: &ProdProof<C>,
    ch: &mut F,
) -> Result<(), String> {
    clear_reject();
    let Some((kpt, want)) = verify_rounds(cl.value, p.kv, 2, &pr.rounds, ch) else {
        // Honest rounds keep every later round consistent: round 0 refuses.
        return Err(format!("{:?} in the producer matmul rounds", last_reject()));
    };
    if want != pr.a_final * pr.b_final {
        return Err("producer matmul final product".into());
    }
    operands(p, cl, &kpt, pr.a_final, pr.b_final)
}

/// Today's `verify_matmul_reduce` on the same producer claim, on a side
/// transcript seeded with the chain digest, at the port field `Ext`.
fn port_prod(p: &Prod<Ext>, cl: &EvalClaim<Ext>, how: Mm, seed: &[u8; 32]) -> Result<(), String> {
    let new_t = || {
        let mut t = Transcript::new(b"fasr-d2-producer-mm");
        t.absorb_bytes(seed);
        t
    };
    let (mut pt, mut vt) = (new_t(), new_t());
    let (mut a, mut b) = fold(p, &cl.point);
    let half = Ext::from(2u64).inverse().unwrap();
    let mut expected = cl.value;
    let mut rounds = Vec::new();
    while a.len() > 1 {
        let h = a.len() / 2;
        let mut s = [Ext::from(0u64); 3];
        for y in 0..h {
            for (t, st) in s.iter_mut().enumerate() {
                let tt = Ext::from(t as u64);
                let av = a[2 * y] + tt * (a[2 * y + 1] - a[2 * y]);
                let bv = b[2 * y] + tt * (b[2 * y + 1] - b[2 * y]);
                *st += av * bv;
            }
        }
        if how != Mm::Honest {
            let d = (expected - s[0] - s[1]) * half;
            s.iter_mut().for_each(|v| *v += d);
        }
        crate::sumcheck_ext::absorb_ext(&mut pt, &s);
        let r = crate::goldilocks::challenge_goldilocks2(&mut pt);
        expected = crate::sumcheck_ext::interp3(&s, r);
        for t in [&mut a, &mut b] {
            *t = t
                .chunks_exact(2)
                .map(|q| q[0] + r * (q[1] - q[0]))
                .collect();
        }
        rounds.push(s);
    }
    let a_final = match how {
        Mm::ShiftFinal => expected * b[0].inverse().unwrap(),
        _ => a[0],
    };
    let r0 = rounds[0][0] + rounds[0][1] == cl.value;
    let mut mp = MatmulReduceProof {
        sumcheck: SumcheckExtProof {
            round_polys: rounds,
        },
        a_final,
        b_final: b[0],
        mu_t: None,
        masked: None,
    };
    if PLANT_PORT.with(|c| c.get()) {
        mp.a_final += Ext::from(1u64);
    }
    let Some((ca, cb)) = verify_matmul_reduce(p.nr, p.kv, p.nc, cl, &mut vt, &mp) else {
        let why = if r0 {
            "a later round or the final product"
        } else {
            "round 0 sum"
        };
        return Err(format!("verify_matmul_reduce None ({why})"));
    };
    if mle(&p.x, &ca.point) != ca.value {
        return Err("X claim (operand oracle)".into());
    }
    if mle(&p.m, &cb.point) != cb.value {
        return Err("M claim (operand oracle)".into());
    }
    Ok(())
}

/// A selector producer of `v` (`n` variables, `nr` row bits): `X` is `v`
/// as a `2^nr x 2^nc` matrix, `M` the identity times `unit`.
pub(in crate::fasr_next::harness) fn selector<C: ChallengeField>(n: usize, nr: usize, v: &[B], unit: C) -> Prod<C> {
    let nc = n - nr;
    let mut m = vec![C::zero(); 1 << (2 * nc)];
    for j in 0..1usize << nc {
        m[j + (j << nc)] = unit;
    }
    Prod {
        nr,
        nc,
        kv: nc,
        x: v.iter().map(|&b| C::from_base(b)).collect(),
        m,
    }
}

/// One producer per cast (C6, scale `2^(f - wide_frac)`) and per requant
/// head (Q5, `num = z 2^(num_frac - out_frac)`), from the witness.
pub(in crate::fasr_next::harness) struct Binders<C> {
    casts: Vec<(Prod<C>, C)>,
    reqs: Vec<Prod<C>>,
}

impl<C: ChallengeField> Binders<C> {
    pub(in crate::fasr_next::harness) fn of_witness(st: &LayerStmt, wits: &[CastWitness], rws: &[ReqWitness]) -> Self {
        let casts = st
            .casts
            .iter()
            .zip(wits)
            .map(|(c, w)| {
                let sc = pow2::<C>(c.p.q.f as i64 - c.p.wide_frac as i64);
                (selector(c.n(), c.n() / 2, &w.w, sc), sc)
            })
            .collect();
        let reqs = st
            .reqs
            .iter()
            .zip(rws)
            .map(|(ri, rw)| {
                let unit = pow2::<C>(ri.p.num_frac as i64 - ri.p.out_frac as i64);
                selector(ri.n(), ri.row_vars as usize, &rw.cols[5], unit)
            })
            .collect();
        Binders { casts, reqs }
    }
    /// The producer and the consumed claim of an emitted claim.
    pub(in crate::fasr_next::harness) fn pick(&self, ev: &BodyEvent<'_, C>) -> Option<(&Prod<C>, EvalClaim<C>)> {
        match *ev {
            BodyEvent::Cast(i, c) => self.casts.get(i).map(|(p, sc)| {
                let v = EvalClaim {
                    point: c.point.clone(),
                    value: c.value * *sc,
                };
                (p, v)
            }),
            BodyEvent::Req(h, c) => self.reqs.get(h).map(|p| (p, c.clone())),
            BodyEvent::ExpBlock(..) => None,
        }
    }
}

/// The verdict of one composed run.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Verdict {
    Accept,
    Slice(Option<Site>),
    /// Unit (`"cast i"` or `"req h"`), D2-chain reason, port reason.
    Producer(String, String, String),
}

type PortFn<'a, C> = &'a dyn Fn(&Prod<C>, &EvalClaim<C>, Mm, &[u8; 32]) -> Result<(), String>;

/// The port cross-check; none in a `field_k3` build (the port is GF(p^3)).
fn port_k2() -> Option<PortFn<'static, E>> {
    #[cfg(not(feature = "field_k3"))]
    return Some(&port_prod);
    #[cfg(feature = "field_k3")]
    None
}

/// Prover half of [`run_comp`], so `Mm::Honest` and its `kill_binder` share 1 proof.
struct CompProved<'a, C: ChallengeField> {
    st: &'a LayerStmt,
    cprod: &'a [Option<(Prod<C>, C)>],
    rprod: &'a [Prod<C>],
    how: Mm,
    ph: Phase1,
    claims: Vec<CastClaim<C>>,
    rclaims: Vec<CastClaim<C>>,
    proofs: Vec<ProdProof<C>>,
    proof: LayerProof<C>,
    p_digest: [u8; 32],
    mark: (usize, usize),
}

fn run_comp_prove<'a, C: ChallengeField>(
    st: &'a LayerStmt,
    wits: &[CastWitness],
    rws: &[ReqWitness],
    cprod: &'a [Option<(Prod<C>, C)>],
    rprod: &'a [Prod<C>],
    how: Mm,
) -> CompProved<'a, C> {
    let mut ph = phase1(st, wits, rws);
    let claims = claims_for::<C>(st, wits);
    let rclaims = req_claims_for::<C>(st, rws);
    let consume = |ev: &BodyEvent<'_, C>| -> Option<(String, &Prod<C>, EvalClaim<C>)> {
        match *ev {
            BodyEvent::Cast(i, c) => cprod[i].as_ref().map(|(p, sc)| {
                let v = EvalClaim {
                    point: c.point.clone(),
                    value: c.value * *sc,
                };
                (format!("cast {i}"), p, v)
            }),
            BodyEvent::Req(h, c) => Some((format!("req {h}"), &rprod[h], c.clone())),
            BodyEvent::ExpBlock(..) => None,
        }
    };
    let mut pch = chain_for(C::FIELD_ID, st.policy);
    absorb_p2(st, &ph, &mut pch);
    let mut proofs = Vec::new();
    let mut phook = |ev: BodyEvent<'_, C>, ch: &mut dyn FsChain| {
        if let Some((_, p, cl)) = consume(&ev) {
            let mut ch = ch;
            proofs.push(prove_prod(p, &cl, how, &mut ch));
        }
    };
    let proof = prove_layer_hooked(
        st,
        &mut ph,
        wits,
        rws,
        None,
        &claims,
        &rclaims,
        &[],
        Cheat::default(),
        &mut pch,
        &mut phook,
    );
    let (p_digest, mark) = (pch.digest(), (ph.oracle.log.len(), ph.oracle.claims.len()));
    CompProved {
        st,
        cprod,
        rprod,
        how,
        ph,
        claims,
        rclaims,
        proofs,
        proof,
        p_digest,
        mark,
    }
}

impl<C: ChallengeField> CompProved<'_, C> {
    fn verify(&mut self, kill_binder: bool, port: Option<PortFn<'_, C>>) -> Verdict {
        let CompProved {
            st,
            cprod,
            rprod,
            how,
            ph,
            claims,
            rclaims,
            proofs,
            proof,
            p_digest,
            mark,
        } = self;
        let (st, cprod, rprod, how) = (*st, *cprod, *rprod, *how);
        ph.oracle.log.truncate(mark.0);
        ph.oracle.claims.truncate(mark.1);
        let consume = |ev: &BodyEvent<'_, C>| -> Option<(String, &Prod<C>, EvalClaim<C>)> {
            match *ev {
                BodyEvent::Cast(i, c) => cprod[i].as_ref().map(|(p, sc)| {
                    let v = EvalClaim {
                        point: c.point.clone(),
                        value: c.value * *sc,
                    };
                    (format!("cast {i}"), p, v)
                }),
                BodyEvent::Req(h, c) => Some((format!("req {h}"), &rprod[h], c.clone())),
                BodyEvent::ExpBlock(..) => None,
            }
        };
        let mut vch = chain_for(C::FIELD_ID, st.policy);
        absorb_p2(st, ph, &mut vch);
        let (mut k, mut perr) = (0usize, None);
        let mut vhook = |ev: BodyEvent<'_, C>, ch: &mut dyn FsChain| -> Option<()> {
            let Some((unit, p, cl)) = consume(&ev) else {
                return Some(());
            };
            let _keep = suspend();
            let _off = kill_binder.then(|| mutate(Site::ScRoundSum));
            let pv = match (port, kill_binder) {
                (Some(f), false) => f(p, &cl, how, &ch.digest()),
                _ => Ok(()),
            };
            let mut ch = ch;
            let d2 = verify_prod(p, &cl, &proofs[k], &mut ch);
            k += 1;
            if d2.is_ok() && pv.is_ok() {
                return Some(());
            }
            let why = |r: Result<(), String>| r.err().unwrap_or_else(|| "ACCEPT".into());
            let pw = if port.is_some() {
                why(pv)
            } else {
                "not run in this arm".into()
            };
            perr = Some(Verdict::Producer(unit, why(d2), pw));
            None
        };
        clear_reject();
        let r = verify_layer_hooked(
            st,
            claims,
            rclaims,
            &[],
            proof,
            &mut vch,
            &mut ph.oracle,
            &mut vhook,
        );
        match (r, perr) {
            (Some(_), _) => {
                assert_eq!(*p_digest, vch.digest(), "layer transcripts agree");
                Verdict::Accept
            }
            (None, Some(v)) => v,
            (None, None) => Verdict::Slice(last_reject()),
        }
    }
}

/// Prove and verify the layer with each emitted claim's producer in place.
/// `cast_scale[i]` is the C6 consumer's public scale of cast `i`.
#[allow(clippy::too_many_arguments)]
fn run_comp<C: ChallengeField>(
    st: &LayerStmt,
    wits: &[CastWitness],
    rws: &[ReqWitness],
    cprod: &[Option<(Prod<C>, C)>],
    rprod: &[Prod<C>],
    how: Mm,
    kill_binder: bool,
    port: Option<PortFn<'_, C>>,
) -> Verdict {
    run_comp_prove(st, wits, rws, cprod, rprod, how).verify(kill_binder, port)
}

/// The expected producer refusals, per mode.
fn want_prod(unit: &str, how: Mm, port_on: bool) -> Verdict {
    let (d2, port) = match how {
        Mm::Honest => (
            "Some(ScRoundSum) in the producer matmul rounds",
            "verify_matmul_reduce None (round 0 sum)",
        ),
        Mm::Shift => (
            "producer matmul final product",
            "verify_matmul_reduce None (a later round or the final product)",
        ),
        Mm::ShiftFinal => ("X claim (operand oracle)", "X claim (operand oracle)"),
    };
    let port = if port_on { port } else { "not run in this arm" };
    Verdict::Producer(unit.into(), d2.into(), port.into())
}

fn line(v: &Verdict) -> String {
    match v {
        Verdict::Accept => "full layer ACCEPT".into(),
        Verdict::Slice(s) => format!("slice REJECT {s:?}"),
        Verdict::Producer(u, d2, port) => {
            format!("slice ACCEPT; producer of {u}: D2 chain REJECT {d2}; today's verifier: {port}")
        }
    }
}

/// One cast and one requant head, each with its producer; `w` and `z`
/// from integer products. Returns the forgery lines that failed (only unit
/// `only` when given: 0 the honest runs, 1 and 2 the cast tampers, 3 the requant one).
fn cast_req_classes<C: ChallengeField>(k: usize, port: Option<PortFn<'_, C>>, only: Option<usize>) -> Vec<String> {
    cast_req_at::<C>(k, port, rt_t(), req4(), only)
}

/// The units of `cast_req_at`: the honest runs and its 3 tampers.
const CAST_REQ_UNITS: usize = 4;

/// The production widths: `RT = 24`, `qb = 31`, `dmb = 32` (spec 1.5.5, 1.7.1).
fn req4_prod() -> ReqInst {
    let mut ri = req4();
    ri.p.qb = 31;
    ri.p.dmb = 32;
    ri.d = vec![6, 7, 1, 1 << 32];
    ri
}

/// The cast and requant classes at production `RT`, `qb`, `dmb` at the port
/// field (with the port cross-check); the box runs it inside the EXPC test.
pub(in crate::fasr_next::harness) fn full_scale_cast_req() -> Vec<String> {
    let port: PortFn<'_, Ext> = &port_prod;
    cast_req_at::<Ext>(Ext::DEGREE, Some(port), crate::fasr_next::range::RT, req4_prod(), None)
}

fn cast_req_at<C: ChallengeField>(
    k: usize,
    port: Option<PortFn<'_, C>>,
    rt: u32,
    ri: ReqInst,
    only: Option<usize>,
) -> Vec<String> {
    let want = |u: usize| only.map_or(true, |o| o == u);
    let mut fails = Vec::new();
    let port_on = port.is_some();
    // Cast 0: virtual (mlp.h, non-saturable); cast 1: committed (n1_wide).
    let casts = vec![nonsat22(), sat22()];
    let mut st = layer_r(casts.clone(), vec![ri.clone()], 0);
    st.rt = rt;
    let rwit = |ri: &ReqInst, z: &[i128], _: &[(usize, u64, u64)]| {
        req_witness(ri, rt, z, &ri.d, &|_, z, d| honest_sigma_m(z, d))
    };
    println!(
        "COMPOSED layer: RT = {rt}, qb = {}, dmb = {}",
        ri.p.qb, ri.p.dmb
    );
    let dims = (2usize, 2usize, 2usize);
    let mut cw: Vec<Vec<i128>> = Vec::new();
    let mut cprod: Vec<Option<(Prod<C>, C)>> = Vec::new();
    for (i, c) in casts.iter().enumerate() {
        let (x, m, w) = prod_ints(31 + i as u64, dims.0, dims.1, dims.2, 1 << 9);
        // C6 consumer: w~ times 2^(f - wide_frac); the producer carries it.
        let sc = pow2::<C>(c.p.q.f as i64 - c.p.wide_frac as i64);
        cprod.push(Some((prod_of(dims, &x, &m, sc), sc)));
        cw.push(w);
    }
    let (x, m, z) = prod_ints(77, dims.0, dims.1, dims.2, 30);
    // Q5 emits z~ 2^(num_frac - out_frac) = num~; the producer is num.
    let unit = pow2::<C>(ri.p.num_frac as i64 - ri.p.out_frac as i64);
    let rprod = vec![prod_of(dims, &x, &m, unit)];
    let wits: Vec<CastWitness> = casts.iter().zip(&cw).map(|(c, w)| wit(c, w, &[])).collect();
    let rws = vec![rwit(&ri, &z, &[])];
    for how in MODES {
        if !want(0) {
            break;
        }
        let v = run_comp::<C>(&st, &wits, &rws, &cprod, &rprod, how, false, port);
        println!(
            "COMPOSED honest cast and requant (k = {k}), producer {how:?}: {}",
            line(&v)
        );
        if v != Verdict::Accept {
            fails.push(format!("honest k = {k} {how:?}"));
        }
    }
    // The tampers: w + 1 inside its code's fiber (code kept, legs refit),
    // and z + 1 with q kept (sigma, m and the legs refit).
    let mut cases: Vec<(String, Vec<CastWitness>, Vec<ReqWitness>, String)> = Vec::new();
    for (i, c) in casts.iter().enumerate() {
        let x = (0..cw[i].len())
            .find(|&x| c.table.codes_of(cw[i][x] + 1) == c.table.codes_of(cw[i][x]))
            .expect("a w with w + 1 in the same fiber");
        let mut fw = cw.clone();
        fw[i][x] += 1;
        let fwits: Vec<CastWitness> = casts.iter().zip(&fw).map(|(c, w)| wit(c, w, &[])).collect();
        assert_eq!(fwits[i].codes, wits[i].codes, "codes kept");
        let mode = if c.committed_w() {
            "committed"
        } else {
            "virtual"
        };
        cases.push((
            format!("cast {i} ({mode} w) w[{x}] + 1, code kept, legs refit"),
            fwits,
            rws.clone(),
            format!("cast {i}"),
        ));
    }
    let q = |z: i128, d: u64| {
        let (s, m) = honest_sigma_m(z, d);
        (1 - 2 * s as i128) * m as i128
    };
    let row = |x: usize| ri.d[x >> ri.col_vars()];
    let x = (0..z.len())
        .find(|&x| q(z[x] + 1, row(x)) == q(z[x], row(x)))
        .expect("a z with q(z + 1) = q(z)");
    let mut fz = z.clone();
    fz[x] += 1;
    cases.push((
        format!("req 0 z[{x}] + 1 (D = {}), q kept, legs refit", row(x)),
        wits.clone(),
        vec![rwit(&ri, &fz, &[])],
        "req 0".into(),
    ));
    assert_eq!(1 + cases.len(), CAST_REQ_UNITS, "every cast and requant tamper has its test");
    for (ci, (name, fwits, frws, unit)) in cases.into_iter().enumerate() {
        if !want(1 + ci) {
            continue;
        }
        let nm = format!("composed {name} (k = {k})");
        let mut ok = true;
        let mut honest_p = run_comp_prove::<C>(&st, &fwits, &frws, &cprod, &rprod, Mm::Honest);
        let v0 = honest_p.verify(false, port);
        println!("COMPOSED {nm}, producer {:?}: {}", Mm::Honest, line(&v0));
        ok &= v0 == want_prod(&unit, Mm::Honest, port_on);
        for how in [Mm::Shift, Mm::ShiftFinal] {
            let v = run_comp::<C>(&st, &fwits, &frws, &cprod, &rprod, how, false, port);
            println!("COMPOSED {nm}, producer {how:?}: {}", line(&v));
            ok &= v == want_prod(&unit, how, port_on);
        }
        let verdict = if ok {
            format!("REJECTED at the producer matmul of {unit}; slice ACCEPT")
        } else {
            "NOT AT THE EXPECTED SITE (see COMPOSED lines)".into()
        };
        println!("FORGERY {nm}: {verdict}");
        let kv = honest_p.verify(true, port);
        let kill_ok = kv == Verdict::Accept;
        println!("KILL {nm}, producer round sum off: {}", line(&kv));
        if !ok || !kill_ok {
            fails.push(nm);
        }
    }
    fails
}

/// Unit `u` of the cast and requant classes at field `C` (1 of the 8 tests below).
fn cast_req_unit<C: ChallengeField>(k: usize, port: Option<PortFn<'_, C>>, u: usize) {
    let fails = cast_req_classes::<C>(k, port, Some(u));
    println!("COMPOSED cast and requant unit {u} (k = {k}) RESULT fails={} {fails:?}", fails.len());
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
fn composed_cast_and_requant_honest_runs_are_refused_at_the_producer_k2() {
    cast_req_unit::<E>(2, port_k2(), 0);
}

#[test]
fn composed_cast_and_requant_honest_runs_are_refused_at_the_producer_k3() {
    cast_req_unit::<Gl3>(3, None, 0);
}

#[test]
fn composed_cast_and_requant_cast_0_w_plus_1_are_refused_at_the_producer_k2() {
    cast_req_unit::<E>(2, port_k2(), 1);
}

#[test]
fn composed_cast_and_requant_cast_0_w_plus_1_are_refused_at_the_producer_k3() {
    cast_req_unit::<Gl3>(3, None, 1);
}

#[test]
fn composed_cast_and_requant_cast_1_w_plus_1_are_refused_at_the_producer_k2() {
    cast_req_unit::<E>(2, port_k2(), 2);
}

#[test]
fn composed_cast_and_requant_cast_1_w_plus_1_are_refused_at_the_producer_k3() {
    cast_req_unit::<Gl3>(3, None, 2);
}

#[test]
fn composed_cast_and_requant_req_0_z_plus_1_are_refused_at_the_producer_k2() {
    cast_req_unit::<E>(2, port_k2(), 3);
}

#[test]
fn composed_cast_and_requant_req_0_z_plus_1_are_refused_at_the_producer_k3() {
    cast_req_unit::<Gl3>(3, None, 3);
}

fn requant_only_slice_at<C: ChallengeField>(k: usize, port: Option<PortFn<'_, C>>) {
    let ri = req4();
    let st = layer_r(Vec::new(), vec![ri.clone()], 0);
    let dims = (2usize, 2usize, 2usize);
    let (x, m, z) = prod_ints(77, dims.0, dims.1, dims.2, 30);
    let rws = vec![rwit(&ri, &z, &[])];
    let mut fz = z.clone();
    fz[0] += 1;
    let frws = vec![rwit(&ri, &fz, &[])];
    let u = pow2::<C>(ri.p.num_frac as i64 - ri.p.out_frac as i64);
    let rprod = vec![prod_of(dims, &x, &m, u)];
    let v = run_comp::<C>(&st, &[], &rws, &[], &rprod, Mm::Honest, false, port);
    println!("COMPOSED requant-only slice honest (k = {k}): {}", line(&v));
    assert_eq!(v, Verdict::Accept);
    let mut honest_p = run_comp_prove::<C>(&st, &[], &frws, &[], &rprod, Mm::Honest);
    let v0 = honest_p.verify(false, port);
    println!(
        "COMPOSED requant-only slice z[0] + 1 (k = {k}), producer {:?}: {}",
        Mm::Honest,
        line(&v0)
    );
    assert_eq!(v0, want_prod("req 0", Mm::Honest, port.is_some()));
    for how in [Mm::Shift, Mm::ShiftFinal] {
        let v = run_comp::<C>(&st, &[], &frws, &[], &rprod, how, false, port);
        println!(
            "COMPOSED requant-only slice z[0] + 1 (k = {k}), producer {how:?}: {}",
            line(&v)
        );
        assert_eq!(v, want_prod("req 0", how, port.is_some()));
    }
    println!(
        "FORGERY requant-only slice z[0] + 1, q kept (k = {k}): REJECTED at the producer matmul of req 0; slice ACCEPT"
    );
    let kv = honest_p.verify(true, port);
    println!("KILL requant-only slice z[0] + 1 (k = {k}), producer round sum off: {}", line(&kv));
    assert_eq!(kv, Verdict::Accept, "the producer is the only defence");
}

#[test]
fn a_requant_only_slice_is_accepted_and_its_z_tamper_refused_at_the_producer_k2() {
    // An empty slice stays refused at the screen.
    let empty = layer_r(Vec::new(), Vec::new(), 0);
    let r = run_full::<E>(&empty, &[], &[], Cheat::default(), None).0;
    println!("SCREEN empty slice: {r:?}");
    assert_eq!(r, Err(Some(Site::Statement)));
    requant_only_slice_at::<E>(2, port_k2());
}

#[test]
fn a_requant_only_slice_is_accepted_and_its_z_tamper_refused_at_the_producer_k3() {
    requant_only_slice_at::<Gl3>(3, None);
}

/// D-2 control: the port cross-check runs at the build's port field (GF(p^3)
/// under field_k3) and refuses a planted change of its proof.
#[test]
fn the_port_cross_check_runs_at_the_build_field_and_refuses_a_planted_proof_change() {
    let ri = req4();
    let st = layer_r(Vec::new(), vec![ri.clone()], 0);
    let dims = (2usize, 2usize, 2usize);
    let (x, m, z) = prod_ints(77, dims.0, dims.1, dims.2, 30);
    let rws = vec![rwit(&ri, &z, &[])];
    let u = pow2::<Ext>(ri.p.num_frac as i64 - ri.p.out_frac as i64);
    let rprod = vec![prod_of(dims, &x, &m, u)];
    let port: PortFn<'_, Ext> = &port_prod;
    let run = || run_comp::<Ext>(&st, &[], &rws, &[], &rprod, Mm::Honest, false, Some(port));
    let honest = run();
    PLANT_PORT.with(|c| c.set(true));
    let planted = run();
    PLANT_PORT.with(|c| c.set(false));
    println!(
        "PORT k = {}: honest {}; planted a_final + 1: {}",
        Ext::DEGREE,
        line(&honest),
        line(&planted)
    );
    assert_eq!(honest, Verdict::Accept);
    let want = "verify_matmul_reduce None (a later round or the final product)";
    assert_eq!(planted, Verdict::Producer("req 0".into(), "ACCEPT".into(), want.into()));
}

/// The form-H classes at a requant-only slice (one plug point, the SKEL
/// stage 2 shape): honest edges, sigma at +-D/2, wrong quotients, field wrap,
/// changed messages, wire params, D after P2. Every run is composed (each Q5
/// claim meets its producer on the chain). Returns the lines run. Units
/// (`only`): 0 the honest twin, 1 to 12 the witness classes, 13 the sigma
/// flip, 14 to 21 the changed messages, 22 and 23 the prover cheats, 24 the kill.
fn req_only_classes<C: ChallengeField>(k: usize, only: Option<usize>) -> usize {
    let want = |u: usize| only.map_or(true, |o| o == u);
    type Tm<C> = Box<dyn Fn(&mut LayerProof<C>, &mut Vec<CastClaim<C>>, &mut LayerStmt)>;
    let ri = req4();
    let st = layer_r(Vec::new(), vec![ri.clone()], 0);
    let z = req4_z();
    let go = |name: &str, rw: ReqWitness, cheat: Cheat, t: Option<&Tm<C>>| {
        let t =
            t.map(|b| &**b as &dyn Fn(&mut LayerProof<C>, &mut Vec<CastClaim<C>>, &mut LayerStmt));
        let r = run_full::<C>(&st, &[], &[rw], cheat, t).0;
        match &r {
            Ok(()) => println!("FORGERY requant-only {name} (k = {k}): ACCEPTED"),
            Err(s) => println!("FORGERY requant-only {name} (k = {k}): REJECTED at {s:?}"),
        }
        r
    };
    if want(0) {
        let honest = run_full::<C>(&st, &[], &[rwit(&ri, &z, &[])], Cheat::default(), None).0;
        println!("TWIN requant-only honest edges (k = {k}): {honest:?}");
        assert_eq!(honest, Ok(()), "honest requant-only slice, k = {k}");
    }
    let mut n = 0;
    let half_p = ((P - 1) / 2) as i128;
    // (name, element, new z, forged sigma, forged m), each refused at the range check.
    let wit_cases: Vec<(&str, usize, Option<i128>, u64, u64)> = vec![
        ("sigma = 0 at z = -D/2 (D = 6)", 0, None, 0, 0),
        ("sigma = 1 at z = +D/2 (D = 6)", 1, None, 1, 0),
        ("sigma = 0 at z = -D/2 (D = 2^dmb)", 12, None, 0, 0),
        ("sigma = 1 at z = +D/2 (D = 2^dmb)", 13, None, 1, 0),
        ("q = 0 for z = -4, D = 7 (true -1)", 6, None, 1, 0),
        ("q = -2 for z = -4, D = 7 (true -1)", 6, None, 1, 2),
        ("tie z = 3, D = 6 rounded away (q = 1)", 1, None, 0, 1),
        ("q = 2^qb for the top z, D = 7", 7, None, 0, 1u64 << qb_t()),
        ("q = 1 for z = 1, D = 2^dmb (true 0)", 15, None, 0, 1),
        (
            "wrap z = (p-1)/2 claimed q = 2^qb - 1",
            9,
            Some(half_p),
            0,
            qtop() as u64,
        ),
        (
            "wrap z = -(p-1)/2 claimed q = 2^qb - 1",
            9,
            Some(-half_p),
            0,
            qtop() as u64,
        ),
        ("wrap z = (p-1)/2 claimed q = 0", 9, Some(half_p), 1, 0),
    ];
    assert_eq!(wit_cases.len(), 12, "every witness class has its test");
    for (wi, (name, x, zx, s, m)) in wit_cases.into_iter().enumerate() {
        if !want(1 + wi) {
            continue;
        }
        let mut zz = z.clone();
        if let Some(v) = zx {
            zz[x] = v;
        }
        let r = go(name, rwit(&ri, &zz, &[(x, s, m)]), Cheat::default(), None);
        assert_eq!(r, Err(Some(Site::RangeIdentity)), "{name}, k = {k}");
        n += 1;
    }
    // Not a forgery: a sigma flip at m = 0 with |z| < D/2 (q = 0 either way).
    if want(13) {
        let r = run_full::<C>(
            &st,
            &[],
            &[rwit(&ri, &z, &[(2, 1, 0)])],
            Cheat::default(),
            None,
        )
        .0;
        println!("SIGMA requant-only flip at m = 0, z = 0 (k = {k}): {r:?} (not a forgery)");
        assert_eq!(r, Ok(()));
    }
    let one = C::one();
    let msgs: Vec<(&str, Tm<C>, Site)> = vec![
        (
            "changed sc/finals sigma",
            Box::new(move |p, _, _| p.reqs[0].finals[0] += one),
            Site::ReqFinal,
        ),
        (
            "changed sc/finals z",
            Box::new(move |p, _, _| p.reqs[0].finals[5] += one),
            Site::ReqFinal,
        ),
        (
            "changed sc/round",
            Box::new(move |p, _, _| p.reqs[0].rounds[2][1] += one),
            Site::ScRoundSum,
        ),
        (
            "changed req/params out_frac",
            Box::new(|_, _, s| s.reqs[0].p.out_frac = 21),
            Site::ScRoundSum,
        ),
        (
            "changed D after P2 (verifier side)",
            Box::new(|_, _, s| s.reqs[0].d[1] = 9),
            Site::ReqFinal,
        ),
        (
            "statement qb = RT",
            Box::new(|_, _, s| s.reqs[0].p.qb = rt_t()),
            Site::ReqParams,
        ),
        (
            "statement form S",
            Box::new(|_, _, s| s.reqs[0].p.form = 0x01),
            Site::ReqParams,
        ),
        (
            "statement D = 0",
            Box::new(|_, _, s| s.reqs[0].d[0] = 0),
            Site::ReqDenom,
        ),
    ];
    assert_eq!(msgs.len(), 8, "every changed message has its test");
    for (mi, (name, t, site)) in msgs.into_iter().enumerate() {
        if !want(14 + mi) {
            continue;
        }
        let r = go(name, rwit(&ri, &z, &[]), Cheat::default(), Some(&t));
        assert_eq!(r, Err(Some(site)), "{name}, k = {k}");
        n += 1;
    }
    if want(22) {
        let cheat = Cheat {
            req_params_qb: Some(12),
            ..Cheat::default()
        };
        let r = go(
            "prover absorbs req/params with qb = 12",
            rwit(&ri, &z, &[]),
            cheat,
            None,
        );
        assert_eq!(r, Err(Some(Site::ScRoundSum)));
        n += 1;
    }
    if want(23) {
        let mut d2 = ri.d.clone();
        d2[0] = 8;
        let rw = req_witness(&ri, rt_t(), &z, &d2, &|_, z, d| honest_sigma_m(z, d));
        let r = go(
            "prover uses D = 8 after P2 absorbed 6",
            rw,
            Cheat::default(),
            None,
        );
        assert_eq!(r, Err(Some(Site::ReqFinal)));
        n += 1;
    }
    // Kill check: with the range identity off the wrong sigma passes.
    if want(24) {
        let _g = mutate(Site::RangeIdentity);
        let r = run_full::<C>(
            &st,
            &[],
            &[rwit(&ri, &z, &[(0, 0, 0)])],
            Cheat::default(),
            None,
        )
        .0;
        println!("KILL requant-only RangeIdentity off, sigma = 0 at z = -D/2 (k = {k}): {r:?}");
        assert_eq!(r, Ok(()));
    }
    n
}

/// The units of `req_only_classes` and the lines each runs.
const REQ_ONLY_UNITS: usize = 25;
const REQ_ONLY_RUNS: usize = 22;

/// Unit `u` at field `C` (1 of the 50 tests below).
fn req_only_unit<C: ChallengeField>(k: usize, u: usize) {
    let n = req_only_classes::<C>(k, Some(u));
    let want = usize::from((1..=12).contains(&u) || (14..=23).contains(&u));
    println!("REQUANT-ONLY unit {u} of {REQ_ONLY_UNITS}: k = {k} {n} lines");
    assert_eq!(n, want);
}

#[test]
fn the_requant_only_unit_lines_equal_the_former_total() {
    let lines: usize = (0..REQ_ONLY_UNITS)
        .map(|u| usize::from((1..=12).contains(&u) || (14..=23).contains(&u)))
        .sum();
    assert_eq!(lines, REQ_ONLY_RUNS, "the former test's 22 lines per field");
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_00_twin_k2() {
    req_only_unit::<E>(2, 0);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_01_witness_class_00_k2() {
    req_only_unit::<E>(2, 1);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_02_witness_class_01_k2() {
    req_only_unit::<E>(2, 2);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_03_witness_class_02_k2() {
    req_only_unit::<E>(2, 3);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_04_witness_class_03_k2() {
    req_only_unit::<E>(2, 4);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_05_witness_class_04_k2() {
    req_only_unit::<E>(2, 5);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_06_witness_class_05_k2() {
    req_only_unit::<E>(2, 6);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_07_witness_class_06_k2() {
    req_only_unit::<E>(2, 7);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_08_witness_class_07_k2() {
    req_only_unit::<E>(2, 8);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_09_witness_class_08_k2() {
    req_only_unit::<E>(2, 9);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_10_witness_class_09_k2() {
    req_only_unit::<E>(2, 10);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_11_witness_class_10_k2() {
    req_only_unit::<E>(2, 11);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_12_witness_class_11_k2() {
    req_only_unit::<E>(2, 12);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_13_sigma_flip_k2() {
    req_only_unit::<E>(2, 13);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_14_message_0_k2() {
    req_only_unit::<E>(2, 14);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_15_message_1_k2() {
    req_only_unit::<E>(2, 15);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_16_message_2_k2() {
    req_only_unit::<E>(2, 16);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_17_message_3_k2() {
    req_only_unit::<E>(2, 17);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_18_message_4_k2() {
    req_only_unit::<E>(2, 18);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_19_message_5_k2() {
    req_only_unit::<E>(2, 19);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_20_message_6_k2() {
    req_only_unit::<E>(2, 20);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_21_message_7_k2() {
    req_only_unit::<E>(2, 21);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_22_prover_absorbs_qb_12_k2() {
    req_only_unit::<E>(2, 22);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_23_prover_uses_d_8_k2() {
    req_only_unit::<E>(2, 23);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_24_kill_range_identity_off_k2() {
    req_only_unit::<E>(2, 24);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_00_twin_k3() {
    req_only_unit::<Gl3>(3, 0);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_01_witness_class_00_k3() {
    req_only_unit::<Gl3>(3, 1);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_02_witness_class_01_k3() {
    req_only_unit::<Gl3>(3, 2);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_03_witness_class_02_k3() {
    req_only_unit::<Gl3>(3, 3);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_04_witness_class_03_k3() {
    req_only_unit::<Gl3>(3, 4);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_05_witness_class_04_k3() {
    req_only_unit::<Gl3>(3, 5);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_06_witness_class_05_k3() {
    req_only_unit::<Gl3>(3, 6);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_07_witness_class_06_k3() {
    req_only_unit::<Gl3>(3, 7);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_08_witness_class_07_k3() {
    req_only_unit::<Gl3>(3, 8);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_09_witness_class_08_k3() {
    req_only_unit::<Gl3>(3, 9);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_10_witness_class_09_k3() {
    req_only_unit::<Gl3>(3, 10);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_11_witness_class_10_k3() {
    req_only_unit::<Gl3>(3, 11);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_12_witness_class_11_k3() {
    req_only_unit::<Gl3>(3, 12);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_13_sigma_flip_k3() {
    req_only_unit::<Gl3>(3, 13);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_14_message_0_k3() {
    req_only_unit::<Gl3>(3, 14);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_15_message_1_k3() {
    req_only_unit::<Gl3>(3, 15);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_16_message_2_k3() {
    req_only_unit::<Gl3>(3, 16);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_17_message_3_k3() {
    req_only_unit::<Gl3>(3, 17);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_18_message_4_k3() {
    req_only_unit::<Gl3>(3, 18);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_19_message_5_k3() {
    req_only_unit::<Gl3>(3, 19);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_20_message_6_k3() {
    req_only_unit::<Gl3>(3, 20);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_21_message_7_k3() {
    req_only_unit::<Gl3>(3, 21);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_22_prover_absorbs_qb_12_k3() {
    req_only_unit::<Gl3>(3, 22);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_23_prover_uses_d_8_k3() {
    req_only_unit::<Gl3>(3, 23);
}

#[test]
fn a_requant_only_slice_refuses_the_form_h_unit_24_kill_range_identity_off_k3() {
    req_only_unit::<Gl3>(3, 24);
}

/// The staged verifier (spec 1.2.1): units in table order accept; a unit
/// run twice, a missing unit at finish, or a claim of the wrong arity are
/// refused at Statement.
#[test]
fn the_staged_layer_verifier_runs_each_unit_once() {
    use crate::fasr_next::cast_exact::LayerV;
    let (a, ri) = (sat22(), req4());
    let st = layer_r(vec![a.clone()], vec![ri.clone()], 0);
    let w = vec![wit(&a, &[5, -9], &[])];
    let rws = vec![rwit(&ri, &req4_z(), &[])];
    let mut ph = phase1(&st, &w, &rws);
    let claims = claims_for::<E>(&st, &w);
    let rclaims = req_claims_for::<E>(&st, &rws);
    let mut pch = chain_for(E::FIELD_ID, 0);
    absorb_p2(&st, &ph, &mut pch);
    let pr = prove_layer(
        &st,
        &mut ph,
        &w,
        &rws,
        &claims,
        &rclaims,
        Cheat::default(),
        &mut pch,
    );
    let units = st.units();
    // mode 0: honest; 1: a unit twice; 2: a unit missing; 3: wrong arity.
    for mode in 0..4 {
        let mut vch = chain_for(E::FIELD_ID, 0);
        absorb_p2(&st, &ph, &mut vch);
        let mut oracle = ph.oracle.clone();
        clear_reject();
        let r = (|| {
            let mut v = LayerV::begin(&st, &pr, &mut vch)?;
            for (k, u) in units.iter().enumerate() {
                if mode == 2 && k + 1 == units.len() {
                    break;
                }
                match *u {
                    Unit::Cast(i) => {
                        let mut cl = claims[i].clone();
                        if mode == 3 {
                            cl.r_out.pop();
                        }
                        v.cast(i, &cl, &mut oracle)?;
                        if mode == 1 {
                            v.cast(i, &cl, &mut oracle)?;
                        }
                    }
                    Unit::Req(h) => {
                        v.req(h, &rclaims[h], &mut oracle)?;
                    }
                    Unit::Exp(_) => unreachable!(),
                }
            }
            v.finish(&mut oracle)
        })();
        println!(
            "STAGED mode {mode}: {:?}",
            r.as_ref().map(|_| ()).ok_or(last_reject())
        );
        match mode {
            0 => {
                assert!(r.is_some(), "honest staged run");
                assert_eq!(pch.digest(), vch.digest(), "staged transcript = prover's");
            }
            _ => {
                assert!(r.is_none(), "mode {mode}");
                assert_eq!(last_reject(), Some(Site::Statement), "mode {mode}");
            }
        }
    }
}
