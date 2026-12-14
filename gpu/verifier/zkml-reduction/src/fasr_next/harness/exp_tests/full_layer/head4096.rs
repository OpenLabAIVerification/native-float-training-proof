//! One attention head at the production shape `S = 4096` (`ns = 12`,
//! `nd = 6`), production parameters (exp f 21, LB 25, HB 19; RT 24; qb 31,
//! dmb 32), in the exact R-f (1) order of spec 9.7: the requant of head 0,
//! the `av` matmul, exp E1 then per block E2-E5 and that block's scores
//! matmul, the `q` join, the `q_roped` cast, then the `k` join and the `k`
//! cast. Prover `LayerP`, verifier `LayerV`, one chain. The scores matmul
//! uses the real `Q K^T` of the 2 casts' codes, so its `Q` and `K` claims
//! go through the joins into the casts (no operand oracle on `Q`, `K`); each
//! cast's C6 claim goes to its producer `X M` (a matmul stand-in for RoPE).

use super::*;
use crate::fasr_next::cast_exact::{CastInst, LayerV};
use crate::fasr_next::harness::tests::composed::{
    self as cp, Prod, ProdProof, prod_ints, prod_of, prove_prod, verify_prod,
};
use crate::fasr_next::field::interp_at;
use crate::fasr_next::harness::{LayerP, req_witness};

const ND: usize = 6;

/// The run's shape: `ns`, the KAT exp config, `RT`, the producer entry bound.
pub(super) struct At {
    pub ns: usize,
    pub cfg: &'static str,
    pub rt: u32,
    pub lim: i64,
}

/// Production: `S = 4096`, EXPC config (f 21, LB 25, HB 19), `RT = 24`;
/// producer entries up to 48, so scores reach about 2^27 (spec 10.17) and
/// the data has `hi > 0` and `TabExp` zero-tail cells.
pub(super) const PROD: At = At {
    ns: 12,
    cfg: "EXPC",
    rt: crate::fasr_next::range::RT,
    lim: 48,
};
/// Smoke shape: `S = 16`, EXPB config, `RT = 16` (qb 31, dmb 32 need
/// at most 2 limbs per leg).
pub(super) const SMOKE: At = At {
    ns: 4,
    cfg: "EXPB",
    rt: 16,
    lim: 2,
};
/// The `q_roped` and `k` cast frac (`wide_frac = f`).
const FR: u32 = 12;
/// Harness-only tag of the claim joins (never a golden).
const D2_JOIN: Tag = Tag::new(b"d2/join");

/// What the run changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum What {
    Honest,
    /// `lo ^ 2^bit` at one unmasked `att = 0`, `hi = 0` cell where `TabExp`
    /// moves; `A`, `hi`, `att`, `smax` kept; later messages from the trace.
    ExpIndex,
    /// R2: `lo ^ 1` at one unmasked `att = 0`, `hi > 0` cell where `TabExp`
    /// does not move, `A` refit: only the scores matmul can see it.
    ExpR2,
    /// Requant `z + 1` at one element, `q` kept, legs refit.
    ReqZ,
    /// `q_roped` cast `w + 1` at one element, code kept, legs refit.
    CastW,
}

/// How the prover runs the scores matmuls and the joins (spec 9.7 R-f (1)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Bm {
    /// Rounds and finals from the true operands.
    Honest,
    /// Each scores matmul's rounds shifted to meet its claim, finals true.
    Shift,
    /// Rounds shifted, the `Q` final fitted to the product; the `q` join
    /// fitted the same way, so the `q_roped` cast gets a false claim.
    ShiftFinalQ,
    /// The same on `K` (the `K^T` final and the `k` join).
    ShiftFinalK,
}

/// The E5 consumer's public MLEs at field `C` (the port's copies are on
/// GF(p^2)): the dense point of a block claim and the causal-mask MLE.
fn g_block_point<C: ChallengeField>(ns: usize, blk: (usize, usize, usize), rho: &[C]) -> Vec<C> {
    let (nrv, ncv, row_lo) = blk;
    assert_eq!(rho.len(), nrv + ncv, "block claim arity");
    let mut pt = Vec::with_capacity(2 * ns);
    pt.extend_from_slice(&rho[..ncv]);
    pt.resize(ns, C::zero());
    pt.extend_from_slice(&rho[ncv..]);
    pt.extend((nrv..ns).map(|b| if (row_lo >> b) & 1 == 1 { C::one() } else { C::zero() }));
    pt
}

fn g_causal_mask_mle<C: ChallengeField>(ns: usize, point: &[C]) -> C {
    let one = C::one();
    let (mut prefix, mut acc) = (one, C::zero());
    for k in (0..ns).rev() {
        let (y, x) = (point[k], point[ns + k]);
        acc += prefix * (one - x) * y;
        prefix *= x * y + (one - x) * (one - y);
    }
    -acc * pow2::<C>(M26 as i64)
}

/// [`consume`] at field `C`.
fn g_consume<C: ChallengeField>(ns: usize, blk: (usize, usize, usize), sc: &EvalClaim<C>) -> EvalClaim<C> {
    let point = g_block_point(ns, blk, &sc.point);
    let mask_at = g_causal_mask_mle(ns, &point);
    let c_inv = C::from_base(c_scale(ND).inverse().unwrap());
    EvalClaim {
        value: (sc.value - mask_at) * c_inv,
        point,
    }
}

/// `2^-(f - nd/2)` at field `C`.
fn g_qk_unit<C: ChallengeField>(f: u32) -> C {
    pow2::<C>(-(f as i64 - (ND / 2) as i64))
}

/// `Q` (`S x 2^nd`) and `K^T` scaled, at field `C`.
struct GMats<C> {
    q: Vec<C>,
    kt: Vec<C>,
}

fn g_mats_qk<C: ChallengeField>(ns: usize, f: u32, qi: &[i64], ki: &[i64]) -> GMats<C> {
    let (sz, w) = (1usize << ns, 1usize << ND);
    let unit = g_qk_unit::<C>(f);
    let q = qi.iter().map(|&v| embed::<C>(v as i128)).collect();
    let mut kt = vec![C::zero(); w * sz];
    for j in 0..sz {
        for k in 0..w {
            kt[j + sz * k] = embed::<C>(ki[j * w + k] as i128) * unit;
        }
    }
    GMats { q, kt }
}

/// A matmul binder's rounds and the 2 finals (prover side: `kpt` too).
struct GMm<C> {
    rounds: Vec<Vec<C>>,
    a_final: C,
    b_final: C,
    kpt: Vec<C>,
}

/// The honest scores matmul on the chain (rows of `Q` at `r_i`, columns of
/// `K^T` at `r_j`, rounds over the inner dimension).
fn g_prove_mm<C: ChallengeField, F: FsChain>(m: &GMats<C>, ns: usize, cl: &EvalClaim<C>, ch: &mut F) -> GMm<C> {
    g_prove_mm_bm(m, ns, cl, Bm::Honest, ch)
}

/// [`g_prove_mm`] in binder mode `bm`.
fn g_prove_mm_bm<C: ChallengeField, F: FsChain>(
    m: &GMats<C>,
    ns: usize,
    cl: &EvalClaim<C>,
    bm: Bm,
    ch: &mut F,
) -> GMm<C> {
    let (sz, w) = (1usize << ns, 1usize << ND);
    let (r_j, r_i) = cl.point.split_at(ns);
    let (ei, ej) = (eq_table(r_i), eq_table(r_j));
    let mut a = vec![C::zero(); w];
    let mut b = vec![C::zero(); w];
    for k in 0..w {
        for i in 0..sz {
            a[k] += ei[i] * m.q[k + w * i];
        }
        for j in 0..sz {
            b[k] += ej[j] * m.kt[j + sz * k];
        }
    }
    let f = |v: &[C]| v[0] * v[1];
    let (rounds, kpt, mut fin) = match bm {
        Bm::Honest => prove_rounds(vec![a, b], 2, &f, ch),
        _ => prove_rounds_fit(vec![a, b], 2, &f, cl.value, ch),
    };
    let want = interp_at(rounds.last().unwrap(), *kpt.last().unwrap()).unwrap();
    match bm {
        Bm::ShiftFinalQ => fin[0] = want * fin[1].inverse().unwrap(),
        Bm::ShiftFinalK => fin[1] = want * fin[0].inverse().unwrap(),
        _ => {}
    }
    GMm {
        rounds,
        a_final: fin[0],
        b_final: fin[1],
        kpt,
    }
}

/// The `av` matmul at field `C` (see [`Av`]).
struct GAv<C> {
    nc: usize,
    e: Vec<C>,
    v4: Vec<C>,
}

fn g_prove_av<C: ChallengeField, F: FsChain>(av: &GAv<C>, ns: usize, cl: &EvalClaim<C>, ch: &mut F) -> (GMm<C>, Vec<C>) {
    let (r_j, r_i) = cl.point.split_at(av.nc);
    let s = 1usize << ns;
    let (ei, ej) = (eq_table(r_i), eq_table(r_j));
    let a: Vec<C> = (0..s)
        .map(|k| (0..s).fold(C::zero(), |acc, i| acc + ei[i] * av.e[k + s * i]))
        .collect();
    let b: Vec<C> = (0..s)
        .map(|k| (0..1usize << av.nc).fold(C::zero(), |acc, j| acc + ej[j] * av.v4[j + (k << av.nc)]))
        .collect();
    let (rounds, kpt, fin) = prove_rounds(vec![a, b], 2, &|v: &[C]| v[0] * v[1], ch);
    let pr = GMm {
        rounds,
        a_final: fin[0],
        b_final: fin[1],
        kpt: kpt.clone(),
    };
    (pr, kpt)
}

fn g_verify_av<C: ChallengeField, F: FsChain>(
    av: &GAv<C>,
    ns: usize,
    cl: &EvalClaim<C>,
    pr: &GMm<C>,
    ch: &mut F,
) -> Result<CastClaim<C>, String> {
    clear_reject();
    let Some((kpt, want)) = verify_rounds(cl.value, ns, 2, &pr.rounds, ch) else {
        return Err(format!("{:?} in the av matmul rounds", last_reject()));
    };
    if want != pr.a_final * pr.b_final {
        return Err("av matmul final product".into());
    }
    let (r_j, r_i) = cl.point.split_at(av.nc);
    let vpt: Vec<C> = r_j.iter().chain(&kpt).copied().collect();
    if mle(&av.v4, &vpt) != pr.b_final {
        return Err("V claim (operand oracle)".into());
    }
    Ok(CastClaim {
        r_out: kpt.iter().chain(r_i).copied().collect(),
        y: pr.a_final,
    })
}

fn eq_at<C: ChallengeField>(p: &[C], r: &[C]) -> C {
    let one = C::from(1u64);
    p.iter()
        .zip(r)
        .fold(one, |a, (&x, &y)| a * (x * y + (one - x) * (one - y)))
}

struct JoinProof<C> {
    rounds: Vec<Vec<C>>,
    f_final: C,
}

/// Claims on one MLE `f` joined into one claim at a fresh point: weights
/// `alpha_i` drawn after every claim, then a degree-2 sum-check.
fn prove_join<C: ChallengeField, F: FsChain>(cls: &[EvalClaim<C>], f: &[C], ch: &mut F) -> (JoinProof<C>, EvalClaim<C>) {
    prove_join_fit(cls, f, false, ch)
}

/// [`prove_join`]; with `fit` the rounds meet the joined claim and the
/// final of `f` is fitted to the product (a false claim moves to `f`).
fn prove_join_fit<C: ChallengeField, F: FsChain>(
    cls: &[EvalClaim<C>],
    f: &[C],
    fit: bool,
    ch: &mut F,
) -> (JoinProof<C>, EvalClaim<C>) {
    let alpha: Vec<C> = challenges(ch, D2_JOIN, cls.len());
    let mut w = vec![C::from(0u64); f.len()];
    for (a, c) in alpha.iter().zip(cls) {
        for (x, e) in eq_table(&c.point).into_iter().enumerate() {
            w[x] += *a * e;
        }
    }
    let prod = |v: &[C]| v[0] * v[1];
    let (rounds, r, mut fin) = if fit {
        let claim = alpha.iter().zip(cls).fold(C::from(0u64), |a, (x, c)| a + *x * c.value);
        prove_rounds_fit(vec![w, f.to_vec()], 2, &prod, claim, ch)
    } else {
        prove_rounds(vec![w, f.to_vec()], 2, &prod, ch)
    };
    if fit {
        let want = interp_at(rounds.last().unwrap(), *r.last().unwrap()).unwrap();
        fin[1] = want * fin[0].inverse().unwrap();
    }
    absorb_ext(ch, SC_FINALS, &[fin[1]]);
    let pr = JoinProof {
        rounds,
        f_final: fin[1],
    };
    (pr, EvalClaim { point: r, value: fin[1] })
}

fn verify_join<C: ChallengeField, F: FsChain>(
    cls: &[EvalClaim<C>],
    pr: &JoinProof<C>,
    ch: &mut F,
) -> Result<EvalClaim<C>, String> {
    let alpha: Vec<C> = challenges(ch, D2_JOIN, cls.len());
    let claim = alpha
        .iter()
        .zip(cls)
        .fold(C::from(0u64), |a, (x, c)| a + *x * c.value);
    clear_reject();
    let n = cls[0].point.len();
    let Some((r, want)) = verify_rounds(claim, n, 2, &pr.rounds, ch) else {
        return Err(format!("{:?} in the join rounds", last_reject()));
    };
    let w = alpha
        .iter()
        .zip(cls)
        .fold(C::from(0u64), |a, (x, c)| a + *x * eq_at(&c.point, &r));
    if want != w * pr.f_final {
        return Err("join final product".into());
    }
    absorb_ext(ch, SC_FINALS, &[pr.f_final]);
    Ok(EvalClaim {
        point: r,
        value: pr.f_final,
    })
}

/// The scores matmul of block `b` on the chain: rounds, the product, the
/// finals absorbed; returns the `Q` claim and the `K` claim (transposed,
/// divided by the `K^T` scale).
fn verify_scores<C: ChallengeField, F: FsChain>(
    ns: usize,
    b: usize,
    cl: &EvalClaim<C>,
    pr: &GMm<C>,
    unit_inv: C,
    ch: &mut F,
) -> Result<(EvalClaim<C>, EvalClaim<C>), String> {
    verify_scores_k(ns, b, cl, pr, unit_inv, false, ch)
}

/// [`verify_scores`]; `skip_final` turns the final product check off (kill).
fn verify_scores_k<C: ChallengeField, F: FsChain>(
    ns: usize,
    b: usize,
    cl: &EvalClaim<C>,
    pr: &GMm<C>,
    unit_inv: C,
    skip_final: bool,
    ch: &mut F,
) -> Result<(EvalClaim<C>, EvalClaim<C>), String> {
    let rounds: Vec<Vec<C>> = pr.rounds.clone();
    clear_reject();
    let mut cc = Count(ch, 0);
    let Some((kpt, want)) = verify_rounds(cl.value, ND, 2, &rounds, &mut cc) else {
        return Err(format!(
            "block (h 0, b {b}): {:?} in round {} of the scores matmul",
            last_reject(),
            cc.1.saturating_sub(1)
        ));
    };
    if want != pr.a_final * pr.b_final && !skip_final {
        return Err(format!("block (h 0, b {b}): scores matmul final product"));
    }
    absorb_ext(ch, SC_FINALS, &[pr.a_final, pr.b_final]);
    let (r_j, r_i) = cl.point.split_at(ns);
    let q = EvalClaim {
        point: kpt.iter().chain(r_i).copied().collect(),
        value: pr.a_final,
    };
    let k = EvalClaim {
        point: kpt.iter().chain(r_j).copied().collect(),
        value: pr.b_final * unit_inv,
    };
    Ok((q, k))
}

fn rnd_i(seed: u64, k: u64, lim: i64) -> i64 {
    (rnd(seed, k) % (2 * lim as u64 + 1)) as i64 - lim
}

/// Runs the head; `Err` names the refusal.
/// `kill`: the binder that must refuse `what` runs with its round sums off.
pub(super) fn head_chain_at<C: ChallengeField>(at: &At, what: What, kill: bool) -> Result<(), String> {
    head_chain_bm::<C>(at, what, Bm::Honest, kill)
}

/// [`head_chain_at`] with the scores matmuls and joins in mode `bm`. The
/// kill of `Shift` is the scores matmul final product check off; of a
/// `ShiftFinal` mode, the slice round sums off in the epilogue only.
pub(super) fn head_chain_bm<C: ChallengeField>(at: &At, what: What, bm: Bm, kill: bool) -> Result<(), String> {
    head_chain_prove::<C>(at, what, bm).verify(kill)
}

/// What the prover of one head chain leaves for the verifier. The prover
/// never reads `kill` (every `mutate` of a kill is made inside the verifier
/// closure of [`HeadProved::verify`]), so the forgery run and its kill run
/// of the same `(what, bm)` share 1 proof and the verifier runs twice. The
/// oracle is reset to its post-prover `log` and `claims` before each verify
/// (the verifier only appends to them).
pub(super) struct HeadProved<C: ChallengeField> {
    tag: String,
    what: What,
    bm: Bm,
    ns: usize,
    st: LayerStmt,
    ph: Phase1,
    pr: LayerProof<C>,
    av: GAv<C>,
    rcl: CastClaim<C>,
    avp: GMm<C>,
    smp: Vec<GMm<C>>,
    jq: JoinProof<C>,
    jk: JoinProof<C>,
    prods: Vec<Prod<C>>,
    prp: Vec<ProdProof<C>>,
    unit_inv: C,
    blocks: Vec<(usize, usize, usize)>,
    inv_f: C,
    p_digest: [u8; 32],
    mark: (usize, usize),
}

pub(super) fn head_chain_prove<C: ChallengeField>(at: &At, what: What, bm: Bm) -> HeadProved<C> {
    let t0 = std::time::Instant::now();
    let (rt, ns) = (at.rt, at.ns);
    let tag = format!("S{}", 1usize << ns);
    let (s, w) = (1usize << ns, 1usize << ND);
    let cfg = {
        let k = kat();
        cfg_of(
            &k[&format!("{} CFG (db, nd, frac, out)", at.cfg)]
                .trim_matches(|c| c == '(' || c == ')')
                .split(", ")
                .map(|x| x.parse().unwrap())
                .collect::<Vec<u32>>(),
        )
    };
    let tab = d1::TabExp::build(&d1::ExpTables::build(cfg).unwrap()).unwrap();
    // The 2 casts (SKEL full_stmt sites): fp8, saturable, virtual w.
    let mk = |kind: u8| {
        let q = CastQuantizer {
            ty: TYPE_FP8,
            grid: GRID_PIERRE480,
            tie: TIE_AWAY,
            zero: ZERO_Z1,
            f: FR,
            saturable: 1,
        };
        let p = CastParams {
            kind,
            instance: 0,
            q,
            wide_frac: FR,
            w_mode: WMODE_VIRTUAL,
            n_vars: (ns + ND) as u32,
        };
        CastInst::new(p).unwrap()
    };
    let casts = vec![mk(cast_kind::Q_ROPED), mk(cast_kind::K)];
    // Producers X M (2^12 x 4 times 4 x 2^6), w = X M at frac 12.
    let dims = (ns, ND, 2usize);
    let (prods, mut cw) = {
        let pq = prod_ints(41, dims.0, dims.1, dims.2, at.lim);
        let pk = prod_ints(43, dims.0, dims.1, dims.2, at.lim);
        let prods: Vec<Prod<C>> = [&pq, &pk]
            .iter()
            .map(|p| prod_of(dims, &p.0, &p.1, C::from(1u64)))
            .collect();
        (prods, vec![pq.2, pk.2])
    };
    let codes: Vec<Vec<usize>> = casts
        .iter()
        .zip(&cw)
        .map(|(c, ws)| ws.iter().map(|&v| c.table.codes_of(v)[0]).collect())
        .collect();
    let val = |i: usize| -> Vec<i64> {
        codes[i]
            .iter()
            .map(|&c| casts[i].table.rows[c].val as i64)
            .collect()
    };
    let (qi, ki) = (val(0), val(1));
    // Raw scores s[i][j] = q_i . k_j (the harness score at frac f).
    let (ex, mut ew) = {
        let mut scores = vec![0i64; s * s];
        for i in 0..s {
            for j in 0..s {
                scores[j + s * i] = (0..w).map(|d| qi[d + w * i] * ki[d + w * j]).sum();
            }
        }
        let smax_abs = scores.iter().map(|v| v.unsigned_abs()).max().unwrap();
        println!(
            "{tag} shape: S = {s}, d_head = {w}, exp cfg {cfg:?}, max |score| = {smax_abs} (2^{:.2}), setup {:.1} s",
            (smax_abs as f64).log2(),
            t0.elapsed().as_secs_f64()
        );
        build_exp(cfg, &tab, ns, ND, &[scores]).expect("shape builds")
    };
    println!(
        "{tag} exp: frac {}, LB {}, HB {}, span {}, RT {rt}, qb {REQ_QB}, dmb {REQ_DMB}",
        ex.frac, ex.lb, ex.hb, ex.span
    );
    {
        let (mut un, mut hip, mut tail, mut umax) = (0usize, 0usize, 0usize, 0u64);
        for (&blk, bw) in ex.blocks().iter().zip(&ew.heads[0].blocks) {
            let mm = exp_prove::mask_col(blk);
            for x in 0..bw.lo.len() {
                if mm[x] != B::from(0u64) {
                    continue;
                }
                un += 1;
                hip += (bw.hi[x] > 0) as usize;
                tail += (bw.hi[x] == 0 && tab.t[bw.lo[x] as usize] == 0) as usize;
                umax = umax.max(bw.lo[x] + (bw.hi[x] << ex.lb));
            }
        }
        println!(
            "{tag} cells: {un} unmasked, {hip} with hi > 0, {tail} in the TabExp zero tail (hi = 0), max u = 2^{:.2}",
            (umax as f64).log2()
        );
    }
    // av: V' small, z = e V' exactly (e from the honest witness).
    let (mut av, mut fz) = {
        let vp: Vec<i64> = (0..s * w).map(|t| rnd_i(9, t as u64, 5)).collect();
        let e_dense: Vec<u64> = exp_prove::dense_e(&ex, &ew.heads[0])
            .iter()
            .map(|&b| canon(b))
            .collect();
        let mut z = vec![0i128; s * w];
        for i in 0..s {
            for kk in 0..s {
                let e = e_dense[kk + s * i] as i128;
                if e != 0 {
                    for j in 0..w {
                        z[j + w * i] += e * vp[j + w * kk] as i128;
                    }
                }
            }
        }
        let av = GAv {
            nc: ND,
            e: e_dense.iter().map(|&v| C::from(v)).collect(),
            v4: vp.iter().map(|&v| embed::<C>(4 * v as i128)).collect(),
        };
        (av, z)
    };
    let ri = ReqInst {
        p: ReqParams {
            head: 0,
            out_frac: 20,
            num_frac: 22,
            dmb: REQ_DMB,
            qb: REQ_QB,
            n_vars: (ns + ND) as u32,
            order: REQ_ORDER_AVN,
            form: REQ_FORM_H,
        },
        row_vars: ns as u32,
        d: ex.d_rows(0),
    };
    let blocks = ex.blocks();
    let ex_frac = ex.frac;
    let st = LayerStmt {
        layer: 0,
        rt,
        policy: 0,
        casts,
        reqs: vec![ri],
        exp: Some(ex),
        c2p: false,
        version: zkml_verifier::fasr_next::STMT_V2,
    };
    // The units below run in rf1_order: requant, exp, q_roped, k.
    use crate::fasr_next::cast_exact::Unit as U;
    assert_eq!(rf1_order(&st), [U::Req(0), U::Exp(0), U::Cast(0), U::Cast(1)]);
    // The tamper.
    let mut named = String::from("honest");
    match what {
        What::Honest => {}
        What::ExpIndex => {
            let mut found = None;
            'outer: for (b, &blk) in blocks.iter().enumerate() {
                let bw = &ew.heads[0].blocks[b];
                let mm = exp_prove::mask_col(blk);
                for x in 0..bw.lo.len() {
                    if mm[x] != B::from(0u64) || bw.att[x] != 0 || bw.hi[x] != 0 {
                        continue;
                    }
                    for bit in [3u32, 4, 5, 2, 1] {
                        let lo2 = bw.lo[x] ^ (1 << bit);
                        if tab.t[lo2 as usize] != tab.t[bw.lo[x] as usize] {
                            found = Some((b, x, bit));
                            break 'outer;
                        }
                    }
                }
            }
            let (b, x, bit) = found.expect("an unmasked att = 0, hi = 0 cell where TabExp moves");
            let bw = &mut ew.heads[0].blocks[b];
            let (lo, lo2) = (bw.lo[x], bw.lo[x] ^ (1 << bit));
            named = format!(
                "block {b} cell {x}: lo {lo} -> {lo2} (bit {bit}), TabExp {} -> {}, A kept",
                tab.t[lo as usize], tab.t[lo2 as usize]
            );
            bw.lo[x] = lo2;
        }
        What::ExpR2 => {
            let found = blocks.iter().enumerate().find_map(|(b, &blk)| {
                let bw = &ew.heads[0].blocks[b];
                let mm = exp_prove::mask_col(blk);
                (0..bw.lo.len())
                    .find(|&x| {
                        mm[x] == B::from(0u64)
                            && bw.att[x] == 0
                            && bw.hi[x] > 0
                            && tab.t[(bw.lo[x] ^ 1) as usize] == tab.t[bw.lo[x] as usize]
                    })
                    .map(|x| (b, x))
            });
            let (b, x) = found.expect("an unmasked att = 0, hi > 0 cell (R2)");
            let bw = &mut ew.heads[0].blocks[b];
            let (lo, hi) = (bw.lo[x], bw.hi[x]);
            named = format!(
                "block {b} cell {x}: lo {lo} -> {} (bit 0), hi {hi}, TabExp {} = {}, A refit",
                lo ^ 1,
                tab.t[lo as usize],
                tab.t[(lo ^ 1) as usize]
            );
            bw.lo[x] = lo ^ 1;
            bw.a[x] = B::from(tab.t[(lo ^ 1) as usize]);
        }
        What::ReqZ => {
            let ri = &st.reqs[0];
            let q = |z: i128, d: u64| {
                let (sg, m) = honest_sigma_m(z, d);
                (1 - 2 * sg as i128) * m as i128
            };
            let x = (0..fz.len())
                .find(|&x| q(fz[x] + 1, ri.d[x >> ND]) == q(fz[x], ri.d[x >> ND]))
                .unwrap();
            named = format!("z[{x}] {} -> {} (D = {})", fz[x], fz[x] + 1, ri.d[x >> ND]);
            fz[x] += 1;
        }
        What::CastW => {
            let c = &st.casts[0];
            let x = (0..cw[0].len())
                .find(|&x| c.table.codes_of(cw[0][x] + 1) == c.table.codes_of(cw[0][x]))
                .unwrap();
            named = format!("q_roped w[{x}] {} -> {}, code kept", cw[0][x], cw[0][x] + 1);
            cw[0][x] += 1;
        }
    }
    drop(tab);
    let wits: Vec<CastWitness> = cw
        .into_iter()
        .zip(codes)
        .map(|(ws, cs)| CastWitness {
            w: ws.iter().map(|&v| embed_i128(v)).collect(),
            codes: cs,
            leg_codes: None,
        })
        .collect();
    let rws = {
        let ri = &st.reqs[0];
        vec![req_witness(ri, rt, &fz, &ri.d, &|_, z, d| honest_sigma_m(z, d))]
    };
    drop(fz);
    // The wo matmul's claim on q (harness input), from the requant witness.
    let rcl = {
        let ri = &st.reqs[0];
        let rw = &rws[0];
        let r_out = pts(200, ri.n());
        let two_s = pow2::<C>(rt as i64);
        let q: Vec<C> = (0..1usize << ri.n())
            .map(|x| {
                let c = |k: usize| C::from_base(rw.cols[k][x]);
                (C::from(1u64) - c(0) - c(0)) * (c(1) + two_s * c(2))
            })
            .collect();
        CastClaim {
            y: pow2::<C>(-(ri.p.out_frac as i64)) * mle(&q, &r_out),
            r_out,
        }
    };
    let mats = g_mats_qk::<C>(ns, ex_frac, &qi, &ki);
    let unit_inv = g_qk_unit::<C>(ex_frac).inverse().unwrap();
    let eat = |b: usize, c: &EvalClaim<C>| g_consume(ns, blocks[b], c);
    let inv_f = pow2::<C>(-(FR as i64));
    let qv: Vec<C> = qi.iter().map(|&v| embed::<C>(v as i128)).collect();
    let kvv: Vec<C> = ki.iter().map(|&v| embed::<C>(v as i128)).collect();
    drop((qi, ki));
    println!("{tag} {what:?}: {named}; inputs {:.1} s", t0.elapsed().as_secs_f64());

    // ---- prover, R-f (1) order
    let t1 = std::time::Instant::now();
    let mut ph = phase1_x(&st, &wits, &rws, Some(&ew));
    let mut pch = chain_for(C::FIELD_ID, 0);
    absorb_p2(&st, &ph, &mut pch);
    let mut smp: Vec<GMm<C>> = Vec::new();
    let mut prp: Vec<ProdProof<C>> = Vec::new();
    let (avp, jq, jk, pr) = {
        let mut lp = LayerP::begin(&st, &mut ph, &wits, &rws, Some(&ew), Cheat::default(), &mut pch);
        let q5 = lp.req(0, &rcl, &mut pch);
        let (avp, kpt) = g_prove_av(&av, ns, &q5, &mut pch);
        // g_verify_av only reads av.v4; free the 16M-entry av.e before FT peak.
        av.e = Vec::new();
        let ecl = CastClaim {
            r_out: kpt.iter().chain(q5.point.split_at(ND).1).copied().collect(),
            y: avp.a_final,
        };
        let (mut qc, mut kc) = (Vec::new(), Vec::new());
        {
            let mut hook = |b: usize, c: &EvalClaim<C>, ch: &mut dyn FsChain| {
                let mut ch = ch;
                let p = g_prove_mm_bm(&mats, ns, &eat(b, c), bm, &mut ch);
                absorb_ext(&mut ch, SC_FINALS, &[p.a_final, p.b_final]);
                let cl = eat(b, c);
                let (r_j, r_i) = cl.point.split_at(ns);
                let kpt = &p.kpt;
                qc.push(EvalClaim {
                    point: kpt.iter().chain(r_i).copied().collect(),
                    value: p.a_final,
                });
                kc.push(EvalClaim {
                    point: kpt.iter().chain(r_j).copied().collect(),
                    value: p.b_final * unit_inv,
                });
                smp.push(p);
            };
            lp.exp_head(0, &ecl, &mut pch, &mut hook);
        }
        drop(mats);
        let (jq, qj) = prove_join_fit(&qc, &qv, bm == Bm::ShiftFinalQ, &mut pch);
        drop(qv);
        let c6 = lp.cast(0, &CastClaim { r_out: qj.point.clone(), y: qj.value * inv_f }, &mut pch);
        prp.push(prove_prod(&prods[0], &c6, cp::Mm::Honest, &mut pch));
        let (jk, kj) = prove_join_fit(&kc, &kvv, bm == Bm::ShiftFinalK, &mut pch);
        drop(kvv);
        let c6 = lp.cast(1, &CastClaim { r_out: kj.point.clone(), y: kj.value * inv_f }, &mut pch);
        prp.push(prove_prod(&prods[1], &c6, cp::Mm::Honest, &mut pch));
        (avp, jq, jk, lp.finish(&mut pch))
    };
    println!("{tag} {what:?}: prove {:.1} s", t1.elapsed().as_secs_f64());
    let (p_digest, mark) = (pch.digest(), (ph.oracle.log.len(), ph.oracle.claims.len()));
    HeadProved { tag, what, bm, ns, st, ph, pr, av, rcl, avp, smp, jq, jk, prods, prp, unit_inv, blocks, inv_f, p_digest, mark }
}

impl<C: ChallengeField> HeadProved<C> {
    /// The verifier of the chain, with the kill of `what` and `bm` when `kill`.
    pub(super) fn verify(&mut self, kill: bool) -> Result<(), String> {
    let HeadProved { tag, what, bm, ns, st, ph, pr, av, rcl, avp, smp, jq, jk, prods, prp, unit_inv, blocks, inv_f, p_digest, mark } = self;
    let (what, bm, ns, unit_inv, inv_f) = (*what, *bm, *ns, *unit_inv, *inv_f);
    ph.oracle.log.truncate(mark.0);
    ph.oracle.claims.truncate(mark.1);
    let eat = |b: usize, c: &EvalClaim<C>| g_consume(ns, blocks[b], c);
    // ---- verifier, same order, one chain
    let t2 = std::time::Instant::now();
    let mut vch = RecordingChain::new(chain_for(C::FIELD_ID, 0));
    absorb_p2(&st, &ph, &mut vch);
    let mut why: Option<String> = None;
    let mut events: Vec<String> = Vec::new();
    let r = (|| {
        let mut v = LayerV::begin(&st, &pr, &mut vch)?;
        let q5 = v.req(0, &rcl, &mut ph.oracle)?;
        events.push("req 0".into());
        let r = {
            let _off = (kill && what == What::ReqZ).then(|| mutate(Site::ScRoundSum));
            let mut ch = v.chain();
            let mut cc = Count(&mut ch, 0);
            g_verify_av(&av, ns, &q5, &avp, &mut cc).map_err(|e| (e, cc.1))
        };
        let ecl = match r {
            Ok(c) => c,
            Err((e, n)) => {
                why = Some(format!("av matmul of head 0: {e}, round {}", n.saturating_sub(1)));
                return None;
            }
        };
        events.push("av 0".into());
        let (mut qc, mut kc) = (Vec::new(), Vec::new());
        let mut ks = 0usize;
        let mut hook = |b: usize, c: &EvalClaim<C>, ch: &mut dyn FsChain| {
            let mut ch = ch;
            let off = kill && bm == Bm::Honest && matches!(what, What::ExpIndex | What::ExpR2);
            let _off = off.then(|| mutate(Site::ScRoundSum));
            let skip = kill && bm == Bm::Shift;
            let r = verify_scores_k(ns, b, &eat(b, c), &smp[ks], unit_inv, skip, &mut ch);
            ks += 1;
            match r {
                Ok((q, k)) => {
                    qc.push(q);
                    kc.push(k);
                    events.push(format!("E2-E5 + scores mm (0, {b})"));
                    Some(())
                }
                Err(e) => {
                    why = Some(e);
                    None
                }
            }
        };
        v.exp_head(0, &ecl, &mut ph.oracle, &mut hook)?;
        if qc.len() != blocks.len() {
            why = Some("a block without its scores matmul".into());
            return None;
        }
        let cast_unit = |v: &mut LayerV<'_, C, _>,
                         i: usize,
                         cls: &[EvalClaim<C>],
                         jp: &JoinProof<C>,
                         oracle: &mut Oracle,
                         why: &mut Option<String>,
                         events: &mut Vec<String>| {
            let j = match verify_join(cls, jp, &mut v.chain()) {
                Ok(j) => j,
                Err(e) => {
                    *why = Some(format!("{} join: {e}", ["q", "k"][i]));
                    return None;
                }
            };
            events.push(format!("{} join", ["q", "k"][i]));
            let cl = CastClaim {
                r_out: j.point.clone(),
                y: j.value * inv_f,
            };
            let c6 = v.cast(i, &cl, oracle)?;
            events.push(format!("{} cast", ["q_roped", "k"][i]));
            let r = {
                let _off = (kill && what == What::CastW).then(|| mutate(Site::ScRoundSum));
                let mut ch = v.chain();
                let mut cc = Count(&mut ch, 0);
                verify_prod(&prods[i], &c6, &prp[i], &mut cc).map_err(|e| (e, cc.1))
            };
            if let Err((e, n)) = r {
                let nm = ["q_roped", "k"][i];
                *why = Some(format!("producer of cast {i} ({nm}): {e}, round {}", n.saturating_sub(1)));
                return None;
            }
            events.push(format!("{} producer", ["q_roped", "k"][i]));
            Some(())
        };
        cast_unit(&mut v, 0, &qc, &jq, &mut ph.oracle, &mut why, &mut events)?;
        cast_unit(&mut v, 1, &kc, &jk, &mut ph.oracle, &mut why, &mut events)?;
        let fit_final = matches!(bm, Bm::ShiftFinalQ | Bm::ShiftFinalK);
        let _off = (kill && fit_final).then(|| mutate(Site::ScRoundSum));
        let out = v.finish(&mut ph.oracle);
        if out.is_none() {
            why = Some(format!("epilogue {:?} ({})", last_reject(), last_tags(&vch.events)));
        }
        out
    })();
    println!(
        "{tag} {what:?}: verify {:.1} s; order {}",
        t2.elapsed().as_secs_f64(),
        events.join(", ")
    );
    match r {
        Some(_) => {
            assert_eq!(*p_digest, vch.digest(), "chain transcripts agree");
            assert_eq!(events.len(), 2 + blocks.len() + 6, "every unit and binder ran");
            Ok(())
        }
        None => Err(why.unwrap_or_else(|| format!("slice {:?} ({})", last_reject(), last_tags(&vch.events)))),
    }
    }
}

/// A [`HeadProved`] at GF(p^2) (`k = 2`) or GF(p^3) (`k = 3`).
enum AnyHead {
    K3(HeadProved<crate::fasr_next::field::gl3::Gl3>),
    K2(HeadProved<E>),
}

impl AnyHead {
    fn prove(at: &At, what: What, bm: Bm, k3: bool) -> Self {
        if k3 {
            AnyHead::K3(head_chain_prove::<crate::fasr_next::field::gl3::Gl3>(at, what, bm))
        } else {
            AnyHead::K2(head_chain_prove::<E>(at, what, bm))
        }
    }

    fn verify(&mut self, kill: bool) -> Result<(), String> {
        match self {
            AnyHead::K3(h) => h.verify(kill),
            AnyHead::K2(h) => h.verify(kill),
        }
    }
}

/// The 4 forgery classes of [`head_chain_classes_sel`]; unit 0 also runs honest.
const HEAD_CHAIN_UNITS: [What; 4] = [What::ExpIndex, What::ExpR2, What::ReqZ, What::CastW];

/// Honest accept (when `only` is `None` or `Some(0)`), and the selected (or
/// all) composed-critical forgeries with their kills.
fn head_chain_classes_sel(at: &At, k3: bool, only: Option<usize>) -> Vec<String> {
    let kk = if k3 { " (k = 3)" } else { "" };
    let tag = format!("S{}", 1usize << at.ns);
    let mut fails = Vec::new();
    if only.map_or(true, |u| u == 0) {
        let r = AnyHead::prove(at, What::Honest, Bm::Honest, k3).verify(false);
        println!("{tag} RESULT honest{kk}: {r:?}");
        if r.is_err() {
            fails.push("honest".to_string());
        }
    }
    type Ok_ = fn(&str) -> bool;
    let cases: [(What, &str, Ok_, &str, Ok_); 4] = [
        (
            What::ExpIndex,
            "scores matmul round 0",
            |e| e.starts_with("block (h 0, b ") && e.ends_with("Some(ScRoundSum) in round 0 of the scores matmul"),
            "a 2nd defence refuses: the slice X7 TabExp DS (tag ls/ip_batch)",
            |e| {
                e.starts_with("slice Some(ScRoundSum) (last absorb sc/round, last squeeze ls/ip_batch")
                    || e.starts_with("epilogue Some(ScRoundSum) (last absorb sc/round, last squeeze ls/ip_batch")
            },
        ),
        (
            What::ExpR2,
            "scores matmul round 0",
            |e| e.starts_with("block (h 0, b ") && e.ends_with("Some(ScRoundSum) in round 0 of the scores matmul"),
            "the layer accepts (the scores matmul is the only defence)",
            |e| e == "ACCEPT",
        ),
        (
            What::ReqZ,
            "av matmul round 0",
            |e| e == "av matmul of head 0: Some(ScRoundSum) in the av matmul rounds, round 0",
            "the layer accepts (the av matmul is the only defence)",
            |e| e == "ACCEPT",
        ),
        (
            What::CastW,
            "producer matmul of the q_roped cast, round 0",
            |e| e == "producer of cast 0 (q_roped): Some(ScRoundSum) in the producer matmul rounds, round 0",
            "the layer accepts (the producer is the only defence)",
            |e| e == "ACCEPT",
        ),
    ];
    let mut ran = 0usize;
    for (ui, (what, site, ok, kwant, kok)) in cases.into_iter().enumerate() {
        assert_eq!(what, HEAD_CHAIN_UNITS[ui]);
        if only.is_some_and(|u| u != ui) {
            continue;
        }
        ran += 1;
        // The kill never changes the prover: 1 proof, the verifier runs twice.
        let mut hp = AnyHead::prove(at, what, Bm::Honest, k3);
        let r = hp.verify(false);
        let v = match &r {
            Err(e) if ok(e) => format!("REJECTED at {e}"),
            Ok(()) => "ACCEPTED".to_string(),
            Err(e) => format!("NOT AT THE EXPECTED SITE ({site}): {e}"),
        };
        println!("FORGERY {tag} head chain {what:?}{kk} (expected: {site}): {v}");
        let k = hp.verify(true);
        let kv = match &k {
            Ok(()) => "ACCEPT".to_string(),
            Err(e) => e.clone(),
        };
        let okk = kok(&kv);
        println!(
            "KILL {tag} head chain {what:?}{kk}, its binder's round sums off: {} [{kv}]",
            if okk { kwant } else { "UNEXPECTED" }
        );
        if !v.starts_with("REJECTED") || !okk {
            fails.push(format!("{what:?}"));
        }
    }
    assert_eq!(ran, if only.is_some() { 1 } else { HEAD_CHAIN_UNITS.len() });
    println!("{tag} HEAD CHAIN RESULT{kk} fails={} {fails:?}", fails.len());
    fails
}

fn head_chain_classes(at: &At, k3: bool) -> Vec<String> {
    head_chain_classes_sel(at, k3, None)
}

/// ExpIndex with the scores binder's round sums off AND every other
/// `ScRoundSum` (the slice X7 TabExp DS) off: the layer must accept, so the
/// 2 named defences are the only ones.
fn head_chain_expindex_double_kill(at: &At, k3: bool) -> Vec<String> {
    let kk = if k3 { " (k = 3)" } else { "" };
    let tag = format!("S{}", 1usize << at.ns);
    let _all = mutate(Site::ScRoundSum);
    let r = if k3 {
        head_chain_at::<crate::fasr_next::field::gl3::Gl3>(at, What::ExpIndex, true)
    } else {
        head_chain_at::<E>(at, What::ExpIndex, true)
    };
    let kv = match &r {
        Ok(()) => "ACCEPT".to_string(),
        Err(e) => e.clone(),
    };
    println!(
        "KILL {tag} head chain ExpIndex{kk}, its binder's round sums off and the slice TabExp DS off: {} [{kv}]",
        if r.is_ok() { "the layer accepts (these 2 are the only defences)" } else { "UNEXPECTED" }
    );
    if r.is_ok() { vec![] } else { vec!["ExpIndex double kill".to_string()] }
}

#[test]
#[ignore = "about 1 min in a debug build"]
fn head_chain_smoke_expindex_double_kill() {
    let fails = head_chain_expindex_double_kill(&SMOKE, false);
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
#[ignore = "box: S = 4096 at production parameters"]
fn head_s4096_expindex_double_kill() {
    let mut fails = head_chain_expindex_double_kill(&PROD, false);
    if std::env::var_os("FASR_D2_K3").is_some() {
        fails.extend(head_chain_expindex_double_kill(&PROD, true));
    }
    assert!(fails.is_empty(), "{fails:?}");
}

/// The 3 binder modes of [`head_chain_bm_classes_sel`].
const HEAD_BM_UNITS: [Bm; 3] = [Bm::Shift, Bm::ShiftFinalQ, Bm::ShiftFinalK];

/// The R2 forgery (a false E5 claim only the scores matmul sees) against
/// the binder modes: `Shift` refused at the scores matmul final product;
/// `ShiftFinalQ` and `ShiftFinalK` carry the false score into `Q` or `K`
/// through fitted joins, so a cast gets a false claim, refused in the
/// epilogue at round 0 of the fp8 casts' X7 IP DS. Each with its kill.
fn head_chain_bm_classes_sel(at: &At, k3: bool, only: Option<usize>) -> Vec<String> {
    let kk = if k3 { " (k = 3)" } else { "" };
    let tag = format!("S{}", 1usize << at.ns);
    let mut fails = Vec::new();
    type Ok_ = fn(&str) -> bool;
    let ip0: Ok_ = |e| e.starts_with("epilogue Some(ScRoundSum) (last absorb sc/round, last squeeze sc/slot_point");
    let cases: [(Bm, &str, Ok_, &str); 3] = [
        (
            Bm::Shift,
            "scores matmul final product",
            |e| e.starts_with("block (h 0, b ") && e.ends_with("): scores matmul final product"),
            "the final product check off: the layer accepts (the only defence)",
        ),
        (
            Bm::ShiftFinalQ,
            "epilogue, round 0 of the fp8 X7 IP DS (q_roped claim)",
            ip0,
            "the epilogue round sums off: the layer accepts (the only defence)",
        ),
        (
            Bm::ShiftFinalK,
            "epilogue, round 0 of the fp8 X7 IP DS (k claim)",
            ip0,
            "the epilogue round sums off: the layer accepts (the only defence)",
        ),
    ];
    let mut ran = 0usize;
    for (ui, (bm, site, ok, kwant)) in cases.into_iter().enumerate() {
        assert_eq!(bm, HEAD_BM_UNITS[ui]);
        if only.is_some_and(|u| u != ui) {
            continue;
        }
        ran += 1;
        // The kill never changes the prover: 1 proof, the verifier runs twice.
        let mut hp = AnyHead::prove(at, What::ExpR2, bm, k3);
        let r = hp.verify(false);
        let v = match &r {
            Err(e) if ok(e) => format!("REJECTED at {e}"),
            Ok(()) => "ACCEPTED".to_string(),
            Err(e) => format!("NOT AT THE EXPECTED SITE ({site}): {e}"),
        };
        println!("FORGERY {tag} head chain ExpR2 binder {bm:?}{kk} (expected: {site}): {v}");
        let k = hp.verify(true);
        let kv = match &k {
            Ok(()) => "ACCEPT".to_string(),
            Err(e) => e.clone(),
        };
        let okk = kv == "ACCEPT";
        println!(
            "KILL {tag} head chain ExpR2 binder {bm:?}{kk}: {} [{kv}]",
            if okk { kwant } else { "UNEXPECTED" }
        );
        if !v.starts_with("REJECTED") || !okk {
            fails.push(format!("{bm:?}"));
        }
    }
    assert_eq!(ran, if only.is_some() { 1 } else { HEAD_BM_UNITS.len() });
    println!("{tag} HEAD CHAIN BINDER MODES RESULT{kk} fails={} {fails:?}", fails.len());
    fails
}

fn head_chain_bm_classes(at: &At, k3: bool) -> Vec<String> {
    head_chain_bm_classes_sel(at, k3, None)
}

#[test]
#[ignore = "about 2 min in a debug build"]
fn head_chain_smoke_binder_modes() {
    let mut fails = head_chain_bm_classes(&SMOKE, false);
    fails.extend(head_chain_bm_classes(&SMOKE, true));
    assert!(fails.is_empty(), "{fails:?}");
}

fn head_s4096_bm_unit(unit: usize) {
    let mut fails = head_chain_bm_classes_sel(&PROD, false, Some(unit));
    if std::env::var_os("FASR_D2_K3").is_some() {
        fails.extend(head_chain_bm_classes_sel(&PROD, true, Some(unit)));
    }
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
#[ignore = "box: S = 4096 at production parameters, binder modes"]
fn head_s4096_binder_modes_0_shift() {
    head_s4096_bm_unit(0);
}

#[test]
#[ignore = "box: S = 4096 at production parameters, binder modes"]
fn head_s4096_binder_modes_1_shift_final_q() {
    head_s4096_bm_unit(1);
}

#[test]
#[ignore = "box: S = 4096 at production parameters, binder modes"]
fn head_s4096_binder_modes_2_shift_final_k() {
    head_s4096_bm_unit(2);
}

#[test]
#[ignore = "about 4 min in a debug build"]
fn head_chain_smoke_in_rf1_order_with_joins_and_casts() {
    let mut fails = head_chain_classes(&SMOKE, false);
    fails.extend(head_chain_classes(&SMOKE, true));
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
fn head_s4096_split_tables_cover_all_classes_and_binder_modes() {
    assert_eq!(HEAD_CHAIN_UNITS, [What::ExpIndex, What::ExpR2, What::ReqZ, What::CastW]);
    assert_eq!(HEAD_BM_UNITS, [Bm::Shift, Bm::ShiftFinalQ, Bm::ShiftFinalK]);
    assert_eq!(INDEX_RG_K3_UNITS.len(), 4);
}

#[test]
#[ignore = "box: S = 4096 at production parameters"]
fn head_s4096_rf1_order_0_honest_and_exp_index() {
    let fails = head_chain_classes_sel(&PROD, false, Some(0));
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
#[ignore = "box: S = 4096 at production parameters"]
fn head_s4096_rf1_order_1_exp_r2() {
    let fails = head_chain_classes_sel(&PROD, false, Some(1));
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
#[ignore = "box: S = 4096 at production parameters"]
fn head_s4096_rf1_order_2_req_z() {
    let fails = head_chain_classes_sel(&PROD, false, Some(2));
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
#[ignore = "box: S = 4096 at production parameters"]
fn head_s4096_rf1_order_3_cast_w() {
    let fails = head_chain_classes_sel(&PROD, false, Some(3));
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
#[ignore = "box: S = 4096 at production parameters, k = 3"]
fn head_s4096_k3_rf1_order_0_honest_and_exp_index() {
    let fails = head_chain_classes_sel(&PROD, true, Some(0));
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
#[ignore = "box: S = 4096 at production parameters, k = 3"]
fn head_s4096_k3_rf1_order_1_exp_r2() {
    let fails = head_chain_classes_sel(&PROD, true, Some(1));
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
#[ignore = "box: S = 4096 at production parameters, k = 3"]
fn head_s4096_k3_rf1_order_2_req_z() {
    let fails = head_chain_classes_sel(&PROD, true, Some(2));
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
#[ignore = "box: S = 4096 at production parameters, k = 3"]
fn head_s4096_k3_rf1_order_3_cast_w() {
    let fails = head_chain_classes_sel(&PROD, true, Some(3));
    assert!(fails.is_empty(), "{fails:?}");
}

// ---- the EXPC index and R-g classes at k = 3

/// A selector `Q` (identity) and `K^T` = scaled scores of head `h`, at `C`.
fn g_mats_selector<C: ChallengeField>(s: &Shape, h: usize) -> GMats<C> {
    let sz = 1usize << s.ns;
    let w = 1usize << ND;
    assert!(s.nd == ND && s.ns <= ND, "selector shape");
    let unit = g_qk_unit::<C>(s.f);
    let mut q = vec![C::zero(); sz * w];
    for i in 0..sz {
        q[i + w * i] = C::one();
    }
    let mut kt = vec![C::zero(); w * sz];
    for k in 0..sz {
        for j in 0..sz {
            kt[j + sz * k] = embed::<C>(s.scores[h][k * sz + j] as i128) * unit;
        }
    }
    GMats { q, kt }
}

/// The exp unit of `s` (witness `ew`) on the composed layer at field `C`:
/// per block the consumer (form `e5`) and D2's scores matmul of `mats[h]`,
/// whose operand claims the verifier checks (as `mm_d2_one`). `kill`: the
/// matmul's round sums off. `Err` names the refusal.
fn exp_unit_at<C: ChallengeField>(
    s: &Shape,
    ew: &ExpWitness,
    mats: &[GMats<C>],
    e5: E5,
    kill: bool,
) -> Result<(), String> {
    exp_unit_prove(s, ew, mats, e5).verify(kill)
}

/// The consumer's claim of block `b` from the exp claim `c` (form `e5`).
fn exp_unit_form<C: ChallengeField>(s: &Shape, e5: E5, b: usize, c: &EvalClaim<C>) -> EvalClaim<C> {
    let blocks = s.st.exp.as_ref().unwrap().blocks();
    let mm = mask_mle(blocks[b], &c.point);
    let no_mask = c.value + pow2::<C>(M26 as i64) * mm;
    let value = match e5 {
        E5::V5 => c.value,
        E5::NoMask => no_mask,
        E5::Bracket => no_mask * pow2::<C>(s.f as i64),
    };
    g_consume(s.ns, blocks[b], &EvalClaim { point: c.point.clone(), value })
}

/// What the prover of [`exp_unit_at`] leaves for the verifier. The prover
/// never reads `kill` (the kill `mutate` is made inside the verifier hook),
/// so a forgery and its kill share 1 proof and the verifier runs twice, the
/// oracle reset to its post-prover `log` and `claims` before each verify.
struct ExpUnitProved<'a, C: ChallengeField> {
    s: &'a Shape,
    mats: &'a [GMats<C>],
    e5: E5,
    claims: Vec<CastClaim<C>>,
    ph: Phase1,
    proof: LayerProof<C>,
    proofs: Vec<GMm<C>>,
    p_digest: [u8; 32],
    mark: (usize, usize),
}

fn exp_unit_prove<'a, C: ChallengeField>(
    s: &'a Shape,
    ew: &ExpWitness,
    mats: &'a [GMats<C>],
    e5: E5,
) -> ExpUnitProved<'a, C> {
    let (st, ns) = (&s.st, s.ns);
    let ex = st.exp.as_ref().unwrap();
    let claims = exp_claims::<C>(ex, ew);
    let form = |b: usize, c: &EvalClaim<C>| exp_unit_form::<C>(s, e5, b, c);
    let mut ph = phase1_x(st, &[], &[], Some(ew));
    let mut pch = chain_for(C::FIELD_ID, st.policy);
    absorb_p2(st, &ph, &mut pch);
    let mut proofs: Vec<GMm<C>> = Vec::new();
    let mut phook = |ev: BodyEvent<'_, C>, ch: &mut dyn FsChain| {
        if let BodyEvent::ExpBlock(h, b, c) = ev {
            let mut ch = ch;
            proofs.push(g_prove_mm(&mats[h], ns, &form(b, c), &mut ch));
        }
    };
    let proof = prove_layer_hooked(
        st,
        &mut ph,
        &[],
        &[],
        Some(ew),
        &[],
        &[],
        &claims,
        Cheat::default(),
        &mut pch,
        &mut phook,
    );
    let (p_digest, mark) = (pch.digest(), (ph.oracle.log.len(), ph.oracle.claims.len()));
    ExpUnitProved { s, mats, e5, claims, ph, proof, proofs, p_digest, mark }
}

impl<C: ChallengeField> ExpUnitProved<'_, C> {
    /// `kill`: the scores matmul's round sums off.
    fn verify(&mut self, kill: bool) -> Result<(), String> {
        let ExpUnitProved { s, mats, e5, claims, ph, proof, proofs, p_digest, mark } = self;
        let (s, mats, e5) = (*s, *mats, *e5);
        ph.oracle.log.truncate(mark.0);
        ph.oracle.claims.truncate(mark.1);
        let (st, ns) = (&s.st, s.ns);
        let form = |b: usize, c: &EvalClaim<C>| exp_unit_form::<C>(s, e5, b, c);
        let mut vch = RecordingChain::new(chain_for(C::FIELD_ID, st.policy));
        absorb_p2(st, ph, &mut vch);
        let (mut k, mut why) = (0usize, None::<String>);
        let mut vhook = |ev: BodyEvent<'_, C>, ch: &mut dyn FsChain| -> Option<()> {
            let BodyEvent::ExpBlock(h, b, c) = ev else {
                return Some(());
            };
            let cl = form(b, c);
            let pr = &proofs[k];
            k += 1;
            let _off = kill.then(|| mutate(Site::ScRoundSum));
            clear_reject();
            let mut ch = ch;
            let mut cc = Count(&mut ch, 0);
            let r = match verify_rounds(cl.value, ND, 2, &pr.rounds, &mut cc) {
                None => Err(format!(
                    "block (h {h}, b {b}): {:?} in round {} of the scores matmul",
                    last_reject(),
                    cc.1.saturating_sub(1)
                )),
                Some((kpt, want)) if want == pr.a_final * pr.b_final => {
                    let (r_j, r_i) = cl.point.split_at(ns);
                    let qa: Vec<C> = kpt.iter().chain(r_i).copied().collect();
                    let kb: Vec<C> = r_j.iter().chain(&kpt).copied().collect();
                    let m = &mats[h];
                    if mle(&m.q, &qa) != pr.a_final {
                        Err(format!("block (h {h}, b {b}): Q claim (operand oracle)"))
                    } else if mle(&m.kt, &kb) != pr.b_final {
                        Err(format!("block (h {h}, b {b}): K claim (operand oracle)"))
                    } else {
                        Ok(())
                    }
                }
                Some(_) => Err(format!("block (h {h}, b {b}): scores matmul final product")),
            };
            match r {
                Ok(()) => Some(()),
                Err(e) => {
                    why = Some(e);
                    None
                }
            }
        };
        clear_reject();
        let r = verify_layer_hooked(st, &[], &[], claims, proof, &mut vch, &mut ph.oracle, &mut vhook);
        match r {
            Some(_) => {
                assert_eq!(*p_digest, vch.digest(), "layer transcripts agree");
                Ok(())
            }
            None => Err(why.unwrap_or_else(|| format!("slice {:?} ({})", last_reject(), last_tags(&vch.events)))),
        }
    }
}

/// The 4 units of `full_layer_expc_index_rg_k3`: each unit runs <= 2 proves
/// and emits >= 1 FORGERY line (honest twins are paired with their forgeries).
const INDEX_RG_K3_UNITS: [&str; 4] = [
    "expc_agreement",
    "qk_zero_tail",
    "qk_hi_and_rg_bracket",
    "rg_nomask",
];

/// The EXPC index and R-g classes at k = 3 (each refused at round 0 of its
/// block's scores matmul; kill: that matmul's round sums off, then accept),
/// and their honest twins, for `unit` in `0..4`.
fn index_rg_k3_unit(unit: usize) -> Vec<String> {
    assert!(unit < INDEX_RG_K3_UNITS.len());
    type G = crate::fasr_next::field::gl3::Gl3;
    let k = kat();
    let (s, tab) = kat_shape(&k, "EXPC", None);
    let sel: Vec<GMats<G>> = vec![g_mats_selector::<G>(&s, 0)];
    let mut fails = Vec::new();
    let build_qk = |s: &Shape, tab: &d1::TabExp| -> (Shape, Vec<GMats<G>>, (usize, usize), (usize, usize)) {
        let cfg = tab.cfg;
        let sh = d1::ExpShape::new(cfg, s.nd, tab.lb).unwrap();
        let mut found = None;
        for seed in 1..400u64 {
            let (qi, ki) = qk_ints(seed, s.ns, s.nd);
            let sc = raw_scores(s.ns, s.nd, &qi, &ki);
            let Ok(hw) = d1::build_head(&sh, tab, s.ns, &sc) else {
                continue;
            };
            if let (Some(z), Some(hp)) = (cell_of(&hw, &tab.t, true), cell_of(&hw, &tab.t, false)) {
                println!("QK k = 3 seed {seed}");
                found = Some((sc, qi, ki, z, hp));
                break;
            }
        }
        let (sc, qi, ki, z, hp) = found.expect("a Q K^T shape with both cells");
        let q = build("QK", cfg, tab, s.ns, s.nd, vec![sc], vec![s.claims[0].r_out.clone()]).unwrap();
        let qm: Vec<GMats<G>> = vec![g_mats_qk::<G>(q.ns, q.f, &qi, &ki)];
        (q, qm, z, hp)
    };
    let check_case = |fails: &mut Vec<String>, name: &str, sh: &Shape, fw: ExpWitness, m: &Vec<GMats<G>>, e5: E5| {
        // The kill never changes the prover: 1 proof, the verifier runs twice.
        let mut up = exp_unit_prove::<G>(sh, &fw, m, e5);
        let r = up.verify(false);
        let ok = matches!(&r, Err(e) if e.starts_with("block (h 0, b ") && e.ends_with("in round 0 of the scores matmul"));
        let v = match &r {
            Err(e) if ok => format!("REJECTED at {e}"),
            Ok(()) => "ACCEPTED".into(),
            Err(e) => format!("NOT AT THE EXPECTED SITE (scores matmul round 0): {e}"),
        };
        println!("FORGERY {name} composed with the scores matmul (k = 3): {v}");
        let kr = up.verify(true);
        let okk = kr.is_ok();
        println!(
            "KILL {name} composed with the scores matmul (k = 3), its round sums off: {} [{kr:?}]",
            if okk { "the layer accepts (the scores matmul is the only defence)" } else { "UNEXPECTED" }
        );
        if !(ok && okk) {
            fails.push(name.to_string());
        }
    };
    match unit {
        0 => {
            drop(tab);
            let r = exp_unit_at::<G>(&s, &s.ew, &sel, E5::V5, false);
            println!("HONEST EXPC exp unit with the scores matmul (k = 3): {r:?}");
            if r.is_err() {
                fails.push("EXPC honest k = 3".to_string());
            }
            let cell = first_cell(&s);
            check_case(&mut fails, "EXPC agreement index tamper (A kept)", &s, flip_lo(&s, cell.0, cell.1, false), &sel, E5::V5);
        }
        1 => {
            let (q, qm, z, _) = build_qk(&s, &tab);
            drop((s, tab, sel));
            let r = exp_unit_at::<G>(&q, &q.ew, &qm, E5::V5, false);
            println!("HONEST QK exp unit with the scores matmul (k = 3): {r:?}");
            if r.is_err() {
                fails.push("QK honest k = 3".to_string());
            }
            check_case(&mut fails, "QK index tamper (zero tail, A kept)", &q, flip_lo(&q, z.0, z.1, false), &qm, E5::V5);
        }
        2 => {
            let (q, qm, _, hp) = build_qk(&s, &tab);
            drop(tab);
            check_case(&mut fails, "QK index tamper (hi > 0, A refit)", &q, flip_lo(&q, hp.0, hp.1, true), &qm, E5::V5);
            drop((q, qm));
            check_case(&mut fails, "EXPC R-g forgery Bracket", &s, s.ew.clone(), &sel, E5::Bracket);
        }
        3 => {
            drop(tab);
            check_case(&mut fails, "EXPC R-g forgery NoMask", &s, s.ew.clone(), &sel, E5::NoMask);
        }
        _ => unreachable!(),
    }
    fails
}

#[test]
#[ignore = "box: EXPC tables (2^25)"]
fn full_layer_expc_index_rg_k3_0_expc_agreement() {
    let fails = index_rg_k3_unit(0);
    println!("FULL EXPC INDEX R-g k = 3 unit 0 RESULT fails={} {fails:?}", fails.len());
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
#[ignore = "box: EXPC tables (2^25)"]
fn full_layer_expc_index_rg_k3_1_qk_zero_tail() {
    let fails = index_rg_k3_unit(1);
    println!("FULL EXPC INDEX R-g k = 3 unit 1 RESULT fails={} {fails:?}", fails.len());
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
#[ignore = "box: EXPC tables (2^25)"]
fn full_layer_expc_index_rg_k3_2_qk_hi_and_rg_bracket() {
    let fails = index_rg_k3_unit(2);
    println!("FULL EXPC INDEX R-g k = 3 unit 2 RESULT fails={} {fails:?}", fails.len());
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
#[ignore = "box: EXPC tables (2^25)"]
fn full_layer_expc_index_rg_k3_3_rg_nomask() {
    let fails = index_rg_k3_unit(3);
    println!("FULL EXPC INDEX R-g k = 3 unit 3 RESULT fails={} {fails:?}", fails.len());
    assert!(fails.is_empty(), "{fails:?}");
}

mod q22;
