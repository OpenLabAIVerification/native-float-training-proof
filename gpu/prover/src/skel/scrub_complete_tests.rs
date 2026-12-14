//! Completeness test of the host scrubs of secret witness data (SCRUB2, second author; credit: Deepak Buddha).
//! Written from the type definitions of trunk eb8cba17c4d5 and the spec of record, not from any item list.
//!
//! Each owner of host secrets is built with a planted nonzero word in EVERY word of EVERY vector it holds, to the
//! vector's capacity (the spare words too). The owner's own scrub runs. Then every word to capacity is read as
//! raw memory and must be 0. The list of vectors comes from an EXHAUSTIVE destructure of each type (no `..`
//! where the fields are visible), so a new field breaks the build of this file until its author decides
//! "secret (scrubbed)" or "public (not scrubbed)". The word reads happen only after the scrub call returned
//! (A4: the result does not depend on how the zero-writes are scheduled).
//!
//! Release-form: no debug counter is read. The order "scrub before the free" is seen by a spy owner whose own
//! `Drop` reads its words before its memory is freed.

use super::*;
use zkml_reduction::fasr_next::c2p::pcs::CommitCfg;
use zkml_reduction::fasr_next::exp::ExpLayer;
use zkml_reduction::fasr_next::harness::{ColSource, ExpBlockWit, ExpHeadWit, Oracle};
use zkml_reduction::fasr_next::requant::{ReqInst, N_ATOMS};
use zkml_reduction::skel::c2p_map::{Commitment, LayerMap};
use zkml_verifier::fasr_next::ReqParams;

/// Words of 1 chunk of `wipe::vec`; its parallel path starts at 2 chunks (capacity).
const CHUNK_WORDS: usize = 1 << 20;
/// A vector on the parallel path with a partial tail chunk: capacity 2^21 + 13,122.
const BIG_LEN: usize = 2 * CHUNK_WORDS + 12_345;
const BIG_EXTRA: usize = 777;
const NZ: u64 = 1 << 63;

/// 1 vector as the destructure reached it: raw base, length and capacity in words.
struct Plant {
    name: String,
    ptr: usize,
    len: usize,
    cap: usize,
}

fn vec_plant<T: Copy>(name: impl Into<String>, v: &Vec<T>) -> Plant {
    assert_eq!(std::mem::size_of::<T>(), 8, "SCRUB2 harness: 8-byte words only");
    Plant { name: name.into(), ptr: v.as_ptr() as usize, len: v.len(), cap: v.capacity() }
}

/// A vector of `len` words and `extra` spare words; every word to capacity is nonzero.
fn mk<T: Copy>(tag: u64, len: usize, extra: usize) -> Vec<T> {
    assert_eq!(std::mem::size_of::<T>(), 8, "SCRUB2 harness: 8-byte words only");
    let mut v: Vec<T> = Vec::with_capacity(len + extra);
    let cap = v.capacity();
    let p = v.as_mut_ptr() as *mut u64;
    for i in 0..cap {
        // SAFETY: i < capacity; plain 8-byte words that nobody reads as `T` (all bit patterns are valid for them).
        unsafe { p.add(i).write_volatile(NZ | (tag << 40) | (i as u64 & 0xff_ffff_ffff)) };
    }
    // SAFETY: `len <= cap` words were written above.
    unsafe { v.set_len(len) };
    v
}

/// Nonzero words of a vector, read to its capacity (raw volatile reads).
fn nonzero_words(p: &Plant) -> usize {
    // SAFETY: the owner is alive and holds `cap` words at `ptr`; the words were written by `mk` or by the scrub.
    (0..p.cap).filter(|&i| unsafe { (p.ptr as *const u64).add(i).read_volatile() } != 0).count()
}

/// Test inputs of varied length and spare capacity; each call plants a new tag.
struct Gen(u64);

impl Gen {
    fn small<T: Copy>(&mut self) -> Vec<T> {
        self.0 += 1;
        let t = self.0;
        mk(t, 1 + (t as usize * 37) % 211, 1 + (t as usize % 5) * 31)
    }
    /// Length 0 with spare capacity: the scrub must still reach the spare words.
    fn spare_only<T: Copy>(&mut self) -> Vec<T> {
        self.0 += 1;
        mk(self.0, 0, 5)
    }
    /// On the parallel path of `wipe::vec`, capacity not a multiple of the chunk.
    fn big<T: Copy>(&mut self) -> Vec<T> {
        self.0 += 1;
        let v = mk(self.0, BIG_LEN, BIG_EXTRA);
        assert!(v.capacity() >= 2 * CHUNK_WORDS && v.capacity() % CHUNK_WORDS != 0 && v.capacity() > v.len());
        v
    }
}

// ---- the exhaustive destructures: the list of vectors each scrub must reach ----

fn reach_exp(w: &ExpWitness) -> Vec<Plant> {
    // heads: the container of per-head witnesses; the secret words are in the vectors below.
    let ExpWitness { heads } = w;
    let mut out = Vec::new();
    for (h, head) in heads.iter().enumerate() {
        // smax: per-row score maximum of the head: secret witness of the exp site (only D_b is revealed, spec :249).
        // blocks: the container of block witnesses.
        let ExpHeadWit { smax, blocks } = head;
        out.push(vec_plant(format!("heads[{h}].smax"), smax));
        for (b, blk) in blocks.iter().enumerate() {
            // lo, hi: the split of the exp argument (committed, secret). att: attention values of the block (secret).
            // a, bz: the values the prover claims for TabExp o lo and Z0 o hi (secret witness).
            let ExpBlockWit { lo, hi, att, a, bz } = blk;
            out.push(vec_plant(format!("heads[{h}].blocks[{b}].lo"), lo));
            out.push(vec_plant(format!("heads[{h}].blocks[{b}].hi"), hi));
            out.push(vec_plant(format!("heads[{h}].blocks[{b}].att"), att));
            out.push(vec_plant(format!("heads[{h}].blocks[{b}].a"), a));
            out.push(vec_plant(format!("heads[{h}].blocks[{b}].bz"), bz));
        }
    }
    out
}

fn build_exp() -> ExpWitness {
    let mut g = Gen(1000);
    let mut heads = Vec::new();
    for h in 0..2 {
        let smax = if h == 1 { g.spare_only() } else { g.small() };
        let mut blocks = Vec::new();
        for b in 0..2 {
            let lo = if (h, b) == (0, 0) { g.big() } else { g.small() };
            blocks.push(ExpBlockWit { lo, hi: g.small(), att: g.small(), a: g.small(), bz: g.small() });
        }
        heads.push(ExpHeadWit { smax, blocks });
    }
    ExpWitness { heads }
}
/// 2 heads x (1 smax + 2 blocks x 5 columns).
const EXP_VECTORS: usize = 2 * (1 + 2 * 5);

fn reach_cast(ws: &Vec<CastWitness>) -> Vec<Plant> {
    let mut out = Vec::new();
    for (i, cw) in ws.iter().enumerate() {
        // w: the wide values the cast reads (secret). codes: the committed codes c (secret).
        // leg_codes: the row the prover reads L, H, SP, SN from, derived from the codes (secret); None when honest.
        let CastWitness { w, codes, leg_codes } = cw;
        out.push(vec_plant(format!("wits[{i}].w"), w));
        out.push(vec_plant(format!("wits[{i}].codes"), codes));
        if let Some(l) = leg_codes {
            out.push(vec_plant(format!("wits[{i}].leg_codes"), l));
        }
    }
    out
}

fn build_cast() -> Vec<CastWitness> {
    let mut g = Gen(2000);
    vec![
        CastWitness { w: g.big(), codes: g.small(), leg_codes: Some(g.small()) },
        CastWitness { w: g.small(), codes: g.small(), leg_codes: None },
        // The shape the prover makes for a site with no witness (full.rs: Vec::new() x2, None): capacity 0.
        CastWitness { w: Vec::new(), codes: Vec::new(), leg_codes: None },
        // The last element holds words: a scrub that skips the last element of the slice is seen.
        CastWitness { w: g.spare_only(), codes: g.spare_only(), leg_codes: Some(g.spare_only()) },
    ]
}
/// 3 + 2 + 2 + 3 vectors (the slots with leg_codes None hold none).
const CAST_VECTORS: usize = 10;

fn scrub_cast(v: &mut Vec<CastWitness>) {
    <[CastWitness] as Secret>::scrub(v.as_mut_slice())
}
fn zero_cast(v: &Vec<CastWitness>) -> bool {
    <[CastWitness] as Secret>::is_zero(v.as_slice())
}

fn reach_req(rs: &Vec<ReqWitness>) -> Vec<Plant> {
    let mut out = Vec::new();
    for (i, rw) in rs.iter().enumerate() {
        // cols: per element sigma, m_lo, m_hi, A'_lo, B'_lo, z of the requant head (secret witness).
        // d: the per-row divisor the prover uses; honest D_b is public (declared reveal, spec :249 and :4475),
        //    a forger's may differ; the trunk scrub wipes it anyway and this test keeps that.
        let ReqWitness { cols, d } = rw;
        for (j, c) in cols.iter().enumerate() {
            out.push(vec_plant(format!("rws[{i}].cols[{j}]"), c));
        }
        out.push(vec_plant(format!("rws[{i}].d"), d));
    }
    out
}

fn build_req() -> Vec<ReqWitness> {
    let mut g = Gen(3000);
    let mut r0 = ReqWitness { cols: Default::default(), d: g.small() };
    for (j, c) in r0.cols.iter_mut().enumerate() {
        *c = if j == 0 { g.big() } else if j == 3 { g.spare_only() } else { g.small() };
    }
    // The shape of a head with no witness: empty columns, a row divisor copy (full.rs: Default::default()).
    let r1 = ReqWitness { cols: Default::default(), d: g.small() };
    vec![r0, r1]
}
/// 2 witnesses x (N_ATOMS columns + d).
const REQ_VECTORS: usize = 2 * (N_ATOMS + 1);

fn scrub_req(v: &mut Vec<ReqWitness>) {
    <[ReqWitness] as Secret>::scrub(v.as_mut_slice())
}
fn zero_req(v: &Vec<ReqWitness>) -> bool {
    <[ReqWitness] as Secret>::is_zero(v.as_slice())
}

/// Phase1 from the root crate: only the public fields can be named (8 are private to zkml-reduction, which
/// scrubs them in `Phase1::drop`; their exhaustive pattern is in zkml-reduction's own test module).
fn reach_phase1(ph: &Phase1) -> Vec<Plant> {
    // oracle: the committed messages and C2' cells (secret in msgs and multi). roots: Merkle roots (public).
    // denom_at, hfracs_at, exp_ids: indices and ids into the public root list (public).
    let Phase1 { oracle, roots, denom_at, hfracs_at, exp_ids, .. } = ph;
    let _ = (roots, denom_at, hfracs_at, exp_ids);
    // msgs: stack messages, secret. log: opening log (id, hiding class, point length), public.
    // multi: C2' cells, secret. claims: (oracle, column) pairs asked, public. forge: a test hook, public.
    let Oracle { msgs, log, multi, claims, forge } = oracle;
    let _ = (log, claims, forge);
    let mut out = Vec::new();
    let mut ids: Vec<_> = msgs.keys().copied().collect();
    ids.sort_by_key(|k| format!("{k:?}"));
    for id in ids {
        out.push(vec_plant(format!("oracle.msgs[{id:?}]"), &msgs[&id].0));
    }
    let mut os: Vec<_> = multi.keys().copied().collect();
    os.sort();
    for o in os {
        out.push(vec_plant(format!("oracle.multi[{o}]"), &multi[&o]));
    }
    out
}

fn build_phase1() -> Phase1 {
    let mut g = Gen(4000);
    let mut oracle = Oracle::default();
    oracle.msgs.insert(CommitId::CastStack(0), (g.big(), 21));
    oracle.msgs.insert(CommitId::Mr, (g.small(), 4));
    oracle.msgs.insert(CommitId::Req(1), (g.spare_only(), 0));
    oracle.multi.insert(2, g.small());
    oracle.multi.insert(3, g.big());
    oracle.log.push((CommitId::Mr, true, 4));
    Phase1::from_parts(
        oracle,
        Vec::new(),
        None,
        None,
        vec![1, 2],
        vec![5; 3],
        ColSource::Host((Vec::new(), Vec::new())),
        ColSource::Host(Vec::new()),
        ColSource::Host(Vec::new()),
        None,
    )
    .expect("SCRUB2 harness: Phase1::from_parts")
}
/// 3 msgs + 2 multi.
const PHASE1_VECTORS: usize = 5;

fn scrub_phase1(p: &mut Phase1) {
    <Phase1 as Secret>::scrub(p)
}
fn zero_phase1(p: &Phase1) -> bool {
    <Phase1 as Secret>::is_zero(p)
}

fn reach_b1(s: &harness::B1Sim) -> Vec<Plant> {
    use zkml_reduction::cast_exact_ref::{b1::B1Cols, mlph::CastCols};
    let harness::B1Sim { cols, cc } = s;
    // n_c, n_b, f, f_lo: shape scalars (public). The 10 vectors are functions of mlp.h (private weights): secret.
    let B1Cols { n_c, n_b, f, f_lo, w, oh, sig, v, t, l0, l1, l2, p_hi, p_lo } = cols;
    let _ = (n_c, n_b, f, f_lo);
    // n_h, r, k: shape scalars (public). lo, hi, g1, g2, ell: cast columns of mlp.h, secret.
    let CastCols { n_h, r, k, lo, hi, g1, g2, ell } = cc;
    let _ = (n_h, r, k);
    let mut out = Vec::new();
    for (n, c) in [("w", w), ("oh", oh), ("sig", sig), ("v", v), ("t", t), ("l0", l0), ("l1", l1), ("l2", l2), ("p_hi", p_hi), ("p_lo", p_lo)] {
        out.push(vec_plant(format!("cols.{n}"), c));
    }
    for (n, c) in [("lo", lo), ("hi", hi)] {
        out.push(vec_plant(format!("cc.{n}"), c));
    }
    for (n, c) in [("g1", g1), ("g2", g2)] {
        out.push(vec_plant(format!("cc.{n}"), c));
    }
    for (j, c) in ell.iter().enumerate() {
        out.push(vec_plant(format!("cc.ell[{j}]"), c));
    }
    let _: &B1Cols = cols;
    let _: &CastCols = cc;
    out
}

fn build_b1() -> harness::B1Sim {
    use zkml_reduction::cast_exact_ref::{b1::B1Cols, mlph::CastCols};
    let mut g = Gen(5000);
    let cols = B1Cols {
        n_c: 3,
        n_b: 4,
        f: 6,
        f_lo: 1,
        w: g.big(),
        oh: g.small(),
        sig: g.small(),
        v: g.small(),
        t: g.small(),
        l0: g.small(),
        l1: g.spare_only(),
        l2: g.small(),
        p_hi: g.small(),
        p_lo: g.small(),
    };
    let cc = CastCols { n_h: 7, r: 12, k: 2, lo: g.small(), hi: g.small(), g1: g.small(), g2: g.small(), ell: vec![g.small(), g.big(), g.small()] };
    harness::B1Sim { cols, cc }
}
/// 10 + 4 + 3 ell rows.
const B1_VECTORS: usize = 17;

fn scrub_b1(s: &mut harness::B1Sim) {
    <harness::B1Sim as Secret>::scrub(s)
}
fn zero_b1(s: &harness::B1Sim) -> bool {
    <harness::B1Sim as Secret>::is_zero(s)
}

// ---- the checker ----

/// Plant, scrub (inside a rayon pool of `threads`), read to capacity: the failing vectors, as text.
fn scrub_and_read<I: Send>(
    make: &dyn Fn() -> I,
    reach: fn(&I) -> Vec<Plant>,
    scrub: &(dyn Fn(&mut I) + Sync),
    threads: usize,
) -> (Vec<Plant>, Vec<String>, I) {
    let mut x = make();
    let before = reach(&x);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("SCRUB2 harness: rayon pool");
    pool.install(|| scrub(&mut x));
    let after = reach(&x);
    let mut bad = Vec::new();
    if after.len() != before.len() {
        bad.push(format!("the scrub changed the vector count {} to {}", before.len(), after.len()));
    }
    for (a, b) in after.iter().zip(&before) {
        if (a.ptr, a.cap) != (b.ptr, b.cap) {
            bad.push(format!("{} was moved or resized by the scrub", a.name));
        }
        let nz = nonzero_words(a);
        if nz > 0 {
            bad.push(format!("{} {nz} of {} words nonzero (len {})", a.name, a.cap, a.len));
        }
    }
    (before, bad, x)
}

fn check_owner<I: Send>(
    owner: &str,
    make: fn() -> I,
    reach: fn(&I) -> Vec<Plant>,
    scrub: fn(&mut I),
    is_zero: fn(&I) -> bool,
    expect_vectors: usize,
) {
    for threads in [1usize, 3, 16] {
        // Control before the scrub: every word is planted nonzero and the owner reads as not zero.
        let probe = make();
        let planted = reach(&probe);
        assert_eq!(planted.len(), expect_vectors, "SCRUB2 FAIL {owner}: the destructure reached {} vectors, the fixture holds {expect_vectors}", planted.len());
        let words: usize = planted.iter().map(|p| p.cap).sum();
        assert!(words > 2 * CHUNK_WORDS, "SCRUB2 harness {owner}: only {words} words planted");
        assert!(planted.iter().any(|p| p.cap > p.len), "SCRUB2 harness {owner}: no vector with capacity above its length");
        assert!(planted.iter().any(|p| p.cap >= 2 * CHUNK_WORDS && p.cap % CHUNK_WORDS != 0), "SCRUB2 harness {owner}: no vector on the parallel path");
        for p in &planted {
            assert_eq!(nonzero_words(p), p.cap, "SCRUB2 harness {owner}: {} was not planted nonzero to capacity", p.name);
        }
        assert!(!is_zero(&probe), "SCRUB2 FAIL {owner}: is_zero reads true on a planted owner");
        drop(probe);
        let (before, bad, x) = scrub_and_read(&make, reach, &scrub, threads);
        assert!(bad.is_empty(), "SCRUB2 FAIL {owner} threads={threads}: {}", bad.join("; "));
        assert!(is_zero(&x), "SCRUB2 FAIL {owner} threads={threads}: is_zero reads false after the scrub");
        println!("SCRUB2_OWNER {owner} threads={threads} vectors={} words={words} nonzero_before={words} nonzero_after=0", before.len());
    }
}

#[test]
fn exp_witness_scrub_reaches_every_word_to_capacity() {
    check_owner("exp", build_exp, reach_exp, <ExpWitness as Secret>::scrub, <ExpWitness as Secret>::is_zero, EXP_VECTORS);
}

#[test]
fn cast_witnesses_scrub_reaches_every_word_to_capacity() {
    check_owner("cast", build_cast, reach_cast, scrub_cast, zero_cast, CAST_VECTORS);
}

#[test]
fn req_witnesses_scrub_reaches_every_word_to_capacity() {
    check_owner("req", build_req, reach_req, scrub_req, zero_req, REQ_VECTORS);
}

#[test]
fn phase1_secret_scrub_reaches_the_oracle_messages_and_c2p_cells() {
    check_owner("phase1", build_phase1, reach_phase1, scrub_phase1, zero_phase1, PHASE1_VECTORS);
}

#[test]
fn b1_sim_scrub_reaches_every_word_to_capacity() {
    check_owner("b1sim", build_b1, reach_b1, scrub_b1, zero_b1, B1_VECTORS);
}

// ---- C2pP: its Drop is its scrub ----

fn test_backend() -> Backend {
    #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
    {
        Backend { gpu: None }
    }
    #[cfg(not(all(feature = "cuda_kernels", feature = "field_k3")))]
    {
        Backend {}
    }
}

fn reach_stacks(s: &Stacks) -> Vec<Plant> {
    let m = s.borrow();
    let mut ids: Vec<_> = m.keys().copied().collect();
    ids.sort_by_key(|k| format!("{k:?}"));
    // The `usize` of each entry is the variable count of the message (public shape).
    ids.into_iter().map(|id| vec_plant(format!("stacks[{id:?}]"), &m[&id].0)).collect()
}

#[test]
fn c2pp_drop_wipes_every_stack_word_to_capacity() {
    let mut g = Gen(6000);
    let stacks: Stacks = Rc::new(RefCell::new(HashMap::new()));
    {
        let mut m = stacks.borrow_mut();
        m.insert(CommitId::CastStack(0), (g.big::<B>(), 20));
        m.insert(CommitId::Mr, (g.small::<B>(), 5));
        m.insert(CommitId::Code(3), (g.spare_only::<B>(), 0));
        m.insert(CommitId::Smax, (g.small::<B>(), 9));
    }
    // The staged prover's hook keeps its own clone of the map: the words stay readable after the drop.
    let keep = stacks.clone();
    let cfg = CommitCfg { layer: 0, oracle: 1, salted: false, zk: false, zk_e: false };
    let empty = || Commitment { slots: Vec::new(), cells: 0, log_n: 0 };
    let c = C2pP {
        map: LayerMap { main: empty(), cast_y: empty(), exp_y: empty() },
        com: RefCell::new(None),
        main: ([0u8; 32], 0, 0, cfg),
        stacks,
        ys: Rc::new(RefCell::new(HashMap::new())),
        shapes: Vec::new(),
        be: test_backend(),
    };
    // map: the public layer layout. com, ys: device rows on the record path (GpuCommitment), and on the
    // reference backend only non-hiding commitments (full.rs:298 asserts it; private weights run at version 4,
    // mode 7, hiding): not scrubbed here. main: root, shape, config (public). shapes: public. be: a handle.
    // stacks: the hook's copies of the secret stack messages (R-SC3): scrubbed by this Drop.
    let C2pP { map, com, main, stacks, ys, shapes, be } = &c;
    let _ = (map, com, main, ys, shapes, be);
    assert!(Rc::ptr_eq(stacks, &keep), "SCRUB2 harness: the kept clone is not the owner's map");
    let before = reach_stacks(&keep);
    assert_eq!(before.len(), 4, "SCRUB2 FAIL c2pp: the destructure reached {} stack messages, the fixture holds 4", before.len());
    let words: usize = before.iter().map(|p| p.cap).sum();
    for p in &before {
        assert_eq!(nonzero_words(p), p.cap, "SCRUB2 harness c2pp: {} was not planted nonzero to capacity", p.name);
    }
    assert!(before.iter().any(|p| p.cap > p.len) && before.iter().any(|p| p.cap >= 2 * CHUNK_WORDS && p.cap % CHUNK_WORDS != 0));
    drop(c);
    let after = reach_stacks(&keep);
    assert_eq!(after.len(), before.len(), "SCRUB2 FAIL c2pp: the Drop changed the stack count");
    let mut bad = Vec::new();
    for (a, b) in after.iter().zip(&before) {
        if (a.ptr, a.cap) != (b.ptr, b.cap) {
            bad.push(format!("{} was moved or resized by the Drop", a.name));
        }
        let nz = nonzero_words(a);
        if nz > 0 {
            bad.push(format!("{} {nz} of {} words nonzero (len {})", a.name, a.cap, a.len));
        }
    }
    assert!(bad.is_empty(), "SCRUB2 FAIL c2pp: {}", bad.join("; "));
    println!("SCRUB2_OWNER c2pp drop vectors={} words={words} nonzero_before={words} nonzero_after=0", before.len());
}

// ---- LayerStmt: public, empty scrub ----

fn build_stmt() -> LayerStmt {
    let req = ReqInst {
        p: ReqParams { head: 0, out_frac: 0, num_frac: 0, dmb: 0, qb: 0, n_vars: 2, order: 0, form: 0 },
        row_vars: 1,
        d: vec![11, 13],
    };
    let exp = ExpLayer {
        log_s: 2,
        depth: 1,
        lb: 4,
        hb: 2,
        span: 3,
        frac: 6,
        max_d: 999,
        tab: std::sync::Arc::from(vec![B::from(1u64), B::from(2u64)]),
        d: vec![vec![vec![5, 6, 7, 8]]],
    };
    LayerStmt { layer: 4, rt: 24, policy: 7, casts: Vec::new(), reqs: vec![req], exp: Some(exp), c2p: true, version: 4 }
}

#[test]
fn layer_stmt_scrub_leaves_the_public_statement_alone() {
    let mut st = build_stmt();
    // layer, rt, policy, version, c2p: statement bytes. casts, reqs (D per row), exp (D_b, tables): the public
    // statement the verifier holds (spec :249, :4475: D_b is a declared reveal). Nothing is secret.
    let LayerStmt { layer, rt, policy, casts, reqs, exp, c2p, version } = &st;
    let _ = (layer, rt, policy, casts, reqs, exp, c2p, version);
    let before = format!("{st:?}");
    <LayerStmt as Secret>::scrub(&mut st);
    assert_eq!(format!("{st:?}"), before, "SCRUB2 FAIL stmt: the scrub of the public statement changed it");
    assert!(<LayerStmt as Secret>::is_zero(&st), "SCRUB2 FAIL stmt: is_zero must read true for a public statement");
    assert!(st.reqs[0].d.iter().all(|&x| x != 0) && st.exp.as_ref().is_some_and(|e| e.d[0][0].iter().all(|&x| x != 0)));
    println!("SCRUB2_OWNER stmt public vectors=0 changed=0");
}

// ---- the Lent owner: the scrub completes before the free (release form, no debug counter) ----

#[derive(Default)]
struct SpyRec {
    scrubs: usize,
    dropped: bool,
    vectors: usize,
    words: usize,
    nonzero_at_free: usize,
    bad: Vec<String>,
}

/// An owner whose `Secret::scrub` is the production one of `I`, and whose own `Drop` (it runs when `Lent`
/// frees the Box, before the memory is released) reads every word of every vector to capacity.
struct Spy<I> {
    inner: I,
    scrub: fn(&mut I),
    reach: fn(&I) -> Vec<Plant>,
    rec: Rc<RefCell<SpyRec>>,
}

impl<I> Secret for Spy<I> {
    fn scrub(&mut self) {
        (self.scrub)(&mut self.inner);
        self.rec.borrow_mut().scrubs += 1;
    }
    fn is_zero(&self) -> bool {
        (self.reach)(&self.inner).iter().all(|p| nonzero_words(p) == 0)
    }
}

impl<I> Drop for Spy<I> {
    fn drop(&mut self) {
        let ps = (self.reach)(&self.inner);
        let mut r = self.rec.borrow_mut();
        r.dropped = true;
        r.vectors = ps.len();
        for p in &ps {
            r.words += p.cap;
            let nz = nonzero_words(p);
            r.nonzero_at_free += nz;
            if nz > 0 {
                r.bad.push(format!("{} {nz} of {} words nonzero", p.name, p.cap));
            }
        }
    }
}

fn spy_of<I>(inner: I, scrub: fn(&mut I), reach: fn(&I) -> Vec<Plant>) -> (Spy<I>, Rc<RefCell<SpyRec>>) {
    let rec = Rc::new(RefCell::new(SpyRec::default()));
    (Spy { inner, scrub, reach, rec: rec.clone() }, rec)
}

fn lent_case<I>(owner: &str, make: fn() -> I, reach: fn(&I) -> Vec<Plant>, scrub: fn(&mut I), expect_vectors: usize) {
    let (spy, rec) = spy_of(make(), scrub, reach);
    let lent = Lent::new(Box::new(spy));
    assert_eq!(rec.borrow().scrubs, 0, "SCRUB2 harness lent {owner}: scrubbed before the drop");
    drop(lent);
    let r = rec.borrow();
    assert!(r.dropped, "SCRUB2 FAIL lent {owner}: the Box was never freed");
    assert!(r.scrubs >= 1, "SCRUB2 FAIL lent {owner}: Lent::drop freed the Box with {} scrub calls", r.scrubs);
    assert_eq!(r.vectors, expect_vectors, "SCRUB2 FAIL lent {owner}: {} vectors seen at the free, want {expect_vectors}", r.vectors);
    assert!(r.words > 0);
    assert!(r.bad.is_empty(), "SCRUB2 FAIL lent {owner}: {} words nonzero when the Box was freed: {}", r.nonzero_at_free, r.bad.join("; "));
    println!("SCRUB2_LENT {owner} vectors={} words={} nonzero_at_free=0 scrubs={}", r.vectors, r.words, r.scrubs);
}

#[test]
fn lent_scrubs_every_owner_before_the_free() {
    lent_case("exp", build_exp, reach_exp, <ExpWitness as Secret>::scrub, EXP_VECTORS);
    lent_case("cast", build_cast, reach_cast, scrub_cast, CAST_VECTORS);
    lent_case("req", build_req, reach_req, scrub_req, REQ_VECTORS);
    lent_case("phase1", build_phase1, reach_phase1, scrub_phase1, PHASE1_VECTORS);
    lent_case("b1sim", build_b1, reach_b1, scrub_b1, B1_VECTORS);
}

#[test]
fn lent_scrubs_on_a_panic_unwind() {
    let (spy, rec) = spy_of(build_exp(), <ExpWitness as Secret>::scrub, reach_exp);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _lent = Lent::new(Box::new(spy));
        panic!("SCRUB2 planted unwind");
    }));
    assert!(r.is_err(), "SCRUB2 harness: the planted unwind did not unwind");
    let r = rec.borrow();
    assert!(r.dropped && r.scrubs >= 1 && r.nonzero_at_free == 0 && r.vectors == EXP_VECTORS && r.words > 0, "SCRUB2 FAIL lent unwind: dropped={} scrubs={} nonzero_at_free={} vectors={}: {}", r.dropped, r.scrubs, r.nonzero_at_free, r.vectors, r.bad.join("; "));
    println!("SCRUB2_LENT unwind vectors={} words={} nonzero_at_free=0 scrubs={}", r.vectors, r.words, r.scrubs);
}

#[test]
fn lents_owner_set_is_complete_and_drops_clean() {
    let lents = Lents {
        st: Lent::new(Box::new(build_stmt())),
        ph: Lent::new(Box::new(build_phase1())),
        wits: Lent::new(build_cast().into_boxed_slice()),
        rws: Lent::new(build_req().into_boxed_slice()),
        ew: Lent::new(Box::new(build_exp())),
        b1_hold: None,
        req_hold: None,
        b1_dev_hold: None,
    };
    // st: public statement. ph: Phase1 (oracle scrubbed here, the rest by Phase1::drop). wits, rws, ew: witnesses
    // (secret, scrubbed by their Lent). b1_hold, req_hold, b1_dev_hold: handles that free their own witness
    // (B1Hold clears the thread's B1 witness, ReqHold and B1DevHold release device memory): none holds a host vector.
    let Lents { st, ph, wits, rws, ew, b1_hold, req_hold, b1_dev_hold } = &lents;
    let _ = (st, ph, wits, rws, ew, b1_hold, req_hold, b1_dev_hold);
    drop(lents);
    println!("SCRUB2_OWNER lents set complete fields=8");
}

// ---- the primitive at its chunk edges ----

#[test]
fn wipe_vec_zeroes_every_word_to_capacity_at_the_chunk_edges() {
    let mut cases = 0usize;
    let mut words = 0usize;
    for cap in [0usize, 1, 2, 7, CHUNK_WORDS - 1, CHUNK_WORDS, CHUNK_WORDS + 1, 2 * CHUNK_WORDS - 1, 2 * CHUNK_WORDS, 2 * CHUNK_WORDS + 1, 3 * CHUNK_WORDS - 1, 3 * CHUNK_WORDS, 3 * CHUNK_WORDS + 5] {
        let mut lens = vec![0usize, 1, cap / 2, cap];
        lens.sort();
        lens.dedup();
        for len in lens.into_iter().filter(|&l| l <= cap) {
            let mut v: Vec<u64> = mk(9, len, cap - len);
            assert_eq!((v.len(), v.capacity()), (len, cap), "SCRUB2 harness: the allocator changed the capacity");
            wipe::vec(&mut v);
            let p = vec_plant("edge", &v);
            let nz = nonzero_words(&p);
            assert_eq!(nz, 0, "SCRUB2 FAIL wipe::vec cap={cap} len={len}: {nz} of {cap} words nonzero");
            cases += 1;
            words += cap;
        }
    }
    assert!(cases >= 40 && words > 0, "SCRUB2 harness: only {cases} cases");
    println!("SCRUB2_WIPE cases={cases} words={words} nonzero_after=0");
}

// ---- controls: the checker fails on a wrong scrub ----

fn zero_to_len_only<T: Copy>(v: &mut Vec<T>) {
    let p = v.as_mut_ptr() as *mut u64;
    for i in 0..v.len() {
        // SAFETY: i < len <= capacity.
        unsafe { p.add(i).write_volatile(0) };
    }
}

fn scrub_exp_len_only(w: &mut ExpWitness) {
    for h in &mut w.heads {
        zero_to_len_only(&mut h.smax);
        for b in &mut h.blocks {
            for v in [&mut b.lo, &mut b.hi, &mut b.att] {
                zero_to_len_only(v);
            }
            zero_to_len_only(&mut b.a);
            zero_to_len_only(&mut b.bz);
        }
    }
}

fn scrub_exp_skip_first_bz(w: &mut ExpWitness) {
    <ExpWitness as Secret>::scrub(w);
    // Re-plant the first bz: a scrub that skipped it.
    let words = w.heads[0].blocks[0].bz.capacity();
    let p = w.heads[0].blocks[0].bz.as_mut_ptr() as *mut u64;
    for i in 0..words {
        // SAFETY: i < capacity.
        unsafe { p.add(i).write_volatile(NZ | 1) };
    }
}

#[test]
fn the_checker_fails_on_a_length_only_scrub_and_on_a_skipped_vector() {
    // Control 1: no scrub at all.
    let (_, bad, _) = scrub_and_read(&build_exp, reach_exp, &|_: &mut ExpWitness| {}, 1);
    assert_eq!(bad.len(), EXP_VECTORS, "control: an unscrubbed owner must fail on every vector, got {}", bad.len());
    // Control 2: a scrub that stops at the length leaves the spare capacity: every vector with spare words fails.
    let (before, bad, _) = scrub_and_read(&build_exp, reach_exp, &scrub_exp_len_only, 4);
    let spare = before.iter().filter(|p| p.cap > p.len).count();
    assert_eq!(bad.len(), spare, "control: a length-only scrub must fail on each of the {spare} vectors with spare capacity, got {}", bad.len());
    assert!(bad.iter().any(|b| b.starts_with("heads[0].blocks[0].lo ")), "control: the big vector of the parallel path was not flagged: {bad:?}");
    // Control 3: a skipped vector is named.
    let (_, bad, _) = scrub_and_read(&build_exp, reach_exp, &scrub_exp_skip_first_bz, 4);
    assert_eq!(bad.len(), 1, "control: one skipped vector must give one failure, got {bad:?}");
    assert!(bad[0].starts_with("heads[0].blocks[0].bz "), "control: the failure must name the skipped field: {bad:?}");
    // Control 4: the real scrub passes the same checker.
    let (_, bad, _) = scrub_and_read(&build_exp, reach_exp, &|w: &mut ExpWitness| <ExpWitness as Secret>::scrub(w), 4);
    assert!(bad.is_empty(), "control: the production scrub failed the checker: {bad:?}");
    println!("SCRUB2_CONTROL none={} len_only={spare} skipped=1 real=0", EXP_VECTORS);
}
