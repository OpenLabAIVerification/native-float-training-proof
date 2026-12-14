//! **Costing probe for a COMMITTED wide-exp step.** Additive: nothing in the
//! production proof path calls this, and no transcript byte moves.
//!
//! The census says the revealed exponent reveal (`WideExpMatrixProofExt`)
//! is the single largest term in the proof. This binary answers "what would it
//! cost to prove that step inside the argument instead of revealing it?" in the
//! two currencies `FUSED_CAST_COSTING.md` used, so the two are comparable:
//! **committed base-field columns per element** and **prover wall clock**.
//!
//! ```text
//! cargo run --release --bin wexp_costing -- structure
//! cargo run --release --bin wexp_costing -- bench 10 16 3
//! ```
//!
//! Three modes:
//! * `structure` — the digit tables' shape at the PRODUCTION config. This is the
//!   measurement that sizes the argument: how many of the `num_digits` positions
//!   carry a non-degenerate table, and how wide the exp's support in `delta` is.
//! * `wire` — the HISTORICAL digit-reveal wire cost, and its byte-packed
//!   counterfactual. **Both are now superseded**: the reveal is one `u64`
//!   delta per element (WIDE_EXP_REDUCTION.md §3 row A2, landed), so the live
//!   baseline is `8 B/element` in the Fiat-Shamir image and one varint on the
//!   wire. This mode is kept because the committed argument in `bench` was
//!   scored against those numbers and the comparison has to name which baseline
//!   it used.
//! * `bench` — the timed comparison: the production reveal prover against a
//!   sound committed skeleton, alternating in one process on one witness.

use ark_ff::{Field, One, Zero};
use zkml_proto::committed_cast::prove_logup_virtual;
use zkml_proto::goldilocks::{challenge_goldilocks2, lift, Goldilocks as B, Goldilocks2 as E};
use zkml_proto::hash_pcs::{LigeroPcs, LigeroProofExt, MultilinearPcsProve, LigeroProverState, MultilinearPcs};
use zkml_proto::matmul::EvalClaim;
use zkml_proto::stark::wide_exp_ext::{exp_public, prove_wide_exp_matrix_ext, MAX_DELTA_BITS};
use zkml_proto::sumcheck_ext::{eval_base_at_ext, prove3_ext};
use zkml_proto::transcript::Transcript;
use zkml_proto::wide;
use zkml_proto::wide_exp::{score_digits, WideExpConfig, WideExpTables};

/// The production attention config at `head_dim = 2^n_dim_vars`, mirroring
/// `zkml_reduction::stark::layer_ext::attn_exp_cfg`. Quoted rather than called so
/// this probe cannot silently drift onto a different statement.
fn prod_cfg(n_dim_vars: u32) -> WideExpConfig {
    WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: 18 + n_dim_vars / 2, out_frac_bits: 20 }
}

/// How many digit positions the argument must actually EVALUATE rather than
/// merely test for zero. MEASURED from the tables, never assumed.
///
/// A position whose table is `[2^F, 0, 0, …]` multiplies `acc` by 1 when its
/// digit is 0 and annihilates it otherwise: it contributes no arithmetic, only
/// the predicate "this digit is zero". A position with two or more NONZERO
/// entries is live. `live` is a PREFIX — the tables are monotone in `j` — which
/// the caller asserts.
fn live_positions(t: &WideExpTables<B>) -> usize {
    t.int_tables.iter().filter(|tj| tj.iter().filter(|&&e| e != 0).count() > 1).count()
}

// ---------------------------------------------------------------------------
// mode `structure`
// ---------------------------------------------------------------------------

fn structure(cfg: WideExpConfig) {
    let t = WideExpTables::<B>::new(cfg);
    println!("cfg {cfg:?}   (one = 2^{})", cfg.out_frac_bits);
    println!("  j  scale        nonzero/N   distinct   T[0]        T[1]        T[max]");
    for j in 0..cfg.num_digits as usize {
        let tj = &t.int_tables[j];
        let nz = tj.iter().filter(|&&e| e != 0).count();
        let mut d: Vec<u64> = tj.clone();
        d.sort_unstable();
        d.dedup();
        println!(
            "  {j}  2^{:<8}   {nz:>4}/{:<5}   {:>6}     {:<11} {:<11} {}",
            j as i32 * cfg.digit_bits as i32 - cfg.frac_bits as i32,
            tj.len(),
            d.len(),
            tj[0],
            tj[1],
            tj[tj.len() - 1],
        );
    }
    let live = live_positions(&t);
    // Support of exp: the largest delta whose exp is still nonzero.
    let total_bits = (cfg.num_digits * cfg.digit_bits) as usize;
    let (mut lo, mut hi) = (0u64, 1u64 << 40);
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        let dg = wide::decompose_digits(mid, total_bits, cfg.digit_bits as usize);
        if t.exp_fixed_from_digits(&dg) != 0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    println!(
        "  LIVE POSITIONS (>1 NONZERO entry): {live} of {}.  exp(delta) != 0 iff delta <= {lo} = 2^{:.2}",
        cfg.num_digits,
        (lo as f64).log2()
    );
    println!(
        "  => the argument needs {live} table lookups + {} truncating multiplies; the other {} \
         positions ({} bits of delta) are a ZERO TEST.",
        live.saturating_sub(1),
        cfg.num_digits as usize - live,
        (cfg.num_digits as usize - live) * cfg.digit_bits as usize,
    );
}

// ---------------------------------------------------------------------------
// mode `wire`
// ---------------------------------------------------------------------------

/// The three wire costs of the reveal: the historical digit form, its
/// byte-packed counterfactual, and the DELTA form that actually landed.
fn wire(cfg: WideExpConfig, rows: usize, cols: usize) {
    let n = rows * cols;
    // Historical: a `Vec<u64>` per digit row, its own 8-byte length prefix plus
    // a full u64 per `digit_bits`-wide digit.
    let digits = (8 + 8 * rows) + 8 + n * (8 + 8 * cfg.num_digits as usize);
    let bits_per_elem = cfg.num_digits as usize * cfg.digit_bits as usize;
    let packed = (8 + 8 * rows) + 8 + (n * bits_per_elem).div_ceil(8);
    // LANDED: one u64 delta per element in the FS image.
    let delta = (8 + 8 * rows) + 8 + n * 8;
    println!(
        "reveal wire, {rows}x{cols} = {n} elems, nd={} db={}:\n  \
         digits (historical) {digits:>10} B ({:.2} B/elem)\n  \
         packed digits (never landed) {packed:>10} B ({:.2} B/elem)  -> {:.2}x\n  \
         DELTA (landed) {delta:>10} B ({:.2} B/elem)  -> {:.2}x vs digits, and \
         STRICTLY SOUNDER (the +p alias is unrepresentable)",
        cfg.num_digits,
        cfg.digit_bits,
        digits as f64 / n as f64,
        packed as f64 / n as f64,
        digits as f64 / packed as f64,
        delta as f64 / n as f64,
        digits as f64 / delta as f64
    );
}

// ---------------------------------------------------------------------------
// The witness
// ---------------------------------------------------------------------------

/// Attention-shaped masked scaled scores: exact dyadics at `frac_bits`, one row
/// max per query row, plus a masked tail whose exp underflows to zero.
fn scaled_matrix(cfg: &WideExpConfig, rows: usize, cols: usize, seed: u64) -> Vec<B> {
    let mut st = seed | 1;
    let mut next = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let mut out = Vec::with_capacity(rows * cols);
    for _ in 0..rows {
        let base = (next() % (1u64 << (cfg.frac_bits + 3))) as i64;
        for c in 0..cols {
            let m = if c == 0 {
                base
            } else if next() % 8 == 0 {
                base - ((1i64 << (cfg.frac_bits + 14)) + (next() % 1024) as i64)
            } else {
                base - ((next() % (1u64 << (cfg.frac_bits + 3))) as i64)
            };
            out.push(wide::fixed_point_to_field::<B>(m < 0, m.unsigned_abs(), cfg.frac_bits));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// The SOUND committed skeleton
// ---------------------------------------------------------------------------

const R_BITS: u32 = 10; // remainder limb width: out_frac = 20 = 2 x 10
const A_BITS: u32 = 11; // quotient limb width: acc <= 2^20 fits in 2 x 11 bits

/// Slot layout of the single concatenated LogUp witness.
struct Layout {
    live: usize,
    dead: usize,
    r_limbs: usize,
    a_limbs: usize,
}

impl Layout {
    fn new(cfg: &WideExpConfig, live: usize) -> Self {
        Layout {
            live,
            dead: cfg.num_digits as usize - live,
            r_limbs: cfg.out_frac_bits.div_ceil(R_BITS) as usize,
            a_limbs: (cfg.out_frac_bits + 1).div_ceil(A_BITS) as usize,
        }
    }
    fn muls(&self) -> usize {
        self.live - 1
    }
    /// LogUp slots BEFORE power-of-two padding.
    fn raw_slots(&self) -> usize {
        self.live + self.dead + self.muls() * (self.r_limbs + self.a_limbs)
    }
    /// LogUp slots as the sum-check actually sees them.
    fn slots(&self) -> usize {
        self.raw_slots().next_power_of_two()
    }
    /// Committed data columns of length N (the concat witness is VIRTUAL).
    fn data_cols(&self) -> usize {
        self.live * 2 + self.dead + self.muls() * (self.r_limbs + self.a_limbs) + 2
    }
    /// Base-field columns committed per element: data columns plus the LogUp
    /// helper, which is ONE EXTENSION column over `slots·N` = 2 base per slot.
    fn total_cols(&self) -> usize {
        self.data_cols() + 2 * self.slots()
    }
}

struct Phases {
    commit_ms: f64,
    logup_ms: f64,
    zerocheck_ms: f64,
    open_ms: f64,
    total_ms: f64,
    proof_bytes: usize,
    table_len: usize,
}

/// Build the honest witness columns, then run the REAL primitives over them:
/// commit every data column, one `prove_logup_virtual` over the concatenated
/// `slots·N` witness against one tagged table, one degree-3 zero-check over N for
/// the degree-2 arithmetic constraints, and one opening per data column.
///
/// A COST skeleton, not a shippable argument: the zero-check runs at the right
/// degree over the right witness but its summand is the RLC'd factor pair rather
/// than the fully wired constraint system, and there is no verifier for the
/// arithmetic half. Every omission makes this CHEAPER than the real thing, so the
/// number is a floor.
#[allow(clippy::too_many_lines)]
fn committed_skeleton(
    cfg: &WideExpConfig,
    lay: &Layout,
    scaled: &[B],
    nv: usize,
    batch_opens: bool,
) -> Phases {
    let n = 1usize << nv;
    assert_eq!(scaled.len(), n);
    let tables = WideExpTables::<B>::new(*cfg);
    let (_smax, digits) = score_digits(scaled, cfg);
    let f = cfg.out_frac_bits;
    let one: u128 = 1u128 << f;
    let nd = cfg.num_digits as usize;

    // ---- witness ---------------------------------------------------------
    let mut dig: Vec<Vec<u64>> = vec![Vec::with_capacity(n); nd];
    let mut tval: Vec<Vec<u64>> = vec![Vec::with_capacity(n); lay.live];
    let mut rlimb: Vec<Vec<u64>> = vec![Vec::with_capacity(n); lay.muls() * lay.r_limbs];
    let mut alimb: Vec<Vec<u64>> = vec![Vec::with_capacity(n); lay.muls() * lay.a_limbs];
    let mut zcol: Vec<B> = Vec::with_capacity(n);
    let mut hinv: Vec<B> = Vec::with_capacity(n);

    for row in &digits {
        for (j, &d) in row.iter().enumerate() {
            dig[j].push(d);
        }
        let mut acc: u128 = one;
        for j in 0..lay.live {
            let t = tables.int_tables[j][row[j] as usize];
            tval[j].push(t);
            let prod = acc * t as u128;
            let q = prod >> f;
            if j > 0 {
                let r = prod - (q << f);
                for l in 0..lay.r_limbs {
                    rlimb[(j - 1) * lay.r_limbs + l]
                        .push(((r >> (l as u32 * R_BITS)) as u64) & ((1 << R_BITS) - 1));
                }
                for l in 0..lay.a_limbs {
                    alimb[(j - 1) * lay.a_limbs + l]
                        .push(((q >> (l as u32 * A_BITS)) as u64) & ((1 << A_BITS) - 1));
                }
            }
            acc = q;
        }
        let hi: u128 = (lay.live..nd)
            .map(|j| (row[j] as u128) << ((j - lay.live) as u32 * cfg.digit_bits))
            .sum();
        if hi == 0 {
            zcol.push(B::one());
            hinv.push(B::zero());
        } else {
            zcol.push(B::zero());
            hinv.push(B::from(hi as u64).inverse().expect("hi != 0"));
        }
    }

    // Honest-witness self-check: the skeleton's chain must reproduce the DEPLOYED
    // exp bit for bit, else it is costing a different function. And every delta
    // must be inside the budget the reveal path itself enforces.
    {
        // The reveal path's own `exp_public` now takes DELTAS; the skeleton is
        // costed against digit columns, so build its reference the digit way.
        let e_ref: Vec<B> =
            digits.iter().map(|r| B::from(tables.exp_fixed_from_digits(r))).collect();
        for (i, row) in digits.iter().enumerate() {
            let mut acc: u128 = one;
            for j in 0..lay.live {
                acc = (acc * tables.int_tables[j][row[j] as usize] as u128) >> f;
            }
            let got = if row[lay.live..].iter().all(|&d| d == 0) { acc as u64 } else { 0 };
            assert_eq!(B::from(got), e_ref[i], "the {}-live chain is not bit-exact at i={i}", lay.live);
        }
        for row in &digits {
            let d = wide::recompose_digits(row, cfg.digit_bits as usize) as u128;
            assert!(d < (1u128 << MAX_DELTA_BITS), "witness outside the reveal path's own budget");
        }
        // `live` must be a PREFIX, and every dead position must be exactly
        // `[2^F, 0, …]` — otherwise "test the top digits for zero" is not a
        // faithful stand-in for their table factors.
        for j in lay.live..nd {
            assert_eq!(tables.int_tables[j][0], one as u64, "dead position {j}: T[0] != 1.0");
            assert!(tables.int_tables[j][1..].iter().all(|&e| e == 0), "dead position {j} is not a zero test");
        }
        for j in 0..lay.live {
            assert!(
                tables.int_tables[j].iter().filter(|&&e| e != 0).count() > 1,
                "live prefix is not contiguous at {j}"
            );
        }
    }

    let mut cols: Vec<Vec<B>> = Vec::new();
    for j in 0..nd {
        cols.push(dig[j].iter().map(|&d| B::from(d)).collect());
    }
    for j in 0..lay.live {
        cols.push(tval[j].iter().map(|&d| B::from(d)).collect());
    }
    for c in rlimb.iter().chain(alimb.iter()) {
        cols.push(c.iter().map(|&d| B::from(d)).collect());
    }
    cols.push(zcol);
    cols.push(hinv);
    assert_eq!(cols.len(), lay.data_cols(), "witness column count must equal the costed one");

    // ---- commit -----------------------------------------------------------
    // Two layouts, because the choice moves the PROOF SIZE by a factor of four:
    //  * per-column: one Ligero commitment per data column, so one opening each.
    //  * batched: the data columns INTERLEAVED into one polynomial of
    //    `2^ceil(log2 cols) · N`, so one commitment and ONE opening — the opening
    //    is at a point whose leading vars are the verifier's RLC weights, which
    //    certifies the prover-sent per-column values. Padding to a power of two is
    //    charged: the pad slots are committed.
    let pcs = LigeroPcs { queries: 40 };
    let mut transcript = Transcript::new(b"wexp-committed-skeleton");
    let pad_cols = cols.len().next_power_of_two();
    let t_commit = std::time::Instant::now();
    let states: Vec<(LigeroProverState<B>, _)> = if batch_opens {
        let mut flat: Vec<B> = Vec::with_capacity(pad_cols * n);
        for k in 0..pad_cols {
            flat.extend_from_slice(&cols[k.min(cols.len() - 1)]);
        }
        vec![MultilinearPcs::<B>::commit(&pcs, &flat, nv + pad_cols.trailing_zeros() as usize)]
    } else {
        cols.iter().map(|c| MultilinearPcs::<B>::commit(&pcs, c, nv)).collect()
    };
    for (_, c) in &states {
        MultilinearPcs::<B>::absorb_commitment(&pcs, c, &mut transcript);
    }
    let commit_ms = t_commit.elapsed().as_secs_f64() * 1e3;

    // Fold challenges drawn AFTER the columns are bound — what makes the pair
    // lookup and the tag folding legal.
    let lambda = challenge_goldilocks2(&mut transcript).c0;
    let mu = challenge_goldilocks2(&mut transcript).c0;
    let tag = |s: usize| B::from(1_000_003u64 * (s as u64 + 1));

    // ---- one tagged table for every slot ----------------------------------
    let top_dead_bits = MAX_DELTA_BITS - (cfg.num_digits - 1) * cfg.digit_bits;
    let mut table: Vec<B> = Vec::new();
    let mut push_sub = |table: &mut Vec<B>, id: usize, vals: &[B]| {
        for v in vals {
            table.push(tag(id) + mu * *v);
        }
    };
    let mut slot_tag: Vec<usize> = Vec::new();
    for j in 0..lay.live {
        let vals: Vec<B> = (0..1u64 << cfg.digit_bits)
            .map(|v| B::from(v) + lambda * B::from(tables.int_tables[j][v as usize]))
            .collect();
        push_sub(&mut table, j, &vals);
        slot_tag.push(j);
    }
    let (id_dead, id_top, id_r, id_a) = (lay.live, lay.live + 1, lay.live + 2, lay.live + 3);
    let vals: Vec<B> = (0..1u64 << cfg.digit_bits).map(B::from).collect();
    push_sub(&mut table, id_dead, &vals);
    let vals: Vec<B> = (0..1u64 << top_dead_bits).map(B::from).collect();
    push_sub(&mut table, id_top, &vals);
    let vals: Vec<B> = (0..1u64 << R_BITS).map(B::from).collect();
    push_sub(&mut table, id_r, &vals);
    let vals: Vec<B> = (0..1u64 << A_BITS).map(B::from).collect();
    push_sub(&mut table, id_a, &vals);
    for k in 0..lay.dead {
        slot_tag.push(if k + 1 == lay.dead { id_top } else { id_dead });
    }
    for _ in 0..lay.muls() * lay.r_limbs {
        slot_tag.push(id_r);
    }
    for _ in 0..lay.muls() * lay.a_limbs {
        slot_tag.push(id_a);
    }
    assert_eq!(slot_tag.len(), lay.raw_slots());

    // ---- the concatenated (virtual) LogUp witness --------------------------
    // Padding slots repeat slot 0: a padded slot must still be IN the table, so
    // the padding is a real cost and is charged as one.
    let col_of_slot = |s: usize| -> usize {
        if s < lay.live + lay.dead {
            s // a digit column
        } else {
            nd + lay.live + (s - lay.live - lay.dead) // a limb column
        }
    };
    let mut w: Vec<B> = Vec::with_capacity(lay.slots() * n);
    for s in 0..lay.slots() {
        let src = if s < lay.raw_slots() { s } else { 0 };
        let t = tag(slot_tag[src]);
        let c = &cols[col_of_slot(src)];
        if src < lay.live {
            let tv = &cols[nd + src];
            for i in 0..n {
                w.push(t + mu * (c[i] + lambda * tv[i]));
            }
        } else {
            for i in 0..n {
                w.push(t + mu * c[i]);
            }
        }
    }

    let t_lg = std::time::Instant::now();
    let (inst, _pt_b) = prove_logup_virtual(&w, &table, &pcs, &mut transcript)
        .expect("every slot value is in the tagged table");
    let logup_ms = t_lg.elapsed().as_secs_f64() * 1e3;

    // ---- the arithmetic zero-check -----------------------------------------
    // Degree-2 constraints, RLC'd: per multiply `acc·t = q·2^F + r`, plus
    // `z·hi = 0`, `z + hi·hinv = 1`, `exp = z·acc_last`. One degree-3 sum-check
    // over N discharges them (eq times a degree-2 form). Costed with the real
    // prover at the real length and degree.
    let tau: Vec<E> = (0..nv).map(|_| challenge_goldilocks2(&mut transcript)).collect();
    let eq = eq_vec(&tau, n);
    let rho = challenge_goldilocks2(&mut transcript);
    let (mut u, mut v) = (vec![E::zero(); n], vec![E::zero(); n]);
    let mut p = E::one();
    for c in &cols {
        for i in 0..n {
            u[i] += p * lift(c[i]);
        }
        p *= rho;
        for i in 0..n {
            v[i] += p * lift(c[i]);
        }
        p *= rho;
    }
    let t_zc = std::time::Instant::now();
    let (_s, zc, pt_z, _, _, _) = prove3_ext(&eq, &u, &v, &mut transcript);
    let zerocheck_ms = t_zc.elapsed().as_secs_f64() * 1e3;

    // ---- openings ------------------------------------------------------------
    // In the batched layout the opening point gains the RLC weights over the
    // interleaved column index; the per-column values travel as 16 B each.
    let gamma: Vec<E> = (0..pad_cols.trailing_zeros() as usize)
        .map(|_| challenge_goldilocks2(&mut transcript))
        .collect();
    let pt_open: Vec<E> = if batch_opens {
        pt_z.iter().copied().chain(gamma).collect()
    } else {
        pt_z.clone()
    };
    let t_op = std::time::Instant::now();
    let opens: Vec<(E, LigeroProofExt)> = states
        .iter()
        .map(|(st, _)| MultilinearPcsProve::open_ext(&pcs, st, &pt_open, &mut transcript))
        .collect();
    let open_ms = t_op.elapsed().as_secs_f64() * 1e3;

    let proof_bytes = inst.multiplicities.len() * 8
        + 2 * 32
        + 3 * 16 * inst.sc_a.round_polys.len()
        + 4 * 16 * inst.sc_b.round_polys.len()
        + inst.h0_a_proof.proof_bytes()
        + inst.h1_a_proof.proof_bytes()
        + inst.h0_b_proof.proof_bytes()
        + inst.h1_b_proof.proof_bytes()
        + 4 * 16
        + 4 * 16 * zc.round_polys.len()
        + states.len() * 32
        + cols.len() * 16 // the per-column terminal values the verifier needs
        + opens.iter().map(|(_, pr)| pr.proof_bytes()).sum::<usize>();

    Phases {
        commit_ms,
        logup_ms,
        zerocheck_ms,
        open_ms,
        total_ms: commit_ms + logup_ms + zerocheck_ms + open_ms,
        proof_bytes,
        table_len: table.len(),
    }
}

fn eq_vec(z: &[E], n: usize) -> Vec<E> {
    let mut e = vec![E::one(); 1];
    for &zi in z.iter().rev() {
        let mut nxt = Vec::with_capacity(e.len() * 2);
        for &v in &e {
            nxt.push(v * (E::one() - zi));
            nxt.push(v * zi);
        }
        e = nxt;
    }
    debug_assert_eq!(e.len(), n);
    e
}

/// The production reveal prover on the same witness — the in-process denominator.
fn reveal_arm(cfg: &WideExpConfig, scaled: &[B], nrv: usize, ncv: usize) -> (f64, usize) {
    let tables = WideExpTables::<B>::new(*cfg);
    let cols = 1usize << ncv;
    // No causal mask on this harness's witness, so the residual IS the delta.
    let mut deltas: Vec<i64> = Vec::new();
    for r in 0..(1usize << nrv) {
        let (_m, d) = zkml_proto::wide_exp::score_deltas(&scaled[r * cols..(r + 1) * cols], cfg);
        deltas.extend(d.iter().map(|&v| v as i64));
    }
    let e_pub = exp_public(&deltas, &tables).expect("the costing harness builds its own tables");
    let point: Vec<E> =
        (0..nrv + ncv).map(|i| E::new(B::from(i as u64 + 7), B::from(i as u64 + 11))).collect();
    let exp_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&e_pub, &point) };
    let mut t = Transcript::new(b"wexp-reveal-bench");
    let s = std::time::Instant::now();
    let (_c, proof) = prove_wide_exp_matrix_ext(scaled, nrv, ncv, &tables, &exp_claim, &mut t);
    let ms = s.elapsed().as_secs_f64() * 1e3;
    std::hint::black_box(&proof);
    let bytes = (8 + 8 * proof.s_max.len()) + 8 + 8 * proof.rho.len();
    (ms, bytes)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("structure") => {
            for ndv in [2u32, 6] {
                structure(prod_cfg(ndv));
                println!();
            }
        }
        Some("wire") => {
            wire(prod_cfg(2), 32, 32);
            wire(prod_cfg(6), 64, 4096);
        }
        _ => {
            let lo: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(10);
            let hi: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(14);
            let reps: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(3);
            let cfg = prod_cfg(2);
            let tabs = WideExpTables::<B>::new(cfg);
            let lay = Layout::new(&cfg, live_positions(&tabs));
            println!(
                "cfg {cfg:?}\nlive={} dead={} r_limbs={} a_limbs={} raw_slots={} PADDED slots={} \
                 data_cols={} TOTAL base cols/elem={}",
                lay.live,
                lay.dead,
                lay.r_limbs,
                lay.a_limbs,
                lay.raw_slots(),
                lay.slots(),
                lay.data_cols(),
                lay.total_cols()
            );
            println!(
                "arm,n_vars,N,reveal_ms,committed_ms,ratio,reveal_B,committed_B,byte_ratio,\
                 commit_ms,logup_ms,zerocheck_ms,open_ms,table"
            );
            for nv in lo..=hi {
                let n = 1usize << nv;
                let ncv = nv.min(5); // 32 keys per softmax row: the mid-shape seq
                let nrv = nv - ncv;
                let scaled = scaled_matrix(&cfg, 1 << nrv, 1 << ncv, 0x5eed + nv as u64);
                let mut rbest = f64::MAX;
                let mut rb = 0;
                for _ in 0..reps {
                    let (ms, bytes) = reveal_arm(&cfg, &scaled, nrv, ncv);
                    rbest = rbest.min(ms);
                    rb = bytes;
                }
                for (name, batched) in [("percol", false), ("batched", true)] {
                    let mut best: Option<Phases> = None;
                    for _ in 0..reps {
                        let p = committed_skeleton(&cfg, &lay, &scaled, nv, batched);
                        if best.as_ref().is_none_or(|b| p.total_ms < b.total_ms) {
                            best = Some(p);
                        }
                    }
                    let p = best.unwrap();
                    let (cbest, cb) = (p.total_ms, p.proof_bytes);
                    println!(
                        "{name},{nv},{n},{rbest:.3},{cbest:.3},{:.1},{rb},{cb},{:.2},\
                         {:.3},{:.3},{:.3},{:.3},{}",
                        cbest / rbest,
                        cb as f64 / rb as f64,
                        p.commit_ms,
                        p.logup_ms,
                        p.zerocheck_ms,
                        p.open_ms,
                        p.table_len
                    );
                }
            }
            for (stage, d, calls) in zkml_proto::profile::report() {
                println!("PROFILE {stage:<28} {:>10.3} ms  x{calls}", d.as_secs_f64() * 1e3);
            }
        }
    }
}
