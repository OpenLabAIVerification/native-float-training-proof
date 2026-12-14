//! **Design L, the PROVER half** — the lean committed cast.
//!
//! The VERIFIER half lives in [`zkml_reduction::committed_cast_lean`] and is
//! re-exported below, so every call site still spells
//! `crate::committed_cast_lean::LeanParams` / `verify_lean_cast` and no
//! transcript byte moves. `COMMITTED_CAST_BUILD.md` §4.1, and the split follows
//! `hash_pcs`'s precedent exactly: what stayed here is what needs
//! `LigeroProverState` — a type `zkml-reduction` may not name
//! (`tcb_scan::banned_prover_names`).
//!
//! Read the moved module's doc for the design. What is here:
//! [`LeanWitness`], [`build_witness`], [`prove_lean_cast`],
//! [`prove_from_witness`], and the two private helpers only they use.

pub use zkml_reduction::committed_cast_lean::*;

#[cfg_attr(feature = "field_k3", allow(unused_imports))]
use crate::committed_cast::prove_logup_virtual;
use crate::goldilocks::{challenge_goldilocks2, Goldilocks as B, Ext as E};
use crate::hash_pcs::{commit_owned_maybe_gpu, LigeroPcs, MultilinearPcsProve, MultilinearPcs};
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::prove3_ext_stacked;
use crate::transcript::Transcript;
use ark_ff::{One, Zero};
use rayon::prelude::*;


fn split_limbs(v: u128, widths: &[u32]) -> Vec<u64> {
    let mut out = Vec::with_capacity(widths.len());
    let mut rest = v;
    for &w in widths {
        out.push((rest & ((1u128 << w) - 1)) as u64);
        rest >>= w;
    }
    out
}

// ---------------------------------------------------------------------------
// The witness
// ---------------------------------------------------------------------------

pub struct LeanWitness {
    pub cols: Vec<Vec<B>>,
    /// Indices whose `|w| ≥ T` — the PUBLIC sparse exception list, ascending.
    pub exceptions: Vec<usize>,
}

/// One rayon task's share of the elements. Every live site is `2^18 … 2^25`
/// (`docs/findings/ftree-wit-side-and-ccast-lean-2026-10-01.md` §4.1), so this
/// always splits; at the test shapes (`2^5`) it degenerates to a single chunk
/// and the body is the serial loop it has always been. It is the length
/// threshold: `par_chunks` on a short array is a pessimisation, and one chunk
/// is not a parallel map at all.
const WIT_CHUNK: usize = 1 << 14;

/// Build the honest witness. `None` exactly where an honest prover cannot
/// proceed: a wide value that is not an exact dyadic at `frac_bits`, a
/// non-canonical target, or a residual outside the half-ulp bound.
///
/// A SATURATING element (`|w| ≥ T`) goes on the exception list and is checked by
/// the saturation branch instead of the residual bound.
///
/// **PARALLEL, AND THE RISK IS ORDERING, NOT ARITHMETIC.** Elements are
/// independent — nothing is contracted across the loop and no field op is
/// reassociated — so the only thing a parallel map can break is WHERE a value
/// lands. Two things pin that: the columns are pre-sized and written
/// POSITIONALLY (`cs[c][j] = v`, not `push`), so a chunk cannot move another
/// chunk's output; and `exceptions` is flattened in chunk order, which is
/// ascending, which is the one order the list's contract names (`LeanWitness`).
pub fn build_witness<T: crate::dyadic::Dyadic>(
    wide: &[B],
    out: &[T],
    p: &LeanParams,
) -> Option<LeanWitness> {
    // H22 (1:1 port): routed by the padded slot count: 8 -> A2a,
    // 16 -> A2b, any other count -> the host body below.
    if let Some(r) = crate::gpu1to1_hook!(A2a, "H22:a2a.witness", {
        if p.supported() && slots(p).0.len() == 8 { crate::gpu1to1::a2a::hook_witness(wide, out, p) } else { None }
    }) {
        return r;
    }
    if let Some(r) = crate::gpu1to1_hook!(A2b, "H22:a2b.witness", {
        if p.supported() && slots(p).0.len() == 16 { crate::gpu1to1::a2b::hook_witness(wide, out, p) } else { None }
    }) {
        return r;
    }
    if !p.supported() || wide.len() != out.len() {
        { tr(line!()); return None; }
    }
    let lay = layout(p);
    // The fp8 constants; on the bf16 arm the half-ulp is the row's own and
    // saturation is unreachable, so neither is consulted (`Alphabet`'s doc).
    let fp8 = p.alphabet == Alphabet::Fp8;
    // WHICH Z1 — `LeanParams::row_halfulp`. SCALED multiplies the residual by the
    // `q` column and bounds it by the constant `HB`; PER-ROW has no factor at all
    // and bounds it by the row's own half-ulp, which rides in `L_Q`'s slot. fp8 is
    // scaled through frac 40 and per-row above it; bf16 has always been per-row.
    // SATURATION is an alphabet property, not a regime one, so it stays on `fp8`.
    let scaled = !p.row_halfulp();
    let (hb_const, t) = if fp8 { (p.hb(), p.t()) } else { (0, i128::MAX) };
    let grid = crate::fp8::grid();
    let n = wide.len();
    let mut cols = vec![vec![B::zero(); n]; lay.n_cols];

    // Carve EVERY column at the same boundaries, so one task owns one
    // contiguous slice of all of them and the element loop below is unchanged
    // except that `push` becomes an indexed store.
    let exceptions: Vec<usize> = {
    let mut rest: Vec<&mut [B]> = cols.iter_mut().map(|c| &mut c[..]).collect();
    let mut tasks: Vec<(usize, usize, Vec<&mut [B]>)> = Vec::with_capacity(n / WIT_CHUNK + 1);
    let mut off = 0usize;
    while off < n {
        let len = WIT_CHUNK.min(n - off);
        let mut here = Vec::with_capacity(rest.len());
        for r in rest.iter_mut() {
            let (a, b) = std::mem::take(r).split_at_mut(len);
            here.push(a);
            *r = b;
        }
        tasks.push((off, len, here));
        off += len;
    }

    let per_chunk: Option<Vec<Vec<usize>>> = tasks
        .par_iter_mut()
        .map(|&mut (off, len, ref mut cs)| {
            let mut exceptions = Vec::new();
            for j in 0..len {
                let i = off + j;
                let (wv, ov) = (wide[i], out[i]);
                // `w_bits − 1`, not 64: the `w` limbs bound `|w| < 2^(w_bits−1)`, so a
                // wider magnitude has nowhere to go. Decomposing at 64 and letting
                // `split_limbs` MASK the overflow built a witness the verifier's
                // recomposition tie then refused — a COMPLETENESS failure arriving as a
                // forgery. `None` here says "this prover cannot proceed", which is what
                // the function's contract promises.
                let (sgn, mag) =
                    crate::wide::decompose_exact_dyadic::<B>(wv, p.frac_bits, p.w_bits() - 1)?;
                let w_int: i128 = if sgn { -(mag as i128) } else { mag as i128 };
                // `(a, q)` in the scaled regime, `(a, hb)` in the per-row one — `L_Q`
                // holds the second.
                let (a_int, q_int) = pair_of_on(ov, p, grid)?;

                let saturating = fp8 && (mag as i128) >= t;
                if saturating {
                    // The reference's saturation branch: `±max` with a matching sign, on
                    // the `k = K_MAX` row — whose `L_Q` entry is `q = 1` scaled and its
                    // own half-ulp `HB` per-row. Same row, named in this regime's
                    // coordinates; `verify_lean_cast`'s AC-6 is the twin of this line.
                    let top_second = if scaled { 1 } else { hb_const };
                    if a_int != if sgn { -t } else { t } || q_int != top_second {
                        { tr(line!()); return None; }
                    }
                    exceptions.push(i);
                }
                // Listed elements are excluded from Z1, so any in-range `U` will do;
                // `HB` (residual 0) is the canonical filler and keeps `V = HB` too.
                let hb = if scaled { hb_const } else { q_int };
                let u_int: i128 = if saturating {
                    hb
                } else if scaled {
                    hb - q_int * (w_int - a_int)
                } else {
                    hb - (w_int - a_int)
                };
                let v_int: i128 = 2 * hb - u_int;
                if u_int < 0 || v_int < 0 {
                    { tr(line!()); return None; } // residual outside the half-ulp bound (AC-3)
                }

                cs[L_W][j] = embed_i128(w_int);
                cs[L_A][j] = embed_i128(a_int);
                cs[L_Q][j] = embed_i128(q_int);
                if let Some(c) = lay.u_col {
                    cs[c][j] = embed_i128(u_int);
                }
                if let Some(c) = lay.v_col {
                    cs[c][j] = embed_i128(v_int);
                }
                if let Some((base, ref ws)) = lay.u_limb {
                    for (k, l) in split_limbs(u_int as u128, ws).into_iter().enumerate() {
                        cs[base + k][j] = B::from(l);
                    }
                }
                if let Some((base, ref ws)) = lay.v_limb {
                    for (k, l) in split_limbs(v_int as u128, ws).into_iter().enumerate() {
                        cs[base + k][j] = B::from(l);
                    }
                }
                if let Some((base, ref ws)) = lay.w_limb {
                    let shifted = w_int + p.woff();
                    if shifted < 0 {
                        { tr(line!()); return None; }
                    }
                    for (k, l) in split_limbs(shifted as u128, ws).into_iter().enumerate() {
                        cs[base + k][j] = B::from(l);
                    }
                }
            }
            Some(exceptions)
        })
        .collect();

    // Chunks are in index order and each chunk's list is ascending, so the
    // flatten is the same ascending list the serial `push` produced.
    per_chunk?.into_iter().flatten().collect()
    };
    Some(LeanWitness { cols, exceptions })
}

// `merged_table` — the non-mutation twin of `merged_table_active` — is DELETED,
// not moved: it had no caller left once the mutation-aware form became the only
// one both sides build the table from, and a second body for the LogUp table is
// precisely the sibling `MEMORY: fix-one-grep-for-siblings` is about.

/// **THE ONE FAMILY THAT IS EXEMPT FROM `K_MAX_OPENINGS`, BY NAME.**
///
/// Since `docs/findings/activation-commitment-hiding.md` §3,
/// `LigeroProverState::charge_open` meters OPEN commitments too. The committed
/// cast cannot live under that meter and it is the only family that cannot:
///
/// * its per-element opening count is `|exceptions| + 2 + |out_claims|` on
///   `L_A` (and `|exceptions| + 3` on `L_W`), and **`|exceptions|` is
///   DATA-DEPENDENT** — it is the list of fp8-SATURATING elements
///   ([`lean_witness`]), one `index_point` opening of `L_W`/`L_A`/`L_Q` each.
///   Nothing bounds it but the data, so no constant can;
/// * and the budget it would be spending does not exist: [`QUERIES`] is **40**,
///   `hash_pcs::pad_len` returns 0 outright below `MIN_PCS_QUERIES = 342`, so
///   every commitment of this family has `pad_cols == 0` at every width. `K` is
///   the number of openings a pad was SIZED for; there is no pad here to size.
///
/// **The assert is what keeps the exemption honest.** It fires the day [`QUERIES`]
/// moves to a shipped `T`, at which point the pad exists, the exemption becomes a
/// real privacy waiver, and the openings have to be BATCHED
/// (`resident::reduce::verify_batch_claims`, the row-scale precedent) instead.
/// Gated by `zkml_proto::redteam_acthide::the_committed_cast_is_the_one_family_
/// exempt_from_the_opening_meter`, which pins the count and the reason.
///
/// The only other proving path that may call `exempt_from_k_rule` is
/// `stark::train::ext::exempt_the_parked_training_family` (the parked training /
/// backward families, swept 2026-09-21); nothing else may.
fn exempt_the_unpaddable_cast_family(
    pcs: &LigeroPcs,
    n_vars: usize,
    provers: &[crate::hash_pcs::LigeroProverState<B>],
) {
    assert_eq!(
        zkml_reduction::hash_pcs::pad_len(n_vars, pcs.queries, true),
        0,
        "the committed cast's exemption from `K_MAX_OPENINGS` is valid ONLY because this \
         family cannot buy a hiding pad at any width (`QUERIES` = {}, below \
         `MIN_PCS_QUERIES`). A `T` that CAN pad makes the exemption a privacy waiver: batch \
         the `|exceptions| + 2 + |out_claims|` openings of `L_A` into one \
         `verify_batch_claims` instead.",
        pcs.queries
    );
    for pr in provers {
        pr.exempt_from_k_rule();
    }
}

pub fn prove_lean_cast<T: crate::dyadic::Dyadic>(
    wide: &[B],
    out: &[T],
    n_vars: usize,
    p: &LeanParams,
    out_claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
) -> Option<(Vec<EvalClaim<E>>, LeanCastProof)> {
    // `arg.ccast_lean` (`resident::reduce`) brackets THIS function, so the
    // witness build is inside that leaf and was inside no key at all. `ccl.` is
    // not a `profile::ALL_LEAF_PREFIXES` prefix, so it adds to no leaf sum.
    #[cfg(feature = "cuda_kernels")]
    let _site = crate::gpu1to1::a2a::site_scope();
    let wit = crate::profile::timed("ccl.witness", || build_witness(wide, out, p))?;
    prove_from_witness(&wit, n_vars, p, out_claims, transcript)
}

/// **THE `ccl.*` ROWS PARTITION `arg.ccast_lean`.** In call order:
/// `ccl.witness` (in [`prove_lean_cast`]), `ccl.data_commit`, `ccl.exc_open`,
/// `ccl.table_build`, `ccl.ftree_lift`, `ccl.lookup`, `ccl.col_open` (×2),
/// `ccl.zc_build`, `ccl.zerocheck`, `ccl.claim_open`. They are pairwise
/// DISJOINT, so their sum is a lower bound on the leaf. None of them is a
/// [`crate::profile::ALL_LEAF_PREFIXES`] prefix, so none is added to the leaf
/// sum — they describe the `arg.` leaf without inflating it (§0 of
/// `docs/findings/prove-leaf-profile-l16-2026-09-24.md`).
///
/// The difference used to be read as "the absorbs". It was not: at
/// `L=16 × seq 4096` it was ≈220 s of un-parallelised `Vec<E>` building, which
/// `ccl.zc_build` now measures instead of leaving to subtraction
/// (`docs/findings/ftree-wit-side-and-ccast-lean-2026-10-01.md` §4.3). And the
/// old claim that "every one of them is serial: this function holds the
/// `&mut Transcript`" is true only of the four OPENING loops: `ccl.witness`,
/// `ccl.table_build` and `ccl.zc_build` touch no transcript, and the first and
/// last of those are now parallel maps.
pub fn prove_from_witness(
    wit: &LeanWitness,
    n_vars: usize,
    p: &LeanParams,
    out_claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
) -> Option<(Vec<EvalClaim<E>>, LeanCastProof)> {
    let _bkt = crate::profile::scope_cpu("bkt.ccast_lean");
    if !p.supported() {
        return None;
    }
    let lay = layout(p);
    let n = 1usize << n_vars;
    if wit.cols.len() != lay.n_cols || wit.cols.iter().any(|c| c.len() != n) {
        return None;
    }
    if wit.exceptions.iter().any(|&i| i >= n) {
        return None;
    }
    let pcs = LigeroPcs { queries: QUERIES };

    // 1. Commit every column and absorb, before any challenge. The exception
    //    list is public and is absorbed here too, so it is fixed before `λ`.
    let mut provers = Vec::with_capacity(lay.n_cols);
    let mut col_comms = Vec::with_capacity(lay.n_cols);
    {
        let _g = crate::profile::scope("ccl.data_commit");
        let gpu = zkml_reduction::runtime::flag("ZKML_CAST_COMMIT_GPU");
        for c in &wit.cols {
            let (pr, cm) = if gpu {
                commit_owned_maybe_gpu(&pcs, crate::backend::par_to_vec(c), n_vars, false, true)
            } else {
                MultilinearPcs::<B>::commit(&pcs, c, n_vars)
            };
            provers.push(pr);
            col_comms.push(cm);
        }
    }
    exempt_the_unpaddable_cast_family(&pcs, n_vars, &provers);
    transcript.absorb_bytes(domain_label(p));
    transcript.absorb_bytes(&p.frac_bits.to_le_bytes());
    transcript.absorb_bytes(&p.range_bits.to_le_bytes());
    transcript.absorb_bytes(&[p.bound_w as u8]);
    transcript.absorb_bytes(&(n_vars as u32).to_le_bytes());
    for cm in &col_comms {
        MultilinearPcs::<B>::absorb_commitment(&pcs, cm, transcript);
    }
    transcript.absorb_bytes(&(wit.exceptions.len() as u32).to_le_bytes());
    for &i in &wit.exceptions {
        transcript.absorb_bytes(&(i as u32).to_le_bytes());
    }

    // 2. The exception list, checked at each listed element's own binary point.
    let mut exc_open = Vec::with_capacity(wit.exceptions.len());
    let mut exc_proof = Vec::with_capacity(wit.exceptions.len());
    // THREE openings per exception and `|exceptions|` is DATA-DEPENDENT (see
    // `exempt_the_unpaddable_cast_family`) — the one term in this function
    // nothing bounds, so it is the one that has to be measured, not derived.
    let _ge = crate::profile::scope("ccl.exc_open");
    for &i in &wit.exceptions {
        let pt = index_point(i, n_vars);
        let (wv, wp) = pcs.open_ext(&provers[L_W], &pt, transcript);
        let (av, ap) = pcs.open_ext(&provers[L_A], &pt, transcript);
        let (qv, qp) = pcs.open_ext(&provers[L_Q], &pt, transcript);
        exc_open.push([wv, av, qv]);
        exc_proof.push([wp, ap, qp]);
    }
    drop(_ge);

    // 3. The ONE merged lookup. Its witness is VIRTUAL: every entry is an affine
    //    form in the committed columns, so nothing extra is committed.
    let (lambda, mu) = fold_challenges(transcript);
    let (sl, widths) = active_slots(p);
    let _gt = crate::profile::scope("ccl.table_build");
    let table = merged_table_active(p, lambda, mu, &sl, &widths);
    // 1:1 port (A2c): the cast's device copies leave the mirror at return.
    #[cfg(feature = "cuda_kernels")]
    let _ms = crate::gpu1to1::a2c::scope_on("a2c.cast");
    // H24b (1:1 port): the tree arm's lifted wvals and table in one twin.
    let wvals_ext: Option<(Vec<E>, Vec<E>)> =
        if cast_ftree_on() { a2c_wvals_ext(&wit.cols, lambda, mu, &sl, &widths, n, &table) } else { None };
    let wvals: Vec<FoldCh> = if wvals_ext.is_some() {
        Vec::new()
    } else if let Some(v) = a2c_wvals(&wit.cols, lambda, mu, &sl, &widths, n) {
        v
    } else if crate::runtime::flag("ZKML_CCL_WVALS_PAR") {
        lookup_wvals_par(&wit.cols, lambda, mu, &sl, &widths, n, WVALS_MIN_LEN)
    } else {
        lookup_wvals(&wit.cols, lambda, mu, &sl, &widths, n)
    };
    let lk_vars = n_vars + sl.len().trailing_zeros() as usize;
    drop(_gt);
    // The flag is read HERE, on the calling thread, and the branch it picks is
    // taken before any of the parallel work below. Reading it inside the tree's
    // `par_iter` bodies would see rayon's default and silently measure the other
    // arm; `the_cast_ftree_arm_survives_the_parallel_region` is the gate.
    let (lookup, pt_b) = if cast_ftree_on() {
        // The LIFT — `CastLookup`'s doc says why the ext seam needs it and what
        // it costs. Timed separately so it is charged to the tree, not hidden.
        let (wvals_e, table_e) = match wvals_ext {
            Some(x) => x,
            None => {
                let _g = crate::profile::scope("ccl.ftree_lift");
                wvals_to_ext(wvals, &table)
            }
        };
        // **THE CAST'S MULTIPLICITY COLUMN CANNOT HIDE, AND NOT BECAUSE THE
        // POLICY SAYS SO.** It is the same class as the requant's and the wide
        // exp's — a histogram of an ACTIVATION — and under a private profile it
        // ought to carry a pad. It cannot: `committed_cast_lean::QUERIES` is 241,
        // `hash_pcs::pad_len` returns 0 below 342, and
        // `hiding_is_a_promise_here` therefore refuses a hiding commitment at
        // EVERY width this family can reach. So the honest value here is `false`
        // whatever the statement declares, and passing the policy in would be a
        // parameter with one possible answer.
        //
        // It is a REAL HOLE, priced in `docs/findings/activation-commitment-
        // hiding.md`, and it is gated: `logup_ftree::tests::
        // the_cast_family_cannot_hide_its_multiplicities_at_t_40` goes red the
        // day this family's `T` moves, which is the day this line has to start
        // reading a policy.
        let hide_m = zkml_reduction::logup_ftree_verify::multiplicity_hides(
            table_e.len().next_power_of_two().trailing_zeros() as usize,
            pcs.queries,
            true,
        );
        debug_assert!(!hide_m, "T = 40: the cast cannot pad — see the gate");
        // The lookup itself. Disjoint from `ccl.ftree_lift` above by
        // construction — the two must not overlap or the `ccl.*` rows stop
        // partitioning `arg.ccast_lean`. Its own children are `arg.ftree.*`
        // leaves, which are shared with every OTHER lookup family in the run;
        // this key is the only way to say how much of them is the cast's.
        let (f, zeta) = crate::profile::timed("ccl.lookup", || {
            crate::logup_ftree::prove_ftree_virtual(&wvals_e, &table_e, &pcs, transcript, hide_m)
        })?;
        (CastLookup::FTree(f), zeta)
    } else {
        let (inst, pt) = crate::profile::timed("ccl.lookup", || {
            prove_cast_logup(&wvals, &table, &pcs, transcript)
        })?;
        (CastLookup::Logup(inst), pt)
    };
    let lk_lo = pt_b[..n_vars].to_vec();
    let mut open_lk = Vec::with_capacity(lay.n_cols);
    let mut open_lk_proof = Vec::with_capacity(lay.n_cols);
    {
        let _g = crate::profile::scope("ccl.col_open");
        for pr in &provers {
            let (v, pf) = pcs.open_ext(pr, &lk_lo, transcript);
            open_lk.push(v);
            open_lk_proof.push(pf);
        }
    }
    let _ = lk_vars;

    // 4. Z1, one degree-2 zero-check stacked over two product slots.
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    // FUSED (#109 P3): round 0 reads the two stacked slots through `zc_rows`;
    // `ccl.zc_build` is now only `eq(τ,·)` and the exception mask.
    // H23 (1:1 port): routed by the padded slot count, as H22.
    let zc_dev = crate::gpu1to1_hook_t!(A2a, "H23:a2a.zc0", transcript, {
        if slots(p).0.len() == 8 { crate::gpu1to1::a2a::hook_zerocheck(wit, p, n, &tau, transcript) } else { None }
    });
    let zc_dev = match zc_dev {
        Some(r) => Some(r),
        None => crate::gpu1to1_hook_t!(A2b, "H23:a2b.zc0", transcript, {
            if slots(p).0.len() == 16 {
                crate::gpu1to1::a2b::hook_zerocheck(wit, p, n, &tau, transcript)
            } else {
                None
            }
        }),
    };
    let (_zsum, zc, zpt, _, zc_f, zc_g) = match zc_dev {
        Some(r) => r,
        None => {
    let at = crate::profile::timed("ccl.zc_build", || zc_rows(wit, &lay, p, n, &tau));
    let r = {
        let _g = crate::profile::scope("ccl.zerocheck");
        prove3_ext_stacked(n, [true; 2], &at, transcript)
    };
    drop(at);
    r
        }
    };
    let zlo = zpt[..n_vars].to_vec();
    let mut open_zc = Vec::with_capacity(lay.n_cols);
    let mut open_zc_proof = Vec::with_capacity(lay.n_cols);
    {
        let _g = crate::profile::scope("ccl.col_open");
        for pr in &provers {
            let (v, pf) = pcs.open_ext(pr, &zlo, transcript);
            open_zc.push(v);
            open_zc_proof.push(pf);
        }
    }

    // 5. Claim interface. `a` IS the fp8 value scaled by the public `2^f`, so
    //    the incoming claim ties to it directly.
    let _gq = crate::profile::scope("ccl.claim_open");
    let mut a_at = Vec::with_capacity(out_claims.len());
    let mut a_at_proof = Vec::with_capacity(out_claims.len());
    for c in out_claims {
        if c.point.len() != n_vars {
            return None;
        }
        let (v, pf) = pcs.open_ext(&provers[L_A], &c.point, transcript);
        a_at.push(v);
        a_at_proof.push(pf);
    }
    crate::cast::absorb_claims_ext(transcript, out_claims);
    let rho = crate::cast::post_reveal_point(transcript, n_vars);
    let (w_at, w_at_proof) = pcs.open_ext(&provers[L_W], &rho, transcript);
    let inv_frac = lift(crate::wide::pow2::<B>(-(p.frac_bits as i32)));
    let in_claims = vec![EvalClaim { point: rho, value: w_at * inv_frac }; out_claims.len()];
    drop(_gq);

    Some((
        in_claims,
        LeanCastProof {
            col_comms,
            exceptions: wit.exceptions.iter().map(|&i| i as u32).collect(),
            exc_open,
            exc_proof,
            lookup,
            open_lk,
            open_lk_proof,
            zc,
            zc_f,
            zc_g,
            open_zc,
            open_zc_proof,
            a_at,
            a_at_proof,
            w_at,
            w_at_proof,
        },
    ))
}

/// H24b, the A2c twin of the tree arm's witness and table (k = 3: the E plan).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "cuda_kernels"), allow(unused_variables))]
fn a2c_wvals_ext(
    cols: &[Vec<B>],
    lambda: FoldCh,
    mu: FoldCh,
    sl: &[Slot],
    widths: &[u32],
    n: usize,
    table: &[FoldCh],
) -> Option<(Vec<E>, Vec<E>)> {
    #[cfg(not(feature = "field_k3"))]
    return crate::gpu1to1_hook!(
        A2c,
        "H24b:a2c.wvals",
        crate::gpu1to1::a2c::hook_wvals_ext(cols, lambda, mu, sl, widths, n, table)
    );
    #[cfg(feature = "field_k3")]
    return crate::gpu1to1_hook!(
        A2c,
        "H24b:a2c.wvals",
        crate::gpu1to1::a2c::hook_wvals_ext3(cols, lambda, mu, sl, widths, n, table)
    );
}

/// H24, the A2c twin of [`lookup_wvals`] (k = 2 only; the LogUp arm is host at k = 3).
#[cfg_attr(not(feature = "cuda_kernels"), allow(unused_variables))]
fn a2c_wvals(
    cols: &[Vec<B>],
    lambda: FoldCh,
    mu: FoldCh,
    sl: &[Slot],
    widths: &[u32],
    n: usize,
) -> Option<Vec<FoldCh>> {
    #[cfg(not(feature = "field_k3"))]
    return crate::gpu1to1_hook!(
        A2c,
        "H24:a2c.wvals",
        crate::gpu1to1::a2c::hook_wvals(cols, lambda, mu, sl, widths, n)
    );
    #[cfg(feature = "field_k3")]
    {
        let _ = (cols, lambda, mu, sl, widths, n);
        None
    }
}

/// The tree arm's E copies of witness and table: a lift at k = 2, a move at k = 3.
fn wvals_to_ext(w: Vec<FoldCh>, t: &[FoldCh]) -> (Vec<E>, Vec<E>) {
    #[cfg(not(feature = "field_k3"))]
    return (w.par_iter().map(|&x| lift(x)).collect(), t.iter().map(|&x| lift(x)).collect());
    #[cfg(feature = "field_k3")]
    return (w, t.to_vec());
}

/// The LogUp arm on the fold's field: base at k = 2, the ext form at k = 3.
fn prove_cast_logup(
    w: &[FoldCh],
    table: &[FoldCh],
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
) -> Option<(LogupInstVirtual, Vec<E>)> {
    #[cfg(not(feature = "field_k3"))]
    return prove_logup_virtual(w, table, pcs, transcript);
    #[cfg(feature = "field_k3")]
    return crate::committed_cast::prove_logup_virtual_ext(w, table, pcs, transcript);
}

/// The merged lookup's witness, slot by slot in `sl` order.
fn lookup_wvals(
    cols: &[Vec<B>],
    lambda: FoldCh,
    mu: FoldCh,
    sl: &[Slot],
    widths: &[u32],
    n: usize,
) -> Vec<FoldCh> {
    let mut wvals: Vec<FoldCh> = Vec::with_capacity(sl.len() * n);
    for &s in sl {
        let tag = mu * fold_up(B::from(slot_tag(widths, s)));
        match s {
            Slot::Fold => {
                for i in 0..n {
                    wvals.push(fold_up(cols[L_A][i]) + lambda * fold_up(cols[L_Q][i]));
                }
            }
            Slot::Range(c, _) => {
                for i in 0..n {
                    wvals.push(fold_up(cols[c][i]) + tag);
                }
            }
            Slot::Pad(_) => {
                for _ in 0..n {
                    wvals.push(tag);
                }
            }
        }
    }
    wvals
}

/// One rayon task's share of a `wvals` slot.
const WVALS_MIN_LEN: usize = 1 << 16;

/// [`lookup_wvals`] in parallel. An indexed `par_extend` writes each slot by
/// element index into the presized storage, unzeroed.
fn lookup_wvals_par(
    cols: &[Vec<B>],
    lambda: FoldCh,
    mu: FoldCh,
    sl: &[Slot],
    widths: &[u32],
    n: usize,
    min_len: usize,
) -> Vec<FoldCh> {
    let mut wvals: Vec<FoldCh> = Vec::with_capacity(sl.len() * n);
    for &s in sl {
        let tag = mu * fold_up(B::from(slot_tag(widths, s)));
        let slot = (0..n).into_par_iter().with_min_len(min_len);
        match s {
            Slot::Fold => {
                wvals.par_extend(slot.map(|i| fold_up(cols[L_A][i]) + lambda * fold_up(cols[L_Q][i])))
            }
            Slot::Range(c, _) => wvals.par_extend(slot.map(|i| fold_up(cols[c][i]) + tag)),
            Slot::Pad(_) => wvals.par_extend(slot.map(|_| tag)),
        }
    }
    wvals
}

/// Z1's three stacked columns — **the block that carried the ≈220 s nobody
/// measured.** It was the whole of `bkt.ccast_lean`'s unkeyed residue at
/// `L=16 × seq 4096` (`docs/findings/ftree-wit-side-and-ccast-lean-2026-10-01.md`
/// §4.3, which could only derive it by subtraction); its caller now wraps it in
/// `ccl.zc_build`. `ccl.` is not an `ALL_LEAF_PREFIXES` prefix, so the key
/// measures the block without inflating any leaf sum.
///
/// **PARALLEL, and the risk is ORDERING, not arithmetic.** Each column is one
/// indexed `0..2n` range map, so a value's position is its index and not the
/// order some thread got to it; nothing is contracted across the range and no
/// field op is reassociated. `eq_weights_ext` is `goldilocks::eq_weights`, parallel
/// since #109 P1 (tensor split, gated positionally against the serial body).
///
/// **No longer on the prove path (#109 P3):** the prover reads the same values
/// through [`zc_rows`] inside the zero-check's round 0. Kept verbatim as the
/// positional reference and the A/B baseline.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn zc_columns_materialized(
    wit: &LeanWitness,
    lay: &Layout,
    p: &LeanParams,
    n: usize,
    tau: &[E],
) -> (Vec<E>, Vec<E>, Vec<E>) {
    let eq = eq_weights_ext(tau);
    let mut exc_mask = vec![B::one(); n];
    for &i in &wit.exceptions {
        exc_mask[i] = B::zero();
    }
    // What scales the residual and what bounds it, per REGIME — the prover's
    // twin of the verifier's `(q_term, hb)` branch (`LeanParams::row_halfulp`).
    let scaled = !p.row_halfulp();
    let hb_const = if scaled { lift(embed_i128(p.hb())) } else { E::zero() };
    let u_of = |i: usize| -> B { u_value(&wit.cols, lay, i) };

    // Index `j < n` is slot 0 (`q · (w − a)`, or `1 · (w − a)` per-row), `j ≥ n`
    // is slot 1 (`(U − HB) · 1`, with the row's own `hb` column per-row) — the
    // two `for i in 0..n` loops this replaces, stacked in the same order.
    // `with_min_len` keeps rayon off ranges too short to pay for a split; every
    // live site is `n ≥ 2^18`, the tests are `2^5`.
    let par = |f: &(dyn Fn(bool, usize) -> E + Sync)| -> Vec<E> {
        (0..2 * n)
            .into_par_iter()
            .with_min_len(1 << 12)
            .map(|j| if j < n { f(false, j) } else { f(true, j - n) })
            .collect()
    };
    let wcol = par(&|_, i| eq[i] * lift(exc_mask[i]));
    let mut fcol = par(&|slot1, i| {
        if !slot1 {
            if scaled { lift(wit.cols[L_Q][i]) } else { E::one() }
        } else {
            let hb = if scaled { hb_const } else { lift(wit.cols[L_Q][i]) };
            lift(u_of(i)) - hb
        }
    });
    let gcol =
        par(&|slot1, i| if !slot1 { lift(wit.cols[L_W][i] - wit.cols[L_A][i]) } else { E::one() });
    if mutf(2) {
        for v in fcol.iter_mut() {
            *v = E::zero();
        }
    }
    (wcol, fcol, gcol)
}

/// [`zc_columns_materialized`] read one element at a time: `zc_rows(..)(i) =
/// (w, [(f, g); slot])` at stacked index `j·n + i`, both slots live (#109 P3). `mutf(2)` is read here,
/// on the calling thread (it is `thread_local`).
/// `zc_rows_is_zc_columns_element_for_element` is the gate.
pub(crate) fn zc_rows<'a>(
    wit: &'a LeanWitness,
    lay: &'a Layout,
    p: &LeanParams,
    n: usize,
    tau: &[E],
) -> impl Fn(usize) -> (E, [[E; 2]; 2]) + Sync + 'a {
    let eq = eq_weights_ext(tau);
    let mut exc_mask = vec![B::one(); n];
    for &i in &wit.exceptions {
        exc_mask[i] = B::zero();
    }
    let scaled = !p.row_halfulp();
    let hb_const = if scaled { lift(embed_i128(p.hb())) } else { E::zero() };
    let zero_f = mutf(2);
    move |i| {
        let w = eq[i] * lift(exc_mask[i]);
        let q = lift(wit.cols[L_Q][i]);
        let (f0, hb) = if scaled { (q, hb_const) } else { (E::one(), q) };
        let f1 = lift(u_value(&wit.cols, lay, i)) - hb;
        let (f0, f1) = if zero_f { (E::zero(), E::zero()) } else { (f0, f1) };
        (w, [[f0, lift(wit.cols[L_W][i] - wit.cols[L_A][i])], [f1, E::one()]])
    }
}

/// `U` at element `i`, direct or recomposed from its limbs.
fn u_value(cols: &[Vec<B>], lay: &Layout, i: usize) -> B {
    if let Some(c) = lay.u_col {
        return cols[c][i];
    }
    let (base, ws) = lay.u_limb.as_ref().expect("limbed layout");
    let mut acc = B::zero();
    let mut sh = 0u32;
    for (j, &w) in ws.iter().enumerate() {
        acc += B::from(1u64 << sh) * cols[base + j][i];
        sh += w;
    }
    acc
}

/// `U`'s OPENING at a point, direct or recomposed — the verifier's twin of
/// [`u_value`], and the reason `V` never needs a column.

#[cfg(test)]
mod tests;
