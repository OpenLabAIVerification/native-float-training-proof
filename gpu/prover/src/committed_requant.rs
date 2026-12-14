//! **The committed softmax division-requant, PROVER half.**
//!
//! The verifier half — and the whole design, the slot count, the two obligations
//! the reveal arm cannot express, and the reason this is not on the wire — is
//! [`zkml_reduction::committed_requant`], re-exported below so call sites spell
//! one path. What is here is only what needs `LigeroProverState`, a type
//! `zkml-reduction` may not name (`tcb_scan::banned_prover_names`); the split
//! follows `committed_wide_exp`'s precedent exactly.

pub use zkml_reduction::committed_requant::*;

use crate::committed_cast::prove_logup_virtual_ext;
use crate::goldilocks::{challenge_goldilocks2, Goldilocks as B, Ext as E};
use crate::hash_pcs::{commit_owned_maybe_gpu, LigeroPcs, MultilinearPcs, MultilinearPcsProve};
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::{eval_base_at_ext, prove3_ext_stacked};
use crate::transcript::Transcript;

/// Rows per task of [`build_witness_rows`] on the prove path.
pub const CREQ_WITNESS_CHUNK_ROWS: usize = 16;

/// `ZKML_CREQ_WITNESS_PAR`: cost only (`FLAGS.md`).
pub fn creq_witness_par_on() -> bool {
    crate::runtime::flag("ZKML_CREQ_WITNESS_PAR")
}

/// [`build_witness`] per `chunk_rows` rows, columns joined in row order.
pub fn build_witness_rows(
    p: &ReqParams,
    z: &[i128],
    d: &[u128],
    cols_per_row: usize,
    chunk_rows: usize,
) -> Option<ReqArgWitness> {
    use rayon::prelude::*;
    if chunk_rows == 0
        || chunk_rows >= d.len()
        || cols_per_row == 0
        || z.len() != d.len() * cols_per_row
    {
        return build_witness(p, z, d, cols_per_row);
    }
    // The body reads `d[i / cols_per_row]`, so chunks start on a row border.
    let parts: Vec<ReqArgWitness> = d
        .par_chunks(chunk_rows)
        .zip(z.par_chunks(chunk_rows * cols_per_row))
        .map(|(dc, zc)| build_witness(p, zc, dc, cols_per_row))
        .collect::<Option<_>>()?;
    let cols = (0..parts[0].cols.len())
        .into_par_iter()
        .map(|c| {
            let mut col = Vec::with_capacity(z.len());
            parts.iter().for_each(|w| col.extend_from_slice(&w.cols[c]));
            col
        })
        .collect();
    Some(ReqArgWitness { cols })
}

/// Prove one block from the SAME `z` the reveal arm reveals.
///
/// `z[i]` is the scaled numerator `N·2^(out_frac − num_frac)` as a centred
/// integer — `prove_softmax_requant_matrix_ext`'s own `z`, so the two arms are
/// fed from one witness and the requantized output cannot diverge between them.
#[allow(clippy::too_many_arguments)]
pub fn prove_committed_requant(
    p: &ReqParams,
    n_row_vars: usize,
    n_col_vars: usize,
    z: &[i128],
    d_int: &[u128],
    d_field: &[B],
    attn_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    // **IS THIS RUN PRIVATE?** — the statement's `hiding.weights() ||
    // hiding.x0()`, threaded from `AttnPublic::private_run`. It decides whether
    // this family's fraction-tree MULTIPLICITY COLUMN carries a hiding pad, via
    // `logup_ftree_verify::multiplicity_hides`, which is where the argument and
    // the `T`-ceiling live. Not a hiding bit itself.
    private: bool,
    // `HidingPolicy::ACTIVATIONS` (`AttnPublic::hide_activations`). With
    // `private` it selects the FUSED hiding arm — `requant_fused`.
    acts: bool,
) -> Option<(EvalClaim<E>, CommittedRequantProof)> {
    // A4: every column H25 publishes leaves the mirror when this call returns.
    #[cfg(feature = "cuda_kernels")]
    let _a4 = crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::A4).then(|| crate::gpu1to1::mirror::scope("a4"));
    let cpr = 1usize << n_col_vars;
    let wit = crate::profile::timed("creq.witness", || {
        if let Some(r) =
            crate::gpu1to1_hook!(A4, "H25:a4.witness", crate::gpu1to1::a4::hook_witness(p, z, d_int, cpr))
        {
            r
        } else if creq_witness_par_on() {
            build_witness_rows(p, z, d_int, cpr, CREQ_WITNESS_CHUNK_ROWS)
        } else {
            build_witness(p, z, d_int, cpr)
        }
    })?;
    prove_from_witness(
        p, n_row_vars, n_col_vars, &wit, d_int, d_field, attn_claim, transcript, private, acts,
    )
}

/// The prover proper, over columns the caller supplies.
///
/// Public and separate from [`prove_committed_requant`] so a red-team test can
/// hand it a DISHONEST witness — the forgeries in `tests.rs` all enter here. It
/// therefore contains no `debug_assert` on the constraint system: an assert that
/// fires only in debug makes the two profiles disagree about an adversarial
/// input, which is the defect `committed_wide_exp::prove_from_witness`'s comment
/// records catching in the wide-exp prover.
#[allow(clippy::too_many_arguments)]
pub fn prove_from_witness(
    p: &ReqParams,
    n_row_vars: usize,
    n_col_vars: usize,
    wit: &ReqArgWitness,
    d_int: &[u128],
    d_field: &[B],
    attn_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    // **IS THIS RUN PRIVATE?** — the statement's `hiding.weights() ||
    // hiding.x0()`, threaded from `AttnPublic::private_run`. It decides whether
    // this family's fraction-tree MULTIPLICITY COLUMN carries a hiding pad, via
    // `logup_ftree_verify::multiplicity_hides`, which is where the argument and
    // the `T`-ceiling live. Not a hiding bit itself.
    private: bool,
    // `HidingPolicy::ACTIVATIONS` (`AttnPublic::hide_activations`). With
    // `private` it selects the FUSED hiding arm — `requant_fused`.
    acts: bool,
) -> Option<(EvalClaim<E>, CommittedRequantProof)> {
    let _bkt = crate::profile::scope_cpu("bkt.creq");
    if !argument_supported(p) {
        return None;
    }
    let n_vars = n_row_vars + n_col_vars;
    let n = 1usize << n_vars;
    let lay = arg_layout(p);
    if wit.cols.len() != lay.n_cols || wit.cols.iter().any(|c| c.len() != n) {
        return None;
    }
    if d_int.len() != 1usize << n_row_vars
        || d_field.len() != d_int.len()
        || attn_claim.point.len() != n_vars
    {
        return None;
    }
    let pcs = LigeroPcs { queries: QUERIES };

    // 1. Commit every column — or, on the FUSED arm, ONE hiding matrix of all
    //    of them (`FusedRequantArm`) — then absorb the whole public statement.
    let fused = requant_fused(private, acts);
    let (provers, col_comms) = {
        let _g = crate::profile::scope("creq.data_commit");
        let gpu = zkml_reduction::runtime::flag("ZKML_REQUANT_COMMIT_GPU");
        if fused {
            let fnv = fused_n_vars(p, n_vars);
            let (pr, cm) =
                commit_owned_maybe_gpu(&pcs, fused_message(p, &wit.cols, n_vars), fnv, true, gpu);
            (vec![pr], vec![cm])
        } else {
        let mut provers = Vec::with_capacity(lay.n_cols);
        let mut comms = Vec::with_capacity(lay.n_cols);
        for c in &wit.cols {
            let (pr, cm) = if gpu {
                commit_owned_maybe_gpu(&pcs, crate::backend::par_to_vec(c), n_vars, false, true)
            } else {
                MultilinearPcs::<B>::commit(&pcs, c, n_vars)
            };
            provers.push(pr);
            comms.push(cm);
        }
        (provers, comms)
        }
    };
    let mut sink = if fused { PSink::Fused(Vec::new()) } else { PSink::Direct };
    absorb_statement(transcript, p, n_row_vars, n_col_vars, d_int, &col_comms, &pcs);

    // 2. The merged range lookup: one instance, a VIRTUAL witness, GF(p²)-valued
    //    — see `merged_table` for why μ may not be base-field.
    let mu = challenge_goldilocks2(transcript);
    let table = {
        let _g = crate::profile::scope("creq.table_build");
        merged_table(p, mu)
    };
    let wvals = {
        let _g = crate::profile::scope("creq.lookup_witness");
        match crate::gpu1to1_hook!(
            A4,
            "H26:a4.lookup",
            crate::gpu1to1::a4::hook_lookup_witness(p, &wit.cols, mu)
        ) {
            Some(v) => v,
            None => lookup_witness(p, &wit.cols, mu),
        }
    };
    // `None` here is the multiplicity probe refusing an OFF-TABLE witness value,
    // i.e. a range violation caught before an instance exists at all — both arms
    // route through the same `count`, so a range violation is refused
    // identically either way.
    //
    // The flag is read HERE, on the calling thread, and the branch it picks is
    // taken before any of the parallel work below. Reading it inside the tree's
    // `par_iter` bodies would see rayon's default and silently measure the other
    // arm; `the_ftree_arm_survives_the_parallel_region` is the gate.
    let (lookup, pt_b) = if requant_ftree_on() {
        let n_t = table.len().next_power_of_two().trailing_zeros() as usize;
        let hide_m =
            zkml_reduction::logup_ftree_verify::multiplicity_hides(n_t, pcs.queries, private);
        let (f, zeta) =
            crate::logup_ftree::prove_ftree_virtual(&wvals, &table, &pcs, transcript, hide_m)?;
        (RequantLookup::FTree(f), zeta)
    } else {
        let (inst, pt) = prove_logup_virtual_ext(&wvals, &table, &pcs, transcript)?;
        (RequantLookup::Logup(inst), pt)
    };
    drop(table);
    drop(wvals);
    let lk_lo = pt_b[..n_vars].to_vec();
    let (open_lk, open_lk_proof) = sink.all(p, &pcs, &provers, &wit.cols, &lk_lo, transcript);

    // 3. The AFFINE half, discharged by opening at `τ`. Before the sum-check,
    //    because the verifier needs it to build the target — an opening that
    //    landed after the rounds it feeds is the ordering defect this repo keeps
    //    re-finding.
    let (nu, tau) = challenges(transcript, n_vars);
    let (open_tau, open_tau_proof) = sink.all(p, &pcs, &provers, &wit.cols, &tau, transcript);

    // 4. The stacked zero-check.
    //    FUSED (#109 P3): round 0 reads `(w, f, g)` through `zc_rows` and the
    //    `3·8n` E are never stored; same bytes on the transcript.
    //    `creq.zc_build` is now only `eq(τ,·)`.
    let zc_dev = crate::gpu1to1_hook_t!(
        A4,
        "H27:a4.zc0",
        transcript,
        crate::gpu1to1::a4::hook_zerocheck(
            &lay,
            &wit.cols,
            n_col_vars,
            d_int,
            &nu,
            &tau,
            wit.cols[0].len(),
            transcript,
        )
    );
    let (_sum, zc, zpt, _, zc_f, zc_g) = match zc_dev {
        Some(r) => r,
        None => {
    let at = {
        let _g = crate::profile::scope("creq.zc_build");
        zc_rows(&lay, &wit.cols, n_col_vars, d_int, &nu, &tau)
    };
    let (live, at) = at;
    let r = {
        let _g = crate::profile::scope("creq.zerocheck");
        prove3_ext_stacked(wit.cols[0].len(), live, &at, transcript)
    };
    drop(at);
    r
        }
    };
    let zlo = zpt[..n_vars].to_vec();
    let (open_zc, open_zc_proof) = sink.all(p, &pcs, &provers, &wit.cols, &zlo, transcript);

    // 5. The attention claim tie, then the emitted numerator claim.
    let (q_at, q_at_proof) =
        sink.one(p, &pcs, &provers, &wit.cols, lay.q_col, &attn_claim.point, transcript);
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&attn_claim.value));
    transcript.absorb_ext_slice(&attn_claim.point);
    let rho = crate::stark::requant_ext::post_reveal_point(transcript, n_vars);
    let (z_at, z_at_proof) = sink.one(p, &pcs, &provers, &wit.cols, lay.base.z_col, &rho, transcript);
    let fused = sink.discharge(p, &pcs, &provers, &wit.cols, n_vars, transcript);

    let inv_f = crate::goldilocks::lift(crate::wide::pow2::<B>(-(p.out_frac as i32)));
    Some((
        EvalClaim { point: rho, value: z_at * inv_f },
        CommittedRequantProof {
            col_comms,
            lookup,
            open_lk,
            open_lk_proof,
            open_tau,
            open_tau_proof,
            zc,
            zc_f,
            zc_g,
            open_zc,
            open_zc_proof,
            q_at,
            q_at_proof,
            z_at,
            z_at_proof,
            fused,
        },
    ))
}

/// **THE PROVER TWIN OF `committed_requant::ReqSink`** — same two arms, same
/// order, same claim list. As built a site OPENS each column and keeps the
/// proof; fused it EVALUATES the column at the point (`eval_base_at_ext`, the
/// fold the opening's row combination already was), absorbs the value
/// (`absorb_claimed`, the verifier's twin) and records the claim; the one
/// opening happens in [`PSink::discharge`].
enum PSink {
    Direct,
    Fused(Vec<EvalClaim<E>>),
}

impl PSink {
    fn all(
        &mut self,
        p: &ReqParams,
        pcs: &LigeroPcs,
        provers: &[crate::hash_pcs::LigeroProverState<B>],
        cols: &[Vec<B>],
        point: &[E],
        transcript: &mut Transcript,
    ) -> Opens {
        match self {
            PSink::Direct => open_all(pcs, provers, point, transcript),
            PSink::Fused(claims) => {
                use rayon::prelude::*;
                let _g = crate::profile::scope("creq.col_open");
                let vals: Vec<E> = cols.par_iter().map(|c| eval_base_at_ext(c, point)).collect();
                absorb_claimed(transcript, &vals);
                claims.extend(vals.iter().enumerate().map(|(c, &v)| fused_claim(p, point, c, v)));
                (vals, Vec::new())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn one(
        &mut self,
        p: &ReqParams,
        pcs: &LigeroPcs,
        provers: &[crate::hash_pcs::LigeroProverState<B>],
        cols: &[Vec<B>],
        col: usize,
        point: &[E],
        transcript: &mut Transcript,
    ) -> (E, Vec<crate::hash_pcs::LigeroProofExt>) {
        match self {
            PSink::Direct => {
                let (v, pf) = pcs.open_ext(&provers[col], point, transcript);
                (v, vec![pf])
            }
            PSink::Fused(claims) => {
                let dev: Option<Vec<E>> =
                    crate::gpu1to1_hook!(A4, "HA4c:a4.coleval", crate::gpu1to1::a4::hook_col_eval(cols, col, point));
                let v = match dev.as_deref() {
                    Some([v]) => *v,
                    _ => eval_base_at_ext(&cols[col], point),
                };
                absorb_claimed(transcript, &[v]);
                claims.push(fused_claim(p, point, col, v));
                (v, Vec::new())
            }
        }
    }

    /// The batch and the one opening, in the verifier's order. `None` as built.
    fn discharge(
        self,
        p: &ReqParams,
        pcs: &LigeroPcs,
        provers: &[crate::hash_pcs::LigeroProverState<B>],
        cols: &[Vec<B>],
        n_vars: usize,
        transcript: &mut Transcript,
    ) -> Option<FusedRequantArm> {
        let PSink::Fused(claims) = self else { return None };
        let _g = crate::profile::scope("creq.fused_open");
        let fnv = fused_n_vars(p, n_vars);
        // Rebuilt rather than retained: `2^fnv` base elements (32 MB at the
        // reference head), against the encoded matrix the commit already holds.
        let msg = fused_message(p, cols, n_vars);
        let (c, b) = crate::stark::attn::ext::prove_batch_slots_ext(
            &msg,
            fnv,
            fnv - n_vars,
            &claims,
            transcript,
        );
        drop(msg);
        let (_v, open) = pcs.open_ext(&provers[0], &c.point, transcript);
        Some(FusedRequantArm {
            batch: zkml_reduction::resident::reduce::BatchClaimsProof {
                sumcheck: b.sumcheck,
                f_final: b.f_final,
                masked: None,
            },
            open,
        })
    }
}

type Opens = (Vec<E>, Vec<crate::hash_pcs::LigeroProofExt>);

fn open_all(
    pcs: &LigeroPcs,
    provers: &[crate::hash_pcs::LigeroProverState<B>],
    point: &[E],
    transcript: &mut Transcript,
) -> Opens {
    let _g = crate::profile::scope("creq.col_open");
    let mut vals = Vec::with_capacity(provers.len());
    let mut proofs = Vec::with_capacity(provers.len());
    for pr in provers {
        let (v, pf) = pcs.open_ext(pr, point, transcript);
        vals.push(v);
        proofs.push(pf);
    }
    (vals, proofs)
}

#[cfg(test)]
mod tests;
