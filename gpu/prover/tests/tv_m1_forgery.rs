//! Training verification M1 composed forgery suite (CPU-runnable, no GPU required).
//! Author: Deepak Buddha
//!
//! Covers every forgery class required by `TV_M1_SPRINT_SPEC.md` section 3.7 and
//! `AGENTS.md`, each paired with a positive control (honest passes):
//! - `F-val(a)`: corrupt 1 entry of gradient slot `g_gate_0` while keeping the
//!   `D-s` sum-check honest -> refused by separate-author `O_end` (`verify_end_test`).
//! - `F-val(b)`: keep `g_gate_0` honest, corrupt a `D-s` round poly / closing
//!   value / wire byte -> refused by round checks and `verify_end_test`.
//! - `F-scale`: corrupt a power-of-2 scale exponent in `D-s` closing, or forge
//!   the CE `1/N` scale or softmax denominator relation -> refused.
//! - `F-mask`: zero out a committed mask block in `msc`, plant a clear weight
//!   claim under `weights_hidden: true`, omit mask terms (< 2 terms), put a
//!   non-zero cell in a mode-7 pad slot, or pass a private loss mask without a
//!   committed slot -> refused (including real mode-7 `MODE_H1K3E` `O_end`).
//! - `F-tgt-shift`: flip off-by-1 causal shift (`Identity`, `Cyclic`, `By2`) or
//!   leave last-token `LossMask[S - 1] = 1` -> refused by `verify_tgt_shift_relation`,
//!   `check_public_mask_and_ce_scale`, and `head_ref`.
//! - `F-tied-split`: drop `g_head` from tied `g_embedding = g_embed + g_head^T`,
//!   transpose-misorder the head evaluation point, or tamper the committed
//!   4-cell `m_split` scalar group -> refused by `verify_tied_split_algebra` and
//!   real C2' `O_end` `verify_end_test`.
//! - `F-clip`: forge `A10` L2 norm, force clip factor `c = 1.0`, corrupt squared
//!   or clipped leaves, or inject NaN/Inf -> refused by `clip_prove::verify_witness`.
//! - `F-adamw`: corrupt `w1`, `m1`, `v1`, weight decay, `eps`, inject NaN/Inf/
//!   negative `v_hat`, or run any of the 7 `fp32_rne_ref::RneCfg::mutants()` ->
//!   refused by the FP32 RNE AdamW verifier.

#![cfg(all(feature = "field_k3", feature = "stmt_dev"))]

use ark_ff::{Field, One, PrimeField, Zero};

use zkml_proto::goldilocks::{ext_from_coords, Ext as E, Goldilocks as B};
use zkml_proto::resident::bwd::embed_masked::{
    begin_tied_embedding_split, build_ds_closing_lin_claim, degs_with_raise, inv_two_pow,
    kappa_at, scalar_group_term, tied_head_point, tied_split_extra_terms,
    verify_tied_split_algebra, ScalarGroupRef, SlotRef, NAME_TIED_SPLIT_MISMATCH,
};
use zkml_proto::resident::bwd::gain_masked::all_gain_sites;
use zkml_proto::resident::bwd::head_masked::{
    check_public_mask_and_ce_scale, shift_mle_eval, verify_ce_scale_and_softmax_relation,
    verify_tgt_shift_relation, CeScaleRefusal, ShiftMleMode, NAME_CE_SCALE, NAME_TGT_SHIFT,
};
use zkml_proto::tv::clip_prove::{self, ClipCfg, ClipErr, Tally, Up};

use zkml_reduction::fasr_next::c2p::gl;
use zkml_reduction::fasr_next::c2p::params::Params as PcsParams;
use zkml_reduction::fasr_next::c2p::pcs::{
    self, Claim as PcsClaim, CommitCfg, Committed, LinClaim as PcsLinClaim, LinTerm as PcsLinTerm,
    Shape, Subcube, END_LAYER, MODE_H1K3E, MODE_OPEN, ORACLE_BOUNDARY, ORACLE_MODEL,
};
use zkml_reduction::fasr_next::c2p_verify::gf as vgf;
use zkml_reduction::fasr_next::c2p_verify::v4::{verify_end_test, EndStatement};
use zkml_reduction::fasr_next::c2p_verify::verify::SETTLED as V_SETTLED;
use zkml_reduction::fasr_next::c2p_verify::{
    Claim as VClaim, Commitment as VCommitment, LinClaim as VLinClaim, LinTerm as VLinTerm,
    Statement as VStatement,
};
use zkml_reduction::fasr_next::fs::{Blake3Chain, FsChain, Tag};
use zkml_reduction::fasr_next::msc::{LinClaim as MscLinClaim, LinTerm as MscLinTerm};
use zkml_reduction::fasr_next::site::Site;
use zkml_reduction::skel::msc_prove::{block_cells, cell_in_block};
use zkml_reduction::skel::v4v::bwd::{check_pe_dims, is_bwd_slot};
use zkml_reduction::skel::v4v::bwd_head::{
    bits as head_bits, ce_scale, check_tgt_mask, shift_mle, shift_rule_mle, LossMask, ShiftRule,
};
use zkml_reduction::transcript::Transcript as PortTranscript;
use zkml_reduction::tv::fp32_rne_ref::{self, Refusal as Fp32Refusal, RneCfg};
use zkml_reduction::tv::head_ref::{self, HeadCfg, HeadDims, HeadRefusal};
use zkml_reduction::tv::Mat;

// ---------------------------------------------------------------------------
// Conversion helpers between arkworks `E`, `msc::LinClaim`, `pcs::LinClaim`,
// and separate-author `c2p_verify` types
// ---------------------------------------------------------------------------

fn ark_to_limbs(x: E) -> [u64; 3] {
    [
        x.c0.into_bigint().0[0],
        x.c1.into_bigint().0[0],
        x.c2.into_bigint().0[0],
    ]
}

fn ark_to_ve(x: E) -> vgf::E {
    let l = ark_to_limbs(x);
    vgf::E([vgf::F::reduce(l[0]), vgf::F::reduce(l[1]), vgf::F::reduce(l[2])])
}

fn new_chain(label: &[u8]) -> Blake3Chain {
    Blake3Chain::new(label, 0, 3, &[0x42; 32])
}

fn b_to_e(x: B) -> E {
    ext_from_coords([x, B::zero(), B::zero()])
}

fn ext_const(c0: u64, c1: u64, c2: u64) -> E {
    ext_from_coords([B::from(c0), B::from(c1), B::from(c2)])
}

fn msc_to_pcs_lin(c: &MscLinClaim<E>) -> PcsLinClaim<E> {
    PcsLinClaim {
        terms: c
            .terms
            .iter()
            .map(|t| PcsLinTerm {
                oracle: t.oracle,
                slot: Subcube { offset: t.offset, log_size: t.log_size },
                point: t.point.clone(),
                coef: t.coef,
            })
            .collect(),
        value: c.value,
    }
}

fn pcs_to_v_lin(c: &PcsLinClaim<E>) -> VLinClaim {
    VLinClaim {
        terms: c
            .terms
            .iter()
            .map(|t| VLinTerm {
                oracle: t.oracle,
                offset: t.slot.offset,
                log_size: t.slot.log_size,
                point: t.point.iter().copied().map(ark_to_ve).collect(),
                coef: ark_to_ve(t.coef),
            })
            .collect(),
        value: ark_to_ve(c.value),
    }
}

fn pcs_to_v_claim(c: &PcsClaim<E>) -> VClaim {
    VClaim {
        offset: c.slot.offset,
        log_size: c.slot.log_size,
        point: c.point.iter().copied().map(ark_to_ve).collect(),
        value: ark_to_ve(c.value),
    }
}

fn to_v_commitment(c: &Committed) -> VCommitment {
    let mode = if c.cfg.zk_e {
        MODE_H1K3E
    } else if c.cfg.salted {
        1
    } else {
        MODE_OPEN
    };
    VCommitment {
        root: c.root(),
        log_n: c.shape.log_n,
        log_m: c.shape.log_m,
        layer: c.cfg.layer,
        oracle: c.cfg.oracle,
        mode,
    }
}

/// Evaluate the multilinear extension of `vals` (length `2^r.len()`, little-endian bit order) at `r`.
fn eval_mle_u64(vals: &[u64], r: &[E]) -> E {
    assert_eq!(vals.len(), 1usize << r.len());
    let mut cur: Vec<E> = vals.iter().map(|&v| b_to_e(B::from(v))).collect();
    for &ri in r {
        let half = cur.len() / 2;
        let one_m = E::one() - ri;
        for i in 0..half {
            cur[i] = cur[2 * i] * one_m + cur[2 * i + 1] * ri;
        }
        cur.truncate(half);
    }
    cur[0]
}

/// Evaluate a degree-`d` polynomial `c[0] + c[1] x + ... + c[d] x^d` at `x`.
fn eval_uni_poly(coeffs: &[E], x: E) -> E {
    let mut acc = E::zero();
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

/// Encode degree-`d` univariate mask words `w[0..=d]` into `block_cells(d)` base-field cells
/// matching `zkml_reduction::skel::msc_prove::cell_in_block` (form D `[0,1,3]+4t` at `d=2`,
/// `e+4t` at `d=3`, `e+8t` at `d=4..=7`).
fn make_mask_block(d: usize, seed: u64) -> (Vec<E>, Vec<u64>) {
    let ncells = block_cells(d).expect("valid mask block degree");
    let mut words = Vec::with_capacity(d + 1);
    let mut cells = vec![0u64; ncells];
    for e in 0..=d {
        let w = ext_const(
            (seed.wrapping_mul(17) + (e as u64) * 31 + 7) % gl::P,
            (seed.wrapping_mul(29) + (e as u64) * 47 + 13) % gl::P,
            (seed.wrapping_mul(53) + (e as u64) * 61 + 19) % gl::P,
        );
        words.push(w);
        let limbs = ark_to_limbs(w);
        for t in 0..3 {
            cells[cell_in_block(d, e, t).unwrap()] = limbs[t];
        }
    }
    (words, cells)
}

/// Write a 4-cell oracle-6 scalar group `[c0, c1, c2, 0]` at 4-cell aligned `offset`.
fn write_scalar_group(cells: &mut [u64], offset: usize, val: E) {
    assert_eq!(offset % 4, 0);
    let limbs = ark_to_limbs(val);
    cells[offset] = limbs[0];
    cells[offset + 1] = limbs[1];
    cells[offset + 2] = limbs[2];
    cells[offset + 3] = 0;
}

/// Deterministic `D-s` masked sum-check fixture on a small oracle-6 gradient slot `g_gate_0`
/// (`log_size = 6` -> 64 cells) + aligned `msc` mask blocks in oracle 6.
///
/// Implements the exact constant-shift form-(b) D-s protocol (`input_claim = 0`):
/// - True inner sum over `ns = 4` rounds: `sum_{x in {0,1}^4} f(x) = g_gate_0(rho) * w_scale`
/// - Additive separable mask `M(x_0, ..., x_{ns-1}) = sum_j M_j(x_j)` committed as 4 aligned
///   blocks in oracle 6 (`round_cells`), where round `j`'s mask polynomial in `X_j` is
///   `R_j(X) = 2^(ns - 1 - j) * (M_j(X) + sum_{i < j} M_i(r_i)) + sum_{i > j} 2^(ns - 2 - j) * (M_i(0) + M_i(1))`
/// - Wait: to match `O_end` `round_block` (`sum_j M_j(r_j)` at the closing), the separable mask
///   on `{0, 1}^ns` is `m(x) = 2^(-(ns - 1)) * sum_j ...` OR equivalently `M_total(x) = sum_j M_j(x_j)`
///   whose sum over `x in {0, 1}^ns` is `2^(ns - 1) * sum_j (M_j(0) + M_j(1))`, and at round `j`:
///   `M_round_j(X) = 2^(ns - 1 - j) * (sum_{i < j} M_i(r_i) + M_j(X)) + sum_{i > j} 2^(ns - 2 - j) * (M_i(0) + M_i(1))`
///   so at the final round `j = ns - 1`, `M_round_{ns-1}(r_{ns-1}) = sum_{i = 0}^{ns - 1} M_i(r_i)`!
/// - Constant-shift offset per round `j`: `off_j = -eps * target_sum / 2^(j + 1)`
/// - Closing `LinClaim`:
///   `sum_j <block_j, pw(r_j)> - (eps * 2^-ns * w_scale) * g_gate_0(rho) = v_final - eps * phi_final`
struct DsOendFixture {
    o5_shape: Shape,
    o6_shape: Shape,
    o5_cells: Vec<u64>,
    o6_cells: Vec<u64>,
    g_slot: SlotRef,
    rho: Vec<E>,
    r_sc: Vec<E>,
    degs: Vec<usize>,
    round_cells: Vec<u64>,
    round_polys: Vec<Vec<E>>,
    initial_masked_sum: E,
    eps: E,
    v_final: E,
    phi_final: E,
    closing_claim: PcsLinClaim<E>,
    /// Masked weight-DS `LinClaim` touching oracle 5 (`W_gate`) and an oracle-6 mask block
    /// so oracle 5 is non-vacuously opened under `weights_hidden: true`.
    wds_claim: PcsLinClaim<E>,
}

impl DsOendFixture {
    fn build(w_scale: E) -> Self {
        let o5_shape = Shape { log_n: 13, log_m: 2 };
        let o6_shape = Shape { log_n: 13, log_m: 2 };
        let mut o5_cells = vec![0u64; 1usize << o5_shape.log_n];
        let mut o6_cells = vec![0u64; 1usize << o6_shape.log_n];
        for (i, c) in o5_cells.iter_mut().enumerate().take(256) {
            *c = ((i as u64 * 11 + 5) % 97) + 1;
        }

        // Gradient slot `g_gate_0` at offset 0, log_size = 6 (64 entries).
        let g_slot = SlotRef { oracle: ORACLE_BOUNDARY, offset: 0, log_size: 6 };
        for i in 0..64usize {
            o6_cells[i] = ((i as u64 * 37 + 19) % 251) + 3;
        }

        let rho: Vec<E> = (0..6)
            .map(|i| ext_const(101 + i * 17, 211 + i * 23, 307 + i * 29))
            .collect();
        let g_eval = eval_mle_u64(&o6_cells[0..64], &rho);
        let target_sum = g_eval * w_scale;

        // 4-round sum-check (`ns = 4`), base degree 2, raised at rounds 2 and 3 -> `[2, 2, 3, 3]`.
        let degs = degs_with_raise(4, 2, &[2, 3]).expect("valid degs");
        let ns = degs.len();
        let r_sc: Vec<E> = (0..ns)
            .map(|j| ext_const(401 + j as u64 * 19, 503 + j as u64 * 31, 607 + j as u64 * 41))
            .collect();
        let eps = ext_const(701, 809, 907);

        // Allocate 4 aligned mask blocks in oracle 6 `msc` region starting at cell 1024.
        let mut msc_cursor = 1024u64;
        let mut round_cells = Vec::with_capacity(ns);
        let mut mask_words = Vec::with_capacity(ns);
        for (j, &d) in degs.iter().enumerate() {
            let ncells = block_cells(d).unwrap();
            let stride = ncells as u64;
            msc_cursor = (msc_cursor + stride - 1) & !(stride - 1);
            let (words, bcells) = make_mask_block(d, 9001 + j as u64 * 113);
            let off = msc_cursor as usize;
            o6_cells[off..off + bcells.len()].copy_from_slice(&bcells);
            // Cross-check `round_block` weighted MLE against `eval_uni_poly(&words, r_sc[j])`.
            let blk_terms = zkml_reduction::resident::reduce::masked_port::round_block(
                r_sc[j],
                d,
                msc_cursor,
            )
            .expect("round_block");
            let mle_sum: E = blk_terms
                .iter()
                .map(|t| t.coef * eval_mle_u64(&bcells, &t.point))
                .sum();
            assert_eq!(mle_sum, eval_uni_poly(&words, r_sc[j]), "round {j} deg {d} block MLE check");
            round_cells.push(msc_cursor);
            mask_words.push(words);
            msc_cursor += stride;
        }

        // Exact synthetic inner sum-check whose hypercube sum equals `target_sum`.
        let mut c_inner = target_sum;
        let mut inner_polys = Vec::with_capacity(ns);
        for (j, &d) in degs.iter().enumerate() {
            let a0 = ext_const(11 + j as u64 * 7, 23 + j as u64 * 13, 37 + j as u64 * 17);
            let a2 = ext_const(41 + j as u64 * 5, 59 + j as u64 * 11, 71 + j as u64 * 19);
            let a3 = if d >= 3 {
                ext_const(83 + j as u64 * 3, 97 + j as u64 * 7, 109 + j as u64 * 13)
            } else {
                E::zero()
            };
            let a1 = c_inner - a0 - a0 - a2 - a3;
            let mut poly = vec![a0, a1, a2];
            if d >= 3 {
                poly.push(a3);
            }
            assert_eq!(eval_uni_poly(&poly, E::zero()) + eval_uni_poly(&poly, E::one()), c_inner);
            c_inner = eval_uni_poly(&poly, r_sc[j]);
            inner_polys.push(poly);
        }
        let phi_final = c_inner;

        // Exact separable mask sum over `{0, 1}^ns` and per-round mask polynomials `M_round_j(X)`.
        let m01: Vec<E> = mask_words
            .iter()
            .map(|w| eval_uni_poly(w, E::zero()) + eval_uni_poly(w, E::one()))
            .collect();
        let pow2_e = |k: usize| b_to_e(B::from(1u64 << k));
        let initial_masked_sum: E = pow2_e(ns - 1) * m01.iter().copied().sum::<E>();

        let inv2 = inv_two_pow(1).unwrap();
        let mut off_j = -eps * target_sum * inv2;
        let mut prefix_m_eval = E::zero();
        let mut running = initial_masked_sum;
        let mut round_polys = Vec::with_capacity(ns);

        for j in 0..ns {
            let rem = ns - 1 - j; // number of remaining boolean variables after round j
            let tail_sum: E = if rem == 0 {
                E::zero()
            } else {
                pow2_e(rem - 1) * m01[j + 1..].iter().copied().sum::<E>()
            };
            let scale_rem = pow2_e(rem);
            let mut s_poly = vec![E::zero(); degs[j] + 1];
            for e in 0..=degs[j] {
                s_poly[e] = eps * inner_polys[j][e] + scale_rem * mask_words[j][e];
            }
            s_poly[0] += scale_rem * prefix_m_eval + tail_sum + off_j;
            assert_eq!(
                eval_uni_poly(&s_poly, E::zero()) + eval_uni_poly(&s_poly, E::one()),
                running,
                "honest masked round {j} sum check must hold"
            );
            running = eval_uni_poly(&s_poly, r_sc[j]);
            prefix_m_eval += eval_uni_poly(&mask_words[j], r_sc[j]);
            off_j *= inv2;
            round_polys.push(s_poly);
        }
        let v_final = running;

        // Cross-check exact closing equation:
        // `sum_j M_j(r_j) - (eps * 2^-ns * w_scale) * g_eval == v_final - eps * phi_final`.
        let neg_weight = -(eps * inv_two_pow(ns).unwrap() * w_scale);
        assert_eq!(
            prefix_m_eval + neg_weight * g_eval,
            v_final - eps * phi_final,
            "honest D-s closing equation must hold identically"
        );

        let grad_term = MscLinTerm {
            oracle: g_slot.oracle,
            offset: g_slot.offset,
            log_size: g_slot.log_size,
            point: rho.clone(),
            coef: neg_weight,
        };
        let msc_claim = build_ds_closing_lin_claim(
            ORACLE_BOUNDARY,
            &round_cells,
            &degs,
            &r_sc,
            v_final,
            eps,
            phi_final,
            vec![grad_term],
        )
        .expect("honest D-s closing LinClaim");

        // Masked weight-DS `LinClaim` binding oracle 5 `W_gate` (offset 0, log_size 6)
        // with a dedicated oracle-6 mask block at cell 2048 so oracle 5 always has >= 1 claim.
        let (w_words, w_bcells) = make_mask_block(2, 7777);
        o6_cells[2048..2048 + w_bcells.len()].copy_from_slice(&w_bcells);
        let r_wm = ext_const(131, 257, 389);
        let rho_w: Vec<E> = (0..6)
            .map(|i| ext_const(19 + i * 7, 37 + i * 11, 53 + i * 13))
            .collect();
        let w_eval = eval_mle_u64(&o5_cells[0..64], &rho_w);
        let w_mask_val = eval_uni_poly(&w_words, r_wm);
        let eps_w = ext_const(613, 719, 821);
        let w_term = MscLinTerm {
            oracle: ORACLE_MODEL,
            offset: 0,
            log_size: 6,
            point: rho_w,
            coef: -eps_w,
        };
        let wds_msc = build_ds_closing_lin_claim(
            ORACLE_BOUNDARY,
            &[2048],
            &[2],
            &[r_wm],
            w_mask_val - eps_w * w_eval,
            eps_w,
            E::zero(),
            vec![w_term],
        )
        .expect("honest weight-DS LinClaim");

        Self {
            o5_shape,
            o6_shape,
            o5_cells,
            o6_cells,
            g_slot,
            rho,
            r_sc,
            degs,
            round_cells,
            round_polys,
            initial_masked_sum,
            eps,
            v_final,
            phi_final,
            closing_claim: msc_to_pcs_lin(&msc_claim),
            wds_claim: msc_to_pcs_lin(&wds_msc),
        }
    }

    /// Commit `o5_cells` and `o6_cells`, open `singles` + `lins`, and verify with
    /// separate-author `c2p_verify::v4::verify_end_test` (`weights_hidden = true`).
    fn prove_and_verify(
        &self,
        o5_cells: &[u64],
        o6_cells: &[u64],
        singles_o5: Vec<PcsClaim<E>>,
        singles_o6: Vec<PcsClaim<E>>,
        lins: Vec<PcsLinClaim<E>>,
        tamper_proof_byte: Option<usize>,
    ) -> Result<([u8; 32], [u8; 32]), String> {
        let p = PcsParams::SETTLED;
        let vp = V_SETTLED;
        let seed = [0x55u8; 32];
        let c5 = pcs::commit(
            o5_cells,
            self.o5_shape,
            CommitCfg { layer: END_LAYER, oracle: ORACLE_MODEL, salted: false, zk: false, zk_e: false },
            &seed,
            &p,
        )
        .map_err(|e| format!("commit o5: {e:?}"))?;
        let c6 = pcs::commit(
            o6_cells,
            self.o6_shape,
            CommitCfg { layer: END_LAYER, oracle: ORACLE_BOUNDARY, salted: false, zk: false, zk_e: false },
            &seed,
            &p,
        )
        .map_err(|e| format!("commit o6: {e:?}"))?;

        let est = EndStatement {
            st: VStatement::proof_end_at(
                (self.o5_shape.log_n, self.o5_shape.log_m),
                (self.o6_shape.log_n, self.o6_shape.log_m),
                MODE_OPEN,
            ),
            model_root: c5.root(),
            boundary_root: c6.root(),
            weights_hidden: true,
        };

        let mut p_tr = new_chain(b"tv/m1_forgery");
        p_tr.absorb(Tag::new(b"MR14"), &c5.root());
        p_tr.absorb(Tag::new(b"BR14"), &c6.root());

        let coms = [&c5, &c6];
        let claims = vec![singles_o5.clone(), singles_o6.clone()];
        let mut all_lins = vec![self.wds_claim.clone()];
        all_lins.extend(lins);
        let open = pcs::open_lin(&coms, &claims, &all_lins, &p, &mut p_tr)
            .map_err(|e| format!("open_lin: {e:?}"))?;
        let mut proof_bytes = open.to_bytes();
        if let Some(idx) = tamper_proof_byte {
            let pos = idx % proof_bytes.len();
            proof_bytes[pos] ^= 0x01;
        }

        let mut v_tr = new_chain(b"tv/m1_forgery");
        v_tr.absorb(Tag::new(b"MR14"), &c5.root());
        v_tr.absorb(Tag::new(b"BR14"), &c6.root());

        let v_coms = vec![to_v_commitment(&c5), to_v_commitment(&c6)];
        let v_singles = vec![
            singles_o5.iter().map(pcs_to_v_claim).collect(),
            singles_o6.iter().map(pcs_to_v_claim).collect(),
        ];
        let v_lins: Vec<VLinClaim> = all_lins.iter().map(pcs_to_v_lin).collect();

        verify_end_test(&mut v_tr, &est, &vp, &v_coms, &v_singles, &v_lins, &proof_bytes)
            .map_err(|r| format!("verify_end_test refused: {r:?}"))?;

        Ok((p_tr.digest(), v_tr.digest()))
    }
}

/// Verify all round sum checks of a masked `D-s` transcript.
fn verify_ds_rounds(initial_sum: E, round_polys: &[Vec<E>], r_sc: &[E], v_final: E) -> Result<(), &'static str> {
    if round_polys.len() != r_sc.len() || round_polys.is_empty() {
        return Err("ds round count mismatch");
    }
    let mut cur = initial_sum;
    for (poly, &rj) in round_polys.iter().zip(r_sc) {
        let s0 = eval_uni_poly(poly, E::zero());
        let s1 = eval_uni_poly(poly, E::one());
        if s0 + s1 != cur {
            return Err("ds round sum check failed");
        }
        cur = eval_uni_poly(poly, rj);
    }
    if cur != v_final {
        return Err("ds final evaluation mismatch");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 1. F-val(a): corrupt 1 entry of gradient slot `g_gate_0` while keeping D-s honest
// ---------------------------------------------------------------------------

#[test]
fn test_f_val_a_grad_slot_corruption_caught_by_oend() {
    let fx = DsOendFixture::build(E::one());

    // Positive control: honest `g_gate_0` + honest D-s sum-check passes `O_end`.
    verify_ds_rounds(fx.initial_masked_sum, &fx.round_polys, &fx.r_sc, fx.v_final)
        .expect("positive control: honest D-s rounds must pass");
    let (pd, vd) = fx
        .prove_and_verify(&fx.o5_cells, &fx.o6_cells, vec![], vec![], vec![fx.closing_claim.clone()], None)
        .expect("positive control: honest O_end must pass");
    assert_eq!(pd, vd, "prover and verifier transcript digests must match");

    // Negative control F-val(a): corrupt 1 entry of `g_gate_0` in committed oracle 6
    // while keeping the D-s sum-check transcript and closing `sigma` unchanged.
    let mut bad_o6 = fx.o6_cells.clone();
    bad_o6[fx.g_slot.offset as usize + 7] = (bad_o6[fx.g_slot.offset as usize + 7] + 1) % gl::P;
    let err = fx
        .prove_and_verify(&fx.o5_cells, &bad_o6, vec![], vec![], vec![fx.closing_claim.clone()], None)
        .expect_err("F-val(a): corrupted g_gate_0 entry must be refused by O_end");
    assert!(err.contains("verify_end_test refused"), "got: {err}");
}

// ---------------------------------------------------------------------------
// 2. F-val(b): keep `g_gate_0` honest, corrupt D-s round poly / closing / wire
// ---------------------------------------------------------------------------

#[test]
fn test_f_val_b_ds_round_poly_and_closing_forgeries_caught() {
    let fx = DsOendFixture::build(E::one());

    // Positive control: honest rounds + honest O_end pass.
    verify_ds_rounds(fx.initial_masked_sum, &fx.round_polys, &fx.r_sc, fx.v_final)
        .expect("positive control: honest D-s rounds pass");
    fx.prove_and_verify(&fx.o5_cells, &fx.o6_cells, vec![], vec![], vec![fx.closing_claim.clone()], None)
        .expect("positive control: honest O_end passes");

    // Negative control (b1): corrupt round 0 polynomial linear term (`s_0(0) + s_0(1)` shifts by +1).
    let mut bad_rounds = fx.round_polys.clone();
    bad_rounds[0][1] += E::one();
    assert!(
        verify_ds_rounds(fx.initial_masked_sum, &bad_rounds, &fx.r_sc, fx.v_final).is_err(),
        "F-val(b1): tampered round-0 polynomial must fail round sum check"
    );

    // Negative control (b2): keep `g_gate_0` honest, tamper final D-s closing `v` by +1.
    let mut bad_closing = fx.closing_claim.clone();
    bad_closing.value += E::one();
    let err_v = fx
        .prove_and_verify(&fx.o5_cells, &fx.o6_cells, vec![], vec![], vec![bad_closing], None)
        .expect_err("F-val(b2): tampered D-s closing value must be refused by O_end");
    assert!(err_v.contains("verify_end_test refused"), "got: {err_v}");

    // Negative control (b3): flip 1 byte inside the serialized O_end proof.
    let err_wire = fx
        .prove_and_verify(&fx.o5_cells, &fx.o6_cells, vec![], vec![], vec![fx.closing_claim.clone()], Some(37))
        .expect_err("F-val(b3): flipped O_end proof byte must be refused");
    assert!(err_wire.contains("verify_end_test refused"), "got: {err_wire}");
}

// ---------------------------------------------------------------------------
// 3. F-scale: corrupt power-of-2 scale exponent & CE `1/N` scale
// ---------------------------------------------------------------------------

#[test]
fn test_f_scale_power_of_two_and_ce_inv_n_caught() {
    // 3a. Power-of-2 D-s leg scale forgery (`2^3` true vs `2^4` claimed).
    let scale_true = b_to_e(B::from(1u64 << 3));
    let scale_bad = b_to_e(B::from(1u64 << 4));
    let fx = DsOendFixture::build(scale_true);

    // Positive control: exact power-of-2 scale passes O_end.
    fx.prove_and_verify(&fx.o5_cells, &fx.o6_cells, vec![], vec![], vec![fx.closing_claim.clone()], None)
        .expect("positive control: honest power-of-2 scale passes O_end");

    // Negative control: forge the scale exponent from 2^3 to 2^4 on the gradient term.
    let bad_weight = -(fx.eps * inv_two_pow(fx.degs.len()).unwrap() * scale_bad);
    let bad_grad_term = MscLinTerm {
        oracle: fx.g_slot.oracle,
        offset: fx.g_slot.offset,
        log_size: fx.g_slot.log_size,
        point: fx.rho.clone(),
        coef: bad_weight,
    };
    let bad_scale_msc = build_ds_closing_lin_claim(
        ORACLE_BOUNDARY,
        &fx.round_cells,
        &fx.degs,
        &fx.r_sc,
        fx.v_final,
        fx.eps,
        fx.phi_final,
        vec![bad_grad_term],
    )
    .expect("build claim with forged scale");
    let err = fx
        .prove_and_verify(
            &fx.o5_cells,
            &fx.o6_cells,
            vec![],
            vec![],
            vec![msc_to_pcs_lin(&bad_scale_msc)],
            None,
        )
        .expect_err("F-scale: forged power-of-2 scale exponent must be refused by O_end");
    assert!(err.contains("verify_end_test refused"), "got: {err}");

    // 3b. Cross-entropy `1/N` scale forgery (`1/255` honest vs `1/256` forged).
    let seq = 256usize;
    let mut mask = vec![B::one(); seq];
    mask[seq - 1] = B::zero();
    let cs_255 = zkml_reduction::skel::v4v::bwd_head::CeScale::of_count(255).unwrap();
    let cs_256 = zkml_reduction::skel::v4v::bwd_head::CeScale::of_count(256).unwrap();
    let inv_255 = B::from(255u64).inverse().unwrap();

    // Positive control: `mask[255] = 0`, `N = 255`, FP32 RNE CeScale mantissa.
    let got_cs = check_public_mask_and_ce_scale(&mask, cs_255)
        .expect("positive control: honest CE mask and FP32 RNE CeScale(255) pass");
    assert_eq!(got_cs.n, 255);
    assert_eq!(got_cs.mant, 8_421_505);
    assert_eq!(ce_scale(&LossMask::Full, seq as u32).unwrap().n, 255);

    // Negative controls: claim `1/256` or raw Goldilocks inverse `255^-1 mod p` -> refused.
    let e_ce = check_public_mask_and_ce_scale(&mask, cs_256)
        .expect_err("F-scale: CeScale(256) must be refused when active N = 255");
    assert_eq!(e_ce, NAME_CE_SCALE);
    let e_inv = check_public_mask_and_ce_scale(&mask, inv_255)
        .expect_err("F-scale: raw field inverse 255^-1 mod p must be refused (R-08)");
    assert_eq!(e_inv, NAME_CE_SCALE);

    // 3c. Softmax denominator relation positive + negative controls.
    let smax_frac = 16u32;
    let scale_f = b_to_e(B::from(1u64 << smax_frac));
    let p_eval = ext_const(13, 29, 43);
    let denom_eval = ext_const(17, 31, 53);
    let exp_eval = ext_const(19, 37, 59);
    let rem_eval = scale_f * exp_eval - p_eval * denom_eval;

    verify_ce_scale_and_softmax_relation(255, cs_255, smax_frac, p_eval, denom_eval, rem_eval, exp_eval)
        .expect("positive control: honest CE scale + softmax denom relation pass");

    assert_eq!(
        verify_ce_scale_and_softmax_relation(255, cs_256, smax_frac, p_eval, denom_eval, rem_eval, exp_eval),
        Err(CeScaleRefusal::CeScale(NAME_CE_SCALE)),
        "F-scale: wrong 1/N must return CeScaleRefusal::CeScale"
    );
    assert_eq!(
        verify_ce_scale_and_softmax_relation(255, inv_255, smax_frac, p_eval, denom_eval, rem_eval, exp_eval),
        Err(CeScaleRefusal::CeScale(NAME_CE_SCALE)),
        "F-scale: raw field inverse must return CeScaleRefusal::CeScale"
    );
    assert_eq!(
        verify_ce_scale_and_softmax_relation(
            255,
            cs_255,
            smax_frac,
            p_eval,
            denom_eval + E::one(),
            rem_eval,
            exp_eval
        ),
        Err(CeScaleRefusal::SoftmaxSite(Site::SmaxFinal)),
        "F-scale: corrupted softmax denominator must return CeScaleRefusal::SoftmaxSite"
    );

    // 3d. Independent CPU reference `head_ref` mutant `n_is_s: true` diverges from SPEC.
    let dims = HeadDims { s: 16, d: 8, v: 32 };
    let inp = head_ref::kat_inputs(dims, 42);
    let g_spec = head_ref::head_bwd_cfg(HeadCfg::SPEC, &inp).expect("SPEC head_bwd");
    let g_bad_scale = head_ref::head_bwd_cfg(HeadCfg { n_is_s: true, ..HeadCfg::SPEC }, &inp)
        .expect("mutant head_bwd");
    assert_ne!(
        g_spec.g_logits, g_bad_scale.g_logits,
        "F-scale: 1/S mutant must diverge from 1/N SPEC in head_ref"
    );
}

// ---------------------------------------------------------------------------
// 4. F-mask: forged/zeroed mask slot, clear weight claim, <2 terms, mode-7 pad
// ---------------------------------------------------------------------------

#[test]
fn test_f_mask_zeroed_mask_clear_weight_and_pad_forgeries_caught() {
    let fx = DsOendFixture::build(E::one());

    // 4a. Zero out committed mask block 0 in oracle 6 `msc` slot while keeping D-s honest.
    let mut zero_mask_o6 = fx.o6_cells.clone();
    let b0_off = fx.round_cells[0] as usize;
    let b0_len = block_cells(fx.degs[0]).unwrap();
    for c in &mut zero_mask_o6[b0_off..b0_off + b0_len] {
        *c = 0;
    }
    let err_zero = fx
        .prove_and_verify(&fx.o5_cells, &zero_mask_o6, vec![], vec![], vec![fx.closing_claim.clone()], None)
        .expect_err("F-mask: zeroed mask block in oracle 6 must be refused by O_end");
    assert!(err_zero.contains("verify_end_test refused"), "got: {err_zero}");

    // 4b. Clear single-point weight claim on oracle 5 while `weights_hidden = true`.
    let r_w: Vec<E> = (0..6).map(|i| ext_const(3 + i, 5 + i, 7 + i)).collect();
    let w_val = eval_mle_u64(&fx.o5_cells[0..64], &r_w);
    let clear_w_claim = PcsClaim {
        slot: Subcube { offset: 0, log_size: 6 },
        point: r_w,
        value: w_val,
    };
    let err_clear = fx
        .prove_and_verify(
            &fx.o5_cells,
            &fx.o6_cells,
            vec![clear_w_claim],
            vec![],
            vec![fx.closing_claim.clone()],
            None,
        )
        .expect_err("F-mask: clear weight claim under weights_hidden must be refused");
    assert!(
        err_clear.contains("weight claim in clear"),
        "expected 'weight claim in clear', got: {err_clear}"
    );

    // 4c. Fewer than 2 terms in a `LinClaim` (unmasked single gradient term) refused by builder & O_end.
    assert!(
        build_ds_closing_lin_claim(
            ORACLE_BOUNDARY,
            &[fx.round_cells[0]],
            &[fx.degs[0]],
            &[fx.r_sc[0]],
            E::zero(),
            E::one(),
            E::zero(),
            vec![],
        )
        .is_err(),
        "F-mask: 1-term LinClaim without extra term must be refused by builder"
    );
    let g_val = eval_mle_u64(&fx.o6_cells[0..64], &fx.rho);
    let one_term_lin = PcsLinClaim {
        terms: vec![PcsLinTerm {
            oracle: ORACLE_BOUNDARY,
            slot: Subcube { offset: 0, log_size: 6 },
            point: fx.rho.clone(),
            coef: E::one(),
        }],
        value: g_val,
    };
    let err_1term = fx
        .prove_and_verify(&fx.o5_cells, &fx.o6_cells, vec![], vec![], vec![one_term_lin], None)
        .expect_err("F-mask: 1-term LinClaim must be refused by O_end");
    assert!(
        err_1term.contains("fewer than 2 terms") || err_1term.contains("verify_end_test refused"),
        "got: {err_1term}"
    );

    // 4d. Private `LossMask` without a committed mask slot refused by `bwd_head::check_tgt_mask`.
    check_tgt_mask(&LossMask::Full, 256).expect("positive control: Full mask accepted");
    assert!(
        check_tgt_mask(&LossMask::Private, 256).is_err(),
        "F-mask: LossMask::Private without committed slot must be refused"
    );

    // 4e. Real production mode-7 (`MODE_H1K3E`) O_end positive control + non-zero pad refusal!
    let p = PcsParams::SETTLED;
    let vp = V_SETTLED;
    let m7_o5_shape = Shape { log_n: 21, log_m: 1 };
    let m7_o6_shape = Shape { log_n: 20, log_m: 1 };
    let m7_o5_cfg = CommitCfg {
        layer: END_LAYER,
        oracle: ORACLE_MODEL,
        salted: true,
        zk: true,
        zk_e: true,
    };
    let m7_o6_cfg = CommitCfg {
        layer: END_LAYER,
        oracle: ORACLE_BOUNDARY,
        salted: true,
        zk: true,
        zk_e: true,
    };
    let mut m7_o5_cells = vec![0u64; 1usize << m7_o5_shape.log_n];
    let mut m7_o6_cells = vec![0u64; 1usize << m7_o6_shape.log_n];
    m7_o5_cells[..fx.o5_cells.len()].copy_from_slice(&fx.o5_cells);
    m7_o6_cells[..fx.o6_cells.len()].copy_from_slice(&fx.o6_cells);

    // Negative control: non-zero cell inside mode-7 pad slot of oracle 6 refused by `pcs::commit`.
    let pad_start = pcs::try_pad_slot_start(m7_o6_shape, m7_o6_cfg).expect("pad start") as usize;
    let mut bad_pad_o6 = m7_o6_cells.clone();
    bad_pad_o6[pad_start] = 1;
    assert!(
        pcs::commit(&bad_pad_o6, m7_o6_shape, m7_o6_cfg, &[0x77; 32], &p).is_err(),
        "F-mask: non-zero cell in mode-7 pad slot must be refused by pcs::commit"
    );

    // Positive control: full mode-7 (`MODE_H1K3E`) commit + `open_lin` + `verify_end_test` passes!
    let m7_seed = [0x15u8; 32];
    let c5_m7 = pcs::commit(&m7_o5_cells, m7_o5_shape, m7_o5_cfg, &m7_seed, &p)
        .expect("mode-7 commit o5");
    let c6_m7 = pcs::commit(&m7_o6_cells, m7_o6_shape, m7_o6_cfg, &m7_seed, &p)
        .expect("mode-7 commit o6");
    let c7_m7 = pcs::commit_end_mask(20, &m7_seed, &p).expect("mode-7 commit end mask");

    let est_m7 = EndStatement {
        st: VStatement::proof_end_at((21, 1), (20, 1), MODE_H1K3E),
        model_root: c5_m7.root(),
        boundary_root: c6_m7.root(),
        weights_hidden: true,
    };
    let mut ptr = new_chain(b"tv/m1_forgery_m7");
    ptr.absorb(Tag::new(b"MR14"), &c5_m7.root());
    ptr.absorb(Tag::new(b"BR14"), &c6_m7.root());
    let m7_lins = vec![fx.wds_claim.clone(), fx.closing_claim.clone()];
    let open_m7 = pcs::open_lin(
        &[&c5_m7, &c6_m7, &c7_m7],
        &[vec![], vec![], vec![]],
        &m7_lins,
        &p,
        &mut ptr,
    )
    .expect("mode-7 open_lin");
    let bytes_m7 = open_m7.to_bytes();

    let mut vtr = new_chain(b"tv/m1_forgery_m7");
    vtr.absorb(Tag::new(b"MR14"), &c5_m7.root());
    vtr.absorb(Tag::new(b"BR14"), &c6_m7.root());
    let v_coms_m7 = vec![
        to_v_commitment(&c5_m7),
        to_v_commitment(&c6_m7),
        to_v_commitment(&c7_m7),
    ];
    let v_lins_m7: Vec<VLinClaim> = m7_lins.iter().map(pcs_to_v_lin).collect();
    verify_end_test(
        &mut vtr,
        &est_m7,
        &vp,
        &v_coms_m7,
        &[vec![], vec![], vec![]],
        &v_lins_m7,
        &bytes_m7,
    )
    .expect("positive control: mode-7 O_end with honest D-s LinClaim must pass");
    assert_eq!(ptr.digest(), vtr.digest());

    // Negative control in mode 7: zero committed oracle-6 mask block 0 -> mode-7 verify refuses!
    let mut bad_m7_o6 = m7_o6_cells.clone();
    for c in &mut bad_m7_o6[b0_off..b0_off + b0_len] {
        *c = 0;
    }
    let c6_bad = pcs::commit(&bad_m7_o6, m7_o6_shape, m7_o6_cfg, &m7_seed, &p)
        .expect("mode-7 commit tampered o6");
    let est_bad = EndStatement {
        st: VStatement::proof_end_at((21, 1), (20, 1), MODE_H1K3E),
        model_root: c5_m7.root(),
        boundary_root: c6_bad.root(),
        weights_hidden: true,
    };
    let mut ptr_b = new_chain(b"tv/m1_forgery_m7");
    ptr_b.absorb(Tag::new(b"MR14"), &c5_m7.root());
    ptr_b.absorb(Tag::new(b"BR14"), &c6_bad.root());
    let open_bad = pcs::open_lin(
        &[&c5_m7, &c6_bad, &c7_m7],
        &[vec![], vec![], vec![]],
        &m7_lins,
        &p,
        &mut ptr_b,
    )
    .expect("open tampered");
    let mut vtr_b = new_chain(b"tv/m1_forgery_m7");
    vtr_b.absorb(Tag::new(b"MR14"), &c5_m7.root());
    vtr_b.absorb(Tag::new(b"BR14"), &c6_bad.root());
    let v_coms_bad = vec![
        to_v_commitment(&c5_m7),
        to_v_commitment(&c6_bad),
        to_v_commitment(&c7_m7),
    ];
    assert!(
        verify_end_test(
            &mut vtr_b,
            &est_bad,
            &vp,
            &v_coms_bad,
            &[vec![], vec![], vec![]],
            &v_lins_m7,
            &open_bad.to_bytes(),
        )
        .is_err(),
        "F-mask (mode 7): zeroed mask block in oracle 6 must be refused by mode-7 O_end"
    );
}

// ---------------------------------------------------------------------------
// 5. F-tgt-shift: off-by-1 causal shift / last-token LossMask forgery caught
// ---------------------------------------------------------------------------

#[test]
fn test_f_tgt_shift_causal_boundary_and_last_mask_caught() {
    let n = 8usize; // S = 256
    let s = 1usize << n;
    let r_row: Vec<E> = (0..n)
        .map(|i| ext_const(11 + i as u64 * 13, 29 + i as u64 * 17, 43 + i as u64 * 19))
        .collect();
    let r_y: Vec<E> = (0..n)
        .map(|i| ext_const(59 + i as u64 * 23, 71 + i as u64 * 29, 89 + i as u64 * 31))
        .collect();

    // Positive control: `head_masked::shift_mle_eval` agrees with separate-author `bwd_head::shift_mle`
    // and passes `verify_tgt_shift_relation`.
    let exact_eval = shift_mle_eval(&r_row, &r_y).expect("exact shift MLE");
    assert_eq!(exact_eval, shift_mle(&r_row, &r_y), "prover and verifier shift MLE must match");
    verify_tgt_shift_relation(&r_row, &r_y, exact_eval, ShiftMleMode::Exact)
        .expect("positive control: exact shift MLE passes verify_tgt_shift_relation");

    // Check boolean corner at last token `r = S - 1`: `Shift(S - 1, y) == 0` for every `y in 0..S`.
    let last_bits = head_bits((s - 1) as u64, n);
    for y_idx in [0usize, 1, 7, s - 2, s - 1] {
        let y_bits = head_bits(y_idx as u64, n);
        assert_eq!(shift_mle_eval(&last_bits, &y_bits).unwrap(), E::zero());
        assert_eq!(shift_mle(&last_bits, &y_bits), E::zero());
    }
    // Check causal interior corner `(42, 43) -> 1`, `(42, 42) -> 0`.
    let b42 = head_bits(42, n);
    let b43 = head_bits(43, n);
    assert_eq!(shift_mle_eval(&b42, &b43).unwrap(), E::one());
    assert_eq!(shift_mle_eval(&b42, &b42).unwrap(), E::zero());

    // Negative controls (5a): every wrong ShiftRule (`Identity`, `Cyclic`, `By2`) refused with NAME_TGT_SHIFT.
    for bad_rule in [ShiftRule::Identity, ShiftRule::Cyclic, ShiftRule::By2] {
        let forged_eval = shift_rule_mle(bad_rule, &r_row, &r_y);
        assert_ne!(forged_eval, exact_eval, "mutant rule {bad_rule:?} must differ from Next");
        let err = verify_tgt_shift_relation(&r_row, &r_y, forged_eval, ShiftMleMode::Exact)
            .expect_err("F-tgt-shift: forged shift rule must be refused");
        assert_eq!(err, NAME_TGT_SHIFT);
    }

    // Negative control (5b): leaving last token unmasked (`mask[S - 1] = 1`) refused with NAME_TGT_SHIFT.
    let bad_mask = vec![B::one(); s];
    let cs_s = zkml_reduction::skel::v4v::bwd_head::CeScale::of_count(s as u64).unwrap();
    let err_last = check_public_mask_and_ce_scale(&bad_mask, cs_s)
        .expect_err("F-tgt-shift: mask[S-1] = 1 must be refused");
    assert_eq!(err_last, NAME_TGT_SHIFT);

    // Negative control (5c): reference `head_ref::tgt_matrix` mutants (`no_shift`, `TokenOutOfVocab`).
    let dims = HeadDims { s: 16, d: 8, v: 32 };
    let inp = head_ref::kat_inputs(dims, 99);
    let tgt_spec = head_ref::tgt_matrix(HeadCfg::SPEC, &inp.tokens, &inp.loss_mask, dims.v)
        .expect("SPEC tgt_matrix");
    let tgt_noshift = head_ref::tgt_matrix(
        HeadCfg { no_shift: true, ..HeadCfg::SPEC },
        &inp.tokens,
        &inp.loss_mask,
        dims.v,
    )
    .expect("no_shift tgt_matrix");
    assert_ne!(tgt_spec, tgt_noshift, "F-tgt-shift: no_shift mutant must change tgt_matrix");

    let mut bad_tokens = inp.tokens.clone();
    bad_tokens[3] = dims.v as u32;
    assert!(
        matches!(
            head_ref::tgt_matrix(HeadCfg::SPEC, &bad_tokens, &inp.loss_mask, dims.v),
            Err(HeadRefusal::TokenOutOfVocab { .. })
        ),
        "F-tgt-shift: out-of-range token id must return HeadRefusal::TokenOutOfVocab"
    );
}

// ---------------------------------------------------------------------------
// 6. F-tied-split: drop `g_head` from tied `g_embedding = g_embed + g_head^T`
// ---------------------------------------------------------------------------

#[test]
fn test_f_tied_split_drop_g_head_caught_by_algebra_and_oend() {
    // Small tied shape: V = 8 (nv = 3), d = 8 (nm = 3) -> `g_embedding` has 64 cells (`log_size = 6`).
    let v_dim = 8usize;
    let d_dim = 8usize;
    let n_emb = v_dim * d_dim;

    // Non-symmetric `g_embed` (`V x d`) and `g_head` (`d x V`), tied sum `g_embedding = g_embed + g_head^T`.
    let mut g_embed = vec![0u64; n_emb];
    let mut g_head = vec![0u64; n_emb];
    let mut g_embedding = vec![0u64; n_emb];
    for v in 0..v_dim {
        for j in 0..d_dim {
            let ge = ((v * 13 + j * 7 + 5) % 101) as u64 + 1;
            let gh = ((j * 19 + v * 23 + 11) % 103) as u64 + 2;
            g_embed[v * d_dim + j] = ge;
            g_head[j * v_dim + v] = gh;
            g_embedding[v * d_dim + j] = (ge + gh) % gl::P;
        }
    }

    // Little-endian bit order:
    // `g_embedding[v * d + j]` has low bits `j` (`r_d`, nm=3) and high bits `v` (`r_v`, nv=3): `rho = [r_d || r_v]`.
    // `g_head[j * V + v]` has low bits `v` (`r_v`) and high bits `j` (`r_d`): `rho_head = tied_head_point(&rho, 3, 3)`.
    let r_d: Vec<E> = (0..3).map(|i| ext_const(61 + i * 13, 73 + i * 17, 89 + i * 19)).collect();
    let r_v: Vec<E> = (0..3).map(|i| ext_const(17 + i * 5, 31 + i * 7, 47 + i * 11)).collect();
    let mut rho_emb = r_d.clone();
    rho_emb.extend_from_slice(&r_v);
    let rho_head = tied_head_point(&rho_emb, 3, 3).expect("tied_head_point");

    let g_emb_eval = eval_mle_u64(&g_embedding, &rho_emb);
    let g_scatter_eval = eval_mle_u64(&g_embed, &rho_emb);
    let g_head_eval = eval_mle_u64(&g_head, &rho_head);
    assert_eq!(g_emb_eval, g_scatter_eval + g_head_eval, "MLE linearity of tied sum");

    // 6a. Algebraic split check via `begin_tied_embedding_split` + `verify_tied_split_algebra`!
    let r_kappa = ext_const(31, 47, 59);
    let kappa_split = kappa_at(r_kappa);
    let m_split = ext_const(709, 811, 919);
    let m_split_group = ScalarGroupRef {
        oracle: ORACLE_BOUNDARY,
        cell: 4096,
        kappa: kappa_split,
    };
    let mut port_tr = PortTranscript::new(b"tv/m1_tied_split");
    let split = begin_tied_embedding_split(g_scatter_eval, m_split, m_split_group, &mut port_tr);

    // Positive control: honest `v_scat + v_head == g_embedding(rho)` passes.
    verify_tied_split_algebra(
        split.masked_leg_a,
        g_scatter_eval,
        g_head_eval,
        g_emb_eval,
        kappa_split,
        m_split,
    )
    .expect("positive control: honest tied split passes verify_tied_split_algebra");

    // Negative control (6a-1): drop `g_head` from tied `g_embedding` (`g_embedding_bad = g_embed`).
    let g_emb_dropped_head = eval_mle_u64(&g_embed, &rho_emb);
    assert_eq!(
        verify_tied_split_algebra(
            split.masked_leg_a,
            g_scatter_eval,
            g_head_eval,
            g_emb_dropped_head,
            kappa_split,
            m_split,
        ),
        Err(NAME_TIED_SPLIT_MISMATCH),
        "F-tied-split: dropping g_head from g_embedding must return NAME_TIED_SPLIT_MISMATCH"
    );

    // Negative control (6a-2): transpose-misorder `g_head` (evaluate at `rho_emb` instead of `rho_head`).
    let g_head_wrong_order = eval_mle_u64(&g_head, &rho_emb);
    assert_ne!(g_head_wrong_order, g_head_eval);
    assert_eq!(
        verify_tied_split_algebra(
            split.masked_leg_a,
            g_scatter_eval,
            g_head_wrong_order,
            g_emb_eval,
            kappa_split,
            m_split,
        ),
        Err(NAME_TIED_SPLIT_MISMATCH),
        "F-tied-split: wrong transpose order on g_head must return NAME_TIED_SPLIT_MISMATCH"
    );

    // 6b. Full real CPU WHIR C2' `O_end` verification of the coupled 2-LinClaim tied split
    //     generated directly by `tied_split_extra_terms` + `build_ds_closing_lin_claim`!
    let fx = DsOendFixture::build(E::one());
    let o5_cells = fx.o5_cells.clone();
    let mut o6_cells = fx.o6_cells.clone();
    // Oracle 6 layout (keeping `fx`'s weight-DS block at [2048..2064) intact):
    //   [0..64)      : `g_embedding` (tied `g_embed + g_head^T`)
    //   [1024..1040) : mask block for `emb_scatter_ds` (deg 2, 16 cells)
    //   [1056..1072) : mask block for `head_du_ds` (deg 2, 16 cells)
    //   [4096..4100) : 4-cell home scalar group `m_split = [c0, c1, c2, 0]`
    o6_cells[0..64].copy_from_slice(&g_embedding);
    let (w_b1, b1_cells) = make_mask_block(2, 31415);
    let (w_b2, b2_cells) = make_mask_block(2, 27182);
    o6_cells[1024..1024 + b1_cells.len()].copy_from_slice(&b1_cells);
    o6_cells[1056..1056 + b2_cells.len()].copy_from_slice(&b2_cells);
    write_scalar_group(&mut o6_cells, 4096, m_split);

    // Sanity-check `scalar_group_term` evaluates to `weight * kappa_split * m_split` on `o6_cells[4096..4100]`.
    let st = scalar_group_term(m_split_group, E::one()).expect("scalar_group_term");
    let st_eval = st.coef * eval_mle_u64(&o6_cells[4096..4100], &st.point);
    assert_eq!(st_eval, kappa_split * m_split, "scalar_group_term MLE equals kappa * m_split");

    let emb_slot = SlotRef { oracle: ORACLE_BOUNDARY, offset: 0, log_size: 6 };
    let k_scat = 1usize;
    let k_head = 1usize;
    let eps_scat = ext_const(101, 203, 307);
    let eps_head = ext_const(409, 503, 601);
    let (extra_scat, extra_head) = tied_split_extra_terms(
        &split,
        emb_slot,
        &rho_emb,
        k_scat,
        eps_scat,
        k_head,
        eps_head,
    )
    .expect("tied_split_extra_terms");

    let r1 = ext_const(13, 29, 41);
    let r2 = ext_const(53, 67, 83);
    let m1_val = eval_uni_poly(&w_b1, r1);
    let m2_val = eval_uni_poly(&w_b2, r2);
    let w_scat = eps_scat * inv_two_pow(k_scat).unwrap();
    let w_head = eps_head * inv_two_pow(k_head).unwrap();

    // Closing equations (exact constant-shift form-(b) tied split):
    //   1) `emb_scatter_ds`: `input_claim = a_scat = g_scatter + kappa * m_split`,
    //      `v_1 - eps_scat * phi_1 = m1 + w_scat * (a_scat - g_scatter) = m1 + w_scat * kappa * m_split`
    //   2) `head_du_ds`:     `input_claim = -a_scat`,
    //      `v_2 - eps_head * phi_2 = m2 + w_head * (-a_scat - g_head) = m2 - w_head * g_embedding(rho) - w_head * kappa * m_split`
    let sigma_scat = m1_val + w_scat * (split.masked_leg_a - g_scatter_eval);
    let sigma_head = m2_val + w_head * (-split.masked_leg_a - g_head_eval);

    let claim_scat = msc_to_pcs_lin(
        &build_ds_closing_lin_claim(
            ORACLE_BOUNDARY,
            &[1024],
            &[2],
            &[r1],
            sigma_scat,
            eps_scat,
            E::zero(),
            extra_scat,
        )
        .expect("claim_scat"),
    );
    let claim_head = msc_to_pcs_lin(
        &build_ds_closing_lin_claim(
            ORACLE_BOUNDARY,
            &[1056],
            &[2],
            &[r2],
            sigma_head,
            eps_head,
            E::zero(),
            extra_head,
        )
        .expect("claim_head"),
    );

    // Positive control: honest tied `g_embedding = g_embed + g_head^T` passes O_end!
    fx.prove_and_verify(
        &o5_cells,
        &o6_cells,
        vec![],
        vec![],
        vec![claim_scat.clone(), claim_head.clone()],
        None,
    )
    .expect("positive control: honest coupled tied-split O_end must pass");

    // Negative control (6b-1): drop `g_head` from committed `g_embedding` (`o6[0..64] = g_embed`)!
    let mut dropped_o6 = o6_cells.clone();
    dropped_o6[0..64].copy_from_slice(&g_embed);
    let err_drop = fx
        .prove_and_verify(
            &o5_cells,
            &dropped_o6,
            vec![],
            vec![],
            vec![claim_scat.clone(), claim_head.clone()],
            None,
        )
        .expect_err("F-tied-split: dropping g_head from committed g_embedding must be refused by O_end");
    assert!(err_drop.contains("verify_end_test refused"), "got: {err_drop}");

    // Negative control (6b-2): tamper committed 4-cell `m_split` scalar group in oracle 6!
    let mut bad_msplit_o6 = o6_cells.clone();
    bad_msplit_o6[4096] = (bad_msplit_o6[4096] + 1) % gl::P;
    let err_ms = fx
        .prove_and_verify(&o5_cells, &bad_msplit_o6, vec![], vec![], vec![claim_scat, claim_head], None)
        .expect_err("F-tied-split: tampered m_split scalar group must be refused by O_end");
    assert!(err_ms.contains("verify_end_test refused"), "got: {err_ms}");
}

// ---------------------------------------------------------------------------
// 7. F-clip: forge A10 L2 norm / clip factor -> caught by `clip_prove`
// ---------------------------------------------------------------------------

#[test]
fn test_f_clip_a10_norm_and_factor_forgeries_caught() {
    // 7a. Clipped regime: `||g||_2 > max_norm` (`max_norm = 1.0`, `g = 64` entries of `+-0.5` -> `||g||_2 = 4.0`).
    let g_large: Vec<u32> = (0..64)
        .map(|i| (if i % 2 == 0 { 0.5f32 } else { -0.5f32 }).to_bits())
        .collect();
    let cfg_clip = ClipCfg::new(1.0f32, vec![32, 32]);
    let mut tally = Tally::default();
    let (run_clip, wit_clip) = clip_prove::prove(&g_large, &cfg_clip, &mut tally, true)
        .expect("positive control: clipped prove must succeed");
    let wit_clip = wit_clip.expect("keep = true returns witness");
    let verified_g1 = clip_prove::verify_witness(&g_large, &cfg_clip, &wit_clip)
        .expect("positive control: honest clipped witness must pass verify_witness");
    assert_eq!(verified_g1, run_clip.g1);
    assert!(f32::from_bits(verified_g1[0]).abs() < 0.5f32, "gradient must actually be clipped");

    // 7b. Unclipped regime: `||g||_2 <= max_norm` (`max_norm = 10.0`).
    let cfg_noclip = ClipCfg::new(10.0f32, vec![32, 32]);
    let mut tally2 = Tally::default();
    let (run_noclip, wit_noclip) = clip_prove::prove(&g_large, &cfg_noclip, &mut tally2, true)
        .expect("positive control: unclipped prove must succeed");
    let wit_noclip = wit_noclip.expect("witness");
    let verified_noclip = clip_prove::verify_witness(&g_large, &cfg_noclip, &wit_noclip)
        .expect("positive control: honest unclipped witness must pass verify_witness");
    assert_eq!(verified_noclip, g_large, "unclipped output must equal input bits");
    assert_eq!(verified_noclip, run_noclip.g1);

    // Negative control (7c): force clip factor `c = 1.0` when `||g||_2 > max_norm` (`min` branch forgery).
    let mut forged_min = wit_clip.clone();
    forged_min.tail.min.lt = 0;
    forged_min.tail.min.out = Up::from_bits(1.0f32.to_bits()).unwrap();
    assert!(
        clip_prove::verify_witness(&g_large, &cfg_clip, &forged_min).is_err(),
        "F-clip: forcing c = 1.0 when norm > max_norm must be refused"
    );

    // Negative control (7d): forge `norm2` scalar cell by substituting a smaller-norm `ScalarCell`.
    let g_small: Vec<u32> = vec![0.05f32.to_bits(); 64];
    let mut tally3 = Tally::default();
    let (_, wit_small) = clip_prove::prove(&g_small, &cfg_clip, &mut tally3, true).unwrap();
    let mut forged_norm2 = wit_clip.clone();
    forged_norm2.norm2 = wit_small.unwrap().norm2;
    assert!(
        clip_prove::verify_witness(&g_large, &cfg_clip, &forged_norm2).is_err(),
        "F-clip: substituting smaller norm2 scalar cell must be refused"
    );

    // Negative control (7e): tamper 1 squared-leaf multiplication product `sq[0].p`.
    let mut forged_sq = wit_clip.clone();
    forged_sq.sq[0].p ^= 1;
    assert!(
        clip_prove::verify_witness(&g_large, &cfg_clip, &forged_sq).is_err(),
        "F-clip: tampering squared gradient leaf must be refused"
    );

    // Negative control (7f): tamper 1 clipped output gradient mantissa `clip[0].round.f`.
    let mut forged_out = wit_clip.clone();
    forged_out.clip[0].round.f ^= 1;
    assert!(
        clip_prove::verify_witness(&g_large, &cfg_clip, &forged_out).is_err(),
        "F-clip: tampering clipped output leaf must be refused"
    );

    // Negative control (7g): NaN / Inf gradient input refused with `ClipErr::NanOrInf`.
    let mut g_nan = g_large.clone();
    g_nan[5] = f32::NAN.to_bits();
    assert!(
        matches!(clip_prove::prove(&g_nan, &cfg_clip, &mut Tally::default(), false), Err(ClipErr::NanOrInf)),
        "F-clip: NaN gradient must return ClipErr::NanOrInf"
    );
    let mut g_inf = g_large;
    g_inf[5] = f32::INFINITY.to_bits();
    assert!(
        matches!(clip_prove::prove(&g_inf, &cfg_clip, &mut Tally::default(), false), Err(ClipErr::NanOrInf)),
        "F-clip: Inf gradient must return ClipErr::NanOrInf"
    );
}

// ---------------------------------------------------------------------------
// 8. F-adamw: FP32 RNE AdamW step witness + verifier + rounding mutant kills
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct AdamWParams {
    lr: u32,
    beta1: u32,
    one_m_b1: u32,
    beta2: u32,
    one_m_b2: u32,
    inv_bc1: u32,
    inv_bc2: u32,
    eps: u32,
    decay_factor: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AdamWElemWitness {
    w0: u32,
    m0: u32,
    v0: u32,
    g: u32,
    m1: u32,
    v1: u32,
    m_hat: u32,
    v_hat: u32,
    den: u32,
    step: u32,
    w_dec: u32,
    w1: u32,
}

fn adamw_step_with_cfg(
    cfg: RneCfg,
    p: AdamWParams,
    w0: u32,
    m0: u32,
    v0: u32,
    g: u32,
) -> Result<AdamWElemWitness, Fp32Refusal> {
    for &b in &[w0, m0, v0, g] {
        let u = fp32_rne_ref::unpack(b)?;
        assert!(u.identities_hold());
    }
    let b1_m0 = fp32_rne_ref::mul_t(cfg, p.beta1, m0)?.0;
    let omb1_g = fp32_rne_ref::mul_t(cfg, p.one_m_b1, g)?.0;
    let m1 = fp32_rne_ref::add_t(cfg, b1_m0, omb1_g)?.0;

    let g_sq = fp32_rne_ref::mul_t(cfg, g, g)?.0;
    let b2_v0 = fp32_rne_ref::mul_t(cfg, p.beta2, v0)?.0;
    let omb2_gsq = fp32_rne_ref::mul_t(cfg, p.one_m_b2, g_sq)?.0;
    let v1 = fp32_rne_ref::add_t(cfg, b2_v0, omb2_gsq)?.0;

    let m_hat = fp32_rne_ref::div_t(cfg, m1, p.inv_bc1)?.0;
    let v_hat = fp32_rne_ref::div_t(cfg, v1, p.inv_bc2)?.0;
    let root_v = fp32_rne_ref::sqrt_t(cfg, v_hat)?.0;
    let den = fp32_rne_ref::add_t(cfg, root_v, p.eps)?.0;
    let ratio = fp32_rne_ref::div_t(cfg, m_hat, den)?.0;
    let step = fp32_rne_ref::mul_t(cfg, p.lr, ratio)?.0;

    let w_dec = fp32_rne_ref::mul_t(cfg, w0, p.decay_factor)?.0;
    let neg_step = step ^ 0x8000_0000;
    let w1 = fp32_rne_ref::add_t(cfg, w_dec, neg_step)?.0;

    Ok(AdamWElemWitness { w0, m0, v0, g, m1, v1, m_hat, v_hat, den, step, w_dec, w1 })
}

fn verify_adamw_elem(p: AdamWParams, w: &AdamWElemWitness) -> Result<(), &'static str> {
    let want = adamw_step_with_cfg(RneCfg::SPEC, p, w.w0, w.m0, w.v0, w.g)
        .map_err(|r| r.name())?;
    if w.m1 != want.m1 {
        return Err("F-adamw: m1 mismatch");
    }
    if w.v1 != want.v1 {
        return Err("F-adamw: v1 mismatch");
    }
    if w.m_hat != want.m_hat || w.v_hat != want.v_hat {
        return Err("F-adamw: bias-corrected moment mismatch");
    }
    if w.den != want.den {
        return Err("F-adamw: sqrt(v_hat) + eps denominator mismatch");
    }
    if w.step != want.step {
        return Err("F-adamw: lr * m_hat / den mismatch");
    }
    if w.w_dec != want.w_dec {
        return Err("F-adamw: decoupled weight decay mismatch");
    }
    if w.w1 != want.w1 {
        return Err("F-adamw: updated weight w1 mismatch");
    }
    Ok(())
}

#[test]
fn test_f_adamw_fp32_rne_step_and_forgeries_caught() {
    let hp = AdamWParams {
        lr: 1.0e-3f32.to_bits(),
        beta1: 0.9f32.to_bits(),
        one_m_b1: 0.1f32.to_bits(),
        beta2: 0.95f32.to_bits(),
        one_m_b2: 0.05f32.to_bits(),
        inv_bc1: 0.1f32.to_bits(),
        inv_bc2: 0.05f32.to_bits(),
        eps: 1.0e-8f32.to_bits(),
        decay_factor: (1.0f32 - 1.0e-3f32 * 0.1f32).to_bits(),
    };

    // 8a. Positive control across 32 diverse parameters (matches IEEE-754 hardware f32 bit-for-bit!).
    let mut wits = Vec::with_capacity(32);
    for i in 0..32usize {
        let w0 = ((i as f32 - 15.5) * 0.037).to_bits();
        let m0 = ((i as f32 - 10.0) * 1.3e-4).to_bits();
        let v0 = ((i as f32 + 1.0) * 2.5e-6).to_bits();
        let g = ((i as f32 - 12.25) * 0.019).to_bits();
        let wit = adamw_step_with_cfg(RneCfg::SPEC, hp, w0, m0, v0, g)
            .expect("positive control: honest FP32 RNE AdamW step");
        verify_adamw_elem(hp, &wit).expect("positive control: honest AdamW witness passes verifier");

        let hw_m1 = f32::from_bits(hp.beta1) * f32::from_bits(m0) + f32::from_bits(hp.one_m_b1) * f32::from_bits(g);
        let hw_v1 = f32::from_bits(hp.beta2) * f32::from_bits(v0)
            + f32::from_bits(hp.one_m_b2) * (f32::from_bits(g) * f32::from_bits(g));
        let hw_mh = hw_m1 / f32::from_bits(hp.inv_bc1);
        let hw_vh = hw_v1 / f32::from_bits(hp.inv_bc2);
        let hw_den = hw_vh.sqrt() + f32::from_bits(hp.eps);
        let hw_step = f32::from_bits(hp.lr) * (hw_mh / hw_den);
        let hw_w1 = f32::from_bits(w0) * f32::from_bits(hp.decay_factor) - hw_step;
        assert_eq!(wit.w1, hw_w1.to_bits(), "AdamW RNE ref must match IEEE-754 f32 bit-exact at i={i}");
        wits.push(wit);
    }

    // Negative control (8b): 1-ULP corruption on updated weight `w1`.
    let mut bad_w1 = wits[3];
    bad_w1.w1 ^= 1;
    assert_eq!(verify_adamw_elem(hp, &bad_w1), Err("F-adamw: updated weight w1 mismatch"));

    // Negative control (8c): 1-ULP corruption on first moment `m1` or second moment `v1`.
    let mut bad_m1 = wits[5];
    bad_m1.m1 ^= 1;
    assert_eq!(verify_adamw_elem(hp, &bad_m1), Err("F-adamw: m1 mismatch"));
    let mut bad_v1 = wits[5];
    bad_v1.v1 ^= 1;
    assert_eq!(verify_adamw_elem(hp, &bad_v1), Err("F-adamw: v1 mismatch"));

    // Negative control (8d): skip decoupled weight decay (`w_dec = w0`).
    let mut no_wd = wits[7];
    no_wd.w_dec = no_wd.w0;
    no_wd.w1 = fp32_rne_ref::add(no_wd.w0, no_wd.step ^ 0x8000_0000).unwrap();
    assert_eq!(verify_adamw_elem(hp, &no_wd), Err("F-adamw: decoupled weight decay mismatch"));

    // Negative control (8e): drop `eps` in denominator (`den = sqrt(v_hat)`).
    let mut no_eps = wits[9];
    no_eps.den = fp32_rne_ref::sqrt(no_eps.v_hat).unwrap();
    assert_eq!(verify_adamw_elem(hp, &no_eps), Err("F-adamw: sqrt(v_hat) + eps denominator mismatch"));

    // Negative control (8f): NaN, Inf, negative `v_hat`, division by zero refused by exact variant!
    assert_eq!(
        adamw_step_with_cfg(RneCfg::SPEC, hp, wits[0].w0, wits[0].m0, wits[0].v0, f32::NAN.to_bits()),
        Err(Fp32Refusal::NanOrInf)
    );
    assert_eq!(
        adamw_step_with_cfg(RneCfg::SPEC, hp, wits[0].w0, wits[0].m0, wits[0].v0, f32::INFINITY.to_bits()),
        Err(Fp32Refusal::NanOrInf)
    );
    assert_eq!(
        adamw_step_with_cfg(RneCfg::SPEC, hp, wits[0].w0, wits[0].m0, (-1.0f32).to_bits(), 0.0f32.to_bits()),
        Err(Fp32Refusal::SqrtOfNegative)
    );
    let zero_bc = AdamWParams { inv_bc1: 0.0f32.to_bits(), ..hp };
    assert_eq!(
        adamw_step_with_cfg(RneCfg::SPEC, zero_bc, wits[0].w0, wits[0].m0, wits[0].v0, wits[0].g),
        Err(Fp32Refusal::DivByZero)
    );

    // Negative control (8g): EVERY planted FP32 rounding mutant in `RneCfg::mutants()` is caught!
    let mut killed = 0usize;
    let mutants = RneCfg::mutants();
    assert!(!mutants.is_empty());
    for (name, mcfg) in &mutants {
        let mut caught = false;
        'ops: for op in fp32_rne_ref::Op::ALL {
            for (a, b) in fp32_rne_ref::kat_pairs(op, 128, 20261129) {
                let r_spec = op.run(RneCfg::SPEC, a, b).map(|(o, _)| o);
                let r_mut = op.run(*mcfg, a, b).map(|(o, _)| o);
                if r_spec != r_mut {
                    caught = true;
                    break 'ops;
                }
            }
        }
        assert!(caught, "F-adamw: FP32 rounding mutant `{name}` escaped detection!");
        killed += 1;
    }
    assert_eq!(killed, mutants.len());
}

// ---------------------------------------------------------------------------
// 9. Layout, gain site enumeration & adjoint consistency checks (Llama Nano 8M)
// ---------------------------------------------------------------------------

#[test]
fn test_nano_8m_layout_gains_and_bwd_slot_classification() {
    // Llama Nano 8M: L=8, S=256, d=256, f=1024, h=4, kv=1, dh=64, V=4096.
    // `pd` array order: `[n_layers, seq, d_model, n_q, n_kv, d_h, d_ff]`.
    let nano_pd: [u32; 7] = [8, 256, 256, 4, 1, 64, 1024];
    check_pe_dims((1, 256, 8), nano_pd).expect("positive control: Llama Nano 8M PD dims pass");

    // Negative control: wrong `d_ff` refused by `check_pe_dims`.
    let bad_pd: [u32; 7] = [8, 256, 256, 4, 1, 64, 512];
    assert!(
        check_pe_dims((1, 256, 8), bad_pd).is_err(),
        "wrong d_ff must be refused by check_pe_dims"
    );

    // Gain site enumeration: `2L + 1 = 17` distinct sites with distinct `g_gamma` slot names.
    let sites = all_gain_sites(8);
    assert_eq!(sites.len(), 17);
    let mut names = std::collections::BTreeSet::new();
    for s in &sites {
        let gname = s.grad_slot_name();
        assert!(is_bwd_slot(&gname), "gain grad slot {gname} must classify as bwd slot");
        assert!(names.insert(gname.clone()), "duplicate gain slot {gname}");
    }
    assert!(is_bwd_slot("g_gate_0"));
    assert!(is_bwd_slot("g_embedding"));
    assert!(is_bwd_slot("tgt"));
    assert!(!is_bwd_slot("gate_0"));
    assert!(!is_bwd_slot("embedding"));

    // Adjoint identity check on `head_ref::gain_fwd` / `gain_dn` / `gain_grad`.
    let n_mat = Mat::from_fn(2, 4, |i, j| ((i * 11 + j * 7 + 3) as u64) % gl::P);
    let gamma = vec![2u64, 4, 6, 8];
    let dy = Mat::from_fn(2, 4, |i, j| ((i * 13 + j * 5 + 9) as u64) % gl::P);
    let y = head_ref::gain_fwd(&n_mat, &gamma);
    let dn = head_ref::gain_dn(&dy, &gamma);
    let dg = head_ref::gain_grad(&dy, &n_mat);
    let mut lhs = 0u128;
    let mut rhs_dn = 0u128;
    for i in 0..2 {
        for j in 0..4 {
            lhs = (lhs + (dy.at(i, j) as u128) * (y.at(i, j) as u128)) % (gl::P as u128);
            rhs_dn = (rhs_dn + (dn.at(i, j) as u128) * (n_mat.at(i, j) as u128)) % (gl::P as u128);
        }
    }
    let rhs_dg: u128 = dg
        .iter()
        .zip(&gamma)
        .map(|(&a, &b)| (a as u128 * b as u128) % (gl::P as u128))
        .sum::<u128>()
        % (gl::P as u128);
    assert_eq!(lhs, rhs_dn, "gain_dn adjoint identity must hold");
    assert_eq!(lhs, rhs_dg, "gain_grad adjoint identity must hold");
}
