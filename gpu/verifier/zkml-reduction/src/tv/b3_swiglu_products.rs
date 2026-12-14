//! Committed column layout and equations for the Nano SwiGLU adjoints.
//!
//! The composed proof must open the gate-code join on both commitments,
//! check both table outputs against that code, and prove the two products.

use ark_ff::{One, Zero};
use zkml_verifier::fasr_next::cast_kind;

use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
use crate::fasr_next::cast_exact::{CommitId, LayerStmt};
use crate::fasr_next::field::{B, ChallengeField, canon};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, challenges};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::fasr_next::nonneg_div::leaf::{Affine, Lookup, TableSpec};
use crate::fp8::{Fp8, Fp8Grid};
use crate::goldilocks::{Ext as E, lift};
use crate::skel::full::{c2p_main, cast_index};
use crate::skel::v4v::bwd::home_term;
use crate::skel::v4v::bwd_layer::LAYER_FWD_DATA_NANO;
use crate::skel::v4v::{Refused, V4Site};
use crate::wipe::SecretVec;

use super::b3_forward_operands;
use super::b3_vjp_fracs::E4M3_FRAC;
use super::deg5_zc::{AtomSpec, Gate, MaskPlan, ZcProof, ZcStatement, verify_deg5_zc};
use super::f8_contract::ORACLE_LAYER_MAIN;
use super::layer_bwd_oracle::{CastSite, LayerBwdLayout, NCol, NormSite};

pub const TOKEN_LOG: u32 = 8;
pub const FEATURE_LOG: u32 = 10;
pub const WORD_LOG: u32 = TOKEN_LOG + FEATURE_LOG;
pub const WORDS: u64 = 1 << WORD_LOG;
pub const BANK_BASE: u64 = (1 << 25) + (3 << 20);
pub const BANK_END: u64 = BANK_BASE + (1 << 20);
pub const CODE_HOME: usize = b3_forward_operands::PER_LAYER + super::b3_normed_operands::PER_LAYER;

const _: () = assert!(BANK_END <= LAYER_FWD_DATA_NANO);
const _: () = assert!(BANK_BASE % WORDS == 0 && BANK_BASE + 3 * WORDS <= BANK_END);
const _: () = assert!(CODE_HOME < b3_forward_operands::HOMES_PER_LAYER);

const fn column(offset: u64) -> AtomSpec {
    AtomSpec {
        oracle: ORACLE_LAYER_MAIN,
        offset,
        log_size: WORD_LOG,
    }
}

pub const GATE_CODE: AtomSpec = column(BANK_BASE);
pub const SILU: AtomSpec = column(BANK_BASE + WORDS);
pub const SILU_PRIME: AtomSpec = column(BANK_BASE + 2 * WORDS);
pub const MULTIPLICITIES: AtomSpec = AtomSpec {
    oracle: ORACLE_LAYER_MAIN,
    offset: BANK_BASE + 3 * WORDS,
    log_size: 8,
};
const _: () = assert!(MULTIPLICITIES.offset + (1 << MULTIPLICITIES.log_size) <= BANK_END);
const TABLE_NAME: &str = "Nano SwiGLU gate tuple";
const TABLE_TAG: u64 = u64::from_le_bytes(*b"swigluv1");

/// One tuple relation shared by the two product branches. The lookup and
/// the table are available to the existing fraction-tree leaf schedule.
pub fn table_lookup() -> (Lookup, TableSpec) {
    let silu = Branch::Up.table();
    let prime = Branch::Gate.table();
    let rows = (0..256)
        .map(|code| {
            vec![
                code as i128,
                i128::from(canon(silu[code])),
                i128::from(canon(prime[code])),
            ]
        })
        .collect();
    (
        Lookup::tuple(
            TABLE_NAME,
            WORD_LOG as usize,
            TABLE_TAG,
            [GATE_CODE, SILU, SILU_PRIME]
                .into_iter()
                .map(Affine::atom)
                .collect(),
        ),
        TableSpec::tuple(TABLE_NAME, TABLE_TAG, 3, rows, MULTIPLICITIES),
    )
}

/// Number of uses of each gate code across the complete Nano layer grid.
pub fn multiplicities(codes: &[u8]) -> Result<SecretVec<u64>, Refused> {
    if codes.len() != WORDS as usize {
        return Err(refuse("wrong gate-code count for the joint lookup"));
    }
    let mut counts = SecretVec::new(vec![0; 256]);
    for &code in codes {
        counts[usize::from(code)] += 1;
    }
    Ok(counts)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Branch {
    Gate,
    Up,
}

pub const BRANCHES: [Branch; 2] = [Branch::Gate, Branch::Up];

impl Branch {
    fn sources(self) -> (AtomSpec, NormSite, CastSite) {
        match self {
            Self::Gate => (SILU_PRIME, NormSite::N1b, CastSite::L3),
            Self::Up => (SILU, NormSite::N1, CastSite::L5),
        }
    }

    /// The raw OCP E4M3 value for this leg, indexed by the forward gate
    /// cast's byte code.
    pub fn table(self) -> [B; 256] {
        if self == Self::Up {
            return crate::fasr_next::silu::silu_code_table()
                .try_into()
                .expect("one SiLU value per FP8 code");
        }
        std::array::from_fn(|code| {
            let rank = crate::fasr_next::silu::rank_of_code(code);
            let x = crate::resident::mlp::sound::fp8_of_rank(rank).dequantize();
            Fp8::quantize_on(Fp8Grid::Ocp448, crate::stark::train::ext::silu_prime_ref(x))
                .to_field::<B>()
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Product {
    pub branch: Branch,
    pub activation: AtomSpec,
    pub quotient: AtomSpec,
    pub result: AtomSpec,
}

impl Product {
    /// The atoms are in token-major [token, feature] order. This gate's
    /// atom order is [raw FP8 operand, normalized integer, cast integer].
    pub fn gate(self) -> Gate {
        self.gate_at(0)
    }

    fn gate_at(self, first: usize) -> Gate {
        let to_word = lift(crate::wide::pow2::<B>(E4M3_FRAC as i32));
        Gate::new()
            .term(E::one(), &[(first + 2, 1)])
            .term(-to_word, &[(first, 1), (first + 1, 1)])
    }
}

fn refuse(why: &str) -> Refused {
    Refused {
        site: V4Site::Input,
        why: format!("Nano SwiGLU products: {why}"),
    }
}

pub fn products(layout: &LayerBwdLayout) -> Result<[Product; 2], Refused> {
    let make = |branch: Branch| {
        let (activation, norm, site) = branch.sources();
        let group = layout
            .norms
            .iter()
            .find(|group| group.site == norm)
            .ok_or_else(|| refuse("normalized gradient is missing"))?;
        let [leg] = group.legs.as_slice() else {
            return Err(refuse("normalized gradient must have one leg"));
        };
        let quotient = leg
            .cols
            .iter()
            .find_map(|&(key, atom)| (key == NCol::Q).then_some(atom))
            .ok_or_else(|| refuse("normalized integer is missing"))?;
        let cast = layout
            .casts
            .iter()
            .find(|cast| cast.site == site)
            .ok_or_else(|| refuse("gradient cast is missing"))?;
        let result = cast.w;
        if cast.shape.rbits != TOKEN_LOG
            || cast.shape.n_c + cast.shape.bk != FEATURE_LOG
            || [quotient, result]
                .iter()
                .any(|atom| atom.oracle != ORACLE_LAYER_MAIN || atom.log_size != WORD_LOG)
        {
            return Err(refuse("incorrect token/feature geometry"));
        }
        Ok(Product {
            branch,
            activation,
            quotient,
            result,
        })
    };
    Ok([make(Branch::Gate)?, make(Branch::Up)?])
}

/// The committed gate cast's byte codes in the B.2 layer opening.
pub fn forward_code(st: &LayerStmt) -> Result<AtomSpec, Refused> {
    let gate =
        cast_index(st, cast_kind::GATE, 0).ok_or_else(|| refuse("missing forward gate cast"))?;
    let n = WORD_LOG as usize;
    let column_index = st
        .code_stack(n)
        .iter()
        .position(|&i| i == gate)
        .ok_or_else(|| refuse("incorrect forward gate cast shape"))?;
    let (map, _, _) = c2p_main(st);
    let slot = map
        .main
        .find(CommitId::Code(n), column_index)
        .filter(|slot| slot.log_size == WORD_LOG)
        .ok_or_else(|| refuse("missing forward gate-code commitment"))?;
    Ok(column(slot.offset))
}

/// Both exact backward products under the same authenticated lookup columns.
pub fn statement(layout: &LayerBwdLayout) -> Result<ZcStatement, Refused> {
    let products = products(layout)?;
    let atoms = products
        .iter()
        .flat_map(|p| [p.activation, p.quotient, p.result])
        .collect();
    let gates = products
        .into_iter()
        .enumerate()
        .map(|(i, p)| p.gate_at(3 * i))
        .collect();
    let mask_base = MULTIPLICITIES.offset + (1 << MULTIPLICITIES.log_size);
    let st = ZcStatement::with_atoms(
        ORACLE_LAYER_MAIN,
        mask_base,
        WORD_LOG as usize,
        atoms,
        gates,
        MaskPlan::Last,
    )
    .map_err(|_| refuse("invalid product zero-check geometry"))?
    .kc2();
    if st.layout.homes.last().is_none_or(|&end| end + 4 > BANK_END) {
        return Err(refuse("product masks exceed the reserved bank"));
    }
    Ok(st)
}

pub fn verify_products(
    chain: &mut Blake3Chain,
    layout: &LayerBwdLayout,
    proof: &ZcProof,
) -> Result<Vec<LinClaim<E>>, Refused> {
    let result = verify_deg5_zc(chain, &statement(layout)?, proof)?;
    let mut claims = vec![result.sigma_claim];
    claims.extend(result.atom_claims);
    Ok(claims)
}

pub struct CodeJoin {
    pub forward: LinClaim<E>,
    pub backward: LinClaim<E>,
}

/// One equality between the independently committed B.2 and B.3 code grids.
/// The masked value is computed only after the step, BR14 and B.3 roots are
/// fixed. Both openings require the reserved pad at index CODE_HOME.
pub fn code_join(
    step: &[u8; 32],
    br14: &[u8; 32],
    roots: &[[u8; 32]; 3],
    forward: AtomSpec,
    layout: &LayerBwdLayout,
    value: impl FnOnce(&[E], E) -> Result<E, Refused>,
) -> Result<CodeJoin, Refused> {
    if forward.oracle != ORACLE_LAYER_MAIN
        || forward.log_size != WORD_LOG
        || forward.offset % WORDS != 0
        || forward.offset >= LAYER_FWD_DATA_NANO
    {
        return Err(refuse("wrong geometry for forward gate-code column"));
    }
    let mut fs = Blake3Chain::new(b"tv/b3/swiglu-code/v1", MODE_H1K3E, FIELD_GF3, step);
    fs.absorb(Tag::new(b"swiglu/br14"), br14);
    for root in roots {
        fs.absorb(Tag::new(b"swiglu/root"), root);
    }
    fs.absorb(Tag::new(b"swiglu/layer"), &layout.map.layer.to_le_bytes());
    fs.absorb(
        Tag::new(b"swiglu/forward-code"),
        &forward.offset.to_le_bytes(),
    );
    let point: Vec<E> = challenges(&mut fs, Tag::new(b"swiglu/code-point"), WORD_LOG as usize);
    let mask = E::challenge(&mut fs, Tag::new(b"swiglu/code-mask"));
    if mask.is_zero() {
        return Err(refuse("degenerate masking challenge"));
    }
    let value = value(&point, mask)?;
    let claim = |col: AtomSpec, home| -> Result<LinClaim<E>, Refused> {
        Ok(LinClaim {
            terms: vec![
                LinTerm {
                    oracle: col.oracle,
                    offset: col.offset,
                    log_size: col.log_size,
                    point: point.clone(),
                    coef: E::one(),
                },
                home_term(col.oracle, home, mask)?,
            ],
            value,
        }
        .canonical())
    };
    Ok(CodeJoin {
        forward: claim(forward, b3_forward_operands::b2_home(CODE_HOME))?,
        backward: claim(GATE_CODE, b3_forward_operands::b3_home(layout, CODE_HOME)?)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::field::embed_i128;
    use crate::fasr_next::msc::{OpeningKind, check_forms_in, check_rows};
    use crate::tv::b3_gemm_ver::{CellRegions, home_value};
    use crate::tv::deg5_zc::eq_table;
    use crate::tv::m1_bwd_chain::layers_b3::layers_b3_layout_ops;

    #[test]
    fn swiglu_products_use_signed_fp8_on_the_same_token_feature_axes() {
        let layout = layers_b3_layout_ops(2, &[1; 1024], [13, 9]).unwrap();
        for (product, branch) in products(&layout).unwrap().into_iter().zip(BRANCHES) {
            assert_eq!(product.branch, branch);
            let gate = product.gate();
            assert_eq!(gate.degree(), 2);
            let raw_values = branch.table();
            for code in [0x00, 0x01, 0x20, 0x7e, 0x80, 0x81, 0xa0, 0xfe] {
                let rank = crate::fasr_next::silu::rank_of_code(code);
                let x = crate::resident::mlp::sound::fp8_of_rank(rank).dequantize();
                let target = match branch {
                    Branch::Gate => crate::stark::train::ext::silu_prime_ref(x),
                    Branch::Up => crate::stark::mlp::base::silu_ref(x),
                };
                let word = Fp8::quantize_on(Fp8Grid::Ocp448, target).dequantize() * 512.0;
                assert_eq!(word, word.trunc());
                for q in [-891i128, 0, 273] {
                    let expected = embed_i128(q * word as i128);
                    assert!(
                        gate.eval(&[lift(raw_values[code]), lift(embed_i128(q)), lift(expected)])
                            .is_zero()
                    );
                }
            }
        }
    }

    #[test]
    fn the_joint_lookup_has_one_tuple_and_one_count_per_gate_code() {
        let (lookup, table) = table_lookup();
        lookup.check().unwrap();
        table.check().unwrap();
        assert_eq!(lookup.tag, table.tag);
        assert_eq!(lookup.parts.len(), 3);
        assert_eq!(table.mult, MULTIPLICITIES);
        let silu = Branch::Up.table();
        let prime = Branch::Gate.table();
        for code in 0..256 {
            assert_eq!(
                table.row(code),
                vec![code as u64, canon(silu[code]), canon(prime[code])]
            );
        }
        let codes = (0..WORDS).map(|j| (j % 8) as u8).collect::<Vec<_>>();
        let counts = multiplicities(&codes).unwrap();
        assert!(counts[..8].iter().all(|&count| count == WORDS / 8));
        assert!(counts[8..].iter().all(|&count| count == 0));
        assert_eq!(counts.iter().sum::<u64>(), WORDS);
    }

    #[test]
    fn masked_product_proof_opens_both_honest_adjoint_legs() {
        use crate::tv::deg5_zc::prover::{ZcMasks, prove_deg5_zc};
        let layout = layers_b3_layout_ops(0, &[1; 1024], [13, 9]).unwrap();
        let layer_statement = statement(&layout).unwrap();
        let st = ZcStatement::packed(
            ORACLE_LAYER_MAIN,
            2,
            6,
            layer_statement.gates,
            MaskPlan::Last,
        )
        .unwrap();
        let mut cols = Vec::new();
        for branch in BRANCHES {
            let values = branch.table();
            let raw = [0x20, 0xa1, 0x31, 0xbf].map(|code| values[code]);
            let q = [-117, 302, -31, 255].map(embed_i128);
            let result = std::array::from_fn::<_, 4, _>(|i| B::from(512u64) * raw[i] * q[i]);
            cols.extend([raw.to_vec(), q.to_vec(), result.to_vec()]);
        }
        let mut random = 47u64;
        let masks = ZcMasks::from_fn(&st.resolve().unwrap(), st.nf, || {
            random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
            B::from(random)
        })
        .unwrap();
        let mut verifier =
            Blake3Chain::new(b"swiglu/product-fixture", MODE_H1K3E, FIELD_GF3, &[7; 32]);
        let mut prover = verifier.clone();
        let proof = prove_deg5_zc(&mut prover, &st, &cols, &masks).unwrap();
        let result = verify_deg5_zc(&mut verifier, &st, &proof).unwrap();
        assert_eq!(prover.digest(), verifier.digest());
        let mut regions = CellRegions(
            st.layout
                .cols
                .iter()
                .zip(cols)
                .map(|(&at, row)| (ORACLE_LAYER_MAIN, at, row))
                .collect(),
        );
        regions.0.extend(
            st.layout
                .blocks
                .iter()
                .zip(masks.blocks)
                .map(|(&at, row)| (ORACLE_LAYER_MAIN, at, row)),
        );
        regions.0.extend(
            st.layout
                .homes
                .iter()
                .zip(masks.homes)
                .map(|(&at, row)| (ORACLE_LAYER_MAIN, at, row.to_vec())),
        );
        let mut claims = vec![result.sigma_claim];
        claims.extend(result.atom_claims);
        claims.sort_by_cached_key(LinClaim::encode);
        assert!(check_forms_in(OpeningKind::Layer, &claims).is_some());
        assert!(check_rows(&regions, &claims).is_some());
    }

    #[test]
    fn the_product_and_tuple_fit_the_composed_opening_layout() {
        use crate::tv::b3_dgrad::DgradLayer;
        use crate::tv::m1_bwd_chain::layers_b3::{LayerTrees, layers_b3_stacks_for_reads_ex};
        for layer in 0..8 {
            let layout = layers_b3_layout_ops(layer, &[1; 1024], [13, 9]).unwrap();
            let dgrad = DgradLayer::new(&layout, &[9; 7]).unwrap();
            let stacks = layers_b3_stacks_for_reads_ex(&layout, &dgrad.slots, true).unwrap();
            let st = statement(&layout).unwrap();
            assert_eq!(st.resolve().unwrap().degs.len(), WORD_LOG as usize);
            let (lookup_total, table_total) = stacks.iter().fold((0, 0), |(l, t), stack| {
                if let LayerTrees::LogUp { lookups, tables } = &stack.trees {
                    (
                        l + lookups.iter().filter(|p| p.tag == TABLE_TAG).count(),
                        t + tables.iter().filter(|p| p.tag == TABLE_TAG).count(),
                    )
                } else {
                    (l, t)
                }
            });
            assert_eq!((lookup_total, table_total), (1, 1));
        }
    }

    #[test]
    fn gate_code_join_keeps_identical_code_order_on_both_commitments() {
        let layout = layers_b3_layout_ops(7, &[1; 1024], [13, 9]).unwrap();
        let words = (0..WORDS)
            .map(|j| B::from((j * 73 + (j >> FEATURE_LOG) * 31) % 254))
            .collect::<Vec<_>>();
        let pad = [19u64, 2, 17, 103].map(B::from);
        let source = column(1 << 25);
        let joined = code_join(
            &[1; 32],
            &[2; 32],
            &[[3; 32]; 3],
            source,
            &layout,
            |point, mask| {
                Ok(words
                    .iter()
                    .zip(eq_table(point))
                    .map(|(&w, q)| lift(w) * q)
                    .sum::<E>()
                    + mask * home_value(&pad))
            },
        )
        .unwrap();
        for (col, home, claim) in [
            (
                source,
                b3_forward_operands::b2_home(CODE_HOME),
                joined.forward,
            ),
            (
                GATE_CODE,
                b3_forward_operands::b3_home(&layout, CODE_HOME).unwrap(),
                joined.backward,
            ),
        ] {
            let data = CellRegions(vec![
                (col.oracle, col.offset, words.clone()),
                (col.oracle, home, pad.to_vec()),
            ]);
            assert!(check_forms_in(OpeningKind::Layer, std::slice::from_ref(&claim)).is_some());
            assert!(check_rows(&data, &[claim]).is_some());
        }
    }
}
