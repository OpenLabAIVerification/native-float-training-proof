//! Masked proof that the first residual's BF16 fraction is the maximum over
//! the authenticated embedding gather, at the verified tied weight scale.

use ark_ff::{Field, One, Zero};
use std::collections::BTreeMap;

use crate::fasr_next::c2p_verify::v4::{PeOpts, boundary_slot_table_opts};
use crate::fasr_next::c2p_verify::verify::{
    FIELD_GF3, MODE_H1K3E, SETTLED, verify_head_bwd_opening,
};
use crate::fasr_next::field::{B, ChallengeField, canon};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, challenges};
use crate::fasr_next::ft::masked::{
    FTM_GROUP_CELLS, FTM_LEVEL_CELLS, FTM_RC_UNIT_CELLS, FTM_ROUND_FRAME, FtmGeom,
};
use crate::fasr_next::ft_stack::masked::{FtmStackOut, FtmStackProof, ftm_c_sum_terms, ftm_frames};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::fasr_next::nonneg_div::leaf::{
    Affine, Lookup, LuChal, Rd, TableSpec, encode_zc, put_e, read_zc,
};
use crate::goldilocks::{Ext as E, lift};
use crate::skel::v4v::{Refused, V4Site, bwd::home_term};
use crate::tv::deg5_zc::{AtomSpec, Gate, MaskPlan, ZcOut, ZcProof, ZcStatement, verify_deg5_zc};
use crate::tv::f8_contract::ORACLE_BR14;
use crate::tv::head_bwd_oracle::{HEAD_DATA_CEIL, ORACLE_HEAD_BWD, ORACLE_HEAD_MASK};
use crate::tv::m1_bwd_chain::head_b3::{HeadStack, get_stack, head_b3_c2p, head_b3_gf, put_stack};
use crate::wipe::SecretVec;

const MAGIC: &[u8; 8] = b"TVX0FR01";
const NAME: &str = "Nano X0 BF16 fraction";
const TABLE_TAG: u64 = u64::from_le_bytes(*b"x0frac01");
pub const MAX_PROOF_BYTES: usize = 8 << 20;
pub const INPUT_LOG: usize = 16;
const TABLE_LOG: usize = 8;
const TABLE_ROWS: usize = 1 << TABLE_LOG;
const MIN_NORMAL: i32 = -126;
const BF16_SUBNORMAL_FRAC: u32 = 133;
const EMBEDDING_FRAC_MAX: u32 = 9 + 126;
pub const SOURCE_HOME: u64 = crate::tv::b3_dlogits_a17::exact::GNF_A17_END;
pub const JOIN_HOME: u64 = (1 << INPUT_LOG) + (1 << TABLE_LOG);
const COUNT: u64 = JOIN_HOME + 4;
const INVERSE: u64 = COUNT + 1;
const _: () =
    assert!(SOURCE_HOME + 4 <= crate::tv::b3_interlayer_handoff::INTERLAYER_BASE - (1 << 16));

pub struct Context {
    pub step: [u8; 32],
    pub br14: [u8; 32],
    pub frac: u32,
    pub embedding_frac: u32,
}

/// Existing token-major embedding gather, with channel on the low eight bits.
pub fn source() -> Result<AtomSpec, Refused> {
    let slot = boundary_slot_table_opts(256, 8, PeOpts::M1_BWD_CHAIN)
        .and_then(|slots| slots.into_iter().find(|slot| slot.name == "x0"))
        .filter(|slot| slot.log_size == INPUT_LOG as u32)
        .ok_or_else(|| Refused {
            site: V4Site::Shape,
            why: "no Nano X0 boundary slot".into(),
        })?;
    Ok(AtomSpec::column(ORACLE_BR14, slot.offset, INPUT_LOG))
}

/// BF16's per-value **format** fraction, including its significand bits.
/// The input magnitude is an integer in units of `2^-embedding_frac`.
fn exact_bf16_frac(magnitude: u64, embedding_frac: u32) -> Option<u32> {
    if magnitude == 0 {
        return Some(0);
    }
    let exponent = magnitude.ilog2() as i32 - embedding_frac as i32;
    if exponent >= MIN_NORMAL {
        // An E4M3 normal carries at most four significand bits.
        return Some((7 - exponent).max(0) as u32);
    }
    let shift = embedding_frac.saturating_sub(BF16_SUBNORMAL_FRAC);
    (magnitude.trailing_zeros() >= shift).then_some(BF16_SUBNORMAL_FRAC)
}

/// A code with the reserved OCP NaN payload has no row. Signed zero is a
/// single field value, and dummy tuples carry a nonzero namespace.
fn entries(frac: u32, embedding_frac: u32) -> Vec<(u64, u32)> {
    let scale = crate::wide::pow2::<B>(-(embedding_frac as i32));
    let mut entries = Vec::with_capacity(TABLE_ROWS);
    for code in 0u8..=255 {
        if matches!(code, 0x7f | 0x80 | 0xff) {
            continue;
        }
        let exponent = (code >> 3) & 15;
        let mantissa = u64::from(code & 7);
        let magnitude = if exponent == 0 {
            mantissa
        } else {
            (8 + mantissa) << (exponent - 1)
        };
        let Some(f) = exact_bf16_frac(magnitude, embedding_frac).filter(|&f| f <= frac) else {
            continue;
        };
        let value = B::from(magnitude) * scale;
        entries.push((canon(if code & 128 == 0 { value } else { -value }), f));
    }
    entries.sort_by_key(|&(value, f)| (f != frac, value));
    entries
}

pub struct Scope {
    pub source: AtomSpec,
    pub mirror: AtomSpec,
    pub multiplicities: AtomSpec,
    pub stacks: Vec<HeadStack>,
    pub attainment: Option<ZcStatement>,
    pub cells_end: u64,
    entries: BTreeMap<u64, usize>,
    at_max: usize,
    source_home: u64,
}

impl Scope {
    pub fn nano(frac: u32, embedding_frac: u32) -> Result<Self, String> {
        Self::new(
            frac,
            embedding_frac,
            source().map_err(|r| r.why)?,
            SOURCE_HOME,
        )
    }

    fn new(
        frac: u32,
        embedding_frac: u32,
        source: AtomSpec,
        source_home: u64,
    ) -> Result<Self, String> {
        if frac > BF16_SUBNORMAL_FRAC || embedding_frac > EMBEDDING_FRAC_MAX {
            return Err("X0 fractions outside the A11/BF16 domains".into());
        }
        let input_log = source.log_size as usize;
        let oracle = ORACLE_HEAD_BWD;
        let mirror = AtomSpec::column(oracle, 0, input_log);
        let multiplicities = AtomSpec::column(oracle, 1 << INPUT_LOG, TABLE_LOG);
        let entries = entries(frac, embedding_frac);
        let at_max = entries.iter().take_while(|(_, f)| *f == frac).count();
        if frac != 0 && at_max == 0 {
            return Err("X0 fraction is unattainable on the verified embedding grid".into());
        }
        let mut rows = entries
            .iter()
            .map(|&(value, _)| vec![0, i128::from(value)])
            .collect::<Vec<_>>();
        rows.extend((rows.len()..TABLE_ROWS).map(|i| vec![1, i as i128]));
        let table = TableSpec::tuple(NAME, TABLE_TAG, 2, rows, multiplicities);
        table.check()?;
        let lookup = Lookup::tuple(
            NAME,
            input_log,
            TABLE_TAG,
            vec![Affine::konst(E::zero()), Affine::atom(mirror)],
        );
        lookup.check()?;
        let attainment = (frac != 0)
            .then(|| {
                ZcStatement::with_atoms(
                    oracle,
                    INVERSE + 1,
                    2,
                    vec![
                        AtomSpec::scalar(oracle, COUNT),
                        AtomSpec::scalar(oracle, INVERSE),
                    ],
                    vec![
                        Gate::new()
                            .term(E::one(), &[(0, 1), (1, 1)])
                            .term(-E::one(), &[]),
                    ],
                    MaskPlan::Last,
                )
                .map(ZcStatement::kc2)
            })
            .transpose()?;
        let mut at = attainment.as_ref().map_or(INVERSE + 1, |st| {
            st.layout
                .homes
                .last()
                .copied()
                .expect("attainment has two scalar atoms")
                + 4
        });
        let stacks = [
            (TABLE_LOG, vec![], vec![table]),
            (input_log, vec![lookup], vec![]),
        ]
        .into_iter()
        .map(|(depth, lookups, tables)| {
            let k = 1;
            let levels = 2 + depth as u64;
            let frames = ftm_frames(k, depth);
            let rb = at.next_multiple_of(FTM_ROUND_FRAME);
            let rf = rb + FTM_ROUND_FRAME * frames;
            let rc = (rf + FTM_LEVEL_CELLS * levels).next_multiple_of(FTM_GROUP_CELLS);
            let geom = FtmGeom::single(oracle, rb, rf, rc);
            geom.check(frames, (0, levels), Some(k))
                .map_err(|r| r.why)?;
            at = rc + FTM_RC_UNIT_CELLS * (1 << k) + 2 * FTM_GROUP_CELLS;
            Ok::<_, String>(HeadStack {
                depth,
                lookups,
                tables,
                geom,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
        if at > HEAD_DATA_CEIL {
            return Err("X0 proof does not fit the auxiliary commitment".into());
        }
        let entries = entries
            .into_iter()
            .enumerate()
            .map(|(i, (value, _))| (value, i))
            .collect();
        Ok(Self {
            source,
            mirror,
            multiplicities,
            stacks,
            attainment,
            cells_end: at,
            entries,
            at_max,
            source_home,
        })
    }

    pub fn chain(&self, ctx: &Context, roots: &[[u8; 32]; 2]) -> Blake3Chain {
        let mut ch = Blake3Chain::new(b"tv/x0-fraction/v1", MODE_H1K3E, FIELD_GF3, &ctx.step);
        ch.absorb(Tag::new(b"x0/BR14"), &ctx.br14);
        ch.absorb(Tag::new(b"x0/frac"), &ctx.frac.to_le_bytes());
        ch.absorb(
            Tag::new(b"x0/embedding-frac"),
            &ctx.embedding_frac.to_le_bytes(),
        );
        for root in roots {
            ch.absorb(Tag::new(b"x0/aux-root"), root);
        }
        ch
    }

    pub fn join_point(&self, ch: &mut Blake3Chain) -> (Vec<E>, E) {
        let point = challenges(
            ch,
            Tag::new(b"x0/join-point"),
            self.source.log_size as usize,
        );
        let lambda = E::challenge(ch, Tag::new(b"x0/join-mask"));
        (point, lambda)
    }

    pub fn source_join(&self, ch: &mut Blake3Chain, value: E) -> Result<[LinClaim<E>; 2], String> {
        let (point, lambda) = self.join_point(ch);
        if lambda.is_zero() {
            return Err("degenerate X0 join mask".into());
        }
        let mut bytes = Vec::new();
        put_e(&mut bytes, &value);
        ch.absorb(Tag::new(b"x0/join-value"), &bytes);
        let claim = |atom: AtomSpec, home| -> Result<LinClaim<E>, String> {
            Ok(LinClaim {
                terms: vec![
                    LinTerm {
                        oracle: atom.oracle,
                        offset: atom.offset,
                        log_size: atom.log_size,
                        point: point.clone(),
                        coef: E::one(),
                    },
                    home_term(atom.oracle, home, lambda).map_err(|r| r.why)?,
                ],
                value,
            }
            .canonical())
        };
        Ok([
            claim(self.source, self.source_home)?,
            claim(self.mirror, JOIN_HOME)?,
        ])
    }

    /// Upload only private data columns. The caller installs independently
    /// drawn masks before committing and scrubs the device workspace.
    pub fn write_witness(
        &self,
        words: &[B],
        mut write: impl FnMut(u64, &[B]) -> Result<(), String>,
    ) -> Result<(), String> {
        if words.len() != 1 << self.source.log_size {
            return Err("wrong X0 gather length".into());
        }
        let mut counts = SecretVec::new(vec![B::zero(); TABLE_ROWS]);
        for &word in words {
            let row = self
                .entries
                .get(&canon(word))
                .ok_or("X0 outside the admitted BF16 embedding grid")?;
            counts[*row] += B::one();
        }
        write(self.mirror.offset, words)?;
        write(self.multiplicities.offset, &counts)?;
        if self.attainment.is_some() {
            let count = counts[..self.at_max].iter().copied().sum::<B>();
            let inverse = count
                .inverse()
                .ok_or("declared X0 fraction was not attained")?;
            write(COUNT, &[count, inverse])?;
        }
        Ok(())
    }

    /// Counts in the at-max prefix are hidden. This public-zero identity
    /// equates their sum to the scalar checked by the inverse gate.
    fn attainment_sum(&self) -> LinClaim<E> {
        let mut n = self.at_max;
        let mut at = self.multiplicities.offset;
        let mut terms = vec![LinTerm {
            oracle: ORACLE_HEAD_BWD,
            offset: COUNT,
            log_size: 0,
            point: vec![],
            coef: -E::one(),
        }];
        let half = lift(B::from(2u64).inverse().expect("two is invertible"));
        while n != 0 {
            let log = n.ilog2();
            let width = 1 << log;
            terms.push(LinTerm {
                oracle: ORACLE_HEAD_BWD,
                offset: at,
                log_size: log,
                point: vec![half; log as usize],
                coef: E::from(width as u64),
            });
            n -= width;
            at += width as u64;
        }
        LinClaim {
            terms,
            value: E::zero(),
        }
        .canonical()
    }

    pub fn closing_claims(
        &self,
        aux_join: LinClaim<E>,
        attainment: Option<&ZcOut>,
        ft: &[FtmStackOut],
    ) -> Result<Vec<LinClaim<E>>, String> {
        if ft.len() != self.stacks.len()
            || ft.iter().map(|st| st.blinded_sum).sum::<E>() != E::zero()
        {
            return Err("X0 lookup fraction balance".into());
        }
        if self.attainment.is_some() != attainment.is_some() {
            return Err("wrong X0 attainment proof inventory".into());
        }
        let mut claims = vec![aux_join];
        if let Some(out) = attainment {
            claims.push(out.sigma_claim.clone());
            claims.extend(out.atom_claims.iter().cloned());
            claims.push(self.attainment_sum());
        }
        claims.extend(ft.iter().flat_map(|st| st.claims.iter().cloned()));
        claims.push(
            LinClaim {
                terms: self
                    .stacks
                    .iter()
                    .flat_map(|st| ftm_c_sum_terms(&st.geom, st.n_trees()))
                    .collect(),
                value: E::zero(),
            }
            .canonical(),
        );
        Ok(claims)
    }
}

pub fn lookup_challenges(ch: &mut Blake3Chain) -> Result<LuChal, String> {
    let lu = LuChal::squeeze(ch);
    if lu.gamma.is_zero() || lu.mu.is_zero() || lu.beta.is_zero() || lu.beta.is_one() {
        return Err("degenerate X0 lookup challenges".into());
    }
    Ok(lu)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Proof {
    pub roots: [[u8; 32]; 2],
    pub source_value: E,
    pub stacks: Vec<FtmStackProof>,
    pub attainment: Option<ZcProof>,
    pub opening: Vec<u8>,
}

impl Proof {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        if self.stacks.len() != 2 || self.opening.is_empty() || self.opening.len() > MAX_PROOF_BYTES
        {
            return Err("X0 proof framing".into());
        }
        let mut out = MAGIC.to_vec();
        for root in &self.roots {
            out.extend_from_slice(root);
        }
        put_e(&mut out, &self.source_value);
        out.extend_from_slice(&u32::from(self.attainment.is_some()).to_le_bytes());
        if let Some(proof) = &self.attainment {
            out.extend(encode_zc(proof));
        }
        for proof in &self.stacks {
            put_stack(&mut out, proof);
        }
        out.extend_from_slice(&(self.opening.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.opening);
        if out.len() > MAX_PROOF_BYTES {
            return Err("X0 proof exceeds its format bound".into());
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() > MAX_PROOF_BYTES {
            return None;
        }
        let mut r = Rd::new(bytes);
        if r.take(MAGIC.len())? != MAGIC {
            return None;
        }
        let roots = [r.take(32)?.try_into().ok()?, r.take(32)?.try_into().ok()?];
        let source_value = r.e()?;
        let attainment = match r.u32()? {
            0 => None,
            1 => Some(read_zc(&mut r)?),
            _ => return None,
        };
        let stacks = vec![get_stack(&mut r)?, get_stack(&mut r)?];
        let len = r.u32()? as usize;
        if len == 0 {
            return None;
        }
        let opening = r.take(len)?.to_vec();
        r.done().then_some(Self {
            roots,
            source_value,
            stacks,
            attainment,
            opening,
        })
    }
}

/// Check the auxiliary proof and return its mandatory BR14 closure. The
/// caller checks that closure in the composed step's existing O_end opening.
pub fn verify(ctx: &Context, bytes: &[u8]) -> Result<LinClaim<E>, Refused> {
    let proof = Proof::decode(bytes).ok_or_else(|| refuse("malformed proof".into()))?;
    let scope = Scope::nano(ctx.frac, ctx.embedding_frac).map_err(refuse)?;
    let (mut ch, source, claims) = verify_claims(&scope, ctx, &proof)?;
    let claims = claims
        .iter()
        .map(head_b3_gf)
        .collect::<Result<Vec<_>, _>>()?;
    let (statement, commitments) = head_b3_c2p(&proof.roots);
    let pins = [
        (ORACLE_HEAD_BWD, proof.roots[0]),
        (ORACLE_HEAD_MASK, proof.roots[1]),
    ];
    verify_head_bwd_opening(
        &mut ch,
        &statement,
        &SETTLED,
        &commitments,
        &[vec![], vec![]],
        &claims,
        &pins,
        &proof.opening,
    )
    .map_err(|r| refuse(format!("auxiliary opening: {r:?}")))?;
    Ok(source)
}

fn refuse(why: String) -> Refused {
    Refused {
        site: V4Site::Input,
        why: format!("{NAME}: {why}"),
    }
}

type VerifiedClaims = (Blake3Chain, LinClaim<E>, Vec<LinClaim<E>>);

fn verify_claims(scope: &Scope, ctx: &Context, proof: &Proof) -> Result<VerifiedClaims, Refused> {
    let mut ch = scope.chain(ctx, &proof.roots);
    let [source, aux] = scope
        .source_join(&mut ch, proof.source_value)
        .map_err(refuse)?;
    let attainment = match (&scope.attainment, &proof.attainment) {
        (Some(statement), Some(proof)) => Some(verify_deg5_zc(&mut ch, statement, proof)?),
        (None, None) => None,
        _ => return Err(refuse("wrong attainment proof inventory".into())),
    };
    let lu = lookup_challenges(&mut ch).map_err(refuse)?;
    let ft = scope
        .stacks
        .iter()
        .zip(&proof.stacks)
        .map(|(s, p)| crate::tv::b3_ce_numerators::scope::check_stack(&mut ch, s, p, &lu))
        .collect::<Result<Vec<_>, _>>()
        .map_err(refuse)?;
    let claims = scope
        .closing_claims(aux, attainment.as_ref(), &ft)
        .map_err(refuse)?;
    Ok((ch, source, claims))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::c2p_verify::gf::{E as Gf, F};
    use crate::fasr_next::c2p_verify::prover::{
        self as c2, Cheat, ClaimIn, CommitIn, LinTermIn, Order,
    };
    use crate::fasr_next::c2p_verify::verify::{
        END_LAYER_FIELD, HEAD_LAYER_FIELD, Params, Regime, Shape, Statement, verify_end_ext_kat,
        verify_head_bwd_opening_kat,
    };
    use crate::fasr_next::ft_stack::masked_tests::SingleTreeFixture;
    use crate::fasr_next::msc::{CellSource, check_rows, eval_term};
    use crate::tv::b3_gemm_ver::CellRegions;
    use crate::tv::deg5_zc::prover::{ZcMasks, prove_deg5_zc};

    const PARAMS: Params = Params {
        rate0: 1,
        rate_tail: 2,
        fold: 4,
        final_log: 8,
        sec_bits: 16,
        ood: 0,
    };

    #[test]
    fn production_layout_uses_the_existing_nano_x0_slot() {
        let scope = Scope::nano(22, 15).unwrap();
        assert_eq!(scope.source, source().unwrap());
        assert_eq!(scope.source.log_size, INPUT_LOG as u32);
        assert_eq!(
            scope.stacks.iter().map(|s| s.depth).collect::<Vec<_>>(),
            [8, 16]
        );
        assert_eq!(scope.at_max, 2);
        assert!(scope.attainment.is_some());
        assert!(Scope::nano(0, 15).unwrap().attainment.is_none());
        assert!(Scope::nano(24, 15).is_err());
    }

    #[test]
    fn bf16_table_respects_normal_and_exact_subnormal_words() {
        assert_eq!(exact_bf16_frac(0, 135), Some(0));
        assert_eq!(exact_bf16_frac(1, 135), None);
        assert_eq!(exact_bf16_frac(4, 135), Some(133));
        assert_eq!(exact_bf16_frac(128, 133), Some(133));
        assert_eq!(exact_bf16_frac(256, 133), Some(132));
        let entries = entries(133, 0);
        assert_eq!(
            entries.len(),
            253,
            "finite E4M3 field values, with the zeros deduplicated"
        );
        let unique = entries
            .iter()
            .map(|(x, _)| x)
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(unique.len(), entries.len());
    }

    #[test]
    fn table_matches_the_embedding_bf16_conversion_for_every_scale_and_code() {
        use crate::{bf16::Bf16, dyadic::Dyadic, fp8::Fp8, scale::quantized_frac};

        for g in 0..=EMBEDDING_FRAC_MAX {
            let mut expected = BTreeMap::new();
            for code in 0u8..=255 {
                if code & 0x7f == 0x7f {
                    continue;
                }
                let word = Fp8 {
                    sign: code & 128 != 0,
                    exp: (code >> 3) & 15,
                    mantissa: code & 7,
                };
                let value = (word.dequantize() * 2f64.powi(9 - g as i32)) as f32;
                let bits = value.to_bits();
                if bits & 0xffff == 0 {
                    let bf16 = Bf16::from_bits(bits >> 16);
                    expected.insert(canon(bf16.to_field::<B>()), quantized_frac(&[bf16]).get());
                }
            }
            let actual = entries(BF16_SUBNORMAL_FRAC, g)
                .into_iter()
                .collect::<BTreeMap<_, _>>();
            assert_eq!(actual, expected, "embedding fraction {g}");
        }
    }

    fn root(input: &[CommitIn], seed: &[u8; 32]) -> Vec<[u8; 32]> {
        let terms = [vec![0, 1]
            .into_iter()
            .map(|offset| LinTermIn {
                x: 0,
                coef: Gf::ONE,
                slot: ClaimIn {
                    offset,
                    log_size: 0,
                    point: vec![],
                },
            })
            .collect()];
        let mut ch = Blake3Chain::new(b"x0/fixture-seed", MODE_H1K3E, FIELD_GF3, &[3; 32]);
        c2::prove_prefix(
            &mut ch,
            &PARAMS,
            input,
            &[vec![]],
            &terms,
            seed,
            &Cheat::None,
        )
        .cs
        .iter()
        .map(|c| c.root)
        .collect()
    }

    fn opening_input(
        cells: &CellRegions,
        oracle: u32,
        layer: u32,
        log_n: u32,
        log_m: u32,
    ) -> [CommitIn; 1] {
        let mut words = vec![F::ZERO; 1 << log_n];
        for (id, at, data) in &cells.0 {
            if *id == oracle {
                for (i, &word) in data.iter().enumerate() {
                    words[*at as usize + i] = F::from_canonical(canon(word)).unwrap();
                }
            }
        }
        [CommitIn {
            oracle,
            layer,
            log_n,
            log_m,
            mode: MODE_H1K3E,
            cells: words,
        }]
    }

    fn lookup_leaves(st: &HeadStack, cells: &CellRegions, lu: &LuChal) -> Vec<[E; 2]> {
        if let Some(lookup) = st.lookups.first() {
            return (0..(1 << st.depth))
                .map(|i| [E::one(), lu.den(lookup.tag, &lookup.row_at(cells, i))])
                .collect();
        }
        let table = &st.tables[0];
        (0..(1 << st.depth))
            .map(|i| {
                let parts = table.row(i).into_iter().map(E::from).collect::<Vec<_>>();
                let count = cells.cell(table.mult.oracle, table.mult.offset + i as u64);
                [-lift(count), lu.den(table.tag, &parts)]
            })
            .collect()
    }

    #[test]
    fn reduced_x0_lookup_attainment_and_both_masked_openings_verify() {
        let source = AtomSpec::column(ORACLE_BR14, 0, 4);
        let source_home = 1 << source.log_size;
        let scope = Scope::new(22, 15, source, source_home).unwrap();
        let scale = crate::wide::pow2::<B>(-15);
        let x0 = (0..16)
            .map(|i| B::from(i as u64 % 9) * scale)
            .collect::<Vec<_>>();
        let home = vec![B::from(13u64), B::from(37u64), B::from(51u64), B::zero()];
        let mut cells = CellRegions(vec![
            (ORACLE_BR14, source.offset, x0.clone()),
            (ORACLE_BR14, source_home, home.clone()),
            (ORACLE_HEAD_BWD, JOIN_HOME, home),
        ]);
        scope
            .write_witness(&x0, |at, data| {
                cells.0.push((ORACLE_HEAD_BWD, at, data.to_vec()));
                Ok(())
            })
            .unwrap();
        let att = scope.attainment.as_ref().unwrap();
        let mut seed = 19u64;
        let masks = ZcMasks::from_fn(&att.resolve().unwrap(), att.nf, || {
            seed = seed.wrapping_mul(0xd134_2543_de82_ef95).wrapping_add(1);
            B::from(seed)
        })
        .unwrap();
        for (&offset, values) in att
            .layout
            .blocks
            .iter()
            .zip(masks.blocks.iter().map(Vec::as_slice))
            .chain(
                att.layout
                    .homes
                    .iter()
                    .zip(masks.homes.iter().map(|group| &group[..])),
            )
        {
            cells.0.push((ORACLE_HEAD_BWD, offset, values.to_vec()));
        }
        let ft = scope
            .stacks
            .iter()
            .enumerate()
            .map(|(i, stack)| {
                let center = if i == 0 {
                    E::from(97u64)
                } else {
                    -E::from(97u64)
                };
                let ft =
                    SingleTreeFixture::new(stack.depth, stack.geom.clone(), 103 + i as u64, center);
                let (offset, words) = ft.cells();
                cells.0.push((ORACLE_HEAD_BWD, offset, words));
                ft
            })
            .collect::<Vec<_>>();
        let auxiliary = opening_input(&cells, ORACLE_HEAD_BWD, HEAD_LAYER_FIELD, 17, 4);
        let end = opening_input(&cells, ORACLE_BR14, END_LAYER_FIELD, 14, 1);
        let (aux_seed, end_seed) = ([73; 32], [81; 32]);
        let roots = root(&auxiliary, &aux_seed).try_into().unwrap();
        let ctx = Context {
            step: [23; 32],
            br14: root(&end, &end_seed)[0],
            frac: 22,
            embedding_frac: 15,
        };
        let mut ch = scope.chain(&ctx, &roots);
        let [_, aux_join] = scope.source_join(&mut ch.clone(), E::zero()).unwrap();
        let source_value = aux_join
            .terms
            .iter()
            .map(|term| eval_term(&cells, term).unwrap())
            .sum();
        scope.source_join(&mut ch, source_value).unwrap();
        let att_cols = att
            .layout
            .atom_specs(att.k)
            .iter()
            .map(|spec| vec![cells.cell(spec.oracle, spec.offset)])
            .collect::<Vec<_>>();
        let attainment = Some(prove_deg5_zc(&mut ch, att, &att_cols, &masks).unwrap());
        let lu = lookup_challenges(&mut ch).unwrap();
        let stacks = ft
            .into_iter()
            .zip(&scope.stacks)
            .map(|(fixture, stack)| fixture.prove(&lookup_leaves(stack, &cells, &lu), &mut ch))
            .collect();
        let mut wire = Proof {
            roots,
            source_value,
            stacks,
            attainment,
            opening: vec![],
        };
        let (checking, source, aux) = verify_claims(&scope, &ctx, &wire).unwrap();
        assert!(check_rows(&cells, &aux).is_some());
        assert!(check_rows(&cells, std::slice::from_ref(&source)).is_some());

        let produce_opening =
            |ch: &Blake3Chain, input: &[CommitIn], claims: &[LinClaim<E>], seed: &[u8; 32]| {
                let claims = claims
                    .iter()
                    .map(head_b3_gf)
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap();
                let terms = claims
                    .iter()
                    .map(|claim| {
                        claim
                            .terms
                            .iter()
                            .map(|term| LinTermIn {
                                x: 0,
                                coef: term.coef,
                                slot: ClaimIn {
                                    offset: term.offset,
                                    log_size: term.log_size,
                                    point: term.point.clone(),
                                },
                            })
                            .collect()
                    })
                    .collect::<Vec<_>>();
                let proof = c2::prove_end(
                    &mut ch.clone(),
                    &PARAMS,
                    input,
                    &[vec![]],
                    &terms,
                    seed,
                    Order::Whir,
                    Cheat::None,
                );
                let st = Statement {
                    field_id: FIELD_GF3,
                    regime: Regime::Unique,
                    params: PARAMS,
                    mode: MODE_H1K3E,
                    layer: input[0].layer,
                    shapes: proof
                        .cs
                        .iter()
                        .map(|c| Shape {
                            oracle: c.oracle,
                            log_n: c.log_n,
                            log_m: c.log_m,
                        })
                        .collect(),
                };
                (st, proof, claims)
            };
        let (st, aux_opening, claims) = produce_opening(&checking, &auxiliary, &aux, &aux_seed);
        wire.opening = aux_opening.proof;
        let encoded = wire.encode().unwrap();
        let wire = Proof::decode(&encoded).unwrap();
        assert!(Proof::decode(&encoded[..encoded.len() - 1]).is_none());
        let (mut checking, _, _) = verify_claims(&scope, &ctx, &wire).unwrap();
        verify_head_bwd_opening_kat(
            &mut checking,
            &st,
            &PARAMS,
            &aux_opening.cs,
            &aux_opening.claims,
            &claims,
            &[(ORACLE_HEAD_BWD, roots[0]), (ORACLE_HEAD_MASK, roots[1])],
            &wire.opening,
        )
        .unwrap();
        let mut checking = Blake3Chain::new(b"x0/fixture-end", MODE_H1K3E, FIELD_GF3, &ctx.step);
        let (st, source_opening, claims) = produce_opening(&checking, &end, &[source], &end_seed);
        verify_end_ext_kat(
            &mut checking,
            &st,
            &PARAMS,
            &source_opening.cs,
            &source_opening.claims,
            &claims,
            &[(ORACLE_BR14, ctx.br14)],
            &source_opening.proof,
        )
        .unwrap();
    }
}
