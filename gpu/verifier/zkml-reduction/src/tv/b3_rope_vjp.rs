//! Bind the Nano rotary-embedding adjoints to the declared public tables
//! and to the normalized Q/K gradients in the existing layer commitment.

use ark_ff::{One, Zero};

use crate::fasr_next::field::{B, ChallengeField, embed_i128};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag, challenges};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::goldilocks::{Ext as E, lift};
use crate::skel::v4v::{Refused, V4Site, bwd_layer::LAYER_FWD_DATA_NANO};
use crate::wide::{decompose_exact_dyadic_at, pow2};
use crate::wipe::SecretVec;

use super::b3_local_backward::cast_grid_claim;
use super::b3_softmax_vjp::B3_AUX_START;
use super::deg5_zc::{AtomSpec, Gate, MaskPlan, ZcProof, ZcStatement, eq_table, verify_deg5_zc};
use super::f8_contract::{N_Q_HEADS, ORACLE_LAYER_MAIN};
use super::layer_bwd_oracle::{CastSite, LayerBwdLayout, NCol, NormSite};

const TOKEN_LOG: u32 = 8;
const CHANNEL_LOG: u32 = 6;
const HEAD_LOG: u32 = N_Q_HEADS.ilog2();
const BLOCK_LOG: u32 = 1;
const ROPE_WORDS: usize = 1 << (TOKEN_LOG + CHANNEL_LOG);
const MASK_LOG: u32 = 11;
const ROPE_START: u64 = B3_AUX_START + (1 << 20);
const KEY_START: u64 = ROPE_START + (1 << 19);
const MAX_FRAC: u32 = 60;
const MAX_MANTISSA: i64 = 1 << 16;
const _: () = assert!(KEY_START + 4 * ROPE_WORDS as u64 + (1 << MASK_LOG) <= LAYER_FWD_DATA_NANO);

fn refuse(why: impl Into<String>) -> Refused {
    Refused {
        site: V4Site::Input,
        why: format!("Nano RoPE VJP: {}", why.into()),
    }
}

pub struct RopeTables {
    c: Vec<B>,
    s: Vec<B>,
    frac: u32,
}

impl RopeTables {
    /// The prover's signed integer decomposition of the declared tables.
    pub fn from_integers(cos: &[i64], sin: &[i64], frac: i32) -> Result<Self, Refused> {
        let frac = u32::try_from(frac)
            .ok()
            .filter(|&f| f <= MAX_FRAC)
            .ok_or_else(|| refuse("invalid declared grid fraction"))?;
        if cos.len() != ROPE_WORDS
            || sin.len() != ROPE_WORDS
            || cos
                .iter()
                .chain(sin)
                .any(|&v| !(-MAX_MANTISSA..=MAX_MANTISSA).contains(&v))
        {
            return Err(refuse("declared table length or mantissa width"));
        }
        let embed = |v: &[i64]| v.iter().map(|&n| embed_i128(i128::from(n))).collect();
        Ok(Self {
            c: embed(cos),
            s: embed(sin),
            frac,
        })
    }

    /// Independently recover the same least dyadic grid from the public
    /// SB13-checked COS/SIN tables. This follows the forward extractor's
    /// signed 16-bit-magnitude limit.
    pub fn from_statement(cos: &[E], sin: &[E]) -> Result<Self, Refused> {
        if cos.len() != ROPE_WORDS || sin.len() != ROPE_WORDS {
            return Err(refuse("public table length"));
        }
        let base = |v: &[E]| -> Result<Vec<B>, Refused> {
            v.iter()
                .map(|word| {
                    let coords = word.coords();
                    let [value, tail @ ..] = coords.as_slice() else {
                        return Err(refuse("missing public coefficient"));
                    };
                    if tail.iter().any(|x| !x.is_zero()) {
                        return Err(refuse("public coefficient is outside the base field"));
                    }
                    Ok(*value)
                })
                .collect()
        };
        let c = base(cos)?;
        let s = base(sin)?;
        let p2: Vec<B> = (0..=MAX_FRAC).map(|f| pow2::<B>(f as i32)).collect();
        let mantissa = |word, scale| {
            let (neg, m) = decompose_exact_dyadic_at::<B>(word, scale, 17)?;
            (m <= MAX_MANTISSA as u64).then(|| if neg { -(m as i64) } else { m as i64 })
        };
        let mut f = 0;
        for &word in c.iter().chain(&s) {
            while p2.get(f).and_then(|&scale| mantissa(word, scale)).is_none() {
                f += 1;
                if f == p2.len() {
                    return Err(refuse("no admissible public dyadic grid"));
                }
            }
        }
        let decode = |v: &[B]| {
            v.iter()
                .map(|&word| {
                    mantissa(word, p2[f]).ok_or_else(|| refuse("inconsistent public grid"))
                })
                .collect::<Result<Vec<_>, _>>()
        };
        Self::from_integers(&decode(&c)?, &decode(&s)?, f as i32)
    }
}

pub struct RopeVjp {
    pub statement: ZcStatement,
    /// Q uses four output heads and K sums the four contributions into
    /// one KV head before applying the adjoint.
    query: bool,
    q_source: AtomSpec,
    pub aux: [AtomSpec; 4],
    from: NormSite,
    to: CastSite,
}

impl RopeVjp {
    pub fn nano(layout: &LayerBwdLayout, query: bool) -> Result<Self, Refused> {
        let (from, to, start, head_log) = if query {
            (NormSite::N9, CastSite::L16, ROPE_START, HEAD_LOG)
        } else {
            (NormSite::N10, CastSite::L18, KEY_START, 0)
        };
        let norm = layout
            .norms
            .iter()
            .find(|n| n.site == from)
            .ok_or_else(|| refuse("missing producer"))?;
        if norm.legs.len() != 1 || norm.shape.nb != BLOCK_LOG {
            return Err(refuse("producer stacking"));
        }
        let q_source = norm.legs[0]
            .cols
            .iter()
            .find_map(|&(col, spec)| (col == NCol::Q).then_some(spec))
            .ok_or_else(|| refuse("missing normalized gradient"))?;
        let output = layout
            .casts
            .iter()
            .find(|c| c.site == to)
            .map(|c| c.w)
            .ok_or_else(|| refuse("missing signed cast input"))?;
        let k = TOKEN_LOG + CHANNEL_LOG + head_log;
        if output.log_size != k || q_source.log_size != TOKEN_LOG + CHANNEL_LOG + HEAD_LOG {
            return Err(refuse("rotary word axes"));
        }
        let width = 1 << k;
        let aux = std::array::from_fn(|i| {
            AtomSpec::top_slice(ORACLE_LAYER_MAIN, start + i as u64 * width, k)
        });
        let mut atoms = aux.to_vec();
        atoms.push(output);
        let gate = Gate::new()
            .term(E::one(), &[(4, 1)])
            .term(-E::one(), &[(0, 1), (2, 1)])
            .term(-E::one(), &[(1, 1), (3, 1)]);
        let masks = start + 4 * width;
        let statement = ZcStatement::with_atoms(
            ORACLE_LAYER_MAIN,
            masks,
            k as usize,
            atoms,
            vec![gate],
            MaskPlan::Staggered,
        )
        .map_err(refuse)?
        .kc2();
        if !statement
            .layout
            .homes
            .last()
            .is_some_and(|&at| at + 4 <= masks + (1 << MASK_LOG))
        {
            return Err(refuse("round mask budget"));
        }
        Ok(Self {
            statement,
            query,
            q_source,
            aux,
            from,
            to,
        })
    }

    pub fn auxiliary(
        &self,
        tables: &RopeTables,
        get: impl Fn(AtomSpec, usize) -> B,
    ) -> [SecretVec<B>; 4] {
        let channels = 1 << CHANNEL_LOG;
        let heads = if self.query { N_Q_HEADS } else { 1 };
        let n = heads * ROPE_WORDS;
        let mut cols = std::array::from_fn(|_| SecretVec::with_capacity(n));
        let q = |t: usize, h: usize, d: usize| {
            let block_rows = 1 << (TOKEN_LOG - BLOCK_LOG);
            let block = t / block_rows;
            let within = t % block_rows;
            let start = if self.query { h } else { 0 };
            let end = if self.query { h + 1 } else { N_Q_HEADS };
            (start..end).fold(B::zero(), |sum, q_head| {
                let index = (((block * N_Q_HEADS + q_head) * block_rows + within) * channels) + d;
                sum + get(self.q_source, index)
            })
        };
        for t in 0..1 << TOKEN_LOG {
            for h in 0..heads {
                for d in 0..channels {
                    let paired = d ^ 1;
                    for (col, value) in cols.iter_mut().zip([
                        q(t, h, d),
                        q(t, h, paired),
                        tables.c[t * channels + d],
                        tables.s[t * channels + paired],
                    ]) {
                        col.push(value);
                    }
                }
            }
        }
        cols
    }

    fn joins<F: FsChain>(
        &self,
        tables: &RopeTables,
        ch: &mut F,
    ) -> Result<[LinClaim<E>; 3], Refused> {
        let p: Vec<E> = challenges(ch, Tag::new(b"tv/b3/rope/gradient"), self.statement.k);
        let [normal, pair, cos, sin] = self.aux;
        let term = |a: AtomSpec, point: &[E], coef: E| LinTerm {
            oracle: a.oracle,
            offset: a.offset,
            log_size: a.log_size,
            point: point.to_vec(),
            coef,
        };
        let lin = |terms, value| LinClaim { terms, value }.canonical();
        let c = CHANNEL_LOG as usize;
        let t = c + if self.query { HEAD_LOG as usize } else { 0 };
        let b = t + (TOKEN_LOG - BLOCK_LOG) as usize;
        let make = |head: &[E]| {
            p[..c]
                .iter()
                .chain(&p[t..b])
                .chain(head)
                .chain(&p[b..])
                .copied()
                .collect::<Vec<_>>()
        };
        let mut source = vec![term(normal, &p, E::one())];
        if self.query {
            source.push(term(self.q_source, &make(&p[c..t]), -E::one()));
        } else {
            for head in 0..N_Q_HEADS {
                let bits: Vec<_> = (0..HEAD_LOG)
                    .map(|i| E::from(((head >> i) & 1) as u64))
                    .collect();
                source.push(term(self.q_source, &make(&bits), -E::one()));
            }
        }
        let mirror = lin(source, E::zero());
        let mut pair_p = p.clone();
        pair_p[0] = E::one() - pair_p[0];
        let adjacent = lin(
            vec![term(pair, &p, E::one()), term(normal, &pair_p, -E::one())],
            E::zero(),
        );

        let p: Vec<E> = challenges(ch, Tag::new(b"tv/b3/rope/table-point"), self.statement.k);
        let beta = E::challenge(ch, Tag::new(b"tv/b3/rope/table-beta"));
        if beta.is_zero() {
            return Err(refuse("zero table coefficient"));
        }
        let channel_weights = eq_table(&p[..c]);
        let token_weights = eq_table(&p[t..]);
        let mut value = E::zero();
        for (row, &tw) in token_weights.iter().enumerate() {
            for (d, &cw) in channel_weights.iter().enumerate() {
                let offset = row * (1 << CHANNEL_LOG);
                value += (tw * cw).mul_base(tables.c[offset + d]);
                value += (beta * tw * cw).mul_base(tables.s[offset + (d ^ 1)]);
            }
        }
        let public = lin(vec![term(cos, &p, E::one()), term(sin, &p, beta)], value);
        Ok([mirror, adjacent, public])
    }

    pub fn verify(
        &self,
        tables: &RopeTables,
        layout: &LayerBwdLayout,
        ch: &mut Blake3Chain,
        proof: &ZcProof,
    ) -> Result<Vec<LinClaim<E>>, Refused> {
        let out = verify_deg5_zc(ch, &self.statement, proof)?;
        let mut claims = vec![out.sigma_claim];
        claims.extend(out.atom_claims);
        claims.extend(self.joins(tables, ch)?);
        claims.push(cast_grid_claim(
            layout,
            &ch.digest(),
            self.from,
            self.to,
            -i128::from(tables.frac),
        )?);
        Ok(claims)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
    use crate::fasr_next::msc::{OpeningKind, check_forms_in, check_rows};
    use crate::rope::{Llama3RopeScaling, RopeConfig, RopeTableFormat};
    use crate::tv::b3_gemm_ver::CellRegions;
    use crate::tv::deg5_zc::prover::{ZcMasks, prove_deg5_zc};
    use crate::tv::layer_bwd_oracle::Grid;
    use crate::tv::m1_bwd_chain::layers_b3::layers_b3_layout_ops;

    #[test]
    fn real_nano_rope_table_checks_all_q_and_k_adjoints() {
        let table = RopeConfig {
            n_seq_vars: 8,
            n_dim_vars: 6,
            q_base: 0,
            theta_base: 500000.0,
            llama3_scaling: Some(Llama3RopeScaling {
                factor: 32.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max_position: 8192,
            }),
            table_format: RopeTableFormat::Fp8Cr,
        }
        .spec();
        assert_eq!(table.cr_unproven, 0);
        let ext = |x: &[B]| x.iter().copied().map(lift).collect::<Vec<_>>();
        let tables = RopeTables::from_statement(&ext(&table.cos), &ext(&table.sin)).unwrap();
        let layout = layers_b3_layout_ops(0, &[1; 1024], [8, 9]).unwrap();
        for query in [true, false] {
            let spec = RopeVjp::nano(&layout, query).unwrap();
            let heads = if query { 4 } else { 1 };
            let word = |t: usize, h: usize, d: usize| {
                embed_i128(((t * 703 + h * 259 + d * 17) % 1229) as i128 - 623)
            };
            let mut src = vec![B::zero(); 4 * 256 * 64];
            for t in 0..256 {
                for h in 0..4 {
                    for d in 0..64 {
                        let i = (((t / 128 * 4 + h) * 128 + t % 128) * 64) + d;
                        src[i] = word(t, h, d);
                    }
                }
            }
            let q = |t, h, d| {
                if query {
                    word(t, h, d)
                } else {
                    (0..4).map(|h| word(t, h, d)).sum()
                }
            };
            let mut output = Vec::with_capacity(heads * 256 * 64);
            for t in 0..256 {
                for h in 0..heads {
                    for d in 0..64 {
                        let j = d ^ 1;
                        output.push(
                            tables.c[t * 64 + d] * q(t, h, d) + tables.s[t * 64 + j] * q(t, h, j),
                        );
                    }
                }
            }
            let aux = spec.auxiliary(&tables, |_, i| src[i]);
            let st = &spec.statement;
            let mut cols: Vec<_> = aux.into_iter().map(SecretVec::into_inner).collect();
            cols.push(output);
            let plan = st.resolve().unwrap();
            let mut next = 829u64;
            let masks = ZcMasks::from_fn(&plan, st.nf, || {
                next = next.wrapping_mul(6364136223846793005).wrapping_add(1);
                B::from(next)
            })
            .unwrap();
            let mut ch =
                Blake3Chain::new(b"nano-rope-vjp-fixture", MODE_H1K3E, FIELD_GF3, &[3; 32]);
            let mut prover = ch.clone();
            let proof = prove_deg5_zc(&mut prover, st, &cols, &masks).unwrap();
            let mut claims = spec.verify(&tables, &layout, &mut ch, &proof).unwrap();
            claims.sort_by_cached_key(LinClaim::encode);
            let mut regions = CellRegions(
                st.layout
                    .atoms
                    .iter()
                    .zip(cols)
                    .map(|(a, v)| (a.oracle, a.offset, v))
                    .collect(),
            );
            regions
                .0
                .push((spec.q_source.oracle, spec.q_source.offset, src));
            regions.0.extend(
                st.layout
                    .blocks
                    .iter()
                    .zip(masks.blocks)
                    .map(|(&at, v)| (ORACLE_LAYER_MAIN, at, v)),
            );
            regions.0.extend(
                st.layout
                    .homes
                    .iter()
                    .zip(masks.homes)
                    .map(|(&at, v)| (ORACLE_LAYER_MAIN, at, v.to_vec())),
            );
            let e = layout
                .norms
                .iter()
                .find(|n| n.site == spec.from)
                .unwrap()
                .need(NCol::EBlk)
                .unwrap();
            let g = layout
                .casts
                .iter()
                .find(|c| c.site == spec.to)
                .unwrap()
                .grid;
            let Grid::Atom(g, g_offset) = g else {
                panic!("missing cast grid")
            };
            let e_words = [-18, -11].map(embed_i128);
            let g_words = (0..1usize << g.log_size)
                .map(|i| {
                    e_words[i >> (g.log_size - 1)]
                        - embed_i128(i128::from(tables.frac) + i128::from(g_offset))
                })
                .collect();
            regions.0.push((e.oracle, e.offset, e_words.to_vec()));
            regions.0.push((g.oracle, g.offset, g_words));
            assert!(check_forms_in(OpeningKind::Layer, &claims).is_some());
            assert!(check_rows(&regions, &claims).is_some());
        }
    }
}
