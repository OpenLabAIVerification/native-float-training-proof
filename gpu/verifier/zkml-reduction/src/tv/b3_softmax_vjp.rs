//! Authenticate the Nano attention softmax adjoint at the same commitment
//! as its inputs, row reduction, and signed pre-cast outputs.

use ark_ff::{One, Zero};

use crate::fasr_next::field::{B, embed_i128};
use crate::fasr_next::fs::{FsChain, Tag, challenges};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::goldilocks::{Ext as E, lift};
use crate::skel::v4v::{Refused, V4Site};
use crate::wipe::SecretVec;

use super::deg5_zc::{AtomSpec, Gate, MaskPlan, ZcProof, ZcStatement, verify_deg5_zc};
use super::f8_contract::{N_Q_HEADS, ORACLE_LAYER_MAIN};
use super::layer_bwd_oracle::{CastSite, FixedSite, LayerBwdLayout, NCol, NormSite};

const KEY_LOG: u32 = 8;
const TOKEN_LOG: u32 = 8;
const HEAD_LOG: u32 = N_Q_HEADS.ilog2();
const HEAD_MAJOR_LOG: u32 = KEY_LOG + TOKEN_LOG + HEAD_LOG;
const ROW_BLOCK_LOG: u32 = 1;
const MASK_LOG: u32 = 11;
/// The canonical B.3 layer input pack ends below this address. The
/// LayerBwdMap keeps the entire bank out of its own main column allocation.
pub(crate) const B3_AUX_START: u64 = 1 << 25;
const AUX_WORDS: u64 = (3 << HEAD_MAJOR_LOG) + (1 << MASK_LOG);
const _: () = assert!(B3_AUX_START + AUX_WORDS <= crate::skel::v4v::bwd_layer::LAYER_FWD_DATA_NANO);

fn refuse(why: impl Into<String>) -> Refused {
    Refused {
        site: V4Site::Input,
        why: format!("Nano softmax VJP: {}", why.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E};
    use crate::fasr_next::fs::Blake3Chain;
    use crate::fasr_next::msc::{OpeningKind, check_forms_in, check_rows};
    use crate::tv::b3_gemm_ver::CellRegions;
    use crate::tv::b3_rms_vjp::VjpProof;
    use crate::tv::deg5_zc::prover::{ZcMasks, prove_deg5_zc};
    use crate::tv::layer_bwd_oracle::LayerBwdProof;
    use crate::tv::m1_bwd_chain::layers_b3::{
        LayerAdjointWire, LayerB3Wire, LayersB3Wire, layers_b3_layout_ops,
    };

    #[test]
    fn nano_geometry_and_softmax_scan_match_all_heads_and_rows() {
        for l in 0..8 {
            let layout = layers_b3_layout_ops(l, &[1; 1024], [8, 9]).unwrap();
            let spec = SoftmaxVjp::nano(&layout).unwrap();
            assert!(spec.statement.resolve().is_ok());
            assert!(spec.prefix.offset != spec.previous.offset);
        }

        let layout = layers_b3_layout_ops(0, &[1; 1024], [8, 9]).unwrap();
        let spec = SoftmaxVjp::nano(&layout).unwrap();
        let rows = (1 << HEAD_LOG) * (1 << TOKEN_LOG);
        let keys = 1 << KEY_LOG;
        let mut p = vec![B::zero(); rows * keys];
        let mut input_q = vec![B::zero(); rows * keys];
        let mut dot = vec![B::zero(); rows];
        let mut dsm = vec![B::zero(); rows];
        let mut out = vec![B::zero(); rows * keys];
        for head in 0..1 << HEAD_LOG {
            for token in 0..1 << TOKEN_LOG {
                let row = head * (1 << TOKEN_LOG) + token;
                let nkeys = if token == 0 { 1 } else { 2 };
                for k in 0..keys {
                    let i = row * keys + k;
                    let packed = (((token / 128 * 4 + head) * 128 + token % 128) * keys) + k;
                    let value = (i % 127) as i128 - 63;
                    input_q[packed] = embed_i128(value);
                    if k < nkeys {
                        p[i] = B::from((1u64 << 24) / nkeys as u64);
                        dot[row] += p[i] * input_q[packed];
                    }
                }
                let q0 = (row * keys % 127) as i128 - 63;
                let q1 = ((row * keys + 1) % 127) as i128 - 63;
                let sum = q0 + q1;
                let floor = sum.div_euclid(2);
                let nearest_even = if sum & 1 == 1 && floor & 1 == 1 {
                    floor + 1
                } else {
                    floor
                };
                dsm[row] = embed_i128(if nkeys == 1 { q0 } else { nearest_even });
                for k in 0..keys {
                    let i = row * keys + k;
                    out[i] = p[i] * (embed_i128((i % 127) as i128 - 63) - dsm[row]);
                }
            }
        }
        let [q, prefix, previous] = spec.auxiliary(|atom, i| {
            if atom == spec.input_q {
                input_q[i]
            } else {
                p[i]
            }
        });
        let st = &spec.statement;
        let plan = st.resolve().unwrap();
        let mut next = 719u64;
        let masks = ZcMasks::from_fn(&plan, st.nf, || {
            next = next.wrapping_mul(6364136223846793005).wrapping_add(1);
            B::from(next)
        })
        .unwrap();
        let mut ch = Blake3Chain::new(b"nano-softmax-fixture", MODE_H1K3E, FIELD_GF3, &[73; 32]);
        let mut prover = ch.clone();
        let proof = prove_deg5_zc(
            &mut prover,
            st,
            &[
                p.clone(),
                q.to_vec(),
                dsm.clone(),
                prefix.to_vec(),
                previous.to_vec(),
                out.clone(),
            ],
            &masks,
        )
        .unwrap();
        let layer_frame = |adjoints| LayersB3Wire {
            layers: vec![LayerB3Wire {
                l: 0,
                op_fracs: [8, 9],
                roots: [[0; 32]; 3],
                d_rows: vec![],
                stacks: vec![],
                opening: vec![],
                adjoints,
                pf: LayerBwdProof {
                    div: None,
                    casts: vec![],
                    norms: vec![],
                    fixed: vec![],
                    o2_root: [0; 32],
                    m0_reads: vec![],
                },
            }],
        };
        let legacy = layer_frame(None);
        assert_eq!(&legacy.encode()[..8], b"B3LSECT2");
        assert_eq!(LayersB3Wire::decode(&legacy.encode()).unwrap(), legacy);
        let current = layer_frame(Some(LayerAdjointWire {
            rope: [proof.clone(), proof.clone()],
            rms: VjpProof {
                checks: [proof.clone(), proof.clone()],
            },
            softmax: proof,
            swiglu: None,
        }));
        assert_eq!(&current.encode()[..8], b"B3LSECT3");
        let decoded = LayersB3Wire::decode(&current.encode()).unwrap();
        assert_eq!(decoded, current);
        let mut claims = spec
            .verify(
                &mut ch,
                &decoded.layers[0].adjoints.as_ref().unwrap().softmax,
            )
            .unwrap();
        claims.sort_by_cached_key(LinClaim::encode);
        let names = [
            spec.p,
            spec.input_q,
            spec.q,
            spec.dsm,
            spec.prefix,
            spec.previous,
            spec.dot,
            spec.output,
        ];
        let data = [
            p,
            input_q,
            q.to_vec(),
            dsm,
            prefix.to_vec(),
            previous.to_vec(),
            dot,
            out,
        ];
        let mut regions = CellRegions(
            names
                .into_iter()
                .zip(data)
                .map(|(a, row)| (a.oracle, a.offset, row))
                .collect(),
        );
        regions.0.extend(
            st.layout
                .blocks
                .iter()
                .zip(masks.blocks)
                .map(|(&at, block)| (ORACLE_LAYER_MAIN, at, block)),
        );
        regions.0.extend(
            st.layout
                .homes
                .iter()
                .zip(masks.homes)
                .map(|(&at, home)| (ORACLE_LAYER_MAIN, at, home.to_vec())),
        );
        assert!(check_forms_in(OpeningKind::Layer, &claims).is_some());
        assert!(check_rows(&regions, &claims).is_some());
    }
}

/// The existing L12, N7, N8, and L14 proof arms authenticate the
/// probability, gradient, rounding, and scale columns respectively.
pub struct SoftmaxVjp {
    pub statement: ZcStatement,
    pub p: AtomSpec,
    pub input_q: AtomSpec,
    pub q: AtomSpec,
    pub dsm: AtomSpec,
    pub prefix: AtomSpec,
    pub previous: AtomSpec,
    pub dot: AtomSpec,
    pub output: AtomSpec,
}

impl SoftmaxVjp {
    pub fn nano(layout: &LayerBwdLayout) -> Result<Self, Refused> {
        let n7 = layout
            .norms
            .iter()
            .find(|n| n.site == NormSite::N7)
            .ok_or_else(|| refuse("missing N7"))?;
        let leg = n7
            .legs
            .first()
            .filter(|_| n7.legs.len() == 1 && n7.shape.nb == ROW_BLOCK_LOG)
            .ok_or_else(|| refuse("unexpected N7 geometry"))?;
        let input_q = leg
            .cols
            .iter()
            .find_map(|&(col, spec)| (col == NCol::Q).then_some(spec))
            .ok_or_else(|| refuse("missing N7 quotient"))?;
        let n8 = layout
            .fixed
            .iter()
            .find(|f| f.site == FixedSite::N8)
            .ok_or_else(|| refuse("missing N8"))?;
        let dsm = n8.q_in.ok_or_else(|| refuse("missing N8 rounded dot"))?;
        let p = layout
            .div
            .as_ref()
            .map(|d| d.p)
            .ok_or_else(|| refuse("missing L12 probabilities"))?;
        let output = layout
            .casts
            .iter()
            .find_map(|c| (c.site == CastSite::L14).then_some(c.w))
            .ok_or_else(|| refuse("missing L14 signed words"))?;
        let o = ORACLE_LAYER_MAIN;
        let width = 1 << HEAD_MAJOR_LOG;
        let q = AtomSpec::top_slice(o, B3_AUX_START, HEAD_MAJOR_LOG);
        let prefix = AtomSpec::top_slice(o, B3_AUX_START + width, HEAD_MAJOR_LOG);
        let previous = AtomSpec::top_slice(o, B3_AUX_START + 2 * width, HEAD_MAJOR_LOG);
        let masks = AtomSpec::top_slice(o, B3_AUX_START + 3 * width, MASK_LOG);
        Self::build([p, input_q, q, dsm, prefix, previous, n8.n, output], masks)
    }

    fn build(columns: [AtomSpec; 8], masks: AtomSpec) -> Result<Self, Refused> {
        let [p, input_q, q, dsm, prefix, previous, dot, output] = columns;
        if columns.iter().any(|a| a.oracle != ORACLE_LAYER_MAIN)
            || [p, input_q, q, prefix, previous, output]
                .iter()
                .any(|a| a.log_size != HEAD_MAJOR_LOG)
            || [dsm, dot]
                .iter()
                .any(|a| a.log_size + KEY_LOG != HEAD_MAJOR_LOG)
        {
            return Err(refuse("input geometry"));
        }
        let c = |phase| lift(embed_i128(phase));
        let gates = vec![
            // Prefix over keys, reset at the start of each query row.
            Gate::new()
                .term(c(1), &[(3, 1)])
                .term(c(-1), &[(4, 1)])
                .term(c(-1), &[(0, 1), (1, 1)]),
            // The N8 rounded dot is broadcast within each query row.
            Gate::new()
                .term(c(1), &[(5, 1)])
                .term(c(-1), &[(0, 1), (1, 1)])
                .term(c(1), &[(0, 1), (2, 1)]),
        ];
        let statement = ZcStatement::with_atoms(
            ORACLE_LAYER_MAIN,
            masks.offset,
            HEAD_MAJOR_LOG as usize,
            vec![p, q, dsm, prefix, previous, output],
            gates,
            MaskPlan::Staggered,
        )
        .map_err(refuse)?
        .kc2();
        if !statement
            .layout
            .homes
            .last()
            .is_some_and(|&at| at + 4 <= masks.offset + (1 << masks.log_size))
        {
            return Err(refuse("round masks exceed their reserved region"));
        }
        Ok(Self {
            statement,
            p,
            input_q,
            q,
            dsm,
            prefix,
            previous,
            dot,
            output,
        })
    }

    /// Read a head-major (head, token, key) index from N7's normalized
    /// (128-token block, head, token in block, key) layout.
    pub fn input_index(index: usize) -> usize {
        let head = index >> (KEY_LOG + TOKEN_LOG);
        let token_key = index & ((1 << (KEY_LOG + TOKEN_LOG)) - 1);
        let within = KEY_LOG + TOKEN_LOG - ROW_BLOCK_LOG;
        let block = token_key >> within;
        (block << (within + HEAD_LOG)) | (head << within) | (token_key & ((1 << within) - 1))
    }

    /// Materialize only the auxiliary columns. Other atoms already belong
    /// to their corresponding backward proof arms.
    pub fn auxiliary(&self, get: impl Fn(AtomSpec, usize) -> B) -> [SecretVec<B>; 3] {
        let n = 1 << self.q.log_size;
        let mut q = SecretVec::with_capacity(n);
        let mut prefix = SecretVec::with_capacity(n);
        let mut previous = SecretVec::with_capacity(n);
        let mut carry = B::zero();
        for index in 0..n {
            if index % (1 << KEY_LOG) == 0 {
                carry = B::zero();
            }
            let g = get(self.input_q, Self::input_index(index));
            q.push(g);
            previous.push(carry);
            carry += get(self.p, index) * g;
            prefix.push(carry);
        }
        [q, prefix, previous]
    }

    fn lin_term(atom: AtomSpec, point: &[E], coef: E) -> LinTerm<E> {
        LinTerm {
            oracle: atom.oracle,
            offset: atom.offset,
            log_size: atom.log_size,
            point: point.to_vec(),
            coef,
        }
    }

    /// Close the committed mirror and prefix boundaries on the same
    /// layer opening as the masked sumcheck.
    fn equality_claims<F: FsChain>(&self, ch: &mut F) -> [LinClaim<E>; 3] {
        let make = |terms| {
            LinClaim {
                terms,
                value: E::zero(),
            }
            .canonical()
        };
        let p: Vec<E> = challenges(
            ch,
            Tag::new(b"tv/b3/softmax/mirror"),
            HEAD_MAJOR_LOG as usize,
        );
        let split = (KEY_LOG + TOKEN_LOG - ROW_BLOCK_LOG) as usize;
        let start_head = (KEY_LOG + TOKEN_LOG) as usize;
        let q: Vec<_> = p[..split]
            .iter()
            .chain(&p[start_head..])
            .chain(&p[split..start_head])
            .copied()
            .collect();
        let mirror = make(vec![
            Self::lin_term(self.q, &p, E::one()),
            Self::lin_term(self.input_q, &q, -E::one()),
        ]);

        let p: Vec<E> = challenges(
            ch,
            Tag::new(b"tv/b3/softmax/previous"),
            HEAD_MAJOR_LOG as usize,
        );
        let mut terms = vec![Self::lin_term(self.previous, &p, E::one())];
        let mut leading_zero_weight = E::one();
        for key_bit in 0..KEY_LOG as usize {
            // If this is the least significant 1 in the destination key,
            // the predecessor has this bit 0 and all low bits 1.
            let weight = leading_zero_weight * p[key_bit];
            let mut prior = p.clone();
            prior[..key_bit].fill(E::one());
            prior[key_bit] = E::zero();
            terms.push(Self::lin_term(self.prefix, &prior, -weight));
            leading_zero_weight *= E::one() - p[key_bit];
        }
        let previous = make(terms);

        let p: Vec<E> = challenges(
            ch,
            Tag::new(b"tv/b3/softmax/terminal"),
            (TOKEN_LOG + HEAD_LOG) as usize,
        );
        let mut tail = vec![E::one(); KEY_LOG as usize];
        tail.extend_from_slice(&p);
        let terminal = make(vec![
            Self::lin_term(self.dot, &p, E::one()),
            Self::lin_term(self.prefix, &tail, -E::one()),
        ]);
        [mirror, previous, terminal]
    }

    pub fn verify<F: FsChain>(
        &self,
        ch: &mut F,
        proof: &ZcProof,
    ) -> Result<Vec<LinClaim<E>>, Refused> {
        let out = verify_deg5_zc(ch, &self.statement, proof)?;
        let mut claims = vec![out.sigma_claim];
        claims.extend(out.atom_claims);
        claims.extend(self.equality_claims(ch));
        Ok(claims)
    }
}
