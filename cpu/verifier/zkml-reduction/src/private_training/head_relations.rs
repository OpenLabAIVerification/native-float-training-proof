//! Private head probability and tied-gradient arithmetic on native PCS roots.
//! Public probability configuration is an APPROVED FIXED profile, never a
//! per-run disclosure of a data-derived logit scale. Numerical semantics are
//! the original fixed-table/rescale field recipe, not stock GPU floats.
use super::argument;
use super::arithmetic::Circuit;
use super::head_probability_circuit::{self as probability, Profile};
use crate::adamw_native_private_pcs::{self as pcs, Root};
use crate::goldilocks::Goldilocks as B;
use crate::hash_pcs::LigeroCommitment;
use crate::wide_exp::WideExpConfig;
use ark_ff::{One, Zero};
use zkml_verifier::wire::{self, Reader, WireError};
pub const MAX_CONTEXT: usize = 1024;
pub const MAX_STATEMENT_BYTES: usize = 4096;
pub const MAX_PROOF_BYTES: usize = argument::MAX_PROOF_BYTES + 32;
#[derive(Clone, Debug)]
pub enum Rule {
    Probability(Profile),
    /// physical head gradient [features,vocab], scatter and total [vocab,features].
    TiedGradient {
        vocab: usize,
        features: usize,
    },
}
#[derive(Clone)]
pub struct Statement {
    pub rule: Rule,
    pub roots: Vec<Root>,
    pub context: Vec<u8>,
}
pub type Proof = argument::Proof;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Context,
    Commitment,
    Circuit,
    Arithmetic,
    Join,
    Layout,
}
pub struct Compiled {
    pub circuit: Circuit,
    pub groups: Vec<(String, Vec<usize>)>,
}
impl Rule {
    pub fn lengths(&self) -> Result<Vec<usize>, Error> {
        match self {
            Self::Probability(p) => {
                p.validate().map_err(|_| Error::Shape)?;
                Ok(vec![p.sequence * p.storage_vocab; 2])
            }
            Self::TiedGradient { vocab, features } => {
                if !vocab.is_power_of_two()
                    || !features.is_power_of_two()
                    || *vocab > 1 << 17
                    || *features > 1 << 14
                {
                    return Err(Error::Shape);
                }
                let n = vocab.checked_mul(*features).ok_or(Error::Shape)?;
                if n > 1 << 16 {
                    return Err(Error::Shape);
                }
                Ok(vec![n; 3])
            }
        }
    }
}
impl Statement {
    pub fn validate(&self) -> Result<(), Error> {
        if self.context.len() > MAX_CONTEXT {
            return Err(Error::Context);
        }
        let lengths = self.rule.lengths()?;
        if self.roots.len() != lengths.len() {
            return Err(Error::Shape);
        }
        for (root, n) in self.roots.iter().zip(lengths) {
            pcs::geometry(root).map_err(|_| Error::Commitment)?;
            if root.variables
                != (n.next_power_of_two().trailing_zeros() as usize).max(pcs::MIN_VARIABLES)
            {
                return Err(Error::Commitment);
            }
        }
        Ok(())
    }
}
pub fn compile(rule: &Rule, values: &[&[B]]) -> Result<Compiled, Error> {
    let lengths = rule.lengths()?;
    if values.len() != lengths.len() || values.iter().zip(&lengths).any(|(v, n)| v.len() != *n) {
        return Err(Error::Shape);
    }
    match rule {
        Rule::Probability(p) => {
            let c = probability::compile(p, values[0], values[1]).map_err(|_| Error::Circuit)?;
            Ok(Compiled {
                circuit: c.circuit,
                groups: c.groups,
            })
        }
        Rule::TiedGradient { vocab, features } => {
            let mut circuit = Circuit::new();
            let names = [
                "input-embedding-gradient",
                "head-weight-gradient-transposed",
                "combined-tied-gradient",
            ];
            let mut groups = Vec::new();
            for (name, v) in names.iter().zip(values) {
                let wires = v
                    .iter()
                    .map(|&value| circuit.alloc(value))
                    .collect::<Vec<usize>>();
                groups.push(((*name).into(), wires));
            }
            for v in 0..*vocab {
                for d in 0..*features {
                    circuit.assert_zero(vec![
                        (groups[0].1[v * features + d], B::one()),
                        (groups[1].1[d * vocab + v], B::one()),
                        (groups[2].1[v * features + d], -B::one()),
                    ]);
                }
            }
            Ok(Compiled { circuit, groups })
        }
    }
}
/// The shared GKR argument plans separate private ports from these groups.
/// It never appends R1CS copy rows or rewrites the numerical relation.
pub fn with_layout(compiled: Compiled) -> Result<(Circuit, Vec<(String, Vec<usize>)>), Error> {
    Ok((compiled.circuit, compiled.groups))
}
pub fn context(st: &Statement) -> Result<Vec<u8>, Error> {
    st.validate()?;
    let mut c = b"PRIVATE-TRAINING-HEAD-SSA-GKR-ARITHMETIC-v2\0".to_vec();
    c.extend(statement_to_bytes(st));
    Ok(c)
}
pub fn verify(st: &Statement, p: &Proof) -> Result<(), Error> {
    let context = context(st)?;
    let zeros = st
        .rule
        .lengths()?
        .iter()
        .map(|n| vec![B::zero(); *n])
        .collect::<Vec<_>>();
    let refs = zeros.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let (c, groups) = with_layout(compile(&st.rule, &refs)?)?;
    argument::verify(&c.program, &groups, &st.roots, &context, p).map_err(|_| Error::Arithmetic)
}

fn put_root(out: &mut Vec<u8>, r: &Root) {
    wire::put_usize(out, r.variables);
    wire::put_bool(out, r.commitment.hide);
    wire::put_arr32(out, &r.commitment.root)
}
pub fn statement_to_bytes(st: &Statement) -> Vec<u8> {
    let mut out = b"PHEADS02".to_vec();
    match &st.rule {
        Rule::Probability(p) => {
            out.push(0);
            for n in [
                p.sequence,
                p.logical_vocab,
                p.storage_vocab,
                p.config.digit_bits as usize,
                p.config.num_digits as usize,
                p.config.frac_bits as usize,
                p.config.out_frac_bits as usize,
            ] {
                wire::put_usize(&mut out, n)
            }
        }
        Rule::TiedGradient { vocab, features } => {
            out.push(1);
            wire::put_usize(&mut out, *vocab);
            wire::put_usize(&mut out, *features)
        }
    }
    wire::put_bytes(&mut out, &st.context);
    wire::put_len(&mut out, st.roots.len());
    for r in &st.roots {
        put_root(&mut out, r)
    }
    out
}
fn bytes<'a>(r: &mut Reader<'a>, max: usize) -> Result<&'a [u8], WireError> {
    let n = r.read_len()?;
    if n > max {
        return Err(WireError::BadLength);
    }
    r.take(n)
}
fn u32_value(r: &mut Reader<'_>) -> Result<u32, WireError> {
    u32::try_from(r.usize()?).map_err(|_| WireError::BadLength)
}
pub fn statement_from_bytes(data: &[u8]) -> Result<Statement, WireError> {
    if data.len() > MAX_STATEMENT_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(data);
    if r.take(8)? != b"PHEADS02" {
        return Err(WireError::BadFraming);
    }
    let rule = match r.u8()? {
        0 => Rule::Probability(Profile {
            sequence: r.usize()?,
            logical_vocab: r.usize()?,
            storage_vocab: r.usize()?,
            config: WideExpConfig {
                digit_bits: u32_value(&mut r)?,
                num_digits: u32_value(&mut r)?,
                frac_bits: u32_value(&mut r)?,
                out_frac_bits: u32_value(&mut r)?,
            },
        }),
        1 => Rule::TiedGradient {
            vocab: r.usize()?,
            features: r.usize()?,
        },
        _ => return Err(WireError::BadTag),
    };
    rule.lengths().map_err(|_| WireError::NonCanonical)?;
    let context = bytes(&mut r, MAX_CONTEXT)?.to_vec();
    let n = r.read_len()?;
    if n != rule.lengths().map_err(|_| WireError::NonCanonical)?.len() {
        return Err(WireError::BadLength);
    }
    let mut roots = Vec::new();
    for _ in 0..n {
        let variables = r.usize()?;
        let hide = r.bool()?;
        roots.push(Root {
            variables,
            commitment: LigeroCommitment::with_hiding(r.arr32()?, hide),
        })
    }
    r.finish()?;
    let st = Statement {
        rule,
        roots,
        context,
    };
    st.validate().map_err(|_| WireError::NonCanonical)?;
    Ok(st)
}
pub fn proof_to_bytes(p: &Proof) -> Vec<u8> {
    let mut out = b"PHEADP02".to_vec();
    wire::put_bytes(&mut out, &argument::proof_to_bytes(p));
    out
}
pub fn proof_from_bytes(data: &[u8], roots: usize) -> Result<Proof, WireError> {
    if data.len() > MAX_PROOF_BYTES || !(2..=3).contains(&roots) {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(data);
    if r.take(8)? != b"PHEADP02" {
        return Err(WireError::BadFraming);
    }
    let proof = argument::proof_from_bytes(bytes(&mut r, argument::MAX_PROOF_BYTES)?)?;
    r.finish()?;
    Ok(proof)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn statement_codec_rejects_prior_backend_version_and_trailing_bytes() {
        let root = Root {
            variables: pcs::MIN_VARIABLES,
            commitment: LigeroCommitment::with_hiding([1; 32], true),
        };
        let statement = Statement {
            rule: Rule::TiedGradient {
                vocab: 4,
                features: 2,
            },
            roots: vec![root; 3],
            context: b"head-ssa-codec-test".to_vec(),
        };
        let encoded = statement_to_bytes(&statement);
        assert!(statement_from_bytes(&encoded).is_ok());
        let mut old = encoded.clone();
        old[..8].copy_from_slice(b"PHEADS01");
        assert!(statement_from_bytes(&old).is_err());
        let mut trailing = encoded;
        trailing.push(0);
        assert!(statement_from_bytes(&trailing).is_err());
    }
    #[test]
    fn proof_codec_rejects_legacy_packets_and_invalid_boundary_counts() {
        assert!(proof_from_bytes(b"PHEADP01", 3).is_err());
        assert!(proof_from_bytes(b"PHEADP02", 1).is_err());
        assert!(proof_from_bytes(b"PHEADP02", 4).is_err());
    }
    #[test]
    fn tied_gradient_transpose_and_topology() {
        let r = Rule::TiedGradient {
            vocab: 4,
            features: 2,
        };
        let a = (1u64..=8).map(B::from).collect::<Vec<_>>();
        let b = (11u64..=18).map(B::from).collect::<Vec<_>>();
        let mut total = vec![B::zero(); 8];
        for v in 0..4 {
            for d in 0..2 {
                total[v * 2 + d] = a[v * 2 + d] + b[d * 4 + v]
            }
        }
        let c = compile(&r, &[&a, &b, &total]).unwrap();
        c.circuit.check().unwrap();
        let z = vec![B::zero(); 8];
        assert_eq!(
            c.circuit.program,
            compile(&r, &[&z, &z, &z]).unwrap().circuit.program
        );
        total[0] += B::one();
        assert!(
            compile(&r, &[&a, &b, &total])
                .unwrap()
                .circuit
                .check()
                .is_err()
        );
    }
}
