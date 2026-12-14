//! Private C = A * B over existing native hiding tensor commitments.
//!
//! This is an exact FIELD relation, not an IEEE/FP8 rounding relation. Public
//! transpose views reuse the SAME physical row-major root without a transpose
//! allocation. All three source roots and the caller's program/profile/run/op
//! context are fixed before the outer row/column challenges. Tensor evaluation
//! claims remain masked by the existing native inner-product construction.
//! Soundness and privacy retain that experimental backend's composition,
//! proximity, fresh-root and programmable-oracle assumptions.
use super::masked_inner_product::{self as ip, TensorView};
use crate::adamw_native_private_pcs::{self as pcs, Root};
use crate::adamw_pcs_wire as pcs_wire;
use crate::goldilocks::{Goldilocks2 as E, challenge_goldilocks2};
use crate::hash_pcs::LigeroCommitment;
use crate::proof_codec::{get_e, put_e};
use crate::transcript::Transcript;
use ark_ff::Zero;
use zkml_verifier::wire::{self, Reader, WireError};
pub const MAX_CONTEXT: usize = 512;
pub const MAX_STATEMENT_BYTES: usize = 1024;
pub const MAX_PROOF_BYTES: usize = 128 << 20;
const ST_MAGIC: &[u8; 8] = b"PMATM001";
const PROOF_MAGIC: &[u8; 8] = b"PMATPR01";
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub log_m: usize,
    pub log_k: usize,
    pub log_n: usize,
}
impl Shape {
    pub fn validate(&self) -> Result<(), Error> {
        // K=1 needs a separate zero-variable sumcheck adapter; refuse rather
        // than silently change the relation or return an unproved host check.
        if !(1..=ip::MAX_VARIABLES).contains(&self.log_k)
            || self.log_m > pcs::MAX_VARIABLES
            || self.log_n > pcs::MAX_VARIABLES
            || self.log_m + self.log_k > pcs::MAX_VARIABLES
            || self.log_k + self.log_n > pcs::MAX_VARIABLES
            || self.log_m + self.log_n > pcs::MAX_VARIABLES
        {
            return Err(Error::Shape);
        }
        Ok(())
    }
    pub fn dimensions(&self) -> Result<(usize, usize, usize), Error> {
        self.validate()?;
        Ok((1 << self.log_m, 1 << self.log_k, 1 << self.log_n))
    }
}
#[derive(Clone)]
pub struct Matrix {
    pub root: Root,
    /// Logical [rows,columns] is stored physically as [columns,rows] if true.
    pub transpose: bool,
}
#[derive(Clone)]
pub struct Statement {
    pub shape: Shape,
    pub a: Matrix,
    pub b: Matrix,
    pub c: Matrix,
    /// Canonical enclosing program/profile/run/operation identifiers belong
    /// here. The verifier must supply the EXPECTED statement, not trust one
    /// selected by the prover. Context is public and bound byte-for-byte.
    pub context: Vec<u8>,
}
pub type Proof = ip::Proof;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Context,
    Commitment,
    InnerProduct(ip::Error),
}
impl Statement {
    pub fn validate(&self) -> Result<(), Error> {
        self.shape.validate()?;
        if self.context.len() > MAX_CONTEXT {
            return Err(Error::Context);
        }
        for (matrix, logical) in [
            (&self.a, self.shape.log_m + self.shape.log_k),
            (&self.b, self.shape.log_k + self.shape.log_n),
            (&self.c, self.shape.log_m + self.shape.log_n),
        ] {
            pcs::geometry(&matrix.root).map_err(|_| Error::Commitment)?;
            if matrix.root.variables != logical.max(pcs::MIN_VARIABLES) {
                return Err(Error::Commitment);
            }
        }
        Ok(())
    }
}
#[derive(Clone)]
pub struct Points {
    pub row: Vec<E>,
    pub column: Vec<E>,
}
pub fn points(st: &Statement) -> Result<Points, Error> {
    st.validate()?;
    let mut t = Transcript::new(b"PRIVATE-NATIVE-MATMUL-OUTER-v1");
    t.absorb_bytes(&statement_to_bytes(st));
    Ok(Points {
        row: (0..st.shape.log_m)
            .map(|_| challenge_goldilocks2(&mut t))
            .collect(),
        column: (0..st.shape.log_n)
            .map(|_| challenge_goldilocks2(&mut t))
            .collect(),
    })
}
/// LSB-first coordinates: physical columns precede physical rows. Transpose
/// swaps the public coordinate blocks, not the underlying commitment root.
fn mapping(matrix: &Matrix, rows: &[Option<E>], columns: &[Option<E>]) -> Vec<Option<E>> {
    let mut out = if matrix.transpose {
        rows.iter().chain(columns).copied().collect::<Vec<_>>()
    } else {
        columns.iter().chain(rows).copied().collect::<Vec<_>>()
    };
    out.resize(matrix.root.variables, Some(E::zero()));
    out
}
pub fn inner_statement(st: &Statement) -> Result<ip::Statement, Error> {
    let p = points(st)?;
    let row: Vec<_> = p.row.iter().copied().map(Some).collect();
    let column: Vec<_> = p.column.iter().copied().map(Some).collect();
    let inner = vec![None; st.shape.log_k];
    let c_point: Vec<_> = mapping(&st.c, &row, &column)
        .into_iter()
        .map(|x| x.expect("all C coordinates are fixed"))
        .collect();
    let out = ip::Statement {
        variables: st.shape.log_k,
        a: TensorView {
            root: st.a.root.clone(),
            mapping: mapping(&st.a, &row, &inner),
        },
        b: TensorView {
            root: st.b.root.clone(),
            mapping: mapping(&st.b, &inner, &column),
        },
        c: st.c.root.clone(),
        c_form: pcs::mle_functional(&st.c.root, &c_point).map_err(|_| Error::Commitment)?,
        context: statement_to_bytes(st),
    };
    out.validate().map_err(Error::InnerProduct)?;
    Ok(out)
}
/// One terminal native joint opening per A/B/C occurrence; aliasing the same
/// allocation counts repeatedly. Existing root lifetime counters remain active.
/// Raw A/B/C evaluations are never returned or placed in the public proof.
pub fn verify(st: &Statement, proof: &Proof) -> Result<(), Error> {
    ip::verify(&inner_statement(st)?, proof).map_err(Error::InnerProduct)?;
    Ok(())
}
fn put_root(out: &mut Vec<u8>, root: &Root) {
    wire::put_usize(out, root.variables);
    wire::put_bool(out, root.commitment.hide);
    wire::put_arr32(out, &root.commitment.root);
}
fn get_root(r: &mut Reader<'_>) -> Result<Root, WireError> {
    let variables = r.usize()?;
    let hide = r.bool()?;
    let root = Root {
        variables,
        commitment: LigeroCommitment::with_hiding(r.arr32()?, hide),
    };
    pcs::geometry(&root).map_err(|_| WireError::NonCanonical)?;
    Ok(root)
}
fn get_bytes<'a>(r: &mut Reader<'a>, max: usize) -> Result<&'a [u8], WireError> {
    let n = r.read_len()?;
    if n > max {
        return Err(WireError::BadLength);
    }
    r.take(n)
}
pub fn statement_to_bytes(st: &Statement) -> Vec<u8> {
    let mut out = ST_MAGIC.to_vec();
    wire::put_usize(&mut out, st.shape.log_m);
    wire::put_usize(&mut out, st.shape.log_k);
    wire::put_usize(&mut out, st.shape.log_n);
    wire::put_bytes(&mut out, &st.context);
    for matrix in [&st.a, &st.b, &st.c] {
        put_root(&mut out, &matrix.root);
        wire::put_bool(&mut out, matrix.transpose);
    }
    out
}
pub fn statement_from_bytes(bytes: &[u8]) -> Result<Statement, WireError> {
    if bytes.len() > MAX_STATEMENT_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(bytes);
    if r.take(8)? != ST_MAGIC {
        return Err(WireError::BadFraming);
    }
    let shape = Shape {
        log_m: r.usize()?,
        log_k: r.usize()?,
        log_n: r.usize()?,
    };
    let context = get_bytes(&mut r, MAX_CONTEXT)?.to_vec();
    let mut matrix = || -> Result<Matrix, WireError> {
        Ok(Matrix {
            root: get_root(&mut r)?,
            transpose: r.bool()?,
        })
    };
    let st = Statement {
        shape,
        a: matrix()?,
        b: matrix()?,
        c: matrix()?,
        context,
    };
    r.finish()?;
    st.validate().map_err(|_| WireError::NonCanonical)?;
    Ok(st)
}
fn put_joint(out: &mut Vec<u8>, proof: &pcs::Proof) {
    wire::put_bytes(out, &pcs_wire::joint_to_bytes(proof));
}
fn get_joint(r: &mut Reader<'_>, roots: usize) -> Result<pcs::Proof, WireError> {
    pcs_wire::joint_from_bytes(get_bytes(r, pcs_wire::MAX_PACKET_BYTES)?, roots)
}
pub fn proof_to_bytes(proof: &Proof) -> Vec<u8> {
    let mut out = PROOF_MAGIC.to_vec();
    put_root(&mut out, &proof.algebra);
    put_root(&mut out, &proof.additive);
    put_e(&mut out, proof.mask_sum);
    put_joint(&mut out, &proof.mask_sum_open);
    wire::put_len(&mut out, proof.sumcheck.rounds.len());
    for round in &proof.sumcheck.rounds {
        wire::put_len(&mut out, round.len());
        for &value in round {
            put_e(&mut out, value);
        }
    }
    for &value in &proof.masked {
        put_e(&mut out, value);
    }
    put_e(&mut out, proof.mask_at);
    put_joint(&mut out, &proof.terminal_open);
    out
}
pub fn proof_from_bytes(bytes: &[u8]) -> Result<Proof, WireError> {
    if bytes.len() > MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(bytes);
    if r.take(8)? != PROOF_MAGIC {
        return Err(WireError::BadFraming);
    }
    let algebra = get_root(&mut r)?;
    let additive = get_root(&mut r)?;
    let mask_sum = get_e(&mut r)?;
    let mask_sum_open = get_joint(&mut r, 1)?;
    let n = r.read_len()?;
    if !(1..=ip::MAX_VARIABLES).contains(&n) {
        return Err(WireError::BadLength);
    }
    let mut rounds = Vec::with_capacity(n);
    for _ in 0..n {
        if r.read_len()? != ip::DEGREE + 1 {
            return Err(WireError::BadLength);
        }
        rounds.push(
            (0..=ip::DEGREE)
                .map(|_| get_e(&mut r))
                .collect::<Result<_, _>>()?,
        );
    }
    let masked = [get_e(&mut r)?, get_e(&mut r)?, get_e(&mut r)?];
    let mask_at = get_e(&mut r)?;
    let terminal_open = get_joint(&mut r, 5)?;
    r.finish()?;
    Ok(Proof {
        algebra,
        additive,
        mask_sum,
        mask_sum_open,
        sumcheck: crate::adamw_native_sumcheck::Proof { rounds },
        masked,
        mask_at,
        terminal_open,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::goldilocks::Goldilocks as B;
    use ark_ff::One;
    fn root(tag: u8) -> Root {
        // Dummy roots are ONLY a geometry/transcript test, not actual proofs.
        Root {
            variables: pcs::MIN_VARIABLES,
            commitment: LigeroCommitment {
                root: [tag; 32],
                hide: true,
            },
        }
    }
    fn fixture() -> Statement {
        Statement {
            shape: Shape {
                log_m: 1,
                log_k: 2,
                log_n: 1,
            },
            a: Matrix {
                root: root(1),
                transpose: false,
            },
            b: Matrix {
                root: root(2),
                transpose: false,
            },
            c: Matrix {
                root: root(3),
                transpose: false,
            },
            context: b"program/profile/run/operation-1".to_vec(),
        }
    }
    fn at(values: &[B], point: &[E]) -> E {
        let mut values = values.to_vec();
        values.resize(1 << point.len(), B::zero());
        crate::sumcheck_ext::eval_base_at_ext(&values, point)
    }
    #[test]
    fn matmul_views_reuse_physical_roots_for_both_transpose_modes() {
        let mut st = fixture();
        let a: Vec<_> = (1u64..=8).map(B::from).collect();
        let p = points(&st).unwrap();
        let inner = inner_statement(&st).unwrap();
        let k = [E::from(17u64), E::from(23u64)];
        let mut physical = k.to_vec();
        physical.extend(&p.row);
        physical.resize(pcs::MIN_VARIABLES, E::zero());
        assert_eq!(at(&a, &inner.a.point(&k).unwrap()), at(&a, &physical));
        st.a.transpose = true;
        let p = points(&st).unwrap();
        let inner = inner_statement(&st).unwrap();
        let mut physical = p.row.clone();
        physical.extend(k);
        physical.resize(pcs::MIN_VARIABLES, E::zero());
        assert_eq!(at(&a, &inner.a.point(&k).unwrap()), at(&a, &physical));
        assert!(ip::same_root(&inner.a.root, &st.a.root));
        assert!(ip::same_root(&inner.b.root, &st.b.root));
        assert!(ip::same_root(&inner.c, &st.c.root));
    }
    #[test]
    fn matmul_outer_challenges_bind_every_root_shape_layout_and_context() {
        let st = fixture();
        let original = points(&st).unwrap().row;
        for which in 0..3 {
            let mut changed = st.clone();
            let matrix = match which {
                0 => &mut changed.a,
                1 => &mut changed.b,
                _ => &mut changed.c,
            };
            matrix.root.commitment.root[0] ^= 1;
            assert_ne!(original, points(&changed).unwrap().row);
            let mut changed = st.clone();
            let matrix = match which {
                0 => &mut changed.a,
                1 => &mut changed.b,
                _ => &mut changed.c,
            };
            matrix.transpose = true;
            assert_ne!(original, points(&changed).unwrap().row);
        }
        let mut changed = st.clone();
        changed.context.push(0);
        assert_ne!(original, points(&changed).unwrap().row);
        let mut changed = st;
        changed.shape.log_n += 1;
        assert_ne!(original, points(&changed).unwrap().row);
    }
    #[test]
    fn matmul_statement_codec_is_canonical_bounded_and_hiding_only() {
        let st = fixture();
        let bytes = statement_to_bytes(&st);
        assert_eq!(
            statement_to_bytes(&statement_from_bytes(&bytes).unwrap()),
            bytes
        );
        let mut bad = bytes.clone();
        bad.push(0);
        assert!(statement_from_bytes(&bad).is_err());
        assert!(statement_from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut bad = st.clone();
        bad.a.root.commitment.hide = false;
        assert!(bad.validate().is_err());
        let mut bad = st.clone();
        bad.shape.log_k = 0;
        assert!(bad.validate().is_err());
        let mut bad = st.clone();
        bad.shape.log_m = usize::MAX;
        assert!(bad.validate().is_err());
        let mut bad = st;
        bad.context.resize(MAX_CONTEXT + 1, 0);
        assert!(bad.validate().is_err());
    }
    #[test]
    fn matmul_scalar_outer_axes_still_have_a_genuine_inner_relation() {
        let mut st = fixture();
        st.shape.log_m = 0;
        st.shape.log_n = 0;
        let inner = inner_statement(&st).unwrap();
        assert_eq!(inner.variables, 2);
        assert_eq!(inner.a.mapping.iter().filter(|x| x.is_none()).count(), 2);
        assert_eq!(inner.b.mapping.iter().filter(|x| x.is_none()).count(), 2);
        assert!(!inner.c_form.column.iter().all(|x| x.is_zero()));
        assert_eq!(inner.c_form.row[0], E::one());
    }
}
