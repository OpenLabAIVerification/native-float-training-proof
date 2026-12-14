//! Canonical private AdamW proof with raw binary32 gradient endpoints.
//!
//! The expected public statement is an approval input, not authority recovered
//! from a prover manifest. Its twelve roots hide raw words/moments and execution
//! proxies. The arithmetic/byte relation is rebuilt from ApprovedOptimizer;
//! no program, group map, numerical image or field-gradient decoder is supplied
//! by the prover. One packet covers one coordinate and exactly two updates.
use super::{argument, arithmetic::Wire};
use crate::adamw_native_private_pcs::{self as pcs, Root};
use crate::adamw_ssa::{
    Program,
    learning_rate_policy::LearningRatePolicy,
    native_optimizer_raw::{
        ApprovedOptimizer, CanonicalTemplate, NATIVE_OPTIMIZER_BOUNDARY_ROLES, RANGE_BYTES,
        UpdatedProxyKind,
    },
    private_recipe::LogicalTensorChunk,
};
use crate::hash_pcs::LigeroCommitment;
use std::collections::HashSet;
use zkml_verifier::wire::{self, Reader, WireError};

pub const ENDPOINTS: usize = RANGE_BYTES;
pub const MAX_STATEMENT_BYTES: usize = 4096;
pub const MAX_PROOF_BYTES: usize = argument::MAX_PROOF_BYTES + 32;
const STATEMENT_MAGIC: &[u8; 8] = b"PRAWOS01";
const PROOF_MAGIC: &[u8; 8] = b"PRAWOP01";
pub type Proof = argument::Proof;

#[derive(Clone)]
pub struct Statement {
    pub approved: ApprovedOptimizer,
    /// Canonical roles 0..12, omitting the internal range-bytes column. Raw
    /// gradients at 5/6 are FP32 bit encodings, never numerical field scalars.
    pub roots: Vec<Root>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Policy,
    Root,
    Circuit,
    Layout,
    Arithmetic,
}
impl Statement {
    pub fn validate(&self) -> Result<(), Error> {
        self.approved.context().map_err(|_| Error::Policy)?;
        if self.roots.len() != ENDPOINTS {
            return Err(Error::Root);
        }
        let mut seen = HashSet::new();
        for root in &self.roots {
            pcs::geometry(root).map_err(|_| Error::Root)?;
            if root.variables != pcs::MIN_VARIABLES || !seen.insert(root.commitment.root) {
                return Err(Error::Root);
            }
        }
        Ok(())
    }
}

/// The raw compiler includes a thirteenth range column for its older layout.
/// This generic argument constructs/authenticates that column itself. Requiring
/// exact equality before dropping it prevents byte membership from disappearing.
pub fn external_groups(
    program: &Program,
    groups: &[(String, Vec<Wire>)],
) -> Result<Vec<(String, Vec<Wire>)>, Error> {
    if groups.len() != NATIVE_OPTIMIZER_BOUNDARY_ROLES.len()
        || !groups
            .iter()
            .map(|(role, _)| role.as_str())
            .eq(NATIVE_OPTIMIZER_BOUNDARY_ROLES)
        || groups[RANGE_BYTES].1 != program.byte_queries
        || program.byte_queries.is_empty()
        || groups[..ENDPOINTS]
            .iter()
            .any(|(_, wires)| wires.len() != 1 || wires.iter().any(|&w| w >= program.wires))
    {
        return Err(Error::Layout);
    }
    Ok(groups[..ENDPOINTS].to_vec())
}
pub fn context(statement: &Statement) -> Result<Vec<u8>, Error> {
    statement.validate()?;
    let mut context = b"PRIVATE-TRAINING-RAW-FP32-ADAMW-GKR-v1\0".to_vec();
    context.extend(statement_to_bytes(statement));
    if context.len() > pcs::MAX_CONTEXT {
        return Err(Error::Policy);
    }
    Ok(context)
}
/// Dummy numerical assignments are discarded; only the approved equations and
/// maps are returned. Canonical reconstruction is independent of private words.
pub fn approved(statement: &Statement) -> Result<CanonicalTemplate, Error> {
    statement.validate()?;
    let template = statement.approved.rebuild().map_err(|_| Error::Circuit)?;
    let groups = external_groups(&template.program, &template.groups)?;
    Ok(CanonicalTemplate {
        program: template.program,
        groups,
        context: context(statement)?,
    })
}
pub fn verify(statement: &Statement, proof: &Proof) -> Result<(), Error> {
    let template = approved(statement)?;
    argument::verify(
        &template.program,
        &template.groups,
        &statement.roots,
        &template.context,
        proof,
    )
    .map_err(|_| Error::Arithmetic)
}

fn put_root(out: &mut Vec<u8>, root: &Root) {
    wire::put_usize(out, root.variables);
    wire::put_bool(out, root.commitment.hide);
    wire::put_arr32(out, &root.commitment.root);
}
fn get_root(reader: &mut Reader<'_>) -> Result<Root, WireError> {
    let variables = reader.usize()?;
    let hide = reader.bool()?;
    let root = Root {
        variables,
        commitment: LigeroCommitment::with_hiding(reader.arr32()?, hide),
    };
    pcs::geometry(&root).map_err(|_| WireError::NonCanonical)?;
    if variables != pcs::MIN_VARIABLES {
        return Err(WireError::NonCanonical);
    }
    Ok(root)
}
fn take_bytes<'a>(reader: &mut Reader<'a>, maximum: usize) -> Result<&'a [u8], WireError> {
    let len = reader.read_len()?;
    if len > maximum {
        return Err(WireError::BadLength);
    }
    reader.take(len)
}
fn word(reader: &mut Reader<'_>) -> Result<u32, WireError> {
    u32::try_from(reader.usize()?).map_err(|_| WireError::BadLength)
}
pub fn statement_to_bytes(statement: &Statement) -> Vec<u8> {
    let mut out = STATEMENT_MAGIC.to_vec();
    let policy = &statement.approved;
    wire::put_bytes(&mut out, policy.parameter.as_bytes());
    for n in [
        policy.local_len,
        policy.chunk.logical_tensor_len,
        policy.chunk.global_offset,
    ] {
        wire::put_usize(&mut out, n);
    }
    out.push(match policy.proxy_kind {
        UpdatedProxyKind::RepoFp8 => 0,
        UpdatedProxyKind::GainF20Rne => 1,
    });
    for digest in [&policy.run, &policy.profile, &policy.recipe_commitment] {
        wire::put_arr32(&mut out, digest);
    }
    for bits in policy.lr_policy.bounds().into_iter().flatten() {
        wire::put_usize(&mut out, bits as usize);
    }
    wire::put_len(&mut out, statement.roots.len());
    for root in &statement.roots {
        put_root(&mut out, root);
    }
    out
}
pub fn statement_from_bytes(bytes: &[u8]) -> Result<Statement, WireError> {
    if bytes.len() > MAX_STATEMENT_BYTES {
        return Err(WireError::BadLength);
    }
    let mut reader = Reader::new(bytes);
    if reader.take(8)? != STATEMENT_MAGIC {
        return Err(WireError::BadFraming);
    }
    let parameter = std::str::from_utf8(take_bytes(&mut reader, 128)?)
        .map_err(|_| WireError::NonCanonical)?
        .to_owned();
    let local_len = reader.usize()?;
    let chunk = LogicalTensorChunk {
        logical_tensor_len: reader.usize()?,
        global_offset: reader.usize()?,
    };
    let proxy_kind = match reader.take(1)?[0] {
        0 => UpdatedProxyKind::RepoFp8,
        1 => UpdatedProxyKind::GainF20Rne,
        _ => return Err(WireError::BadTag),
    };
    let run = reader.arr32()?;
    let profile = reader.arr32()?;
    let recipe_commitment = reader.arr32()?;
    let lr_policy = LearningRatePolicy::new([
        [word(&mut reader)?, word(&mut reader)?],
        [word(&mut reader)?, word(&mut reader)?],
    ])
    .map_err(|_| WireError::NonCanonical)?;
    let policy = ApprovedOptimizer::new(
        &parameter,
        local_len,
        chunk,
        proxy_kind,
        run,
        profile,
        recipe_commitment,
        lr_policy,
    )
    .map_err(|_| WireError::NonCanonical)?;
    let len = reader.read_len()?;
    if len != ENDPOINTS {
        return Err(WireError::BadLength);
    }
    let roots = (0..len)
        .map(|_| get_root(&mut reader))
        .collect::<Result<Vec<_>, _>>()?;
    reader.finish()?;
    let statement = Statement {
        approved: policy,
        roots,
    };
    statement.validate().map_err(|_| WireError::NonCanonical)?;
    Ok(statement)
}
pub fn proof_to_bytes(proof: &Proof) -> Vec<u8> {
    let mut out = PROOF_MAGIC.to_vec();
    wire::put_bytes(&mut out, &argument::proof_to_bytes(proof));
    out
}
pub fn proof_from_bytes(bytes: &[u8]) -> Result<Proof, WireError> {
    if bytes.len() > MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    let mut reader = Reader::new(bytes);
    if reader.take(8)? != PROOF_MAGIC {
        return Err(WireError::BadFraming);
    }
    let proof = argument::proof_from_bytes(take_bytes(&mut reader, argument::MAX_PROOF_BYTES)?)?;
    reader.finish()?;
    Ok(proof)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn policy() -> ApprovedOptimizer {
        ApprovedOptimizer::new(
            "embedding",
            1,
            LogicalTensorChunk::full(16),
            UpdatedProxyKind::RepoFp8,
            [1; 32],
            [2; 32],
            [3; 32],
            LearningRatePolicy::new([[0x3980_0000, 0x3b80_0000]; 2]).unwrap(),
        )
        .unwrap()
    }
    fn statement() -> Statement {
        Statement {
            approved: policy(),
            roots: (0..ENDPOINTS)
                .map(|i| Root {
                    variables: pcs::MIN_VARIABLES,
                    commitment: LigeroCommitment::with_hiding([i as u8 + 1; 32], true),
                })
                .collect(),
        }
    }
    #[test]
    fn raw_optimizer_rebuilds_exact_roles_and_keeps_byte_membership_internal() {
        let st = statement();
        let raw = st.approved.rebuild().unwrap();
        assert_eq!(raw.groups.len(), ENDPOINTS + 1);
        let template = approved(&st).unwrap();
        assert_eq!(template.groups.len(), ENDPOINTS);
        assert!(
            template
                .groups
                .iter()
                .all(|(role, _)| role != "range-bytes")
        );
        assert!(!template.program.byte_queries.is_empty());
        let mut wrong = raw.groups.clone();
        wrong[5].0 = "numeric-rounded-g1".into();
        assert!(external_groups(&raw.program, &wrong).is_err());
        let mut wrong = raw.groups.clone();
        wrong.swap(5, 6);
        assert!(external_groups(&raw.program, &wrong).is_err());
        let mut wrong = raw.groups.clone();
        wrong[RANGE_BYTES].1.pop();
        assert!(external_groups(&raw.program, &wrong).is_err());
        let mut wrong = raw.groups.clone();
        wrong.pop();
        assert!(external_groups(&raw.program, &wrong).is_err());
    }
    #[test]
    fn raw_optimizer_statement_codec_binds_all_policy_fields_and_rejects_old_formats() {
        let st = statement();
        let bytes = statement_to_bytes(&st);
        let decoded = statement_from_bytes(&bytes).unwrap();
        assert_eq!(statement_to_bytes(&decoded), bytes);
        assert_eq!(decoded.approved, st.approved);
        let expected = context(&st).unwrap();
        for field in 0..6 {
            let mut changed = st.clone();
            match field {
                0 => changed.approved.run[0] ^= 1,
                1 => changed.approved.profile[0] ^= 1,
                2 => changed.approved.recipe_commitment[0] ^= 1,
                3 => changed.approved.chunk.global_offset = 1,
                4 => changed.roots[5].commitment.root[0] ^= 0x40,
                _ => {
                    changed.approved.lr_policy =
                        LearningRatePolicy::new([[0x3900_0000, 0x3b80_0000]; 2]).unwrap()
                }
            }
            assert_ne!(context(&changed).unwrap(), expected);
        }
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(statement_from_bytes(&trailing).is_err());
        assert!(statement_from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut old = bytes;
        old[..8].copy_from_slice(b"PSTEPS04");
        assert!(statement_from_bytes(&old).is_err());
    }
    #[test]
    fn raw_optimizer_rejects_wrong_geometry_duplicate_roots_and_non_scalar_policy() {
        let mut st = statement();
        st.roots[0].commitment.hide = false;
        assert!(st.validate().is_err());
        let mut st = statement();
        st.roots[0] = st.roots[1].clone();
        assert!(st.validate().is_err());
        let mut st = statement();
        st.roots[0].variables += 1;
        assert!(st.validate().is_err());
        let mut st = statement();
        st.approved.local_len = 2;
        assert!(st.validate().is_err());
    }
}
