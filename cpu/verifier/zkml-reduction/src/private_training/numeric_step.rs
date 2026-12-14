//! Authenticate existing provisional CPU forward leaves for the numeric pipeline.
//!
//! This statement proves the SAME bounded field/fixed-point training equations
//! as `step`, plus one private packed commitment to canonical forward-leaf wire
//! views. It neither proves their numeric bounds/conversions nor replaces the
//! existing backward with IEEE arithmetic. Those are separate composed checks.
//! In particular, no stock GPU or complete IEEE forward claim follows here.
use super::{argument, arithmetic, fp32_backward, step, step_circuit as circuit};
use crate::adamw_native_private_pcs::{self as pcs, Root};
use crate::goldilocks::Goldilocks as B;
use crate::hash_pcs::LigeroCommitment;
use zkml_verifier::wire::{self, Reader, WireError};

pub const ANCHOR_COUNT: usize = 352;
pub const ANCHOR_ROLE: &str = "forward-anchors";
pub const MAX_STATEMENT_BYTES: usize = step::MAX_STATEMENT_BYTES + 128;
pub const MAX_PROOF_BYTES: usize = argument::MAX_PROOF_BYTES + 32;
#[derive(Clone)]
pub struct Statement {
    pub base: step::Statement,
    pub anchors: Root,
    pub recipe_sha256: [u8; 32],
}
pub type Proof = argument::Proof;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Profile,
    Recipe,
    Anchor,
    Context,
    Circuit,
    Proof,
}
/// The source manifest is verifier-owned, including every name, length, offset,
/// conversion kind and downstream operation schedule. No manifest is read from
/// a prover file. Its bounds are metadata here, not yet proven value predicates.
pub fn recipe_for_profile(profile: &circuit::Profile) -> Result<fp32_backward::Recipe, Error> {
    let recipe = fp32_backward::build(profile).map_err(|_| Error::Profile)?;
    let mut end = 0usize;
    for source in &recipe.sources {
        if source.offset != end || source.len == 0 {
            return Err(Error::Recipe);
        }
        end = end.checked_add(source.len).ok_or(Error::Recipe)?;
    }
    if end != ANCHOR_COUNT {
        return Err(Error::Recipe);
    }
    Ok(recipe)
}
/// Canonical views of the original constrained wires. Repeated source values
/// retain their actual wire identities; there is no new free witness collector.
pub fn anchor_wires(
    profile: &circuit::Profile,
    compiled: &circuit::Compiled,
) -> Result<Vec<arithmetic::Wire>, Error> {
    let recipe = recipe_for_profile(profile)?;
    let mut out = Vec::with_capacity(ANCHOR_COUNT);
    for source in recipe.sources {
        let wires = compiled
            .forward_anchors
            .get(&source.name)
            .ok_or(Error::Anchor)?;
        if out.len() != source.offset
            || wires.len() != source.len
            || wires
                .iter()
                .any(|&wire| wire >= compiled.circuit.program.wires)
        {
            return Err(Error::Anchor);
        }
        out.extend_from_slice(wires);
    }
    if out.len() != ANCHOR_COUNT {
        return Err(Error::Anchor);
    }
    Ok(out)
}
/// Witness convenience only. Cryptographic authentication comes from the
/// canonical port-read and PCS proofs, not from returning this vector.
pub fn anchor_values(
    profile: &circuit::Profile,
    compiled: &circuit::Compiled,
) -> Result<Vec<B>, Error> {
    anchor_wires(profile, compiled)?
        .into_iter()
        .map(|wire| {
            compiled
                .circuit
                .witness
                .get(wire)
                .copied()
                .ok_or(Error::Anchor)
        })
        .collect()
}
pub fn groups_for_compiled(
    profile: &circuit::Profile,
    compiled: &circuit::Compiled,
) -> Result<Vec<(String, Vec<arithmetic::Wire>)>, Error> {
    let mut groups = compiled.groups.clone();
    if groups.len() != 24 || groups.iter().any(|(name, _)| name == ANCHOR_ROLE) {
        return Err(Error::Profile);
    }
    groups.push((ANCHOR_ROLE.into(), anchor_wires(profile, compiled)?));
    Ok(groups)
}
impl Statement {
    pub fn validate(&self) -> Result<(), Error> {
        self.base.validate().map_err(|_| Error::Profile)?;
        let recipe = recipe_for_profile(&self.base.profile)?;
        if self.recipe_sha256 != recipe.digest().map_err(|_| Error::Recipe)? {
            return Err(Error::Recipe);
        }
        if self.base.roots.len() != 24
            || self.anchors.variables != pcs::MIN_VARIABLES
            || pcs::geometry(&self.anchors).is_err()
            || self
                .base
                .roots
                .iter()
                .any(|root| root.commitment.root == self.anchors.commitment.root)
        {
            return Err(Error::Anchor);
        }
        Ok(())
    }
}
pub fn context(st: &Statement) -> Result<Vec<u8>, Error> {
    st.validate()?;
    let mut out = b"PRIVATE-CPU-AUTHENTICATED-FORWARD-ANCHORS-S4-D4-F2-V4-v1\0".to_vec();
    out.extend(statement_to_bytes(st));
    if out.len() > pcs::MAX_CONTEXT {
        return Err(Error::Context);
    }
    Ok(out)
}
pub fn approved(
    st: &Statement,
) -> Result<(arithmetic::Circuit, Vec<(String, Vec<arithmetic::Wire>)>), Error> {
    st.validate()?;
    let dummy = circuit::Trace::dummy(&st.base.profile).map_err(|_| Error::Circuit)?;
    let compiled = circuit::compile(&st.base.profile, &dummy).map_err(|_| Error::Circuit)?;
    let groups = groups_for_compiled(&st.base.profile, &compiled)?;
    Ok((compiled.circuit, groups))
}
pub fn verify(st: &Statement, proof: &Proof) -> Result<(), Error> {
    let context = context(st)?;
    let (circuit, groups) = approved(st)?;
    let mut roots = st.base.roots.clone();
    roots.push(st.anchors.clone());
    argument::verify(&circuit.program, &groups, &roots, &context, proof).map_err(|_| Error::Proof)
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
fn take_bytes<'a>(r: &mut Reader<'a>, maximum: usize) -> Result<&'a [u8], WireError> {
    let len = r.read_len()?;
    if len > maximum || len > r.remaining() {
        return Err(WireError::BadLength);
    }
    r.take(len)
}
pub fn statement_to_bytes(st: &Statement) -> Vec<u8> {
    let mut out = b"PNUMSS01".to_vec();
    wire::put_bytes(&mut out, &step::statement_to_bytes(&st.base));
    wire::put_arr32(&mut out, &st.recipe_sha256);
    put_root(&mut out, &st.anchors);
    out
}
pub fn statement_from_bytes(data: &[u8]) -> Result<Statement, WireError> {
    if data.len() > MAX_STATEMENT_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(data);
    if r.take(8)? != b"PNUMSS01" {
        return Err(WireError::BadFraming);
    }
    let base = step::statement_from_bytes(take_bytes(&mut r, step::MAX_STATEMENT_BYTES)?)?;
    let recipe_sha256 = r.arr32()?;
    let anchors = get_root(&mut r)?;
    r.finish()?;
    let st = Statement {
        base,
        anchors,
        recipe_sha256,
    };
    st.validate().map_err(|_| WireError::NonCanonical)?;
    Ok(st)
}
pub fn proof_to_bytes(proof: &Proof) -> Vec<u8> {
    let mut out = b"PNUMSP01".to_vec();
    wire::put_bytes(&mut out, &argument::proof_to_bytes(proof));
    out
}
pub fn proof_from_bytes(data: &[u8]) -> Result<Proof, WireError> {
    if data.len() > MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(data);
    if r.take(8)? != b"PNUMSP01" {
        return Err(WireError::BadFraming);
    }
    let proof = argument::proof_from_bytes(take_bytes(&mut r, argument::MAX_PROOF_BYTES)?)?;
    r.finish()?;
    Ok(proof)
}

#[cfg(test)]
mod tests {
    //! Structural/canonical-map checks, not cryptographic proof acceptance.
    use super::super::{
        attention_circuit as a, head_probability_circuit as hp, loss_circuit as loss,
        mlp_circuit as m, norm_circuit as n, token_binding_circuit::LabelRule,
    };
    use super::*;
    use ark_ff::Zero;
    fn profile() -> circuit::Profile {
        circuit::Profile {
            attention: a::Profile {
                sequence: 4,
                features: 4,
                n1_frac: 10,
                rope_out_frac: 21,
                v_pre_frac: 12,
                requant_frac: 13,
                attn_frac: 20,
                head_domain: true,
                rope: crate::rope::RopeConfig::llama(2, 2, 0),
            },
            mlp: m::Profile {
                sequence: 4,
                width: 4,
                ff: 2,
                private_h_scales: true,
                gate_frac: 20,
                h_frac: 25,
                h_operand_frac: 0,
                h_block: 8,
                h_block_fracs: vec![],
                x2_frac: 10,
                out_frac: 4,
                out_shift: 0,
                x3_frac: 12,
            },
            norms: std::array::from_fn(|i| n::Profile {
                rows: 4,
                trainable_gains: true,
                params: crate::stark::norm::RmsNormParams {
                    n_col: 2,
                    in_frac: [4, 10, 10][i],
                    r_frac: [6, 6, 7][i],
                    eps_magnitude: 1,
                    accuracy_bits: 8,
                },
            }),
            probability: hp::Profile {
                sequence: 4,
                logical_vocab: 4,
                storage_vocab: 4,
                config: crate::wide_exp::WideExpConfig {
                    digit_bits: 8,
                    num_digits: 4,
                    frac_bits: 21,
                    out_frac_bits: 30,
                },
            },
            loss: loss::Profile {
                sequence: 4,
                vocab: 4,
                label_rule: LabelRule::ShiftedNextToken,
            },
        }
    }
    fn root(tag: u8) -> Root {
        Root {
            variables: pcs::MIN_VARIABLES,
            commitment: LigeroCommitment::with_hiding([tag; 32], true),
        }
    }
    fn statement() -> Statement {
        let profile = profile();
        let recipe_sha256 = recipe_for_profile(&profile).unwrap().digest().unwrap();
        Statement {
            base: step::Statement {
                profile,
                context: b"anchor-test".to_vec(),
                roots: (1..=24).map(root).collect(),
            },
            anchors: root(99),
            recipe_sha256,
        }
    }
    #[test]
    fn sources_authenticate_existing_wires_with_original_base_program_unchanged() {
        let st = statement();
        let dummy = circuit::Trace::dummy(&st.base.profile).unwrap();
        let compiled = circuit::compile(&st.base.profile, &dummy).unwrap();
        let original = step::approved(&st.base).unwrap();
        let groups = groups_for_compiled(&st.base.profile, &compiled).unwrap();
        assert_eq!(compiled.circuit.program, original.0.program);
        assert_eq!(&groups[..24], original.1.as_slice());
        assert_eq!(groups.len(), 25);
        assert_eq!(groups[24].0, ANCHOR_ROLE);
        assert_eq!(groups[24].1.len(), ANCHOR_COUNT);
        let recipe = recipe_for_profile(&st.base.profile).unwrap();
        let fields = anchor_values(&st.base.profile, &compiled).unwrap();
        for source in &recipe.sources {
            let ids = &compiled.forward_anchors[&source.name];
            assert_eq!(
                &groups[24].1[source.offset..source.offset + source.len],
                ids
            );
            for (j, &id) in ids.iter().enumerate() {
                assert_eq!(fields[source.offset + j], compiled.circuit.witness[id]);
            }
        }
        assert_eq!(
            compiled.forward_anchors["norm-attention/x"],
            compiled.nodes["x0"]
        );
        assert_eq!(compiled.forward_anchors["norm-mlp/y"], compiled.nodes["n2"]);
        assert_eq!(
            compiled.forward_anchors["norm-head/y"],
            compiled.nodes["nf"]
        );
        assert_eq!(
            compiled.forward_anchors["mlp/h-operand"],
            compiled.nodes["h-operand"]
        );
        let rebuilt = approved(&st).unwrap();
        assert_eq!(rebuilt.0.program, compiled.circuit.program);
        assert_eq!(rebuilt.1, groups);
    }
    #[test]
    fn selectors_reuse_actual_hidden_token_boolean_gather_wires() {
        let p = profile();
        let mut trace = circuit::Trace::dummy(&p).unwrap();
        trace.tokens = vec![B::from(1u64), B::from(2u64), B::from(1u64), B::zero()];
        let compiled = circuit::compile(&p, &trace).unwrap();
        let selectors = &compiled.forward_anchors["tokens/selectors"];
        let embedding = &compiled.nodes["embedding"];
        assert_eq!(selectors.len(), 16);
        for i in 0..4 {
            for v in 0..4 {
                let wire = selectors[i * 4 + v];
                assert_eq!(
                    compiled.circuit.witness[wire],
                    B::from(u64::from(trace.tokens[i] == B::from(v as u64)))
                );
                assert!(
                    compiled
                        .circuit
                        .program
                        .mul
                        .iter()
                        .any(|gate| gate.left == wire && gate.right == wire && gate.out == wire)
                );
                assert!(
                    compiled
                        .circuit
                        .program
                        .mul
                        .iter()
                        .any(|gate| gate.left == wire && gate.right == embedding[v * 4])
                );
            }
        }
        let zeros = circuit::compile(&p, &circuit::Trace::dummy(&p).unwrap()).unwrap();
        assert_eq!(compiled.circuit.program, zeros.circuit.program);
        assert_eq!(
            anchor_wires(&p, &compiled).unwrap(),
            anchor_wires(&p, &zeros).unwrap()
        );
    }
    #[test]
    fn missing_short_or_out_of_bounds_anchor_maps_reject() {
        let p = profile();
        let mut compiled = circuit::compile(&p, &circuit::Trace::dummy(&p).unwrap()).unwrap();
        let original = compiled.forward_anchors.remove("attention/q").unwrap();
        assert!(matches!(anchor_wires(&p, &compiled), Err(Error::Anchor)));
        compiled
            .forward_anchors
            .insert("attention/q".into(), original[..15].to_vec());
        assert!(matches!(anchor_wires(&p, &compiled), Err(Error::Anchor)));
        let mut invalid = original;
        invalid[0] = compiled.circuit.program.wires;
        compiled
            .forward_anchors
            .insert("attention/q".into(), invalid);
        assert!(matches!(anchor_wires(&p, &compiled), Err(Error::Anchor)));
    }
    #[test]
    fn statement_codec_pins_manifest_profile_root_and_context() {
        let st = statement();
        st.validate().unwrap();
        let bytes = statement_to_bytes(&st);
        let decoded = statement_from_bytes(&bytes).unwrap();
        assert_eq!(statement_to_bytes(&decoded), bytes);
        let mut trailing = bytes;
        trailing.push(0);
        assert!(statement_from_bytes(&trailing).is_err());
        let mut wrong = st.clone();
        wrong.recipe_sha256[0] ^= 1;
        assert_eq!(wrong.validate(), Err(Error::Recipe));
        let mut wrong = st.clone();
        wrong.anchors = wrong.base.roots[0].clone();
        assert_eq!(wrong.validate(), Err(Error::Anchor));
        let mut wrong = st.clone();
        wrong.anchors = root(100);
        assert_ne!(context(&st).unwrap(), context(&wrong).unwrap());
        let mut wrong = st.clone();
        wrong.base.context.push(1);
        assert_ne!(context(&st).unwrap(), context(&wrong).unwrap());
        let mut wrong = st;
        wrong.base.profile.loss.label_rule = LabelRule::RowAligned;
        assert!(wrong.validate().is_err());
    }
}
