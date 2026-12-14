//! Selected per-operation FP32 gradient, joined to one full forward-leaf image.
//!
//! StageA uses two canonical176-source packets to prove bounded FIELD sources
//! -> raw FP32 words. Both packets bind the SAME352-element field/input roots.
//! StageB proves the canonical selected gradient and reads that SAME word root.
//! Neither stage
//! authenticates the forward computation by itself; the enclosing verifier
//! must require `anchor`/profile/recipe identity with a verified `numeric_step`.
//! Conservative source bounds in fp32_backward also supply the documented
//! no-wrap argument for derived norm/up leaves. No stock GPU claim follows.
use super::{
    argument, arithmetic, fp32_backward as recipe,
    fp32_graph::{Graph, Node},
    step, step_circuit,
};
use crate::adamw_native_private_pcs::{self as pcs, Root};
use crate::adamw_ssa::native_numeric::{self, SourceProfile};
use crate::goldilocks::Goldilocks as B;
use crate::hash_pcs::LigeroCommitment;
use ark_ff::{One, PrimeField};
use sha2::{Digest, Sha256};
use zkml_verifier::wire::{self, Reader, WireError};
pub const MAX_CONTEXT: usize = 1024;
pub const MAX_STATEMENT_BYTES: usize = step::MAX_STATEMENT_BYTES + MAX_CONTEXT + 256;
pub const SOURCE_COUNT: usize = 352;
pub const CONVERSION_PARTS: usize = 2;
pub const SOURCES_PER_PART: usize = SOURCE_COUNT / CONVERSION_PARTS;
pub const MAX_PROOF_BYTES: usize = (CONVERSION_PARTS + 1) * argument::MAX_PROOF_BYTES + 128;
const STATEMENT_MAGIC: &[u8; 8] = b"PNGRDS02";
const PROOF_MAGIC: &[u8; 8] = b"PNGRDP02";
#[derive(Clone)]
pub struct Statement {
    pub profile: step_circuit::Profile,
    pub selected_role: usize,
    pub coordinate: usize,
    pub anchor: Root,
    pub raw_inputs: Root,
    pub result: Root,
    pub context: Vec<u8>,
    pub recipe_sha256: [u8; 32],
}
#[derive(Clone)]
pub struct Proof {
    /// Exactly two verifier-owned contiguous partitions cover every source.
    pub conversion: Vec<argument::Proof>,
    pub backward: argument::Proof,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Profile,
    Selection,
    Recipe,
    Context,
    Root,
    Graph,
    Conversion,
    Backward,
}
pub struct Approved {
    pub recipe: recipe::Recipe,
    pub selected_graph: Graph,
    pub source_profiles: Vec<SourceProfile>,
}
impl Statement {
    pub fn validate(&self) -> Result<(), Error> {
        let r = recipe::build(&self.profile).map_err(|_| Error::Profile)?;
        if self.selected_role >= r.gradients.len()
            || self.coordinate >= r.gradients[self.selected_role].len
        {
            return Err(Error::Selection);
        }
        if self.recipe_sha256 != r.digest().map_err(|_| Error::Recipe)? {
            return Err(Error::Recipe);
        }
        if self.context.is_empty() || self.context.len() > MAX_CONTEXT {
            return Err(Error::Context);
        }
        let roots = [&self.anchor, &self.raw_inputs, &self.result];
        for (i, root) in roots.iter().enumerate() {
            pcs::geometry(root).map_err(|_| Error::Root)?;
            if root.variables != pcs::MIN_VARIABLES
                || roots[..i]
                    .iter()
                    .any(|old| old.commitment.root == root.commitment.root)
            {
                return Err(Error::Root);
            }
        }
        Ok(())
    }
}
/// Profiles are inferred ONLY from the verifier-owned named source recipe.
pub fn source_profiles(r: &recipe::Recipe) -> Result<Vec<SourceProfile>, Error> {
    let mut profiles = Vec::with_capacity(r.graph.input_len);
    for spec in &r.sources {
        if profiles.len() != spec.offset {
            return Err(Error::Recipe);
        }
        let profile = match spec.kind {
            recipe::SourceKind::Fp8 => SourceProfile {
                fraction: 9,
                magnitude_bits: 18,
            },
            recipe::SourceKind::ExactDyadic { frac, bits } => SourceProfile {
                fraction: frac,
                magnitude_bits: bits as usize,
            },
        };
        if profile.fraction > 149 || !(1..=55).contains(&profile.magnitude_bits) {
            return Err(Error::Recipe);
        }
        profiles.extend(std::iter::repeat(profile).take(spec.len));
    }
    if profiles.len() != r.graph.input_len || profiles.len() != SOURCE_COUNT {
        return Err(Error::Recipe);
    }
    Ok(profiles)
}
/// Prune operations, NEVER the shared input commitment. Restore every original
/// input ID before compiling; unneeded inputs remain constrained finite words.
pub fn expanded_graph(r: &recipe::Recipe, role: usize, coordinate: usize) -> Result<Graph, Error> {
    let output = *r
        .gradients
        .get(role)
        .and_then(|g| g.nodes.get(coordinate))
        .ok_or(Error::Selection)?;
    let sub = r.graph.subgraph(&[output]).map_err(|_| Error::Graph)?;
    let mut graph = Graph::new(r.graph.input_len);
    let mut mapping = vec![usize::MAX; sub.graph.nodes.len()];
    for (local, &global) in sub.input_indices.iter().enumerate() {
        mapping[local] = global;
    }
    for (local, node) in sub.graph.nodes.iter().enumerate().skip(sub.graph.input_len) {
        mapping[local] = graph
            .append_node_remapped(*node, &mapping)
            .map_err(|_| Error::Graph)?;
    }
    graph.outputs = sub
        .graph
        .outputs
        .iter()
        .map(|&node| mapping[node])
        .collect();
    graph.validate().map_err(|_| Error::Graph)?;
    Ok(graph)
}
pub fn approved(st: &Statement) -> Result<Approved, Error> {
    st.validate()?;
    let r = recipe::build(&st.profile).map_err(|_| Error::Profile)?;
    let profiles = source_profiles(&r)?;
    let graph = expanded_graph(&r, st.selected_role, st.coordinate)?;
    Ok(Approved {
        recipe: r,
        selected_graph: graph,
        source_profiles: profiles,
    })
}
pub fn conversion_circuit(
    profiles: &[SourceProfile],
    fields: &[u64],
    words: &[u32],
    part: usize,
) -> Result<(arithmetic::Circuit, Vec<(String, Vec<usize>)>), Error> {
    if profiles.len() != SOURCE_COUNT
        || fields.len() != SOURCE_COUNT
        || words.len() != SOURCE_COUNT
        || part >= CONVERSION_PARTS
        || fields.iter().any(|&value| value >= B::MODULUS.0[0])
    {
        return Err(Error::Conversion);
    }
    let start = part * SOURCES_PER_PART;
    let end = start + SOURCES_PER_PART;
    let converted = native_numeric::compile_source_conversions(
        &profiles[start..end],
        &fields[start..end],
        &words[start..end],
    )
    .map_err(|_| Error::Conversion)?;
    let mut c = arithmetic::Circuit {
        witness: converted.circuit.witness,
        program: converted.circuit.program,
    };
    // The whole endpoint vectors are present in every packet. Only this
    // packet's fixed partition is constrained to its conversion wires; the
    // independent verifier requires both disjoint partitions exactly once.
    let full_fields = fields
        .iter()
        .map(|&v| c.alloc(B::from(v)))
        .collect::<Vec<_>>();
    let full_words = words
        .iter()
        .map(|&v| c.alloc(B::from(v)))
        .collect::<Vec<_>>();
    for (local, global) in (start..end).enumerate() {
        c.assert_zero(vec![
            (full_fields[global], B::one()),
            (converted.source_fields[local], -B::one()),
        ]);
        c.assert_zero(vec![
            (full_words[global], B::one()),
            (converted.words[local].raw, -B::one()),
        ]);
    }
    let groups = vec![
        ("forward-anchor-fields".into(), full_fields),
        ("raw-fp32-forward-inputs".into(), full_words),
    ];
    Ok((c, groups))
}
pub fn backward_circuit(
    graph: &Graph,
    inputs: &[u32],
) -> Result<(arithmetic::Circuit, Vec<(String, Vec<usize>)>), Error> {
    let c = graph.compile(inputs).map_err(|_| Error::Graph)?;
    let groups = vec![
        (
            "raw-fp32-forward-inputs".into(),
            c.input_words.iter().map(|w| w.raw).collect(),
        ),
        (
            "selected-fp32-gradient".into(),
            c.output_words.iter().map(|w| w.raw).collect(),
        ),
    ];
    Ok((c.circuit, groups))
}
pub fn stage_context(st: &Statement, stage: usize) -> Result<Vec<u8>, Error> {
    if stage > 1 {
        return Err(Error::Context);
    }
    st.validate()?;
    let r = recipe::build(&st.profile).map_err(|_| Error::Profile)?;
    let mut h = Sha256::new();
    h.update(b"PRIVATE-NUMERICAL-GRADIENT-TWO-STAGE-v2\0");
    h.update([stage as u8]);
    h.update((CONVERSION_PARTS as u64).to_le_bytes());
    h.update((SOURCES_PER_PART as u64).to_le_bytes());
    h.update(statement_to_bytes(st));
    let g = &r.gradients[st.selected_role];
    h.update((g.name.len() as u64).to_le_bytes());
    h.update(g.name.as_bytes());
    h.update((g.nodes[st.coordinate] as u64).to_le_bytes());
    h.update(r.graph.digest().map_err(|_| Error::Graph)?);
    Ok(h.finalize().to_vec())
}
/// Bind one of the two mandatory conversion partitions, including its exact
/// source interval. It cannot be substituted for the other conversion packet
/// or for the selected backward packet.
pub fn conversion_context(st: &Statement, part: usize) -> Result<Vec<u8>, Error> {
    if part >= CONVERSION_PARTS {
        return Err(Error::Context);
    }
    let mut h = Sha256::new();
    h.update(b"PRIVATE-NUMERICAL-GRADIENT-CONVERSION-PART-v2\0");
    h.update(stage_context(st, 0)?);
    for n in [part, part * SOURCES_PER_PART, (part + 1) * SOURCES_PER_PART] {
        h.update((n as u64).to_le_bytes());
    }
    Ok(h.finalize().to_vec())
}
pub fn verify(st: &Statement, p: &Proof) -> Result<(), Error> {
    let a = approved(st)?;
    if p.conversion.len() != CONVERSION_PARTS {
        return Err(Error::Conversion);
    }
    let conversion_targets = [st.anchor.clone(), st.raw_inputs.clone()];
    let backward_targets = [st.raw_inputs.clone(), st.result.clone()];
    let mut inventory = p
        .conversion
        .iter()
        .map(|packet| (packet, conversion_targets.as_slice()))
        .collect::<Vec<_>>();
    inventory.push((&p.backward, backward_targets.as_slice()));
    super::argument_root_policy::validate_composition(&inventory).map_err(|_| Error::Root)?;
    let dummy = vec![0; a.recipe.graph.input_len];
    for part in 0..CONVERSION_PARTS {
        let (c, groups) =
            conversion_circuit(&a.source_profiles, &vec![0; dummy.len()], &dummy, part)?;
        argument::verify(
            &c.program,
            &groups,
            &[st.anchor.clone(), st.raw_inputs.clone()],
            &conversion_context(st, part)?,
            &p.conversion[part],
        )
        .map_err(|_| Error::Conversion)?;
    }
    let (c, groups) = backward_circuit(&a.selected_graph, &dummy)?;
    argument::verify(
        &c.program,
        &groups,
        &[st.raw_inputs.clone(), st.result.clone()],
        &stage_context(st, 1)?,
        &p.backward,
    )
    .map_err(|_| Error::Backward)
}
fn profile_bytes(p: &step_circuit::Profile) -> Vec<u8> {
    let root = Root {
        variables: pcs::MIN_VARIABLES,
        commitment: LigeroCommitment::with_hiding([0; 32], true),
    };
    step::statement_to_bytes(&step::Statement {
        profile: p.clone(),
        context: vec![],
        roots: vec![root; 24],
    })
}
fn put_root(out: &mut Vec<u8>, root: &Root) {
    wire::put_usize(out, root.variables);
    wire::put_bool(out, root.commitment.hide);
    wire::put_arr32(out, &root.commitment.root);
}
fn bounded<'a>(r: &mut Reader<'a>, maximum: usize) -> Result<&'a [u8], WireError> {
    let n = r.read_len()?;
    if n > maximum || n > r.remaining() {
        return Err(WireError::BadLength);
    }
    r.take(n)
}
pub fn statement_to_bytes(st: &Statement) -> Vec<u8> {
    let mut out = STATEMENT_MAGIC.to_vec();
    wire::put_bytes(&mut out, &profile_bytes(&st.profile));
    wire::put_usize(&mut out, st.selected_role);
    wire::put_usize(&mut out, st.coordinate);
    for root in [&st.anchor, &st.raw_inputs, &st.result] {
        put_root(&mut out, root);
    }
    wire::put_bytes(&mut out, &st.context);
    wire::put_arr32(&mut out, &st.recipe_sha256);
    out
}
pub fn statement_from_bytes(data: &[u8]) -> Result<Statement, WireError> {
    if data.len() > MAX_STATEMENT_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(data);
    if r.take(8)? != STATEMENT_MAGIC {
        return Err(WireError::BadFraming);
    }
    let blob = bounded(&mut r, step::MAX_STATEMENT_BYTES)?;
    let embedded = step::statement_from_bytes(blob)?;
    if blob != profile_bytes(&embedded.profile) {
        return Err(WireError::NonCanonical);
    }
    let selected_role = r.usize()?;
    let coordinate = r.usize()?;
    let mut read_root = || -> Result<Root, WireError> {
        let variables = r.usize()?;
        let hide = r.bool()?;
        Ok(Root {
            variables,
            commitment: LigeroCommitment::with_hiding(r.arr32()?, hide),
        })
    };
    let anchor = read_root()?;
    let raw_inputs = read_root()?;
    let result = read_root()?;
    let context = bounded(&mut r, MAX_CONTEXT)?.to_vec();
    let recipe_sha256 = r.arr32()?;
    r.finish()?;
    let st = Statement {
        profile: embedded.profile,
        selected_role,
        coordinate,
        anchor,
        raw_inputs,
        result,
        context,
        recipe_sha256,
    };
    st.validate().map_err(|_| WireError::NonCanonical)?;
    Ok(st)
}
pub fn proof_to_bytes(p: &Proof) -> Vec<u8> {
    let mut out = PROOF_MAGIC.to_vec();
    wire::put_len(&mut out, p.conversion.len());
    for conversion in &p.conversion {
        wire::put_bytes(&mut out, &argument::proof_to_bytes(conversion));
    }
    wire::put_bytes(&mut out, &argument::proof_to_bytes(&p.backward));
    out
}
pub fn proof_from_bytes(data: &[u8]) -> Result<Proof, WireError> {
    if data.len() > MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(data);
    if r.take(8)? != PROOF_MAGIC {
        return Err(WireError::BadFraming);
    }
    if r.read_len()? != CONVERSION_PARTS {
        return Err(WireError::BadLength);
    }
    let conversion = (0..CONVERSION_PARTS)
        .map(|_| argument::proof_from_bytes(bounded(&mut r, argument::MAX_PROOF_BYTES)?))
        .collect::<Result<Vec<_>, _>>()?;
    let backward = argument::proof_from_bytes(bounded(&mut r, argument::MAX_PROOF_BYTES)?)?;
    r.finish()?;
    Ok(Proof {
        conversion,
        backward,
    })
}

#[cfg(test)]
mod tests {
    use super::super::{
        attention_circuit as a, head_probability_circuit as hp, loss_circuit as loss,
        mlp_circuit as m, norm_circuit as n, token_binding_circuit::LabelRule,
    };
    use super::*;
    fn profile() -> step_circuit::Profile {
        step_circuit::Profile {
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
        let recipe_sha256 = recipe::build(&profile).unwrap().digest().unwrap();
        Statement {
            profile,
            selected_role: 10,
            coordinate: 0,
            anchor: root(1),
            raw_inputs: root(2),
            result: root(3),
            context: b"selected-gradient-host-policy-test".to_vec(),
            recipe_sha256,
        }
    }
    #[test]
    fn pruned_gradient_preserves_all_raw_inputs_and_matches_full_recipe() {
        let st = statement();
        let a = approved(&st).unwrap();
        assert_eq!(a.selected_graph.input_len, 352);
        assert_eq!(a.selected_graph.outputs.len(), 1);
        assert!(a.selected_graph.nodes.len() < a.recipe.graph.nodes.len());
        for i in 0..352 {
            assert!(matches!(a.selected_graph.nodes[i],Node::Input{index} if index==i));
        }
        let input = vec![0; 352];
        let full = a.recipe.graph.eval(&input).unwrap();
        let selected = a.selected_graph.eval(&input).unwrap();
        assert_eq!(
            selected[a.selected_graph.outputs[0]],
            full[a.recipe.gradients[10].nodes[0]]
        );
        let compact = a
            .recipe
            .graph
            .subgraph(&[a.recipe.gradients[10].nodes[0]])
            .unwrap();
        let unused = (0..352)
            .find(|i| !compact.input_indices.contains(i))
            .unwrap();
        let mut bad = input;
        bad[unused] = 0x7f80_0000;
        assert!(
            a.selected_graph.eval(&bad).is_err(),
            "unused raw input lost its finite-word obligation"
        );
        assert_eq!(a.source_profiles.len(), 352);
        for source in &a.recipe.sources {
            let actual = &a.source_profiles[source.offset..source.offset + source.len];
            assert!(actual.iter().all(|p| p.magnitude_bits <= 55));
        }
    }
    #[test]
    fn canonical_policy_rejects_wrong_recipe_selection_root_alias_and_geometry() {
        let st = statement();
        st.validate().unwrap();
        let mut wrong = st.clone();
        wrong.recipe_sha256[0] ^= 1;
        assert_eq!(wrong.validate(), Err(Error::Recipe));
        let mut wrong = st.clone();
        wrong.selected_role = 11;
        assert_eq!(wrong.validate(), Err(Error::Selection));
        let mut wrong = st.clone();
        wrong.coordinate = 4;
        assert_eq!(wrong.validate(), Err(Error::Selection));
        let mut wrong = st.clone();
        wrong.result = wrong.raw_inputs.clone();
        assert_eq!(wrong.validate(), Err(Error::Root));
        let mut wrong = st.clone();
        wrong.anchor.variables += 1;
        assert_eq!(wrong.validate(), Err(Error::Root));
        let mut wrong = st.clone();
        wrong.context.clear();
        assert_eq!(wrong.validate(), Err(Error::Context));
    }
    #[test]
    fn separate_stage_contexts_bind_selection_profile_roots_and_run_context() {
        let st = statement();
        let expected = stage_context(&st, 0).unwrap();
        assert_ne!(expected, stage_context(&st, 1).unwrap());
        assert!(stage_context(&st, 2).is_err());
        let first_part = conversion_context(&st, 0).unwrap();
        assert_ne!(first_part, conversion_context(&st, 1).unwrap());
        assert_ne!(first_part, stage_context(&st, 1).unwrap());
        assert!(conversion_context(&st, CONVERSION_PARTS).is_err());
        assert_eq!(CONVERSION_PARTS * SOURCES_PER_PART, SOURCE_COUNT);
        for field in 0..3 {
            let mut wrong = st.clone();
            match field {
                0 => wrong.anchor.commitment.root[0] ^= 1,
                1 => wrong.raw_inputs.commitment.root[0] ^= 1,
                _ => wrong.result.commitment.root[0] ^= 1,
            };
            assert_ne!(expected, stage_context(&wrong, 0).unwrap());
        }
        let mut wrong = st.clone();
        wrong.coordinate = 1;
        assert_ne!(expected, stage_context(&wrong, 0).unwrap());
        let mut wrong = st.clone();
        wrong.selected_role = 0;
        assert_ne!(expected, stage_context(&wrong, 0).unwrap());
        let mut wrong = st.clone();
        wrong.context.push(1);
        assert_ne!(expected, stage_context(&wrong, 0).unwrap());
        let mut wrong = st.clone();
        wrong.profile.norms[0].params.r_frac += 1;
        wrong.recipe_sha256 = recipe::build(&wrong.profile).unwrap().digest().unwrap();
        assert_ne!(expected, stage_context(&wrong, 0).unwrap());
    }
    #[test]
    fn statement_codec_is_canonical_and_rejects_legacy_trailing_and_invalid_policy() {
        let st = statement();
        let mut bytes = statement_to_bytes(&st);
        let decoded = statement_from_bytes(&bytes).unwrap();
        assert_eq!(bytes, statement_to_bytes(&decoded));
        let mut old = bytes.clone();
        old[..8].copy_from_slice(b"PNGRDS01");
        assert!(statement_from_bytes(&old).is_err());
        bytes.push(0);
        assert!(statement_from_bytes(&bytes).is_err());
        let mut wrong = st.clone();
        wrong.recipe_sha256[0] ^= 1;
        assert!(statement_from_bytes(&statement_to_bytes(&wrong)).is_err());
        assert!(proof_from_bytes(b"PNGRDP00").is_err());
        assert!(proof_from_bytes(b"PNGRDP01").is_err());
        let mut missing = PROOF_MAGIC.to_vec();
        wire::put_len(&mut missing, CONVERSION_PARTS - 1);
        assert!(matches!(
            proof_from_bytes(&missing),
            Err(WireError::BadLength)
        ));
        let mut excessive = PROOF_MAGIC.to_vec();
        wire::put_len(&mut excessive, CONVERSION_PARTS + 1);
        assert!(matches!(
            proof_from_bytes(&excessive),
            Err(WireError::BadLength)
        ));
    }
}
