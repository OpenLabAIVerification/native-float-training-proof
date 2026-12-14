//! Approved public contract and commitment reservations for the tiny Marin CPU kernel.
//!
//! This module does not implement the transformer arithmetic. Descriptor hashes,
//! byte decoding, view equality and a reservation census are not proof acceptance.
//! The canonical native kernel remains unchanged, including its fused arithmetic.
//! Internal witness values are not asserted to be historical training anchors.
//! The frozen v1 descriptor retains its original reservation-stage status bytes;
//! they are not live completion flags. Current arithmetic and helper plans live
//! in `tiny_transformer_layout` and `tiny_transformer_package`. Complete proof
//! acceptance is performed by `tiny_transformer_stream_verify`.
use crate::adamw_native_private_pcs as pcs;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
pub use zkml_verifier::tiny_transformer::{
    Boundary, Encoding, Role, RoleSpec, Statement, role_specs,
};

/// Exactly two admitted positions. This does not authorize arbitrary counters
/// or arbitrary carried checkpoints; the enclosing chain must prove the handoff.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionStep {
    Fresh,
    CarriedSecond,
}

pub const ARTIFACTS: &str = include_str!("tiny_transformer_artifacts.json");
pub const NATIVE_ARTIFACTS_DIGEST: [u8; 32] = [
    0x30, 0xde, 0x1a, 0xd3, 0xdc, 0xf0, 0x47, 0xd7, 0x25, 0x6f, 0x66, 0xec, 0x21, 0xd7, 0x16, 0x61,
    0x04, 0x64, 0xd3, 0x2b, 0x92, 0x2d, 0xb4, 0x4b, 0xd8, 0x2a, 0x5b, 0x8f, 0xfd, 0x79, 0xcb, 0x46,
];
pub const CARRIED_ARTIFACTS: &str =
    include_str!("tiny_transformer_carried_artifacts.json");
pub const DOMAIN: &[u8] = b"MARIN-TINY792-COMPILED-CPU-PUBLIC-ARCH-PLAN-v1\0";
const FLAT_ARRAY: &str = "[<flat index 0>]";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Statement,
    Artifact,
    Plan,
    Expectation,
    Role,
    View,
    Reservation,
    ArithmeticNotImplemented,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Parameter {
    pub path: &'static str,
    pub axes: &'static [(&'static str, usize)],
    pub offset: usize,
    pub words: usize,
    pub weight_decay: bool,
}

pub fn parameters() -> Vec<Parameter> {
    let rows: [(&str, &[(&str, usize)], bool); 12] = [
        (
            ".transformer.layers.stacked.self_attn.q_proj.weight",
            &[
                ("layer", 1),
                ("kv_head", 1),
                ("q_heads_per_group", 1),
                ("head_size", 8),
                ("embed", 8),
            ],
            true,
        ),
        (
            ".transformer.layers.stacked.self_attn.k_proj.weight",
            &[("layer", 1), ("kv_head", 1), ("head_size", 8), ("embed", 8)],
            true,
        ),
        (
            ".transformer.layers.stacked.self_attn.v_proj.weight",
            &[("layer", 1), ("kv_head", 1), ("head_size", 8), ("embed", 8)],
            true,
        ),
        (
            ".transformer.layers.stacked.self_attn.o_proj.weight",
            &[("layer", 1), ("embed", 8), ("heads", 1), ("head_size", 8)],
            true,
        ),
        (
            ".transformer.layers.stacked.mlp.gate_proj.weight",
            &[("layer", 1), ("mlp", 16), ("embed", 8)],
            true,
        ),
        (
            ".transformer.layers.stacked.mlp.up_proj.weight",
            &[("layer", 1), ("mlp", 16), ("embed", 8)],
            true,
        ),
        (
            ".transformer.layers.stacked.mlp.down_proj.weight",
            &[("layer", 1), ("embed", 8), ("mlp", 16)],
            true,
        ),
        (
            ".transformer.layers.stacked.input_layernorm.weight",
            &[("layer", 1), ("embed", 8)],
            false,
        ),
        (
            ".transformer.layers.stacked.post_attention_layernorm.weight",
            &[("layer", 1), ("embed", 8)],
            false,
        ),
        (".transformer.norm.weight", &[("embed", 8)], false),
        (
            ".embeddings.token_embeddings.weight",
            &[("vocab", 8), ("embed", 8)],
            false,
        ),
        (".lm_head.weight", &[("vocab", 8), ("embed", 8)], true),
    ];
    let mut offset = 0;
    rows.into_iter()
        .map(|(path, axes, weight_decay)| {
            let words = axes.iter().map(|(_, n)| n).product();
            let p = Parameter {
                path,
                axes,
                offset,
                words,
                weight_decay,
            };
            offset += words;
            p
        })
        .collect()
}

pub fn fp8_modules() -> [&'static str; 8] {
    [
        ".transformer.layers.stacked.self_attn.q_proj.dot_general",
        ".transformer.layers.stacked.self_attn.k_proj.dot_general",
        ".transformer.layers.stacked.self_attn.v_proj.dot_general",
        ".transformer.layers.stacked.self_attn.o_proj.dot_general",
        ".transformer.layers.stacked.mlp.gate_proj.dot_general",
        ".transformer.layers.stacked.mlp.up_proj.dot_general",
        ".transformer.layers.stacked.mlp.down_proj.dot_general",
        ".lm_head.dot_general",
    ]
}

/// Logical prefix layout, independent of zero storage padding and secret PCS padding.
pub const METADATA_FIELDS: [(&str, usize, usize); 6] = [
    ("input_scale", 0, 1),
    ("output_grad_scale", 1, 1),
    ("kernel_scale", 2, 1),
    ("input_amax_history", 3, 1024),
    ("output_grad_amax_history", 1027, 1024),
    ("kernel_amax_history", 2051, 1024),
];
pub const COUNTERS: [&str; 3] = [
    ".count",
    ".hyperparams_states['learning_rate'].count",
    ".inner_state[1].count",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View {
    pub role: Role,
    pub offset: usize,
    pub words: usize,
}
impl View {
    pub fn validate(&self) -> Result<(), Error> {
        let spec = role_specs()
            .into_iter()
            .find(|s| s.role == self.role)
            .ok_or(Error::Role)?;
        if self.words == 0
            || self
                .offset
                .checked_add(self.words)
                .is_none_or(|n| n > spec.words)
        {
            return Err(Error::View);
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BindingValue {
    Committed(View),
    PublicFp32(Vec<u32>),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Binding {
    pub path: String,
    pub dtype: &'static str,
    pub shape: Vec<usize>,
    pub value: BindingValue,
}
fn bind(
    path: String,
    dtype: &'static str,
    shape: Vec<usize>,
    role: Role,
    offset: usize,
    words: usize,
) -> Binding {
    Binding {
        path,
        dtype,
        shape,
        value: BindingValue::Committed(View {
            role,
            offset,
            words,
        }),
    }
}
fn parameter_bindings(prefix: &str, role: Role) -> Vec<Binding> {
    parameters()
        .into_iter()
        .map(|p| {
            bind(
                format!("{prefix}{}{FLAT_ARRAY}", p.path),
                "float32",
                p.axes.iter().map(|(_, n)| *n).collect(),
                role,
                p.offset,
                p.words,
            )
        })
        .collect()
}
fn metadata_bindings(prefix: &str, returned: bool) -> Vec<Binding> {
    fp8_modules()
        .into_iter()
        .enumerate()
        .flat_map(|(module, path)| {
            METADATA_FIELDS
                .into_iter()
                .map(move |(name, offset, words)| {
                    let shape = match (module == 7, words == 1) {
                        (true, true) => vec![1],
                        (false, true) => vec![1, 1],
                        (true, false) => vec![1024],
                        (false, false) => vec![1, 1024],
                    };
                    bind(
                        format!("{prefix}{path}.{name}"),
                        "float32",
                        shape,
                        if returned {
                            Role::RawFp8Overwrite(module as u8)
                        } else {
                            Role::InitialFp8State(module as u8)
                        },
                        offset,
                        words,
                    )
                })
        })
        .collect()
}
fn optimizer_bindings(prefix: &str, returned: bool) -> Vec<Binding> {
    let mut out = parameter_bindings(
        &format!("{prefix}.inner_state[1].mu"),
        if returned {
            Role::NextAdamM
        } else {
            Role::InitialAdamM
        },
    );
    out.extend(parameter_bindings(
        &format!("{prefix}.inner_state[1].nu"),
        if returned {
            Role::NextAdamV
        } else {
            Role::InitialAdamV
        },
    ));
    for (i, name) in COUNTERS.iter().enumerate() {
        out.push(bind(
            format!("{prefix}{name}"),
            "int32",
            vec![],
            if returned {
                Role::NextCounters
            } else {
                Role::InitialCounters
            },
            i,
            1,
        ));
    }
    out.push(bind(
        format!("{prefix}.hyperparams['learning_rate']"),
        "float32",
        vec![],
        if returned {
            Role::NextLearningRate
        } else {
            Role::InitialLearningRate
        },
        0,
        1,
    ));
    out
}
/// Every native array input, including the public loss mask; no initialization proof.
pub fn initial_bindings() -> Vec<Binding> {
    let mut out = parameter_bindings("[0]", Role::InitialMasters);
    out.extend(metadata_bindings("[0]", false));
    out.extend(optimizer_bindings("[1]", false));
    out.push(bind(
        format!("[2].tokens{FLAT_ARRAY}"),
        "int32",
        vec![1, 4],
        Role::Tokens,
        0,
        4,
    ));
    out.push(Binding {
        path: format!("[2].loss_weight{FLAT_ARRAY}"),
        dtype: "float32",
        shape: vec![1, 4],
        value: BindingValue::PublicFp32(vec![0x3f80_0000, 0x3f80_0000, 0x3f80_0000, 0]),
    });
    out.push(bind(
        "[3]".into(),
        "uint32",
        vec![2],
        Role::InitialTrainingKey,
        0,
        2,
    ));
    out
}
/// All six returned objects. Raw overwrite gradients and next-model metadata
/// intentionally share the exact same views, not separately charged aliases.
pub fn return_bindings() -> Vec<Binding> {
    let mut out = vec![bind("[0]".into(), "float32", vec![], Role::Loss, 0, 1)];
    out.extend(parameter_bindings("[1]", Role::RawParameterGradients));
    out.extend(metadata_bindings("[1]", true));
    out.extend(parameter_bindings("[2]", Role::UpdatedMasters));
    out.extend(metadata_bindings("[2]", true));
    out.extend(optimizer_bindings("[3]", true));
    out.extend(parameter_bindings("[4]", Role::Updates));
    out.push(bind(
        "[5]".into(),
        "uint32",
        vec![2],
        Role::NextTrainingKey,
        0,
        2,
    ));
    out
}

/// Logical scopes of the frozen initial contract. Actual arithmetic programs,
/// trace partitions and helper roots are separately approved by the current
/// layout and package plan; this enum alone does not authorize any proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    FreshState,
    TokenBinding,
    ModelLossBackward,
    GlobalClipping,
    AdamWAndState,
    TrainingKeySplit,
}
pub const STAGES: [Stage; 6] = [
    Stage::FreshState,
    Stage::TokenBinding,
    Stage::ModelLossBackward,
    Stage::GlobalClipping,
    Stage::AdamWAndState,
    Stage::TrainingKeySplit,
];
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Contract {
    pub stage: Stage,
    pub inputs: Vec<Role>,
    pub outputs: Vec<Role>,
    pub obligations: &'static str,
}
pub fn contracts() -> Vec<Contract> {
    use Role::*;
    let initial_meta = || (0..8).map(InitialFp8State).collect::<Vec<_>>();
    let overwrite = || (0..8).map(RawFp8Overwrite).collect::<Vec<_>>();
    let mut fresh = vec![
        InitialAdamM,
        InitialAdamV,
        InitialCounters,
        InitialLearningRate,
    ];
    fresh.extend(initial_meta());
    let mut model_inputs = vec![Tokens, Labels, InitialMasters];
    model_inputs.extend(initial_meta());
    let mut model_outputs = vec![Loss, RawParameterGradients];
    model_outputs.extend(overwrite());
    vec![
        Contract {
            stage: Stage::FreshState,
            inputs: fresh,
            outputs: vec![],
            obligations: "All initial moments and three counters are positive zero, LR is the frozen FP32 constant, each module has three +1 scales and three zero histories. This does not prove PRNG initialization or authorize a checkpoint.",
        },
        Contract {
            stage: Stage::TokenBinding,
            inputs: vec![Tokens],
            outputs: vec![Labels],
            obligations: "All four int32 IDs are in [0,8); labels[i]=tokens[(i+1)%4]. The last position is masked and the mean denominator is three. No padded vocabulary classes.",
        },
        Contract {
            stage: Stage::ModelLossBackward,
            inputs: model_inputs,
            outputs: model_outputs,
            obligations: "Verify the canonical compiled model/loss/autodiff region end to end: BF16 compute views of all FP32 masters; embedding selection, three trainable RMS gains, RoPE, seven FP8 projections, attention, SiLU, residuals and raw-head native next-token CE; all 792 gradients and raw FP8 overwrite cotangents. Enforce the recovered fused operation, rounding, exceptional-value and reduction rules, including repeated-ID accumulation. No old fixed dy, field proxy, old exact-sum bound or surrogate loss. Fused internal values are private witness entries, not newly materialized historical anchors. Inactive head overwrite scales are zero; other fresh scales are one and histories follow the native update.",
        },
        Contract {
            stage: Stage::GlobalClipping,
            inputs: vec![RawParameterGradients],
            outputs: vec![GradientNorm, ClippedGradients],
            obligations: "Compute native global norm over all 12 trainable gradient leaves (792 coordinates), excluding FP8 overwrite arrays; enforce native reduction/sqrt, threshold1 and the actual conditional clipping/division schedule.",
        },
        Contract {
            stage: Stage::AdamWAndState,
            inputs: vec![
                InitialMasters,
                InitialAdamM,
                InitialAdamV,
                InitialCounters,
                InitialLearningRate,
                ClippedGradients,
            ],
            outputs: vec![
                UpdatedMasters,
                NextAdamM,
                NextAdamV,
                NextCounters,
                NextLearningRate,
                Updates,
            ],
            obligations: "All 792 coordinates use the same proved clipped gradient and original FP32 master/moments. Follow the new compiled native AdamW schedule and fused returned-update/master paths. Apply decay only to the 704 approved Linear coordinates, not embedding/gains. All three counters advance 0->1; injected and schedule LR state remains the frozen constant. Prove all casts, rounding, comparisons and FTZ/exception rules; no F40 grid or borrowed 512-weight operation schedule.",
        },
        Contract {
            stage: Stage::TrainingKeySplit,
            inputs: vec![InitialTrainingKey],
            outputs: vec![NextTrainingKey],
            obligations: "Check the returned second key of native jax.random.split(initial_key); the first is the loss key. The no-dropout compiled numerical model does not otherwise consume key bits. No auditor randomness or Fiat-Shamir seed is derived from this training key.",
        },
    ]
}

/// Reserved external boundary openings, not a priced inventory of future proofs.
/// Actual chunk/helper/port allocations must be reconstructed and charged before
/// any complete proof can be accepted. One cap cannot be reset by root relabelling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reservation {
    pub role: Role,
    pub stages: Vec<Stage>,
    pub reserved_openings: usize,
}
pub fn reservations() -> Vec<Reservation> {
    let all = contracts();
    role_specs()
        .into_iter()
        .map(|spec| {
            let stages = all
                .iter()
                .filter(|c| c.inputs.contains(&spec.role) || c.outputs.contains(&spec.role))
                .map(|c| c.stage)
                .collect::<Vec<_>>();
            Reservation {
                role: spec.role,
                reserved_openings: stages.len(),
                stages,
            }
        })
        .collect()
}
pub fn validate_reservations(proposed: &[Reservation]) -> Result<(), Error> {
    if proposed != reservations()
        || proposed
            .iter()
            .any(|r| r.reserved_openings == 0 || r.reserved_openings > pcs::MAX_NATIVE_OPENINGS)
    {
        return Err(Error::Reservation);
    }
    Ok(())
}
fn binding_json(b: Binding) -> Value {
    let value = match b.value {
        BindingValue::Committed(v) => {
            json!({"role":format!("{:?}",v.role),"offset":v.offset,"words":v.words})
        }
        BindingValue::PublicFp32(words) => json!({"public_fp32_bits":words}),
    };
    json!({"path":b.path,"dtype":b.dtype,"shape":b.shape,"value":value})
}
/// Frozen v1 public descriptor, including its original reservation-stage status
/// bytes. Changing those bytes changes the approved contract digest. Current
/// arithmetic Program and complete package digests are checked separately by
/// the layout/package verifier, rather than inferred from this descriptor.
pub fn plan_bytes() -> Vec<u8> {
    let plan = json!({
        "version":"marin-tiny792-public-architecture-contract-v1",
        "profile":hex(&zkml_verifier::tiny_transformer::PROFILE_DIGEST),
        "native_artifacts":hex(&NATIVE_ARTIFACTS_DIGEST),
        "parameters":parameters().into_iter().map(|p|json!({"path":p.path,"axes":p.axes,"offset":p.offset,"words":p.words,"weight_decay":p.weight_decay})).collect::<Vec<_>>(),
        "roles":role_specs().into_iter().map(|r|json!({"role":format!("{:?}",r.role),"encoding":format!("{:?}",r.encoding),"words":r.words})).collect::<Vec<_>>(),
        "initial_bindings":initial_bindings().into_iter().map(binding_json).collect::<Vec<_>>(),
        "return_bindings":return_bindings().into_iter().map(binding_json).collect::<Vec<_>>(),
        "contracts":contracts().into_iter().map(|c|json!({"stage":format!("{:?}",c.stage),"inputs":c.inputs.iter().map(|r|format!("{r:?}")).collect::<Vec<_>>(),"outputs":c.outputs.iter().map(|r|format!("{r:?}")).collect::<Vec<_>>(),"obligations":c.obligations,"arithmetic_implemented":false})).collect::<Vec<_>>(),
        "reservations":reservations().into_iter().map(|r|json!({"role":format!("{:?}",r.role),"stages":r.stages.iter().map(|s|format!("{s:?}")).collect::<Vec<_>>(),"external_openings_reserved":r.reserved_openings})).collect::<Vec<_>>(),
        "geometry":{"variables":pcs::MIN_VARIABLES,"queries":pcs::QUERIES,"max_lifetime_openings":pcs::MAX_NATIVE_OPENINGS,"logical_metadata_words_per_module":3075,"proof_port_role_cap":super::step_layout::MAX_ROLES},
        "completion":"All arithmetic, real port/program maps, and full lifetime helper/chunk census remain pending; descriptor validation cannot accept a transformer proof.",
        "disclosure":"Architecture/settings and the development fixtures are public. No secret-input or aggregate security theorem is established. Future private runs need a revised disclosure policy.",
        "initialization":"Start at an independently authorized committed checkpoint; model initialization PRNG and historical execution provenance are outside this relation. Fresh optimizer/metadata conditions are separately required."
    });
    let mut out = DOMAIN.to_vec();
    out.extend(serde_json::to_vec(&plan).expect("public descriptor serialization"));
    out
}
pub fn plan_digest() -> [u8; 32] {
    Sha256::digest(plan_bytes()).into()
}
/// New contract identity; the existing compiled kernel/environment remain pinned.
/// The first-step contract and wire bytes are unchanged.
pub fn carried_plan_digest() -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"MARIN-TINY792-CARRIED-SECOND-CONTRACT-v1\0");
    h.update(plan_digest());
    h.update(zkml_verifier::tiny_transformer::CARRIED_PROFILE_DIGEST);
    h.update(b"counter1-to2;native-beta-power-at2;carry-fp32-master-m-v-lr-key-and-all-fp8-words;updated-history-scales-drive-current-quantizers;requires-first-step-join");
    h.finalize().into()
}
pub fn execution_step(st: &Statement) -> Result<ExecutionStep, Error> {
    match st.plan {
        p if p == plan_digest() => Ok(ExecutionStep::Fresh),
        p if p == carried_plan_digest() => Ok(ExecutionStep::CarriedSecond),
        _ => Err(Error::Plan),
    }
}

/// Convert the existing PCS root format into the data-only auditor statement.
/// These must already be independently authorized roots; this constructor neither
/// commits tensor words nor establishes that the hiding declaration is true.
pub fn statement_with_roots(run: [u8; 32], roots: &[pcs::Root]) -> Result<Statement, Error> {
    if roots.len() != role_specs().len() {
        return Err(Error::Role);
    }
    let boundaries = role_specs()
        .into_iter()
        .zip(roots)
        .map(|(spec, root)| Boundary {
            role: spec.role,
            encoding: spec.encoding,
            words: spec.words,
            root: zkml_verifier::private_training::Root {
                variables: root.variables,
                hide: root.commitment.hide,
                root: root.commitment.root,
            },
        })
        .collect();
    let st = Statement::new(NATIVE_ARTIFACTS_DIGEST, plan_digest(), run, boundaries)
        .map_err(|_| Error::Statement)?;
    validate_statement(&st)?;
    Ok(st)
}
pub fn statement_for_step_with_roots(
    step: ExecutionStep,
    run: [u8; 32],
    roots: &[pcs::Root],
) -> Result<Statement, Error> {
    let mut st = statement_with_roots(run, roots)?;
    if step == ExecutionStep::CarriedSecond {
        st.plan = carried_plan_digest();
        st.profile = zkml_verifier::tiny_transformer::CARRIED_PROFILE_DIGEST;
        st.optimized_hlo = zkml_verifier::tiny_transformer::CARRIED_OPTIMIZED_HLO_DIGEST;
        st.native_artifacts = zkml_verifier::tiny_transformer::CARRIED_PROFILE_DIGEST;
    }
    validate_statement(&st)?;
    Ok(st)
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
pub fn validate_statement(st: &Statement) -> Result<(), Error> {
    st.validate().map_err(|_| Error::Statement)?;
    let step = execution_step(st)?;
    let (artifact, digest, profile) = match step {
        ExecutionStep::Fresh => (
            ARTIFACTS,
            NATIVE_ARTIFACTS_DIGEST,
            zkml_verifier::tiny_transformer::PROFILE_DIGEST,
        ),
        ExecutionStep::CarriedSecond => (
            CARRIED_ARTIFACTS,
            zkml_verifier::tiny_transformer::CARRIED_PROFILE_DIGEST,
            zkml_verifier::tiny_transformer::CARRIED_PROFILE_DIGEST,
        ),
    };
    if <[u8; 32]>::from(Sha256::digest(artifact.as_bytes())) != digest
        || st.native_artifacts != digest
        || st.profile != profile
    {
        return Err(Error::Artifact);
    }
    validate_reservations(&reservations())
}
/// The auditor supplies `expected` independently. A parsed prover statement is
/// not authority for its own checkpoint, inputs, run identity or roots.
pub fn check_expected(st: &Statement, expected: &Statement) -> Result<(), Error> {
    validate_statement(st)?;
    validate_statement(expected)?;
    if st != expected {
        return Err(Error::Expectation);
    }
    Ok(())
}
pub fn context(st: &Statement, stage: Stage) -> Result<Vec<u8>, Error> {
    validate_statement(st)?;
    let mut h = Sha256::new();
    h.update(DOMAIN);
    h.update(st.to_bytes());
    h.update(format!("{stage:?}"));
    let mut out = DOMAIN.to_vec();
    out.extend_from_slice(&h.finalize());
    Ok(out)
}
/// A data-only guard: a statement or roots-only file cannot establish arithmetic
/// correctness. This entry has no proof-bundle parameter and intentionally stays
/// closed; complete packet acceptance uses `tiny_transformer_stream_verify`.
pub fn require_complete_proof(st: &Statement) -> Result<(), Error> {
    validate_statement(st)?;
    Err(Error::ArithmeticNotImplemented)
}

#[cfg(test)]
mod profile_approval_tests {
    use super::*;
    use crate::hash_pcs::LigeroCommitment;
    use zkml_verifier::tiny_transformer as data;

    fn statement(step: ExecutionStep) -> Statement {
        // Synthetic commitment metadata exercises approval and wire checks;
        // none of these tests supplies or accepts a computation proof.
        let roots = role_specs()
            .iter()
            .enumerate()
            .map(|(index, _)| {
                let mut digest = [0xa5; 32];
                digest[..8].copy_from_slice(&(index as u64 + 1).to_le_bytes());
                pcs::Root {
                    variables: pcs::MIN_VARIABLES,
                    commitment: LigeroCommitment::with_hiding(digest, true),
                }
            })
            .collect::<Vec<_>>();
        statement_for_step_with_roots(step, [0x79; 32], &roots).unwrap()
    }

    #[test]
    fn both_approved_profiles_roundtrip_and_bind_independent_expectations() {
        let fresh = statement(ExecutionStep::Fresh);
        let carried = statement(ExecutionStep::CarriedSecond);
        for (step, st) in [
            (ExecutionStep::Fresh, &fresh),
            (ExecutionStep::CarriedSecond, &carried),
        ] {
            assert_eq!(validate_statement(st), Ok(()));
            assert_eq!(execution_step(st), Ok(step));
            assert_eq!(data::Statement::from_bytes(&st.to_bytes()).unwrap(), *st);
            assert_eq!(check_expected(st, st), Ok(()));
        }
        assert_eq!(check_expected(&fresh, &carried), Err(Error::Expectation));
        assert_eq!(check_expected(&carried, &fresh), Err(Error::Expectation));
        assert_ne!(fresh.plan, carried.plan);
        assert_ne!(fresh.profile, carried.profile);
        assert_ne!(fresh.optimized_hlo, carried.optimized_hlo);
        assert_ne!(fresh.native_artifacts, carried.native_artifacts);
    }

    #[test]
    fn every_mixed_plan_profile_hlo_and_artifact_assignment_is_rejected() {
        let fresh = statement(ExecutionStep::Fresh);
        let carried = statement(ExecutionStep::CarriedSecond);
        for (name, base, other) in [("fresh", &fresh, &carried), ("carried", &carried, &fresh)] {
            // Enumerate all sixteen assignments, including each single-field
            // swap and the structurally admissible profile+HLO pair swap.
            for mask in 0usize..16 {
                let mut changed = base.clone();
                if mask & 1 != 0 {
                    changed.plan = other.plan;
                }
                if mask & 2 != 0 {
                    changed.profile = other.profile;
                }
                if mask & 4 != 0 {
                    changed.optimized_hlo = other.optimized_hlo;
                }
                if mask & 8 != 0 {
                    changed.native_artifacts = other.native_artifacts;
                }
                // The data-only layer intentionally leaves nonzero artifact
                // and plan approval to the reduction. Its numeric pair must
                // still come entirely from one approved profile.
                let structural = (mask & 2 != 0) == (mask & 4 != 0);
                assert_eq!(
                    changed.validate().is_ok(),
                    structural,
                    "{name} mask {mask:04b}"
                );
                assert_eq!(
                    data::Statement::from_bytes(&changed.to_bytes()).is_ok(),
                    structural,
                    "wire {name} mask {mask:04b}",
                );
                assert_eq!(
                    validate_statement(&changed).is_ok(),
                    mask == 0 || mask == 15,
                    "approval {name} mask {mask:04b}",
                );
                assert_eq!(
                    check_expected(&changed, base).is_ok(),
                    mask == 0,
                    "expectation {name} mask {mask:04b}",
                );
            }
        }
    }

    #[test]
    fn carried_approval_artifact_pins_its_raw_hlo_and_fresh_reference() {
        let approval: Value = serde_json::from_str(CARRIED_ARTIFACTS).unwrap();
        assert_eq!(
            <[u8; 32]>::from(Sha256::digest(CARRIED_ARTIFACTS.as_bytes())),
            data::CARRIED_PROFILE_DIGEST,
        );
        assert_eq!(
            approval["schema"],
            "marin-compiled-cpu-tiny-transformer-carried-approval-v1",
        );
        assert_eq!(
            approval["compiled_hlo"]["raw_carried_sha256"],
            hex(&data::CARRIED_OPTIMIZED_HLO_DIGEST),
        );
        assert_eq!(
            approval["compiled_hlo"]["canonical_fresh_raw_sha256"],
            hex(&data::OPTIMIZED_HLO_DIGEST),
        );
        assert_eq!(
            approval["public_reference_profile_sha256"],
            hex(&data::PROFILE_DIGEST)
        );
        assert_eq!(
            approval["carried_capture_profile"]["canonical_reference_sha256"],
            approval["canonical_reference_sha256"],
        );
    }
}
