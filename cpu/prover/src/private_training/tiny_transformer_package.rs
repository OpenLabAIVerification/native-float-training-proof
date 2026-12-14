//! Retained-state, serial producer for the approved tiny792 package events.
//!
//! Private endpoint/page/port words and live PCS allocations are never cloned,
//! debug-printed or serialized. Only public Header metadata and bounded proof
//! payloads leave this helper. It supplies no complete-package success flag.
use super::{
    argument as arithmetic_prover, tiny_transformer_inputs as input_prover,
    tiny_transformer_model as model_prover, tiny_transformer_word_join as join_prover,
};
use crate::adamw_native_private_pcs::FreshCommitment;
use std::time::Instant;
use zkml_reduction::private_training::{
    argument, tiny_transformer as tiny, tiny_transformer_inputs as inputs,
    tiny_transformer_layout as layout, tiny_transformer_model_graph as model,
    tiny_transformer_package as package, tiny_transformer_word_join as join,
};

pub use package::codec::{ProofCodec, ProofOptions};
pub use package::{Event, RootRef};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Endpoints,
    Used,
    Recipe,
    Layout,
    Plan,
    Shape,
    Commitment,
    Header,
    Order,
    Poisoned,
    Root,
    Compilation,
    Proving,
    Verification,
    Size,
    Budget,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Input,
    WordJoin,
    Arithmetic,
}
#[derive(Clone, Copy, Debug)]
pub struct RootCount {
    pub root: RootRef,
    pub used: usize,
    pub planned: usize,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Timings {
    pub compilation_seconds: f64,
    /// Existing producers' mandatory verifier checks are included here.
    pub proving_with_self_checks_seconds: f64,
    pub serialization_seconds: f64,
    pub total_seconds: f64,
}
/// Public proof payload plus public execution metadata. The caller can send and
/// drop this value before requesting the next event; no private words escape.
pub struct Encoded {
    pub bytes: Vec<u8>,
    pub kind: Kind,
    pub index: usize,
    pub root_counts: Vec<RootCount>,
    pub timings: Timings,
}

/// Owns all original allocations for one approved package. No Clone, Debug,
/// secret-export or counter-reset implementation is provided.
pub struct PreparedPackage {
    options: ProofOptions,
    endpoints: model_prover::Prepared,
    layout: layout::Layout,
    plan: package::Plan,
    header: package::Header,
    helpers: Vec<FreshCommitment>,
    next: usize,
    poisoned: bool,
    preparation_seconds: f64,
    extra_openings: Vec<usize>,
}

impl PreparedPackage {
    pub fn prepare(endpoints: model_prover::Prepared) -> Result<Self, Error> {
        Self::prepare_with_codec(endpoints, ProofCodec::Legacy)
    }
    /// Select only proof transport; allocation, numerical and lifetime plans stay unchanged.
    pub fn prepare_with_codec(
        endpoints: model_prover::Prepared,
        codec: ProofCodec,
    ) -> Result<Self, Error> {
        Self::prepare_with_options(
            endpoints,
            ProofOptions::new(
                codec,
                zkml_reduction::adamw_logup_gkr::MaskProfile::SeparateV1,
            ),
        )
    }
    /// The caller approves transport, the explicitly versioned LogUp protocol
    /// and FP32 compiler before allocating any retained package commitments.
    /// The compiler changes the approved Program, not the numerical recipe.
    pub fn prepare_with_options(
        endpoints: model_prover::Prepared,
        options: ProofOptions,
    ) -> Result<Self, Error> {
        let started = Instant::now();
        // The local lifetime plan prices one package, not earlier
        // independently opened states or a reconstruction from public roots.
        if endpoints.openings_used().iter().any(|(_, used)| *used != 0) {
            return Err(Error::Used);
        }
        let recipe = model::recipe_for(
            tiny::execution_step(endpoints.expected()).map_err(|_| Error::Recipe)?,
        )
        .map_err(|_| Error::Recipe)?;
        let layout = layout::plan_with_planner(&recipe, options.packet_planner, options.fp32_lowering).map_err(|_| Error::Layout)?;
        let plan =
            package::Plan::from_layout_with_options(&layout, options).map_err(|_| Error::Plan)?;
        if endpoints.numerical_values().len() != layout.graph_nodes {
            return Err(Error::Shape);
        }
        // Cache only prover-private page words, so every replica is a fresh
        // independent allocation of EXACTLY the same full padded page values.
        let pages = (0..layout.page_count)
            .map(|page| {
                layout::page_values(&layout, page, endpoints.numerical_values())
                    .map_err(|_| Error::Layout)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut helpers = Vec::with_capacity(plan.helpers.len());
        for spec in &plan.helpers {
            let state = match spec.role {
                package::HelperRole::GlobalPage(page)
                | package::HelperRole::PageReplica { page, .. } => {
                    let words = pages.get(page).ok_or(Error::Shape)?;
                    if words.len() != spec.words || words.len() != layout::PAGE_WORDS {
                        return Err(Error::Shape);
                    }
                    FreshCommitment::commit(words).map_err(|_| Error::Commitment)?
                }
                package::HelperRole::PacketPort(part) => {
                    let words = layout::port_values(&layout, part, endpoints.numerical_values())
                        .map_err(|_| Error::Layout)?;
                    if words.len() != spec.words {
                        return Err(Error::Shape);
                    }
                    FreshCommitment::commit(&words).map_err(|_| Error::Commitment)?
                }
            };
            helpers.push(state);
        }
        let roots = helpers.iter().map(FreshCommitment::public_root).collect();
        let header =
            package::Header::new(endpoints.expected(), &plan, roots).map_err(|_| Error::Header)?;
        let value = Self {
            options,
            endpoints,
            layout,
            plan,
            header,
            helpers,
            next: 0,
            poisoned: false,
            preparation_seconds: started.elapsed().as_secs_f64(),
            extra_openings: vec![0; tiny::role_specs().len()],
        };
        value.check_counts()?;
        Ok(value)
    }
    pub fn codec(&self) -> ProofCodec {
        self.options.codec
    }
    pub fn options(&self) -> ProofOptions {
        self.options
    }
    pub fn expected(&self) -> &tiny::Statement {
        self.endpoints.expected()
    }
    pub fn header(&self) -> &package::Header {
        &self.header
    }
    pub fn plan(&self) -> &package::Plan {
        &self.plan
    }
    pub fn layout(&self) -> &layout::Layout {
        &self.layout
    }
    pub fn preparation_seconds(&self) -> f64 {
        self.preparation_seconds
    }
    pub fn next_event(&self) -> Option<Event> {
        self.plan.events.get(self.next).copied()
    }

    fn state(&self, root: RootRef) -> Result<&FreshCommitment, Error> {
        match root {
            RootRef::Boundary(index) => {
                let role = tiny::role_specs().get(index).ok_or(Error::Root)?.role;
                self.endpoints.state(role).map_err(|_| Error::Endpoints)
            }
            RootRef::Helper(index) => self.helpers.get(index).ok_or(Error::Root),
        }
    }
    fn counts(&self) -> Result<Vec<RootCount>, Error> {
        let boundaries = tiny::role_specs().len();
        let mut counts = Vec::with_capacity(self.plan.expected_openings.len());
        for (index, &planned) in self.plan.expected_openings.iter().enumerate() {
            let root = if index < boundaries {
                RootRef::Boundary(index)
            } else {
                RootRef::Helper(index - boundaries)
            };
            counts.push(RootCount {
                root,
                used: self.state(root)?.openings_used(),
                planned: planned + self.extra_openings.get(index).copied().unwrap_or(0),
            });
        }
        Ok(counts)
    }
    fn check_counts(&self) -> Result<(), Error> {
        if self
            .counts()?
            .iter()
            .any(|count| count.used > count.planned)
        {
            return Err(Error::Budget);
        }
        Ok(())
    }
    /// Serial and ordered: `&mut self` prevents concurrent producer calls. Any
    /// failure poisons the package, preserving already-spent native counters.
    /// Observers receive fixed public stage names only, never witness values.
    pub fn prove_event<O: FnMut(&'static str) + ?Sized>(
        &mut self,
        event: Event,
        observer: &mut O,
    ) -> Result<Encoded, Error> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        self.poisoned = true;
        if self.plan.events.get(self.next) != Some(&event) {
            return Err(Error::Order);
        }
        let encoded = self.prove_event_inner(event, observer)?;
        self.check_counts()?;
        self.next += 1;
        self.poisoned = false;
        Ok(encoded)
    }
    fn prove_event_inner<O: FnMut(&'static str) + ?Sized>(
        &self,
        event: Event,
        observer: &mut O,
    ) -> Result<Encoded, Error> {
        let started = Instant::now();
        let mut timings = Timings::default();
        observer("package-event-preflight");
        let context =
            package::event_context(&self.header, &self.plan, event).map_err(|_| Error::Plan)?;
        let (kind, index, bytes, maximum) = match event {
            Event::Input(index) => {
                let component = *inputs::components_for(self.layout.step)
                    .get(index)
                    .ok_or(Error::Order)?;
                let roles = inputs::expected_roles(component).map_err(|_| Error::Plan)?;
                let words = roles
                    .iter()
                    .map(|&role| self.endpoints.words(role).map_err(|_| Error::Endpoints))
                    .collect::<Result<Vec<_>, _>>()?;
                let states = roles
                    .iter()
                    .map(|&role| self.endpoints.state(role).map_err(|_| Error::Endpoints))
                    .collect::<Result<Vec<_>, _>>()?;
                let approved_context = self.options.bind_context(
                    &inputs::context_with_profile(
                        self.expected(),
                        component,
                        self.options.mask_profile,
                    )
                    .map_err(|_| Error::Plan)?,
                );
                if context != approved_context {
                    return Err(Error::Plan);
                }
                let targets =
                    inputs::targets(self.expected(), component).map_err(|_| Error::Endpoints)?;
                if targets.len() != states.len()
                    || targets.iter().zip(&states).any(|(r, s)| {
                        !zkml_reduction::adamw_ssa_gkr::same_root(r, &s.public_root())
                    })
                {
                    return Err(Error::Root);
                }
                let compiled =
                    inputs::compile(component, &words).map_err(|_| Error::Compilation)?;
                let proving = Instant::now();
                let live = prove_argument_packet_with_options(
                    &compiled.circuit,
                    &compiled.groups,
                    &states,
                    &context,
                    &mut |stage| observer(stage),
                    self.options,
                )?;
                observer("tiny-input-independent-verification");
                self.options
                    .verify_argument(
                        &compiled.circuit.program,
                        &compiled.groups,
                        &targets,
                        &context,
                        &live.proof,
                    )
                    .map_err(|_| Error::Verification)?;
                observer("tiny-input-prover-return");
                timings.proving_with_self_checks_seconds = proving.elapsed().as_secs_f64();
                let serialization = Instant::now();
                let bytes = self
                    .options
                    .encode_argument(&live.proof)
                    .map_err(|_| Error::Size)?;
                timings.serialization_seconds = serialization.elapsed().as_secs_f64();
                (Kind::Input, index, bytes, argument::MAX_PROOF_BYTES)
            }
            Event::WordJoin(index) => {
                let spec = self.plan.joins.get(index).ok_or(Error::Order)?;
                let roots = spec
                    .roots
                    .iter()
                    .map(|&root| self.header.root(root).map_err(|_| Error::Root))
                    .collect::<Result<Vec<_>, _>>()?;
                let expected =
                    join::Statement::new(&spec.plan, roots, context).map_err(|_| Error::Plan)?;
                let states = spec
                    .roots
                    .iter()
                    .map(|&root| self.state(root))
                    .collect::<Result<Vec<_>, _>>()?;
                observer("package-word-join-proof");
                let proving = Instant::now();
                let proof =
                    prove_join_packet_with_options(&spec.plan, &expected, &states, self.options)?;
                timings.proving_with_self_checks_seconds = proving.elapsed().as_secs_f64();
                observer("package-word-join-self-check-complete");
                let serialization = Instant::now();
                let bytes = self.options.encode_join(&proof).map_err(|_| Error::Size)?;
                timings.serialization_seconds = serialization.elapsed().as_secs_f64();
                (Kind::WordJoin, index, bytes, join::MAX_PROOF_BYTES)
            }
            Event::Arithmetic(index) => {
                observer("package-arithmetic-compilation");
                let compilation = Instant::now();
                // The registered compiler builds the private assignment and
                // independently compares Program/groups to its public control
                // template. No compiler is inferred from witness values.
                let compiled = layout::compile_part_with_lowering(
                    &self.layout,
                    index,
                    self.endpoints.numerical_values(),
                    self.options.fp32_lowering,
                )
                .map_err(|_| Error::Compilation)?;
                timings.compilation_seconds = compilation.elapsed().as_secs_f64();
                let target = self.state(RootRef::Helper(self.layout.page_count + index))?;
                let proving = Instant::now();
                let live = prove_argument_packet_with_options(
                    &compiled.compiled.circuit,
                    &compiled.groups,
                    &[target],
                    &context,
                    &mut |stage| observer(stage),
                    self.options,
                )?;
                timings.proving_with_self_checks_seconds = proving.elapsed().as_secs_f64();
                let serialization = Instant::now();
                let bytes = self
                    .options
                    .encode_argument(&live.proof)
                    .map_err(|_| Error::Size)?;
                timings.serialization_seconds = serialization.elapsed().as_secs_f64();
                (Kind::Arithmetic, index, bytes, argument::MAX_PROOF_BYTES)
            }
        };
        if bytes.len() > maximum {
            return Err(Error::Size);
        }
        observer("package-event-serialized");
        timings.total_seconds = started.elapsed().as_secs_f64();
        Ok(Encoded {
            bytes,
            kind,
            index,
            root_counts: self.counts()?,
            timings,
        })
    }
}

/// Retained-state producer for the two-step checkpoint protocol.
#[path = "tiny_transformer_package/carried.rs"]
pub mod carried;

/// A complete explicitly profiled argument together with its still-live private
/// allocations. No private commitment state is serialized or reconstructed.
pub struct LiveArgumentPacket {
    pub proof: package::codec::ArgumentPacket,
    _states: arithmetic_prover::LiveProfiledState,
}
pub fn prove_argument_packet_with_options(
    circuit: &zkml_reduction::private_training::arithmetic::Circuit,
    groups: &[(String, Vec<usize>)],
    states: &[&FreshCommitment],
    context: &[u8],
    observer: &mut impl FnMut(&'static str),
    options: ProofOptions,
) -> Result<LiveArgumentPacket, Error> {
    prove_argument_packet_with_execution(circuit, groups, states, context, observer, options,
        crate::adamw_native_private_sumcheck::inverse::InverseProverExecution::Prepared)
}
pub fn prove_argument_packet_with_execution(
    circuit: &zkml_reduction::private_training::arithmetic::Circuit,
    groups: &[(String, Vec<usize>)],
    states: &[&FreshCommitment],
    context: &[u8],
    observer: &mut impl FnMut(&'static str),
    options: ProofOptions,
    execution: crate::adamw_native_private_sumcheck::inverse::InverseProverExecution,
) -> Result<LiveArgumentPacket, Error> {
    use crate::adamw_native_private_pcs::ProverBackend;
    options.validate().map_err(|_| Error::Plan)?;
    let mut backend = match execution {
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        crate::adamw_native_private_sumcheck::inverse::InverseProverExecution::Cuda => {
            ProverBackend::cuda(options.native_opening_mode).map_err(|_| Error::Plan)?
        }
        _ => ProverBackend::new(options.native_opening_mode),
    };
    let live = arithmetic_prover::prove_profiled_with_backend_and_execution(
        circuit,
        groups,
        states,
        context,
        observer,
        options.lookup_profile,
        &mut backend,
        execution,
    )
    .map_err(|_| Error::Proving)?;
    let (data, states) = live.into_parts();
    let native_frontiers = backend.finish().map_err(|_| Error::Proving)?;
    Ok(LiveArgumentPacket {
        proof: package::codec::ArgumentPacket {
            data,
            native_frontiers,
        },
        _states: states,
    })
}
pub fn prove_join_packet_with_options(
    plan: &join::Plan,
    expected: &join::Statement,
    states: &[&FreshCommitment],
    options: ProofOptions,
) -> Result<package::codec::JoinPacket, Error> {
    options.validate().map_err(|_| Error::Plan)?;
    let mut backend =
        crate::adamw_native_private_pcs::ProverBackend::new(options.native_opening_mode);
    let data = join_prover::prove_with_backend(plan, expected, states, &mut backend)
        .map_err(|_| Error::Proving)?;
    let native_frontiers = backend.finish().map_err(|_| Error::Proving)?;
    Ok(package::codec::JoinPacket {
        data,
        native_frontiers,
    })
}

#[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
#[path = "tiny_transformer_package/concurrent.rs"]
pub mod concurrent;
