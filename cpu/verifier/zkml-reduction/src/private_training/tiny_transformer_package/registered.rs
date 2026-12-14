//! Registered lookup/compiler/native-opening adapters for the ordered package.
//! Old fraction-tree entry points remain available separately. These methods
//! select no protocol from a payload and preserve poisoned-on-error ordering.
use super::*;

impl Census {
    /// Allocate all locally fresh tensor roots before charging any actual native
    /// response. Response mask/code-blinder roots remain two distinct physical
    /// allocations in both Paths and MultiproofV1 authentication representations.
    pub(super) fn argument_profiled(
        &mut self,
        program: &Program,
        groups: &[(String, Vec<Wire>)],
        targets: &[Root],
        proof: &argument::ProfiledProof,
        profile: argument::LookupProfile,
    ) -> Result<(), Error> {
        match (profile, proof) {
            (
                argument::LookupProfile::FractionTree(mask),
                argument::ProfiledProof::FractionTree(p),
            ) if mask == self.mask_profile => {
                // Retain the established packed A/G alias policy and exact-two
                // opening requirement; do not reinterpret these as inverse roots.
                self.argument(program, groups, targets, p)
            }
            (
                argument::LookupProfile::CommittedInverseV1,
                argument::ProfiledProof::CommittedInverse(_),
            ) if self.mask_profile == gkr::MaskProfile::PackedV1 => {
                // The public-program walker checks chunk count, approved groups,
                // shared witness identity, byte pairing, native response arities
                // and local inverse inventories before any account is changed.
                let openings = argument::profiled_inverse_opening_roots(
                    program, groups, targets, proof, profile,
                )
                .map_err(|_| Error::Proof)?;
                let allocations =
                    argument::profiled_allocations(proof, profile).map_err(|_| Error::Root)?;
                let mut exact = Vec::new();
                for (root, expected) in allocations {
                    if expected.is_some_and(|n| n == 0 || n > pcs::MAX_NATIVE_OPENINGS) {
                        return Err(Error::Budget);
                    }
                    self.allocate(&root, None)?;
                    if let Some(expected) = expected {
                        self.accounts
                            .get_mut(&root.commitment.root)
                            .ok_or(Error::Root)?
                            .exact_openings = Some(expected);
                        exact.push((root.commitment.root, expected));
                    }
                }
                for (roots, opening) in openings {
                    // Existing accounting registers every actual occurrence,
                    // geometry and auxiliary digest, including repeated views.
                    self.opening(&roots, opening)?;
                }
                if exact.iter().any(|(digest, expected)| {
                    self.accounts
                        .get(digest)
                        .is_none_or(|a| a.openings != *expected)
                }) {
                    return Err(Error::Incomplete);
                }
                Ok(())
            }
            _ => Err(Error::Proof),
        }
    }
}

impl<'a> Coordinator<'a> {
    pub fn verify_input_packet(
        &mut self,
        index: usize,
        packet: &codec::ArgumentPacket,
    ) -> Result<(), Error> {
        self.begin(Event::Input(index))?;
        let component = *inputs::components_for(self.plan.step)
            .get(index)
            .ok_or(Error::Order)?;
        let (program, groups) = inputs::approved(component).map_err(|_| Error::Plan)?;
        let targets =
            inputs::targets(&self.header.statement, component).map_err(|_| Error::Statement)?;
        let context = event_context(self.header, self.plan, Event::Input(index))?;
        let options = self.plan.options(codec::ProofCodec::Legacy);
        self.census.argument_profiled(
            &program,
            &groups,
            &targets,
            &packet.data,
            options.lookup_profile,
        )?;
        options
            .verify_argument(&program, &groups, &targets, &context, packet)
            .map_err(|_| Error::Proof)?;
        self.advance();
        Ok(())
    }

    pub fn verify_join_packet(
        &mut self,
        index: usize,
        packet: &codec::JoinPacket,
    ) -> Result<(), Error> {
        self.begin(Event::WordJoin(index))?;
        let statement = self.join_statement(index)?;
        let spec = &self.plan.joins[index];
        self.census
            .opening(&statement.roots, &packet.data.opening)?;
        self.plan
            .options(codec::ProofCodec::Legacy)
            .verify_join(&spec.plan, &statement, packet)
            .map_err(|_| Error::Proof)?;
        self.advance();
        Ok(())
    }

    pub fn verify_arithmetic_packet(
        &mut self,
        l: &layout::Layout,
        index: usize,
        packet: &codec::ArgumentPacket,
    ) -> Result<(), Error> {
        self.begin(Event::Arithmetic(index))?;
        l.validate().map_err(|_| Error::Layout)?;
        if l.digest() != self.plan.layout_sha256 || l.graph_sha256 != self.plan.graph_sha256 {
            return Err(Error::Layout);
        }
        let (program, groups) =
            layout::approved_part_with_lowering(l, index, self.plan.fp32_lowering)
                .map_err(|_| Error::Plan)?;
        let targets = vec![self.header.root(RootRef::Helper(l.page_count + index))?];
        let context = event_context(self.header, self.plan, Event::Arithmetic(index))?;
        let options = self.plan.options(codec::ProofCodec::Legacy);
        self.census.argument_profiled(
            &program,
            &groups,
            &targets,
            &packet.data,
            options.lookup_profile,
        )?;
        options
            .verify_argument(&program, &groups, &targets, &context, packet)
            .map_err(|_| Error::Proof)?;
        self.advance();
        Ok(())
    }
}

/// Metadata-only physical opening audit for a single registered argument.
/// This uses the same Census walker as the ordered Coordinator, including all
/// fresh inverse helpers and native auxiliary allocations. It does not verify
/// arithmetic, PCS authentication/frontier consumption or package provenance;
/// independently call options.verify_argument before treating it as evidence.
/// This cannot advance a Coordinator or restore allocation/opening state.
pub fn audit_argument_packet_openings_with_options(
    program: &Program,
    groups: &[(String, Vec<Wire>)],
    targets: &[Root],
    packet: &codec::ArgumentPacket,
    options: codec::ProofOptions,
) -> Result<OpeningAudit, Error> {
    options.validate().map_err(|_| Error::Plan)?;
    // Same public chunk rule as the old audit, avoiding a clone of the Program.
    let body_rows = (1usize << kernel::MAX_TRACE_VARIABLES) - 1;
    let chunks = program
        .linear
        .len()
        .saturating_sub(1)
        .max(program.mul.len())
        .max(1)
        .div_ceil(body_rows);
    let extra = match &packet.data {
        argument::ProfiledProof::FractionTree(p) => p.extra.len(),
        argument::ProfiledProof::CommittedInverse(p) => p.extra.len(),
    };
    if !program.shape_ok()
        || chunks > argument::MAX_CHUNKS
        || targets.len() != groups.len()
        || chunks != extra + 1
    {
        return Err(Error::Plan);
    }
    let mut census = Census {
        mask_profile: options.mask_profile,
        accounts: HashMap::new(),
        digests: HashSet::new(),
        masks: 0,
        pending_digests: Vec::new(),
    };
    for (index, root) in targets.iter().enumerate() {
        census.allocate(root, Some(index))?;
    }
    census.argument_profiled(
        program,
        groups,
        targets,
        &packet.data,
        options.lookup_profile,
    )?;
    if census.accounts.values().any(|account| {
        account
            .exact_openings
            .is_some_and(|expected| account.openings != expected)
    }) {
        return Err(Error::Incomplete);
    }
    let mut charges = census
        .accounts
        .iter()
        .map(|(&digest, account)| RootCharge {
            digest,
            variables: account.variables,
            category: if account.endpoint.is_some() {
                ChargeCategory::Endpoint
            } else {
                ChargeCategory::InternalTensor
            },
            native_openings: account.openings,
        })
        .collect::<Vec<_>>();
    charges.sort_by_key(|charge| charge.digest);
    if charges.iter().any(|charge| charge.native_openings == 0) {
        return Err(Error::Proof);
    }
    Ok(OpeningAudit {
        native_openings: charges.iter().map(|charge| charge.native_openings).sum(),
        maximum_native_openings: charges
            .iter()
            .map(|charge| charge.native_openings)
            .max()
            .ok_or(Error::Proof)?,
        masking_trees: census.masks,
        charges,
    })
}
