//! Independently verified arithmetic subset with ONE shared physical census.
//! All Header roots are reserved before any adaptive proof allocation. This
//! does not advance a Coordinator or prove any omitted source/page/port join.
use super::*;

pub struct ArithmeticSubsetReport {
    pub reserved_header_roots: usize,
    pub opened_header_roots: usize,
    pub registered_tensor_roots: usize,
    pub registered_distinct_digests: usize,
    pub native_openings: usize,
    pub maximum_native_openings: usize,
    pub masking_trees: usize,
    pub verified_arithmetic_packets: usize,
    /// Header order: all boundaries followed by all retained helpers. These
    /// are actual subset counts; omitted join/input occurrences remain zero.
    pub source_openings: Vec<usize>,
}

/// A bounded two-packet verifier, with no cursor restoration/advance API and
/// no complete-package result. A failure permanently poisons this audit.
pub struct IndependentArithmeticAudit<'a> {
    header: &'a Header,
    plan: &'a Plan,
    layout: &'a layout::Layout,
    options: codec::ProofOptions,
    indices: [usize; 2],
    next: usize,
    poisoned: bool,
    census: Census,
}
impl<'a> IndependentArithmeticAudit<'a> {
    pub fn new(
        expected: &tiny::Statement,
        header: &'a Header,
        plan: &'a Plan,
        l: &'a layout::Layout,
        indices: [usize; 2],
        options: codec::ProofOptions,
    ) -> Result<Self, Error> {
        options.validate().map_err(|_| Error::Plan)?;
        header.validate(expected, plan)?;
        l.validate().map_err(|_| Error::Layout)?;
        if plan.options(options.codec) != options
            || l.digest() != plan.layout_sha256
            || l.graph_sha256 != plan.graph_sha256
            || indices[0].checked_add(1) != Some(indices[1])
            || indices[1] >= l.parts.len()
            || indices
                .iter()
                .any(|&i| !plan.events.contains(&Event::Arithmetic(i)))
        {
            return Err(Error::Plan);
        }
        // Includes every selected and unselected boundary/page/replica/port
        // digest. Later tensor/mask/code-blinder allocations cannot alias one.
        let census = Census::new(header, plan)?;
        Ok(Self {
            header,
            plan,
            layout: l,
            options,
            indices,
            next: 0,
            poisoned: false,
            census,
        })
    }

    pub fn verify_next(
        &mut self,
        index: usize,
        packet: &codec::ArgumentPacket,
    ) -> Result<(), Error> {
        if self.poisoned {
            return Err(Error::Order);
        }
        self.poisoned = true;
        if self.indices.get(self.next) != Some(&index) {
            return Err(Error::Order);
        }
        let (program, groups) =
            layout::approved_part_with_lowering(self.layout, index, self.plan.fp32_lowering)
                .map_err(|_| Error::Plan)?;
        let targets = vec![
            self.header
                .root(RootRef::Helper(self.layout.page_count + index))?,
        ];
        let context = event_context(self.header, self.plan, Event::Arithmetic(index))?;
        // Same registered walker and crypto checks as the ordered Coordinator;
        // no proof-selected program, target, compiler, context or profile.
        self.census.argument_profiled(
            &program,
            &groups,
            &targets,
            &packet.data,
            self.options.lookup_profile,
        )?;
        self.options
            .verify_argument(&program, &groups, &targets, &context, packet)
            .map_err(|_| Error::Proof)?;
        self.next += 1;
        self.poisoned = false;
        Ok(())
    }

    /// Reports this subset only; zero openings on omitted sources are expected.
    pub fn finish_subset(self) -> Result<ArithmeticSubsetReport, Error> {
        if self.poisoned || self.next != self.indices.len() {
            return Err(Error::Incomplete);
        }
        let mut source_openings = vec![0; self.plan.expected_openings.len()];
        let mut required = vec![0; source_openings.len()];
        for index in self.indices {
            let slot = self
                .plan
                .index(RootRef::Helper(self.layout.page_count + index))?;
            required[slot] += 1;
        }
        for account in self.census.accounts.values() {
            if account.openings > pcs::MAX_NATIVE_OPENINGS
                || account
                    .exact_openings
                    .is_some_and(|n| account.openings != n)
            {
                return Err(Error::Budget);
            }
            if let Some(slot) = account.endpoint {
                if slot >= source_openings.len()
                    || account.openings != required[slot]
                    || account.openings > self.plan.expected_openings[slot]
                {
                    return Err(Error::Budget);
                }
                source_openings[slot] = account.openings;
            } else if account.openings == 0 {
                return Err(Error::Incomplete);
            }
        }
        Ok(ArithmeticSubsetReport {
            reserved_header_roots: source_openings.len(),
            opened_header_roots: source_openings.iter().filter(|&&n| n != 0).count(),
            registered_tensor_roots: self.census.accounts.len(),
            registered_distinct_digests: self.census.digests.len(),
            native_openings: self.census.accounts.values().map(|a| a.openings).sum(),
            maximum_native_openings: self
                .census
                .accounts
                .values()
                .map(|a| a.openings)
                .max()
                .unwrap_or(0),
            masking_trees: self.census.masks,
            verified_arithmetic_packets: self.next,
            source_openings,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn root(byte: u8) -> Root {
        Root {
            variables: 15,
            commitment: LigeroCommitment::with_hiding([byte; 32], true),
        }
    }
    fn make_census() -> Census {
        Census {
            mask_profile: gkr::MaskProfile::PackedV1,
            accounts: HashMap::new(),
            digests: HashSet::new(),
            masks: 0,
            pending_digests: Vec::new(),
        }
    }
    #[test]
    fn adaptive_roots_cannot_alias_unselected_reserved_header_roots() {
        let mut census = make_census();
        census.allocate(&root(1), Some(0)).unwrap();
        census.allocate(&root(2), Some(1)).unwrap();
        assert_eq!(census.allocate(&root(2), None), Err(Error::Root));
    }
    #[test]
    fn auxiliary_digests_share_one_inventory_across_packet_boundaries() {
        let mut census = make_census();
        census.allocate(&root(1), Some(0)).unwrap();
        census.allocate(&root(2), Some(1)).unwrap();
        let response = |mask, blind| pcs::Response {
            mask_root: [mask; 32],
            blended: vec![],
            code_blind_root: [blind; 32],
            code_test: vec![],
            queries: vec![],
        };
        census.opening_response(&root(1), &response(3, 4)).unwrap();
        assert_eq!(
            census.opening_response(&root(2), &response(3, 5)),
            Err(Error::Root)
        );
        let mut census = make_census();
        census.allocate(&root(1), Some(0)).unwrap();
        census.allocate(&root(2), Some(1)).unwrap();
        assert_eq!(
            census.opening_response(&root(1), &response(2, 5)),
            Err(Error::Root)
        );
    }
}
