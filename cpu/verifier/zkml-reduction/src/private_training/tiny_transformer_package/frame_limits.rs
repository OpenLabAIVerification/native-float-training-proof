//! Frame limits from the verifier's approved public shape, never from a receipt
//! or a prover-supplied circuit. These upper bounds transcribe the canonical
//! fixed-width codecs. Arithmetic uses layout Shape bounds, so it need not
//! compile a large gadget twice. Compact worst cases allow every path digest
//! to be unique; measured compression is not a parser assumption.
use super::{codec::ProofCodec, *};

fn arity(words: usize) -> usize {
    (usize::BITS - words.max(2).saturating_sub(1).leading_zeros()) as usize
}
fn natural(n: usize) -> usize {
    n.max(pcs::MIN_VARIABLES)
}
struct Sizes(ProofCodec, gkr::MaskProfile);
impl Sizes {
    fn response(&self, variables: usize) -> Result<u128, Error> {
        let root = Root {
            variables,
            commitment: LigeroCommitment::with_hiding([0; 32], true),
        };
        let (rows, columns, encoded, pad) = pcs::geometry(&root).map_err(|_| Error::Plan)?;
        let depth = encoded.trailing_zeros() as u128;
        let mut bytes = 88
            + 32 * (columns + pad) as u128
            + pcs::QUERIES as u128 * (104 + 8 * rows as u128 + 96 * depth);
        if self.0 == ProofCodec::Compact {
            // At worst the dictionary repeats every old digest byte, plus one
            // u16 per path occurrence and the dictionary's u64 length.
            bytes += 8 + 6 * pcs::QUERIES as u128 * depth;
        }
        Ok(bytes)
    }
    fn joint(&self, roots: &[usize]) -> Result<u128, Error> {
        roots
            .iter()
            .try_fold(16, |size, &n| Ok(size + self.response(n)?))
    }
    fn relation(&self, n: usize, terminal: &[usize]) -> Result<u128, Error> {
        // Packed replaces two 41-byte roots by one plus 40 fixed layout bytes,
        // and uses one physical helper in the joint terminal opening. SSA
        // kernels below are deliberately unchanged by this LogUp profile.
        let (fixed, terminal) = match self.1 {
            gkr::MaskProfile::SeparateV1 => (234, terminal),
            gkr::MaskProfile::PackedV1 => {
                if terminal.len() < 2 || terminal[terminal.len() - 2..] != [15, 15] {
                    return Err(Error::Plan);
                }
                (233, &terminal[..terminal.len() - 1])
            }
        };
        Ok(fixed + 168 * n as u128 + self.joint(&[15])? + self.joint(terminal)?)
    }
    fn tree(&self, k: usize) -> Result<u128, Error> {
        self.relation(
            k.max(1),
            &[
                natural(k + 1),
                natural(k + 1),
                natural(k + 2),
                natural(k + 2),
                15,
                15,
            ],
        )
    }
    fn wiring(&self, nw: usize, nr: usize, witness: usize, operands: usize) -> Result<u128, Error> {
        let mut bytes = 89 + 82 * (nr + nw + 2) as u128 + self.relation(1, &[15; 7])?;
        for k in 0..nr {
            bytes += self.tree(k)?;
        }
        for k in 0..nw {
            bytes += self.tree(k)?;
        }
        Ok(bytes
            + self.joint(&[
                natural(nr + 1),
                natural(nr + 1),
                operands,
                natural(nw + 1),
                natural(nw + 1),
                witness,
            ])?)
    }
    fn bytes_lookup(&self, nb: usize) -> Result<u128, Error> {
        let mut bytes = 130 + 82 * (nb + 8 + 2) as u128 + self.relation(1, &[15; 7])?;
        for k in 0..nb {
            bytes += self.tree(k)?;
        }
        for k in 0..8 {
            bytes += self.tree(k)?;
        }
        Ok(bytes + self.joint(&[natural(nb + 1), natural(nb + 1), natural(nb), 15, 15, 15])?)
    }
    fn inverse_wiring(
        &self,
        nw: usize,
        nr: usize,
        witness: usize,
        operands: usize,
    ) -> Result<u128, Error> {
        Ok(372
            + 168 * (nw.max(1) + nr.max(1)) as u128
            + self.joint(&[15])?
            + self.joint(&[operands, natural(nr + 1), 15])?
            + self.joint(&[15])?
            + self.joint(&[witness, natural(nw + 1), 15])?
            + self.joint(&[natural(nr + 1), natural(nw + 1)])?)
    }
    fn inverse_bytes(&self, nb: usize) -> Result<u128, Error> {
        Ok(227
            + 168 * nb.max(1) as u128
            + self.joint(&[15])?
            + self.joint(&[natural(nb), natural(nb + 1), 15])?
            + self.joint(&[natural(nb + 1), 15])?)
    }
    fn kernel(&self, n: usize, witness: usize, primary: bool) -> Result<u128, Error> {
        let family =
            202 + 168 * n as u128 + self.joint(&[15])? + self.joint(&[natural(n + 3), 15, 15])?;
        let root = [witness];
        Ok(16 + self.joint(if primary { &root } else { &[] })? + 2 * family)
    }
}

/// Upper bound for an argument with these public gate and boundary dimensions.
/// All context hashes emitted by this package have exactly 32 bytes. No private
/// assignment is consulted. Package inputs use exact approved dimensions.
/// Package arithmetic uses one <=PAGE_WORDS port; with that fixed minimum
/// source geometry, its Shape upper bounds safely cover chunk/tree transitions.
/// This is not a monotonicity claim for arbitrary multi-geometry role layouts.
pub fn argument_limit(
    shape: layout::Shape,
    group_lengths: &[usize],
    codec: ProofCodec,
) -> Result<usize, Error> {
    argument_limit_with_profile(shape, group_lengths, codec, gkr::MaskProfile::SeparateV1)
}

pub fn argument_limit_with_profile(
    shape: layout::Shape,
    group_lengths: &[usize],
    codec: ProofCodec,
    mask_profile: gkr::MaskProfile,
) -> Result<usize, Error> {
    argument_limit_with_options(
        shape,
        group_lengths,
        codec::ProofOptions::new(codec, mask_profile),
    )
}
pub fn argument_limit_with_options(
    shape: layout::Shape,
    group_lengths: &[usize],
    options: codec::ProofOptions,
) -> Result<usize, Error> {
    options.validate().map_err(|_| Error::Plan)?;
    let codec = options.codec;
    let mask_profile = options.mask_profile;
    let inverse = options.lookup_profile == argument::LookupProfile::CommittedInverseV1;
    if !shape.supported()
        || shape.wires < 2
        || group_lengths.is_empty()
        || group_lengths.len() > step_layout::MAX_ROLES
        || group_lengths.iter().any(|&n| n == 0 || n > shape.wires)
    {
        return Err(Error::Plan);
    }
    let mut lengths = group_lengths.to_vec();
    if shape.bytes != 0 {
        lengths.push(shape.bytes);
    }
    let groups = lengths
        .iter()
        .enumerate()
        .map(|(i, &n)| (format!("frame-limit-{i}"), vec![0; n]))
        .collect::<Vec<_>>();
    let ports = step_layout::plan(shape.wires, &groups).map_err(|_| Error::Plan)?;
    let nw = arity(shape.wires);
    let witness = natural(nw);
    let sizes = Sizes(codec, mask_profile);
    let mut total = 66u128;
    let mut calls = 0usize;
    let mut responses = 0usize;
    let wire_counts = |nw: usize, nr: usize| {
        if inverse {
            (5, 10)
        } else {
            (2 * (nw + nr + 1) + 1, 8 * (nw + nr + 1) + 6)
        }
    };
    let limit = layout::KERNEL_BODY_ROWS;
    for i in 0..shape.kernel_chunks() {
        let linear = 1 + shape
            .linear
            .saturating_sub(1)
            .saturating_sub(i * limit)
            .min(limit);
        let mul = shape.mul.saturating_sub(i * limit).min(limit);
        let n = arity(linear.max(mul).max(2)).max(kernel::MIN_TRACE_VARIABLES);
        total += 202
            + sizes.kernel(n, witness, i == 0)?
            + 8
            + if inverse {
                sizes.inverse_wiring(nw, n + 3, witness, natural(n + 3))?
            } else {
                sizes.wiring(nw, n + 3, witness, natural(n + 3))?
            };
        calls += if i == 0 { 5 } else { 4 };
        responses += if i == 0 { 9 } else { 8 };
        let (c, r) = wire_counts(nw, n + 3);
        calls += c;
        responses += r;
    }
    total += 8 + if inverse {
        sizes.inverse_wiring(nw, ports.variables, witness, ports.variables)?
    } else {
        sizes.wiring(nw, ports.variables, witness, ports.variables)?
    };
    let (c, r) = wire_counts(nw, ports.variables);
    calls += c;
    responses += r;
    let target = lengths
        .into_iter()
        .map(|n| natural(arity(n)))
        .collect::<Vec<_>>();
    for batch in target.chunks(step_layout::BATCH_SIZE) {
        let mut distinct = batch.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        let mut roots = vec![ports.variables; distinct.len()];
        roots.extend_from_slice(batch);
        total += 8 + sizes.joint(&roots)?;
        calls += 1;
        responses += roots.len();
    }
    if shape.bytes != 0 {
        let nb = arity(shape.bytes.max(2));
        total += if inverse {
            57 + sizes.inverse_bytes(nb)?
        } else {
            49 + sizes.bytes_lookup(nb)?
        };
        if inverse {
            calls += 3;
            responses += 6;
        } else {
            calls += 2 * (nb + 9) + 1;
            responses += 8 * (nb + 9) + 6;
        }
    }
    if options.native_opening_mode == pcs::OpeningMode::Multiproof {
        // Pathless data plus positional frontiers has no more hash nodes than
        // the old full paths. Add only explicit envelope/bundle length fields.
        total += 40 + 8 * calls as u128 + 24 * responses as u128;
    }
    Ok(usize::try_from(total)
        .map_err(|_| Error::Budget)?
        .min(argument::MAX_PROOF_BYTES))
}

/// Geometry-exact legacy bound, conservative dictionary bound in compact mode.
pub fn join_limit(
    plan: &join::Plan,
    st: &join::Statement,
    codec: ProofCodec,
) -> Result<usize, Error> {
    st.validate(plan).map_err(|_| Error::Plan)?;
    let size = 16
        + Sizes(codec, gkr::MaskProfile::SeparateV1)
            .joint(&st.roots.iter().map(|r| r.variables).collect::<Vec<_>>())?;
    Ok(usize::try_from(size)
        .map_err(|_| Error::Budget)?
        .min(join::MAX_PROOF_BYTES))
}

pub fn join_limit_with_options(
    plan: &join::Plan,
    st: &join::Statement,
    options: codec::ProofOptions,
) -> Result<usize, Error> {
    options.validate().map_err(|_| Error::Plan)?;
    let old = join_limit(plan, st, options.codec)?;
    let extra = if options.native_opening_mode == pcs::OpeningMode::Multiproof {
        48 + 24 * st.roots.len()
    } else {
        0
    };
    Ok(old
        .checked_add(extra)
        .ok_or(Error::Budget)?
        .min(join::MAX_PROOF_BYTES))
}

pub fn event_limit(
    l: &layout::Layout,
    plan: &Plan,
    header: &Header,
    event: Event,
    codec: ProofCodec,
) -> Result<usize, Error> {
    if l.digest() != plan.layout_sha256
        || l.graph_sha256 != plan.graph_sha256
        || !plan.events.contains(&event)
    {
        return Err(Error::Plan);
    }
    match event {
        Event::Input(i) => {
            let component = *inputs::components_for(plan.step)
                .get(i)
                .ok_or(Error::Plan)?;
            let (program, groups) = inputs::approved(component).map_err(|_| Error::Plan)?;
            argument_limit_with_options(
                layout::Shape::of(&program),
                &groups.iter().map(|(_, g)| g.len()).collect::<Vec<_>>(),
                plan.options(codec),
            )
        }
        Event::Arithmetic(i) => {
            let part = l.parts.get(i).ok_or(Error::Plan)?;
            argument_limit_with_options(
                part.estimated,
                &[part.port_nodes.len()],
                plan.options(codec),
            )
        }
        Event::WordJoin(i) => {
            let spec = plan.joins.get(i).ok_or(Error::Plan)?;
            let st = join::Statement::new(
                &spec.plan,
                spec.roots
                    .iter()
                    .map(|&r| header.root(r))
                    .collect::<Result<Vec<_>, _>>()?,
                event_context(header, plan, event)?,
            )
            .map_err(|_| Error::Plan)?;
            join_limit_with_options(&spec.plan, &st, plan.options(codec))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_input_shape_limits_are_bounded_and_compact_allows_worst_case_dictionary() {
        let mut unique = BTreeSet::new();
        for component in inputs::DIAGNOSTIC_COMPONENTS {
            let (p, groups) = inputs::approved(component).unwrap();
            let lengths = groups
                .iter()
                .map(|(_, wires)| wires.len())
                .collect::<Vec<_>>();
            let legacy =
                argument_limit(layout::Shape::of(&p), &lengths, ProofCodec::Legacy).unwrap();
            let compact =
                argument_limit(layout::Shape::of(&p), &lengths, ProofCodec::Compact).unwrap();
            assert!(legacy > 0 && legacy < argument::MAX_PROOF_BYTES);
            assert!(compact > legacy && compact < argument::MAX_PROOF_BYTES);
            unique.insert(legacy);
            if component == inputs::Component::TokenBinding {
                // Source-matched legacy codec formula; this is a byte census,
                // not a cryptographic acceptance substitute.
                assert_eq!(legacy, 611_802_102);
                assert!(compact >= 417_088_694); // retained genuine compact prefix
                println!("token_binding_legacy_frame_limit={legacy}");
            }
        }
        assert!(unique.len() >= 4);
        assert!(argument_limit(layout::Shape::default(), &[1], ProofCodec::Legacy).is_err());
        assert!(argument_limit(layout::INPUT_COST, &[0], ProofCodec::Legacy).is_err());
    }
    #[test]
    fn join_limits_match_existing_exact_geometry_and_depend_on_root_count() {
        let mut plan = carried::carry_plan().unwrap();
        let roots = plan
            .slots
            .iter()
            .enumerate()
            .map(|(i, _)| Root {
                variables: 15,
                commitment: LigeroCommitment::with_hiding([i as u8 + 1; 32], true),
            })
            .collect::<Vec<_>>();
        let st = join::Statement::new(&plan, roots.clone(), b"limit-test".to_vec()).unwrap();
        let legacy = join_limit(&plan, &st, ProofCodec::Legacy).unwrap();
        assert_eq!(legacy, join::native_proof_bytes(&plan, &st).unwrap() + 16);
        assert!(join_limit(&plan, &st, ProofCodec::Compact).unwrap() > legacy);
        plan.slots.truncate(2);
        plan.pairs.retain(|p| p.left_slot < 2 && p.right_slot < 2);
        let two = join::Statement::new(&plan, roots[..2].to_vec(), b"limit-test".to_vec()).unwrap();
        assert!(join_limit(&plan, &two, ProofCodec::Legacy).unwrap() < legacy);
    }
    #[test]
    fn single_port_shape_bounds_cover_geometry_and_kernel_chunk_transitions() {
        let high = layout::Shape {
            wires: 1 << 20,
            linear: 3 * layout::KERNEL_BODY_ROWS,
            mul: 1 << 19,
            bytes: 1 << 18,
        };
        for codec in [ProofCodec::Legacy, ProofCodec::Compact] {
            let maximum = argument_limit(high, &[16384], codec).unwrap();
            for wires in [32768, 32769, 65536, 65537, 1 << 20] {
                for linear in [
                    2,
                    layout::KERNEL_BODY_ROWS,
                    layout::KERNEL_BODY_ROWS + 1,
                    2 * layout::KERNEL_BODY_ROWS + 1,
                ] {
                    for bytes in [0, 1, 32768, 32769, 1 << 18] {
                        let lower = layout::Shape {
                            wires,
                            linear,
                            mul: 1,
                            bytes,
                        };
                        assert!(argument_limit(lower, &[16384], codec).unwrap() <= maximum);
                    }
                }
            }
        }
    }
    #[test]
    fn packed_limits_remove_one_native_response_per_logup_relation_and_keep_kernels() {
        let old = Sizes(ProofCodec::Legacy, gkr::MaskProfile::SeparateV1);
        let new = Sizes(ProofCodec::Legacy, gkr::MaskProfile::PackedV1);
        for n in [1, 8, 15, 22] {
            assert_eq!(
                old.relation(n, &[15; 7]).unwrap() - new.relation(n, &[15; 7]).unwrap(),
                old.response(15).unwrap() + 1
            );
            assert_eq!(
                old.kernel(n.min(kernel::MAX_TRACE_VARIABLES), 15, true)
                    .unwrap(),
                new.kernel(n.min(kernel::MAX_TRACE_VARIABLES), 15, true)
                    .unwrap()
            );
        }
        for codec in [ProofCodec::Legacy, ProofCodec::Compact] {
            let component = inputs::Component::TokenBinding;
            let (program, groups) = inputs::approved(component).unwrap();
            let lengths = groups.iter().map(|(_, g)| g.len()).collect::<Vec<_>>();
            let separate = argument_limit(layout::Shape::of(&program), &lengths, codec).unwrap();
            let packed = argument_limit_with_profile(
                layout::Shape::of(&program),
                &lengths,
                codec,
                gkr::MaskProfile::PackedV1,
            )
            .unwrap();
            assert!(packed > 0 && packed < separate);
        }
    }
}
