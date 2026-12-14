//! Uniform, explicitly configured transport for normal tiny792 proof streams.
//!
//! The stream magic and every nested proof decoder must match the verifier's
//! selected mode. No auto-detection, fallback, numerical change or weaker
//! verification path is introduced. Existing entry points use Legacy.
use crate::{
    adamw_pcs_wire::PcsEncoding,
    private_training::{argument, tiny_transformer_word_join as join},
};
use serde_json::Value;
use std::{
    ffi::{OsStr, OsString},
    str::FromStr,
};
use zkml_verifier::wire::WireError;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProofCodec {
    #[default]
    Legacy,
    Compact,
}

impl FromStr for ProofCodec {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "legacy" => Ok(Self::Legacy),
            "compact" => Ok(Self::Compact),
            _ => Err("proof codec must be legacy or compact".into()),
        }
    }
}

impl ProofCodec {
    pub fn label(self) -> &'static str {
        match self {
            Self::Legacy => "legacy-v3",
            Self::Compact => "compact-v4",
        }
    }
    pub fn fresh_magic(self) -> &'static [u8; 8] {
        match self {
            Self::Legacy => b"T792ST01",
            Self::Compact => b"T792ST02",
        }
    }
    pub fn chain_magic(self) -> &'static [u8; 8] {
        match self {
            Self::Legacy => b"T792CS01",
            Self::Compact => b"T792CS02",
        }
    }
    pub fn pcs_encoding(self) -> PcsEncoding {
        match self {
            Self::Legacy => PcsEncoding::LegacyV3,
            Self::Compact => PcsEncoding::CompactV4,
        }
    }
    pub fn encode_argument(self, proof: &argument::Proof) -> Vec<u8> {
        argument::proof_to_bytes_with_pcs_encoding(proof, self.pcs_encoding())
    }
    pub fn decode_argument(self, bytes: &[u8]) -> Result<argument::Proof, WireError> {
        argument::proof_from_bytes_with_pcs_encoding(bytes, self.pcs_encoding())
    }
    pub fn encode_join(self, proof: &join::Proof) -> Vec<u8> {
        join::proof_to_bytes_with_pcs_encoding(proof, self.pcs_encoding())
    }
    pub fn decode_join(
        self,
        plan: &join::Plan,
        expected: &join::Statement,
        bytes: &[u8],
    ) -> Result<join::Proof, WireError> {
        join::proof_from_bytes_with_pcs_encoding(plan, expected, bytes, self.pcs_encoding())
    }
    /// Transport metadata is deliberately outside the numerical statement.
    pub fn receipt(self, mut value: Value) -> Value {
        value
            .as_object_mut()
            .expect("internal receipt object")
            .insert("proof_codec".into(), Value::String(self.label().into()));
        value
    }
    /// Old legacy verifiers did not include this field. Compact mode requires
    /// the exact explicit tag, including on initial and final acknowledgements.
    pub fn check_receipt(self, value: &Value) -> Result<(), String> {
        match value.get("proof_codec") {
            Some(Value::String(label)) if label == self.label() => Ok(()),
            None if self == Self::Legacy => Ok(()),
            _ => Err("verifier proof codec acknowledgement mismatch".into()),
        }
    }
    pub fn cli_args(self) -> &'static [&'static str] {
        match self {
            Self::Legacy => &[],
            Self::Compact => &["--codec", "compact"],
        }
    }
    /// Preserve all existing positional arguments; accept only an optional
    /// trailing mode selection. Invalid options fail before any proof work.
    pub fn parse_cli(args: &[OsString], positionals: usize) -> Result<(&[OsString], Self), String> {
        if args.len() == positionals {
            return Ok((args, Self::Legacy));
        }
        if Some(args.len()) != positionals.checked_add(2)
            || args.get(positionals).map(OsString::as_os_str) != Some(OsStr::new("--codec"))
        {
            return Err(
                "expected positional arguments followed optionally by --codec legacy|compact"
                    .into(),
            );
        }
        let mode = args[positionals + 1]
            .to_str()
            .ok_or("proof codec must be UTF-8")?
            .parse()?;
        Ok((&args[..positionals], mode))
    }
}

/// Explicit compiler, lookup and native-opening choices. Legacy constructors
/// preserve the historical numerical Programs, transcript contexts and codecs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProofOptions {
    pub packet_planner: super::super::tiny_transformer_layout::PacketPlanner,
    pub codec: ProofCodec,
    pub mask_profile: crate::adamw_logup_gkr::MaskProfile,
    pub fp32_lowering: super::super::fp32_graph::Fp32Lowering,
    pub lookup_profile: argument::LookupProfile,
    pub native_opening_mode: crate::adamw_native_private_pcs::OpeningMode,
}
#[derive(Clone)]
pub struct ArgumentPacket {
    pub data: argument::ProfiledProof,
    pub native_frontiers: crate::adamw_native_private_pcs::OpeningBundle,
}
#[derive(Clone)]
pub struct JoinPacket {
    pub data: join::Proof,
    pub native_frontiers: crate::adamw_native_private_pcs::OpeningBundle,
}
impl ArgumentPacket {
    pub fn legacy(data: argument::Proof) -> Self {
        Self {
            data: argument::ProfiledProof::FractionTree(data),
            native_frontiers: empty_bundle(),
        }
    }
}
impl JoinPacket {
    pub fn legacy(data: join::Proof) -> Self {
        Self {
            data,
            native_frontiers: empty_bundle(),
        }
    }
}
fn empty_bundle() -> crate::adamw_native_private_pcs::OpeningBundle {
    crate::adamw_native_private_pcs::OpeningBundle { calls: vec![] }
}
fn bundle_limits(join: bool) -> crate::adamw_native_private_pcs::BundleLimits {
    crate::adamw_native_private_pcs::BundleLimits {
        max_calls: if join { 1 } else { 1 << 16 },
        max_responses: if join {
            crate::adamw_native_private_pcs::MAX_ROOTS
        } else {
            1 << 20
        },
        max_bytes: if join {
            join::MAX_PROOF_BYTES
        } else {
            argument::MAX_PROOF_BYTES
        },
    }
}
fn encode_envelope(
    magic: &[u8; 8],
    bundle: &crate::adamw_native_private_pcs::OpeningBundle,
    join: bool,
    append_data: impl FnOnce(&mut Vec<u8>) -> Result<(), WireError>,
) -> Result<Vec<u8>, WireError> {
    let limits = bundle_limits(join);
    let bundle_len = bundle.encoded_len(limits)?;
    let cap = if join {
        join::MAX_PROOF_BYTES
    } else {
        argument::MAX_PROOF_BYTES
    };
    let mut out = magic.to_vec();
    out.extend_from_slice(&[0; 8]);
    let start = out.len();
    append_data(&mut out)?;
    let len = out.len().checked_sub(start).ok_or(WireError::BadLength)?;
    out[8..16].copy_from_slice(&(len as u64).to_le_bytes());
    let final_size = out
        .len()
        .checked_add(8)
        .and_then(|n| n.checked_add(bundle_len))
        .ok_or(WireError::BadLength)?;
    if final_size > cap {
        return Err(WireError::BadLength);
    }
    out.try_reserve_exact(final_size - out.len())
        .map_err(|_| WireError::BadLength)?;
    zkml_verifier::wire::put_len(&mut out, bundle_len);
    bundle.append_to(&mut out, limits)?;
    Ok(out)
}

fn decode_envelope<'a>(
    magic: &[u8; 8],
    bytes: &'a [u8],
    join: bool,
) -> Result<(&'a [u8], crate::adamw_native_private_pcs::OpeningBundle), WireError> {
    let cap = if join {
        join::MAX_PROOF_BYTES
    } else {
        argument::MAX_PROOF_BYTES
    };
    if bytes.len() > cap {
        return Err(WireError::BadLength);
    }
    let mut r = zkml_verifier::wire::Reader::new(bytes);
    if r.take(8)? != magic {
        return Err(WireError::BadFraming);
    }
    let n = r.read_len()?;
    if n > cap || n > r.remaining() {
        return Err(WireError::BadLength);
    }
    let data = r.take(n)?;
    let n = r.read_len()?;
    if n > cap || n > r.remaining() {
        return Err(WireError::BadLength);
    }
    let bundle = crate::adamw_native_private_pcs::OpeningBundle::from_bytes(
        r.take(n)?,
        bundle_limits(join),
    )?;
    r.finish()?;
    Ok((data, bundle))
}
impl Default for ProofOptions {
    fn default() -> Self {
        Self::new(
            ProofCodec::Legacy,
            crate::adamw_logup_gkr::MaskProfile::SeparateV1,
        )
    }
}
impl ProofOptions {
    pub const fn new(codec: ProofCodec, mask_profile: crate::adamw_logup_gkr::MaskProfile) -> Self {
        Self {
            codec,
            mask_profile,
            packet_planner: super::super::tiny_transformer_layout::PacketPlanner::ConservativeV1,
            fp32_lowering: super::super::fp32_graph::Fp32Lowering::IndependentV1,
            lookup_profile: argument::LookupProfile::FractionTree(mask_profile),
            native_opening_mode: crate::adamw_native_private_pcs::OpeningMode::Paths,
        }
    }
    pub fn with_packet_planner(mut self, planner: super::super::tiny_transformer_layout::PacketPlanner) -> Self {
        self.packet_planner = planner;
        self
    }
    pub fn with_fp32_lowering(mut self, lowering: super::super::fp32_graph::Fp32Lowering) -> Self {
        self.fp32_lowering = lowering;
        self
    }
    pub fn with_lookup_profile(mut self, lookup: argument::LookupProfile) -> Self {
        self.lookup_profile = lookup;
        self
    }
    pub fn with_native_opening_mode(
        mut self,
        mode: crate::adamw_native_private_pcs::OpeningMode,
    ) -> Self {
        self.native_opening_mode = mode;
        self
    }
    pub fn validate(self) -> Result<(), String> {
        if self.packet_planner != super::super::tiny_transformer_layout::PacketPlanner::ConservativeV1
            && self.fp32_lowering != super::super::fp32_graph::Fp32Lowering::SharedDecodeV1 {
            return Err("shared-cost packet planner requires --fp32-lowering shared".into());
        }
        match self.lookup_profile {
            argument::LookupProfile::FractionTree(mask) if mask == self.mask_profile => Ok(()),
            argument::LookupProfile::CommittedInverseV1 if self.mask_profile == crate::adamw_logup_gkr::MaskProfile::PackedV1 => Ok(()),
            _ => Err("lookup profile requires matching mask selection; inverse requires --mask-profile packed".into()),
        }
    }
    pub fn is_registered_variant(self) -> bool {
        self.packet_planner != super::super::tiny_transformer_layout::PacketPlanner::ConservativeV1
            || self.fp32_lowering != super::super::fp32_graph::Fp32Lowering::IndependentV1
            || self.lookup_profile != argument::LookupProfile::FractionTree(self.mask_profile)
            || self.native_opening_mode != crate::adamw_native_private_pcs::OpeningMode::Paths
    }
    pub fn profile_label(self) -> &'static str {
        self.mask_profile_label()
    }
    pub fn mask_profile_label(self) -> &'static str {
        match self.mask_profile {
            crate::adamw_logup_gkr::MaskProfile::SeparateV1 => "separate-v1",
            crate::adamw_logup_gkr::MaskProfile::PackedV1 => "packed-v1",
        }
    }
    pub fn lookup_label(self) -> &'static str {
        match self.lookup_profile {
            argument::LookupProfile::FractionTree(_) => "fraction-tree",
            argument::LookupProfile::CommittedInverseV1 => "inverse",
        }
    }
    pub fn native_label(self) -> &'static str {
        match self.native_opening_mode {
            crate::adamw_native_private_pcs::OpeningMode::Paths => "paths",
            crate::adamw_native_private_pcs::OpeningMode::Multiproof => "multiproof",
        }
    }
    pub fn bind_context(self, base: &[u8]) -> Vec<u8> {
        if !self.is_registered_variant() {
            return base.to_vec();
        }
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(b"TINY792-REGISTERED-PROOF-VARIANTS-v1\0");
        h.update((base.len() as u64).to_le_bytes());
        h.update(base);
        if self.fp32_lowering == super::super::fp32_graph::Fp32Lowering::SharedDecodeV1 {
            h.update(super::super::fp32_graph::SHARED_DECODE_LOWERING_POLICY);
        }
        h.update(self.mask_profile_label().as_bytes());
        h.update([0]);
        h.update(self.fp32_lowering.label().as_bytes());
        h.update([0]);
        h.update(self.lookup_label().as_bytes());
        h.update([0]);
        h.update(self.native_label().as_bytes());
        if self.packet_planner != super::super::tiny_transformer_layout::PacketPlanner::ConservativeV1 {
            h.update(b"\0packet-planner\0");
            h.update(self.packet_planner.label().as_bytes());
        }
        h.finalize().to_vec()
    }
    pub fn fresh_magic(self) -> &'static [u8; 8] {
        if self.is_registered_variant() {
            return b"T792ST05";
        }
        match (self.mask_profile, self.codec) {
            (crate::adamw_logup_gkr::MaskProfile::SeparateV1, _) => self.codec.fresh_magic(),
            (_, ProofCodec::Legacy) => b"T792ST03",
            (_, ProofCodec::Compact) => b"T792ST04",
        }
    }
    pub fn chain_magic(self) -> &'static [u8; 8] {
        if self.is_registered_variant() {
            return b"T792CS05";
        }
        match (self.mask_profile, self.codec) {
            (crate::adamw_logup_gkr::MaskProfile::SeparateV1, _) => self.codec.chain_magic(),
            (_, ProofCodec::Legacy) => b"T792CS03",
            (_, ProofCodec::Compact) => b"T792CS04",
        }
    }
    pub fn encode_argument(self, proof: &ArgumentPacket) -> Result<Vec<u8>, WireError> {
        self.validate().map_err(|_| WireError::NonCanonical)?;
        if self.native_opening_mode == crate::adamw_native_private_pcs::OpeningMode::Paths {
            if !proof.native_frontiers.calls.is_empty() {
                return Err(WireError::NonCanonical);
            }
            argument::proof_to_bytes_with_lookup_profile(
                &proof.data,
                self.codec.pcs_encoding(),
                self.lookup_profile,
            )
        } else {
            encode_envelope(b"T792AMP1", &proof.native_frontiers, false, |out| {
                argument::proof_append_with_lookup_profile(
                    out,
                    &proof.data,
                    self.codec.pcs_encoding(),
                    self.lookup_profile,
                )
            })
        }
    }
    pub fn decode_argument(self, bytes: &[u8]) -> Result<ArgumentPacket, WireError> {
        self.validate().map_err(|_| WireError::NonCanonical)?;
        let (data, native_frontiers) =
            if self.native_opening_mode == crate::adamw_native_private_pcs::OpeningMode::Paths {
                (bytes, empty_bundle())
            } else {
                decode_envelope(b"T792AMP1", bytes, false)?
            };
        Ok(ArgumentPacket {
            data: argument::proof_from_bytes_with_lookup_profile(
                data,
                self.codec.pcs_encoding(),
                self.lookup_profile,
            )?,
            native_frontiers,
        })
    }
    pub fn verify_argument(
        self,
        program: &crate::adamw_ssa::Program,
        groups: &[(String, Vec<usize>)],
        targets: &[crate::adamw_native_private_pcs::Root],
        context: &[u8],
        proof: &ArgumentPacket,
    ) -> Result<(), argument::Error> {
        self.verify_argument_with_accelerator(program, groups, targets, context, proof, None)
    }

    pub(crate) fn verify_argument_with_accelerator(
        self,
        program: &crate::adamw_ssa::Program,
        groups: &[(String, Vec<usize>)],
        targets: &[crate::adamw_native_private_pcs::Root],
        context: &[u8],
        proof: &ArgumentPacket,
        accelerator: Option<crate::adamw_native_private_pcs::VerifierAccelerator>,
    ) -> Result<(), argument::Error> {
        use crate::adamw_native_private_pcs::{OpeningMode, VerifierBackend};

        self.validate().map_err(|_| argument::Error::Context)?;
        let mut backend = match (self.native_opening_mode, accelerator) {
            (mode, None) => VerifierBackend::new(mode, &proof.native_frontiers),
            (OpeningMode::Multiproof, Some(accelerator)) => {
                VerifierBackend::accelerated_multiproof(&proof.native_frontiers, accelerator)
            }
            (OpeningMode::Paths, Some(_)) => return Err(argument::Error::Join),
        }
        .map_err(|_| argument::Error::Join)?;
        argument::verify_profiled_with_backend(
            program,
            groups,
            targets,
            context,
            &proof.data,
            self.lookup_profile,
            &mut backend,
        )?;
        backend.finish().map_err(|_| argument::Error::Join)
    }
    pub fn encode_join(self, proof: &JoinPacket) -> Result<Vec<u8>, WireError> {
        self.validate().map_err(|_| WireError::NonCanonical)?;
        if self.native_opening_mode == crate::adamw_native_private_pcs::OpeningMode::Paths {
            if !proof.native_frontiers.calls.is_empty() {
                return Err(WireError::NonCanonical);
            }
            Ok(self.codec.encode_join(&proof.data))
        } else {
            encode_envelope(b"T792JMP1", &proof.native_frontiers, true, |out| {
                join::proof_append_with_pcs_encoding(out, &proof.data, self.codec.pcs_encoding());
                Ok(())
            })
        }
    }
    pub fn decode_join(
        self,
        plan: &join::Plan,
        expected: &join::Statement,
        bytes: &[u8],
    ) -> Result<JoinPacket, WireError> {
        self.validate().map_err(|_| WireError::NonCanonical)?;
        if self.native_opening_mode == crate::adamw_native_private_pcs::OpeningMode::Paths {
            return self
                .codec
                .decode_join(plan, expected, bytes)
                .map(JoinPacket::legacy);
        }
        let (data, native_frontiers) = decode_envelope(b"T792JMP1", bytes, true)?;
        Ok(JoinPacket {
            data: join::proof_from_bytes_with_opening_mode(
                plan,
                expected,
                data,
                self.codec.pcs_encoding(),
                self.native_opening_mode,
            )?,
            native_frontiers,
        })
    }
    pub fn verify_join(
        self,
        plan: &join::Plan,
        expected: &join::Statement,
        proof: &JoinPacket,
    ) -> Result<(), join::Error> {
        let mut backend = crate::adamw_native_private_pcs::VerifierBackend::new(
            self.native_opening_mode,
            &proof.native_frontiers,
        )
        .map_err(|_| join::Error::Opening)?;
        join::verify_with_backend(plan, expected, &proof.data, &mut backend)?;
        backend.finish().map_err(|_| join::Error::Opening)
    }
    pub fn receipt(self, value: Value) -> Value {
        let mut value = self.codec.receipt(value);
        let m = value.as_object_mut().expect("internal receipt object");
        m.insert(
            "mask_profile".into(),
            Value::String(self.profile_label().into()),
        );
        if self.is_registered_variant() {
            m.insert(
                "fp32_lowering".into(),
                Value::String(self.fp32_lowering.label().into()),
            );
            m.insert(
                "lookup_profile".into(),
                Value::String(self.lookup_label().into()),
            );
            m.insert("pcs_auth".into(), Value::String(self.native_label().into()));
        }
        if self.packet_planner != super::super::tiny_transformer_layout::PacketPlanner::ConservativeV1 {
            m.insert("packet_planner".into(), Value::String(self.packet_planner.label().into()));
        }
        value
    }
    pub fn check_receipt(self, value: &Value) -> Result<(), String> {
        self.codec.check_receipt(value)?;
        match value.get("packet_planner") {
            Some(Value::String(label)) if label == self.packet_planner.label() => {},
            None if self.packet_planner == super::super::tiny_transformer_layout::PacketPlanner::ConservativeV1 => {},
            _ => return Err("verifier packet planner acknowledgement mismatch".into()),
        }
        if (self.is_registered_variant()
            || self.mask_profile == crate::adamw_logup_gkr::MaskProfile::PackedV1)
            && value.get("proof_codec").and_then(Value::as_str) != Some(self.codec.label())
        {
            return Err("verifier proof codec acknowledgement missing".into());
        }
        match value.get("mask_profile") {
            Some(Value::String(label)) if label == self.profile_label() => {}
            None if self.mask_profile == crate::adamw_logup_gkr::MaskProfile::SeparateV1 => {}
            _ => return Err("verifier mask profile acknowledgement mismatch".into()),
        }
        for (key, expected) in [
            ("fp32_lowering", self.fp32_lowering.label()),
            ("lookup_profile", self.lookup_label()),
            ("pcs_auth", self.native_label()),
        ] {
            match value.get(key) {
                Some(Value::String(actual)) if actual == expected => {}
                None if !self.is_registered_variant() => {}
                _ => return Err(format!("verifier {key} acknowledgement mismatch")),
            }
        }
        Ok(())
    }
    pub fn cli_args(self) -> Vec<&'static str> {
        let mut out = vec![];
        if self.codec == ProofCodec::Compact {
            out.extend(["--codec", "compact"]);
        }
        if self.mask_profile == crate::adamw_logup_gkr::MaskProfile::PackedV1 {
            out.extend(["--mask-profile", "packed"]);
        }
        if self.fp32_lowering == super::super::fp32_graph::Fp32Lowering::SharedDecodeV1 {
            out.extend(["--fp32-lowering", "shared"]);
        }
        if self.lookup_profile == argument::LookupProfile::CommittedInverseV1 {
            out.extend(["--lookup-profile", "inverse"]);
        }
        if self.native_opening_mode == crate::adamw_native_private_pcs::OpeningMode::Multiproof {
            out.extend(["--pcs-auth", "multiproof"]);
        }
        if self.packet_planner == super::super::tiny_transformer_layout::PacketPlanner::SharedDecodeCostV1 {
            out.extend(["--packet-planner", "shared-cost"]);
        }
        out
    }
    pub fn parse_cli(args: &[OsString], positionals: usize) -> Result<(&[OsString], Self), String> {
        let tail = args
            .get(positionals..)
            .ok_or("missing positional arguments")?;
        if tail.len() > 12 || tail.len() % 2 != 0 {
            return Err("expected unique --codec, --mask-profile, --fp32-lowering, --lookup-profile, --pcs-auth, --packet-planner pairs".into());
        }
        let mut result = Self::default();
        let mut seen = std::collections::HashSet::new();
        let mut inverse = false;
        for pair in tail.chunks_exact(2) {
            let k = pair[0].to_str().ok_or("option must be UTF-8")?;
            let v = pair[1].to_str().ok_or("option value must be UTF-8")?;
            if !seen.insert(k) {
                return Err("repeated proof option".into());
            }
            match (k, v) {
                ("--codec", _) => result.codec = v.parse()?,
                ("--mask-profile", "separate") => {
                    result.mask_profile = crate::adamw_logup_gkr::MaskProfile::SeparateV1
                }
                ("--mask-profile", "packed") => {
                    result.mask_profile = crate::adamw_logup_gkr::MaskProfile::PackedV1
                }
                ("--fp32-lowering", "independent") => {
                    result.fp32_lowering = super::super::fp32_graph::Fp32Lowering::IndependentV1
                }
                ("--fp32-lowering", "shared") => {
                    result.fp32_lowering = super::super::fp32_graph::Fp32Lowering::SharedDecodeV1
                }
                ("--packet-planner", "conservative") => {},
                ("--packet-planner", "shared-cost") => result.packet_planner = super::super::tiny_transformer_layout::PacketPlanner::SharedDecodeCostV1,
                ("--lookup-profile", "fraction-tree") => {}
                ("--lookup-profile", "inverse") => inverse = true,
                ("--pcs-auth", "paths") => {}
                ("--pcs-auth", "multiproof") => {
                    result.native_opening_mode =
                        crate::adamw_native_private_pcs::OpeningMode::Multiproof
                }
                _ => return Err("unknown proof option or value".into()),
            }
        }
        result.lookup_profile = if inverse {
            argument::LookupProfile::CommittedInverseV1
        } else {
            argument::LookupProfile::FractionTree(result.mask_profile)
        };
        result.validate()?;
        Ok((&args[..positionals], result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn args(values: &[&str]) -> Vec<OsString> {
        values.iter().map(OsString::from).collect()
    }

    #[test]
    fn stream_codec_default_magics_and_cli_are_explicit_and_strict() {
        assert_eq!(ProofCodec::default(), ProofCodec::Legacy);
        assert_eq!(ProofCodec::Legacy.fresh_magic(), b"T792ST01");
        assert_eq!(ProofCodec::Legacy.chain_magic(), b"T792CS01");
        assert_eq!(ProofCodec::Compact.fresh_magic(), b"T792ST02");
        assert_eq!(ProofCodec::Compact.chain_magic(), b"T792CS02");
        assert_eq!(
            ProofCodec::parse_cli(&args(&["expected"]), 1).unwrap().1,
            ProofCodec::Legacy
        );
        for (text, mode) in [
            ("legacy", ProofCodec::Legacy),
            ("compact", ProofCodec::Compact),
        ] {
            let input = args(&["expected", "--codec", text]);
            let (positional, actual) = ProofCodec::parse_cli(&input, 1).unwrap();
            assert_eq!(positional, &input[..1]);
            assert_eq!(actual, mode);
        }
        for input in [
            args(&[]),
            args(&["expected", "--codec"]),
            args(&["expected", "--codec", "auto"]),
            args(&["expected", "--unknown", "compact"]),
            args(&["expected", "--codec", "compact", "--codec", "legacy"]),
            args(&["--codec", "compact", "expected"]),
        ] {
            assert!(ProofCodec::parse_cli(&input, 1).is_err());
        }
        assert!(ProofCodec::parse_cli(&args(&[]), usize::MAX).is_err());
    }
    #[test]
    fn stream_codec_receipts_bind_mode_without_promoting_partial_success() {
        let partial =
            json!({"whole_chain_verified":false,"whole_stream_verified":false,"verified_event":0});
        assert!(ProofCodec::Legacy.check_receipt(&partial).is_ok());
        assert!(ProofCodec::Compact.check_receipt(&partial).is_err());
        for mode in [ProofCodec::Legacy, ProofCodec::Compact] {
            let stamped = mode.receipt(partial.clone());
            assert!(mode.check_receipt(&stamped).is_ok());
            assert_eq!(stamped["whole_chain_verified"], false);
            assert_eq!(stamped["whole_stream_verified"], false);
            let other = if mode == ProofCodec::Legacy {
                ProofCodec::Compact
            } else {
                ProofCodec::Legacy
            };
            assert!(other.check_receipt(&stamped).is_err());
        }
        for bad in [
            json!(null),
            json!(3),
            json!(false),
            json!("compact"),
            json!("COMPACT-V4"),
        ] {
            assert!(
                ProofCodec::Compact
                    .check_receipt(&json!({"proof_codec":bad}))
                    .is_err()
            );
        }
    }
    #[test]
    fn proof_options_bind_unique_profiles_magics_and_cli_without_inference() {
        use crate::adamw_logup_gkr::MaskProfile::{PackedV1, SeparateV1};
        let mut fresh = std::collections::HashSet::new();
        let mut chain = std::collections::HashSet::new();
        for codec in [ProofCodec::Legacy, ProofCodec::Compact] {
            for profile in [SeparateV1, PackedV1] {
                let options = ProofOptions::new(codec, profile);
                assert!(fresh.insert(*options.fresh_magic()));
                assert!(chain.insert(*options.chain_magic()));
                let mut argv = args(&["expected"]);
                argv.extend(options.cli_args().iter().map(OsString::from));
                let (positional, parsed) = ProofOptions::parse_cli(&argv, 1).unwrap();
                assert_eq!(positional, args(&["expected"]));
                assert_eq!(parsed, options);
                let alternate = args(&[
                    "expected",
                    "--mask-profile",
                    if profile == PackedV1 {
                        "packed"
                    } else {
                        "separate"
                    },
                    "--codec",
                    if codec == ProofCodec::Compact {
                        "compact"
                    } else {
                        "legacy"
                    },
                ]);
                assert_eq!(ProofOptions::parse_cli(&alternate, 1).unwrap().1, options);
            }
        }
        assert_eq!(
            ProofOptions::default().fresh_magic(),
            ProofCodec::Legacy.fresh_magic()
        );
        assert_eq!(
            ProofOptions::default().chain_magic(),
            ProofCodec::Legacy.chain_magic()
        );
        for argv in [
            args(&[]),
            args(&["expected", "--mask-profile"]),
            args(&["expected", "--mask-profile", "auto"]),
            args(&["expected", "--mask-profile", "PackedV1"]),
            args(&[
                "expected",
                "--mask-profile",
                "packed",
                "--mask-profile",
                "packed",
            ]),
            args(&["expected", "--codec", "legacy", "--codec", "compact"]),
            args(&["expected", "--unknown", "packed"]),
            args(&["expected", "--codec", "compact", "--mask-profile"]),
            args(&["--mask-profile", "packed", "expected"]),
        ] {
            assert!(ProofOptions::parse_cli(&argv, 1).is_err(), "{argv:?}");
        }
        assert!(ProofOptions::parse_cli(&args(&[]), usize::MAX).is_err());
    }
    #[test]
    fn proof_options_receipts_require_both_packed_tags_and_preserve_partial_flags() {
        use crate::adamw_logup_gkr::MaskProfile::{PackedV1, SeparateV1};
        let partial = json!({"whole_stream_verified":false,"whole_chain_verified":false});
        for codec in [ProofCodec::Legacy, ProofCodec::Compact] {
            for profile in [SeparateV1, PackedV1] {
                let options = ProofOptions::new(codec, profile);
                let receipt = options.receipt(partial.clone());
                assert!(options.check_receipt(&receipt).is_ok());
                assert_eq!(receipt["whole_stream_verified"], false);
                assert_eq!(receipt["whole_chain_verified"], false);
                for other_codec in [ProofCodec::Legacy, ProofCodec::Compact] {
                    for other_profile in [SeparateV1, PackedV1] {
                        let other = ProofOptions::new(other_codec, other_profile);
                        assert_eq!(other.check_receipt(&receipt).is_ok(), other == options);
                    }
                }
                let mut no_profile = receipt.clone();
                no_profile.as_object_mut().unwrap().remove("mask_profile");
                assert_eq!(
                    options.check_receipt(&no_profile).is_ok(),
                    profile == SeparateV1
                );
                if profile == PackedV1 {
                    let mut no_codec = receipt.clone();
                    no_codec.as_object_mut().unwrap().remove("proof_codec");
                    assert!(options.check_receipt(&no_codec).is_err());
                }
                for bad in [
                    json!(null),
                    json!(false),
                    json!(1),
                    json!("packed"),
                    json!("PACKED-V1"),
                ] {
                    let mut wrong = receipt.clone();
                    wrong["mask_profile"] = bad;
                    assert!(options.check_receipt(&wrong).is_err());
                }
            }
        }
        assert!(ProofOptions::default().check_receipt(&partial).is_ok());
    }
    #[test]
    fn argument_profile_and_transport_tags_are_independent_and_fail_closed() {
        use crate::adamw_logup_gkr::MaskProfile::{PackedV1, SeparateV1};
        for (codec, profile, magic) in [
            (ProofCodec::Legacy, SeparateV1, b"PTRNGK01"),
            (ProofCodec::Compact, SeparateV1, b"PTRNGK04"),
            (ProofCodec::Legacy, PackedV1, b"PTRNGP01"),
            (ProofCodec::Compact, PackedV1, b"PTRNGP04"),
        ] {
            for c in [ProofCodec::Legacy, ProofCodec::Compact] {
                for p in [SeparateV1, PackedV1] {
                    if c != codec || p != profile {
                        assert!(matches!(
                            ProofOptions::new(c, p).decode_argument(magic),
                            Err(WireError::BadFraming)
                        ));
                    }
                }
            }
        }
    }
}
