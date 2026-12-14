//! Public inputs for the Nano verifier. The verifier operator owns the
//! registration; proof and statement files never supply these expectations.

use super::dataset_merkle::{self as dm, DatasetTree, Digest};
use super::f8_contract::NANO_SHAPE;
use super::f8_step_wire::{MAX_EPOCH_STEPS, batch_digest};
use sha2::{Digest as _, Sha256};
use std::fmt::Write as _;

const VERSION: &str = "NANO_F9_REGISTRATION_V1";
const SEQ: usize = NANO_SHAPE.seq as usize;
const M2_SECOND_OFFSET: usize = 8192;
const VOCAB: u16 = 4096;

pub fn batch_offsets(steps: usize, tokens: usize) -> Result<Vec<usize>, String> {
    if !(1..=MAX_EPOCH_STEPS).contains(&steps) {
        return Err(format!("expected 1..={MAX_EPOCH_STEPS} steps"));
    }
    let (offsets, needed) = if steps == 2 {
        (vec![0, M2_SECOND_OFFSET], M2_SECOND_OFFSET + SEQ + 1)
    } else {
        ((0..steps).map(|i| i * SEQ).collect(), steps * SEQ)
    };
    if tokens < needed {
        return Err(format!("training data holds {tokens} tokens; {steps} steps need {needed}"));
    }
    Ok(offsets)
}

pub fn decode_tokens(bytes: &[u8]) -> Result<Vec<u16>, String> {
    if bytes.len() % 2 != 0 {
        return Err("training data must be a whole sequence of little-endian u16 token IDs".into());
    }
    let tokens: Vec<u16> = bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
    if tokens.iter().any(|&token| token >= VOCAB) {
        return Err(format!("training data contains a token ID outside the {VOCAB}-entry vocabulary"));
    }
    Ok(tokens)
}

/// The same fixed windows, domain-separated hashes and padding for both roles.
pub fn dataset_tree(tokens: &[u16]) -> Result<DatasetTree, String> {
    let windows = tokens.len() / SEQ;
    if windows > 1 << 24 {
        return Err("training corpus needs more than 2^24 dataset slots".into());
    }
    let slots = windows.next_power_of_two().max(dm::N_SLOTS as usize);
    let mut digests = Vec::with_capacity(slots);
    digests.extend(tokens.chunks_exact(SEQ).map(|window| Some(digest_tokens(window))));
    digests.resize(slots, None);
    DatasetTree::build(SEQ as u32, &digests)
}

fn digest_tokens(tokens: &[u16]) -> Digest {
    let words: Vec<u32> = tokens.iter().map(|&token| u32::from(token)).collect();
    batch_digest(&words)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ApprovedBatch {
    pub slot: u64,
    pub digest: Digest,
}

#[derive(Debug, Eq, PartialEq)]
pub struct RunRegistration {
    pub train_sha256: Digest,
    pub start: Digest,
    pub dataset_root: Digest,
    pub batches: Vec<ApprovedBatch>,
}

impl RunRegistration {
    pub fn from_approved_data(bytes: &[u8], train_sha256: Digest, start: Digest, steps: usize) -> Result<Self, String> {
        if <[u8; 32]>::from(Sha256::digest(bytes)) != train_sha256 {
            return Err("train.bin does not match the independently supplied SHA-256".into());
        }
        if start == [0; 32] {
            return Err("committed start root is zero".into());
        }
        let tokens = decode_tokens(bytes)?;
        let offsets = batch_offsets(steps, tokens.len())?;
        let dataset_root = dataset_tree(&tokens)?.root();
        let batches: Vec<_> = offsets.into_iter().map(|off| ApprovedBatch {
            slot: (off / SEQ) as u64,
            digest: digest_tokens(&tokens[off..off + SEQ]),
        }).collect();
        let distinct: std::collections::HashSet<_> = batches.iter().map(|batch| batch.digest).collect();
        if distinct.len() != batches.len() {
            return Err("approved schedule repeats a batch".into());
        }
        Ok(Self { train_sha256, start, dataset_root, batches })
    }

    pub fn encode(&self) -> String {
        let mut text = format!("{VERSION}\n{}\n{}\n{}\n{}\n", dm::hex(&self.train_sha256), dm::hex(&self.start),
            dm::hex(&self.dataset_root), self.batches.len());
        for batch in &self.batches {
            writeln!(text, "{} {}", batch.slot, dm::hex(&batch.digest)).expect("write String");
        }
        text
    }

    pub fn decode(text: &str) -> Result<Self, String> {
        let mut lines = text.lines();
        if lines.next() != Some(VERSION) {
            return Err("unknown Nano run registration version".into());
        }
        let mut digest = || lines.next().and_then(|s| dm::parse_hex32(s).ok()).filter(|d| *d != [0; 32])
            .ok_or_else(|| "missing or invalid digest in run registration".to_string());
        let (train_sha256, start, dataset_root) = (digest()?, digest()?, digest()?);
        let count = lines.next().and_then(|s| s.parse::<usize>().ok())
            .filter(|n| (1..=MAX_EPOCH_STEPS).contains(n))
            .ok_or_else(|| "missing or invalid step count in run registration".to_string())?;
        let offsets = batch_offsets(count, usize::MAX)?;
        let mut batches = Vec::with_capacity(count);
        for offset in offsets {
            let slot = (offset / SEQ) as u64;
            let line = lines.next().and_then(|s| s.split_once(' '));
            let row = line.and_then(|(slot, hex)| Some((slot.parse::<u64>().ok()?, dm::parse_hex32(hex).ok()?)));
            match row {
                Some((j, digest)) if j == slot && digest != [0; 32] => batches.push(ApprovedBatch { slot, digest }),
                _ => return Err(format!("missing or invalid batch for approved slot {slot}")),
            }
        }
        let value = Self { train_sha256, start, dataset_root, batches };
        if value.encode() != text {
            return Err("run registration is not canonical".into());
        }
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepared_registration_binds_approved_corpus_and_m2_schedule() {
        let mut tokens = vec![3; 8192 + SEQ + 1];
        tokens[8192..].fill(7);
        let bytes: Vec<u8> = tokens.iter().flat_map(|token: &u16| token.to_le_bytes()).collect();
        let sha = Sha256::digest(&bytes).into();
        let pins = RunRegistration::from_approved_data(&bytes, sha, [1; 32], 2).unwrap();
        assert_eq!(pins.batches.iter().map(|b| b.slot).collect::<Vec<_>>(), [0, 32]);
        let tree = dataset_tree(&tokens).unwrap();
        for batch in &pins.batches {
            tree.open(batch.slot).unwrap().verify(&batch.digest, SEQ as u32, &pins.dataset_root).unwrap();
        }
        assert_eq!(RunRegistration::decode(&pins.encode()).unwrap(), pins);
        assert!(RunRegistration::from_approved_data(&bytes, [2; 32], [1; 32], 2).is_err());
        assert!(RunRegistration::decode(&format!("{}\n", pins.encode())).is_err());
    }
}
