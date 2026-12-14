//! The registered dataset root `H_D` (TV-C12) and the opening of 1 batch slot
//! against it. Author: Deepak Buddha.
//!
//! A domain-separated BLAKE3 Merkle tree over `n_slots` batch slots (a power
//! of 2; Llama Nano 8M registers [`N_SLOTS`] = 256). Slot `j` holds the
//! 32-byte batch digest `bd_j` of 1 step statement; an unused slot holds the
//! empty leaf of its index, so no batch digest opens there:
//!
//! * `leaf(j, bd_j) = BLAKE3("tv/f8/dataset/leaf/v1" || j_le64 || bd_j)`
//! * `empty(j) = BLAKE3("tv/f8/dataset/empty/v1" || j_le64)`
//! * `node(lvl, L, R) = BLAKE3("tv/f8/dataset/node/v1" || lvl_u8 || L || R)`
//! * `H_D = BLAKE3("tv/f8/dataset/root/v1" || n_slots_le64 || seq_len_le32
//!   || root_node)`
//!
//! Level 1 nodes join 2 leaves; the root node sits at level `depth =
//! log2(n_slots)`. The leaf binds its slot index, the node its level and
//! `H_D` the slot count and the sequence length, so a path opens 1 digest at
//! 1 slot of 1 registered tree. The wire form of an opening ([`OPEN_MAGIC`])
//! is strict: fixed fields, `depth` siblings, no trailing byte.

#![forbid(unsafe_code)]

/// Slot count of the Llama Nano 8M dataset registration.
pub const N_SLOTS: u64 = 256;
/// Largest tree depth an opening may claim (`2^32` slots).
pub const MAX_DEPTH: u8 = 32;
/// Magic of the encoded [`DatasetOpening`].
pub const OPEN_MAGIC: &[u8; 8] = b"TVDSOPN1";
/// Refusal prefix of every dataset check.
pub const NAME_DATASET: &str = "tv/f8/dataset";

const DOM_LEAF: &[u8] = b"tv/f8/dataset/leaf/v1";
const DOM_EMPTY: &[u8] = b"tv/f8/dataset/empty/v1";
const DOM_NODE: &[u8] = b"tv/f8/dataset/node/v1";
const DOM_ROOT: &[u8] = b"tv/f8/dataset/root/v1";
const OPEN_FIXED: usize = 8 + 8 + 8 + 1;

pub type Digest = [u8; 32];

fn refuse<T>(why: impl std::fmt::Display) -> Result<T, String> {
    Err(format!("{NAME_DATASET}: {why}"))
}

/// The leaf of slot `j` holding batch digest `bd`.
pub fn leaf(j: u64, bd: &Digest) -> Digest {
    let mut h = blake3::Hasher::new();
    h.update(DOM_LEAF).update(&j.to_le_bytes()).update(bd);
    *h.finalize().as_bytes()
}

/// The leaf of the unused slot `j`.
pub fn empty(j: u64) -> Digest {
    let mut h = blake3::Hasher::new();
    h.update(DOM_EMPTY).update(&j.to_le_bytes());
    *h.finalize().as_bytes()
}

/// The node at level `lvl >= 1` over children `l` and `r`.
pub fn node(lvl: u8, l: &Digest, r: &Digest) -> Digest {
    let mut h = blake3::Hasher::new();
    h.update(DOM_NODE).update(&[lvl]).update(l).update(r);
    *h.finalize().as_bytes()
}

/// `H_D` of a tree of `n_slots` slots, sequences of `seq_len` tokens and
/// root node `root`.
pub fn dataset_root(n_slots: u64, seq_len: u32, root: &Digest) -> Digest {
    let mut h = blake3::Hasher::new();
    h.update(DOM_ROOT).update(&n_slots.to_le_bytes()).update(&seq_len.to_le_bytes()).update(root);
    *h.finalize().as_bytes()
}

/// `log2(n_slots)` for a power of 2 in `2 ..= 2^MAX_DEPTH`.
pub fn depth_of(n_slots: u64) -> Result<u8, String> {
    if n_slots < 2 || !n_slots.is_power_of_two() || n_slots.trailing_zeros() > u32::from(MAX_DEPTH) {
        return refuse(format!("n_slots {n_slots} is not a power of 2 in 2 ..= 2^{MAX_DEPTH}"));
    }
    Ok(n_slots.trailing_zeros() as u8)
}

/// The full tree of 1 dataset registration (prover and registrar side).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DatasetTree {
    pub n_slots: u64,
    pub seq_len: u32,
    filled: Vec<bool>,
    levels: Vec<Vec<Digest>>,
}

impl DatasetTree {
    /// The tree of `slots` (1 entry per slot, `None` for an unused slot).
    pub fn build(seq_len: u32, slots: &[Option<Digest>]) -> Result<DatasetTree, String> {
        let n_slots = slots.len() as u64;
        let depth = depth_of(n_slots)?;
        let mut levels = Vec::with_capacity(usize::from(depth) + 1);
        levels.push(
            slots
                .iter()
                .enumerate()
                .map(|(j, s)| match s {
                    Some(bd) => leaf(j as u64, bd),
                    None => empty(j as u64),
                })
                .collect::<Vec<_>>(),
        );
        for lvl in 1..=depth {
            let prev = &levels[usize::from(lvl) - 1];
            let next: Vec<Digest> = prev.chunks_exact(2).map(|p| node(lvl, &p[0], &p[1])).collect();
            levels.push(next);
        }
        Ok(DatasetTree { n_slots, seq_len, filled: slots.iter().map(Option::is_some).collect(), levels })
    }

    pub fn depth(&self) -> u8 {
        (self.levels.len() - 1) as u8
    }

    /// The registered root `H_D`.
    pub fn root(&self) -> Digest {
        dataset_root(self.n_slots, self.seq_len, &self.levels[self.levels.len() - 1][0])
    }

    /// The opening of the filled slot `slot_idx`.
    pub fn open(&self, slot_idx: u64) -> Result<DatasetOpening, String> {
        if slot_idx >= self.n_slots {
            return refuse(format!("slot {slot_idx} is past the {} slots", self.n_slots));
        }
        if !self.filled[slot_idx as usize] {
            return refuse(format!("slot {slot_idx} holds no batch"));
        }
        let mut idx = slot_idx as usize;
        let mut siblings = Vec::with_capacity(usize::from(self.depth()));
        for lvl in &self.levels[..self.levels.len() - 1] {
            siblings.push(lvl[idx ^ 1]);
            idx >>= 1;
        }
        Ok(DatasetOpening { n_slots: self.n_slots, slot_idx, depth: self.depth(), siblings })
    }
}

/// The path of 1 batch digest to its slot in a registered tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DatasetOpening {
    pub n_slots: u64,
    pub slot_idx: u64,
    pub depth: u8,
    pub siblings: Vec<Digest>,
}

impl DatasetOpening {
    fn check_shape(&self) -> Result<(), String> {
        let d = depth_of(self.n_slots)?;
        if self.depth != d {
            return refuse(format!("depth {} for {} slots, owed {d}", self.depth, self.n_slots));
        }
        if self.siblings.len() != usize::from(d) {
            return refuse(format!("{} siblings for depth {d}", self.siblings.len()));
        }
        if self.slot_idx >= self.n_slots {
            return refuse(format!("slot {} is past the {} slots", self.slot_idx, self.n_slots));
        }
        Ok(())
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(OPEN_FIXED + 32 * self.siblings.len());
        v.extend_from_slice(OPEN_MAGIC);
        v.extend_from_slice(&self.n_slots.to_le_bytes());
        v.extend_from_slice(&self.slot_idx.to_le_bytes());
        v.push(self.depth);
        self.siblings.iter().for_each(|s| v.extend_from_slice(s));
        v
    }

    /// Strict decode: magic, a power-of-2 slot count, `depth = log2(n_slots)`,
    /// `slot_idx < n_slots`, exactly `depth` siblings and no trailing byte.
    pub fn decode(b: &[u8]) -> Result<DatasetOpening, String> {
        if b.len() < OPEN_FIXED {
            return refuse(format!("opening of {} bytes, under the {OPEN_FIXED}-byte head", b.len()));
        }
        if &b[..8] != OPEN_MAGIC {
            return refuse("bad opening magic, owed TVDSOPN1");
        }
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().expect("8 bytes"));
        let (n_slots, slot_idx, depth) = (u64_at(8), u64_at(16), b[24]);
        if depth > MAX_DEPTH {
            return refuse(format!("depth {depth} over {MAX_DEPTH}"));
        }
        let want = OPEN_FIXED + 32 * usize::from(depth);
        if b.len() != want {
            return refuse(format!("opening of {} bytes, owed {want}", b.len()));
        }
        let siblings: Vec<Digest> = b[OPEN_FIXED..].chunks_exact(32).map(|c| c.try_into().expect("32 bytes")).collect();
        let o = DatasetOpening { n_slots, slot_idx, depth, siblings };
        o.check_shape()?;
        Ok(o)
    }

    /// `H_D` of the tree this path opens `batch_digest` in.
    pub fn root_of(&self, batch_digest: &Digest, seq_len: u32) -> Result<Digest, String> {
        self.check_shape()?;
        let mut h = leaf(self.slot_idx, batch_digest);
        let mut idx = self.slot_idx;
        for (i, sib) in self.siblings.iter().enumerate() {
            let lvl = (i + 1) as u8;
            h = if idx & 1 == 0 { node(lvl, &h, sib) } else { node(lvl, sib, &h) };
            idx >>= 1;
        }
        Ok(dataset_root(self.n_slots, seq_len, &h))
    }

    /// Accept iff the path opens `batch_digest` at `slot_idx` under the
    /// pinned `expect_root`; returns the slot index.
    pub fn verify(&self, batch_digest: &Digest, seq_len: u32, expect_root: &Digest) -> Result<u64, String> {
        let got = self.root_of(batch_digest, seq_len)?;
        if &got != expect_root {
            return refuse(format!(
                "slot {} does not open the batch digest under the pinned H_D (path root {})",
                self.slot_idx,
                hex(&got)
            ));
        }
        Ok(self.slot_idx)
    }
}

/// Decode `bytes` and verify the opening; returns the slot index.
pub fn verify_opening(bytes: &[u8], batch_digest: &Digest, seq_len: u32, expect_root: &Digest) -> Result<u64, String> {
    DatasetOpening::decode(bytes)?.verify(batch_digest, seq_len, expect_root)
}

/// Lower-case hex of a digest.
pub fn hex(d: &Digest) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// A 64-digit hex digest (either case).
pub fn parse_hex32(s: &str) -> Result<Digest, String> {
    let b = s.as_bytes();
    if b.len() != 64 || !b.iter().all(u8::is_ascii_hexdigit) {
        return refuse(format!("{s:?} is not 64 hex digits"));
    }
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).map_err(|e| format!("{NAME_DATASET}: {e}"))?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEQ: u32 = 256;

    fn bd(j: u64) -> Digest {
        let mut d = [0u8; 32];
        d[..8].copy_from_slice(&(j ^ 0xB47C_4D16).to_le_bytes());
        d[31] = 0xA5;
        d
    }

    /// 256 slots, 228 filled (every slot but `j % 9 == 4`).
    fn tree() -> DatasetTree {
        let slots: Vec<Option<Digest>> = (0..N_SLOTS).map(|j| (j % 9 != 4).then(|| bd(j))).collect();
        DatasetTree::build(SEQ, &slots).expect("tree")
    }

    fn flip(d: &Digest, bit: usize) -> Digest {
        let mut x = *d;
        x[bit / 8] ^= 1 << (bit % 8);
        x
    }

    /// (author: Deepak Buddha) The root formula equals a direct recomputation
    /// on 2 slots; leaf, empty and node are domain separated; `n_slots` and
    /// `seq_len` move `H_D`.
    #[test]
    fn root_formula_and_domain_separation() {
        let (a, b) = (bd(0), bd(1));
        let t = DatasetTree::build(SEQ, &[Some(a), Some(b)]).unwrap();
        let hash = |parts: &[&[u8]]| {
            let mut h = blake3::Hasher::new();
            parts.iter().for_each(|p| {
                h.update(p);
            });
            *h.finalize().as_bytes()
        };
        let l0: Digest = hash(&[b"tv/f8/dataset/leaf/v1", &0u64.to_le_bytes(), &a]);
        let l1: Digest = hash(&[b"tv/f8/dataset/leaf/v1", &1u64.to_le_bytes(), &b]);
        let n: Digest = hash(&[b"tv/f8/dataset/node/v1", &[1u8], &l0, &l1]);
        let want: Digest = hash(&[b"tv/f8/dataset/root/v1", &2u64.to_le_bytes(), &SEQ.to_le_bytes(), &n]);
        assert_eq!(t.root(), want);
        assert_ne!(leaf(3, &bd(3)), empty(3));
        assert_ne!(leaf(3, &bd(3)), leaf(4, &bd(3)));
        assert_ne!(node(1, &l0, &l1), node(2, &l0, &l1));
        assert_ne!(node(1, &l0, &l1), node(1, &l1, &l0));
        assert_ne!(dataset_root(2, SEQ, &n), dataset_root(4, SEQ, &n));
        assert_ne!(dataset_root(2, SEQ, &n), dataset_root(2, SEQ + 1, &n));
        assert_eq!(depth_of(N_SLOTS), Ok(8));
        for bad in [0u64, 1, 3, 255, 257, 1 << 33] {
            assert!(depth_of(bad).is_err(), "n_slots {bad}");
        }
    }

    /// (author: Deepak Buddha) Every filled slot opens, round-trips its wire
    /// form and returns its index; an unused slot has no opening.
    #[test]
    fn every_filled_slot_opens_and_round_trips() {
        let t = tree();
        let h_d = t.root();
        let mut n = 0;
        for j in 0..N_SLOTS {
            if j % 9 == 4 {
                assert!(t.open(j).unwrap_err().contains("holds no batch"), "slot {j}");
                continue;
            }
            let o = t.open(j).unwrap();
            assert_eq!((o.n_slots, o.depth, o.siblings.len()), (N_SLOTS, 8, 8));
            let w = o.encode();
            assert_eq!(w.len(), OPEN_FIXED + 8 * 32);
            assert_eq!(DatasetOpening::decode(&w).as_ref(), Ok(&o));
            assert_eq!(verify_opening(&w, &bd(j), SEQ, &h_d), Ok(j));
            n += 1;
        }
        assert_eq!(n, 228);
        assert!(t.open(N_SLOTS).is_err());
    }

    /// (author: Deepak Buddha) A wrong `H_D`, batch digest or sequence length
    /// refuses; the honest opening is the positive control.
    #[test]
    fn wrong_root_batch_or_seq_len_refuses() {
        let t = tree();
        let (h_d, o) = (t.root(), t.open(17).unwrap());
        assert_eq!(o.verify(&bd(17), SEQ, &h_d), Ok(17));
        for bit in [0usize, 9, 255] {
            let e = o.verify(&bd(17), SEQ, &flip(&h_d, bit)).unwrap_err();
            assert!(e.starts_with(NAME_DATASET) && e.contains("pinned H_D"), "{e}");
            assert!(o.verify(&flip(&bd(17), bit), SEQ, &h_d).is_err(), "batch bit {bit}");
        }
        assert!(o.verify(&bd(18), SEQ, &h_d).is_err(), "the neighbour's batch");
        assert!(o.verify(&bd(17), SEQ / 2, &h_d).is_err(), "another sequence length");
    }

    /// (author: Deepak Buddha) A forged sibling at any level, or swapped
    /// siblings, refuses.
    #[test]
    fn forged_sibling_refuses_at_every_level() {
        let t = tree();
        let (h_d, o) = (t.root(), t.open(131).unwrap());
        for lvl in 0..o.siblings.len() {
            for bit in [0usize, 77, 255] {
                let mut f = o.clone();
                f.siblings[lvl] = flip(&f.siblings[lvl], bit);
                assert!(f.verify(&bd(131), SEQ, &h_d).is_err(), "level {lvl} bit {bit}");
                assert!(verify_opening(&f.encode(), &bd(131), SEQ, &h_d).is_err());
            }
        }
        let mut f = o.clone();
        f.siblings.swap(0, 1);
        assert!(f.verify(&bd(131), SEQ, &h_d).is_err(), "swapped levels");
        assert_eq!(o.verify(&bd(131), SEQ, &h_d), Ok(131), "positive control");
    }

    /// (author: Deepak Buddha) The path of slot `j` claimed at another slot
    /// refuses, also for the sibling leaf and for the empty slot.
    #[test]
    fn wrong_slot_idx_refuses() {
        let t = tree();
        let h_d = t.root();
        let o = t.open(41).unwrap();
        for k in [40u64, 0, 104, 255, 41 ^ 128] {
            let f = DatasetOpening { slot_idx: k, ..o.clone() };
            assert!(f.verify(&bd(41), SEQ, &h_d).is_err(), "slot 41 claimed at {k}");
            assert!(f.verify(&bd(k), SEQ, &h_d).is_err(), "slot 41 path with batch {k}");
        }
        let f = DatasetOpening { slot_idx: 4, ..t.open(5).unwrap() };
        assert!(f.verify(&bd(4), SEQ, &h_d).is_err(), "the empty slot 4");
        let f = DatasetOpening { slot_idx: N_SLOTS, ..o.clone() };
        assert!(f.verify(&bd(41), SEQ, &h_d).unwrap_err().contains("past the"));
    }

    /// (author: Deepak Buddha) The wire form refuses bad magic, a short head,
    /// a trailing or missing byte, a depth off `log2(n_slots)`, a slot count
    /// not a power of 2 and a slot past the end.
    #[test]
    fn strict_decode_refuses_each_malformed_field() {
        let w = tree().open(9).unwrap().encode();
        assert!(DatasetOpening::decode(&w).is_ok());
        let bad = |f: &dyn Fn(&mut Vec<u8>), what: &str| {
            let mut v = w.clone();
            f(&mut v);
            let e = DatasetOpening::decode(&v).unwrap_err();
            assert!(e.starts_with(NAME_DATASET), "{what}: {e}");
        };
        bad(&|v| v[0] ^= 1, "magic");
        bad(&|v| v.truncate(OPEN_FIXED - 1), "short head");
        bad(&|v| v.push(0), "trailing byte");
        bad(&|v| v.truncate(v.len() - 1), "missing byte");
        bad(&|v| v[24] = 7, "depth 7 for 256 slots");
        bad(&|v| v[24] = 33, "depth over the cap");
        bad(&|v| v[8..16].copy_from_slice(&255u64.to_le_bytes()), "255 slots");
        bad(&|v| v[8..16].copy_from_slice(&512u64.to_le_bytes()), "512 slots at depth 8");
        bad(&|v| v[16..24].copy_from_slice(&256u64.to_le_bytes()), "slot 256");
        assert_eq!(parse_hex32(&hex(&bd(3))), Ok(bd(3)));
        assert_eq!(parse_hex32(&hex(&bd(3)).to_uppercase()), Ok(bd(3)));
        assert!(parse_hex32("abc").is_err() && parse_hex32(&"g".repeat(64)).is_err());
    }
}
