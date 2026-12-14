//! Salts, salted leaves and fixed-depth BLAKE3 Merkle trees (spec 2.2, PCS
//! skill 4.3, `INT/c2p_params.md` 4).
//!
//! * Salt: `keyed_hash(seed, "fasr.c2p.salt.v1" || u32 layer || u32 oracle ||
//!   u64 leaf)` (all LE, fixed widths, so the label is injective). The seed is
//!   the per-proof secret; it never enters the transcript.
//! * Leaf: `derive_key(leaf, u32 tree_domain || u64 len || [salt 32] || body)`,
//!   `len` = body bytes (the salt is not counted).
//! * Node: `derive_key(node, left || right)`.
//! * A path is exactly `depth` siblings, bottom-up; the verifier checks it.

pub const CTX_LEAF: &str = "fasr-zkml 2026-11-06 spec-v1 merkle leaf";
pub const CTX_NODE: &str = "fasr-zkml 2026-11-06 spec-v1 merkle node";
pub const SALT_TAG: &[u8; 16] = b"fasr.c2p.salt.v1";

pub type Digest = [u8; 32];

/// The fixed-width 32-byte salt label.
pub fn salt_label(layer: u32, oracle: u32, leaf: u64) -> [u8; 32] {
    let mut l = [0u8; 32];
    l[..16].copy_from_slice(SALT_TAG);
    l[16..20].copy_from_slice(&layer.to_le_bytes());
    l[20..24].copy_from_slice(&oracle.to_le_bytes());
    l[24..].copy_from_slice(&leaf.to_le_bytes());
    l
}

/// The 32-byte salt of 1 leaf.
pub fn leaf_salt(seed: &[u8; 32], layer: u32, oracle: u32, leaf: u64) -> [u8; 32] {
    *blake3::keyed_hash(seed, &salt_label(layer, oracle, leaf)).as_bytes()
}

/// Kind tag of a random base cell under H1: a data-row pad or a ZK mask cell.
pub const PAD_TAG: &[u8; 16] = b"fasr.c2p.pad.v1\0";

/// The fixed-width 32-byte label of 1 random cell: `PAD_TAG || u32 layer ||
/// u32 oracle || u64 cell` (LE), cell = index in the commitment's cells.
pub fn pad_label(layer: u32, oracle: u32, cell: u64) -> [u8; 32] {
    let mut l = [0u8; 32];
    l[..16].copy_from_slice(PAD_TAG);
    l[16..20].copy_from_slice(&layer.to_le_bytes());
    l[20..24].copy_from_slice(&oracle.to_le_bytes());
    l[24..].copy_from_slice(&cell.to_le_bytes());
    l
}

/// 1 random base cell: `keyed_hash(seed, pad_label)` read as a LE u256, mod
/// p (bias at most 2^-192 per cell).
pub fn pad_cell(seed: &[u8; 32], layer: u32, oracle: u32, cell: u64) -> u64 {
    let h = blake3::keyed_hash(seed, &pad_label(layer, oracle, cell));
    let p = super::gl::P as u128;
    h.as_bytes().chunks_exact(8).rev().fold(0u128, |acc, c| {
        let limb = u64::from_le_bytes(c.try_into().expect("8 bytes")) as u128;
        ((acc << 64) | limb) % p
    }) as u64
}

/// The key material of a leaf: `u32 tree_domain || u64 len || salt || body`.
pub fn leaf_bytes(tree_domain: u32, salt: Option<&[u8; 32]>, body: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(12 + 32 + body.len());
    v.extend_from_slice(&tree_domain.to_le_bytes());
    v.extend_from_slice(&(body.len() as u64).to_le_bytes());
    if let Some(s) = salt {
        v.extend_from_slice(s);
    }
    v.extend_from_slice(body);
    v
}

pub fn leaf_digest(tree_domain: u32, salt: Option<&[u8; 32]>, body: &[u8]) -> Digest {
    blake3::derive_key(CTX_LEAF, &leaf_bytes(tree_domain, salt, body))
}

pub fn node(l: &Digest, r: &Digest) -> Digest {
    let mut km = [0u8; 64];
    km[..32].copy_from_slice(l);
    km[32..].copy_from_slice(r);
    blake3::derive_key(CTX_NODE, &km)
}

/// A complete binary tree over `2^depth` leaf digests. `levels[0]` = leaves.
#[derive(Clone, Debug)]
pub struct Tree {
    pub depth: u32,
    pub levels: Vec<Vec<Digest>>,
}

impl Tree {
    pub fn build(leaves: Vec<Digest>) -> Tree {
        assert!(leaves.len().is_power_of_two(), "leaf count {} is not 2^d", leaves.len());
        let depth = leaves.len().trailing_zeros();
        let mut levels = vec![leaves];
        while levels.last().map_or(0, |l| l.len()) > 1 {
            let up: Vec<Digest> = levels
                .last()
                .expect("a level")
                .chunks_exact(2)
                .map(|c| node(&c[0], &c[1]))
                .collect();
            levels.push(up);
        }
        Tree { depth, levels }
    }

    pub fn root(&self) -> Digest {
        self.levels[self.depth as usize][0]
    }

    /// `depth` siblings of leaf `q`, bottom-up.
    pub fn path(&self, q: u64) -> Vec<Digest> {
        let mut out = Vec::with_capacity(self.depth as usize);
        let mut i = q as usize;
        for lvl in 0..self.depth as usize {
            out.push(self.levels[lvl][i ^ 1]);
            i >>= 1;
        }
        out
    }
}

/// `true` iff `path` has exactly `depth` siblings, `q < 2^depth`, and the
/// recomputed root equals `root`.
pub fn verify_path(root: &Digest, depth: u32, q: u64, leaf: &Digest, path: &[Digest]) -> bool {
    if path.len() != depth as usize || depth >= 64 || q >> depth != 0 {
        return false;
    }
    let mut h = *leaf;
    let mut i = q;
    for s in path {
        h = if i & 1 == 0 { node(&h, s) } else { node(s, &h) };
        i >>= 1;
    }
    &h == root
}

/// Count of sibling digests a pruned multiproof sends for the sorted unique
/// leaf set `qs` of a depth-`depth` tree: siblings that are neither opened
/// nor derivable from opened leaves.
pub fn multiproof_siblings(depth: u32, qs: &[u64]) -> usize {
    let mut cur: Vec<u64> = qs.to_vec();
    cur.dedup();
    let mut sent = 0usize;
    for _ in 0..depth {
        let mut next = Vec::with_capacity(cur.len());
        let mut k = 0;
        while k < cur.len() {
            let q = cur[k];
            if k + 1 < cur.len() && cur[k + 1] == q ^ 1 {
                k += 2;
            } else {
                sent += 1;
                k += 1;
            }
            next.push(q >> 1);
        }
        next.dedup();
        cur = next;
    }
    sent
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    #[test]
    fn the_salt_matches_the_skill_kat() {
        // polynomial-commitment-schemes 4.3, salt_kat/ (seed = bytes 0..31).
        let seed: [u8; 32] = core::array::from_fn(|i| i as u8);
        let s0 = hex(&leaf_salt(&seed, 0, 0, 0));
        let s1 = hex(&leaf_salt(&seed, 0, 0, 1));
        assert!(s0.starts_with("62f9a9d7") && s0.ends_with("3a6f8763"), "{s0}");
        assert!(s1.starts_with("b3bcae3c") && s1.ends_with("f846a5c9"), "{s1}");
        let mut xof = [0u8; 32];
        let mut h = blake3::Hasher::new_keyed(&seed);
        h.update(&salt_label(15, 4, (1 << 27) - 1));
        h.finalize_xof().fill(&mut xof);
        assert_eq!(xof, leaf_salt(&seed, 15, 4, (1 << 27) - 1), "XOF read = keyed_hash");
        assert_ne!(leaf_salt(&seed, 0, 1, 0), leaf_salt(&seed, 1, 0, 0));
    }

    #[test]
    fn pad_cells_are_canonical_keyed_and_reduce_the_whole_u256() {
        let seed: [u8; 32] = core::array::from_fn(|i| i as u8);
        let h = blake3::keyed_hash(&seed, &pad_label(0, 1, 0));
        let b = h.as_bytes();
        let p = super::super::gl::P;
        // Horner over the 4 LE limbs, top limb first, in exact u128 steps.
        let mut want = 0u128;
        for k in (0..4).rev() {
            let limb = u64::from_le_bytes(b[8 * k..8 * k + 8].try_into().unwrap()) as u128;
            want = ((want << 64) + limb) % p as u128;
        }
        assert_eq!(pad_cell(&seed, 0, 1, 0) as u128, want);
        assert!(pad_cell(&seed, 0, 1, 0) < p);
        assert_eq!(&pad_label(7, 4, 9)[..16], b"fasr.c2p.pad.v1\0");
        assert_ne!(pad_label(0, 1, 0), salt_label(0, 1, 0), "kinds differ");
        assert_ne!(pad_cell(&seed, 0, 1, 0), pad_cell(&seed, 0, 1, 1));
        assert_ne!(pad_cell(&seed, 0, 1, 0), pad_cell(&seed, 0, 4, 0));
        assert_ne!(pad_cell(&seed, 0, 1, 0), pad_cell(&seed, 1, 1, 0));
    }

    #[test]
    fn unsalted_leaves_and_nodes_match_the_spec_kats() {
        // Spec v1.2.5 9.6 "Merkle leaf and node" (test tree_domain values).
        let el = |v: &[u64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let a = leaf_digest(1, None, &el(&[0]));
        let b = leaf_digest(0x0001_0002, None, &el(&[1, 2, 3, super::super::gl::P - 1]));
        assert_eq!(hex(&a), "170c070b6f4a848c5dc9ca33bf481f324967bd7cd15871dac3bbcd6d7dd35ade");
        assert_eq!(hex(&b), "46b15e9f673335460914c435a2302dafea749ea118699a37165a9f83ef2ccc00");
        assert_eq!(
            hex(&leaf_digest(0, None, &[])),
            "60fb9dbcd17be243ac20a9bac6bcbf6ab20e8fb36dc65f99a155b3176f7ce857"
        );
        assert_eq!(
            hex(&node(&a, &b)),
            "f25040aa562223927f822660554252f25bafcdc8ae2f34a794a30aa111a59cdf"
        );
    }

    #[test]
    fn a_salted_64_row_leaf_is_556_bytes_and_paths_are_checked() {
        let body = vec![7u8; 512];
        assert_eq!(leaf_bytes(9, Some(&[1u8; 32]), &body).len(), 556);
        let leaves: Vec<Digest> = (0..8u8).map(|i| leaf_digest(3, None, &[i])).collect();
        let t = Tree::build(leaves.clone());
        for q in 0..8u64 {
            let p = t.path(q);
            assert!(verify_path(&t.root(), 3, q, &leaves[q as usize], &p));
            assert!(!verify_path(&t.root(), 3, q, &leaves[(q as usize + 1) % 8], &p));
            assert!(!verify_path(&t.root(), 2, q, &leaves[q as usize], &p[..2]), "short path");
            let mut long = p.clone();
            long.push([0u8; 32]);
            assert!(!verify_path(&t.root(), 3, q, &leaves[q as usize], &long), "long path");
        }
        assert!(!verify_path(&t.root(), 3, 8, &leaves[0], &t.path(0)), "index past 2^d");
        assert_eq!(multiproof_siblings(3, &[0, 1]), 2);
        assert_eq!(multiproof_siblings(3, &[0, 1, 2, 3, 4, 5, 6, 7]), 0);
        assert_eq!(multiproof_siblings(3, &[5]), 3);
    }
}
