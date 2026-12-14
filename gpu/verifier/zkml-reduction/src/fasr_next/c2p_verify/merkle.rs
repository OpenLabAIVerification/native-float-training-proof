//! Salted column leaves and fixed-depth BLAKE3 paths (spec 2.2, 10.6).

use std::sync::OnceLock;

pub const CTX_LEAF: &str = "fasr-zkml 2026-11-06 spec-v1 merkle leaf";
pub const CTX_NODE: &str = "fasr-zkml 2026-11-06 spec-v1 merkle node";

fn leaf_hasher() -> &'static blake3::Hasher {
    static H: OnceLock<blake3::Hasher> = OnceLock::new();
    H.get_or_init(|| blake3::Hasher::new_derive_key(CTX_LEAF))
}

fn node_hasher() -> &'static blake3::Hasher {
    static H: OnceLock<blake3::Hasher> = OnceLock::new();
    H.get_or_init(|| blake3::Hasher::new_derive_key(CTX_NODE))
}

/// `derive_key(leaf, u32 tree_domain || u64 len(body) || [salt] || body)`.
pub fn leaf_digest(tree_domain: u32, salt: Option<&[u8]>, body: &[u8]) -> [u8; 32] {
    let mut h = leaf_hasher().clone();
    h.update(&tree_domain.to_le_bytes());
    h.update(&(body.len() as u64).to_le_bytes());
    if let Some(s) = salt {
        h.update(s);
    }
    h.update(body);
    *h.finalize().as_bytes()
}

/// `derive_key(node, left || right)`.
pub fn node_digest(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = node_hasher().clone();
    h.update(left);
    h.update(right);
    *h.finalize().as_bytes()
}

/// Rebuild the root from leaf `q` and its siblings (bottom-up); the path must
/// have exactly `depth` siblings and `q < 2^depth`.
pub fn path_ok(leaf: [u8; 32], q: u64, depth: u32, siblings: &[u8], root: &[u8; 32]) -> bool {
    if depth > 32 || siblings.len() != 32 * depth as usize || q >> depth != 0 {
        return false;
    }
    let mut cur = leaf;
    let mut idx = q;
    for s in siblings.chunks_exact(32) {
        let s: &[u8; 32] = s.try_into().expect("32-byte chunk");
        cur = if idx & 1 == 0 { node_digest(&cur, s) } else { node_digest(s, &cur) };
        idx >>= 1;
    }
    &cur == root
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    /// Spec v1.3 9.6 Merkle rows (2 authors agree there).
    #[test]
    fn spec_merkle_rows() {
        let p1: u64 = 0xFFFF_FFFF_0000_0000;
        let a = leaf_digest(1, None, &0u64.to_le_bytes());
        assert_eq!(hex(&a), "170c070b6f4a848c5dc9ca33bf481f324967bd7cd15871dac3bbcd6d7dd35ade");
        let body: Vec<u8> = [1u64, 2, 3, p1].iter().flat_map(|v| v.to_le_bytes()).collect();
        let b = leaf_digest(0x0001_0002, None, &body);
        assert_eq!(hex(&b), "46b15e9f673335460914c435a2302dafea749ea118699a37165a9f83ef2ccc00");
        let c = leaf_digest(0, None, &[]);
        assert_eq!(hex(&c), "60fb9dbcd17be243ac20a9bac6bcbf6ab20e8fb36dc65f99a155b3176f7ce857");
        assert_eq!(
            hex(&node_digest(&a, &b)),
            "f25040aa562223927f822660554252f25bafcdc8ae2f34a794a30aa111a59cdf"
        );
    }
}
