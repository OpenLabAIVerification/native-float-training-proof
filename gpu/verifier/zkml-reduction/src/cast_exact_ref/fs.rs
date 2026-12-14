//! Typed BLAKE3 hash chain (spec 2.1-2.2), parameter digest bytes `PD`
//! (9.2), code-table digests and the `global/code_tables` payload (9.3).
//! A host reference for the KATs; today's `transcript.rs` is unchanged.

use super::{frame_header, CodeTable, FRAME_ABSORB, FRAME_SQUEEZE, P};

pub const CTX_INIT: &str = "fasr-zkml 2026-11-06 spec-v1 transcript init";
pub const CTX_ABSORB: &str = "fasr-zkml 2026-11-06 spec-v1 transcript absorb";
pub const CTX_CHALLENGE: &str = "fasr-zkml 2026-11-06 spec-v1 transcript challenge";
pub const CTX_RATCHET: &str = "fasr-zkml 2026-11-06 spec-v1 transcript ratchet";
pub const CTX_POW: &str = "fasr-zkml 2026-11-06 spec-v1 transcript pow";
pub const CTX_PARAMS: &str = "fasr-zkml 2026-11-06 spec-v1 parameter digest";
pub const CTX_LEAF: &str = "fasr-zkml 2026-11-06 spec-v1 merkle leaf";
pub const CTX_NODE: &str = "fasr-zkml 2026-11-06 spec-v1 merkle node";
pub const CTX_CODE_TABLE: &str = "fasr-zkml 2026-11-06 spec-v1 code table";
pub const CTX_PUBLIC_TABLE: &str = "fasr-zkml 2026-11-06 spec-v1 public table";

pub const SPEC_MAJOR: u32 = 1;
pub const SPEC_MINOR: u32 = 2;
pub const FIELD_ID_GL2: u32 = 0x474C_0207;
pub const FIELD_ID_GL3: u32 = 0x474C_0307;

pub fn derive_key(ctx: &str, material: &[u8]) -> [u8; 32] {
    blake3::derive_key(ctx, material)
}

/// `LE256(d) mod n`.
pub fn le256_mod(d: &[u8; 32], n: u64) -> u64 {
    assert!(n > 0);
    let mut acc: u128 = 0;
    for i in (0..4).rev() {
        let limb = u64::from_le_bytes(d[8 * i..8 * i + 8].try_into().unwrap());
        acc = ((acc << 64) | limb as u128) % n as u128;
    }
    acc as u64
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FsError {
    /// A raw limb `>= p`: refused, never reduced.
    NonCanonical,
    /// `index(tag, 0)`.
    ZeroModulus,
    /// A tag longer than 255 bytes or not ASCII.
    BadTag,
}

/// The chain state: `s` (32 bytes) and the squeeze counter `idx`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chain {
    s: [u8; 32],
    idx: u64,
}

fn tag_ok(tag: &str) -> Result<(), FsError> {
    if tag.len() > 255 || !tag.is_ascii() { Err(FsError::BadTag) } else { Ok(()) }
}

impl Chain {
    /// `s_0 = derive_key(init, "FASRZKML" ++ u32 major ++ u32 minor ++
    /// u64 len(label) ++ label ++ u8 policy ++ u32 field_id ++ param_digest)`.
    pub fn init(label: &[u8], hiding_policy: u8, field_id: u32, param_digest: &[u8; 32]) -> Chain {
        let mut m = b"FASRZKML".to_vec();
        m.extend_from_slice(&SPEC_MAJOR.to_le_bytes());
        m.extend_from_slice(&SPEC_MINOR.to_le_bytes());
        m.extend_from_slice(&(label.len() as u64).to_le_bytes());
        m.extend_from_slice(label);
        m.push(hiding_policy);
        m.extend_from_slice(&field_id.to_le_bytes());
        m.extend_from_slice(param_digest);
        Chain { s: derive_key(CTX_INIT, &m), idx: 0 }
    }

    pub fn digest(&self) -> [u8; 32] {
        self.s
    }

    pub fn idx(&self) -> u64 {
        self.idx
    }

    /// One frame: `s <- derive_key(absorb, s ++ hdr(0xA5, tag, len) ++ pl)`.
    pub fn absorb(&mut self, tag: &str, payload: &[u8]) -> Result<(), FsError> {
        tag_ok(tag)?;
        let mut m = self.s.to_vec();
        m.extend_from_slice(&frame_header(FRAME_ABSORB, tag, payload.len() as u64));
        m.extend_from_slice(payload);
        self.s = derive_key(CTX_ABSORB, &m);
        Ok(())
    }

    /// Raw-limb absorb (mailbox path): refuses a limb `>= p`.
    pub fn absorb_limbs(&mut self, tag: &str, limbs: &[u64]) -> Result<(), FsError> {
        if limbs.iter().any(|&x| x >= P) {
            return Err(FsError::NonCanonical);
        }
        let b: Vec<u8> = limbs.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.absorb(tag, &b)
    }

    fn squeeze_prefix(&self, tag: &str) -> Vec<u8> {
        let mut m = self.s.to_vec();
        m.extend_from_slice(&frame_header(FRAME_SQUEEZE, tag, 0));
        m.extend_from_slice(&self.idx.to_le_bytes());
        m
    }

    /// `d_i = derive_key(challenge, prefix ++ u32 i)` for `i < k`.
    fn draw(&self, tag: &str, k: u32) -> Vec<[u8; 32]> {
        let pre = self.squeeze_prefix(tag);
        (0..k)
            .map(|i| {
                let mut m = pre.clone();
                m.extend_from_slice(&i.to_le_bytes());
                derive_key(CTX_CHALLENGE, &m)
            })
            .collect()
    }

    /// `s <- derive_key(ratchet, s ++ hdr(0x5A, tag, 0) ++ u64 idx)`.
    fn ratchet(&mut self, tag: &str) {
        self.s = derive_key(CTX_RATCHET, &self.squeeze_prefix(tag));
        self.idx += 1;
    }

    /// ONE squeeze event of `k` coordinates, then one ratchet.
    pub fn squeeze_coords(&mut self, tag: &str, k: u32) -> Result<Vec<u64>, FsError> {
        tag_ok(tag)?;
        let c = self.draw(tag, k).iter().map(|d| le256_mod(d, P)).collect();
        self.ratchet(tag);
        Ok(c)
    }

    /// `index(tag, n)`: coordinate 0 only, `LE256 mod n`, one ratchet.
    pub fn index(&mut self, tag: &str, n: u64) -> Result<u64, FsError> {
        tag_ok(tag)?;
        if n == 0 {
            return Err(FsError::ZeroModulus);
        }
        let j = le256_mod(&self.draw(tag, 1)[0], n);
        self.ratchet(tag);
        Ok(j)
    }

    /// `derive_key(pow, s ++ u32 w ++ u64 nonce)`; the state is unchanged.
    pub fn pow_digest(&self, w: u32, nonce: u64) -> [u8; 32] {
        let mut m = self.s.to_vec();
        m.extend_from_slice(&w.to_le_bytes());
        m.extend_from_slice(&nonce.to_le_bytes());
        derive_key(CTX_POW, &m)
    }
}

/// `LE256(d) < 2^(256 - w)`: the top w bits of the LE integer are 0.
pub fn pow_ok(d: &[u8; 32], w: u32) -> bool {
    assert!(w <= 256);
    let (full, rem) = ((w / 8) as usize, w % 8);
    let top = d.iter().rev();
    let zeros = top.clone().take(full).all(|&b| b == 0);
    zeros && (rem == 0 || d[31 - full] >> (8 - rem) == 0)
}

/// Smallest nonce that passes `pow_ok` at bits `w`.
pub fn pow_search(ch: &Chain, w: u32) -> u64 {
    (0u64..).find(|&n| pow_ok(&ch.pow_digest(w, n), w)).unwrap()
}

// ---------------------------------------------------------------------------
// PD (9.2).

/// The registry row of one cast type (9.2 rows 5, 6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Registry {
    pub cast_type: u8,
    pub grid: u8,
    pub tie: u8,
    pub zero_rule: u8,
    pub sat_m: u32,
    pub sat_k: i32,
    pub ftz: i32,
    pub f_min: u32,
    pub f_max: u32,
    pub r_kind: u8,
    pub r: u32,
}

impl Registry {
    pub const FP8: Registry = Registry {
        cast_type: 0x01,
        grid: 0x01,
        tie: 0x01,
        zero_rule: 0x01,
        sat_m: 15,
        sat_k: 5,
        ftz: i32::MIN,
        f_min: 10,
        f_max: 53,
        r_kind: 0x01,
        r: 6,
    };
    pub const BF16: Registry = Registry {
        cast_type: 0x02,
        grid: 0x03,
        tie: 0x01,
        zero_rule: 0x01,
        sat_m: 255,
        sat_k: 120,
        ftz: -14,
        f_min: 10,
        f_max: 53,
        r_kind: 0x02,
        r: 55,
    };

    /// 29 bytes: 4 x u8, u32, i32, i32, 2 x u32, u8, u32.
    pub fn bytes(&self) -> Vec<u8> {
        let mut b = vec![self.cast_type, self.grid, self.tie, self.zero_rule];
        b.extend_from_slice(&self.sat_m.to_le_bytes());
        b.extend_from_slice(&self.sat_k.to_le_bytes());
        b.extend_from_slice(&self.ftz.to_le_bytes());
        b.extend_from_slice(&self.f_min.to_le_bytes());
        b.extend_from_slice(&self.f_max.to_le_bytes());
        b.push(self.r_kind);
        b.extend_from_slice(&self.r.to_le_bytes());
        b
    }
}

/// The inputs of `PD` that are not fixed by the v1 registry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PdInputs {
    /// `L, S, d, H, KV, d_h, d_ff`.
    pub dims: [u32; 7],
    /// `T, K, RT, reps, cast version, NMIN`.
    pub row4: [u32; 6],
    pub wb: u32,
    pub dmb: u32,
    pub qb: u32,
    pub form: u8,
    /// `LB, HB, digit_bits, num_digits, frac_bits, out_frac_bits`.
    pub exp: [u32; 6],
    pub tabexp_digest: [u8; 32],
    pub causal_block_depth: u32,
    pub pow_bits: u32,
    pub flags: u32,
}

pub const PD_LEN: usize = 205;

/// `PD` of 9.2, field by field.
pub fn pd_bytes(x: &PdInputs) -> Vec<u8> {
    let mut b = b"FASRPD".to_vec();
    let u32s = |b: &mut Vec<u8>, xs: &[u32]| xs.iter().for_each(|v| b.extend_from_slice(&v.to_le_bytes()));
    u32s(&mut b, &[SPEC_MAJOR, SPEC_MINOR]);
    u32s(&mut b, &x.dims);
    u32s(&mut b, &x.row4);
    b.extend_from_slice(&Registry::FP8.bytes());
    b.extend_from_slice(&Registry::BF16.bytes());
    u32s(&mut b, &[x.wb, x.dmb, x.qb]);
    b.push(x.form);
    u32s(&mut b, &x.exp);
    b.extend_from_slice(&x.tabexp_digest);
    u32s(&mut b, &[x.causal_block_depth, x.pow_bits, x.flags]);
    assert_eq!(b.len(), PD_LEN);
    b
}

pub fn param_digest(x: &PdInputs) -> [u8; 32] {
    derive_key(CTX_PARAMS, &pd_bytes(x))
}

/// `derive_key(public table, u8 0x01 ++ u32 LB ++ TabExp as base elements)`.
pub fn tabexp_digest(lb: u32, entries: &[u64]) -> Result<[u8; 32], FsError> {
    assert_eq!(entries.len() as u64, 1u64 << lb, "TabExp has 2^LB entries");
    if entries.iter().any(|&x| x >= P) {
        return Err(FsError::NonCanonical);
    }
    let mut m = vec![0x01u8];
    m.extend_from_slice(&lb.to_le_bytes());
    entries.iter().for_each(|x| m.extend_from_slice(&x.to_le_bytes()));
    Ok(derive_key(CTX_PUBLIC_TABLE, &m))
}

// ---------------------------------------------------------------------------
// Code tables (9.3).

/// `derive_key(code table, header ++ rows)`.
pub fn code_table_digest(t: &dyn CodeTable) -> [u8; 32] {
    derive_key(CTX_CODE_TABLE, &t.canonical_bytes())
}

/// `global/code_tables`: `u32 count`, then per key sorted by
/// `(type, f, saturable)`: `u8 type ++ u32 f ++ u8 saturable ++ digest`.
pub fn code_tables_payload(tables: &[&dyn CodeTable]) -> Vec<u8> {
    let mut keys: Vec<(u8, u32, u8, [u8; 32])> = tables
        .iter()
        .map(|t| (t.cast_type(), t.frac(), t.is_saturable() as u8, code_table_digest(*t)))
        .collect();
    keys.sort();
    keys.dedup();
    for k in keys.windows(2) {
        assert!((k[0].0, k[0].1, k[0].2) != (k[1].0, k[1].1, k[1].2), "one digest per key");
    }
    let mut b = (keys.len() as u32).to_le_bytes().to_vec();
    for (ty, f, sat, d) in keys {
        b.push(ty);
        b.extend_from_slice(&f.to_le_bytes());
        b.push(sat);
        b.extend_from_slice(&d);
    }
    b
}

// ---------------------------------------------------------------------------
// Merkle leaf and node (2.2; the PCS moves to it with C2).

/// `derive_key(leaf, u32 tree_domain ++ u64 len ++ element bytes)`; `len`
/// counts the element bytes (as a frame length, 2.2). Refuses a limb `>= p`.
pub fn merkle_leaf(tree_domain: u32, elems: &[u64]) -> Result<[u8; 32], FsError> {
    leaf_with_len(tree_domain, elems, 8 * elems.len() as u64)
}

/// The other reading of `u64 len` (element count); KAT text only.
#[cfg(test)]
pub fn merkle_leaf_count_len(tree_domain: u32, elems: &[u64]) -> Result<[u8; 32], FsError> {
    leaf_with_len(tree_domain, elems, elems.len() as u64)
}

fn leaf_with_len(tree_domain: u32, elems: &[u64], len: u64) -> Result<[u8; 32], FsError> {
    if elems.iter().any(|&x| x >= P) {
        return Err(FsError::NonCanonical);
    }
    let mut m = tree_domain.to_le_bytes().to_vec();
    m.extend_from_slice(&len.to_le_bytes());
    elems.iter().for_each(|x| m.extend_from_slice(&x.to_le_bytes()));
    Ok(derive_key(CTX_LEAF, &m))
}

/// `derive_key(node, left ++ right)`: 64 bytes of key material.
pub fn merkle_node(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut m = [0u8; 64];
    m[..32].copy_from_slice(left);
    m[32..].copy_from_slice(right);
    derive_key(CTX_NODE, &m)
}

/// Root of a fixed-depth tree over `2^depth` leaves (leaf `i` at index `i`).
pub fn merkle_root(leaves: &[[u8; 32]]) -> [u8; 32] {
    assert!(leaves.len().is_power_of_two(), "a fixed-depth tree");
    let mut level = leaves.to_vec();
    while level.len() > 1 {
        level = level.chunks(2).map(|p| merkle_node(&p[0], &p[1])).collect();
    }
    level[0]
}

/// Sibling path of leaf `idx`, bottom first.
pub fn merkle_path(leaves: &[[u8; 32]], idx: usize) -> Vec<[u8; 32]> {
    assert!(leaves.len().is_power_of_two() && idx < leaves.len());
    let (mut level, mut j, mut path) = (leaves.to_vec(), idx, Vec::new());
    while level.len() > 1 {
        path.push(level[j ^ 1]);
        level = level.chunks(2).map(|p| merkle_node(&p[0], &p[1])).collect();
        j >>= 1;
    }
    path
}

/// Fixed-depth check: the path length MUST equal `depth` (nodes carry no
/// height), and `idx < 2^depth`.
pub fn merkle_verify(leaf: &[u8; 32], idx: u64, path: &[[u8; 32]], depth: usize, root: &[u8; 32]) -> bool {
    if path.len() != depth || depth >= 64 || idx >> depth != 0 {
        return false;
    }
    let mut cur = *leaf;
    for (lvl, sib) in path.iter().enumerate() {
        cur = if (idx >> lvl) & 1 == 0 { merkle_node(&cur, sib) } else { merkle_node(sib, &cur) };
    }
    &cur == root
}
