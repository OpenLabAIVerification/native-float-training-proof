//! The public TabExp table as a file the auditor passes with
//! `--tabexp-asset`. The file is the `PD` row 10 preimage (`u8 0x01 || u32 LB
//! || 2^LB u64 LE`). It is hashed at every load and compared with a digest
//! constant in this source; a file that is there and wrong is refused by name,
//! a file that is missing falls back to the in-process build.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use crate::cast_exact_ref::exp::{ExpCfg, TabExp};
use crate::cast_exact_ref::fs::CTX_PUBLIC_TABLE;

/// `LB` of the attention table at head dim 64.
pub const ASSET_LB: u32 = 25;
/// `tabexp_digest(ASSET_LB, TabExp::build(ExpCfg::attention(6)))`.
pub const ASSET_DIGEST: [u8; 32] = [
    0x72, 0xdc, 0xcd, 0x55, 0xc8, 0x32, 0xc5, 0x6f, 0x68, 0x24, 0x9e, 0xb1, 0xb0, 0xd6, 0xe6, 0x6d,
    0x6d, 0xe3, 0xb6, 0x36, 0xb2, 0xf5, 0x22, 0x69, 0xd2, 0x58, 0x7a, 0x0f, 0xdd, 0x36, 0xe6, 0xea,
];
const P: u64 = 0xFFFF_FFFF_0000_0001;

static PATH: OnceLock<PathBuf> = OnceLock::new();

pub fn set_path(p: PathBuf) {
    let _ = PATH.set(p);
}

#[derive(Debug)]
pub enum Load {
    /// The file is not readable: the caller builds the table itself.
    Absent(String),
    /// The file is there and is not the table: the verify refuses.
    Refused(&'static str),
    Ok(TabExp),
}

/// The asset for `cfg`, or `None` when no path was given or `cfg` is not the
/// config the digest constant covers.
pub fn load(cfg: ExpCfg) -> Option<Load> {
    let p = PATH.get()?;
    if ExpCfg::attention(6).ok()? != cfg {
        return None;
    }
    Some(load_with(p, cfg, ASSET_LB, &ASSET_DIGEST))
}

pub fn load_with(path: &Path, cfg: ExpCfg, lb: u32, expected: &[u8; 32]) -> Load {
    let t0 = Instant::now();
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => return Load::Absent(format!("{}: {e}", path.display())),
    };
    let t_read = t0.elapsed().as_secs_f64();
    if bytes.len() as u64 != 5 + (8u64 << lb) || bytes[0] != 1 || bytes[1..5] != lb.to_le_bytes() {
        eprintln!("[ASSET] REFUSED TabExpAssetLength: {}", path.display());
        return Load::Refused("TabExpAssetLength");
    }
    let t1 = Instant::now();
    let got = crate::cast_exact_ref::fs::derive_key(CTX_PUBLIC_TABLE, &bytes);
    let t_hash = t1.elapsed().as_secs_f64();
    if &got != expected {
        eprintln!("[ASSET] REFUSED TabExpAssetDigest: {}", path.display());
        return Load::Refused("TabExpAssetDigest");
    }
    let t2 = Instant::now();
    let t: Vec<u64> =
        bytes[5..].chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().expect("8"))).collect();
    if t.iter().any(|&x| x >= P) {
        eprintln!("[ASSET] REFUSED TabExpAssetNonCanonical: {}", path.display());
        return Load::Refused("TabExpAssetNonCanonical");
    }
    eprintln!(
        "[ASSET] TabExp asset {}: read {:.3} s, digest {:.3} s (matches the source constant), decode {:.3} s",
        path.display(),
        t_read,
        t_hash,
        t2.elapsed().as_secs_f64()
    );
    Load::Ok(TabExp { cfg, lb, t })
}

/// The file bytes of a table (the digest preimage).
pub fn to_bytes(tab: &TabExp) -> Vec<u8> {
    let mut b = Vec::with_capacity(5 + 8 * tab.t.len());
    b.push(1);
    b.extend_from_slice(&tab.lb.to_le_bytes());
    tab.t.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small() -> (TabExp, [u8; 32]) {
        let t: Vec<u64> = (0..16u64).map(|i| i * 7 + 1).collect();
        let tab = TabExp { cfg: ExpCfg::attention(6).unwrap(), lb: 4, t };
        let d = crate::cast_exact_ref::fs::tabexp_digest(4, &tab.t).unwrap();
        (tab, d)
    }

    fn file(name: &str, b: &[u8]) -> PathBuf {
        let p = std::env::temp_dir().join(format!("tabexp_asset_{}_{name}", std::process::id()));
        std::fs::write(&p, b).unwrap();
        p
    }

    #[test]
    fn the_file_bytes_hash_to_the_pd_row_10_digest() {
        let (tab, d) = small();
        assert_eq!(crate::cast_exact_ref::fs::derive_key(CTX_PUBLIC_TABLE, &to_bytes(&tab)), d);
        let p = file("ok", &to_bytes(&tab));
        match load_with(&p, tab.cfg, 4, &d) {
            Load::Ok(t) => assert_eq!(t.t, tab.t),
            o => panic!("{o:?}"),
        }
    }

    #[test]
    fn a_tampered_asset_is_refused_by_name() {
        let (tab, d) = small();
        let mut b = to_bytes(&tab);
        b[20] ^= 1;
        assert!(matches!(load_with(&file("bit", &b), tab.cfg, 4, &d), Load::Refused("TabExpAssetDigest")));
        let mut s = to_bytes(&tab);
        s.pop();
        assert!(matches!(load_with(&file("short", &s), tab.cfg, 4, &d), Load::Refused("TabExpAssetLength")));
        let mut h = to_bytes(&tab);
        h[1] = 5;
        assert!(matches!(load_with(&file("hdr", &h), tab.cfg, 4, &d), Load::Refused("TabExpAssetLength")));
        // a non-canonical entry under its own matching digest
        let mut nc = to_bytes(&tab);
        nc[5..13].copy_from_slice(&P.to_le_bytes());
        let dn = crate::cast_exact_ref::fs::derive_key(CTX_PUBLIC_TABLE, &nc);
        assert!(matches!(load_with(&file("nc", &nc), tab.cfg, 4, &dn), Load::Refused("TabExpAssetNonCanonical")));
    }

    #[test]
    fn a_missing_asset_falls_back() {
        let (tab, d) = small();
        let p = std::env::temp_dir().join("tabexp_asset_does_not_exist");
        assert!(matches!(load_with(&p, tab.cfg, 4, &d), Load::Absent(_)));
    }

    #[test]
    #[ignore = "builds the 2^25 table (about 1 s release)"]
    fn the_source_constant_is_the_digest_of_the_built_table() {
        let c = ExpCfg::attention(6).unwrap();
        let tab = TabExp::build(&crate::cast_exact_ref::exp::ExpTables::build(c).unwrap()).unwrap();
        assert_eq!(tab.lb, ASSET_LB);
        assert_eq!(tab.digest(), ASSET_DIGEST);
    }
}
