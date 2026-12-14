//! ZKSEED T-SEED-4: search a run directory for the per-proof seed and for values
//! derived from it (spec v1.4.6 10.5 labels, written from the spec).
//! `cargo test --test zkseed_scan`: self test with a planted file (positive control).
//! Real scan: ZKSEED_SEED=<64 hex> ZKSEED_DIR=<dir> cargo test --test zkseed_scan -- real_scan --ignored --nocapture
// usage: seedscan <seed hex 64> <dir> [nsalt=64] [npad=64] [--selftest]
// Labels per spec v1.4.6 10.5: 16 B tag || u32 a || u32 b || u64 c, keyed BLAKE3 (seed).
// Needles: the 32 seed bytes; 16 B windows (at step 1) of the first nsalt salts
// (layer 0, oracle 0, leaf i) and the first npad pad values (layer 0, oracle 1, cell i)
// as 32 B outputs; the pad value mod p as 8 B LE. Short needles are 8 B (field value only).
use std::{fs, path::Path};
const P: u128 = 0xffff_ffff_0000_0001;
fn label(tag: &[u8; 16], a: u32, b: u32, c: u64) -> [u8; 32] {
    let mut l = [0u8; 32];
    l[..16].copy_from_slice(tag);
    l[16..20].copy_from_slice(&a.to_le_bytes());
    l[20..24].copy_from_slice(&b.to_le_bytes());
    l[24..].copy_from_slice(&c.to_le_bytes());
    l
}
fn kh(seed: &[u8; 32], l: &[u8; 32]) -> [u8; 32] {
    *blake3::keyed_hash(seed, l).as_bytes()
}
fn mod_p_u256(v: &[u8; 32]) -> u64 {
    // LE u256 mod p, Horner over 64-bit limbs: (x * 2^64 + limb) mod p.
    let mut r: u128 = 0;
    for i in (0..4).rev() {
        let limb = u64::from_le_bytes(v[8 * i..8 * i + 8].try_into().unwrap()) as u128;
        r = ((r << 64) % P + limb) % P;
    }
    r as u64
}
fn needles(seed: &[u8; 32], ns: u64, np: u64) -> Vec<(String, Vec<u8>)> {
    let mut n: Vec<(String, Vec<u8>)> = vec![("seed".into(), seed.to_vec())];
    for i in 0..ns {
        let s = kh(seed, &label(b"fasr.c2p.salt.v1", 0, 0, i));
        for w in 0..=16 {
            n.push((format!("salt{i}@{w}"), s[w..w + 16].to_vec()));
        }
    }
    for i in 0..np {
        let v = kh(seed, &label(b"fasr.c2p.pad.v1\0", 0, 1, i));
        for w in 0..=16 {
            n.push((format!("pad{i}@{w}"), v[w..w + 16].to_vec()));
        }
        n.push((format!("padfe{i}"), mod_p_u256(&v).to_le_bytes().to_vec()));
    }
    n
}
fn walk(d: &Path, out: &mut Vec<std::path::PathBuf>) {
    if let Ok(rd) = fs::read_dir(d) {
        for e in rd.flatten() {
            let p = e.path();
            let t = fs::symlink_metadata(&p).map(|m| m.file_type());
            match t {
                Ok(t) if t.is_dir() => walk(&p, out),
                Ok(t) if t.is_file() => out.push(p),
                _ => {}
            }
        }
    }
}
fn find(hay: &[u8], nd: &[u8]) -> bool {
    hay.windows(nd.len()).any(|w| w == nd)
}
fn scan(seed: &[u8; 32], dir: &Path, ns: u64, np: u64) -> Vec<String> {
    let nd = needles(seed, ns, np);
    let mut files = Vec::new();
    walk(dir, &mut files);
    let mut hits = Vec::new();
    for f in &files {
        let Ok(b) = fs::read(f) else { continue };
        for (name, v) in &nd {
            // opened salts and pads are on the wire by design: only the seed is searched there
            if name != "seed" && f.extension().map(|e| e == "zkp").unwrap_or(false) {
                continue;
            }
            if find(&b, v) {
                hits.push(format!("{} in {}", name, f.display()));
            }
        }
    }
    println!("SCANNED files {} needles {} dir {}", files.len(), nd.len(), dir.display());
    hits
}
fn unhex(s: &str) -> [u8; 32] {
    let mut o = [0u8; 32];
    for i in 0..32 {
        o[i] = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex");
    }
    o
}

fn unhex_t(s: &str) -> [u8; 32] { unhex(s) }

#[test]
fn selftest_kat_and_planted_controls() {
    let seed: [u8; 32] = core::array::from_fn(|i| i as u8);
    // spec 10.5 KATs: pad (layer 0, oracle 1, cell 0) -> 0xece066c528e14bf5; salt (0,0,0) -> 62f9a9d7..
    let v = kh(&seed, &label(b"fasr.c2p.pad.v1\0", 0, 1, 0));
    assert_eq!(mod_p_u256(&v), 0xece0_66c5_28e1_4bf5, "pad KAT");
    let s = kh(&seed, &label(b"fasr.c2p.salt.v1", 0, 0, 0));
    assert_eq!(&s[..4], &[0x62, 0xf9, 0xa9, 0xd7], "salt KAT");
    let d = std::env::temp_dir().join(format!("seedscan_ctl_{}", std::process::id()));
    fs::create_dir_all(&d).unwrap();
    fs::write(d.join("clean.log"), b"nothing here").unwrap();
    assert!(scan(&seed, &d, 64, 64).is_empty(), "clean dir has 0 hits");
    let mut blob = vec![7u8; 100];
    blob.extend_from_slice(&s[3..19]);
    blob.extend_from_slice(&[9u8; 50]);
    fs::write(d.join("planted.bin"), &blob).unwrap();
    let h = scan(&seed, &d, 64, 64);
    assert!(h.iter().any(|x| x.starts_with("salt0@3")), "planted salt window found: {h:?}");
    fs::write(d.join("planted2.bin"), seed).unwrap();
    assert!(scan(&seed, &d, 64, 64).iter().any(|x| x.starts_with("seed ")), "planted seed found");
    let mut p64 = vec![1u8; 10];
    p64.extend_from_slice(&mod_p_u256(&kh(&seed, &label(b"fasr.c2p.pad.v1\0", 0, 1, 63))).to_le_bytes());
    fs::write(d.join("planted3.dat"), &p64).unwrap();
    assert!(scan(&seed, &d, 64, 64).iter().any(|x| x.starts_with("padfe63")), "planted pad value found");
    fs::remove_dir_all(&d).unwrap();
}

#[test]
#[ignore]
fn real_scan() {
    let seed = unhex_t(&std::env::var("ZKSEED_SEED").expect("ZKSEED_SEED"));
    let dir = std::env::var("ZKSEED_DIR").expect("ZKSEED_DIR");
    let hits = scan(&seed, Path::new(&dir), 64, 64);
    for h in &hits { println!("HIT {h}"); }
    println!("SEEDSCAN {} hits {}", if hits.is_empty() { "PASS" } else { "FAIL" }, hits.len());
    assert!(hits.is_empty());
}
