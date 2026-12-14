//! Known-answer scripts of the device event kernel (cuda/fasr/txext.cuh).
//! The reference is `Blake3Chain`; with `TXEXT_KAT_OUT=<path>` the test writes
//! the scripts that `cuda/fasr/txext_check.cu` replays on the device.
//! Test only: nothing here is a prover or verifier path.

use super::field::{canon, B};
use super::fs::{Blake3Chain, FsChain, Tag};
use super::tags;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn hex(b: &[u8]) -> String {
    if b.is_empty() {
        return "-".to_string();
    }
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn leak(v: Vec<u8>) -> Tag {
    Tag::new(Box::leak(v.into_boxed_slice()))
}

#[test]
fn event_scripts_match_the_host_chain() {
    let real = [
        tags::SC_ROUND,
        tags::SC_CH,
        tags::SC_FINALS,
        tags::FT_ROOTS,
        tags::FT_CHILDREN,
        tags::FT_BATCH,
        tags::FT_LAYER,
        tags::EXP_DENOM,
        tags::RG_MU,
    ];
    let mut rng = Rng(0x7478_6578_7432_0001);
    let mut out = String::from("V2\n");
    let (mut n_scripts, mut n_sq_big) = (0, 0);
    for sc in 0..80u64 {
        let seed = [(sc as u8).wrapping_mul(37).wrapping_add(1); 32];
        let mut ch = Blake3Chain::new(b"txext-kat", 0, 0x474C_0307, &seed);
        out += &format!("init {}\nscript\n", hex(&ch.digest()));
        let nops = 1 + rng.below(40) as usize;
        let mut coords: Vec<u64> = Vec::new();
        let mut idx = 0u64;
        for id in 0..nops as u32 {
            let tag = if rng.below(4) == 0 {
                let n = 1 + rng.below(64) as usize;
                leak((0..n).map(|_| rng.next() as u8).collect())
            } else {
                real[rng.below(real.len() as u64) as usize]
            };
            if rng.below(3) != 0 {
                // absorb of 0 to 4 segments, total up to 900 bytes (one chunk with the frame)
                let nseg = rng.below(5) as usize;
                let mut segs: Vec<Vec<u8>> = Vec::new();
                let mut tot = 0usize;
                for _ in 0..nseg {
                    let room = 900usize.saturating_sub(tot);
                    let n = if rng.below(4) == 0 { [0usize, 1, 7, 8, 24, 31, 32, 33][rng.below(8) as usize].min(room) } else { (rng.below(260) as usize).min(room) };
                    segs.push((0..n).map(|_| rng.next() as u8).collect());
                    tot += n;
                }
                let cat: Vec<u8> = segs.iter().flatten().copied().collect();
                ch.absorb(tag, &cat);
                out += &format!("a {id} {} {}", hex(tag.bytes()), segs.len());
                for s in &segs {
                    out += &format!(" {}", hex(s));
                }
                out += "\n";
            } else {
                let k = [1u32, 2, 3, 4, 5, 11, 31, 32, 33, 40][rng.below(10) as usize];
                let c = ch.squeeze_coords(tag, k);
                idx += 1;
                if k > 3 {
                    n_sq_big += 1;
                }
                coords.extend(c.iter().map(|x: &B| canon(*x)));
                out += &format!("s {id} {} {k}\n", hex(tag.bytes()));
            }
        }
        let cs: Vec<String> = coords.iter().map(|x| x.to_string()).collect();
        out += &format!("end {} {} {} {}\n", hex(&ch.digest()), idx, coords.len(), cs.join(" "));
        n_scripts += 1;
    }
    assert!(n_scripts == 80 && n_sq_big > 20);
    if let Ok(p) = std::env::var("TXEXT_KAT_OUT") {
        std::fs::write(p, out).expect("write the KAT scripts");
    }
}
