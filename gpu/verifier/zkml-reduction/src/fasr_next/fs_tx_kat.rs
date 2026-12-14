//! Known-answer vectors of the device transcript twin (cuda/fasr/tx.cuh).
//! The reference is `Blake3Chain`; with `GPUTX2_KAT_OUT=<path>` the test
//! writes the vectors that `cuda/fasr/tx_check.cu` replays on host and device.
//! Test only: nothing here is a prover or verifier path.

use super::field::{canon, B};
use super::fs::{Blake3Chain, FsChain, Tag};
use super::tags;

const P: u64 = 0xFFFF_FFFF_0000_0001;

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
fn device_transcript_vectors_match_the_host_chain() {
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
    let mut rng = Rng(0x6770_7574_7832_0001);
    let mut ch = Blake3Chain::new(b"gputx2-kat", 0, 0x474C_0307, &[7u8; 32]);
    let mut idx = 0u64;
    let mut out = String::from("V1\n");
    out += &format!("init {}\n", hex(&ch.digest()));
    let lens = [0usize, 1, 31, 32, 33, 63, 64, 65, 119, 120, 121, 127, 128, 129, 200, 500, 900];
    let (mut n_abs, mut n_sq) = (0, 0);
    for ev in 0..600u64 {
        let tag = if rng.below(4) == 0 {
            // a random tag of 1 to 64 bytes
            let n = 1 + rng.below(64) as usize;
            leak((0..n).map(|_| rng.next() as u8).collect())
        } else {
            real[rng.below(real.len() as u64) as usize]
        };
        if ev % 3 != 2 {
            let n = if rng.below(3) == 0 { lens[rng.below(lens.len() as u64) as usize] } else { rng.below(300) as usize };
            let pay: Vec<u8> = (0..n).map(|_| rng.next() as u8).collect();
            ch.absorb(tag, &pay);
            out += &format!("abs {} {} {}\n", hex(tag.bytes()), hex(&pay), hex(&ch.digest()));
            n_abs += 1;
        } else {
            let k = 1 + rng.below(3) as u32;
            let c = ch.squeeze_coords(tag, k);
            idx += 1;
            let cs: Vec<String> = c.iter().map(|x: &B| canon(*x).to_string()).collect();
            out += &format!("sq {} {} {} {} {}\n", hex(tag.bytes()), k, cs.join(" "), hex(&ch.digest()), idx);
            n_sq += 1;
        }
    }
    // Sum-check rounds: state and index before, the round polynomial, then the
    // challenge and the state after (SC_ROUND absorb, SC_CH squeeze of 3).
    let mut n_rnd = 0;
    for r in 0..3000u64 {
        let d = 2 + (r % 3) as usize;
        let nw = 3 * (d + 1);
        let w: Vec<u64> = (0..nw)
            .map(|i| match (r + i as u64) % 17 {
                0 => 0,
                1 => P - 1,
                _ => rng.below(P),
            })
            .collect();
        let s_in = ch.digest();
        let idx_in = idx;
        let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        ch.absorb(tags::SC_ROUND, &bytes);
        let c = ch.squeeze_coords(tags::SC_CH, 3);
        idx += 1;
        let ws: Vec<String> = w.iter().map(|x| x.to_string()).collect();
        out += &format!(
            "rnd {} {} {} {} {} {} {} {} {}\n",
            hex(&s_in),
            idx_in,
            nw,
            ws.join(" "),
            canon(c[0]),
            canon(c[1]),
            canon(c[2]),
            hex(&ch.digest()),
            idx
        );
        n_rnd += 1;
    }
    assert!(n_abs > 300 && n_sq > 150 && n_rnd == 3000);
    if let Ok(p) = std::env::var("GPUTX2_KAT_OUT") {
        std::fs::write(p, out).expect("write the KAT vectors");
    }
}
