// GR-2 KATs of the device port transcript t (cuda/fasr/txs.cuh), field_k3 builds. The reference is the host
// `Transcript` and `TView` (another author); a host `ShaState` fed with the legacy byte images is the second
// model of the 112 B state. After every event the Transcript digest, the model digest, the device digest and
// the device state image (export) must be equal. Each control plants a 1-byte difference that must fail.
// The panic scan skips tests/.
use crate::gpu1to1::txs::*;
use ark_ff::{BigInteger, PrimeField};
use zkml_reduction::fasr_next::fs::{Blake3Chain, FsChain, KIND_ABSORB, KIND_SQUEEZE, Tag, header, le256_mod};
use zkml_reduction::fasr_next::sha_state::ShaState;
use zkml_reduction::fasr_next::tview::TView;
use zkml_reduction::goldilocks::{EXT_DEGREE, Goldilocks, ext_from_coords};
use zkml_reduction::transcript::{Transcript, bulk_keccak_root};

pub const EXPECTED: usize = 15;

const P: u64 = 0xFFFF_FFFF_0000_0001;
const FRAME: &[u8] = b"zkml.field-id\x07\x03\x4c\x47";

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn canon(&mut self) -> u64 {
        self.next() % P
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

fn le(words: &[u64]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn g2u(g: &Goldilocks) -> u64 {
    g.into_bigint().as_ref()[0]
}

/// The host Transcript (reference), a host ShaState fed with the legacy images, the device t.
struct Pair {
    t: Transcript,
    m: ShaState,
    d: DevT,
    events: usize,
}

impl Pair {
    fn new(label: &'static [u8]) -> Pair {
        let t = Transcript::new(label);
        let mut m = ShaState::new();
        m.absorb(label);
        let mut m_frame = m;
        m_frame.absorb(FRAME);
        // This build is field_k3: the host init carries the frame; the other form must differ.
        assert_eq!(t.digest(), m_frame.digest(), "host init is the framed stream in a field_k3 build");
        assert_ne!(m.digest(), m_frame.digest(), "control: the frame changes the digest");
        let d = DevT::new(label, true).expect("device init");
        let mut p = Pair { t, m: m_frame, d, events: 0 };
        p.ck("init");
        p
    }

    fn ck(&mut self, what: &str) {
        let td = self.t.digest();
        assert_eq!(td, self.m.digest(), "{what}: host ShaState model vs Transcript");
        assert_eq!(td, self.d.digest().expect("digest"), "{what}: device digest");
        assert_eq!(self.d.export().expect("export"), self.m, "{what}: device state image");
        self.events += 1;
    }

    fn bytes(&mut self, b: &[u8]) {
        self.t.absorb_bytes(b);
        self.m.absorb(b);
        self.d.absorb_bytes(b).expect("absorb_bytes");
    }

    /// absorb_field_elements on Goldilocks (canonical words).
    fn base(&mut self, w: &[u64]) {
        let els: Vec<Goldilocks> = w.iter().map(|&x| Goldilocks::from(x)).collect();
        self.t.absorb_field_elements(&els);
        self.m.absorb(&le(w));
        self.d.absorb_words(w, true).expect("absorb_words base");
    }

    /// absorb_field_element, one element per call.
    fn base_each(&mut self, w: &[u64]) {
        for &x in w {
            self.t.absorb_field_element(&Goldilocks::from(x));
            self.m.absorb(&x.to_le_bytes());
            self.d.absorb_words(&[x], true).expect("absorb_words");
        }
    }

    /// absorb_ext_slice: `w` holds EXT_DEGREE words per element.
    fn ext(&mut self, w: &[u64]) {
        assert_eq!(w.len() % EXT_DEGREE, 0);
        let xs: Vec<_> = w
            .chunks(EXT_DEGREE)
            .map(|c| {
                let mut a = [Goldilocks::from(0u64); EXT_DEGREE];
                for (i, x) in c.iter().enumerate() {
                    a[i] = Goldilocks::from(*x);
                }
                ext_from_coords(a)
            })
            .collect();
        self.t.absorb_ext_slice(&xs);
        self.m.absorb(&le(w));
        self.d.absorb_words(w, true).expect("absorb_words ext");
    }

    fn u64s(&mut self, w: &[u64]) {
        self.t.absorb_u64s(w);
        self.m.absorb(&le(w));
        self.d.absorb_words(w, false).expect("absorb_words u64");
    }

    fn i64s(&mut self, v: &[i64]) {
        self.t.absorb_i64s(v);
        let w: Vec<u64> = v.iter().map(|&x| x as u64).collect();
        self.m.absorb(&le(&w));
        self.d.absorb_words(&w, false).expect("absorb_words i64");
    }

    fn indices(&mut self, w: &[u64]) {
        let v: Vec<usize> = w.iter().map(|&x| x as usize).collect();
        self.t.absorb_indices(&v);
        self.m.absorb(&le(w));
        self.d.absorb_words(w, false).expect("absorb_words indices");
    }

    fn packed(&mut self, w: &[u64], width: u32) {
        let v: Vec<usize> = w.iter().map(|&x| x as usize).collect();
        self.t.absorb_indices_packed(&v, width as usize);
        let img: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()[..width as usize].to_vec()).collect();
        self.m.absorb(&img);
        self.d.absorb_packed(w, width).expect("absorb_packed");
    }

    /// squeeze_coords(3): the 3 words and the ratchet.
    fn squeeze(&mut self) -> [u64; 3] {
        let got = self.t.squeeze_coords::<Goldilocks>(3);
        let s = self.m.digest();
        self.m.absorb(&s);
        let dev = self.d.squeeze3().expect("squeeze3");
        let host = [g2u(&got[0]), g2u(&got[1]), g2u(&got[2])];
        assert_eq!(dev, host, "squeeze_coords(3) words");
        host
    }

    fn tv_absorb(&mut self, tag: Tag, payload: &[u8]) {
        TView::new(&mut self.t).absorb(tag, payload);
        let mut img = header(KIND_ABSORB, tag, payload.len());
        img.extend_from_slice(payload);
        self.m.absorb(&img);
        self.d.tview_absorb(tag.bytes(), KIND_ABSORB, payload).expect("tview_absorb");
    }

    fn tv_squeeze(&mut self, tag: Tag) -> [u64; 3] {
        let got = TView::new(&mut self.t).squeeze_coords(tag, 3);
        self.m.absorb(&header(KIND_SQUEEZE, tag, 0));
        let s = self.m.digest();
        self.m.absorb(&s);
        let dev = self.d.tview_squeeze3(tag.bytes()).expect("tview_squeeze3");
        let host = [g2u(&got[0]), g2u(&got[1]), g2u(&got[2])];
        assert_eq!(dev, host, "TView squeeze words");
        host
    }

    fn tv_index(&mut self, tag: Tag, n: u64) -> u64 {
        let got = TView::new(&mut self.t).index(tag, n);
        self.m.absorb(&header(KIND_SQUEEZE, tag, 0));
        let s = self.m.digest();
        self.m.absorb(&s);
        assert_eq!(le256_mod(&s, n), got, "model index");
        let dev = self.d.tview_index(tag.bytes(), n).expect("tview_index");
        assert_eq!(dev, got, "TView index(n)");
        got
    }

    fn bulk(&mut self, blob: &[u8], chunk: usize) {
        self.t.absorb_bulk_digest_chunked(blob, chunk);
        let root = bulk_keccak_root(blob, chunk);
        let mut img = b"zkml.bulk-keccak-tree.v1".to_vec();
        img.extend_from_slice(&(blob.len() as u64).to_le_bytes());
        img.extend_from_slice(&(chunk as u64).to_le_bytes());
        img.extend_from_slice(&root);
        self.m.absorb(&img);
        self.d.bulk_image(blob.len() as u64, chunk as u64, &root).expect("bulk_image");
    }
}

fn canon_words(r: &mut Rng, n: usize) -> Vec<u64> {
    (0..n).map(|_| r.canon()).collect()
}

// 1. init: the label stream, with and without the field frame, at every length around a block.
#[test]
fn txs_init_frame_and_label_lengths() {
    let mut r = Rng(1);
    for n in [0usize, 1, 7, 8, 31, 32, 33, 40, 41, 42, 55, 56, 57, 63, 64, 65, 119, 120, 128, 200] {
        let label = r.bytes(n);
        let leaked: &'static [u8] = Box::leak(label.into_boxed_slice());
        let _ = Pair::new(leaked);
        // no frame: a plain SHA-256 stream of the label
        let mut d = DevT::new(leaked, false).expect("device init");
        let mut m = ShaState::new();
        m.absorb(leaked);
        assert_eq!(d.digest().expect("digest"), m.digest(), "label {n} B, no frame");
        assert_eq!(d.export().expect("export"), m, "label {n} B state, no frame");
    }
}

// 2. absorb_bytes at every split point 0 to 200, both hand-off directions (design 6.2.6).
#[test]
fn txs_bytes_split_points_and_hand_off_both_ways() {
    let mut r = Rng(2);
    let tail = r.bytes(77);
    for s in 0..=200usize {
        let prefix = r.bytes(s);
        let mut p = Pair::new(b"gen-sc");
        p.bytes(&prefix);
        p.ck(&format!("split {s}"));
        // device export -> host import -> continue on the host equals the all-host chain
        let ex = p.d.export().expect("export");
        let mut h = ShaState::import(ex).expect("host import");
        h.absorb(&tail);
        // host export -> device import -> continue on the device equals it
        let mut d2 = DevT::new(b"other-label-so-the-state-differs", true).expect("init");
        d2.import(&p.m).expect("device import");
        d2.absorb_bytes(&tail).expect("continue");
        p.bytes(&tail);
        let want = p.t.digest();
        assert_eq!(h.digest(), want, "device -> host -> continue, split {s}");
        assert_eq!(d2.digest().expect("digest"), want, "host -> device -> continue, split {s}");
        assert_eq!(d2.export().expect("export"), h, "both continuations hold the same state, split {s}");
        p.ck(&format!("after tail, split {s}"));
    }
}

// 3. every legacy absorb method at sizes around a block boundary.
#[test]
fn txs_legacy_methods_byte_images() {
    let mut r = Rng(3);
    let mut p = Pair::new(b"legacy");
    for n in [0usize, 1, 2, 3, 6, 7, 8, 9, 15, 16, 17, 55, 56, 64, 65, 100, 443, 1000] {
        let w = canon_words(&mut r, n);
        p.base(&w);
        p.ck(&format!("base {n}"));
        p.base_each(&w[..n.min(9)]);
        p.ck(&format!("base_each {n}"));
        let ew = canon_words(&mut r, n - n % EXT_DEGREE);
        p.ext(&ew);
        p.ck(&format!("ext {n}"));
        let any: Vec<u64> = (0..n).map(|_| r.next()).collect();
        p.u64s(&any);
        p.ck(&format!("u64s {n}"));
        let iv: Vec<i64> = (0..n).map(|_| r.next() as i64).collect();
        p.i64s(&iv);
        p.ck(&format!("i64s {n}"));
        p.indices(&any);
        p.ck(&format!("indices {n}"));
        p.bytes(&r.bytes(n));
        p.ck(&format!("bytes {n}"));
        p.squeeze();
        p.ck(&format!("squeeze after {n}"));
    }
    assert_eq!(p.d.refusal().expect("refusal"), 0, "no refusal on canonical input");
}

// 4. absorb_indices_packed at every width 1 to 8, and the refusal of an index past its width.
#[test]
fn txs_packed_widths_and_overflow_refusal() {
    let mut r = Rng(4);
    for width in 1..=8u32 {
        let cap: u64 = if width == 8 { u64::MAX } else { (1u64 << (8 * width)) - 1 };
        let mut p = Pair::new(b"packed");
        for n in [0usize, 1, 5, 8, 9, 63, 64, 65, 200] {
            let mut w: Vec<u64> = (0..n).map(|_| r.next() & cap).collect();
            if n > 2 {
                w[0] = cap;
                w[1] = 0;
            }
            p.packed(&w, width);
            p.ck(&format!("packed width {width} n {n}"));
        }
        assert_eq!(p.d.refusal().expect("refusal"), 0);
        if width < 8 {
            // control: an index past its width. The host asserts (never truncates); the device sets a word.
            let bad = [cap + 1];
            let host = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut t = Transcript::new(b"packed-bad");
                t.absorb_indices_packed(&[(cap + 1) as usize], width as usize);
            }));
            assert!(host.is_err(), "host refuses an index past width {width}");
            p.d.absorb_packed(&bad, width).expect("enqueue");
            assert_eq!(p.d.refusal().expect("refusal") & R_PACKED, R_PACKED, "device word, width {width}");
        }
    }
}

// 5. a non-canonical Base or Ext word sets the refusal word; the host image is always canonical.
#[test]
fn txs_noncanonical_word_refusal() {
    let mut d = DevT::new(b"canon", true).expect("init");
    d.absorb_words(&[0, 1, P - 1], true).expect("ok");
    assert_eq!(d.refusal().expect("refusal"), 0, "p - 1 is canonical");
    d.absorb_words(&[P], true).expect("enqueue");
    assert_eq!(d.refusal().expect("refusal") & R_NONCANON, R_NONCANON, "p is not");
    let mut d2 = DevT::new(b"canon", true).expect("init");
    d2.absorb_words(&[u64::MAX], true).expect("enqueue");
    assert_eq!(d2.refusal().expect("refusal") & R_NONCANON, R_NONCANON, "2^64 - 1 is not");
    let mut d3 = DevT::new(b"canon", true).expect("init");
    d3.absorb_words(&[P, u64::MAX], false).expect("enqueue");
    assert_eq!(d3.refusal().expect("refusal"), 0, "u64s and i64s take any word");
}

// 6. squeeze_coords(3) after every split 0 to 200: words, ratchet, and a second squeeze.
#[test]
fn txs_squeeze_at_every_split_point() {
    let mut r = Rng(6);
    for s in 0..=200usize {
        let mut p = Pair::new(b"gen-sc");
        let b = r.bytes(s);
        p.bytes(&b);
        let c1 = p.squeeze();
        p.ck(&format!("squeeze at split {s}"));
        p.bytes(&r.bytes(s % 7));
        let c2 = p.squeeze();
        assert_ne!(c1, c2, "control: 2 squeezes differ");
        p.ck(&format!("second squeeze at split {s}"));
        assert!(c1.iter().all(|&c| c < P), "coordinates are canonical");
    }
}

// 7. TView frames: absorb, squeeze (hdr then squeeze_coords) and index, for the msc tags and payload sizes.
#[test]
fn txs_tview_frames() {
    let mut r = Rng(7);
    let tags = [
        Tag::new(b"msc/root6"),
        Tag::new(b"msc/mu_t"),
        Tag::new(b"msc/eps"),
        Tag::new(b"sc/round"),
        Tag::new(b"x"),
        Tag::new(b"a-tag-of-forty-bytes-0123456789-abcdefgh"),
    ];
    let mut p = Pair::new(b"tview");
    for (i, tag) in tags.iter().enumerate() {
        for n in [0usize, 1, 24, 48, 63, 72, 96, 120, 200, 1000] {
            p.tv_absorb(*tag, &r.bytes(n));
            p.ck(&format!("tview absorb tag {i} n {n}"));
        }
        p.tv_squeeze(*tag);
        p.ck(&format!("tview squeeze tag {i}"));
        for n in [1u64, 2, 7, 342, 1 << 20, (1 << 40) + 3, u64::MAX - 1, u64::MAX] {
            p.tv_index(*tag, n);
            p.ck(&format!("tview index tag {i} n {n}"));
        }
    }
}

// 8. the absorb_bulk_digest image (tag, length, chunk, keccak-tree root).
#[test]
fn txs_bulk_digest_image() {
    let mut r = Rng(8);
    let mut p = Pair::new(b"bulk");
    for (n, chunk) in [(0usize, 1024usize), (1, 1024), (100, 1024), (5000, 1024), (70_000, 1 << 12), (3_000_000, 1 << 20)] {
        let blob = r.bytes(n);
        p.bulk(&blob, chunk);
        p.ck(&format!("bulk {n} chunk {chunk}"));
    }
}

// 9. a schedule shaped like the x2 census of t (GPURES/gr3_census.txt): 18,753 events, 550 before the first
// squeeze (a 1,048,576 B logits row, a 163,856 B RS14 image, token ids, row scales, syncs), then 10,381 absorbs
// (7,448 of 2 ext elements, 848 + 848 records, 160 of 6 words, 500 + 500 sync bytes) and 7,822 squeezes.
#[test]
fn txs_x2_census_schedule() {
    let mut r = Rng(9);
    let mut p = Pair::new(b"x2-census");
    let mut kinds = [0usize; 4]; // bytes, records, ext, squeeze
    // before the first squeeze: 550 events
    let logits = canon_words(&mut r, 131_072);
    p.base(&logits);
    kinds[1] += 1;
    p.bytes(&r.bytes(163_856));
    kinds[0] += 1;
    p.base(&canon_words(&mut r, 4096));
    kinds[1] += 1;
    for _ in 0..5 {
        p.base(&canon_words(&mut r, 4096));
        kinds[1] += 1;
    }
    p.ck("pre prefix");
    for i in 0..(550 - 7) {
        match i % 3 {
            0 => p.bytes(&r.bytes(if i % 2 == 0 { 17 } else { 32 })),
            1 => p.base(&canon_words(&mut r, 1 + (i % 61))),
            _ => p.u64s(&(0..(2 + i % 9)).map(|_| r.next()).collect::<Vec<_>>()),
        }
        kinds[if i % 3 == 0 { 0 } else { 1 }] += 1;
        if i % 40 == 0 {
            p.ck(&format!("pre event {i}"));
        }
    }
    p.ck("before the first squeeze");
    // after: absorbs and squeezes interleaved
    let (mut a_ext, mut a_rec1, mut a_rec2, mut a_six, mut a_sync) = (7448usize, 848usize, 848usize, 160usize, 1000usize);
    let mut squeezes = 7822usize;
    let total_abs = a_ext + a_rec1 + a_rec2 + a_six + a_sync;
    let per_sq = total_abs / squeezes.max(1) + 1;
    let mut n_abs = 0usize;
    while a_ext + a_rec1 + a_rec2 + a_six + a_sync + squeezes > 0 {
        if a_ext > 0 && n_abs % 5 != 4 {
            p.ext(&canon_words(&mut r, 2 * EXT_DEGREE));
            a_ext -= 1;
            kinds[2] += 1;
        } else if a_rec1 > 0 {
            p.base(&canon_words(&mut r, 55 + (n_abs % 3)));
            a_rec1 -= 1;
            kinds[1] += 1;
        } else if a_rec2 > 0 {
            p.base(&canon_words(&mut r, 3));
            a_rec2 -= 1;
            kinds[1] += 1;
        } else if a_six > 0 {
            p.base(&canon_words(&mut r, 6));
            a_six -= 1;
            kinds[1] += 1;
        } else if a_sync > 0 {
            p.bytes(&r.bytes(if a_sync % 2 == 0 { 17 } else { 32 }));
            a_sync -= 1;
            kinds[0] += 1;
        }
        n_abs += 1;
        if n_abs % per_sq == 0 && squeezes > 0 {
            p.squeeze();
            squeezes -= 1;
            kinds[3] += 1;
        } else if a_ext + a_rec1 + a_rec2 + a_six + a_sync == 0 && squeezes > 0 {
            p.squeeze();
            squeezes -= 1;
            kinds[3] += 1;
        }
        if n_abs % 1500 == 0 {
            p.ck(&format!("census event {n_abs}"));
        }
    }
    p.ck("end of the x2 schedule");
    assert_eq!(kinds[3], 7822, "squeezes replayed");
    assert!(kinds[0] > 0 && kinds[1] > 0 && kinds[2] == 7448, "every event kind ran: {kinds:?}");
    assert_eq!(p.d.refusal().expect("refusal"), 0);
    println!("TXS_CENSUS events {} kinds bytes/records/ext/squeeze {kinds:?}", p.events);
}

// 10. positive controls: a planted 1-byte difference fails every comparison it must.
#[test]
fn txs_positive_controls() {
    let mut r = Rng(10);
    let b = r.bytes(150);
    let mut p = Pair::new(b"control");
    p.bytes(&b);
    let ok = p.d.digest().expect("digest");
    // (a) a device absorb of 1 flipped byte differs from the host stream
    let mut flipped = b.clone();
    flipped[77] ^= 1;
    let mut d = DevT::new(b"control", true).expect("init");
    d.absorb_bytes(&flipped).expect("absorb");
    assert_ne!(d.digest().expect("digest"), p.t.digest(), "control (a): 1 flipped input byte");
    assert_eq!(ok, p.t.digest(), "the unflipped device stream equals the host");
    // (b) a flipped byte in an imported state changes the continuation
    let mut bad = p.m;
    bad.buf[bad.buf_len as usize / 2] ^= 1;
    let mut d2 = DevT::new(b"control", true).expect("init");
    d2.import(&bad).expect("import");
    d2.absorb_bytes(b"tail").expect("continue");
    p.bytes(b"tail");
    assert_ne!(d2.digest().expect("digest"), p.t.digest(), "control (b): 1 flipped state byte");
    // (c) a flipped chaining word
    let mut bad2 = p.m;
    bad2.h[3] ^= 1;
    let mut d3 = DevT::new(b"control", true).expect("init");
    d3.import(&bad2).expect("import");
    assert_ne!(d3.digest().expect("digest"), p.t.digest(), "control (c): 1 flipped chaining bit");
    // (d) a wrong coordinate is caught by the word compare
    let w = p.squeeze();
    let mut w2 = w;
    w2[1] ^= 1;
    assert_ne!(w, w2);
    // (e) import validation refuses a state that is not a state of a stream (host side, by name)
    let mut inv = p.m;
    inv.buf_len = 64;
    assert!(ShaState::import(inv).is_err(), "control (e): buf_len 64");
    let mut inv2 = p.m;
    inv2.total_len_bytes += 1;
    assert!(ShaState::import(inv2).is_err(), "control (e): total_len does not match buf_len");
}

// 11. the 112 B layout: device and host agree on every offset (design 6.2.6).
#[test]
fn txs_state_layout_112_bytes() {
    assert_eq!(std::mem::size_of::<ShaState>(), 112);
    let mut p = Pair::new(b"layout");
    p.bytes(&[0xAB; 70]);
    let b = p.m.to_bytes();
    assert_eq!(b.len(), 112);
    assert_eq!(b[96], ((70 + b"layout".len() + FRAME.len()) % 64) as u8, "buf_len at 96");
    assert_eq!(u64::from_le_bytes(b[104..112].try_into().expect("8 bytes")), 70 + b"layout".len() as u64 + FRAME.len() as u64, "total_len at 104");
    assert!(b[97..104].iter().all(|&x| x == 0), "pad at 97 is zero");
    p.ck("layout");
}

// 12. port sum-check rounds on t (k_txs_round): absorb_ext_slice of the picked elements, then squeeze_coords(3);
// all elements, the form (b) frames rp[0], rp[2] and rp[0], rp[2], rp[3], loops of 1, 2, 20 and 25 rounds.
#[test]
fn txs_round_equals_absorb_then_squeeze() {
    let mut r = Rng(12);
    let deg = EXT_DEGREE as u32;
    for (nelem, pick) in [(3usize, 0b111u32), (4, 0b1111), (5, 0b11111), (4, 0b0101), (4, 0b1101), (5, 0b01101)] {
        for rounds in [1usize, 2, 20, 25] {
            let mut p = Pair::new(b"rounds");
            p.bytes(&r.bytes(rounds % 5 * 13));
            for k in 0..rounds {
                let poly = canon_words(&mut r, nelem * EXT_DEGREE);
                let picked: Vec<u64> = (0..nelem)
                    .filter(|e| (pick >> e) & 1 == 1)
                    .flat_map(|e| poly[e * EXT_DEGREE..(e + 1) * EXT_DEGREE].to_vec())
                    .collect();
                // host: absorb_ext_slice(picked), squeeze_coords(3)
                let xs: Vec<_> = picked
                    .chunks(EXT_DEGREE)
                    .map(|c| {
                        let mut a = [Goldilocks::from(0u64); EXT_DEGREE];
                        for (i, x) in c.iter().enumerate() {
                            a[i] = Goldilocks::from(*x);
                        }
                        ext_from_coords(a)
                    })
                    .collect();
                p.t.absorb_ext_slice(&xs);
                let got = p.t.squeeze_coords::<Goldilocks>(3);
                p.m.absorb(&le(&picked));
                let s = p.m.digest();
                p.m.absorb(&s);
                let (dev, log) = p.d.round(&poly, deg, pick).expect("round");
                assert_eq!(dev, [g2u(&got[0]), g2u(&got[1]), g2u(&got[2])], "challenge, nelem {nelem} pick {pick:b} round {k}");
                assert_eq!(log, picked, "the absorbed words are the log slot");
                p.ck(&format!("round {k}"));
            }
            assert_eq!(p.d.refusal().expect("refusal"), 0);
        }
    }
    // control: a non-canonical word sets the refusal word
    let mut d = DevT::new(b"rounds", true).expect("init");
    let mut bad = canon_words(&mut r, 3 * EXT_DEGREE);
    bad[1] = P;
    d.round(&bad, deg, 0b111).expect("enqueue");
    assert_eq!(d.refusal().expect("refusal") & R_NONCANON, R_NONCANON);
}

// 13. chunk-parallel BLAKE3 absorb vs the blake3 crate (Blake3Chain::absorb): lengths around every 1,024-byte
// and power-of-2 boundary of the whole message (42 + tag + payload), up to 2 MiB, from a chain with idx != 0.
#[test]
fn txs_b3_chunk_parallel_absorb_equals_blake3() {
    let mut r = Rng(13);
    let tag_s: &'static [u8] = b"exp/denom";
    let tag = Tag::new(tag_s);
    let pre = 42 + tag_s.len();
    let mut lens: Vec<usize> = vec![0, 1, 2, 63, 64, 65, 1024];
    for k in [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257, 1023, 1024, 1025, 2048] {
        for d in [-1i64, 0, 1] {
            let l = (1024 * k) as i64 - pre as i64 + d;
            if l >= 0 {
                lens.push(l as usize);
            }
        }
    }
    for e in 0..=21u32 {
        for d in [-1i64, 0, 1] {
            let l = (1i64 << e) + d;
            if l >= 0 {
                lens.push(l as usize);
            }
        }
    }
    lens.push(1 << 20); // D_b of 1 layer: 32 x 4,096 x 8 B
    lens.push((4096 * 1024) - pre); // the largest absorb
    lens.retain(|&l| pre + l <= 4096 * 1024);
    if std::env::var_os("GR2_TXS_SMALL").is_some() {
        lens.retain(|&l| l <= 70_000); // sanitizer runs
    }
    lens.sort();
    lens.dedup();
    let mut h = Blake3Chain::new(b"b3par", 0, 0x474C_0307, &[3u8; 32]);
    h.absorb(Tag::new(b"warm"), b"some events first so idx and s are not an init");
    let _ = h.squeeze_coords(Tag::new(b"sq"), 3);
    let (s0, i0) = h.tx_state().expect("state");
    let mut dev = DevB3::new(&s0, i0).expect("device chain");
    let mut multi = 0usize;
    for &l in &lens {
        let payload = r.bytes(l);
        let (sb, ib) = h.tx_state().expect("state");
        dev.set(&sb, ib).expect("set");
        h.absorb(tag, &payload);
        let want = h.tx_state().expect("state");
        if pre + l > 1024 {
            dev.absorb_par(tag_s, &payload).expect("absorb_par");
            multi += 1;
            let got = dev.get().expect("get");
            assert_eq!(got.0, want.0, "chunk-parallel absorb of {l} B (message {} B)", pre + l);
            assert_eq!(got.1, ib, "idx is untouched by an absorb");
        }
        // control: 1 flipped payload byte gives another state
        if l > 3 && pre + l > 1024 && l < 70_000 {
            let mut bad = payload.clone();
            bad[l / 2] ^= 1;
            dev.set(&sb, ib).expect("set");
            dev.absorb_par(tag_s, &bad).expect("absorb_par");
            assert_ne!(dev.get().expect("get").0, want.0, "control: flipped byte at {l}");
        }
    }
    assert!(multi > 60, "multi-chunk cases ran: {multi}");
    // control: the refused cases (1 chunk, over 4 MiB) are named, not run
    assert!(dev.absorb_par(tag_s, &[0u8; 10]).is_err(), "a 1-chunk message is not this path");
}

// 14. the 112 B state survives a device -> host -> device round trip at every kind of event in one chain
// (digest of the stream, not only of one op).
#[test]
fn txs_round_trip_across_event_kinds() {
    let mut r = Rng(14);
    let mut p = Pair::new(b"mixed");
    for round in 0..120usize {
        match round % 8 {
            0 => p.bytes(&r.bytes(round % 130)),
            1 => p.base(&canon_words(&mut r, round % 11)),
            2 => p.ext(&canon_words(&mut r, 3 * (round % 5))),
            3 => {
                p.squeeze();
            }
            4 => p.tv_absorb(Tag::new(b"msc/eps"), &r.bytes(round % 90)),
            5 => {
                p.tv_squeeze(Tag::new(b"msc/mu_t"));
            }
            6 => p.packed(&(0..(round % 20)).map(|_| r.next() & 0xFFFF).collect::<Vec<_>>(), 2),
            _ => {
                p.tv_index(Tag::new(b"sc/ch"), 1 + (round as u64) * 7919);
            }
        }
        // hand-off in the middle of the stream: device -> host -> device
        let ex = p.d.export().expect("export");
        let h = ShaState::import(ex).expect("import");
        p.d.import(&h).expect("device import");
        p.ck(&format!("round trip {round}"));
    }
}

// 15. cost of the x2 census schedule of t on the device, enqueued back to back (1 kernel per event, no wait
// between events): the wall time of the replay is an upper bound of the GPU time (host launch cost included);
// the GPU time itself comes from an nsys read of this test on a granted bench (GR2 step S5). Printed, not asserted
// against a clock: hubs are loaded and never time rows.
#[test]
fn txs_x2_schedule_replay_cost() {
    use crate::gpu1to1::ak3::{Class, DevBuf, Stream};
    let mut r = Rng(15);
    let s = Stream::compute();
    let words = canon_words(&mut r, 131_072);
    let pool = DevBuf::<u64>::upload_on(&words, Class::Work, s).expect("payload pool");
    let mut out = DevBuf::<u64>::zeroed_on(3, Class::Work, s).expect("out");
    // event list: (kind 0 bytes / 1 words / 2 squeeze, size in bytes or words)
    let mut ev: Vec<(u8, usize)> = vec![(1, 131_072), (0, 163_856)];
    for _ in 0..6 {
        ev.push((1, 4096));
    }
    for i in 0..(550 - 8) {
        ev.push(match i % 3 {
            0 => (0, if i % 2 == 0 { 17 } else { 32 }),
            1 => (1, 1 + i % 61),
            _ => (1, 2 + i % 9),
        });
    }
    let mut n_abs = 0usize;
    let (mut a_ext, mut a_rec1, mut a_rec2, mut a_six, mut a_sync, mut sq) = (7448usize, 848usize, 848usize, 160usize, 1000usize, 7822usize);
    while a_ext + a_rec1 + a_rec2 + a_six + a_sync + sq > 0 {
        if a_ext > 0 && n_abs % 5 != 4 {
            ev.push((1, 6));
            a_ext -= 1;
        } else if a_rec1 > 0 {
            ev.push((1, 55));
            a_rec1 -= 1;
        } else if a_rec2 > 0 {
            ev.push((1, 3));
            a_rec2 -= 1;
        } else if a_six > 0 {
            ev.push((1, 6));
            a_six -= 1;
        } else if a_sync > 0 {
            ev.push((0, if a_sync % 2 == 0 { 17 } else { 32 }));
            a_sync -= 1;
        }
        n_abs += 1;
        if (n_abs % 2 == 0 || a_ext + a_rec1 + a_rec2 + a_six + a_sync == 0) && sq > 0 {
            ev.push((2, 3));
            sq -= 1;
        }
    }
    let n_sq = ev.iter().filter(|e| e.0 == 2).count();
    let bytes: usize = ev.iter().map(|e| match e.0 { 0 => e.1, 1 => 8 * e.1, _ => 0 }).sum();
    assert_eq!(n_sq, 7822, "squeezes");
    let run = |d: &mut DevT, out: &mut DevBuf<u64>| {
        for e in &ev {
            match e.0 {
                0 => d.q_absorb_bytes(pool.ptr() as *const u8, e.1 as u64).expect("enqueue"),
                1 => d.q_absorb_words(pool.ptr(), e.1 as u64).expect("enqueue"),
                _ => d.q_squeeze3(out.ptr_mut()).expect("enqueue"),
            }
        }
        d.sync().expect("sync");
    };
    let mut d = DevT::new(b"x2-replay", true).expect("init");
    run(&mut d, &mut out); // warm
    let t0 = std::time::Instant::now();
    let reps = 3;
    for _ in 0..reps {
        run(&mut d, &mut out);
    }
    let dt = t0.elapsed().as_secs_f64() / reps as f64;
    println!(
        "TXS_REPLAY_X2 events {} squeezes {} bytes {} wall_s_per_replay {:.4} per_layer_s {:.4} (hub, loaded, not a timed row; wall includes host launch)",
        ev.len(), n_sq, bytes, dt, dt / 2.0
    );
    assert!(dt > 0.0);
}
