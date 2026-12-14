//! E-11 view of `t`: framing injectivity and the order guard.

use super::*;
use crate::fasr_next::order::{OrderGuard, OrderRules};
use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, MSC_ROOT6, SC_CH, SC_ROUND};

const A: Tag = Tag::new(b"t/a");
const B2: Tag = Tag::new(b"t/ab");

fn tr() -> Transcript {
    Transcript::new(b"tview-test")
}

enum Ev {
    Abs(Tag, &'static [u8]),
    Sq(Tag),
}

fn run(evs: &[Ev]) -> [u8; 32] {
    let mut t = tr();
    let mut v = TView::new(&mut t);
    for e in evs {
        match e {
            Ev::Abs(g, p) => v.absorb(*g, p),
            Ev::Sq(g) => {
                v.squeeze_coords(*g, 3);
            }
        }
    }
    t.digest()
}

#[test]
fn absorb_is_one_framed_call_and_matches_the_raw_stream() {
    let mut t1 = tr();
    TView::new(&mut t1).absorb(A, b"xyz");
    let mut t2 = tr();
    let mut raw = header(KIND_ABSORB, A, 3);
    raw.extend_from_slice(b"xyz");
    t2.absorb_bytes(&raw);
    assert_eq!(t1.digest(), t2.digest());
    // squeeze: header (0x5A, tag, 0) then t's own 3-coordinate squeeze
    let mut t3 = tr();
    let c = TView::new(&mut t3).squeeze_coords(A, 3);
    let mut t4 = tr();
    t4.absorb_bytes(&header(KIND_SQUEEZE, A, 0));
    let c2 = t4.squeeze_coords::<B>(3);
    assert_eq!((c, t3.digest()), (c2, t4.digest()));
    assert!(TView::new(&mut tr()).tx_state().is_none());
}

#[test]
fn different_event_sequences_of_equal_total_length_give_different_states() {
    let mut inner = header(KIND_ABSORB, B2, 1);
    inner.push(b'q');
    let inner: &'static [u8] = Box::leak(inner.into_boxed_slice());
    let seqs: Vec<Vec<Ev>> = vec![
        vec![Ev::Abs(A, b"xy"), Ev::Abs(A, b"z")],
        vec![Ev::Abs(A, b"x"), Ev::Abs(A, b"yz")],
        vec![Ev::Abs(A, b"xyz")],
        // length-shift: bytes of the next frame moved into the payload
        vec![Ev::Abs(A, inner)],
        vec![Ev::Abs(A, b""), Ev::Abs(B2, b"q")],
        // tag shift: same concatenated tag ++ payload bytes
        vec![Ev::Abs(A, b"bq")],
        vec![Ev::Abs(B2, b"q")],
        // absorb vs squeeze of the same tag
        vec![Ev::Abs(A, b"")],
        vec![Ev::Sq(A)],
        vec![Ev::Sq(A), Ev::Abs(A, b"")],
        vec![Ev::Abs(A, b""), Ev::Sq(A)],
    ];
    let ds: Vec<[u8; 32]> = seqs.iter().map(|s| run(s)).collect();
    for i in 0..ds.len() {
        for j in i + 1..ds.len() {
            assert_ne!(ds[i], ds[j], "sequences {i} and {j} collide");
        }
        assert_eq!(run(&seqs[i]), ds[i], "deterministic {i}");
    }
}

#[test]
fn a_squeeze_before_its_absorb_is_refused_by_the_order_guard() {
    let mut t = tr();
    let mut v = TView::new(&mut t);
    let mut g = OrderGuard::new(&mut v, OrderRules::default());
    g.squeeze_coords(SC_CH, 3);
    assert_eq!(g.fault(), Some(&b"sc/ch"[..]), "sc/ch before any sc/round");
    // honest twin: the round message first
    let mut t = tr();
    let mut v = TView::new(&mut t);
    let mut g = OrderGuard::new(&mut v, OrderRules::default());
    g.absorb(MSC_ROOT6, &[0u8; 32]);
    g.absorb(MSC_MU_T, &[0u8; 24]);
    g.squeeze_coords(MSC_EPS, 3);
    g.absorb(SC_ROUND, &[0u8; 48]);
    g.squeeze_coords(SC_CH, 3);
    assert_eq!(g.fault(), None);
}

// ---- JUNCTION: legacy port records interleaved with the view's frames

#[cfg(feature = "field_k3")]
mod junction {
    use super::*;

    const KAT: &str = crate::fasr_next::c2p_verify::v4::KAT_TVIEW_V2;

    fn hexb(s: &str) -> Vec<u8> {
        (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect()
    }

    fn tag_of(n: &str) -> Tag {
        use crate::fasr_next::tags::*;
        match n {
            "msc/root6" => MSC_ROOT6,
            "msc/mu_t" => MSC_MU_T,
            "msc/eps" => MSC_EPS,
            "sc/round" => SC_ROUND,
            "sc/ch" => SC_CH,
            "sc/finals" => SC_FINALS,
            _ => panic!("tag {n}"),
        }
    }

    /// `(raw?, tag, input, digest)` of chain A_k2.
    fn chain_a() -> (String, Vec<(bool, String, Vec<u8>, String)>) {
        let mut label = String::new();
        let mut evs = Vec::new();
        let mut on = false;
        for l in KAT.lines() {
            let f = |k: &str| {
                let at = l.find(&format!("{k}=")).unwrap() + k.len() + 1;
                l[at..].split(' ').next().unwrap().to_string()
            };
            if l.starts_with("CHAIN ") {
                on = f("name") == "A_k2";
                if on {
                    label = f("label");
                }
            } else if on && l.starts_with("EVENT ") {
                let raw = l.contains(" RAW ");
                let tag = if raw { String::new() } else { f("tag") };
                evs.push((raw, tag, hexb(&f("input")), f("digest")));
            }
        }
        (label, evs)
    }

    fn dg(t: &Transcript) -> String {
        t.digest().iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Run the chain with legacy absorbs `legacy[k]` (raw `absorb_bytes`, as the
    /// port makes) before event `k`; `via_view` picks the view or raw replay.
    fn run_chain(legacy: &[&[u8]], via_view: bool) -> Vec<String> {
        let (label, evs) = chain_a();
        assert_eq!(label.as_str(), "c2p-kat-c2-tview");
            let mut t = Transcript::new(b"c2p-kat-c2-tview");
        let mut out = Vec::new();
        for (k, (raw, tag, input, _)) in evs.iter().enumerate() {
            if let Some(l) = legacy.get(k).filter(|l| !l.is_empty()) {
                t.absorb_bytes(l);
            }
            if *raw {
                t.absorb_bytes(input);
            } else if via_view {
                let hl = 2 + tag.len() + 8;
                let mut v = TView::new(&mut t);
                if input[0] == KIND_ABSORB {
                    v.absorb(tag_of(tag), &input[hl..]);
                } else {
                    v.squeeze_coords(tag_of(tag), 3);
                }
            } else {
                t.absorb_bytes(input);
                if input[0] == KIND_SQUEEZE {
                    t.squeeze_coords::<B>(3);
                }
            }
            out.push(dg(&t));
        }
        if let Some(l) = legacy.get(evs.len()) {
            t.absorb_bytes(l);
            out.push(dg(&t));
        }
        out
    }

    #[test]
    fn the_raw_br14_record_and_legacy_absorbs_interleave_with_frames_on_the_kat_states() {
        let (_, evs) = chain_a();
        assert!(evs[0].0 && evs[0].2.len() == 53, "event 0 is the raw 53-byte BR14 record");
        // no legacy absorb: every event digest is the KAT's (adapter = KAT)
        let plain = run_chain(&[], true);
        for (k, e) in evs.iter().enumerate() {
            assert_eq!(plain[k], e.3, "KAT digest after event {k}");
        }
        // a legacy port absorb before BR14, between every frame and after the
        // last: the view and a raw replay of the same bytes agree at every step
        let before: &[u8] = b"port: legacy absorb before BR14";
        let mid: &[u8] = b"port: legacy absorb between frames";
        let after: &[u8] = b"port: legacy absorb after the finals";
        let mut leg: Vec<&[u8]> = vec![before];
        leg.extend(std::iter::repeat_n(mid, evs.len() - 1));
        leg.push(after);
        let a = run_chain(&leg, true);
        let b = run_chain(&leg, false);
        assert_eq!(a, b, "view = raw replay with legacy absorbs interleaved");
        assert_ne!(a[0], evs[0].3, "the legacy absorb moves the state");
        // the same legacy bytes moved across 1 frame boundary: a different state
        let n = evs.len();
        let mut at3: Vec<&[u8]> = vec![b""; n + 1];
        let mut at4 = at3.clone();
        at3[3] = mid;
        at4[4] = mid;
        assert_ne!(run_chain(&at3, true).last(), run_chain(&at4, true).last());
    }
}

/// FRESH_U Y1: a legacy raw absorb whose bytes are a frame image collides
/// with the frame, so mixed-stream injectivity rests on the schedule.
#[test]
fn a_legacy_absorb_equal_to_a_frame_image_collides_with_the_frame() {
    let mut t1 = tr();
    TView::new(&mut t1).absorb(A, b"payload");
    let mut t2 = tr();
    let mut img = header(KIND_ABSORB, A, 7);
    img.extend_from_slice(b"payload");
    t2.absorb_bytes(&img);
    assert_eq!(t1.digest(), t2.digest(), "an unframed absorb of a frame image is the frame");
    // a different length in the legacy absorb does not collide
    let mut t3 = tr();
    t3.absorb_bytes(&img[..img.len() - 1]);
    assert_ne!(t1.digest(), t3.digest());
}
