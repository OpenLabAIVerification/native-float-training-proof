//! C1a reader and writer closed list (P-CLAIM-291, P-CLAIM-293): the statement decides
//! whether a tail follows a unit; a tail added or omitted against the list is refused by name.
use super::*;
use crate::goldilocks::Goldilocks;
use crate::proof_wire::{get_batch_unit, get_rowscale_unit, put_batch_unit, put_rowscale_unit, TailUnit};
use crate::resident::reduce::{BatchClaimsProof, RowscaleReduceProof};
use crate::sumcheck_ext::SumcheckExtProof;
use zkml_verifier::wire::Reader;

const DEV: u8 = zkml_verifier::fasr_next::STMT_DEV;

fn b(x: u64) -> E {
    lift(Goldilocks::from(x))
}
fn tail() -> MaskedPort {
    MaskedPort { mu_t: b(3), rounds: vec![vec![b(4), b(5), b(6)]], finals: vec![b(7)] }
}
fn batch(masked: Option<MaskedPort>) -> BatchClaimsProof {
    BatchClaimsProof { sumcheck: SumcheckExtProof { round_polys: Vec::new() }, f_final: b(9), masked }
}
fn rowscale(masked: Option<MaskedPort>) -> RowscaleReduceProof {
    RowscaleReduceProof { sumcheck: SumcheckExtProof { round_polys: Vec::new() }, u_final: b(1), x_final: b(2), masked }
}
fn bytes_batch(x: &BatchClaimsProof, u: TailUnit) -> Vec<u8> {
    let mut w = Vec::new();
    put_batch_unit(&mut w, x, u);
    w
}
/// The refusal text of a put that must panic; a put that does not panic fails the test.
fn refusal(f: impl FnOnce() + std::panic::UnwindSafe) -> String {
    let e = std::panic::catch_unwind(f).expect_err("the put must be refused");
    e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).expect("text")
}

/// A clear unit at a C1a clear site: no tail written, none read; a masked tail there is
/// refused by name at put; a masked unit with no tail is the same bytes (control: the
/// masked decode of the clear bytes ends short, so the two decodes differ).
#[test]
fn clear_site_decodes_plain_and_refuses_a_tail() {
    set_statement_byte(DEV);
    let mut n = 0;
    for site in CLEAR_AT_C1A {
        let clear = bytes_batch(&batch(None), TailUnit::Clear(site));
        let masked = bytes_batch(&batch(Some(tail())), TailUnit::Masked);
        assert!(masked.len() > clear.len(), "{site}: the masked unit is longer by its tail");
        let mut r = Reader::new(&clear);
        let got = get_batch_unit(&mut r, TailUnit::Clear(site)).expect("plain decode");
        r.finish().expect("the clear unit is read whole");
        assert!(got.masked.is_none() && got.f_final == b(9), "{site}");
        let mut r = Reader::new(&clear);
        assert!(get_batch_unit(&mut r, TailUnit::Masked).is_err(), "{site}: CONTROL: the masked decode of clear bytes is short");
        let why = refusal(|| {
            let _ = bytes_batch(&batch(Some(tail())), TailUnit::Clear(site));
        });
        assert!(why.contains(NAME_MASKED_AT_CLEAR_SITE) && why.contains(site), "{site}: {why}");
        n += 1;
    }
    assert_eq!(n, 2);
    set_statement(false);
}

/// A masked unit reads its tail: the round trip is exact; a masked unit outside the list
/// decodes the tail whatever the site is called.
#[test]
fn masked_unit_round_trips_its_tail() {
    set_statement_byte(DEV);
    let x = batch(Some(tail()));
    let w = bytes_batch(&x, TailUnit::Masked);
    let mut r = Reader::new(&w);
    let got = get_batch_unit(&mut r, TailUnit::Masked).expect("masked decode");
    r.finish().expect("whole");
    assert_eq!(got.masked, Some(tail()));
    let y = rowscale(Some(tail()));
    let mut w = Vec::new();
    put_rowscale_unit(&mut w, &y, TailUnit::Masked);
    let mut r = Reader::new(&w);
    assert_eq!(get_rowscale_unit(&mut r, TailUnit::Masked).expect("rowscale").masked, Some(tail()));
    set_statement(false);
}

/// Outside B1 (no full design adopted: `silu_swap_on` false) a stub-shaped unit still reads
/// its tail; with the switch off no unit reads one.
#[test]
fn outside_b1_the_stub_position_still_reads_its_tail() {
    assert!(!crate::skel::silu_swap_on(), "precondition: no B1 form adopted in this process");
    set_statement_byte(DEV);
    for name in EMPTY_STUB_AT_C1A {
        let w = bytes_batch(&batch(Some(tail())), TailUnit::Stub(name));
        let mut r = Reader::new(&w);
        let got = get_batch_unit(&mut r, TailUnit::Stub(name)).expect("decode");
        r.finish().expect("whole");
        assert_eq!(got.masked, Some(tail()), "{name}: the tail is read outside B1");
    }
    set_statement_byte(4);
    let w = bytes_batch(&batch(None), TailUnit::Masked);
    let mut r = Reader::new(&w);
    assert!(get_batch_unit(&mut r, TailUnit::Masked).expect("flag off").masked.is_none());
    r.finish().expect("flag-off bytes are the clear unit");
    set_statement(false);
}

/// The verifier decode arms the switch from the statement byte before it reads any proof
/// byte (the decode runs before `absorb_sb14`). The file is missing, so the decode fails
/// after the arm; the arm is the thing under test, and the byte 4 call is the control.
#[test]
fn verifier_decode_arms_the_switch_before_the_decode() {
    set_statement(false);
    let missing = std::env::temp_dir().join("zkml-tail-list-missing.zkp");
    let missing = missing.to_str().expect("path");
    assert!(crate::skel::v4v::open_decode(missing, 4, 0).is_err());
    assert!(!statement(), "CONTROL: byte 4 leaves the switch off");
    assert!(crate::skel::v4v::open_decode(missing, DEV, 0).is_err());
    assert!(statement() && statement_byte() == DEV, "byte 0xF4 arms the switch before the read");
    set_statement(false);
}

/// Own process (`skel::adopt` is global): the B1 form at 0xF4. The stub decodes plain with
/// no tail; a planted tail is refused by name at put and by `b1_stub_ok`; every stub unit of
/// the list is covered.
#[test]
#[ignore = "own process (skel::adopt is global): --exact --ignored tail_list_tests"]
fn b1_stub_decodes_plain_and_refuses_a_planted_tail() {
    use crate::resident::mlp::sound::{b1_stub_ok, HCommittedProof, NAME_B1_STUB};
    use crate::resident::reduce::CastReduceProof;
    let mut sb = vec![0u8; 16];
    sb[8] = DEV;
    let stages = crate::skel::Stages { full: true, ..Default::default() };
    crate::skel::adopt(stages, DEV, Some(sb)).expect("adopt the B1 form at 0xF4");
    assert!(crate::skel::silu_swap_on() && adopted_part_f(), "precondition: B1 at 0xF4");
    set_statement_byte(DEV);
    let stub = |planted: Option<usize>| HCommittedProof {
        fracs: Vec::new(),
        exhibit: Vec::new(),
        odd: (0, 0, false, 0),
        exhibit_join: BatchClaimsProof {
            sumcheck: SumcheckExtProof { round_polys: Vec::new() },
            f_final: E::zero(),
            masked: if planted == Some(0) { Some(tail()) } else { None },
        },
        down: RowscaleReduceProof { masked: (planted == Some(1)).then(tail), ..RowscaleReduceProof::stub() },
        up: RowscaleReduceProof { masked: (planted == Some(2)).then(tail), ..RowscaleReduceProof::stub() },
    };
    let skip = CastReduceProof::<crate::fp8::Fp8>::skipped();
    let clean = stub(None);
    assert!(b1_stub_ok(&clean, &skip), "the honest stub");
    let mut w = Vec::new();
    crate::proof_wire::ProofWire::put(&clean, &mut w);
    let mut r = Reader::new(&w);
    let got = <HCommittedProof as crate::proof_wire::ProofWire>::get(&mut r).expect("the stub decodes plain");
    r.finish().expect("no tail is read: the stub is read whole");
    assert!(got.exhibit_join.masked.is_none() && got.down.masked.is_none() && got.up.masked.is_none());
    set_statement_byte(4);
    let mut w_off = Vec::new();
    crate::proof_wire::ProofWire::put(&clean, &mut w_off);
    assert_eq!(w, w_off, "the stub bytes do not depend on the switch");
    set_statement_byte(DEV);
    let mut n = 0;
    for i in 0..3usize {
        let bad = stub(Some(i));
        assert!(!b1_stub_ok(&bad, &skip), "unit {i}: b1_stub_ok refuses a masked tail");
        let why = refusal(|| {
            let mut w = Vec::new();
            crate::proof_wire::ProofWire::put(&bad, &mut w);
        });
        assert!(why.contains(NAME_B1_STUB) && why.contains(EMPTY_STUB_AT_C1A[i]), "unit {i}: {why}");
        n += 1;
    }
    assert_eq!(n, EMPTY_STUB_AT_C1A.len());
    set_statement(false);
}

/// Census pin (P-CLAIM-293): the asymmetric None units are exactly 3 stub units and 2 clear
/// sites. A new None site changes a count here and needs a ruling.
#[test]
fn closed_list_census_is_five_units() {
    assert_eq!(EMPTY_STUB_AT_C1A.len(), 3, "mlp.h exhibit_join, down, up");
    assert_eq!(CLEAR_AT_C1A.len(), 2, "logit_row_batch, rowscale_batch");
    for s in EMPTY_STUB_AT_C1A {
        assert!(!CLEAR_AT_C1A.contains(s), "{s}: a unit is in one list only");
    }
}

/// The census books a masked tail in its own bucket (a stop of the first 0xF4 row: batch,
/// rowscale and hadamard tails were not counted, 47344 B unbucketed). A tail adds its bytes
/// and 1 unit; an absent tail adds nothing; the bucket is part of `bucketed`.
#[test]
fn census_books_every_masked_tail_in_its_own_bucket() {
    use crate::proof_wire::{cen_masked, masked_tail_len, ProofSizeCensus};
    let mut c = ProofSizeCensus::default();
    cen_masked(&mut c, &None);
    assert_eq!((c.masked_port, c.masked_units, c.bucketed()), (0, 0, 0), "CONTROL: no tail, no bytes");
    let t = Some(tail());
    let n = masked_tail_len(&t);
    assert!(n > 0, "the tail has bytes");
    cen_masked(&mut c, &t);
    cen_masked(&mut c, &t);
    assert_eq!((c.masked_port, c.masked_units), (2 * n, 2));
    assert_eq!(c.bucketed(), 2 * n, "the bucket is conserved into the total");
    let x = batch(t.clone());
    assert_eq!(bytes_batch(&x, TailUnit::Masked).len() - bytes_batch(&batch(None), TailUnit::Masked).len(), n);
}
