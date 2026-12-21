//! Verifier-side differential checks against complete, unchanged TVF8STPC proofs.
//! Only the libtest build can supply contradictory expectations. No archive,
//! transcript, optimizer fact, or acceptance check is edited.
use crate::goldilocks::Ext as E;
use crate::tv::{
    b3_gemm_ver::{B3GemmOut, br14_wgrad_offset, nano_br14_wgrad_rows},
    f8_contract::ORACLE_BR14,
    f8_step_wire::{self as wire, F8StepEcho},
    run_registration::RunRegistration,
};
use ark_ff::One;
use std::{
    cell::Cell,
    fs,
    io::{Read, Write},
    path::PathBuf,
    process::{Command, Stdio},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Expectation {
    Canonical,
    OtherMaskedClass,
    OtherDenominator,
    OtherGradientSlot,
}

thread_local! {
    static EXPECTATION: Cell<Expectation> = const { Cell::new(Expectation::Canonical) };
    static VISITS: Cell<usize> = const { Cell::new(0) };
}

// The production expectation is e_0(v) + beta * 1. Change just the
// numerator or just the denominator at the same row and vocabulary point.
pub(crate) fn expected_masked_row(value: E, beta: E, point: &[E]) -> E {
    let other = match EXPECTATION.get() {
        Expectation::OtherMaskedClass => {
            let second = point[0] * point[1..].iter().map(|&x| E::one() - x).product::<E>();
            second + beta
        }
        Expectation::OtherDenominator => value + beta,
        _ => return value,
    };
    VISITS.set(VISITS.get() + 1);
    assert_ne!(value, other);
    other
}

// All 57 honest GEMMs have been verified. Test the connection to the
// optimizer's commitment using two existing same-shape weight-gradient slots.
// Keep the actual backward output, its mask term, and the BR14 root fixed.
pub(crate) fn expected_optimizer_inputs(mut outputs: Vec<B3GemmOut>) -> Vec<B3GemmOut> {
    if EXPECTATION.get() != Expectation::OtherGradientSlot {
        return outputs;
    }
    let rows = nano_br14_wgrad_rows().unwrap();
    assert_eq!(rows.len(), 57);
    assert_eq!(outputs.len(), rows.len());
    let idx = rows.iter().position(|r| r.slot == "g_gate_0").unwrap();
    let gate = &rows[idx];
    let (up, log_size) = br14_wgrad_offset("g_up_0").unwrap();
    assert_eq!(gate.log_size, log_size);
    assert_ne!(gate.offset, up);
    for term in &mut outputs[idx].out_lin_claim.terms {
        if term.oracle == ORACLE_BR14 && term.offset == gate.offset && term.log_size == log_size {
            term.offset = up;
            VISITS.set(VISITS.get() + 1);
        }
    }
    outputs
}

// Like the standalone verifier, run each step once in its own process.
// The child only exists in the library test harness. Pass the exact epoch
// archive through stdin, and give it the three independently checked pins.
fn step_child(pins: &str) -> ! {
    let mut fields = pins.split(',');
    let mut pin = || wire::hex32(fields.next().unwrap()).unwrap();
    let (batch, start, data) = (pin(), pin(), pin());
    let expected = match fields.next() {
        Some("Canonical") => Expectation::Canonical,
        Some("OtherMaskedClass") => Expectation::OtherMaskedClass,
        Some("OtherDenominator") => Expectation::OtherDenominator,
        Some("OtherGradientSlot") => Expectation::OtherGradientSlot,
        _ => panic!("missing test expectation"),
    };
    assert!(fields.next().is_none());
    let mut bytes = vec![];
    std::io::stdin().read_to_end(&mut bytes).unwrap();
    EXPECTATION.set(expected);
    let result = wire::verify_f8_step(
        &bytes,
        Some(batch),
        Some(start),
        Some(data),
        &crate::opt19_fixture::step_facts,
    );
    assert_eq!(
        VISITS.get(),
        usize::from(expected != Expectation::Canonical)
    );
    let code = match result {
        Ok(report) => {
            assert_eq!(report.pins, 3);
            assert_eq!(report.b8.br14, report.opt19.br14);
            println!("{}", report.line());
            0
        }
        Err(e) => {
            println!("{}", e.line());
            1
        }
    };
    std::io::stdout().flush().unwrap();
    std::process::exit(code);
}

fn check(cases: &[Expectation]) {
    const CHILD: &str = "TV_NANO_LIBTEST_PINS";
    if let Ok(pins) = std::env::var(CHILD) {
        step_child(&pins);
    }
    let root = PathBuf::from(
        std::env::var_os("TV_M2_NANO_CURRENT_FIXTURE")
            .expect("set the private M2 fixture directory"),
    );
    let registration = root.join("m2.registration").canonicalize().unwrap();
    let run = root.join("m2").canonicalize().unwrap();
    assert!(!registration.starts_with(&run));
    let pins = RunRegistration::decode(&fs::read_to_string(registration).unwrap()).unwrap();
    assert_eq!(pins.batches.len(), 2);
    let stmts: Vec<_> = (1..=2)
        .map(|k| fs::read(run.join(format!("step{k:04}.f8stm"))).unwrap())
        .collect();
    // Use the same bytes for every replay, even if the directory changes.
    let proofs: Vec<_> = (1..=2)
        .map(|k| fs::read(run.join(format!("step{k:04}.tvf8"))).unwrap())
        .collect();
    let archive = |k: u32| Ok(Some(proofs[k as usize - 1].clone()));
    let epoch = |mismatch_at, which| {
        let runner = |k: u32, bytes: &[u8], batch: Option<[u8; 32]>, start: [u8; 32]| {
            let batch = batch.unwrap();
            assert_eq!(batch, pins.batches[k as usize - 1].digest);
            let case = if k == mismatch_at {
                which
            } else {
                Expectation::Canonical
            };
            let args = format!(
                "{},{},{},{case:?}",
                wire::hex(&batch),
                wire::hex(&start),
                wire::hex(&pins.dataset_root)
            );
            let mut child = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    std::thread::current().name().unwrap(),
                    "--ignored",
                    "--nocapture",
                    "--quiet",
                ])
                .env_clear()
                .env(CHILD, args)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            let mut input = child.stdin.take().unwrap();
            // The child reads all bytes before verifying or emitting diagnostics.
            input.write_all(bytes).unwrap();
            drop(input);
            let out = child.wait_with_output().unwrap();
            let text = String::from_utf8(out.stdout).unwrap();
            let mut receipts = text.lines().filter_map(F8StepEcho::parse);
            let mut errors = text.lines().filter(|s| s.starts_with("REFUSED F8Step "));
            match (out.status.code(), receipts.next(), errors.next()) {
                (Some(0), Some(e), None)
                    if receipts.next().is_none() && e.checked_nano_masked_row() =>
                {
                    Ok(e)
                }
                (Some(1), None, Some(line)) if errors.next().is_none() => Err(line.to_owned()),
                _ => panic!(
                    "step {k}: missing or inconsistent verifier receipt, exit {:?}",
                    out.status.code()
                ),
            }
        };
        wire::verify_registered_f8_epoch(&stmts, &pins.start, pins.dataset_root, &archive, &runner)
    };
    let valid = epoch(0, Expectation::Canonical).unwrap_or_else(|e| panic!("{}", e.line()));
    assert_eq!(
        (valid.opened.len(), valid.links, valid.obligations),
        (2, 1, 6)
    );
    assert!(
        valid
            .slots
            .iter()
            .copied()
            .eq(pins.batches.iter().map(|b| b.slot))
    );
    for &which in cases {
        for step in 1..=2 {
            let refused = epoch(step, which)
                .err()
                .expect("accepted incompatible boundary");
            assert_eq!(refused.name, wire::NAME_RUNNER, "{}", refused.line());
            let (site, opening) = match which {
                Expectation::OtherMaskedClass | Expectation::OtherDenominator => (
                    wire::NAME_HEAD,
                    "C2' opening {11, 12}: Refusal { site: ScReduce,",
                ),
                Expectation::OtherGradientSlot => (wire::NAME_MAIN, "site C2p(ScReduce)"),
                Expectation::Canonical => unreachable!(),
            };
            let prefix = format!("step {step}: REFUSED F8Step {site} (0xB8 verification failed ");
            assert!(
                refused.why.starts_with(&prefix) && refused.why.contains(opening),
                "{}",
                refused.line()
            );
            eprintln!("step {step} {which:?}: {}", refused.line());
        }
    }
}

#[test]
#[ignore = "requires TV_M2_NANO_CURRENT_FIXTURE with a separate registration"]
fn row_255_rejects_wrong_numerator_or_denominator() {
    check(&[Expectation::OtherMaskedClass, Expectation::OtherDenominator]);
}

#[test]
#[ignore = "requires TV_M2_NANO_CURRENT_FIXTURE with a separate registration"]
fn s6_rejects_a_different_optimizer_gradient_slot() {
    check(&[Expectation::OtherGradientSlot]);
}
