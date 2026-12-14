//! Producer execution choices only. These never enter ProofOptions, verifier
//! arguments, a Plan, a statement, a transcript or proof bytes.
use std::ffi::OsString;
use zkml_reduction::private_training::tiny_transformer_package::Event;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ArithmeticSchedule {
    #[default]
    Serial,
    Pair,
}
impl ArithmeticSchedule {
    pub fn label(self) -> &'static str {
        match self {
            Self::Serial => "serial",
            Self::Pair => "pair",
        }
    }
    pub fn ensure_supported(self) -> Result<(), String> {
        if self == Self::Pair && cfg!(any(feature = "cuda", feature = "cuda_kernels")) {
            return Err("paired arithmetic construction requires the CPU build".into());
        }
        Ok(())
    }
    pub fn pair_at(self, events: &[Event], next: usize) -> bool {
        if self != Self::Pair {
            return false;
        }
        let Some(Event::Arithmetic(first)) = events.get(next).copied() else {
            return false;
        };
        let (Some(second), Some(next)) = (first.checked_add(1), next.checked_add(1)) else {
            return false;
        };
        events.get(next) == Some(&Event::Arithmetic(second))
    }
}

/// Remove this execution-only option before the protocol options are parsed.
/// Preserve all other arguments, including non-UTF8 filesystem paths, exactly.
pub fn parse(raw: &[OsString]) -> Result<(Vec<OsString>, ArithmeticSchedule), String> {
    let mut args = Vec::with_capacity(raw.len());
    let mut schedule = ArithmeticSchedule::Serial;
    let mut selected = false;
    let mut position = 0;
    while position < raw.len() {
        if raw[position] == "--arithmetic-schedule" {
            if selected {
                return Err("duplicate --arithmetic-schedule".into());
            }
            selected = true;
            position += 1;
            schedule = match raw.get(position).and_then(|value| value.to_str()) {
                Some("serial") => ArithmeticSchedule::Serial,
                Some("pair") => ArithmeticSchedule::Pair,
                _ => return Err("--arithmetic-schedule requires serial|pair".into()),
            };
        } else {
            args.push(raw[position].clone());
        }
        position += 1;
    }
    Ok((args, schedule))
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkml_reduction::private_training::tiny_transformer_package::codec::ProofOptions;

    fn args(values: &[&str]) -> Vec<OsString> {
        values.iter().map(|value| OsString::from(*value)).collect()
    }
    #[test]
    fn execution_option_is_stripped_without_changing_protocol_options() {
        let raw = args(&[
            "native", "fixture", "verifier", "output", "--codec", "compact",
        ]);
        let expected = ProofOptions::parse_cli(&raw, 4).unwrap();
        assert_eq!(
            parse(&raw).unwrap(),
            (raw.clone(), ArithmeticSchedule::Serial)
        );
        for value in ["serial", "pair"] {
            for at in [0, 4, raw.len()] {
                let mut with = raw.clone();
                with.splice(at..at, args(&["--arithmetic-schedule", value]));
                let (stripped, schedule) = parse(&with).unwrap();
                assert_eq!(stripped, raw);
                assert_eq!(schedule.label(), value);
                assert_eq!(ProofOptions::parse_cli(&stripped, 4).unwrap(), expected);
            }
        }
        for bad in [
            args(&["--arithmetic-schedule"]),
            args(&["--arithmetic-schedule", "parallel"]),
            args(&["--arithmetic-schedule", "--codec"]),
            args(&[
                "--arithmetic-schedule",
                "pair",
                "--arithmetic-schedule",
                "pair",
            ]),
            args(&[
                "--arithmetic-schedule",
                "serial",
                "--arithmetic-schedule",
                "pair",
            ]),
        ] {
            assert!(parse(&bad).is_err());
        }
    }
    #[cfg(unix)]
    #[test]
    fn parsing_preserves_non_utf8_paths_and_rejects_non_utf8_schedule_values() {
        use std::os::unix::ffi::OsStringExt;
        let path = OsString::from_vec(vec![b'/', 255]);
        let raw = vec![path.clone(), "--arithmetic-schedule".into(), "pair".into()];
        assert_eq!(
            parse(&raw).unwrap(),
            (vec![path.clone()], ArithmeticSchedule::Pair)
        );
        assert!(parse(&["--arithmetic-schedule".into(), path]).is_err());
    }
    #[test]
    fn paired_batches_preserve_every_event_and_odd_tails_in_order() {
        let events = vec![
            Event::Input(0),
            Event::WordJoin(0),
            Event::Arithmetic(0),
            Event::Arithmetic(1),
            Event::Arithmetic(2),
            Event::WordJoin(1),
            Event::Arithmetic(3),
            Event::Arithmetic(4),
            Event::Arithmetic(5),
        ];
        for schedule in [ArithmeticSchedule::Serial, ArithmeticSchedule::Pair] {
            let mut batches = Vec::new();
            let mut next = 0;
            while next < events.len() {
                let width = if schedule.pair_at(&events, next) {
                    2
                } else {
                    1
                };
                batches.push(events[next..next + width].to_vec());
                next += width;
            }
            assert_eq!(
                batches.iter().flatten().copied().collect::<Vec<_>>(),
                events
            );
            let paired = batches.iter().filter(|batch| batch.len() == 2).count();
            assert_eq!(
                paired,
                if schedule == ArithmeticSchedule::Pair {
                    2
                } else {
                    0
                }
            );
            assert_eq!(batches.last().unwrap(), &[Event::Arithmetic(5)]);
        }
        for invalid in [
            vec![],
            vec![Event::Arithmetic(0)],
            vec![Event::Arithmetic(0), Event::Arithmetic(2)],
            vec![Event::Arithmetic(usize::MAX), Event::Arithmetic(0)],
            vec![Event::Arithmetic(0), Event::WordJoin(0)],
        ] {
            assert!(!ArithmeticSchedule::Pair.pair_at(&invalid, 0));
        }
        // Each carried step supplies its own schedule, so no pair crosses it.
        assert!(!ArithmeticSchedule::Pair.pair_at(&[Event::Arithmetic(3)], 0));
        assert!(!ArithmeticSchedule::Pair.pair_at(&events, usize::MAX));
    }
    #[test]
    fn cpu_only_selection_is_explicit_and_serial_builds_remain_available() {
        ArithmeticSchedule::Serial.ensure_supported().unwrap();
        assert_eq!(
            ArithmeticSchedule::Pair.ensure_supported().is_err(),
            cfg!(any(feature = "cuda", feature = "cuda_kernels"))
        );
    }
}
