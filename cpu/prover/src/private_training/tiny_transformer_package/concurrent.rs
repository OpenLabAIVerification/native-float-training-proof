//! Opt-in, bounded proof construction from the SAME retained package.
//! Compilation and serialization remain sequential; only two independent
//! arithmetic producers (including their mandatory self-checks) overlap.
//! Neither this module nor its pilot advances any verifier Coordinator.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairMode {
    Serial,
    Parallel,
}
impl PairMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Serial => "serial",
            Self::Parallel => "parallel",
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PacketConstruction {
    pub start_seconds: f64,
    pub finish_seconds: f64,
    pub construction_seconds: f64,
    pub self_check_seconds: f64,
    pub construction_plus_self_check_seconds: f64,
}
/// Only public payloads, timings and live original-source counters escape.
pub struct ArithmeticPair {
    pub packets: [Encoded; 2],
    pub construction: [PacketConstruction; 2],
    pub compilation_seconds: f64,
    pub construction_makespan_seconds: f64,
    pub source_counts_before: Vec<RootCount>,
    pub source_counts_after: Vec<RootCount>,
}

fn valid_pair(indices: [usize; 2], parts: usize) -> bool {
    indices[0].checked_add(1) == Some(indices[1]) && indices[1] < parts
}
fn scheduled_pair(events: &[Event], next: usize) -> Result<[usize; 2], Error> {
    let Some(Event::Arithmetic(first)) = events.get(next).copied() else {
        return Err(Error::Order);
    };
    let second = first.checked_add(1).ok_or(Error::Order)?;
    let next_slot = next.checked_add(1).ok_or(Error::Order)?;
    if events.get(next_slot) != Some(&Event::Arithmetic(second)) {
        return Err(Error::Order);
    }
    Ok([first, second])
}
fn begin_attempt(poisoned: &mut bool) -> Result<(), Error> {
    if *poisoned {
        return Err(Error::Poisoned);
    }
    *poisoned = true;
    Ok(())
}
fn run_pair<T: Send>(
    mode: PairMode,
    work: impl Fn(usize) -> Result<T, Error> + Send + Sync,
) -> (Result<T, Error>, Result<T, Error>) {
    match mode {
        // Match ordinary prove_event: the caller runs sequential proof code,
        // whose internal parallel kernels use the global four-worker pool.
        PairMode::Serial => (work(0), work(1)),
        PairMode::Parallel => rayon::join(|| work(0), || work(1)),
    }
}

impl PreparedPackage {
    /// Normal scheduled use: both next events must be consecutive arithmetic
    /// events. Defaults keep prove_event's existing serial behavior. This
    /// exclusively borrows the package until all workers and serialization end;
    /// callers still submit the two resulting payloads to their Coordinator in
    /// their returned order. Failure/panic leaves this package poisoned and all
    /// already-spent native reservations intact. Call from outside a Rayon
    /// worker, with the global CPU pool configured to exactly four workers.
    pub fn prove_next_arithmetic_pair(&mut self, mode: PairMode) -> Result<ArithmeticPair, Error> {
        begin_attempt(&mut self.poisoned)?;
        let indices = scheduled_pair(&self.plan.events, self.next)?;
        let pair = self.construct_arithmetic_pair(indices, mode)?;
        self.next += 2;
        self.poisoned = false;
        Ok(pair)
    }

    /// Bounded measurement only, using real preallocated package PacketPorts.
    /// Requires an untouched package and exactly parts 0/1. It does not prove
    /// the omitted input/page/port joins, advance the normal schedule, or grant
    /// package provenance. It permanently poisons the package to prevent later
    /// normal replay of either already-opened source allocation.
    pub fn prove_arithmetic_pair_pilot(&mut self, mode: PairMode) -> Result<ArithmeticPair, Error> {
        begin_attempt(&mut self.poisoned)?;
        if self.next != 0 || self.counts()?.iter().any(|count| count.used != 0) {
            return Err(Error::Used);
        }
        self.construct_arithmetic_pair([0, 1], mode)
    }

    fn construct_arithmetic_pair(
        &self,
        indices: [usize; 2],
        mode: PairMode,
    ) -> Result<ArithmeticPair, Error> {
        // A compile-time Send+Sync check on the real CPU allocation types.
        // No unsafe impl, cloning, serialization or reconstructed root state.
        fn send_sync<T: Send + Sync>() {}
        send_sync::<FreshCommitment>();
        send_sync::<PreparedPackage>();
        // Native commit's pre-existing entropy-isolation thread joins can
        // block up to two proof workers while its Rayon work runs. Four global
        // workers leave progress capacity. Refuse custom/current worker pools
        // so a second hidden pool cannot invalidate the shared budget.
        if rayon::current_thread_index().is_some() || rayon::current_num_threads() != 4 {
            return Err(Error::Plan);
        }
        if !valid_pair(indices, self.layout.parts.len()) {
            return Err(Error::Order);
        }
        self.check_counts()?;
        let before = self.counts()?;
        let targets = indices.map(|index| RootRef::Helper(self.layout.page_count + index));
        if targets[0] == targets[1] {
            return Err(Error::Root);
        }
        // No package mutation may overlap this exclusive call. Each packet
        // reserves exactly one occurrence of its distinct retained PacketPort;
        // the native PCS atomically charges it before computing an opening.
        for root in targets {
            let slot = self.plan.index(root).map_err(|_| Error::Root)?;
            let count = before.get(slot).ok_or(Error::Root)?;
            if count.root != root || count.used >= count.planned {
                return Err(Error::Budget);
            }
        }
        let compilation = Instant::now();
        let compiled = indices
            .map(|index| {
                layout::compile_part_with_lowering(
                    &self.layout,
                    index,
                    self.endpoints.numerical_values(),
                    self.options.fp32_lowering,
                )
                .map_err(|_| Error::Compilation)
            })
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?;
        let contexts = indices
            .map(|index| {
                package::event_context(&self.header, &self.plan, Event::Arithmetic(index))
                    .map_err(|_| Error::Plan)
            })
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?;
        if contexts[0] == contexts[1] {
            return Err(Error::Plan);
        }
        let compilation_seconds = compilation.elapsed().as_secs_f64();
        let makespan = Instant::now();
        let work = |slot: usize| -> Result<(LiveArgumentPacket, PacketConstruction), Error> {
            let started = Instant::now();
            let start_seconds = makespan.elapsed().as_secs_f64();
            let (mut self_started, mut self_seconds, mut checks) = (None, 0.0, 0);
            let live = prove_argument_packet_with_options(
                &compiled[slot].compiled.circuit,
                &compiled[slot].groups,
                &[self.state(targets[slot])?],
                &contexts[slot],
                &mut |stage| match stage {
                    "internal-argument-verification" => self_started = Some(Instant::now()),
                    "argument-return" => {
                        if let Some(started) = self_started.take() {
                            self_seconds += started.elapsed().as_secs_f64();
                            checks += 1;
                        }
                    }
                    _ => {}
                },
                self.options,
            )?;
            let both = started.elapsed().as_secs_f64();
            if checks != 1 || self_started.is_some() || self_seconds <= 0.0 || both < self_seconds {
                return Err(Error::Verification);
            }
            Ok((
                live,
                PacketConstruction {
                    start_seconds,
                    finish_seconds: makespan.elapsed().as_secs_f64(),
                    construction_seconds: both - self_seconds,
                    self_check_seconds: self_seconds,
                    construction_plus_self_check_seconds: both,
                },
            ))
        };
        // Serial matches ordinary caller-thread proof construction; parallel
        // adds one bounded global-pool join. Internal kernels in both modes
        // share the SAME four-worker pool. No per-packet pool or shared RNG.
        // Parallel join waits for both branches, including when one panics.
        let (first, second) = run_pair(mode, work);
        let construction_makespan_seconds = makespan.elapsed().as_secs_f64();
        let [(first, first_timing), (second, second_timing)] = [first?, second?];
        let after = self.counts()?;
        if before.len() != after.len() {
            return Err(Error::Budget);
        }
        for (old, new) in before.iter().zip(&after) {
            let extra = usize::from(targets.contains(&old.root));
            if old.root != new.root
                || old.planned != new.planned
                || old.used.checked_add(extra) != Some(new.used)
                || new.used > new.planned
            {
                return Err(Error::Budget);
            }
        }
        self.check_counts()?;
        let mut packets = Vec::with_capacity(2);
        for ((index, live), timing) in indices
            .into_iter()
            .zip([first, second])
            .zip([first_timing, second_timing])
        {
            let serialization = Instant::now();
            let bytes = self
                .options
                .encode_argument(&live.proof)
                .map_err(|_| Error::Size)?;
            let serialization_seconds = serialization.elapsed().as_secs_f64();
            if bytes.len() > argument::MAX_PROOF_BYTES {
                return Err(Error::Size);
            }
            packets.push(Encoded {
                bytes,
                kind: Kind::Arithmetic,
                index,
                root_counts: after.clone(),
                timings: Timings {
                    compilation_seconds: 0.0,
                    proving_with_self_checks_seconds: timing.construction_plus_self_check_seconds,
                    serialization_seconds,
                    total_seconds: timing.construction_plus_self_check_seconds
                        + serialization_seconds,
                },
            });
        }
        Ok(ArithmeticPair {
            packets: packets.try_into().map_err(|_| Error::Shape)?,
            construction: [first_timing, second_timing],
            compilation_seconds,
            construction_makespan_seconds,
            source_counts_before: before,
            source_counts_after: after,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pair_preflight_requires_distinct_adjacent_in_bounds_parts() {
        assert!(valid_pair([0, 1], 2));
        assert!(!valid_pair([0, 0], 2));
        assert!(!valid_pair([1, 0], 2));
        assert!(!valid_pair([0, 2], 3));
        assert!(!valid_pair([0, 1], 1));
        assert!(!valid_pair([usize::MAX, 0], usize::MAX));
    }
    #[test]
    fn real_retained_cpu_state_is_send_and_sync() {
        fn check<T: Send + Sync>() {}
        check::<FreshCommitment>();
        check::<PreparedPackage>();
    }
    #[test]
    fn scheduled_pair_cannot_skip_inputs_joins_parts_or_final_tail() {
        let events = [
            Event::Input(0),
            Event::WordJoin(0),
            Event::Arithmetic(0),
            Event::Arithmetic(1),
            Event::Arithmetic(2),
        ];
        assert_eq!(scheduled_pair(&events, 0), Err(Error::Order));
        assert_eq!(scheduled_pair(&events, 1), Err(Error::Order));
        assert_eq!(scheduled_pair(&events, 2), Ok([0, 1]));
        assert_eq!(scheduled_pair(&events, 4), Err(Error::Order));
        assert_eq!(scheduled_pair(&events, usize::MAX), Err(Error::Order));
        assert_eq!(
            scheduled_pair(&[Event::Arithmetic(0), Event::Arithmetic(2)], 0),
            Err(Error::Order)
        );
    }
    #[test]
    fn concurrent_native_reservations_share_the_original_atomic_cap() {
        use crate::goldilocks::Goldilocks as B;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let state = FreshCommitment::commit(&[B::from(7u64)]).unwrap();
        let (state, _) = state.into_native_parts().unwrap();
        let successes = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..12 {
                let state = &state;
                let successes = &successes;
                scope.spawn(move || {
                    for _ in 0..12 {
                        if state.charge_native_adamw_open() {
                            successes.fetch_add(1, Ordering::SeqCst);
                        }
                    }
                });
            }
        });
        let cap = zkml_reduction::adamw_native_private_pcs::MAX_NATIVE_OPENINGS;
        assert_eq!(successes.load(Ordering::SeqCst), cap);
        assert_eq!(state.private_linear_open_count(), cap);
        assert!(!state.charge_native_adamw_open());
        assert_eq!(state.private_linear_open_count(), cap);
    }
    #[test]
    fn failed_or_panicked_pair_never_restores_attempt_or_other_branch_work() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let mut poisoned = false;
        let visits = AtomicUsize::new(0);
        begin_attempt(&mut poisoned).unwrap();
        let (first, second) = run_pair(PairMode::Parallel, |slot| {
            visits.fetch_add(1, Ordering::SeqCst);
            if slot == 0 {
                Err(Error::Proving)
            } else {
                Ok(())
            }
        });
        assert_eq!(first, Err(Error::Proving));
        assert_eq!(second, Ok(()));
        assert_eq!(visits.load(Ordering::SeqCst), 2);
        assert_eq!(begin_attempt(&mut poisoned), Err(Error::Poisoned));
        let mut poisoned = false;
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            begin_attempt(&mut poisoned).unwrap();
            run_pair(PairMode::Parallel, |slot| -> Result<(), Error> {
                visits.fetch_add(1, Ordering::SeqCst);
                if slot == 0 {
                    panic!("injected pair worker panic");
                }
                Ok(())
            });
        }));
        assert!(panic.is_err());
        assert_eq!(visits.load(Ordering::SeqCst), 4);
        assert_eq!(begin_attempt(&mut poisoned), Err(Error::Poisoned));
    }
}
