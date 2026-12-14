//! Optional own-process memory observations for explicitly measured CPU jobs.
//!
//! This module does not alter proof inputs, challenges or verification policy.
//! Phase peaks are observed RSS samples, not exact allocation counts or kernel
//! high-water marks. The kernel's resident-size maximum is recorded separately
//! as a process-lifetime quantity; it is never subtracted into phase peaks.
use serde_json::{json, Value};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Condvar, Mutex, MutexGuard,
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const SAMPLE_INTERVAL: Duration = Duration::from_millis(10);
const MACH_TASK_BASIC_INFO: u32 = 20;
const MACH_TASK_BASIC_INFO_COUNT: u32 = 12;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MachTimeValue {
    seconds: i32,
    microseconds: i32,
}

// Darwin's 64-bit mach_task_basic_info_data_t: twelve natural_t words.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MachTaskBasicInfo {
    virtual_size: u64,
    resident_size: u64,
    resident_size_max: u64,
    user_time: MachTimeValue,
    system_time: MachTimeValue,
    policy: i32,
    suspend_count: i32,
}

#[derive(Clone, Copy)]
struct Memory {
    rss: u64,
    lifetime_peak_rss: u64,
}

#[cfg(target_os = "macos")]
fn own_memory() -> Result<Memory, String> {
    unsafe extern "C" {
        static mach_task_self_: u32;
        fn task_info(task: u32, flavor: u32, info: *mut i32, count: *mut u32) -> i32;
    }
    if std::mem::size_of::<MachTaskBasicInfo>() != 48 {
        return Err("unexpected MACH_TASK_BASIC_INFO ABI size".into());
    }
    let mut info = MachTaskBasicInfo::default();
    let mut count = MACH_TASK_BASIC_INFO_COUNT;
    // SAFETY: task_info receives a correctly sized/aligned, writable Darwin
    // structure and its twelve-word capacity. mach_task_self_ is the current
    // task port maintained by libSystem; no other process is queried.
    let status = unsafe {
        task_info(
            mach_task_self_,
            MACH_TASK_BASIC_INFO,
            (&mut info as *mut MachTaskBasicInfo).cast::<i32>(),
            &mut count,
        )
    };
    if status != 0 || count != MACH_TASK_BASIC_INFO_COUNT {
        return Err(format!(
            "task_info(MACH_TASK_BASIC_INFO) failed: status={status}, count={count}"
        ));
    }
    Ok(Memory {
        rss: info.resident_size,
        lifetime_peak_rss: info.resident_size_max,
    })
}

#[cfg(not(target_os = "macos"))]
fn own_memory() -> Result<Memory, String> {
    Err("own-process PhaseSampler is supported only on macOS".into())
}

struct ActivePhase {
    name: String,
    started: Instant,
    entry_rss: Option<u64>,
    sampled_peak_rss: Option<u64>,
    samples: u64,
    sampling_errors: u64,
}

struct CompletedPhase {
    phase: ActivePhase,
    ended: Instant,
    exit_rss: Option<u64>,
}

struct State {
    started: Instant,
    ended: Option<Instant>,
    entry: Memory,
    end: Option<Memory>,
    sampled_peak_rss: u64,
    observations: u64,
    sampling_errors: u64,
    last_sampling_error: Option<String>,
    current: Option<ActivePhase>,
    phases: Vec<CompletedPhase>,
}

impl State {
    fn new(started: Instant, entry: Memory) -> Self {
        Self {
            started,
            ended: None,
            entry,
            end: None,
            sampled_peak_rss: entry.rss,
            observations: 1,
            sampling_errors: 0,
            last_sampling_error: None,
            current: None,
            phases: Vec::new(),
        }
    }

    fn observe(&mut self, result: &Result<Memory, String>) {
        match result {
            Ok(memory) => {
                self.observations += 1;
                self.sampled_peak_rss = self.sampled_peak_rss.max(memory.rss);
                if let Some(phase) = &mut self.current {
                    phase.samples += 1;
                    phase.sampled_peak_rss =
                        Some(phase.sampled_peak_rss.unwrap_or(0).max(memory.rss));
                }
            }
            Err(error) => {
                self.sampling_errors += 1;
                self.last_sampling_error = Some(error.clone());
                if let Some(phase) = &mut self.current {
                    phase.sampling_errors += 1;
                }
            }
        }
    }

    fn close(&mut self, result: &Result<Memory, String>, at: Instant) {
        if let Some(phase) = self.current.take() {
            self.phases.push(CompletedPhase {
                phase,
                ended: at,
                exit_rss: result.as_ref().ok().map(|m| m.rss),
            });
        }
    }

    fn begin(&mut self, name: &str, result: Result<Memory, String>, at: Instant) {
        // One transition observation is both the old exit and the new entry.
        // Count it globally once, but include it in each adjacent phase.
        self.observe(&result);
        self.close(&result, at);
        let rss = result.as_ref().ok().map(|m| m.rss);
        self.current = Some(ActivePhase {
            name: name.to_owned(),
            started: at,
            entry_rss: rss,
            sampled_peak_rss: rss,
            samples: u64::from(rss.is_some()),
            sampling_errors: u64::from(result.is_err()),
        });
    }

    fn finish(&mut self, result: Result<Memory, String>, at: Instant) {
        self.observe(&result);
        self.close(&result, at);
        self.ended = Some(at);
        self.end = result.ok();
    }

    fn report(&self, thread_join_error: Option<String>) -> Value {
        let end = self.ended.unwrap_or(self.started);
        let phases = self
            .phases
            .iter()
            .map(|record| {
                let phase = &record.phase;
                json!({
                    "name":phase.name,
                    "start_seconds_since_sampler_start":phase.started.duration_since(self.started).as_secs_f64(),
                    "end_seconds_since_sampler_start":record.ended.duration_since(self.started).as_secs_f64(),
                    "duration_seconds":record.ended.duration_since(phase.started).as_secs_f64(),
                    "rss_entry_bytes":phase.entry_rss,
                    "rss_exit_bytes":record.exit_rss,
                    "sampled_peak_rss_bytes":phase.sampled_peak_rss,
                    "rss_sample_count_including_boundary_samples":phase.samples,
                    "rss_sampling_errors":phase.sampling_errors,
                })
            })
            .collect::<Vec<_>>();
        json!({
            "schema":"own-process-phase-rss-v1",
            "platform":"macos",
            "source":"task_info(mach_task_self_, MACH_TASK_BASIC_INFO=20), 48-byte structure, count=12",
            "units":"bytes",
            "sampling_interval_milliseconds":SAMPLE_INTERVAL.as_millis() as u64,
            "measurement_duration_seconds":end.duration_since(self.started).as_secs_f64(),
            "rss_at_sampler_entry_bytes":self.entry.rss,
            "rss_at_measurement_end_bytes":self.end.map(|m|m.rss),
            "sampled_peak_rss_bytes":self.sampled_peak_rss,
            "process_lifetime_peak_rss_at_sampler_entry_bytes":self.entry.lifetime_peak_rss,
            "process_lifetime_peak_rss_at_measurement_end_bytes":self.end.map(|m|m.lifetime_peak_rss),
            "process_lifetime_peak_source":"MACH_TASK_BASIC_INFO.resident_size_max; NOT a phase-specific maximum",
            "rss_observation_count_including_boundaries":self.observations,
            "rss_sampling_errors":self.sampling_errors,
            "last_sampling_error":self.last_sampling_error,
            "observer_thread_joined":thread_join_error.is_none(),
            "observer_thread_join_error":thread_join_error,
            "phases":phases,
            "limitations":[
                "Sampled maxima are lower bounds on actual transient RSS peaks; the nominal 10 ms cadence is subject to scheduling and kernel-call delays.",
                "Phase entry/exit observations belong to both adjacent phases, so phase sample counts are not additive.",
                "RSS includes this observer thread, its small metadata allocations, allocator retention and all live process data; it is not allocated-byte accounting.",
                "The sampler uses one thread, a mutex and short task_info calls; its uncalibrated timing/memory overhead is included in the measured process.",
                "Process-lifetime high-water values include work before sampler construction and cannot be reset or subtracted to obtain phase peaks.",
                "Observations before the first begin() are included globally but are not assigned to a named phase.",
                "Measurement ends at finish()'s final observation; observer-thread teardown and JSON report construction occur afterwards.",
                "Only the current process is sampled; child processes and OS filesystem cache are outside this measurement."
            ]
        })
    }
}

struct Shared {
    state: Mutex<State>,
    wake: Condvar,
    stop: AtomicBool,
}

fn lock_state(shared: &Shared) -> MutexGuard<'_, State> {
    shared
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// A best-effort sampled RSS observer. Normal verifier operation need not
/// construct it. Drop always stops and joins its sampling thread.
pub struct PhaseSampler {
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
}

impl PhaseSampler {
    pub fn new() -> Result<Self, String> {
        let entry = own_memory()?;
        let shared = Arc::new(Shared {
            state: Mutex::new(State::new(Instant::now(), entry)),
            wake: Condvar::new(),
            stop: AtomicBool::new(false),
        });
        let observed = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("own-process-rss".into())
            .spawn(move || {
                let mut state = lock_state(&observed);
                loop {
                    if observed.stop.load(Ordering::Acquire) {
                        break;
                    }
                    let (next, _) = observed
                        .wake
                        .wait_timeout(state, SAMPLE_INTERVAL)
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    state = next;
                    if observed.stop.load(Ordering::Acquire) {
                        break;
                    }
                    // Capture while holding the transition lock, so a sample
                    // cannot migrate into a phase that began after its read.
                    state.observe(&own_memory());
                }
            })
            .map_err(|error| format!("cannot start own-process RSS sampler: {error}"))?;
        Ok(Self {
            shared,
            worker: Some(worker),
        })
    }

    /// Close the preceding phase and begin the named phase using one boundary
    /// observation. Sampling errors are recorded in the final report.
    pub fn begin(&self, name: &str) {
        let mut state = lock_state(&self.shared);
        let memory = own_memory();
        state.begin(name, memory, Instant::now());
    }

    fn stop_and_join(&mut self) -> Result<(), String> {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.wake.notify_all();
        if let Some(worker) = self.worker.take() {
            worker
                .join()
                .map_err(|_| "own-process RSS sampling thread panicked".to_owned())?;
        }
        Ok(())
    }

    /// Explicitly close the final phase and return observations. No last phase
    /// is silently omitted. Errors remain visible rather than becoming zeroes.
    pub fn finish(mut self) -> Value {
        self.shared.stop.store(true, Ordering::Release);
        {
            let mut state = lock_state(&self.shared);
            let memory = own_memory();
            state.finish(memory, Instant::now());
        }
        let thread_join_error = self.stop_and_join().err();
        let report = lock_state(&self.shared).report(thread_join_error);
        report
    }
}

impl Drop for PhaseSampler {
    fn drop(&mut self) {
        let _ = self.stop_and_join();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn darwin_task_basic_info_has_the_confirmed_twelve_word_abi() {
        assert_eq!(MACH_TASK_BASIC_INFO, 20);
        assert_eq!(MACH_TASK_BASIC_INFO_COUNT, 12);
        assert_eq!(std::mem::size_of::<MachTaskBasicInfo>(), 48);
        assert_eq!(std::mem::align_of::<MachTaskBasicInfo>(), 8);
        assert_eq!(std::mem::offset_of!(MachTaskBasicInfo, resident_size), 8);
        assert_eq!(
            std::mem::offset_of!(MachTaskBasicInfo, resident_size_max),
            16
        );
        assert_eq!(std::mem::offset_of!(MachTaskBasicInfo, user_time), 24);
        assert_eq!(std::mem::offset_of!(MachTaskBasicInfo, system_time), 32);
        assert_eq!(std::mem::offset_of!(MachTaskBasicInfo, policy), 40);
        assert_eq!(std::mem::offset_of!(MachTaskBasicInfo, suspend_count), 44);
    }

    #[test]
    fn phase_handoff_closes_both_phases_and_separates_lifetime_peak() {
        let start = Instant::now();
        let memory = |rss| Memory {
            rss,
            lifetime_peak_rss: 999,
        };
        let mut state = State::new(start, memory(10));
        state.begin("construction", Ok(memory(20)), start);
        state.observe(&Ok(memory(40)));
        state.begin(
            "serialization",
            Ok(memory(30)),
            start + Duration::from_millis(20),
        );
        state.observe(&Ok(memory(50)));
        state.finish(Ok(memory(25)), start + Duration::from_millis(30));
        let report = state.report(None);
        assert_eq!(report["phases"].as_array().unwrap().len(), 2);
        assert_eq!(report["phases"][0]["name"], "construction");
        assert_eq!(report["phases"][0]["rss_exit_bytes"], 30);
        assert_eq!(report["phases"][0]["sampled_peak_rss_bytes"], 40);
        assert_eq!(report["phases"][1]["rss_entry_bytes"], 30);
        assert_eq!(report["phases"][1]["rss_exit_bytes"], 25);
        assert_eq!(report["phases"][1]["sampled_peak_rss_bytes"], 50);
        assert_eq!(report["sampled_peak_rss_bytes"], 50);
        assert_eq!(
            report["process_lifetime_peak_rss_at_measurement_end_bytes"],
            999
        );
        assert!(state.current.is_none());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_runtime_sampler_reads_own_task_and_joins_worker() {
        let sampler = PhaseSampler::new().expect("actual macOS task_info must succeed");
        sampler.begin("runtime-smoke");
        thread::sleep(Duration::from_millis(30));
        let report = sampler.finish();
        assert_eq!(report["observer_thread_joined"], true);
        assert_eq!(report["rss_sampling_errors"], 0);
        assert!(report["rss_at_sampler_entry_bytes"].as_u64().unwrap() > 0);
        assert!(report["rss_at_measurement_end_bytes"].as_u64().unwrap() > 0);
        assert!(
            report["rss_observation_count_including_boundaries"]
                .as_u64()
                .unwrap()
                > 3,
            "a real background observation must occur beyond entry/begin/finish"
        );
        let phases = report["phases"].as_array().unwrap();
        assert_eq!(phases.len(), 1);
        assert_eq!(phases[0]["name"], "runtime-smoke");
        assert!(phases[0]["rss_entry_bytes"].as_u64().unwrap() > 0);
        assert!(phases[0]["rss_exit_bytes"].as_u64().unwrap() > 0);
        assert!(phases[0]["sampled_peak_rss_bytes"].as_u64().unwrap() > 0);
        assert!(
            phases[0]["rss_sample_count_including_boundary_samples"]
                .as_u64()
                .unwrap()
                > 2,
            "the phase must contain a periodic sample, not only its two boundaries"
        );
    }
}
