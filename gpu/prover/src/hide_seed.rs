//! **THE REGISTERED HIDING COMMITMENT'S TWO HALVES** — a DERIVABLE pad and a
//! PERSISTED opening counter. Step 3 of `docs/findings/model-pin-under-hiding.md`
//! §E (Route 2).
//!
//! # The problem this closes
//!
//! `hash_pcs::fresh_pad` draws the hiding pad from OS entropy on every commit, so
//! the same tensor gets a different root in every process. That is exactly right
//! for the `k = 1` route (`zkml_reduction::hash_pcs::pad_len`, "fresh randomness
//! per commitment, unbounded proofs") and it is what makes
//! [`zkml_verifier::expectation::ModelExpectation`] unable to pin a closed-weights
//! run: an expectation pins by RE-DERIVING a root and recognising it, and fresh
//! entropy cannot be recognised.
//!
//! Route 2 takes the OTHER branch of `pad_len`'s own dichotomy — `pad >= k·T`
//! against a FIXED commitment, which is bounded by `K_MAX_OPENINGS` and needs
//! "its own accounting, a counter that must be persisted, and a re-commit
//! schedule". This module is that accounting.
//!
//! # `ZKML_HIDE_SEEDS` — one master seed, per-tensor pads derived from it
//!
//! The flag names a FILE. Its bytes are hashed to a 32-byte master seed `K`
//! (any content works — raw bytes, hex, a passphrase), and the pad of a
//! commitment is drawn from ChaCha seeded with
//!
//! ```text
//!     seed = SHA256( K || "zkml-hide-pad-v1" || m_rows || pad || digest(msg) )
//! ```
//!
//! so **the same tensor under the same seed file gets the same pad, hence the
//! same root, in every process** — which is what a registration can publish and
//! a proof can reuse.
//!
//! ## …AND ONLY FOR THE TENSORS A REGISTRATION NAMES ([`registered_scope`])
//!
//! Determinism is the feature for a REGISTERED weight and the bug for anything
//! per-run. `seeded_pad`'s arguments are `(m_rows, pad, msg)` and nothing in
//! them tells the two classes apart, so for one revision every commitment took
//! the derived pad — including `x0`, the row scales and the embed-gather
//! multiplicity column. `SoundInferenceStatement::x0_root` is a PLAINTEXT field,
//! so under the configuration this route exists for (`private-prompt`, i.e.
//! `ZKML_HIDE=weights,x0`, plus `ZKML_HIDE_SEEDS`) it became a deterministic
//! fingerprint of the PROMPT: equal roots across two `.zkp`s meant equal
//! prompts, and anyone who could get the prover to commit a candidate prompt
//! confirmed a guess exactly — the dictionary oracle
//! [`zkml_verifier::expectation::ModelExpectation::check`] refuses in its own
//! words. The leak is not recomputation (the pad is keyed, so an observer
//! cannot recompute it); it is EQUALITY, and equality survives the key.
//!
//! So the derived pad is **OPT-IN**: [`seeded_pad`] returns `None` unless the
//! calling thread — or any thread, the scope is process-global because the
//! batched commit is a rayon `par_iter` a thread-local would not reach — is
//! inside a [`registered_scope`]. It is entered at the five places that commit
//! the tensors a `ModelRegistration` publishes: `resident::model::sound`'s
//! `commit_w` / `commit_heads` / `commit_w_batch`, and `zkml_expect_from_model`'s
//! `root` (hence `fused_root`) and its `--rotate` loop. Everything else —
//! `x0`, the row scales, the multiplicity column, every activation — draws
//! `hash_pcs::fresh_pad` exactly as before.
//!
//! ## Why the MESSAGE and not a tensor index
//!
//! The obvious alternative — a per-tensor seed keyed by "which weight is this" —
//! needs a tensor identity threaded through `commit` / `commit_many` /
//! `commit_gpu` / `commit_many_gpu` and every weight call site above them, and
//! then needs that identity to be stable under `rayon`'s scheduling (the batched
//! commit is a `par_iter`, so a counter would be nondeterministic). Keying by the
//! message needs no plumbing at all, is order-free by construction, and gives
//! distinct pads to distinct tensors for free. `K` is secret, so this is a PRF of
//! the message and not "a hash of the weights" — the trap `fresh_pad`'s doc names
//! is a pad an OBSERVER can recompute, which a keyed one is not.
//!
//! The digest costs one parallel SHA-256 pass over the committed message
//! (`msg_digest`), against a commit that RS-encodes it, transposes it and hashes
//! `n_enc` columns of it.
//!
//! ## What it does NOT change
//!
//! Nothing at all when the flag is unset: [`seeded_pad`] returns `None` and
//! `fresh_pad` runs as before. No verifier reads this flag — a seeded pad and an
//! OS pad are the same object of the same width on the wire, so no `.zkp` byte,
//! no transcript and no golden moves.
//!
//! # The persisted counter
//!
//! `LigeroProverState::charge_open` enforces `k <= K_MAX_OPENINGS` IN PROCESS,
//! which is the whole budget when every process draws a fresh commitment. A
//! REGISTERED commitment is reused across processes, so its budget has to be too:
//! [`charge_persisted_open`] keys a counter by the commitment's own ROOT and
//! refuses the `K+1`-th opening however many processes it is spread over.
//!
//! One file per root under **`ZKML_HIDE_LEDGER`, an absolute directory the owner
//! NAMES** (class `S`, FLAGS.md). Not a function of where the secret sits, and
//! that is the whole point: the pad is keyed by the seed's CONTENT, so two
//! copies of one seed produce the same roots — and while the ledger was
//! `parent(seedfile)/.zkml-opens` those two copies kept two independent
//! counters. `cp /secret/seed /tmp/seed` doubled the lifetime budget of every
//! registered root, `n` copies multiplied it by `n`, and past `K_MAX_OPENINGS`
//! the queried-column accumulation resumes — the model-extraction channel the
//! counter exists to close. Unset is a REFUSAL and not a default
//! ([`charge_persisted_open`]), for `master_seed`'s reason: a prover that
//! charged nowhere would believe it had a budget it was not keeping. The
//! increment is a
//! **one-byte `O_APPEND` write**: the count is the file's length. POSIX makes an
//! append atomic against concurrent appenders, so two provers sharing a
//! registration cannot both read "5" and both write "6". No lock file, no
//! parsing, and a partially-written counter is not representable.
//!
//! `ZKML_BATCH > 1` needs no rule of its own and gets none: a batch shares ONE
//! weight commitment across its `B` sequences and opens it once per sequence
//! (`resident::model::sound::prove_model_sound_batch`), so `B` openings charge `B`
//! bytes, and `B > K` is refused by the same assertion that refuses the 7th proof
//! ([`tests::the_persisted_counter_refuses_the_k_plus_first_opening`] is the same
//! arithmetic: one byte per `open*` call, whatever spent it).

use ark_ff::{BigInteger, PrimeField};

/// The master seed, `SHA256` of the `ZKML_HIDE_SEEDS` file's bytes. `None` when
/// the flag is unset/empty/`0` — the OS-entropy route.
///
/// An unreadable path PANICS rather than falling back: a prover that asked for a
/// registered commitment and silently got a fresh one would publish a proof no
/// registration can pin, which is the failure this whole route exists to remove.
pub fn master_seed() -> Option<[u8; 32]> {
    use sha2::{Digest, Sha256};
    let v = seeds_path()?;
    let bytes = std::fs::read(&v).unwrap_or_else(|e| {
        panic!(
            "ZKML_HIDE_SEEDS={v:?}: cannot read the seed file ({e}). It is the secret the \
             registered hiding commitments are derived from; without it every root is fresh \
             OS entropy and no registration can pin this run. Create it (32 random bytes is \
             the intended content) or unset the flag."
        )
    });
    Some(Sha256::digest(&bytes).into())
}

/// SHA-256 over the canonical little-endian encoding of the message, in parallel
/// over fixed-size chunks: `H(n_chunks || H(c_0) || H(c_1) || …)`.
///
/// Two-level rather than one streaming hash so the pass is parallel at the widths
/// that matter (the unembedding is 2^28 elements). The chunk size is a constant
/// of this function, so the digest is a pure function of the message.
pub fn msg_digest<F: PrimeField>(msg: &[F]) -> [u8; 32] {
    use rayon::prelude::*;
    use sha2::{Digest, Sha256};
    const CHUNK: usize = 1 << 16;
    let parts: Vec<[u8; 32]> = msg
        .par_chunks(CHUNK)
        .map(|c| {
            let mut h = Sha256::new();
            for x in c {
                h.update(x.into_bigint().to_bytes_le());
            }
            h.finalize().into()
        })
        .collect();
    let mut h = Sha256::new();
    h.update((parts.len() as u64).to_le_bytes());
    for p in &parts {
        h.update(p);
    }
    h.finalize().into()
}

/// The hiding pad DERIVED from the seed file, or `None` — which is the
/// OS-entropy route (`hash_pcs::fresh_pad`) — whenever EITHER there is no seed
/// file OR this is not a [`registered_scope`].
///
/// **Both conditions, and the second one is the class check.** A derived pad
/// makes a root reproducible, which is what a registration publishes and what a
/// prompt must never be; `(m_rows, pad, msg)` cannot tell a registered weight
/// from a per-run activation, so the CALLER says, by entering the scope. See the
/// module doc.
///
/// Same shape and same width as `hash_pcs::fresh_pad` — only the entropy source
/// differs, so the caller is one `unwrap_or_else` away from the old behaviour.
pub fn seeded_pad<F: PrimeField>(m_rows: usize, pad: usize, msg: &[F]) -> Option<Vec<F>> {
    crate::gpu1to1::trace::count_draw(crate::gpu1to1::trace::Draw::SeededPad);
    use ark_std::rand::SeedableRng;
    use sha2::{Digest, Sha256};
    if !in_registered_scope() {
        return None;
    }
    if pad == 0 {
        return Some(Vec::new());
    }
    let master = master_seed()?;
    let mut h = Sha256::new();
    h.update(master);
    h.update(b"zkml-hide-pad-v1");
    h.update((m_rows as u64).to_le_bytes());
    h.update((pad as u64).to_le_bytes());
    h.update(msg_digest(msg));
    let seed: [u8; 32] = h.finalize().into();
    let mut rng = ark_std::rand::rngs::StdRng::from_seed(seed);
    Some((0..m_rows * pad).map(|_| F::rand(&mut rng)).collect())
}

/// `ZKML_HIDE_SEEDS`, or the test-only thread-local standing in for it. Unset,
/// empty and `0` are all OFF, matching `zkml_reduction::runtime::flag`.
///
/// The thread-local exists because edition 2024 makes `env::set_var` unsafe and
/// the suite is multithreaded — the same construction as
/// `stark::requant_ext::cap_trace_on`.
fn seeds_path() -> Option<std::ffi::OsString> {
    let p = seeds_path_raw();
    if p.is_some() {
        // ZKML_HIDE_SEEDS (or the process override) read at statement version 4 under private weights: refused by name.
        zkml_reduction::skel::refuse_legacy_seed("ZKML_HIDE_SEEDS");
    }
    p
}

fn seeds_path_raw() -> Option<std::ffi::OsString> {
    #[cfg(test)]
    if let Some(p) = tests::forced_seeds_path() {
        return Some(p);
    }
    if let Some(p) = OVERRIDE.read().unwrap_or_else(|e| e.into_inner()).clone() {
        return Some(p);
    }
    let v = std::env::var_os("ZKML_HIDE_SEEDS")?;
    if v.is_empty() || v == "0" {
        None
    } else {
        Some(v)
    }
}

/// **THE PROCESS-WIDE OVERRIDE**, for the one job that needs TWO seeds: a
/// ROTATION commits each tensor under the OLD seed and under the NEW one and
/// links the two (`zkml_expect_from_model --rotate`).
///
/// A global and not a thread-local, because the batched commit runs inside a
/// `rayon` `par_iter` and a thread-local would not reach it — which would leave
/// half the tensors padded from the environment and half from the override, i.e.
/// roots that are neither. A `RwLock` and not `env::set_var`, because edition
/// 2024 makes that unsafe for exactly this reason: other threads are reading.
static OVERRIDE: std::sync::RwLock<Option<std::ffi::OsString>> = std::sync::RwLock::new(None);

/// **THE REGISTERED SCOPE.** While one of these guards is alive, [`seeded_pad`]
/// may derive a pad from the seed file; outside every guard it returns `None`
/// and the commitment takes fresh OS entropy.
///
/// A process-global DEPTH and not a thread-local, for `OVERRIDE`'s reason and
/// then some: `MultilinearPcsProve::commit_many` — the path every batched weight
/// takes — fans out over a rayon `par_iter`, and a thread-local set by the
/// caller does not reach the workers. A worker that missed the scope would draw
/// a fresh pad for a tensor the registration publishes, i.e. a root no proof can
/// ever reproduce, silently. A depth rather than a bool so nesting (a registrar
/// that commits inside a commit) cannot disarm an outer scope on the inner
/// scope's exit.
///
/// **What it is NOT: a permission.** The scope does not decide whether a
/// commitment hides — `pad_len(.., hide)` does, from `HidingPolicy` — only where
/// the pad's entropy comes from when it does.
static REGISTERED_DEPTH: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// The RAII half of [`registered_scope`]. Dropping it leaves the scope, so an
/// early return or a panic inside a commit cannot leave the process arming
/// derived pads for every later activation.
pub struct RegisteredScope(());

impl Drop for RegisteredScope {
    fn drop(&mut self) {
        REGISTERED_DEPTH.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Enter the registered scope for as long as the returned guard lives. Call it
/// ONLY where the tensor being committed is one a `ModelRegistration` publishes.
pub fn registered_scope() -> RegisteredScope {
    REGISTERED_DEPTH.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    RegisteredScope(())
}

/// Is a derived pad allowed right now? The test hook is a thread-local for the
/// same reason [`seeds_path`]'s is — the suite is multithreaded, and a gate that
/// read the process-global would see another gate's registrar.
fn in_registered_scope() -> bool {
    #[cfg(test)]
    if let Some(v) = tests::forced_scope() {
        return v;
    }
    REGISTERED_DEPTH.load(std::sync::atomic::Ordering::SeqCst) > 0
}

/// Point this PROCESS at `p` (or back at `ZKML_HIDE_SEEDS`, with `None`).
///
/// Nothing on a proving path calls it: a prover has one seed and reads it from
/// its environment. The rotation tool is the caller, and it switches seeds
/// between whole tensors, never inside one commit.
pub fn set_seeds_path(p: Option<std::path::PathBuf>) {
    *OVERRIDE.write().unwrap_or_else(|e| e.into_inner()) = p.map(|p| p.into_os_string());
}

/// **`ZKML_HIDE_LEDGER`** — the counter directory, NAMED by the owner. `None`
/// when unset/empty/`0`, which [`charge_persisted_open`] turns into a refusal.
///
/// **It is an input and not a derivation, and that is the whole fix.** Two
/// earlier answers are both wrong and for the same reason — neither is the
/// OWNER's identity:
///
/// * `parent(ZKML_HIDE_SEEDS)/.zkml-opens` (what this was) keys the budget by
///   where the SECRET happens to sit while the pad is keyed by its CONTENT, so
///   two copies of one seed give identical roots and independent counters;
/// * `<hash of the seed's content>` keys it by a value a ROTATION is defined to
///   change, so the ledger starts empty at exactly the moment the old
///   commitment still has openings to account for.
///
/// So the location is typed by the operator, once, and the two copies of a seed
/// on two prover hosts are asked to point at ONE directory (a shared mount; a
/// fleet wants shared state, and a POSIX append is the single-host case of it).
/// An operator who wants two budgets must now say so twice — explicitly, in the
/// place the FLAGS.md row explains — instead of getting it from `cp`.
///
/// **ABSOLUTE ONLY.** A relative path is `cwd`-dependent, which is the same
/// defect in a second costume: two processes started in two directories would
/// keep two ledgers while believing they shared one.
fn opens_dir() -> Option<std::path::PathBuf> {
    let v = ledger_var()?;
    if v.is_empty() || v == "0" {
        return None;
    }
    let p = std::path::PathBuf::from(&v);
    assert!(
        p.is_absolute(),
        "{LEDGER_VAR}={p:?} must be an ABSOLUTE path. The lifetime opening ledger is shared \
         state — two prover processes holding the same registered commitment must count into \
         the same directory — and a relative path is resolved against each process's working \
         directory, so it is the copied-seed defect again with a different spelling."
    );
    Some(p)
}

/// Is a lifetime ledger configured? For callers that must refuse UP FRONT
/// rather than discover it on the first opening — `zkml_expect_from_model
/// --rotate` spends two openings per tensor and writes link files as it goes.
pub fn ledger_configured() -> bool {
    opens_dir().is_some()
}

/// The flag naming the ledger directory. Class `S`: it changes what the prover
/// REFUSES to do, so a reader that silently treated an unset value as "off"
/// would be turning the lifetime cap off.
pub const LEDGER_VAR: &str = "ZKML_HIDE_LEDGER";

/// `ZKML_HIDE_LEDGER`, or the test-only thread-local standing in for it — and
/// the two go through the SAME screen in [`opens_dir`], so a gate can exercise
/// the absolute-path refusal.
fn ledger_var() -> Option<std::ffi::OsString> {
    #[cfg(test)]
    if let Some(p) = tests::forced_ledger() {
        return Some(p.into_os_string());
    }
    std::env::var_os(LEDGER_VAR)
}

/// **THE LIFETIME OPENING BUDGET OF A REGISTERED ROOT, ACROSS PROCESSES.**
///
/// Appends one byte to `$ZKML_HIDE_LEDGER/<root hex>` and PANICS if the file is
/// then longer than `K_MAX_OPENINGS`.
///
/// **Called for REGISTERED commitments only** — `LigeroProverState::charge_open`
/// asks the commitment, which recorded at commit time whether its pad was
/// derived. A per-run commitment draws fresh entropy per commit, so its budget
/// is the in-process one `charge_open` already enforces; charging it here would
/// also key a disk file by `x0_root`, turning the ledger into a PROMPT
/// INVENTORY and panicking the prover on the 7th proof of one prompt.
///
/// **FAILS CLOSED when no ledger is configured.** Charging nowhere is not a
/// weaker budget, it is no budget: the whole point of the counter is that it
/// survives the process. Same shape as [`master_seed`]'s refusal to fall back to
/// OS entropy, and for the same reason — a prover that silently keeps no ledger
/// believes it is enforcing a cap it is not.
///
/// A panic and not a `Result` for `charge_open`'s reason: no attacker input
/// reaches it, and a caller that could swallow the error would be swallowing the
/// disclosure of the weights it was asked to hide.
pub fn charge_persisted_open(root: &[u8; 32]) {
    use std::io::Write;
    let Some(dir) = opens_dir() else {
        panic!(
            "A REGISTERED HIDING COMMITMENT WAS OPENED WITH NO {LEDGER_VAR} SET. A registered \
             root is REUSED by every proof, so its opening budget is a LIFETIME one that no \
             single process can see: it is counted on disk, one byte per opening, keyed by the \
             root. Past `K_MAX_OPENINGS` openings of one hiding commitment the queried-column \
             accumulation resumes and the committed tensor falls to an observer collecting \
             HONEST proofs, which is the disclosure this counter exists to prevent. Set \
             {LEDGER_VAR}=<absolute directory> — the SAME directory on every host that holds a \
             copy of this seed — or do not commit with ZKML_HIDE_SEEDS."
        )
    };
    std::fs::create_dir_all(&dir).expect("the ZKML_HIDE_SEEDS opening-counter directory");
    let hex: String = root.iter().map(|b| format!("{b:02x}")).collect();
    let path = dir.join(&hex);
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .expect("the opening counter of a registered root");
    f.write_all(b".").expect("charge one opening");
    let n = f.metadata().expect("counter length").len() as usize;
    assert!(
        n <= zkml_reduction::hash_pcs::K_MAX_OPENINGS,
        "REGISTERED HIDING ROOT {hex} HAS NOW BEEN OPENED {n} TIMES ACROSS ALL PROCESSES, past \
         the {} the pad is sized for ({}). A registered commitment is REUSED by every proof, so \
         its budget is a LIFETIME one and the in-process `charge_open` counter cannot see it: \
         this is the counter `pad_len`'s doc names as Route 2's bill. ROTATE — commit the tensor \
         under a fresh seed, publish a `commitment_link` from the old root to the new one, and \
         let the auditor walk the chain. Delete {} only if you are certain no proof against this \
         root was ever served.",
        zkml_reduction::hash_pcs::K_MAX_OPENINGS,
        "`K_MAX_OPENINGS * T` coefficients wide",
        path.display()
    );
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::goldilocks::Goldilocks as F;
    use ark_ff::UniformRand;

    thread_local! {
        static FORCED: std::cell::RefCell<Option<std::ffi::OsString>> =
            const { std::cell::RefCell::new(None) };
        static FORCED_SCOPE: std::cell::RefCell<Option<bool>> =
            const { std::cell::RefCell::new(None) };
        static FORCED_LEDGER: std::cell::RefCell<Option<std::path::PathBuf>> =
            const { std::cell::RefCell::new(None) };
    }

    /// What [`super::seeds_path`] reads instead of the environment, in tests.
    pub(super) fn forced_seeds_path() -> Option<std::ffi::OsString> {
        FORCED.with(|f| f.borrow().clone())
    }

    /// What [`super::in_registered_scope`] reads instead of the process-global
    /// depth. THREAD-LOCAL and explicit on BOTH sides: a gate that left this
    /// `None` would fall through to the global and could be armed by whatever
    /// registrar another test thread is running at that instant, which is
    /// exactly the flake a gate about determinism must not have.
    pub(super) fn forced_scope() -> Option<bool> {
        FORCED_SCOPE.with(|f| *f.borrow())
    }

    /// What [`super::opens_dir`] reads instead of `ZKML_HIDE_LEDGER`.
    pub(super) fn forced_ledger() -> Option<std::path::PathBuf> {
        FORCED_LEDGER.with(|f| f.borrow().clone())
    }

    /// Point this thread's seeds path at `p` (or nowhere), AND declare that what
    /// follows commits REGISTERED tensors. THREAD-LOCAL, so the suite stays
    /// multithreaded and no gate races another's environment.
    ///
    /// The two move together because every gate here but the two per-run ones is
    /// about a registration; those two call [`set_per_run_seeds`] instead, which
    /// is the whole distinction under test.
    pub(crate) fn set_seeds(p: Option<&std::path::Path>) {
        FORCED.with(|f| *f.borrow_mut() = p.map(|p| p.as_os_str().to_owned()));
        FORCED_SCOPE.with(|f| *f.borrow_mut() = Some(p.is_some()));
    }

    /// A seed file is configured and this is NOT a registered scope — the
    /// `x0` / row-scale / multiplicity case.
    fn set_per_run_seeds(p: &std::path::Path) {
        FORCED.with(|f| *f.borrow_mut() = Some(p.as_os_str().to_owned()));
        FORCED_SCOPE.with(|f| *f.borrow_mut() = Some(false));
    }

    /// Point this thread's lifetime ledger at `d` (or nowhere).
    fn set_ledger(d: Option<&std::path::Path>) {
        FORCED_LEDGER.with(|f| *f.borrow_mut() = d.map(|d| d.to_path_buf()));
    }

    /// A temp dir per test.
    fn tmp(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!(
            "zkml-hideseed-{}-{}-{}",
            std::process::id(),
            tag,
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&d).expect("temp dir");
        d
    }

    fn msg(n: usize, tag: u64) -> Vec<F> {
        use ark_std::rand::SeedableRng;
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(tag);
        (0..n).map(|_| F::rand(&mut rng)).collect()
    }

    /// **THE PROPERTY THE REGISTRATION RESTS ON**: same tensor + same seed ⇒ the
    /// same pad, hence the same root; a different seed or a different tensor ⇒ a
    /// different pad.
    #[test]
    fn the_same_seed_and_tensor_give_the_same_pad_and_nothing_else_does() {
        let d = tmp("pad");
        let (s1, s2) = (d.join("a.seed"), d.join("b.seed"));
        std::fs::write(&s1, b"seed one").unwrap();
        std::fs::write(&s2, b"seed two").unwrap();
        let m = msg(64, 1);
        let other = msg(64, 2);

        set_seeds(Some(&s1));
        let a = seeded_pad::<F>(4, 8, &m).expect("a seed file is configured");
        let b = seeded_pad::<F>(4, 8, &m).expect("a seed file is configured");
        let c = seeded_pad::<F>(4, 8, &other).expect("a seed file is configured");
        set_seeds(Some(&s2));
        let e = seeded_pad::<F>(4, 8, &m).expect("a seed file is configured");
        set_seeds(None);
        let f = seeded_pad::<F>(4, 8, &m);

        assert_eq!(a, b, "the same (seed, tensor) must give the same pad");
        assert_ne!(a, c, "a different TENSOR must not share a pad");
        assert_ne!(a, e, "a different SEED must not give the same pad");
        assert!(f.is_none(), "no seed file is the OS-entropy route, unchanged");
        assert_eq!(a.len(), 4 * 8);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The digest is a pure function of the message, not of how it was chunked or
    /// which thread saw which part.
    #[test]
    fn the_message_digest_is_a_function_of_the_message() {
        let m = msg((1 << 16) + 7, 3);
        assert_eq!(msg_digest(&m), msg_digest(&m.clone()));
        let mut n = m.clone();
        n[1 << 16] += F::from(1u64);
        assert_ne!(msg_digest(&m), msg_digest(&n), "one element past a chunk edge must be seen");
    }

    /// **THE LIFETIME BUDGET.** `K` openings pass, the `K+1`-th panics, and the
    /// message names the rotation.
    #[test]
    fn the_persisted_counter_refuses_the_k_plus_first_opening() {
        let d = tmp("opens");
        let s = d.join("m.seed");
        std::fs::write(&s, b"x").unwrap();
        set_seeds(Some(&s));
        set_ledger(Some(&d.join("ledger")));
        let root = [7u8; 32];
        for _ in 0..zkml_reduction::hash_pcs::K_MAX_OPENINGS {
            charge_persisted_open(&root);
        }
        let boom = std::panic::catch_unwind(|| charge_persisted_open(&root));
        set_seeds(None);
        set_ledger(None);
        let e = boom.expect_err("the K+1-th opening of a registered root must be refused");
        let msg = e.downcast_ref::<String>().map(|s| s.as_str()).unwrap_or("");
        assert!(msg.contains("ACROSS ALL PROCESSES"), "the refusal must name the channel: {msg}");
        assert!(msg.contains("ROTATE"), "and the remedy: {msg}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// **ACROSS PROCESSES** is the whole claim, so the counter must survive the
    /// state being dropped — which is what a second process looks like from here.
    /// A DIFFERENT root has its own budget.
    #[test]
    fn the_counter_is_per_root_and_survives_the_process_that_wrote_it() {
        let d = tmp("perroot");
        let s = d.join("m.seed");
        std::fs::write(&s, b"x").unwrap();
        let ledger = d.join("ledger");
        set_seeds(Some(&s));
        set_ledger(Some(&ledger));
        let (a, b) = ([1u8; 32], [2u8; 32]);
        for _ in 0..zkml_reduction::hash_pcs::K_MAX_OPENINGS {
            charge_persisted_open(&a);
        }
        // Another root, a clean budget — and `a`'s counter is still on disk.
        charge_persisted_open(&b);
        let hex: String = a.iter().map(|x| format!("{x:02x}")).collect();
        let len = std::fs::metadata(ledger.join(hex)).unwrap().len();
        set_seeds(None);
        set_ledger(None);
        assert_eq!(len as usize, zkml_reduction::hash_pcs::K_MAX_OPENINGS);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// **THE STEP-3 GATE, THROUGH THE REAL PCS.** Two commits of one tensor under
    /// one seed are the SAME ROOT — which is what a registration publishes and
    /// every later proof reuses — and a fresh seed is a different root.
    ///
    /// `n_vars = 13` is the narrowest width that can carry the full `K*T` pad at
    /// the shipped `T = 342` (`hiding_is_a_promise_here` refuses anything less),
    /// so it is the cheapest honest fixture.
    #[test]
    fn two_commits_of_one_tensor_under_one_seed_are_one_root() {
        use crate::hash_pcs::{LigeroPcs, MultilinearPcs};
        let d = tmp("root");
        let (s1, s2) = (d.join("a.seed"), d.join("b.seed"));
        std::fs::write(&s1, b"registration seed").unwrap();
        std::fs::write(&s2, b"a different owner").unwrap();
        let pcs = LigeroPcs::shipped();
        let w = msg(1 << 13, 11);
        let pad = zkml_reduction::hash_pcs::pad_len(13, pcs.queries, true);
        assert_eq!(pad, zkml_reduction::hash_pcs::K_MAX_OPENINGS * pcs.queries, "not a hiding shape");

        set_seeds(Some(&s1));
        let a = MultilinearPcs::<F>::commit_with_pad(&pcs, &w, 13, pad).1.root;
        let b = MultilinearPcs::<F>::commit_with_pad(&pcs, &w, 13, pad).1.root;
        set_seeds(Some(&s2));
        let c = MultilinearPcs::<F>::commit_with_pad(&pcs, &w, 13, pad).1.root;
        set_seeds(None);
        let e = MultilinearPcs::<F>::commit_with_pad(&pcs, &w, 13, pad).1.root;
        let f = MultilinearPcs::<F>::commit_with_pad(&pcs, &w, 13, pad).1.root;

        assert_eq!(a, b, "the SAME seed and tensor must give a REUSABLE root");
        assert_ne!(a, c, "a different seed must not reproduce a registered root");
        assert_ne!(a, e, "and no seed is the OS-entropy route");
        assert_ne!(e, f, "…which is fresh per commit, unchanged");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// **THE 7th OPENING, ACROSS "PROCESSES".** Two independent prover states over
    /// one registered tensor: the in-process counter resets with the state, the
    /// persisted one does not, and the `K+1`-th opening is refused by the PROVER.
    #[test]
    fn the_seventh_opening_of_a_registered_root_is_refused_by_the_prover() {
        use crate::goldilocks::Ext as E;
        use crate::hash_pcs::{LigeroPcs, MultilinearPcs, MultilinearPcsProve};
        use crate::transcript::Transcript;
        let d = tmp("seventh");
        let s = d.join("m.seed");
        std::fs::write(&s, b"registration seed").unwrap();
        set_seeds(Some(&s));
        set_ledger(Some(&d.join("ledger")));
        let pcs = LigeroPcs::shipped();
        let w = msg(1 << 13, 12);
        let pad = zkml_reduction::hash_pcs::pad_len(13, pcs.queries, true);
        let point: Vec<E> = (0..13).map(|i| E::from((i + 3) as u64)).collect();
        let k = zkml_reduction::hash_pcs::K_MAX_OPENINGS;

        // "Process" 1: commit and open K-1 times.
        let (p1, c1) = MultilinearPcs::<F>::commit_with_pad(&pcs, &w, 13, pad);
        for _ in 0..k - 1 {
            pcs.open_ext(&p1, &point, &mut Transcript::new(b"link-budget"));
        }
        // "Process" 2: the SAME commitment, re-derived — one more opening is the
        // K-th and passes; the next is the K+1-th and must not exist.
        let (p2, c2) = MultilinearPcs::<F>::commit_with_pad(&pcs, &w, 13, pad);
        assert_eq!(c1.root, c2.root, "the fixture is not a reused commitment");
        pcs.open_ext(&p2, &point, &mut Transcript::new(b"link-budget"));
        let boom = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pcs.open_ext(&p2, &point, &mut Transcript::new(b"link-budget"));
        }));
        set_seeds(None);
        set_ledger(None);
        let err = boom.expect_err("the K+1-th LIFETIME opening must be refused");
        let m = err.downcast_ref::<String>().map(|s| s.as_str()).unwrap_or("");
        assert!(m.contains("ACROSS ALL PROCESSES"), "the refusal must name the lifetime: {m}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// **NO LEDGER, NO OPENING — the charge FAILS CLOSED and says which flag.**
    ///
    /// The old behaviour was `let Some(dir) = opens_dir() else { return }`, i.e.
    /// a registered commitment whose owner had configured no ledger was charged
    /// NOWHERE and opened without limit. That is not a weaker budget, it is the
    /// absence of one, and past `K_MAX_OPENINGS` the queried-column accumulation
    /// resumes — the disclosure the counter exists to prevent. Same shape as
    /// `master_seed`'s refusal to fall back to OS entropy.
    #[test]
    fn a_registered_opening_with_no_ledger_configured_is_refused_by_name() {
        set_ledger(None);
        let boom = std::panic::catch_unwind(|| charge_persisted_open(&[9u8; 32]));
        let e = boom.expect_err("a registered opening with nowhere to count it must be refused");
        let m = e.downcast_ref::<String>().map(|s| s.as_str()).unwrap_or("");
        assert!(m.contains(LEDGER_VAR), "the refusal must name the flag that fixes it: {m}");
        assert!(m.contains("LIFETIME"), "and the budget it is about: {m}");

        // A RELATIVE directory is refused too, and by name: it is `cwd`-dependent,
        // which is the copied-seed defect in a second costume.
        set_ledger(Some(std::path::Path::new("relative/ledger")));
        let boom = std::panic::catch_unwind(|| charge_persisted_open(&[9u8; 32]));
        set_ledger(None);
        let e = boom.expect_err("a cwd-dependent ledger is not shared state");
        let m = e.downcast_ref::<String>().map(|s| s.as_str()).unwrap_or("");
        assert!(m.contains("ABSOLUTE"), "the refusal must say why: {m}");
    }

    // ---------------------------------------------------------------------
    // RED TEAM 2026-09-16 (`redteam-route2-0916`). Route 2's seeded pad and its
    // lifetime ledger, attacked rather than demonstrated.
    // ---------------------------------------------------------------------

    /// **HOLE 1, CLOSED: THE DERIVED PAD IS OPT-IN, AND `x0` DOES NOT OPT IN.**
    /// The NEGATIVE CONTROL of the attack that was gated green here on
    /// `a0af4c4` as `the_seeded_pad_fingerprints_the_prompt_not_just_the_weights`
    /// (kept under a truthful name: it now asserts the opposite).
    ///
    /// The attack was that [`seeded_pad`] takes `(m_rows, pad, msg)` and nothing
    /// else, so nothing in it could tell a REGISTERED weight from a PER-RUN
    /// activation, while every commitment in the tree reaches it through the one
    /// `MultilinearPcs::commit_with_pad`. `resident::model::sound` commits `x0`
    /// (`commit_evals(pcs, x0, ns + nm, hiding.x0())`), the row scales and the
    /// embed-scatter multiplicity column by exactly that route, so under
    /// `private-prompt` (`ZKML_HIDE=weights,x0`) plus `ZKML_HIDE_SEEDS` the
    /// PLAINTEXT statement field `x0_root` became a deterministic function of the
    /// prompt: equal roots meant equal prompts to anyone reading two statements,
    /// and a prover that will commit a candidate prompt is a confirmation oracle.
    /// The leak was never recomputation — the pad is keyed — it was EQUALITY, and
    /// equality survives the key.
    ///
    /// Closed by [`registered_scope`]: the same `x0`, the same seed, twice, is
    /// two DIFFERENT roots, because the commit is not in a registered scope. The
    /// weight half of the same property is
    /// [`two_commits_of_one_tensor_under_one_seed_are_one_root`], which must stay
    /// green — one bit apart from this one, and that bit is the whole fix.
    #[test]
    fn the_seeded_pad_does_not_fingerprint_the_prompt() {
        use crate::hash_pcs::{LigeroPcs, MultilinearPcs};
        let d = tmp("x0seed");
        let s = d.join("owner.seed");
        std::fs::write(&s, b"the registered model's pad seed").unwrap();
        let pcs = LigeroPcs::shipped();
        let pad = zkml_reduction::hash_pcs::pad_len(13, pcs.queries, true);

        // Two "prompts" — `x0 = E[ids]`, committed by `commit_evals(.., hiding.x0())`,
        // which is NOT a registered scope however the seed file is set.
        let p1 = msg(1 << 13, 101);
        let p2 = msg(1 << 13, 202);

        set_per_run_seeds(&s);
        let a = MultilinearPcs::<F>::commit_with_pad(&pcs, &p1, 13, pad).1.root;
        let b = MultilinearPcs::<F>::commit_with_pad(&pcs, &p1, 13, pad).1.root;
        let c = MultilinearPcs::<F>::commit_with_pad(&pcs, &p2, 13, pad).1.root;
        set_seeds(None);

        assert_ne!(a, b, "the SAME prompt must not give the same `x0_root` twice");
        assert_ne!(a, c, "…and two prompts are unrelated for the same reason");
        assert_ne!(b, c, "no pair of per-run roots is a comparison an observer can make");

        // The mechanism, directly: the pad is `None` outside a registered scope
        // even with a seed file configured, and `Some` inside one.
        assert!(
            seeded_pad::<F>(1 << 7, pad, &p1).is_none(),
            "a per-run commitment draws OS entropy (`fresh_pad`) whatever the seed says"
        );
        set_seeds(Some(&s));
        assert_eq!(
            seeded_pad::<F>(1 << 7, pad, &p1),
            seeded_pad::<F>(1 << 7, pad, &p1),
            "…and inside a registered scope it is the reproducible pad a registration rests on"
        );
        set_seeds(None);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// **THE PROPERTY, THROUGH THE REAL PCS** (was `#[ignore = "LIVE: …"]` on
    /// `a0af4c4`; the fix is `registered_scope`, armed at
    /// `resident::model::sound::commit_w` / `commit_heads` / `commit_w_batch` and
    /// at `zkml_expect_from_model`'s `root` and `--rotate` loop).
    ///
    /// A per-run commitment must draw a fresh pad under `ZKML_HIDE_SEEDS` — and
    /// must not be charged to the lifetime ledger either, because a ledger keyed
    /// by `x0_root` is a PROMPT INVENTORY on the prover's own disk and would
    /// panic the prover on the 7th proof of one prompt.
    #[test]
    fn a_per_run_commitment_must_not_be_seeded() {
        use crate::goldilocks::Ext as E;
        use crate::hash_pcs::{LigeroPcs, MultilinearPcs, MultilinearPcsProve};
        use crate::transcript::Transcript;
        let d = tmp("x0fix");
        let s = d.join("owner.seed");
        let ledger = d.join("ledger");
        std::fs::write(&s, b"the registered model's pad seed").unwrap();
        let pcs = LigeroPcs::shipped();
        let pad = zkml_reduction::hash_pcs::pad_len(13, pcs.queries, true);
        let x0 = msg(1 << 13, 101);
        set_per_run_seeds(&s);
        set_ledger(Some(&ledger));
        let (p0, c0) = MultilinearPcs::<F>::commit_with_pad(&pcs, &x0, 13, pad);
        let b = MultilinearPcs::<F>::commit_with_pad(&pcs, &x0, 13, pad).1.root;
        // …and opening it — `K + 3` times, past any lifetime budget — writes
        // NOTHING: the budget of a fresh pad is the in-process one, and this
        // commitment is exempted from that only to reach the disk question.
        let point: Vec<E> = (0..13).map(|i| E::from((i + 3) as u64)).collect();
        p0.exempt_from_k_rule();
        for _ in 0..zkml_reduction::hash_pcs::K_MAX_OPENINGS + 3 {
            pcs.open_ext(&p0, &point, &mut Transcript::new(b"per-run"));
        }
        set_seeds(None);
        set_ledger(None);

        assert_ne!(c0.root, b, "a PER-RUN commitment must draw a fresh pad even under ZKML_HIDE_SEEDS");
        assert!(
            !ledger.exists(),
            "a per-run opening must not be counted on disk: a ledger keyed by `x0_root` is a \
             PROMPT INVENTORY, and the K+1-th proof of one prompt would panic the prover"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    /// **HOLE 2, CLOSED: THE LEDGER IS AN EXPLICIT INPUT, NOT A FUNCTION OF
    /// WHERE THE SECRET SITS** (was `#[ignore = "LIVE: …"]` on `a0af4c4`,
    /// beside the attack `copying_the_seed_file_gives_every_registered_root_a_
    /// second_lifetime`, which this replaces).
    ///
    /// [`master_seed`] is `SHA256` of the seed file's BYTES, so two copies of one
    /// seed at two paths produce the same master, the same pads and the same
    /// ROOTS — asserted below, because it is what makes the budget question
    /// meaningful. [`opens_dir`] used to be `parent(path)/.zkml-opens`, so those
    /// same two copies kept two independent ledgers: `cp /secret/seed /tmp/seed`
    /// doubled the lifetime budget of every registered root and `n` copies
    /// multiplied it by `n`. Past `K_MAX_OPENINGS` openings of one hiding
    /// commitment the queried-column accumulation resumes
    /// (`zkml_reduction::hash_pcs::pad_len`,
    /// `channel_c_a_fresh_pad_breaks_the_accumulation`), which is the
    /// model-extraction channel the pad exists to close.
    ///
    /// It needed no attacker: two prover hosts each holding a copy of the owner's
    /// seed is the deployment Route 2 is for, and the module doc's POSIX-append
    /// argument holds only for two processes sharing one filesystem AND one path.
    ///
    /// The fix is `ZKML_HIDE_LEDGER`. Deriving the ledger from the seed's CONTENT
    /// instead is the trap and is written down in [`opens_dir`]: a rotation's
    /// whole point is a new seed, so a content-keyed ledger starts empty at
    /// exactly the moment the old root still has openings to account for.
    #[test]
    fn the_lifetime_ledger_must_not_move_with_the_seed_file() {
        let d = tmp("twodirs");
        let (da, db) = (d.join("host-a"), d.join("host-b"));
        std::fs::create_dir_all(&da).unwrap();
        std::fs::create_dir_all(&db).unwrap();
        let (sa, sb) = (da.join("model.seed"), db.join("model.seed"));
        // ONE secret, TWO copies — which is what handing it to a second prover is.
        std::fs::write(&sa, b"the registered model's pad seed").unwrap();
        std::fs::write(&sb, b"the registered model's pad seed").unwrap();
        let ledger = d.join("ledger");
        set_ledger(Some(&ledger));
        assert_eq!(
            {
                set_seeds(Some(&sa));
                master_seed()
            },
            {
                set_seeds(Some(&sb));
                master_seed()
            },
            "the same bytes are the same master seed, hence the same pads and the same ROOTS"
        );

        let root = [0x5au8; 32];
        set_seeds(Some(&sa));
        for _ in 0..zkml_reduction::hash_pcs::K_MAX_OPENINGS {
            charge_persisted_open(&root);
        }
        // THE FIX: the very next opening, from the copy, is charged to the SAME
        // ledger and refused.
        set_seeds(Some(&sb));
        let boom = std::panic::catch_unwind(|| charge_persisted_open(&root));
        set_seeds(None);
        set_ledger(None);
        let e = boom
            .expect_err("the budget of a root is its own, wherever the seed file was copied to");
        let m = e.downcast_ref::<String>().map(|s| s.as_str()).unwrap_or("");
        assert!(m.contains("ACROSS ALL PROCESSES"), "the refusal must name the channel: {m}");

        // …and the ledger is nowhere near either seed: the location is the
        // operator's input, so copying the secret moves nothing.
        assert_eq!(
            std::fs::metadata(ledger.join(hex_of(&root))).unwrap().len() as usize,
            zkml_reduction::hash_pcs::K_MAX_OPENINGS + 1,
            "ONE counter, holding the whole budget — `K` spent from one path, and the refused \
             opening from the OTHER path counted before it was refused (the byte is appended \
             first, so a crash between the two loses a proof and never a count)"
        );
        assert!(!da.join(".zkml-opens").exists() && !db.join(".zkml-opens").exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    fn hex_of(root: &[u8; 32]) -> String {
        root.iter().map(|b| format!("{b:02x}")).collect()
    }
}
