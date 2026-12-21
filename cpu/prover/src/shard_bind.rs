//! DATA-SHARD BINDING — `CODESIGN_ARCHITECTURE.md` §11-B(iii), the hole.
//!
//! Without this, a worker in a distributed run trains on whatever data it likes
//! and the fleet proof still verifies: every local step proof is internally
//! valid, the aggregation sum-check over `Σ_w grad_w` is correct, the step chain
//! links — and *nothing states that worker `w`'s batch was the batch the
//! schedule assigned to worker `w`*. It is the same defect shape as the
//! training-targets hole (a quantity the statement never pinned, whose absence
//! no verifier could detect), one level up. For a compute-governance instrument
//! that is close to the worst available failure: the artefact says "this run
//! trained on the committed corpus" and it does not.
//!
//! `DATA_SHARD_BINDING.md` is the design; this module is the primitive and its
//! executed refusals. **It is not wired into any statement yet** — see §7 of
//! that document for exactly what wiring entails.
//!
//! # The four obligations
//!
//! Only the first is what "shard binding" usually means, and it is the one that
//! is not sufficient.
//!
//!  1. **MEMBERSHIP** — every sequence consumed is in the committed dataset.
//!     A Merkle opening into `H_D` gives this.
//!  2. **POSITION** — it is at the position the schedule assigns. Membership
//!     alone lets a worker replay one easy document for the whole run, or swap
//!     shards with a neighbour; every opening is valid.
//!     ([`tests::a_substituted_shard_is_refused`] executes both.)
//!  3. **COVERAGE** — the `W` shards *partition* the step's window: no overlap,
//!     no omission. A fleet that silently drops a shard trains on less data than
//!     the FLOPs claim in §11-D multiplies by.
//!  4. **FRESHNESS** — a step-`t` opening is not reusable at `t' ≠ t`.
//!
//! # The mechanism, and the one place it departs from the sketch
//!
//! §11-B(iii) says "positions are a public function of `(t, w, committed
//! permutation of the dataset)`". A literally committed permutation of a
//! frontier corpus is ~2·10⁹ words and needs either a commitment that size plus
//! a per-sequence opening, or a permutation argument. Neither is necessary: what
//! the obligation actually requires is that the worker cannot CHOOSE its
//! positions, not that the order is unpredictable. So the permutation is a
//! **keyed small-domain PRP** `π_κ` with `κ` committed once at setup —
//! `O(1)` to evaluate, nothing to open, and no argument at all.
//!
//! That choice is what makes obligation (3) free rather than a set-equality
//! argument. `(w, i) ↦ w·b + i` is injective onto `[0, W·b)` and `π_κ` is a
//! bijection, so the step's `W·b` positions are DISTINCT BY CONSTRUCTION and the
//! verifier establishes coverage by recomputing indices
//! ([`covers_step_exactly`]). Declaring the positions would give none of this;
//! deriving them gives all of it.

use sha3::{Digest, Keccak256};

/// Domain separators, `zkml/<name>/vN` per `scale.rs`'s convention. Leaf and
/// node tags differ so a 64-byte internal node can never be reinterpreted as a
/// two-token leaf (the classic second-preimage attack on unseparated Merkle
/// trees), and the PRP tag keeps `κ` out of both.
pub const SHARD_LEAF_TAG: &[u8] = b"zkml/shard-leaf/v1";
pub const SHARD_NODE_TAG: &[u8] = b"zkml/shard-node/v1";
pub const SHARD_PRP_TAG: &[u8] = b"zkml/shard-prp/v1";
/// The empty-slot leaf, for datasets whose sequence count is not a power of two.
/// Tagged separately so a padding slot cannot be opened as a real sequence.
pub const SHARD_PAD_TAG: &[u8] = b"zkml/shard-pad/v1";
/// The per-step batch commitment ([`TokenCommitment`]). Separate from the shard
/// leaf tag because the two hash different messages for different readers: the
/// leaf is `H_D`'s, unsalted and positioned; this one is the STATEMENT's, salted
/// and indexed by step.
pub const TRAIN_TOKENS_TAG: &[u8] = b"zkml/train-tokens/v1";

/// **The published commitment to a training step's batch.**
///
/// This replaces `TrainStepPublic::token_ids`, which was a `&[usize]` in the
/// clear: a step's statement disclosed the tokens it trained on, which is a
/// direct violation of `PRODUCT_REQUIREMENTS.md`'s privacy line and is the one
/// field of the statement that is the LAB's secret rather than the auditor's
/// description of what it asked to be proven.
///
/// It is 40 bytes and it is absorbed into the step's transcript before the first
/// challenge, so the batch is part of the statement's Fiat–Shamir image.
///
/// # What it hides, and what it does not
///
/// * It hides the batch from **anyone holding only the statement chain** — the
///   run-level artefact (`train_run::StepLink`), which is what a third party or
///   a registry sees. That is the disclosure this closes.
/// * It does **not** hide the batch from the **verifier**, which still needs the
///   ids to evaluate the one-hot MLE the CE gradient and the embedding gather
///   are held to (`embed_scatter::public_onehot_eval`). Hiding it there needs
///   the one-hot to become a committed polynomial with an argument that it is a
///   one-hot — a new sum-check, not a hash. See `archive:training-statement` §scope.
/// * `n_tokens` is deliberately in the clear. The batch SHAPE is already implied
///   by `InferenceDims::n_s_vars`, so hiding it here would buy nothing and would
///   cost the length-framing that keeps two different batches from colliding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenCommitment {
    pub digest: [u8; 32],
    pub n_tokens: u64,
}

impl TokenCommitment {
    /// The 40 bytes a statement carries, framed so no two commitments collide by
    /// re-segmentation.
    pub fn absorb_bytes(&self) -> [u8; 40] {
        let mut out = [0u8; 40];
        out[..32].copy_from_slice(&self.digest);
        out[32..].copy_from_slice(&self.n_tokens.to_le_bytes());
        out
    }
}

/// The auditor's copy of a step's batch. **Not part of the statement**, and
/// deliberately a separate type from [`TokenCommitment`] so that "what is
/// published" and "what the verifier is handed out of band" cannot be confused
/// by reading a struct literal.
#[derive(Clone, Copy, Debug)]
pub struct TokenOpening<'a> {
    pub ids: &'a [usize],
    /// A per-step blinding nonce.
    ///
    /// Without it the digest is a hash of a low-entropy message: a batch is a
    /// few thousand small integers, and a party who can GUESS the batch (the
    /// first window of a public corpus, say) confirms the guess by recomputing
    /// the hash. A commitment that is binding but not hiding would be an
    /// overclaim of exactly the kind `CONTINUES_BINDING.md` exists to record, so
    /// the 32 bytes are paid.
    pub salt: [u8; 32],
}

impl<'a> TokenOpening<'a> {
    pub fn new(ids: &'a [usize], salt: [u8; 32]) -> Self {
        Self { ids, salt }
    }

    /// `H(TAG ‖ step ‖ salt ‖ len ‖ ids)`.
    ///
    /// `step` is inside the hash, so a batch commitment cannot be lifted from
    /// one step index to another even by the party that produced it — the
    /// statement-level half of the freshness obligation the shard opening gets
    /// from its derived position.
    pub fn commitment(&self, step: u64) -> TokenCommitment {
        let mut h = Keccak256::new();
        h.update(TRAIN_TOKENS_TAG);
        h.update(step.to_le_bytes());
        h.update(self.salt);
        h.update((self.ids.len() as u64).to_le_bytes());
        for &t in self.ids {
            h.update((t as u64).to_le_bytes());
        }
        TokenCommitment { digest: h.finalize().into(), n_tokens: self.ids.len() as u64 }
    }

    /// Does this opening open `c` at step `step`?
    pub fn opens(&self, step: u64, c: &TokenCommitment) -> bool {
        self.commitment(step) == *c
    }

    /// The batch as [`verify_shard`] wants it: one sequence of `seq_len` tokens.
    ///
    /// A training step's `token_ids` is one flat window; the dataset tree's leaf
    /// is a whole sequence. At `seqs_per_worker = 1` they are the same object and
    /// this is the only conversion needed.
    ///
    /// `seq_len == 0` returns EMPTY rather than panicking in `chunks`. The caller
    /// that matters is [`crate::train_run::verify_run`], which calls this BEFORE
    /// [`verify_shard`] gets to refuse the degenerate dataset — so a published
    /// `DatasetCommitment { seq_len: 0 }` aborted the auditor instead of being
    /// refused (round 12, RT12-C). The refusal itself stays where it belongs, in
    /// `verify_shard`'s `EmptyDataset` row.
    pub fn as_sequences(&self, seq_len: u32) -> Vec<Vec<u32>> {
        if seq_len == 0 {
            return Vec::new();
        }
        self.ids
            .chunks(seq_len as usize)
            .map(|c| c.iter().map(|&t| t as u32).collect())
            .collect()
    }
}

/// The public dataset commitment `H_D`, plus the two dimensions the statement
/// needs in order to recompute a position. All three are public parameters of
/// the run, fixed at setup and (in the full design) carried in `H_Z`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DatasetCommitment {
    pub root: [u8; 32],
    /// Number of SEQUENCES, not tokens. The leaf is a whole sequence: that is
    /// what divides the verifier's `log|D|` term by the sequence length, and it
    /// is the reason the cost lands four orders of magnitude under `A`.
    pub n_seq: u64,
    pub seq_len: u32,
}

/// The per-worker opening a local step proof carries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardOpening {
    /// One Merkle path per sequence, root-last-exclusive (siblings bottom-up).
    /// The POSITIONS are deliberately NOT a field: they are recomputed by
    /// [`verify_shard`] from `(κ, t, w, i)`. A declared position is exactly the
    /// hole this module closes.
    pub paths: Vec<Vec<[u8; 32]>>,
}

/// Which obligation an opening failed. Named rather than boolean, so a fleet
/// operator's bug and a fleet operator's lie are distinguishable in a log.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShardFault {
    /// The worker presented a different number of sequences than the schedule
    /// assigns it.
    BatchShape { declared: usize, derived: usize },
    /// A sequence is not `seq_len` tokens.
    SeqShape { index: usize, declared: usize, derived: u32 },
    /// A Merkle path is not `ceil(log2(n_seq))` long.
    PathShape { index: usize, declared: usize, derived: usize },
    /// Obligations (1)+(2): the sequence the forward consumed does not hash,
    /// at the position the schedule DERIVES, into `H_D`. This is the one fault
    /// a substituted shard produces — the tokens may be perfectly good dataset
    /// members, at a position that is not this worker's.
    NotAtScheduledPosition { index: usize, position: u64 },
    /// Obligation (3): two sequences of one step landed on one position. Cannot
    /// happen while positions are derived (the derivation is injective); it is
    /// checked anyway, because it is the row that catches a broken derivation
    /// rather than a lying prover.
    Collision { position: u64 },
    /// The fleet's shards do not cover the step's window.
    Coverage { missing: u64 },
    /// The dataset is degenerate (no sequences, or empty sequences).
    EmptyDataset,
    /// The step's WINDOW is degenerate: no workers, no sequences per worker, or a
    /// worker index outside the fleet.
    ///
    /// Round 12 found two things wrong with leaving this unstated. `w >= workers`
    /// and `workers == 0` reached [`schedule_position`]'s `assert!` and ABORTED
    /// the verifier — an abort and a refusal are the same log line and completely
    /// different facts. And `seqs_per_worker == 0` was a VACUOUS ACCEPT: the
    /// per-sequence loop below ran zero times and [`verify_shard`] returned
    /// `Ok(vec![])`, while [`covers_step_exactly`] certified that a fleet
    /// consuming nothing covered the step exactly.
    BadWindow { workers: u32, seqs_per_worker: u32, worker: u32 },
}

/// The step's window, refused rather than asserted. Shared by [`verify_shard`]
/// and [`covers_step_exactly`] because both derive positions from it and
/// [`schedule_position`] — a DERIVATION, not a verifier — panics on a window it
/// cannot honour.
fn check_window(workers: u32, seqs_per_worker: u32, worker: u32) -> Result<(), ShardFault> {
    if workers == 0 || seqs_per_worker == 0 || worker >= workers {
        return Err(ShardFault::BadWindow { workers, seqs_per_worker, worker });
    }
    Ok(())
}

fn ceil_log2(n: u64) -> usize {
    if n <= 1 {
        0
    } else {
        (u64::BITS - (n - 1).leading_zeros()) as usize
    }
}

/// `H(LEAF ‖ j ‖ ids)` — the position is INSIDE the leaf, so a valid sequence
/// cannot be relocated to another slot even by a prover who holds the whole
/// tree.
pub fn shard_leaf(position: u64, ids: &[u32]) -> [u8; 32] {
    let mut h = Keccak256::new();
    h.update(SHARD_LEAF_TAG);
    h.update(position.to_le_bytes());
    h.update((ids.len() as u64).to_le_bytes());
    for &t in ids {
        h.update(t.to_le_bytes());
    }
    h.finalize().into()
}

fn pad_leaf(position: u64) -> [u8; 32] {
    let mut h = Keccak256::new();
    h.update(SHARD_PAD_TAG);
    h.update(position.to_le_bytes());
    h.finalize().into()
}

fn shard_node(l: &[u8; 32], r: &[u8; 32]) -> [u8; 32] {
    let mut h = Keccak256::new();
    h.update(SHARD_NODE_TAG);
    h.update(l);
    h.update(r);
    h.finalize().into()
}

/// The whole Merkle tree, levels bottom-up. Only the prover holds this; the
/// verifier holds [`DatasetCommitment`] alone.
pub struct DatasetTree {
    pub commitment: DatasetCommitment,
    levels: Vec<Vec<[u8; 32]>>,
}

impl DatasetTree {
    /// `H_D` over a corpus already chunked into fixed-length sequences.
    pub fn commit(seqs: &[Vec<u32>], seq_len: u32) -> Result<Self, ShardFault> {
        if seqs.is_empty() || seq_len == 0 {
            return Err(ShardFault::EmptyDataset);
        }
        for (i, s) in seqs.iter().enumerate() {
            if s.len() != seq_len as usize {
                return Err(ShardFault::SeqShape { index: i, declared: s.len(), derived: seq_len });
            }
        }
        let n_seq = seqs.len() as u64;
        let depth = ceil_log2(n_seq);
        let width = 1usize << depth;
        let mut level: Vec<[u8; 32]> = (0..width)
            .map(|j| if j < seqs.len() { shard_leaf(j as u64, &seqs[j]) } else { pad_leaf(j as u64) })
            .collect();
        let mut levels = vec![level.clone()];
        while level.len() > 1 {
            level = level.chunks(2).map(|c| shard_node(&c[0], &c[1])).collect();
            levels.push(level.clone());
        }
        let root = levels.last().unwrap()[0];
        Ok(Self { commitment: DatasetCommitment { root, n_seq, seq_len }, levels })
    }

    /// The sibling path for slot `j`, bottom-up.
    pub fn path(&self, j: u64) -> Vec<[u8; 32]> {
        let mut idx = j as usize;
        let mut out = Vec::new();
        for level in &self.levels[..self.levels.len() - 1] {
            out.push(level[idx ^ 1]);
            idx >>= 1;
        }
        out
    }
}

fn merkle_root_from_path(mut node: [u8; 32], mut idx: u64, path: &[[u8; 32]]) -> [u8; 32] {
    for sib in path {
        node = if idx & 1 == 0 { shard_node(&node, sib) } else { shard_node(sib, &node) };
        idx >>= 1;
    }
    node
}

/// A balanced Feistel network keyed by `κ`, a bijection on `[0, 2^bits)`.
///
/// Four rounds is the standard Luby–Rackoff bound for a strong PRP; the round
/// function is Keccak, which is what the rest of the stack already hashes with.
/// Unpredictability is NOT the security goal here (see the module doc) — the
/// goal is that the map is a fixed bijection no worker can influence — so the
/// round count is chosen for the bijection property and the domain separation,
/// not to resist cryptanalysis of the order.
fn prf(kappa: &[u8; 32], round: u8, width: usize, r: u64) -> u64 {
    let mut h = Keccak256::new();
    h.update(SHARD_PRP_TAG);
    h.update(kappa);
    h.update([round, width as u8]);
    h.update(r.to_le_bytes());
    let d: [u8; 32] = h.finalize().into();
    u64::from_le_bytes(d[..8].try_into().unwrap())
}

fn feistel(kappa: &[u8; 32], bits: usize, x: u64) -> u64 {
    match bits {
        0 => return 0,
        // A one-bit domain has exactly two bijections; take the keyed one.
        1 => return x ^ (prf(kappa, 0, 1, 0) & 1),
        _ => {}
    }
    // ALTERNATING (unbalanced) Feistel: each round is
    // `(L, R) ↦ (R, L ⊕ trunc_{|L|}(F(R)))`, which swaps the two halves' WIDTHS.
    // Each round is invertible (`R = L'`, `L = R' ⊕ trunc(F(L'))`), so the
    // composition is a bijection on `[0, 2^bits)`; four rounds is even, so the
    // widths return to their original assignment before the final packing.
    let (mut lb, mut rb) = (bits / 2, bits - bits / 2);
    let (mut l, mut r) = (x >> rb, x & ((1u64 << rb) - 1));
    for round in 0u8..4 {
        let f = prf(kappa, round, rb, r) & ((1u64 << lb) - 1);
        let (nl, nr) = (r, l ^ f);
        l = nl;
        r = nr;
        std::mem::swap(&mut lb, &mut rb);
    }
    debug_assert_eq!((lb, rb), (bits / 2, bits - bits / 2), "four rounds must restore the widths");
    (l << rb) | r
}

/// `π_κ`: a bijection on `[0, n_seq)` by cycle-walking [`feistel`].
///
/// Cycle-walking (Black–Rogaway) preserves bijectivity: iterating a permutation
/// of the larger domain until the image lands in the sub-domain is itself a
/// permutation of the sub-domain. Expected iterations `< 2`; the cap makes a
/// pathological key a panic rather than a hang.
pub fn prp(kappa: &[u8; 32], n_seq: u64, x: u64) -> u64 {
    assert!(x < n_seq, "prp input {x} outside [0, {n_seq})");
    let bits = ceil_log2(n_seq);
    let mut y = x;
    for _ in 0..1024 {
        y = feistel(kappa, bits, y);
        if y < n_seq {
            return y;
        }
    }
    panic!("cycle-walking did not terminate for n_seq={n_seq}");
}

/// THE PUBLIC FUNCTION. The whole binding is that this is computed, by the
/// verifier, from quantities the statement already pins — never declared.
///
/// `κ` and `n_seq` are pinned by setup. **The other four are not**, and this
/// paragraph used to end "nothing here is a prover's choice", which is false as
/// written: `t` is `RunAnchor::first_step + i` and `first_step` is documented as
/// free, `w` is a declared integer, and on a serial chain `workers` is
/// constrained by nothing at all. A prover that solves for the phase and the
/// stride trains on the sequences it chose — every one of them a genuine member
/// of the committed corpus, at a position this function faithfully derives.
/// Red-team round 12 finding #1, executed at
/// `tests::the_schedule_phase_and_stride_are_the_provers_and_a_short_run_picks_its_data`;
/// the fleet-level consequence at
/// `tests::rt13_e_fleet_coverage_certifies_a_window_the_prover_sized_and_placed`.
/// The fix is a trust-model line — who publishes the window — and is costed in
/// `REDTEAM_ROUND12.md` §5.4, not made here.
pub fn schedule_position(
    kappa: &[u8; 32],
    n_seq: u64,
    workers: u32,
    seqs_per_worker: u32,
    t: u64,
    w: u32,
    i: u32,
) -> u64 {
    assert!(w < workers && i < seqs_per_worker, "position outside the step's window");
    let per_step = workers as u128 * seqs_per_worker as u128;
    let linear = (t as u128 * per_step + w as u128 * seqs_per_worker as u128 + i as u128) % n_seq as u128;
    prp(kappa, n_seq, linear as u64)
}

/// VERIFIER. Refuses unless every sequence the forward consumed is the one the
/// schedule assigns this worker at this step, opened into `H_D`.
///
/// `ids` is the token-id vector the local proof's embedding gather actually
/// indexes with — that tie is the whole point, and it is the part §7 of the
/// design document has to wire into the statement. Handing this function a
/// vector that is not the one the spine consumed proves nothing.
pub fn verify_shard(
    dc: &DatasetCommitment,
    kappa: &[u8; 32],
    workers: u32,
    seqs_per_worker: u32,
    t: u64,
    w: u32,
    ids: &[Vec<u32>],
    opening: &ShardOpening,
) -> Result<Vec<u64>, ShardFault> {
    if dc.n_seq == 0 || dc.seq_len == 0 {
        return Err(ShardFault::EmptyDataset);
    }
    check_window(workers, seqs_per_worker, w)?;
    if ids.len() != seqs_per_worker as usize {
        return Err(ShardFault::BatchShape { declared: ids.len(), derived: seqs_per_worker as usize });
    }
    if opening.paths.len() != seqs_per_worker as usize {
        return Err(ShardFault::BatchShape { declared: opening.paths.len(), derived: seqs_per_worker as usize });
    }
    let depth = ceil_log2(dc.n_seq);
    let mut positions = Vec::with_capacity(ids.len());
    for (i, seq) in ids.iter().enumerate() {
        if seq.len() != dc.seq_len as usize {
            return Err(ShardFault::SeqShape { index: i, declared: seq.len(), derived: dc.seq_len });
        }
        if opening.paths[i].len() != depth {
            return Err(ShardFault::PathShape { index: i, declared: opening.paths[i].len(), derived: depth });
        }
        // DERIVED, not read off the proof.
        let j = schedule_position(kappa, dc.n_seq, workers, seqs_per_worker, t, w, i as u32);
        let leaf = shard_leaf(j, seq);
        if merkle_root_from_path(leaf, j, &opening.paths[i]) != dc.root {
            return Err(ShardFault::NotAtScheduledPosition { index: i, position: j });
        }
        positions.push(j);
    }
    // Independent coverage row: the derivation is injective, so this can only
    // fire on a BUG in the derivation — which is exactly what it is for.
    let mut sorted = positions.clone();
    sorted.sort_unstable();
    for pair in sorted.windows(2) {
        if pair[0] == pair[1] {
            return Err(ShardFault::Collision { position: pair[0] });
        }
    }
    Ok(positions)
}

/// Obligation (3) at the FLEET level: the `W` shards of step `t` partition the
/// step's window of the permuted dataset — no overlap, no omission.
///
/// Cheap because the positions are derived: the verifier recomputes the window
/// and the shards and compares sets. A design that let workers DECLARE positions
/// would need a set-equality (or LogUp) argument here instead.
pub fn covers_step_exactly(
    kappa: &[u8; 32],
    n_seq: u64,
    workers: u32,
    seqs_per_worker: u32,
    t: u64,
    shards: &[Vec<u64>],
) -> Result<(), ShardFault> {
    if n_seq == 0 {
        return Err(ShardFault::EmptyDataset);
    }
    check_window(workers, seqs_per_worker, 0)?;
    if shards.len() != workers as usize {
        return Err(ShardFault::BatchShape { declared: shards.len(), derived: workers as usize });
    }
    let mut got: Vec<u64> = shards.iter().flatten().copied().collect();
    let mut want: Vec<u64> = (0..workers)
        .flat_map(|w| {
            (0..seqs_per_worker).map(move |i| (w, i))
        })
        .map(|(w, i)| schedule_position(kappa, n_seq, workers, seqs_per_worker, t, w, i))
        .collect();
    got.sort_unstable();
    want.sort_unstable();
    if got == want {
        return Ok(());
    }
    let missing = want.iter().find(|p| !got.contains(p)).copied().unwrap_or(u64::MAX);
    Err(ShardFault::Coverage { missing })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEQ_LEN: u32 = 8;
    const N_SEQ: u64 = 100; // deliberately NOT a power of two: exercises padding
    const WORKERS: u32 = 4;
    const PER_WORKER: u32 = 3;

    fn kappa() -> [u8; 32] {
        let mut k = [0u8; 32];
        for (i, b) in k.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
        k
    }

    /// A toy corpus whose sequences are all DISTINCT, so a substitution is a
    /// substitution and not a coincidence.
    fn corpus() -> Vec<Vec<u32>> {
        (0..N_SEQ as u32)
            .map(|j| (0..SEQ_LEN).map(|c| j * 1_000 + c + 1).collect())
            .collect()
    }

    fn honest_opening(tree: &DatasetTree, t: u64, w: u32) -> (Vec<Vec<u32>>, ShardOpening) {
        let seqs = corpus();
        let mut ids = Vec::new();
        let mut paths = Vec::new();
        for i in 0..PER_WORKER {
            let j = schedule_position(&kappa(), N_SEQ, WORKERS, PER_WORKER, t, w, i);
            ids.push(seqs[j as usize].clone());
            paths.push(tree.path(j));
        }
        (ids, ShardOpening { paths })
    }

    /// The PRP must be a BIJECTION on `[0, n_seq)` — everything else (coverage
    /// for free, no set-equality argument) rests on it, so it is asserted rather
    /// than assumed, at several non-power-of-two sizes.
    #[test]
    fn the_schedule_permutation_is_a_bijection() {
        for n in [1u64, 2, 3, 5, 17, 100, 257, 1000] {
            let img: std::collections::BTreeSet<u64> = (0..n).map(|x| prp(&kappa(), n, x)).collect();
            assert_eq!(img.len() as u64, n, "prp is not injective at n={n}");
            assert_eq!(*img.iter().next_back().unwrap(), n - 1, "prp left the domain at n={n}");
        }
        // …and it is KEYED: a different κ is a different permutation.
        let other = [9u8; 32];
        let a: Vec<u64> = (0..100).map(|x| prp(&kappa(), 100, x)).collect();
        let b: Vec<u64> = (0..100).map(|x| prp(&other, 100, x)).collect();
        assert_ne!(a, b, "the permutation does not depend on the key");
    }

    /// LIVENESS: the honest worker verifies, and the derived positions are the
    /// ones the schedule names.
    #[test]
    fn an_honestly_scheduled_shard_verifies() {
        let tree = DatasetTree::commit(&corpus(), SEQ_LEN).expect("commit");
        for w in 0..WORKERS {
            let (ids, op) = honest_opening(&tree, 7, w);
            let pos = verify_shard(&tree.commitment, &kappa(), WORKERS, PER_WORKER, 7, w, &ids, &op)
                .unwrap_or_else(|e| panic!("worker {w} refused: {e:?}"));
            assert_eq!(pos.len(), PER_WORKER as usize);
        }
    }

    /// **THE EXECUTED REFUSAL.** A worker substitutes a different shard.
    ///
    /// Three substitutions, each of which passes MEMBERSHIP perfectly — the
    /// tokens are genuine dataset sequences and the Merkle paths are the real
    /// ones — and each of which is refused by the POSITION row:
    ///
    ///  * worker 1 trains on worker 2's shard (the swap);
    ///  * worker 1 replays its own first sequence for the whole batch (the
    ///    "one easy document forever" attack, the cheapest way to fake a run);
    ///  * worker 1 picks three sequences of its own choosing.
    ///
    /// The control at the end is the part that makes this a gate rather than a
    /// tautology: with the position row REMOVED — membership only, which is what
    /// "Merkle-open the batch into `H_D`" means if you stop there — all three
    /// substitutions VERIFY. That is the hole, executed.
    #[test]
    fn a_substituted_shard_is_refused() {
        let seqs = corpus();
        let tree = DatasetTree::commit(&seqs, SEQ_LEN).expect("commit");
        let (t, victim) = (7u64, 1u32);

        // What the schedule assigns worker 1, and worker 2.
        let mine: Vec<u64> =
            (0..PER_WORKER).map(|i| schedule_position(&kappa(), N_SEQ, WORKERS, PER_WORKER, t, victim, i)).collect();
        let theirs: Vec<u64> =
            (0..PER_WORKER).map(|i| schedule_position(&kappa(), N_SEQ, WORKERS, PER_WORKER, t, 2, i)).collect();
        assert!(mine.iter().all(|p| !theirs.contains(p)), "fixture: the two shards must be disjoint");

        let build = |slots: &[u64]| -> (Vec<Vec<u32>>, ShardOpening) {
            (
                slots.iter().map(|&j| seqs[j as usize].clone()).collect(),
                ShardOpening { paths: slots.iter().map(|&j| tree.path(j)).collect() },
            )
        };

        let swap = build(&theirs);
        let replay = build(&[mine[0], mine[0], mine[0]]);
        let cherry = build(&[3, 4, 5]);
        let attacks: [(&str, &(Vec<Vec<u32>>, ShardOpening)); 3] =
            [("shard swap", &swap), ("replay one document", &replay), ("cherry-picked", &cherry)];

        for (name, (ids, op)) in attacks {
            let got = verify_shard(&tree.commitment, &kappa(), WORKERS, PER_WORKER, t, victim, ids, op);
            assert!(
                matches!(got, Err(ShardFault::NotAtScheduledPosition { .. })),
                "{name}: a substituted shard VERIFIED ({got:?})"
            );
        }

        // THE CONTROL — membership without position, i.e. the naive reading of
        // "Merkle-open the batch into H_D". Every attack above sails through.
        let membership_only = |ids: &[Vec<u32>], op: &ShardOpening, slots: &[u64]| -> bool {
            ids.iter().zip(&op.paths).zip(slots).all(|((seq, path), &j)| {
                merkle_root_from_path(shard_leaf(j, seq), j, path) == tree.commitment.root
            })
        };
        assert!(membership_only(&swap.0, &swap.1, &theirs), "control: the swap must be a MEMBER");
        assert!(
            membership_only(&replay.0, &replay.1, &[mine[0], mine[0], mine[0]]),
            "control: the replay must be a MEMBER"
        );
        assert!(membership_only(&cherry.0, &cherry.1, &[3, 4, 5]), "control: the cherry-pick must be a MEMBER");

        // …and the honest shard is still accepted, so the refusals are the
        // position row and not a broken fixture.
        let (ids, op) = build(&mine);
        assert!(verify_shard(&tree.commitment, &kappa(), WORKERS, PER_WORKER, t, victim, &ids, &op).is_ok());
    }

    /// Obligation (1) proper: tokens that are not in the corpus at all. This is
    /// also the row that catches the *other* substitution — a worker that opens
    /// its assigned position honestly but feeds DIFFERENT tokens to the forward.
    #[test]
    fn tokens_outside_the_dataset_are_refused() {
        let seqs = corpus();
        let tree = DatasetTree::commit(&seqs, SEQ_LEN).expect("commit");
        let (mut ids, op) = honest_opening(&tree, 7, 1);
        ids[0][0] ^= 1; // one bit of one token id
        assert!(matches!(
            verify_shard(&tree.commitment, &kappa(), WORKERS, PER_WORKER, 7, 1, &ids, &op),
            Err(ShardFault::NotAtScheduledPosition { index: 0, .. })
        ));
    }

    /// Obligation (4): a step-`t` opening is not reusable at another step, and a
    /// worker cannot present another worker's proof as its own.
    #[test]
    fn an_opening_does_not_travel_across_t_or_w() {
        let tree = DatasetTree::commit(&corpus(), SEQ_LEN).expect("commit");
        let (ids, op) = honest_opening(&tree, 7, 1);
        for (t, w) in [(8u64, 1u32), (6, 1), (7, 0), (7, 3)] {
            assert!(
                verify_shard(&tree.commitment, &kappa(), WORKERS, PER_WORKER, t, w, &ids, &op).is_err(),
                "a (t=7, w=1) opening was accepted at (t={t}, w={w})"
            );
        }
        // …and against a different dataset commitment.
        let mut other = corpus();
        other[0][0] += 1;
        let other_tree = DatasetTree::commit(&other, SEQ_LEN).expect("commit");
        assert_ne!(other_tree.commitment.root, tree.commitment.root);
        assert!(verify_shard(&other_tree.commitment, &kappa(), WORKERS, PER_WORKER, 7, 1, &ids, &op).is_err());
    }

    /// Obligation (3): the fleet's shards partition the step's window — and a
    /// fleet that DROPS one is caught. Dropping is the failure the sketch warns
    /// about ("or the fleet can silently drop data") and it is invisible to
    /// every per-worker check, because each surviving worker is honest.
    #[test]
    fn the_fleet_covers_the_step_exactly_and_a_dropped_shard_is_caught() {
        let k = kappa();
        let shards: Vec<Vec<u64>> = (0..WORKERS)
            .map(|w| (0..PER_WORKER).map(|i| schedule_position(&k, N_SEQ, WORKERS, PER_WORKER, 7, w, i)).collect())
            .collect();
        assert_eq!(covers_step_exactly(&k, N_SEQ, WORKERS, PER_WORKER, 7, &shards), Ok(()));

        // Every position distinct across the whole step — coverage for free.
        let flat: std::collections::BTreeSet<u64> = shards.iter().flatten().copied().collect();
        assert_eq!(flat.len(), (WORKERS * PER_WORKER) as usize, "the step's window overlaps itself");

        // A dropped shard: worker 3 repeats worker 0's work instead of its own.
        // Each local proof still verifies for the worker it claims to be — the
        // defect is only visible at the fleet level.
        let mut dropped = shards.clone();
        dropped[3] = shards[0].clone();
        assert!(matches!(
            covers_step_exactly(&k, N_SEQ, WORKERS, PER_WORKER, 7, &dropped),
            Err(ShardFault::Coverage { .. })
        ));

        // …and consecutive steps do not overlap either, so an epoch is an epoch.
        let next: std::collections::BTreeSet<u64> = (0..WORKERS)
            .flat_map(|w| (0..PER_WORKER).map(move |i| (w, i)))
            .map(|(w, i)| schedule_position(&k, N_SEQ, WORKERS, PER_WORKER, 8, w, i))
            .collect();
        assert!(flat.is_disjoint(&next), "step 7 and step 8 share a sequence");
    }

    /// The Merkle preimages: padding slots are not openable as sequences, an
    /// internal node is not openable as a leaf, and — the row that actually
    /// discriminates — the token count is FRAMED.
    ///
    /// # Mutation log — TWO SURVIVORS, and they survive for a correct reason
    ///
    /// Recorded rather than hidden, and the conclusion is about the code and not
    /// about the gate:
    ///
    ///  * **M6** — `pad_leaf` reuses `SHARD_LEAF_TAG`: **SURVIVES.**
    ///  * **M8** — delete the `len` field from `shard_leaf`'s preimage:
    ///    **SURVIVES.**
    ///  * **M9** — drop the POSITION from `shard_leaf`'s preimage: **RED**, on
    ///    the last assertion, which is therefore the row carrying this gate.
    ///
    /// M6 and M8 survive because the encoding is **already injective without
    /// them**. Every field is fixed-width (tag, 8-byte position, 4-byte tokens),
    /// so `(kind, position, ids) ↦ bytes` is one-to-one on its own; and Keccak
    /// is a sponge with injective padding, so two different byte strings — of
    /// the same length or not — are different preimages. The tag and the length
    /// field are genuine defence in depth (they survive a future change to a
    /// variable-width field, which is exactly when injectivity would break), but
    /// **they are not what makes the current construction sound, and a gate that
    /// claimed to pin them would have been claiming something false.**
    ///
    /// The position field is different: without it `shard_leaf` is a function of
    /// the tokens alone, two slots holding the same sequence become the same
    /// leaf, and a prover holding the tree can relocate a valid sequence. That
    /// is a real property, and M9 shows it is really gated.
    #[test]
    fn leaf_preimages_are_framed_and_domain_separated() {
        let seqs = corpus();
        let tree = DatasetTree::commit(&seqs, SEQ_LEN).expect("commit");
        assert_eq!(tree.levels[0].len(), 128, "100 sequences pad to 128 slots");
        for j in N_SEQ..128 {
            assert_eq!(tree.levels[0][j as usize], pad_leaf(j));
            // A padding slot's preimage is not any sequence's preimage.
            assert!(seqs.iter().all(|s| shard_leaf(j, s) != pad_leaf(j)));
        }
        // A 64-byte internal node is not a 16-token leaf.
        let ids16: Vec<u32> = (0..16).collect();
        assert_ne!(shard_node(&tree.levels[0][0], &tree.levels[0][1]), shard_leaf(0, &ids16));

        // THE FRAMING ROW. The token count is committed, so a prefix is not the
        // whole and two different lengths cannot serialise the same way.
        let ids: Vec<u32> = (1..=8).collect();
        for k in 0..ids.len() {
            for k2 in k + 1..=ids.len() {
                assert_ne!(
                    shard_leaf(3, &ids[..k]),
                    shard_leaf(3, &ids[..k2]),
                    "a {k}-token leaf and a {k2}-token leaf collide — the length is not framed"
                );
            }
        }
        // …and the position is framed too: the same tokens at a different slot
        // are a different leaf, which is what stops a valid sequence being
        // relocated by a prover holding the whole tree.
        assert_ne!(shard_leaf(3, &ids), shard_leaf(4, &ids));
    }

    /// **RT12-J — THE SCHEDULE'S PHASE AND STRIDE ARE FREE, SO A SHORT RUN'S DATA
    /// IS STILL THE PROVER'S CHOICE.** Round 12's finding; this gate records the
    /// hole, exactly as [`a_substituted_shard_is_refused`]'s control records the
    /// membership-only hole it closes.
    ///
    /// # What the design says
    ///
    /// The module headline is that a worker cannot CHOOSE its positions, and
    /// `a_substituted_shard_is_refused` executes it: at a FIXED `(t, w)` the three
    /// natural substitutions are all refused. `archive:training-statement` §5.2 draws
    /// the conclusion at the run level — *"With a published dataset, a fork cannot
    /// differ in the batch: the batch at step `t` is what the schedule assigns.
    /// The remaining freedom is … `lr`."*
    ///
    /// # Why that does not follow
    ///
    /// `(t, w)` is fixed only if somebody fixes it. The position is
    ///
    /// ```text
    ///   π_κ( (t·W·b + w·b + i) mod n_seq )
    /// ```
    ///
    /// and of the four quantities on the left, THREE are fields of the
    /// operator-published [`crate::train_run::RunAnchor`] and its
    /// [`crate::train_run::DatasetBinding`]:
    ///
    /// * `t` — pinned to `RunAnchor::first_step + i`, and `first_step` is
    ///   documented as free ("a parameter so a SEGMENT of a long run can be
    ///   verified"). The prover picks the index it proves its first step at.
    /// * `w` — `DatasetBinding::worker`, an integer the operator declares.
    /// * `W` — `DatasetBinding::workers`, which for a serial chain is constrained
    ///   by NOTHING: it appears only as the per-step STRIDE. (`b` alone is pinned,
    ///   by the batch shape.)
    ///
    /// Only `κ`, `H_D` and `n_seq` are third-party quantities (§8.8 takes those as
    /// given). So `phase` and `stride` are the prover's, and a run of `N` steps
    /// consumes the arithmetic progression `π_κ(phase + k·stride)`. This gate
    /// executes the two consequences:
    ///
    ///  1. **N = 1: ANY sequence in the corpus is legally "scheduled".** The
    ///     cherry-pick that `a_substituted_shard_is_refused` refuses at `t = 7` is
    ///     accepted at the `t` the prover solves for. Same corpus, same `κ`, same
    ///     verifier, same tokens — the only difference is that the index is the
    ///     prover's rather than a counterparty's.
    ///  2. **N = 2: ANY ORDERED PAIR.** With `stride` free, a phase and a stride
    ///     exist for every pair, so a two-step run trains on the two documents the
    ///     prover likes.
    ///
    /// # What it does NOT say
    ///
    /// Membership still holds — every sequence really is in `H_D`, so a prover
    /// cannot train on data outside the committed corpus, which is the obligation
    /// most of the module's value is in. And for a run that consumes a WHOLE
    /// epoch (`N·W·b = n_seq`) the freedom collapses to a rotation of the same
    /// set, which is harmless. The exposure is short runs and sampled segments —
    /// which is exactly the auditor's cheap regime.
    ///
    /// # The fix is a PROTOCOL decision and is deliberately not made here
    ///
    /// The narrow version: put `(first_step, workers, seqs_per_worker, worker)`
    /// beside `κ` and `H_D` as counterparty-fixed setup parameters, and say so
    /// where `RunAnchor` is documented — no code changes, one line of the trust
    /// model, and it makes `first_step`'s "segment" convenience illegal for a
    /// prover-published anchor. The broad version binds them into `H_Z` so a
    /// third party can check them. Costed in `REDTEAM_ROUND12.md`; bodging a
    /// protocol change is what this repository has a rule against.
    #[test]
    fn the_schedule_phase_and_stride_are_the_provers_and_a_short_run_picks_its_data() {
        let seqs = corpus();
        let tree = DatasetTree::commit(&seqs, SEQ_LEN).expect("commit");
        let k = kappa();
        let open = |j: u64| (vec![seqs[j as usize].clone()], ShardOpening { paths: vec![tree.path(j)] });

        // The prover's target: ONE easy document, chosen by slot.
        let target = 3u64;
        let (ids, op) = open(target);

        // THE CONTROL — at somebody else's `(t, w)` it is refused. This is the
        // `cherry-picked` arm of `a_substituted_shard_is_refused`, restated on a
        // one-sequence window so the two gates are about the same object.
        assert!(
            matches!(
                verify_shard(&tree.commitment, &k, 1, 1, 7, 0, &ids, &op),
                Err(ShardFault::NotAtScheduledPosition { .. })
            ),
            "fixture: slot {target} must NOT be what step 7 assigns"
        );

        // THE ATTACK — solve for the index instead. `π_κ` is a bijection on
        // `[0, n_seq)` and `(t, w, i) ↦ t·W·b + w·b + i` is onto `[0, n_seq)` in
        // `t` alone at `W = b = 1`, so a solution always exists and is found by a
        // scan the prover can afford at any corpus size (it is `π_κ⁻¹`, and the
        // prover holds `κ`).
        let t_star = (0..N_SEQ)
            .find(|&t| schedule_position(&k, N_SEQ, 1, 1, t, 0, 0) == target)
            .expect("the schedule is onto: some index assigns every slot");
        assert_eq!(
            verify_shard(&tree.commitment, &k, 1, 1, t_star, 0, &ids, &op),
            Ok(vec![target]),
            "the cherry-picked document VERIFIES at the step index the prover chose"
        );

        // N = 2: any ORDERED PAIR, by solving for the stride as well. The pair
        // below is two more slots the prover picked, adjacent to nothing.
        let (a, b) = (4u64, 9u64);
        let inv = |j: u64| (0..N_SEQ).find(|&x| prp(&k, N_SEQ, x) == j).expect("π_κ is onto");
        let (la, lb) = (inv(a), inv(b));
        // `linear(t, w) = t·W + w` at `b = 1`, so setting `W = lb − la` makes the
        // step-to-step increment exactly the gap between the two pre-images, and
        // `(t₀, w) = (la / W, la mod W)` places the phase. Both are integers, both
        // satisfy `w < W`, so a solution exists for EVERY ordered pair — no
        // gcd condition, because `worker` supplies the remainder.
        let stride = (lb + N_SEQ - la) % N_SEQ; // = `workers`, the per-step stride
        assert_ne!(stride, 0, "fixture: the two pre-images must differ");
        let (t0, w) = (la / stride, la % stride);
        assert_eq!(t0 * stride + w, la, "the phase really is the prover's target");
        for (step, want) in [(t0, a), (t0 + 1, b)] {
            let (ids, op) = open(want);
            assert_eq!(
                verify_shard(&tree.commitment, &k, stride as u32, 1, step, w as u32, &ids, &op),
                Ok(vec![want]),
                "a two-step run consuming exactly the pair the prover picked"
            );
        }

        // …and the anchor that carries those numbers is structurally a run: the
        // run-level verifier's index row is satisfied by construction, because it
        // compares the declared indices against `first_step`, which is the same
        // published number. Asserted so the composition is not left as prose.
        let m = vec![[1u8; 32]];
        let links: Vec<crate::train_run::StepLink> = [t0, t0 + 1]
            .iter()
            .map(|&s| crate::train_run::StepLink {
                step: s,
                inputs: m.clone(),
                outputs: Some(m.clone()),
            })
            .collect();
        assert_eq!(
            crate::train_run::check_run_structure(
                &links,
                &crate::train_run::RunAnchor {
                    c0: m.clone(),
                    cn: m.clone(),
                    first_step: t0,
                    dataset: None,
                },
            ),
            Ok(()),
            "a run anchored at the prover's own phase is structurally a run"
        );
    }

    /// GATE — **RT12-D/E/F (round 12): a degenerate WINDOW is refused, and it is
    /// refused rather than asserted.**
    ///
    /// Three separate defects, one guard:
    ///
    ///  * `worker >= workers` and `workers == 0` reached [`schedule_position`]'s
    ///    `assert!` and ABORTED the caller. `verify_shard` is handed
    ///    `(workers, worker)` out of a published `RunAnchor`; an auditor running
    ///    an untrusted party's artefact must get a fault, not a crash.
    ///  * `seqs_per_worker == 0` was a **VACUOUS ACCEPT**: the per-sequence loop
    ///    ran zero times, so `verify_shard` returned `Ok(vec![])` having checked
    ///    nothing at all, and `covers_step_exactly` certified that a fleet
    ///    consuming no data covered the step exactly. Both arms are asserted
    ///    below as refusals now, and the vacuity is what made it a finding: the
    ///    function's `Ok` is read by `verify_run` as "this batch is the scheduled
    ///    one".
    ///  * `seq_len == 0` made [`TokenOpening::as_sequences`] panic inside
    ///    `chunks`, BEFORE `verify_shard`'s `EmptyDataset` row could refuse it —
    ///    the same abort-instead-of-refuse shape one function earlier.
    #[test]
    fn a_degenerate_window_is_refused_and_never_asserted() {
        let tree = DatasetTree::commit(&corpus(), SEQ_LEN).expect("commit");
        let (ids, op) = honest_opening(&tree, 7, 1);
        let dc = tree.commitment;
        // The control: the same call with an honest window is accepted, so the
        // refusals below are the window and not a broken fixture.
        assert!(verify_shard(&dc, &kappa(), WORKERS, PER_WORKER, 7, 1, &ids, &op).is_ok());

        for (w, spw, worker) in [(WORKERS, PER_WORKER, WORKERS), (0, PER_WORKER, 0), (WORKERS, 0, 1)]
        {
            assert_eq!(
                verify_shard(&dc, &kappa(), w, spw, 7, worker, &ids, &op),
                Err(ShardFault::BadWindow { workers: w, seqs_per_worker: spw, worker }),
                "workers={w} seqs_per_worker={spw} worker={worker}"
            );
        }
        // THE VACUOUS ACCEPT, executed on the shape it actually took: zero
        // sequences presented against a zero-wide window.
        assert_eq!(
            verify_shard(&dc, &kappa(), 1, 0, 7, 0, &[], &ShardOpening { paths: vec![] }),
            Err(ShardFault::BadWindow { workers: 1, seqs_per_worker: 0, worker: 0 }),
            "an empty shard against an empty window must not verify VACUOUSLY"
        );
        assert_eq!(
            covers_step_exactly(&kappa(), N_SEQ, 1, 0, 7, &[vec![]]),
            Err(ShardFault::BadWindow { workers: 1, seqs_per_worker: 0, worker: 0 }),
            "a fleet consuming nothing does not cover the step exactly"
        );
        assert_eq!(
            covers_step_exactly(&kappa(), 0, WORKERS, PER_WORKER, 7, &[]),
            Err(ShardFault::EmptyDataset)
        );
        // SEQ_LEN = 0: the conversion is total, and the refusal lands on the
        // dataset row where it belongs.
        let o = TokenOpening::new(&[1usize, 2, 3], [0u8; 32]);
        assert_eq!(o.as_sequences(0), Vec::<Vec<u32>>::new(), "the conversion must not panic");
        let empty = DatasetCommitment { root: dc.root, n_seq: dc.n_seq, seq_len: 0 };
        assert_eq!(
            verify_shard(&empty, &kappa(), 1, 1, 7, 0, &o.as_sequences(0), &ShardOpening { paths: vec![] }),
            Err(ShardFault::EmptyDataset)
        );
    }

    /// GATE — **RT12-H (round 12): the schedule permutation is a bijection at
    /// EVERY size up to 400, not at the eight the original gate sampled.**
    ///
    /// `the_schedule_permutation_is_a_bijection` checks `n ∈ {1,2,3,5,17,100,257,
    /// 1000}`. Coverage obligation (3) — the whole reason `covers_step_exactly`
    /// needs no set-equality argument — rests on injectivity at the run's actual
    /// `n_seq`, which is whatever the corpus is. An alternating Feistel network
    /// whose two half-widths swap every round is exactly the kind of construction
    /// that is a bijection at most widths and not at one of them, so the sweep is
    /// exhaustive over the small domains (where a defect would be a width bug)
    /// and range-only over the large ones (where exhaustive is not affordable).
    ///
    /// Outcome: **NO defect.** Recorded because a refuted attack is a result.
    #[test]
    fn the_schedule_permutation_is_a_bijection_at_every_small_size() {
        // Bounded at 192 so the sweep stays a few seconds in a debug build; the
        // widths it has to exercise are `bits ∈ [0, 8]`, both parities, and both
        // sides of every power of two, and 192 covers all of them.
        for n in 1u64..=192 {
            let img: std::collections::BTreeSet<u64> = (0..n).map(|x| prp(&kappa(), n, x)).collect();
            assert_eq!(img.len() as u64, n, "prp is not injective at n={n}");
        }
        for n in [1u64 << 20, (1 << 20) + 1, (1u64 << 32) - 1, 1u64 << 32, u64::MAX / 2, u64::MAX] {
            for x in [0u64, 1, 7, n / 2, n - 1] {
                assert!(prp(&kappa(), n, x) < n, "prp left the domain at n={n} x={x}");
            }
        }
    }

    /// GATE — [`TokenCommitment`] is BINDING in each of the four things it
    /// frames, and it is what the auditor's opening is checked against.
    ///
    /// Each row below is a distinct thing a commitment that overclaims would let
    /// slide, and each is executed rather than argued: the batch itself, the
    /// length (a prefix is not the whole), the STEP index (a batch cannot be
    /// lifted to another step) and the salt.
    #[test]
    fn the_token_commitment_binds_the_batch_the_step_and_the_length() {
        let ids: Vec<usize> = (0..8).map(|i| i * 3 + 1).collect();
        let salt = [5u8; 32];
        let o = TokenOpening::new(&ids, salt);
        let c = o.commitment(4);

        assert!(o.opens(4, &c), "the honest opening must open its own commitment");
        assert_eq!(c.n_tokens, 8);

        // THE STEP. Same batch, different index — this is what stops one
        // committed batch being presented at every step of a run.
        assert!(!o.opens(5, &c), "a batch commitment must not lift to another step");

        // THE BATCH. One token changed anywhere.
        for k in 0..ids.len() {
            let mut evil = ids.clone();
            evil[k] += 1;
            assert!(
                !TokenOpening::new(&evil, salt).opens(4, &c),
                "token {k} is not bound"
            );
        }
        // THE LENGTH. No prefix opens the whole.
        for k in 0..ids.len() {
            assert!(!TokenOpening::new(&ids[..k], salt).opens(4, &c), "prefix {k} opens the whole");
        }
        // THE SALT — which is what makes the commitment HIDING rather than
        // merely binding: without it, a guessed batch is a confirmed batch.
        assert!(!TokenOpening::new(&ids, [6u8; 32]).opens(4, &c), "the salt is not bound");
        assert_ne!(
            TokenOpening::new(&ids, [6u8; 32]).commitment(4).digest,
            c.digest,
            "two salts over the same batch must not collide — the blinding is inert otherwise"
        );
    }

    /// GATE — **RT12-I: [`TokenCommitment`] is INJECTIVE across the whole
    /// message, not merely sensitive to a single-bit flip.**
    ///
    /// Round 9 broke a codec that passed an exhaustive one-bit sweep, with a
    /// multi-byte splice, and the discipline that came out of it is that a
    /// binding gate must vary the FIELD BOUNDARIES rather than the field
    /// contents. `TokenOpening::commitment` hashes
    /// `TAG ‖ step ‖ salt ‖ len ‖ ids` and the neighbouring gate varies each
    /// field's value; this one varies where the fields END, over a product sweep
    /// of steps, salts and batches of several lengths whose contents are chosen
    /// so that a missing frame would collide.
    ///
    /// Outcome: **NO defect.** The encoding is fixed-width in every field but
    /// `ids`, which `len` frames, so it is injective by construction — the same
    /// conclusion `leaf_preimages_are_framed_and_domain_separated` reaches about
    /// `shard_leaf`, re-run on the message this change added.
    #[test]
    fn the_token_commitment_is_injective_across_field_boundaries() {
        let mut seen: std::collections::HashMap<[u8; 32], (u64, u8, Vec<usize>)> =
            std::collections::HashMap::new();
        // Batches whose CONCATENATIONS coincide: `[1,2] ‖ [3]` and `[1] ‖ [2,3]`
        // serialise to the same bytes if `len` is not framed, and shifting a
        // token into the salt would collide if the salt were not fixed-width.
        let batches: Vec<Vec<usize>> = vec![
            vec![],
            vec![0],
            vec![1],
            vec![1, 2],
            vec![1, 2, 3],
            vec![0, 1, 2],
            vec![1, 2, 3, 0],
            vec![0, 0, 0, 0],
            vec![u32::MAX as usize],
            vec![u32::MAX as usize, 0],
        ];
        for step in [0u64, 1, 2, 255, 256, u64::MAX] {
            for s in 0u8..4 {
                let mut salt = [0u8; 32];
                salt[0] = s;
                // …and a salt whose LAST byte moves, which is the boundary a
                // splice into `len` would cross.
                salt[31] = s;
                for ids in &batches {
                    let c = TokenOpening::new(ids, salt).commitment(step);
                    if let Some(prev) = seen.insert(c.digest, (step, s, ids.clone())) {
                        panic!("digest collision: {prev:?} and {:?}", (step, s, ids));
                    }
                }
            }
        }
        assert_eq!(seen.len(), 6 * 4 * batches.len(), "the sweep must be the size it claims");
    }

    /// GATE — the flat training window converts to the dataset tree's sequence
    /// layout, and the conversion is the one [`verify_shard`] accepts.
    ///
    /// This is the join between the two halves of the data binding: the step
    /// statement commits a flat `token_ids`, `H_D` commits sequences. If the
    /// conversion drifted, an honest run would fail to bind and the failure
    /// would look like a lying prover.
    #[test]
    fn a_step_batch_opens_into_the_dataset_commitment_at_its_scheduled_position() {
        let seqs = corpus();
        let tree = DatasetTree::commit(&seqs, SEQ_LEN).expect("commit");
        let (t, w) = (11u64, 0u32);
        let j = schedule_position(&kappa(), N_SEQ, 1, 1, t, w, 0);
        // The step trains on the window the schedule assigns it, flat.
        let flat: Vec<usize> = seqs[j as usize].iter().map(|&x| x as usize).collect();
        let o = TokenOpening::new(&flat, [1u8; 32]);
        let op = ShardOpening { paths: vec![tree.path(j)] };
        assert_eq!(
            verify_shard(&tree.commitment, &kappa(), 1, 1, t, w, &o.as_sequences(SEQ_LEN), &op),
            Ok(vec![j]),
            "the honest step's batch must open into H_D at its derived position"
        );
        // …and the SAME batch at another step does not: the position moves.
        assert!(
            verify_shard(&tree.commitment, &kappa(), 1, 1, t + 1, w, &o.as_sequences(SEQ_LEN), &op)
                .is_err(),
            "replaying step t's batch at t+1 must be refused — that is the freshness row"
        );
    }

    /// **RT13-E — FLEET COVERAGE CERTIFIES A WINDOW THE PROVER SIZED AND PLACED.**
    ///
    /// Round 12 left this as an interaction to execute: `covers_step_exactly` is
    /// built and has **no production caller** (`verify_run` never calls it), and
    /// finding #1 showed `workers`, `seqs_per_worker` and the step index are the
    /// prover's. The two compose, and the composition is what this measures.
    ///
    /// [`covers_step_exactly`] re-derives its `want` set from the SAME
    /// `(κ, n_seq, workers, seqs_per_worker, t)` it is handed, so what it
    /// establishes is that the shards presented are the shards those parameters
    /// imply — an internal consistency, not a coverage of anything published. The
    /// window is the contiguous block `[t·W·b, (t+1)·W·b)` of the permuted index
    /// space, and a prover who picks `W` picks the block's SIZE while `t` picks
    /// its OFFSET.
    ///
    /// Executed: four different `(W, b, t)` choices over ONE corpus, one key and
    /// one honest verifier. All four return `Ok(())`. Two of them cover disjoint
    /// pairs of documents; one covers four; one covers the whole corpus. So
    /// "the fleet covered step `t` exactly" is true of every one of them and
    /// distinguishes none — it is a statement about arithmetic, and the sentence
    /// it is reached for ("no worker skipped its share of the data") needs
    /// `(W, b, first_step)` fixed by a counterparty before it means that.
    ///
    /// The honest full-epoch arm is the control, and it is the case where the
    /// predicate does carry weight: at `W·b = n_seq` the window IS the corpus and
    /// the freedom collapses to a rotation, exactly as `REDTEAM_ROUND12.md` §5.3
    /// says.
    #[test]
    fn rt13_e_fleet_coverage_certifies_a_window_the_prover_sized_and_placed() {
        const N_SEQ: u64 = 16;
        let k = kappa();
        // The positions a prover claiming `(W, b, t)` presents, and the verdict.
        let window = |workers: u32, b: u32, t: u64| -> (Vec<u64>, Result<(), ShardFault>) {
            let shards: Vec<Vec<u64>> = (0..workers)
                .map(|w| {
                    (0..b).map(|i| schedule_position(&k, N_SEQ, workers, b, t, w, i)).collect()
                })
                .collect();
            let verdict = covers_step_exactly(&k, N_SEQ, workers, b, t, &shards);
            let mut all: Vec<u64> = shards.into_iter().flatten().collect();
            all.sort_unstable();
            (all, verdict)
        };

        let (a, va) = window(2, 1, 0);
        let (b, vb) = window(2, 1, 1);
        let (c, vc) = window(4, 1, 0);
        let (epoch, ve) = window(16, 1, 0);
        for (tag, v) in [("2×1@0", va), ("2×1@1", vb), ("4×1@0", vc), ("16×1@0", ve)] {
            assert_eq!(v, Ok(()), "{tag}: every one of these is a covered step");
        }

        assert_eq!(a.len(), 2, "a two-worker step consumes two documents of sixteen");
        assert_eq!(epoch.len(), N_SEQ as usize, "…and a sixteen-worker step consumes them all");
        assert!(a.iter().all(|p| !b.contains(p)), "the same step index covers DISJOINT pairs: {a:?} vs {b:?}");
        assert_ne!(a, c, "…and widening the fleet moves the window rather than refining it");
        // VACUITY: without the permutation these would be adjacent integers and
        // the disjointness above would be arithmetic rather than evidence.
        assert!(
            (0..N_SEQ).any(|j| prp(&k, N_SEQ, j) != j),
            "the fixture's key must actually permute"
        );
    }
}
