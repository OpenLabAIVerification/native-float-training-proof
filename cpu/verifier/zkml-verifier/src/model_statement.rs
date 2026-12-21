//! Public model geometry, layer commitments, and dependency-free training wire codecs.

use crate::wire::{self, Reader, WireError};
use crate::{Fe, Root};

/// **The protocol's Ligero query count — the soundness parameter, as a
/// CONSTANT.**
///
/// Every production producer constructs through
/// [`zkml_reduction::hash_pcs::LigeroPcs::shipped`], which reads THIS constant,
/// so the prover's `T` and the floor `SoundInferenceStatement::shape_ok` holds
/// the wire value to are the same value by construction. They used to be two
/// numbers that agreed by coincidence, the literal `40` repeated at ~129 sites.
///
/// `T` is the per-opening soundness against a codeword far from the committed
/// message (rate-1/2 RS). This paragraph used to read "`T = 40` is about
/// `2^-40` … a proximity failure is caught by each column with probability
/// >= 1/2" — the `>= 1/2` is the CAPACITY figure and holds only under a
/// conjecture. What `T` actually buys, and why the constant is now 241, is
/// derived below.
///
/// # Why the clause is `>=` and not `==` — the policy, and its reasoning
///
/// `SoundInferenceStatement::pcs_queries` is prover-supplied and reaches
/// `LigeroPcs` unfiltered (`zkml_proto::verifier_boundary::verify_sound_inference`).
/// Before this constant the ONLY refusal anywhere was `queries == 0`, deep inside
/// `LigeroPcs::verify_{base,ext}` — so **`pcs_queries = 1` verified**: one
/// column, about `2^-1` soundness, from a proof file that passed every
/// structural screen an auditor had. The clause is
/// `pcs_queries >= MIN_PCS_QUERIES`, chosen over equality for three reasons:
///
/// 1. **It forbids the direction that hurts and permits the one that helps.** A
///    larger `T` is strictly more work for the prover — the query loop checks a
///    Merkle path and a codeword column per query against a root fixed before the
///    challenges — and strictly more evidence for the verifier. There is no
///    assignment `T > MIN_PCS_QUERIES` that helps a cheating prover, so refusing
///    it buys nothing and costs a future protocol revision a wire break.
///
///    Since 2026-08-31 `T` also selects the matrix SHAPE through
///    `zkml_reduction::hash_pcs::lc_split`, so it is worth saying why that does
///    not open a door: the verifier derives `lc` from the DECLARED `T` and the
///    public `n_vars`, and the commitment it checks was made at that shape. A
///    prover who declares a larger `T` gets more columns and shorter rows, and
///    must then serve every one of them against a root fixed before the
///    challenges. The per-query miss probability is a function of the RATE,
///    which `lc_split` does not touch.
/// 2. **Equality would invite deleting the field**, and the field is what makes
///    the parameter visible. An auditor reading a proof file today can see which
///    `T` it was produced under (`zkml_verify_file` prints it). A field pinned to
///    one legal value is a field the next refactor removes as redundant, and the
///    parameter goes back to being implicit in whatever the prover linked.
/// 3. **It changed no honest proof when it landed.** At the time, all 129 in-tree
///    `LigeroPcs` literals on this path were `40` and the floor was `40`, so the
///    clause was a no-op for every one of them — the property that made it safe
///    to land without a re-prove.
///
///    That is history, not a current fact: the floor is now `241` and `40` is
///    REFUSED. Production callers construct through `LigeroPcs::shipped()`
///    rather than writing a literal, which is what keeps the two in step.
///
/// The argument FOR equality — "two auditors should not be able to disagree about
/// the protocol" — is a compatibility argument, not a soundness one, and it is
/// already satisfied: the query count is not merely declared, it is *spent*
/// (`proof.cols.len() != self.queries` refuses any proof whose columns do not
/// match), so a statement claiming `T = 64` is only accepted alongside 64 real
/// openings.
///
/// # What this clause does NOT buy
///
/// It bounds the parameter; it does not make it the auditor's. An auditor who
/// wants `T = 80` must still supply its own `LigeroPcs`, because nothing here
/// stops a prover from writing `40` when the auditor's policy is higher. The
/// honest status stays "an auditor must supply its own" — see the module docs and
/// `archive:verifier-boundary`. This turns an unbounded prover choice into a
/// floor-bounded one, which is the difference between `2^-1` and the table below.
///
/// # HOW MANY BITS T = 40 ACTUALLY BUYS — and it is not 40
///
/// This paragraph used to end "the difference between `2^-1` and `2^-40`". The
/// `2^-40` is right about ONE of the two error terms and wrong about the binding
/// one, and `archive:soundness` §(b) prices the OTHER term and reaches a different
/// number. Neither document took the max. They are both correct and the answer
/// is the max, so it is stated here once:
///
/// **Term (B), consistency — the forged row-combination.** The prover commits an
/// honest interleaved codeword but sends `v' ≠ eq_rowᵀ·M`. Then
/// `encode(v') − encode(v)` is a NONZERO RS codeword, so it vanishes on at most
/// `m_cols − 1` of the `n_enc = 2·m_cols` positions and each query catches it with
/// probability `(m_cols + 1)/(2·m_cols) > 1/2`. Error `< 2^-T` = **`2^-40`**,
/// UNCONDITIONALLY — no proximity theorem, no conjecture, it is the MDS distance
/// of the code. This is exactly the attack
/// `zkml_reduction::hash_pcs::tests::rt13_f_the_query_set_can_be_ground_and_the_cost_is_exactly_the_exponent`
/// executes, and that test's own measured rate `((m_cols−1)/n_enc)^T` is this
/// term. It is also the CHEAP-TO-GRIND term: an attempt costs one absorb and `T`
/// squeezes, microseconds, no re-prove.
///
/// **Term (A), proximity — the committed matrix is not an interleaved codeword.**
/// Here the bound depends on which proximity theorem you are willing to assert,
/// and the code cannot choose for you. At rate ½ over `Radix2EvaluationDomain`:
///
/// | regime | per-query miss | T = 40 | T for `2^-100` |
/// |---|---|---|---|
/// | AHIV17 as proved (`e = d/3`) | 0.8333 | `2^-10.5` | 381 |
/// | unique-decoding radius `d/2` — **`archive:soundness` §(b)'s `(1−δ/2)^T`** | 0.75 | **`2^-16.6`** | **241** |
/// | Johnson / BCIKS20 proximity gap (`1−√ρ`) | 0.7071 | `2^-20.0` | 201 |
/// | up to capacity — **CONJECTURED**, and disproved for the WHIR variant | 0.5 | `2^-40.0` | 100 |
///
/// One caveat specific to THIS implementation: the combination is
/// `eq(z_row, ·)`, a TENSOR vector, not a uniform one. In the unique-decoding
/// row that is fine unconditionally — closeness is a polynomial condition of
/// degree ≤ `n_vars − lc` in `z_row`, so Schwartz–Zippel over `GF(p²)` costs
/// `≤ 2^-113`. The Johnson and capacity rows need a proximity-gap theorem for
/// TENSOR families, which is a stronger statement than the uniform one they cite.
///
/// **So a shipped `.zkp` at T = 40 carries `max(2^-40, 2^-16.6)` = `2^-16.6`,
/// about 17 bits, conjecture-free.** Term (A) is grinding-limited by the cost of
/// a full re-prove (hours) rather than microseconds, which is the only reason 17
/// bits has not been a live break; it is not a reason to keep it.
///
/// **The fix is nearly free and it is not a byte tax.** `T` does not touch
/// commit (MEASURED flat, 0.42–0.53 s at `T ∈ {40,…,241}`, `n_vars = 23`) and
/// barely touches open; it costs bytes and verify only. And bytes scale as `√T`,
/// not `T`, once the row/column split is re-optimised with it — which is why
/// [`zkml_reduction::hash_pcs::lc_split`] is a function of `(n_vars, T)` and not
/// of `n_vars` alone. MEASURED at `n_vars = 23`:
///
/// | T | bits, conjecture-free | optimal-split bytes | vs the OLD (T=40, `lc = n/2`) |
/// |---|---|---|---|
/// | 40 | 16.6 | 441 106 | **0.33×** |
/// | 60 | 24.9 | 529 340 | 0.39× |
/// | 100 | 41.5 | 705 003 | **0.52×** |
/// | **241** | **100.0** | **1 097 155** | **0.81×** |
///
/// # WHAT THIS CONSTANT IS NOW — 342, AND THE EXTRA 101 ARE THE HIDING PAD
///
/// **`T = 342`, and a shipped `.zkp` carries `2^-100`, conjecture-free, WITH a
/// hiding pad six openings wide.** The pad
/// (`zkml_reduction::hash_pcs::pad_len`) is what closes the Ligero
/// queried-column channel — without it ~24 honest proofs recover the attention
/// projections bit-exactly and 754 recover the unembedding, and no amount of
/// committed-argument work touches that. It is spent on the code's RATE,
/// `rho = (m_cols + pad)/n_enc` instead of `1/2`, and term (A) is `(1+rho)/2`
/// per query — so the same `T` buys fewer bits once the pad is there.
///
/// The pad is `K*T` and not `T` because a commitment in this tree is opened up
/// to FIVE times per proof, not once
/// (`zkml_reduction::hash_pcs::K_MAX_OPENINGS` carries the measurement and the
/// `K = 6` derivation). `342` is the smallest `T` clearing `2^-100` at every
/// shipped width under that pad, and the relationship is NOT monotone in `K`:
/// `K = 5` would need `T = 410`, because demanding room for a wider pad forces
/// `lc_split` up a notch and buys a better rate.
///
/// # WHY THE FLOOR MOVES WITH THE PROVER'S `T`, and does not merely allow it
///
/// `pcs_queries` is prover-written and reaches `LigeroPcs` unfiltered
/// (`zkml_proto::verifier_boundary::verify_sound_inference`). While this floor
/// was 241 and `LigeroPcs::shipped()` branched on the hiding flag, a prover
/// could declare `241`, ship a PADDED proof, and an auditor computing the same
/// pad accepted **93.27 bits under a floor promising 100**. `shipped()` no
/// longer branches and this constant is the single number both sides use, which
/// is the drift that constructor exists to prevent.
///
/// **The `>=` policy survives the pad, and it had to be re-checked.** Reason 1
/// above says no `T` above the floor helps a cheating prover; under a pad that
/// is not obvious, because `pad = min(K*T, m_cols/2)` GROWS with `T` and pushes
/// `rho` up. `zkml_reduction::hash_pcs::tests::the_query_floor_is_the_worst_case_under_the_pad`
/// sweeps `T` from the floor to 4096 at every shipped width and asserts the
/// minimum is at the floor.
///
/// It was `40` until 2026-08-31 (17 bits) and `241` until 2026-09-05. **`T` and
/// `lc_split` must move together**: `lc_split` reads this `T`, so raising `T`
/// while pinning the split to `n_vars / 2` would be the linear byte tax that
/// made this look unaffordable for as long as it did.
///
/// COST, against `T = 241` unpadded, summed over the six shipped widths:
/// opening bytes **1.185x**, verify work (`T*(m_cols+pad)` Horner) **2.709x**.
pub const MIN_PCS_QUERIES: usize = 342;

/// **The ceiling on any `log2` dimension a statement may declare.**
///
/// Found by the 2026-08-05 statement sweep, and it is not hypothetical: [`Dims`]
/// and [`RopeStatement`] carry raw `usize` exponents that
/// `zkml_proto::verifier_boundary::verify_sound_inference` turns into
/// ALLOCATIONS before the reduction starts — it recomputes the RoPE cos/sin
/// tables (`2^(n_seq_vars + n_dim_vars)` field elements each) from these
/// integers alone. (The causal mask used to be a second such allocation; it is
/// now evaluated in closed form and no table is built at all.)
///
/// Two things went wrong without a bound. Both were EXECUTED against the real
/// `zkml_verify_file` binary, on an otherwise-honest 83 501-byte proof file with
/// ONE integer changed:
///
/// * **Unbounded allocation.** `rope.n_seq_vars: 2 -> 32` produced
///   `memory allocation of 137438953472 bytes failed` — a 128 GiB request out of
///   an 83 KB file. At `26` the process reached 3.14 GiB RSS before a cgroup cap
///   stopped it. `zkml_verify_file`'s stated contract is that a malformed file is
///   "a REFUSAL, not a crash… not an allocation", and `wire::Reader`'s OOM guard
///   enforces exactly that for LENGTH PREFIXES. It cannot see this one, because
///   the size is DERIVED from a small integer rather than read as a prefix.
///   The original measurements are recorded in commit `f53a425e`.
/// * **A shift overflow in the screen itself.** `SoundInferenceStatement::shape_ok`
///   computes `1usize << d.n_s_vars`. At `n_s_vars >= 64` that is a panic in any
///   debug build (`attempt to shift left with overflow`, measured) and a SILENT
///   MASK in release — `n_s_vars = 64` quietly becomes `s = 1`, so the arity guard
///   whose entire job is to stop a truncating `zip` starts checking the wrong
///   arity. The reduction refuses those statements anyway today; that is luck, and
///   the guard exists precisely so it does not have to be.
///
/// # Why 24
///
/// The smallest round ceiling with real headroom over the largest instance this
/// repository proves. Llama-3.2-1B: `n_vocab_vars = 17` (128 256),
/// `n_ff_vars = 13` (8 192), `n_model_vars = 11` (2 048), `n_s_vars <= 11`,
/// `n_dim_vars = 6` (64) — so 24 is 128x the largest single dimension, and the
/// RoPE sum clause (`n_seq_vars + n_dim_vars <= MAX_LOG2_DIM`) is 128x the real
/// `11 + 6 = 17`. It caps the auditor's derived-table allocation at 2^24 elements
/// (134 MiB per table) instead of at whatever a `u64` can name.
///
/// # What kind of bound this is
///
/// LIVENESS and robustness, NOT soundness: a hostile value above the ceiling was
/// already refused downstream wherever it did not crash or allocate first. The
/// property restored is the one `zkml_verify_file` advertises — every well-framed
/// file gets a verdict, and no file gets to choose how much memory the auditor
/// spends reaching it.
///
/// # The tighter clause this does NOT make
///
/// `rope.n_seq_vars` and `rope.n_dim_vars` are, on every path in the tree today,
/// just `dims.n_s_vars` and `dims.n_dim_vars` again (`RopeConfig::llama(n_seq_vars,
/// n_head_vars, _)`). EQUALITY would therefore be strictly stronger than this
/// ceiling and would delete two free parameters outright. It is deliberately not
/// taken here: `llama_mixed::decode_rope_cfg(pos)` exists for incremental decode
/// and was not audited in this pass, and enshrining an invariant this sweep did
/// not verify is the exact move that produced `LayerLeafFracs`. Left as a named
/// follow-up rather than a silent assumption.
pub const MAX_LOG2_DIM: usize = 24;

/// Shapes, as `log2` variable counts — the same convention the prover crate uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Dims {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
    pub n_dim_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub n_vocab_vars: usize,
}

/// Which RoPE tables the layers must have used. The tables themselves are
/// DERIVED from this, never carried.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct RopeStatement {
    pub n_seq_vars: usize,
    pub n_dim_vars: usize,
    pub q_base: usize,
    pub theta_base: f64,
    /// `Some((factor, low_freq_factor, high_freq_factor, original_max_position))`
    /// for the Llama-3.x frequency remap; `None` for plain RoPE.
    pub llama3_scaling: Option<(f64, f64, f64, usize)>,
    /// Discriminant of the prover crate's `RopeTableFormat`, so a format swap
    /// cannot pass silently through the boundary.
    pub table_format: u8,
}

/// The exponents of one layer's PUBLIC WEIGHTS, read off their format.
///
/// (I): these describe the model, which both parties are assumed to know. They
/// are the ground truth `validate_exponent_rows` recomputes the DECLARED
/// exponents against, so getting them from the prover would make that validation
/// circular — an auditor must read them off its own copy of the weights.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct LeafFracs {
    pub wq: Vec<u32>,
    pub wo: Vec<u32>,
    pub wk: Vec<u32>,
    pub wv: Vec<u32>,
    pub gate: u32,
    pub up: u32,
    pub down: u32,
}

/// The exponents the PROVER declares for one layer's intermediate buffers.
///
/// (I) once validated: every field here is recomputed by
/// `resident::model::sound::validate_exponent_rows` from [`LeafFracs`], the row
/// scales and the dims, by EQUALITY — except `mlp.h` and `layer.x3`, which are
/// bounds. Absorbed into the transcript as a ledger before the first challenge,
/// so a disagreement diverges Fiat-Shamir rather than being caught downstream.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct DeclaredFracs {
    pub x: u32,
    pub n1: u32,
    pub v_pre: u32,
    pub rope_out: u32,
    pub attn: u32,
    /// THE REQUANT DOMAIN (`REQUANT_REVEAL.md` §8). `Some(avn_frac)` iff the block
    /// requanted `av` at `S × d_head` rather than `U = av·Wo` at `S × d_model`;
    /// `None` is the `U` domain and takes no ledger row at all. Recomputed by
    /// `validate_exponent_rows`, which then derives `attn` off it — so the domain
    /// is a CONCLUSION of the exponent algebra, not a flag the auditor is handed.
    pub avn: Option<u32>,
    pub num: Vec<u32>,
    pub xc: u32,
    /// `(normed_frac, normed_op_frac)` of the input operand edge; `None` when off.
    pub normed_edge: Option<(u32, u32)>,
    pub gate: u32,
    pub h: u32,
    pub h_op: u32,
    pub h_s: u32,
    pub h_op_block: usize,
    pub out: u32,
    pub x3: u32,
}

/// The public SiLU table with FP8 outputs.
pub const SILU_FORMAT_FP8: u8 = 0;
/// The public SiLU table with BF16 outputs (`ZKML_SILU_BF16`).
pub const SILU_FORMAT_BF16: u8 = 1;

/// How the SiLU gather bins its input. Two public integers; this is the DATA the
/// `&dyn Fn(B) -> B` closure closed over, and replacing the closure with it is
/// what lets the SiLU statement cross a wire at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct SiluIndex {
    pub gate_frac: u32,
    /// The input operand edge's per-tensor scale shift; `0` when the edge is off.
    /// Validated as `mlp.normed - mlp.normed_op` by the exponent validator.
    pub gate_shift: i64,
}

/// Every committed weight of one layer, as Merkle roots.
///
/// This is the whole of what the verifier read out of `LayerCommitted`: the
/// prover crate's type additionally owns a `LigeroProverState` (the full encoded
/// codeword AND the message, i.e. the weights) and a `DeviceResident` GPU handle
/// per weight. Neither is nameable here.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct LayerRoots {
    pub wq: Vec<Root>,
    pub wo: Vec<Root>,
    pub wk: Vec<Root>,
    pub wv: Vec<Root>,
    pub gate: Root,
    pub up: Root,
    pub down: Root,
}

pub(crate) fn put_fev(w: &mut Vec<u8>, v: &[Fe]) {
    wire::put_vec(w, v, |w, x| wire::put_u64(w, *x));
}
pub(crate) fn get_fev(r: &mut Reader<'_>) -> Result<Vec<Fe>, WireError> {
    r.vec(|r| r.u64())
}
pub(crate) fn put_u32v(w: &mut Vec<u8>, v: &[u32]) {
    wire::put_vec(w, v, |w, x| wire::put_u32(w, *x));
}
pub(crate) fn get_u32v(r: &mut Reader<'_>) -> Result<Vec<u32>, WireError> {
    r.vec(|r| r.u32())
}

impl Dims {
    pub(crate) fn put(&self, w: &mut Vec<u8>) {
        for v in [
            self.n_s_vars,
            self.n_model_vars,
            self.n_ff_vars,
            self.n_dim_vars,
            self.n_q_heads,
            self.n_kv_heads,
            self.n_vocab_vars,
        ] {
            wire::put_usize(w, v);
        }
    }
    pub(crate) fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(Dims {
            n_s_vars: r.usize()?,
            n_model_vars: r.usize()?,
            n_ff_vars: r.usize()?,
            n_dim_vars: r.usize()?,
            n_q_heads: r.usize()?,
            n_kv_heads: r.usize()?,
            n_vocab_vars: r.usize()?,
        })
    }
}

impl RopeStatement {
    pub(crate) fn put(&self, w: &mut Vec<u8>) {
        wire::put_usize(w, self.n_seq_vars);
        wire::put_usize(w, self.n_dim_vars);
        wire::put_usize(w, self.q_base);
        wire::put_f64(w, self.theta_base);
        wire::put_opt(w, &self.llama3_scaling, |w, (a, b, c, d)| {
            wire::put_f64(w, *a);
            wire::put_f64(w, *b);
            wire::put_f64(w, *c);
            wire::put_usize(w, *d);
        });
        wire::put_u8(w, self.table_format);
    }
    pub(crate) fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(RopeStatement {
            n_seq_vars: r.usize()?,
            n_dim_vars: r.usize()?,
            q_base: r.usize()?,
            theta_base: r.f64()?,
            llama3_scaling: r.opt(|r| Ok((r.f64()?, r.f64()?, r.f64()?, r.usize()?)))?,
            table_format: r.u8()?,
        })
    }
}

impl LeafFracs {
    pub(crate) fn put(&self, w: &mut Vec<u8>) {
        put_u32v(w, &self.wq);
        put_u32v(w, &self.wo);
        put_u32v(w, &self.wk);
        put_u32v(w, &self.wv);
        wire::put_u32(w, self.gate);
        wire::put_u32(w, self.up);
        wire::put_u32(w, self.down);
    }
    pub(crate) fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(LeafFracs {
            wq: get_u32v(r)?,
            wo: get_u32v(r)?,
            wk: get_u32v(r)?,
            wv: get_u32v(r)?,
            gate: r.u32()?,
            up: r.u32()?,
            down: r.u32()?,
        })
    }
}

impl DeclaredFracs {
    pub(crate) fn put(&self, w: &mut Vec<u8>) {
        for v in [self.x, self.n1, self.v_pre, self.rope_out, self.attn] {
            wire::put_u32(w, v);
        }
        wire::put_opt(w, &self.avn, |w, v| wire::put_u32(w, *v));
        put_u32v(w, &self.num);
        wire::put_u32(w, self.xc);
        wire::put_opt(w, &self.normed_edge, |w, (a, b)| {
            wire::put_u32(w, *a);
            wire::put_u32(w, *b);
        });
        for v in [self.gate, self.h, self.h_op, self.h_s] {
            wire::put_u32(w, v);
        }
        wire::put_usize(w, self.h_op_block);
        wire::put_u32(w, self.out);
        wire::put_u32(w, self.x3);
    }
    pub(crate) fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(DeclaredFracs {
            x: r.u32()?,
            n1: r.u32()?,
            v_pre: r.u32()?,
            rope_out: r.u32()?,
            attn: r.u32()?,
            avn: r.opt(|r| r.u32())?,
            num: get_u32v(r)?,
            xc: r.u32()?,
            normed_edge: r.opt(|r| Ok((r.u32()?, r.u32()?)))?,
            gate: r.u32()?,
            h: r.u32()?,
            h_op: r.u32()?,
            h_s: r.u32()?,
            h_op_block: r.usize()?,
            out: r.u32()?,
            x3: r.u32()?,
        })
    }
}

impl LayerRoots {
    pub(crate) fn put(&self, w: &mut Vec<u8>) {
        for v in [&self.wq, &self.wo, &self.wk, &self.wv] {
            wire::put_vec(w, v, |w, x| wire::put_arr32(w, x));
        }
        wire::put_arr32(w, &self.gate);
        wire::put_arr32(w, &self.up);
        wire::put_arr32(w, &self.down);
    }
    pub(crate) fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(LayerRoots {
            wq: r.vec(|r| r.arr32())?,
            wo: r.vec(|r| r.arr32())?,
            wk: r.vec(|r| r.arr32())?,
            wv: r.vec(|r| r.arr32())?,
            gate: r.arr32()?,
            up: r.arr32()?,
            down: r.arr32()?,
        })
    }
}
