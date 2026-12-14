//! Module M: the MLP half and tail as one `Half` (F1 and F2: fracs are declared).
//!
//! Order: xc (A's x2 cast words) -> rmsnorm -> normed edge -> gate and up GEMMs ->
//! SiLU (H's `plan_silu`) -> Hadamard -> h edge -> down GEMM -> out check -> tail.
//! Weights are read from the WeightSet as field-word regions (`w.gate_f`,
//! `w.up_f`, `w.down_f`): a missing one refuses by name.

use super::arena::{Alloc, Elem, Region};
use super::attn::{GemmOp, RmsnormOp};
use super::capture::Field;
use super::mlp::{self, HEdgeCfg};
use super::mlpk;
use super::refusal::RefusalWords;
use super::step::{Half, HalfOut, Op, PlanIo, RunErr, StepCx};
use super::tail::{self, TailCfg};

/// Names of the weight regions M reads (field words, `scaled_weight_field`).
pub const W_GATE: &str = "w.gate";
pub const W_UP: &str = "w.up";
pub const W_DOWN: &str = "w.down";

/// Name of the public 256-word SiLU table region (H uploads it).
pub const SILU_TAB: &str = "silu_tab";

/// Public numbers of one MLP half call (from the F0 ledger, the leaf reads and
/// the weight scales; no device value).
pub struct MlpCfg {
    pub rows: usize,
    pub dmodel: usize,
    pub dff: usize,
    /// Gate frac and gate shift of the SiLU index (public ledger values).
    pub gate_frac: u32,
    pub gate_shift: i64,
    /// Frac of the normed buffer and the declared operand frac of its edge.
    pub normed_frac: u32,
    pub normed_op_frac: Option<u32>,
    /// h edge: block, analytic frac, declared h_op frac, down mantissa bits.
    pub h_block: usize,
    pub h_analytic: u32,
    pub h_declared_op: Option<u32>,
    pub down_bits: u32,
    /// Down weight frac and the declared out frac.
    pub s_down: u32,
    pub out_declared: Option<u32>,
    /// Tail: out cast fracs, x3 analytic frac and mode, declared x3 frac.
    pub out_wide: u32,
    pub out_target: u32,
    pub x3_analytic: u32,
    pub x3_committed: bool,
    pub x3_declared: u32,
}

impl MlpCfg {
    /// Fills the ledger-derived numbers from `declared` (F1 and F2: `known`; the
    /// declared-value checks are on only then). `x2_frac` is the attention output
    /// frac, `x3_committed` the `bf16_cast_committed` mode of x3.
    #[allow(clippy::too_many_arguments)]
    pub fn from_declared(
        d: &super::capture::Fracs,
        rows: usize,
        dmodel: usize,
        dff: usize,
        h_block: usize,
        down_bits: u32,
        s_down: u32,
        x2_frac: u32,
        x3_committed: bool,
    ) -> MlpCfg {
        let k = d.known;
        MlpCfg {
            rows,
            dmodel,
            dff,
            gate_frac: d.gate,
            gate_shift: d.sigma,
            normed_frac: d.normed,
            normed_op_frac: k.then_some(d.normed_op),
            h_block,
            h_analytic: d.h,
            h_declared_op: k.then_some(d.h_op),
            down_bits,
            s_down,
            out_declared: k.then_some(d.out),
            out_wide: d.out_wide,
            out_target: d.out_target,
            x3_analytic: x2_frac.max(d.out_c),
            x3_committed,
            x3_declared: d.x3,
        }
    }
}

pub struct MlpHalf {
    pub cfg: MlpCfg,
}

struct MulOp {
    a: Region,
    b: Region,
    out: Region,
    n: usize,
}

impl Op for MulOp {
    fn name(&self) -> &'static str {
        "mlp.hadamard"
    }

    fn run(&self, cx: &StepCx) -> Result<(), RunErr> {
        mlpk::set_stream(cx.stream.raw());
        // SAFETY: the plan sized the three regions at n words.
        unsafe { mlpk::mul(self.a.dev_ptr() as *const u64, self.b.dev_ptr() as *const u64, self.n, self.out.dev_ptr() as *mut u64) }
            .map_err(|e| RunErr::Refused(format!("mlp.hadamard: {e:?}")))
    }

    fn outputs(&self) -> Vec<(Field, usize)> {
        vec![(Field::H, 0)]
    }
}

/// FWD5's rmsnorm op with the MLP capture field (its own `outputs` names `N1Wide`).
struct NormedRms(RmsnormOp);

impl Op for NormedRms {
    fn name(&self) -> &'static str {
        "mlp.normed.rmsnorm(b)"
    }

    fn run(&self, cx: &StepCx) -> Result<(), RunErr> {
        self.0.run(cx)
    }

    fn outputs(&self) -> Vec<(Field, usize)> {
        vec![(Field::Normed, 0)]
    }
}

fn put(io: &mut PlanIo, f: Field, r: Region) -> Result<(), RunErr> {
    if f.needed_in(io.cap.phase) {
        io.cap.put(f, 0, r).map_err(|e| RunErr::Refused(format!("mlp capture: {e}")))?;
    }
    Ok(())
}

impl Half for MlpHalf {
    fn name(&self) -> &'static str {
        "mlp"
    }

    fn plan(&mut self, a: &mut dyn Alloc, io: &mut PlanIo, x_in: Region) -> Result<HalfOut, RunErr> {
        let c = &self.cfg;
        let (rows, dm, dff) = (c.rows, c.dmodel, c.dff);
        let refusal: RefusalWords = io.refusal;
        let scalars = io.scalars;
        let mut ops: Vec<Box<dyn Op>> = Vec::new();
        // xc: A's bf16 x2 cast words (M1: the MLP input cast is the x2 cast)
        let xc = io.cap.get(Field::X2, 0).map_err(|e| RunErr::Refused(format!("mlp: {e}")))?;
        put(io, Field::Xc, xc)?;
        // normed = rmsnorm(xc, rf)
        let normed = a.alloc_secret("mlp.normed", rows * dm, Elem::Gl64)?;
        ops.push(Box::new(NormedRms(RmsnormOp { x: xc, out: normed, rf: io.input.row_scale_n2.to_vec(), rows, cols: dm })));
        put(io, Field::Normed, normed)?;
        // normed edge
        let (nops, nedge) = mlp::plan_normed_edge(a, refusal, scalars, normed, rows * dm, c.normed_frac, c.normed_op_frac)?;
        ops.extend(nops);
        put(io, Field::NormedOp, nedge.op)?;
        put(io, Field::NormedQ, nedge.q)?;
        // gate and up
        let wg = io.wset.get(W_GATE)?;
        let wu = io.wset.get(W_UP)?;
        let wd = io.wset.get(W_DOWN)?;
        let gate = a.alloc_secret("mlp.gate", rows * dff, Elem::Gl64)?;
        let up = a.alloc_secret("mlp.up", rows * dff, Elem::Gl64)?;
        ops.push(Box::new(GemmOp { name: "mlp.gate(b)", a: nedge.op, b: wg, out: gate, s_a: None, s_b: None, m: rows, k: dm, n: dff, field: Some((Field::Gate, 0)) }));
        ops.push(Box::new(GemmOp { name: "mlp.up(b)", a: nedge.op, b: wu, out: up, s_a: None, s_b: None, m: rows, k: dm, n: dff, field: Some((Field::Up, 0)) }));
        put(io, Field::Gate, gate)?;
        put(io, Field::Up, up)?;
        // SiLU (H) and the Hadamard product
        let table = io.wset.get(SILU_TAB)?;
        let (sop, silu) = super::silu::plan_silu(a, "mlp.silu", gate, table, c.gate_frac, c.gate_shift, Some((Field::Silu, 0)))?;
        ops.push(sop);
        put(io, Field::Silu, silu)?;
        let h = a.alloc_secret("mlp.h", rows * dff, Elem::Gl64)?;
        ops.push(Box::new(MulOp { a: silu, b: up, out: h, n: rows * dff }));
        put(io, Field::H, h)?;
        // h edge
        let cfg = HEdgeCfg { n: rows * dff, block: c.h_block, contract: dff, analytic: c.h_analytic, declared_h_op: c.h_declared_op, down_bits: c.down_bits };
        let (hops, hedge) = mlp::plan_h_edge(a, refusal, scalars, h, cfg)?;
        ops.extend(hops);
        put(io, Field::HOp, hedge.h_op)?;
        put(io, Field::HQ, hedge.h_q)?;
        // down GEMM and the out check
        let out = a.alloc_secret("mlp.out", rows * dm, Elem::Gl64)?;
        ops.push(Box::new(GemmOp { name: "mlp.down(b)", a: hedge.h_op, b: wd, out, s_a: None, s_b: None, m: rows, k: dff, n: dm, field: Some((Field::Out, 0)) }));
        put(io, Field::Out, out)?;
        ops.extend(mlp::plan_out_check(a, refusal, scalars, &hedge, out, rows * dm, c.s_down, c.out_declared)?);
        // tail: x3 = x_in + out_c; x_in is A's CAST x2 (bf16-grid words, the Field::X2 region)
        let tcfg = TailCfg { n: rows * dm, out_wide: c.out_wide, out_target: c.out_target, x3_analytic: c.x3_analytic, x3_committed: c.x3_committed, x3_declared: c.x3_declared };
        let (tops, t) = tail::plan_tail(a, refusal, scalars, x_in, out, tcfg)?;
        ops.extend(tops);
        put(io, Field::OutC, t.out_c)?;
        put(io, Field::X3Wide, t.x3)?;
        put(io, Field::OutCQ, t.out_c_q)?;
        put(io, Field::X3Q, t.x3c_q)?;
        Ok(HalfOut { ops, x_out: t.x3c })
    }
}
