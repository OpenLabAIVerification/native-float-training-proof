//! The SiLU gather op: `out[i] = table[silu_index(gate[i])]` on arena regions.
//!
//! Open profile only (R-SC5: the kernel branches on the gate value and reads the
//! table at a gate-derived index). `plan_silu` refuses any other profile by name.
//! Enqueue-only on the step stream: no allocation, no sync.

use super::arena::{Alloc, Elem, Region};
use super::step::{Op, RunErr, StepCx};
use super::Field;
use crate::gpu_ntt::{silu_gather_dst, silu_params, SiluParams};

pub const TABLE_LEN: usize = 256;

pub struct SiluGatherOp {
    gate: Region,
    table: Region,
    out: Region,
    q: SiluParams,
    field: Option<(Field, usize)>,
}

/// Allocate `out` (same length as `gate`) and build the op. `table` is the
/// public 256-word SiLU output table. `field` names the capture slot the
/// compare gate reads after the op (`Field::Silu`).
pub fn plan_silu(
    a: &mut dyn Alloc,
    name: &'static str,
    gate: Region,
    table: Region,
    gate_frac: u32,
    gate_shift: i64,
    field: Option<(Field, usize)>,
) -> Result<(Box<dyn Op>, Region), RunErr> {
    crate::resident::model::faithful_inference::silu_fused_allowed().map_err(RunErr::Refused)?;
    if table.len != TABLE_LEN || table.elem != Elem::Gl64 || gate.elem != Elem::Gl64 {
        return Err(RunErr::Refused("fwdmod.silu: table must be 256 Gl64 words and gate Gl64".to_string()));
    }
    let out = a.alloc_secret(name, gate.len, Elem::Gl64)?;
    let q = silu_params(gate_frac, gate_shift);
    Ok((Box::new(SiluGatherOp { gate, table, out, q, field }), out))
}

impl Op for SiluGatherOp {
    fn name(&self) -> &'static str {
        "mlp.silu.gather"
    }
    fn run(&self, cx: &StepCx) -> Result<(), RunErr> {
        // SAFETY: the regions lie in the live arena and have the sizes checked at plan.
        let rc = unsafe {
            silu_gather_dst(self.gate.ptr, self.table.ptr, self.out.ptr, TABLE_LEN, self.gate.len, self.q, cx.stream.raw())
        };
        if rc != 0 {
            return Err(RunErr::Op { op: "mlp.silu.gather", rc });
        }
        Ok(())
    }
    fn outputs(&self) -> Vec<(Field, usize)> {
        self.field.into_iter().collect()
    }
}

#[cfg(test)]
#[cfg(feature = "cuda_kernels")]
mod tests {
    use super::*;
    use crate::gpu1to1::ak3_mem::Stream;
    use crate::gpu1to1::fwdmod::arena::{Arena, Sizer};
    use crate::gpu1to1::fwdmod::step::StepCx;
    use crate::goldilocks::Goldilocks;
    use crate::gpu_ntt::to_u64;
    use zkml_reduction::resident::mlp::sound::silu_index;
    use zkml_reduction::privacy_profile::ProfileOverride;
    use zkml_verifier::profile::Profile;

    fn plan(a: &mut dyn Alloc, n: usize, frac: u32, shift: i64) -> Result<(Box<dyn Op>, Region, Region, Region), RunErr> {
        let gate = a.alloc_secret("t.gate", n, Elem::Gl64)?;
        let table = a.alloc_public("t.table", TABLE_LEN, Elem::Gl64)?;
        let (op, out) = plan_silu(a, "t.out", gate, table, frac, shift, None)?;
        Ok((op, gate, table, out))
    }

    /// The op on arena regions equals table[silu_index(v)] for the same value
    /// classes as the pin test, and the hiding profile refuses at plan time.
    #[test]
    fn fwdmod_silu_op_equals_silu_index_and_refuses_hiding() {
        let _o = ProfileOverride::on(Profile::Open);
        let table: Vec<u64> = (0..TABLE_LEN as u64).map(|i| 1000 + 7 * i).collect();
        let (frac, shift) = (16u32, 2i64);
        let p2 = zkml_reduction::wide::pow2::<Goldilocks>(-(frac as i32));
        let mut v: Vec<Goldilocks> = vec![Goldilocks::from(0u64), Goldilocks::from(1u64), -Goldilocks::from(1u64)];
        for m in [1u64, 2, 3, 7, 8, 9, 255, 256, 448, 449, 479, 480, 481, 1 << 20, (1 << 61) + 99, 1 << 62, 1 << 63] {
            v.push(Goldilocks::from(m) * p2);
            v.push(-(Goldilocks::from(m) * p2));
        }
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..2000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            v.push(Goldilocks::from(seed));
        }
        let n = v.len();
        let gate_words: Vec<u64> = v.iter().map(|&x| to_u64(x)).collect();
        let mut sz = Sizer::new();
        plan(&mut sz, n, frac, shift).unwrap();
        let s = Stream::compute();
        let mut arena = Arena::new(&sz, s).unwrap();
        let (op, gate, tab, out) = plan(&mut arena, n, frac, shift).unwrap();
        let bytes = |w: &[u64]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        arena.write(&gate, &bytes(&gate_words), s).unwrap();
        arena.write(&tab, &bytes(&table), s).unwrap();
        op.run(&StepCx { stream: s }).unwrap();
        let got = arena.read(&out, s).unwrap();
        assert_eq!(got.len(), 8 * n);
        let mut checked = 0usize;
        for (i, &x) in v.iter().enumerate() {
            let g = u64::from_le_bytes(got[8 * i..8 * i + 8].try_into().unwrap());
            assert_eq!(g, table[silu_index(x, frac, shift)], "element {i}");
            checked += 1;
        }
        assert!(checked > 2000, "the gate compared {checked} elements");
        drop(arena);
        let _p = ProfileOverride::on(Profile::PrivateWeights);
        let mut sz2 = Sizer::new();
        let e = match plan(&mut sz2, n, frac, shift) {
            Err(RunErr::Refused(e)) => e,
            _ => panic!("private weights must refuse the silu op at plan time"),
        };
        assert!(e.contains("fwd.mlp.silu device gather refused"), "refusal names the site: {e}");
    }
}
