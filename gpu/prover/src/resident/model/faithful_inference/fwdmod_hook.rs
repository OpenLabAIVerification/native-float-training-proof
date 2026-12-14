//! Gate mode of the GPU forward module (`ZKML_FWDMOD_COMPARE`).
//!
//! After the host forward finished a layer, run the module's halves on the same
//! inputs and compare every op output with the host capture. A difference
//! panics with `[FWDMOD-GATE]` naming the first op, field and element. The host
//! forward stays the reference and the proof is built from it, so proof bytes
//! cannot move. Open profile only.

use super::*;
use crate::gpu1to1::ak3_mem::Stream;
use crate::gpu1to1::fwdmod::hostref::{fracs_of, HostAttnHalf, HostLayerRef};
use crate::gpu1to1::fwdmod::mlp_wire::mlp_half_from;
use crate::gpu1to1::fwdmod::mlp_witness::{mlp_witness_from, witness_diff, MlpWitnessCfg};
use crate::gpu1to1::fwdmod::step::{ForwardRun, LayerIn, RunErr};
use crate::gpu1to1::fwdmod::step::WeightSet;
use crate::gpu1to1::fwdmod::weights::{put_public_table, region_of, weights_from_cache};
use crate::gpu1to1::fwdmod::Phase;

pub(super) fn compare_layer(
    p: &mut GpuPipeline,
    cap: &LayerCapture,
    lw: &LayerWeights<'_>,
    dims: &InferenceDims,
    layer: usize,
    rn1: &[B],
    rn2: &[B],
) {
    if let Err(e) = crate::gpu1to1::fwdmod::fwdmod_allowed(zkml_reduction::skel::open_profile_ok().and_then(|()| crate::v4_route::open_only()).is_ok()) {
        eprintln!("[FWDMOD-GATE] layer {layer} skipped: {e}");
        return;
    }
    match run_compare(p, cap, lw, dims, layer, rn1, rn2) {
        Ok(n) => eprintln!("[FWDMOD-GATE] layer {layer}: {n} op outputs compared, 0 refusals"),
        Err(e) => panic!("[FWDMOD-GATE] layer {layer}: {e:?}"),
    }
}

fn run_compare(
    p: &mut GpuPipeline,
    cap: &LayerCapture,
    lw: &LayerWeights<'_>,
    dims: &InferenceDims,
    layer: usize,
    rn1: &[B],
    rn2: &[B],
) -> Result<usize, RunErr> {
    let l = p.weight_site_layer();
    let mut wset = weights_from_cache(p, dims, &lw.scales)?;
    put_public(&mut wset, cap, lw, dims)?;
    let down = p
        .cached_weight(WeightSite::Down { layer: l, s: lw.scales.down })
        .ok_or_else(|| RunErr::Refused("fwdmod gate: down weight not pinned".to_string()))?;
    let read = p
        .weight_leaf(&down)
        .ok_or_else(|| RunErr::Refused("fwdmod gate: down weight is not a bounded dyadic leaf".to_string()))?;
    let n = dims.s() * dims.dm();
    let declared = fracs_of(cap, read.frac().get(), read.mantissa_bits(), |t| ledger_bf16_frac(n, t, &cap.out_c_q));
    let x = region_of(&cap.x, "x", 0)?;
    let x2 = region_of(&cap.attn_cap.x2, "x2", 0)?;
    let x2_wide = region_of(&cap.attn_cap.x2_wide, "x2_wide", 0)?;
    let input = LayerIn {
        layer,
        phase: Phase::F1,
        dims,
        weights: lw,
        declared,
        x,
        row_scale_n1: rn1,
        row_scale_n2: rn2,
    };
    let host = HostLayerRef::from_capture(cap);
    let mut attn = HostAttnHalf { x2, x2_wide };
    let mut mlp = mlp_half_from(&input);
    let run = ForwardRun::new(Stream::compute(), &input, &wset, &mut attn, &mut mlp, Some(Box::new(host)))?;
    let n_ops = run.op_count();
    let out = run.run_all()?;
    if !out.fired.is_empty() {
        return Err(RunErr::Refused(format!("refusal words fired: {:?}", out.fired)));
    }
    // The module's MlpHalfWitness against the host's, field by field. A by-name
    // refusal of the adapter (a field the module does not produce yet) is a skip.
    let wcfg = MlpWitnessCfg { silu_table: lw.silu_table, block: crate::scale::operand_block(dims.s() * (1usize << dims.n_ff_vars)) };
    match mlp_witness_from(&out, p, &wcfg) {
        Ok(w) => {
            if let Some(f) = witness_diff(&w, &cap.mlp) {
                return Err(RunErr::Refused(format!("mlp witness field `{f}` differs from the host")));
            }
            eprintln!("[FWDMOD-GATE] layer {layer}: mlp witness equal to the host");
        }
        Err(RunErr::Refused(e)) => eprintln!("[FWDMOD-GATE] layer {layer}: mlp witness skipped: {e}"),
        Err(e) => return Err(e),
    }
    Ok(n_ops)
}

/// The layer's public numbers and tables for module A: declared fracs by slice,
/// the rope tables, the flat wide-exp chain table and the tables object.
pub(super) fn put_public(
    wset: &mut WeightSet,
    cap: &LayerCapture,
    lw: &LayerWeights<'_>,
    dims: &InferenceDims,
) -> Result<(), RunErr> {
    let a = &cap.attn_cap;
    let ws = &lw.scales;
    wset.put_num("n1_s", 0, ledger_operand_frac(dims.s() * dims.dm(), a.n1_frac, &a.n1_q) as u64);
    for (g, k) in a.kv.iter().enumerate() {
        wset.put_num("kt_s", g, fp8_finest_frac(&k.k_q) as u64);
        wset.put_num("wk_f", g, weight_frac(lw.kv[g].wk, ws.wk) as u64);
        wset.put_num("wv_f", g, weight_frac(lw.kv[g].wv, ws.wv) as u64);
    }
    for (h, hw) in lw.heads.iter().enumerate() {
        wset.put_num("wq_f", h, weight_frac(hw.wq, ws.wq) as u64);
        wset.put_num("q_s", h, fp8_finest_frac(&a.heads[h].q_q) as u64);
        wset.put_num("wo_f", h, weight_frac(hw.wo, ws.wo) as u64);
    }
    wset.put_num("c_scale", 0, crate::gpu_ntt::to_u64(a.c_scale));
    let sk_dh = dims.s() * (1usize << dims.n_dim_vars);
    for (g, k) in a.kv.iter().enumerate() {
        wset.put_num("v_s", g, ledger_operand_frac(sk_dh, a.v_pre_frac, &k.v_q) as u64);
    }
    let words = |v: &[B]| -> Vec<u64> { v.iter().map(|&x| crate::gpu_ntt::to_u64(x)).collect() };
    put_public_table(wset, "rope_cos", &words(&a.rope_c))?;
    put_public_table(wset, "rope_sin", &words(&a.rope_s))?;
    let flat = crate::gpu1to1::a8::flat_tables(&a.tables)
        .map_err(|e| RunErr::Refused(format!("fwdmod: exp chain table: {e:?}")))?;
    put_public_table(wset, "exp_tab", &flat)?;
    wset.put_shared("wide_exp_tables", std::sync::Arc::new(a.tables.clone()));
    Ok(())
}
