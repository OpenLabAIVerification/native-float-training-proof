//! The layer's weights as `WeightSet` regions.
//!
//! First form: the weights were pinned by the F0 pass (`GpuPipeline::upload_weight`),
//! so F1 and F2 read them back by site with `cached_weight`. A site that was not
//! pinned refuses by name (the caller then runs the host forward). The module
//! never uploads from the host in PROVE. The regions are field words (`Gl64`) of
//! `scaled_weight_field`, exactly the buffers the host forward multiplies.
//!
//! Names: "w.q" and "w.o" by q-head, "w.k" and "w.v" by kv group, "w.gate",
//! "w.up", "w.down", and the public table "silu_tab" (256 words).

use super::arena::{Elem, Region};
use super::step::{RunErr, WeightSet};
use crate::gpu_pipeline::{DeviceResident, GpuPipeline, TableKind, WeightSite};
use crate::resident::model::faithful_inference::InferenceDims;
use std::sync::Arc;

type B = crate::goldilocks::Goldilocks;

pub(crate) fn region_of(d: &DeviceResident<B>, name: &'static str, idx: usize) -> Result<Region, RunErr> {
    let h = d
        .device_handle()
        .ok_or_else(|| RunErr::Refused(format!("fwdmod: weight `{name}[{idx}]` has no device copy")))?;
    Ok(Region { ptr: h.dev_ptr() as usize, off: 0, len: d.len(), elem: Elem::Gl64, secret: false })
}

/// Upload a public table (canonical Gl64 words) and name it in the set. The
/// buffer lives as long as the set. Public data: not secret.
pub fn put_public_table(set: &mut WeightSet, name: &'static str, words: &[u64]) -> Result<(), RunErr> {
    let gm = crate::gpu_ntt::GpuMatrix::register(words)
        .ok_or_else(|| RunErr::Refused(format!("fwdmod: upload of public table `{name}` failed")))?;
    let r = Region { ptr: gm.dev_ptr() as usize, off: 0, len: words.len(), elem: Elem::Gl64, secret: false };
    set.put(name, r);
    set.keep(gm);
    Ok(())
}

/// Build the set for the layer the pipeline is on (`weight_site_layer`).
pub fn weights_from_cache(
    p: &GpuPipeline,
    dims: &InferenceDims,
    ws: &crate::scale::WeightScales,
) -> Result<WeightSet, RunErr> {
    let l = p.weight_site_layer();
    let mut set = WeightSet::default();
    let mut take = |site: WeightSite, name: &'static str, idx: usize| -> Result<(), RunErr> {
        let d: Arc<DeviceResident<B>> = p
            .cached_weight(site)
            .ok_or_else(|| RunErr::Refused(format!("fwdmod: weight `{name}[{idx}]` of layer {l} is not pinned")))?;
        set.put_i(name, idx, region_of(&d, name, idx)?);
        set.keep(d);
        Ok(())
    };
    for h in 0..dims.n_q_heads {
        take(WeightSite::Wq { layer: l, head: h, s: ws.wq }, "w.q", h)?;
        take(WeightSite::Wo { layer: l, head: h, s: ws.wo }, "w.o", h)?;
    }
    for g in 0..dims.n_kv_heads {
        take(WeightSite::Wk { layer: l, group: g, s: ws.wk }, "w.k", g)?;
        take(WeightSite::Wv { layer: l, group: g, s: ws.wv }, "w.v", g)?;
    }
    take(WeightSite::Gate { layer: l, s: ws.gate }, "w.gate", 0)?;
    take(WeightSite::Up { layer: l, s: ws.up }, "w.up", 0)?;
    take(WeightSite::Down { layer: l, s: ws.down }, "w.down", 0)?;
    take(WeightSite::Table { which: TableKind::Silu, idx: l }, "silu_tab", 0)?;
    Ok(set)
}

#[cfg(test)]
#[cfg(feature = "cuda_kernels")]
mod tests {
    use super::*;
    use crate::gpu_pipeline::GpuPipeline;

    /// Pinned sites come back as regions at the pinned addresses; a missing
    /// site refuses by name.
    #[test]
    fn fwdmod_weights_from_cache_names_pinned_and_refuses_missing() {
        let dims = InferenceDims {
            n_layers: 1,
            n_s_vars: 2,
            n_model_vars: 2,
            n_ff_vars: 2,
            n_dim_vars: 1,
            n_q_heads: 1,
            n_kv_heads: 1,
            n_vocab_vars: 1,
        };
        let ws = crate::scale::WeightScales::NONE;
        let mut p = GpuPipeline::new();
        let l = p.weight_site_layer();
        let w = |n: usize, v: u64| move || vec![B::from(v); n];
        let _a = p.upload_weight(WeightSite::Wq { layer: l, head: 0, s: ws.wq }, w(16, 1));
        let _b = p.upload_weight(WeightSite::Wo { layer: l, head: 0, s: ws.wo }, w(16, 2));
        let _c = p.upload_weight(WeightSite::Wk { layer: l, group: 0, s: ws.wk }, w(8, 3));
        let _d = p.upload_weight(WeightSite::Wv { layer: l, group: 0, s: ws.wv }, w(8, 4));
        let _e = p.upload_weight(WeightSite::Gate { layer: l, s: ws.gate }, w(16, 5));
        let _f = p.upload_weight(WeightSite::Up { layer: l, s: ws.up }, w(16, 6));
        // Down is missing: the set refuses by name.
        let e = match weights_from_cache(&p, &dims, &ws) {
            Err(RunErr::Refused(e)) => e,
            _ => panic!("a missing weight must refuse"),
        };
        assert!(e.contains("`w.down[0]`") && e.contains("not pinned"), "{e}");
        let _g = p.upload_weight(WeightSite::Down { layer: l, s: ws.down }, w(16, 7));
        let _h = p.upload_weight(WeightSite::Table { which: TableKind::Silu, idx: l }, w(256, 8));
        let set = weights_from_cache(&p, &dims, &ws).expect("all sites pinned");
        assert_eq!(set.len(), 8);
        let q = set.get_i("w.q", 0).unwrap();
        let hq = _a.device_handle().unwrap();
        assert_eq!((q.ptr, q.len), (hq.dev_ptr() as usize, 16));
        assert_eq!(set.get("silu_tab").unwrap().len, 256);
        assert!(matches!(set.get_i("w.q", 1), Err(RunErr::Refused(_))));
    }
}
