//! MEM-P cut (a): free a layer's forward witness buffers once their last
//! reader has run (flag `ZKML_MEMP_FREE=1`, default off). A Secret buffer keeps
//! its scrub: `GpuMatrix::release_now` zero-fills it before the free.
#![cfg(feature = "cuda_kernels")]

use crate::resident::mlp::sound::MlpHalfWitness;
use crate::resident::model::faithful_inference::{AttnCapture, HeadCapture, KvCapture, LayerCapture};

pub fn on() -> bool {
    crate::runtime::flag("ZKML_MEMP_FREE")
}

/// Bytes freed by the process (report line and tests).
pub static FREED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn rel(d: &crate::gpu_pipeline::DeviceResident<crate::goldilocks::Goldilocks>, acc: &mut usize) {
    *acc += d.release_shared();
}

/// After the MLP half: its witness, `out_c` and `x3_wide` have no reader left.
pub fn after_mlp_half(cap: &LayerCapture) -> usize {
    let mut n = 0;
    // Exhaustive: a new device field breaks the build until it is classed here.
    let MlpHalfWitness {
        xc, normed, normed_edge, gate, up, silu, h, h_op, out, xc_q: _, xc_frac: _, gate_frac: _, h_q: _,
        h_frac: _, h_op_frac: _, h_op_block: _, h_s: _, table: _,
    } = &cap.mlp;
    for d in [xc, normed, gate, up, silu, h, h_op, out] {
        rel(d, &mut n);
    }
    if let Some(e) = normed_edge {
        rel(&e.op, &mut n);
    }
    rel(&cap.out_c, &mut n);
    rel(&cap.x3_wide, &mut n);
    FREED.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
    eprintln!("[MEMP-FREE] total={}", FREED.load(std::sync::atomic::Ordering::Relaxed));
    n
}

/// Before `n1.p_finish`: the attention half's last reader of the capture is
/// done (only `LayerCapture.x` is read after it).
pub fn before_p_finish(cap: &AttnCapture) -> usize {
    let mut n = 0;
    for KvCapture { k_pre, k_roped, k, kt, v_pre, v, k_q: _, v_q: _ } in &cap.kv {
        for d in [k_pre, k_roped, k, kt, v_pre, v] {
            rel(d, &mut n);
        }
    }
    for HeadCapture {
        q_pre, q_roped, q, scores, scaled, exp, av, num, attn_h, av_norm, q_q: _, denom: _, denom_field: _,
        num_frac: _, cells: _, num_int: _,
    } in &cap.heads
    {
        for d in [q_pre, q_roped, q, scores, scaled, exp, av, num, attn_h, av_norm] {
            rel(d, &mut n);
        }
    }
    for d in [&cap.n1_wide, &cap.n1_op, &cap.x2_wide, &cap.x2, &cap.attn] {
        rel(d, &mut n);
    }
    FREED.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
    eprintln!("[MEMP-FREE] total={}", FREED.load(std::sync::atomic::Ordering::Relaxed));
    n
}

#[cfg(test)]
mod tests {
    use crate::gpu_ntt::{GpuMatrix, SCRUB_READBACK};

    fn mk(n: usize, secret: bool) -> GpuMatrix {
        let v: Vec<u64> = (1..=n as u64).collect();
        let mut g = GpuMatrix::register(&v).expect("register");
        if secret {
            g.set_secret();
        }
        g
    }

    /// R-SC3 for the early free: a Secret block is zero at `release_now`, the
    /// later drop does not free again, a plain block runs no scrub (control).
    #[test]
    fn early_free_scrub() {
        let n = 4096usize;
        // Control: a plain block runs no scrub, so the hook stays empty.
        SCRUB_READBACK.with(|c| *c.borrow_mut() = None);
        let g = mk(n, false);
        assert_eq!(g.release_now(), n * 8);
        assert!(SCRUB_READBACK.with(|c| c.borrow().is_none()), "plain block must not scrub");
        drop(g);
        // Secret: holds data before, zero at the free, freed once.
        let g = mk(n, true);
        assert!(g.download_u64().unwrap().iter().any(|&v| v != 0));
        assert_eq!(g.release_now(), n * 8);
        let back = SCRUB_READBACK.with(|c| c.borrow_mut().take()).expect("scrub hook ran");
        assert_eq!(back.len(), n);
        assert!(back.iter().all(|&v| v == 0), "freed block not zero");
        assert_eq!(g.release_now(), 0, "second release frees nothing");
        assert!(g.is_released());
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| g.dev_ptr())).is_err());
        drop(g);
        assert!(SCRUB_READBACK.with(|c| c.borrow().is_none()), "drop after release must not scrub again");
        eprintln!("[EARLY-FREE-SCRUB] PASS n={n} checks=7");
    }
}
