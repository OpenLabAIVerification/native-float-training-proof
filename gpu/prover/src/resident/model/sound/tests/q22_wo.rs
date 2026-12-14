//! Hostile leaf fracs past u32 at every ledger add site: refused by the name
//! `NAME_FRAC_OVERFLOW`, never a panic, in release and with overflow checks.

use super::*;
use zkml_reduction::scale::NAME_FRAC_OVERFLOW;

type Outcome = Result<bool, String>;

fn site_of(r: &Result<(), ExponentFault>) -> String {
    match r {
        Ok(()) => "ACCEPTED".into(),
        Err(ExponentFault::Mismatch { site, .. }) => (*site).to_string(),
        Err(e) => format!("{e:?}"),
    }
}

#[test]
fn hostile_leaf_fracs_are_refused_by_name_at_every_add_site() {
    let RealisticRun { pcs, out, r: _, silu, leaves, rope_cfg, x0_frac } = prove_realistic(b"q22-a2-wo");
    assert!(out.verified, "control: the honest proof verifies");
    let spec = crate::resident::mlp::sound::silu_spec_of(&silu, out.caps[0].mlp.silu_index_spec());
    let specs: Vec<&dyn Fn(B) -> B> = vec![&spec];
    type Caps = [crate::resident::model::faithful_inference::LayerCapture];
    let verify_x0 = |x0: u32, lv: &[LayerLeafFracs], caps: &Caps| -> Outcome {
        let mut vt = Transcript::new(b"q22-a2-wo");
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            verify_model_sound(
                &pcs, &out.x0_c, x0, &out.w_unemb_c, out.tok(), &out.committed, caps, out.adims, out.ldims,
                out.hdims, out.logits_value, &mut vt, &out.proof, &specs, lv, &rope_cfg,
            )
        }))
        .map_err(|e| {
            e.downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "non-string panic".into())
        })
    };
    let validate_x0 = |x0: u32, lv: &[LayerLeafFracs], caps: &Caps| {
        validate_exponents(x0, caps, &out.proof, lv, &rope_cfg, out.adims)
    };
    let verify = |lv: &[LayerLeafFracs], caps: &Caps| verify_x0(x0_frac, lv, caps);
    let validate = |lv: &[LayerLeafFracs], caps: &Caps| validate_x0(x0_frac, lv, caps);
    // The fracs each add site sums, from the honest declaration (rows hold
    // with equality there): n1_s, the RoPE table frac, the MLP operand frac.
    let d = declared_layer_fracs(&out.caps[0]);
    let lf = &leaves[0];
    let wmax = |v: &[u32]| v.iter().copied().max().unwrap_or(0);
    let n1_s = d.v_pre - wmax(&lf.wv);
    let w_s_max = wmax(&lf.wk).max(wmax(&lf.wq));
    let table = d.rope_out - n1_s - w_s_max;
    let operand_f = d.gate - lf.gate;
    let v_s = if d.avn.is_some() { d.num[0] } else { d.num[0] - lf.wo[0] };
    println!(
        "A2FIX fixture: debug_assertions {}, n1_s {n1_s}, rope table {table}, operand_f {operand_f}, silu {}, v_s {v_s}",
        cfg!(debug_assertions),
        lf.silu
    );
    for (name, v) in [("n1_s", n1_s), ("rope table", table), ("operand_f", operand_f), ("silu", lf.silu), ("v_s", v_s)] {
        assert!(v >= 1, "precondition: {name} >= 1 so both adds of its site can be reached");
    }
    let mut lines = Vec::new();
    // Controls: honest; 1 tamper per site family that stays inside u32 is
    // refused by its own row name, not by the overflow name.
    let r = validate(&leaves, &out.caps);
    let v = verify(&leaves, &out.caps);
    lines.push(format!("A2FIX honest: validate {}; verify {v:?}", site_of(&r)));
    assert!(r.is_ok() && v == Ok(true), "control: {}", lines.last().unwrap());
    let mut plus1 = leaves.clone();
    plus1[0].wo[0] += 1;
    let r = validate(&plus1, &out.caps);
    lines.push(format!("A2FIX wo[0] + 1 (control): validate {}; verify {:?}", site_of(&r), verify(&plus1, &out.caps)));
    assert!(r.is_err() && site_of(&r) != NAME_FRAC_OVERFLOW, "control: {}", lines.last().unwrap());
    // Every add site: (site, mutation).
    type Edit = Box<dyn Fn(&mut LayerLeafFracs)>;
    let cases: Vec<(&str, Edit)> = vec![
        ("model/sound.rs rope_rec mul (wq)", Box::new(move |l| l.wq[0] = u32::MAX - (n1_s - 1))),
        ("model/sound.rs rope_rec + table (wq)", Box::new(move |l| l.wq[0] = u32::MAX - n1_s)),
        ("model/sound.rs rope_rec mul (wk)", Box::new(move |l| l.wk[0] = u32::MAX)),
        ("model/sound.rs v_pre_rec mul (wv)", Box::new(|l| l.wv[0] = u32::MAX)),
        ("model/sound.rs u_h (wo[0])", Box::new(|l| l.wo[0] = u32::MAX)),
        ("model/sound.rs u_h (every wo wraps to 0)", Box::new(move |l| l.wo.iter_mut().for_each(|w| *w = u32::MAX - (v_s - 1)))),
        ("model/sound.rs gate_rec mul (gate)", Box::new(|l| l.gate = u32::MAX)),
        ("model/sound.rs up_f mul (up)", Box::new(move |l| l.up = u32::MAX - (operand_f - 1))),
        ("model/sound.rs h_analytic hadamard (up)", Box::new(move |l| l.up = u32::MAX - operand_f)),
        ("model/sound.rs out_rec mul (down)", Box::new(|l| l.down = u32::MAX)),
    ];
    let mut bad = Vec::new();
    for (site, edit) in &cases {
        let mut lv = leaves.clone();
        edit(&mut lv[0]);
        let r = validate(&lv, &out.caps);
        let v = verify(&lv, &out.caps);
        let ok = site_of(&r) == NAME_FRAC_OVERFLOW && v == Ok(false);
        lines.push(format!("A2FIX {site}: validate {}; verify {v:?}; {}", site_of(&r), if ok { "REFUSED BY NAME" } else { "UNEXPECTED" }));
        if !ok {
            bad.push(*site);
        }
    }
    // A hostile statement x0_frac with a matching declared x: the n1 row sum
    // (a run with a row scale, so the sum can leave u32).
    let line = x0_case();
    if !line.ends_with("REFUSED BY NAME") {
        bad.push("n1_rec (x0_frac)");
    }
    lines.push(line);
    // The matched-rows case: hostile wo[0] with the declared attn set to the
    // wrapped value the unchecked sum gave.
    let mut lv = leaves.clone();
    lv[0].wo[0] = u32::MAX;
    let mut caps_w = clone_caps(&out.caps);
    if let Some(avn) = d.avn {
        caps_w[0].attn_cap.attn_frac = avn.wrapping_add(u32::MAX);
    }
    let r = validate(&lv, &caps_w);
    let v = verify(&lv, &caps_w);
    let ok = site_of(&r) == NAME_FRAC_OVERFLOW && v == Ok(false);
    lines.push(format!(
        "A2FIX hostile wo[0], declared attn = the wrapped value (rows match): validate {}; verify {v:?}; {}",
        site_of(&r),
        if ok { "REFUSED BY NAME" } else { "UNEXPECTED" }
    ));
    if !ok {
        bad.push("matched rows");
    }
    for l in &lines {
        println!("{l}");
    }
    if let Ok(dir) = std::env::var("Q22_OUT") {
        let tag = if cfg!(debug_assertions) { "ovf" } else { "release" };
        let p = std::path::Path::new(&dir).join(format!("a2fix_{tag}.txt"));
        std::fs::write(p, lines.join("\n") + "\n").expect("write the result file");
    }
    assert!(bad.is_empty(), "not refused by {NAME_FRAC_OVERFLOW}: {bad:?}");
}

/// The n1 row sum `x0_frac + r` at layer 0 with a hostile statement x0_frac
/// and a matching declared x, on a run whose attention row scale frac is 12.
fn x0_case() -> String {
    let cfg = RealisticCfg { r_frac: 12, ..RealisticCfg::default() };
    let RealisticRun { pcs, out, r: _, silu, leaves, rope_cfg, x0_frac } = prove_realistic_cfg(b"q22-a2-x0", 1, cfg);
    assert!(out.verified, "control: the honest proof with a row scale verifies");
    let spec = crate::resident::mlp::sound::silu_spec_of(&silu, out.caps[0].mlp.silu_index_spec());
    let specs: Vec<&dyn Fn(B) -> B> = vec![&spec];
    let d = declared_layer_fracs(&out.caps[0]);
    let r_attn = d.n1 - d.x;
    assert!(r_attn >= 1, "precondition: the attention row scale frac is at least 1 (got {r_attn})");
    let honest = validate_exponents(x0_frac, &out.caps, &out.proof, &leaves, &rope_cfg, out.adims);
    assert!(honest.is_ok(), "control: the honest declaration validates: {honest:?}");
    let x0 = u32::MAX - (r_attn - 1);
    let mut caps = clone_caps(&out.caps);
    caps[0].x_frac = x0;
    let r = validate_exponents(x0, &caps, &out.proof, &leaves, &rope_cfg, out.adims);
    let mut vt = Transcript::new(b"q22-a2-x0");
    let v: Outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        verify_model_sound(
            &pcs, &out.x0_c, x0, &out.w_unemb_c, out.tok(), &out.committed, &caps, out.adims, out.ldims, out.hdims,
            out.logits_value, &mut vt, &out.proof, &specs, &leaves, &rope_cfg,
        )
    }))
    .map_err(|e| {
        e.downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_else(|| "non-string panic".into())
    });
    let ok = site_of(&r) == NAME_FRAC_OVERFLOW && v == Ok(false);
    format!(
        "A2FIX model/sound.rs n1_rec rowscale (x0_frac = 2^32 - {r_attn}, declared x matches, r {r_attn}): validate {}; verify {v:?}; {}",
        site_of(&r),
        if ok { "REFUSED BY NAME" } else { "UNEXPECTED" }
    )
}
