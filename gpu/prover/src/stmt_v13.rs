//! **THE STATEMENT VERSION KNOBS** (spec v1.3 10.1, 10.10-10.12), read once
//! by the prover (`zkml_prove_to_file`) and by the auditor's producer
//! (`zkml_expect_from_model`) through the same functions.
//!
//! `ZKML_STMT_VERSION` unset, empty or `3`: the v1.3 statement (the default).
//! `2` is refused ("statement version 2 retired for new proofs"). `4`: the
//! v1.4 statement (`SB14`, spec v1.4.1 11.1): the pins are the version-3 pins, the refusals of
//! [`screen_prover_v14`] run first. `ZKML_STMT_MANIFEST` is then the pin
//! file the Instruct export writes (`key=value` lines: `weights_sha256`,
//! `tokenizer_sha256`, `chat_template_sha256`, `date_string`, and the 5 RoPE
//! values, which must equal the checkpoint's). `ZKML_STMT_ROPE_GRID` = `bf16`
//! (default, spec 10.12) or `fp8` picks the grid of the correctly rounded RoPE table.

use crate::goldilocks::Goldilocks as B;
use crate::rope::{Llama3RopeScaling, RopeConfig, RopeTableFormat};
pub use zkml_verifier::statement_v13::{STMT_V13, STMT_V125, StatementBlock13, StatementVersion};
pub use zkml_verifier::statement_v14::{Facts14, SiluArmFacts, STMT_V14};

/// The auditor-held version record a v1.3 tool writes (spec v1.3.1 S-V.1): the
/// version, this build's field id (`FIELD_BUILD`) and, at version 3, `SB13`.
pub fn record_from_env(rope: &RopeConfig, silu: &[B]) -> StatementVersion {
    use zkml_verifier::statement_v13::FIELD_BUILD;
    if let Some(why) = field_version_refusal(version_from_env(), FIELD_BUILD) {
        refuse(why);
    }
    StatementVersion {
        stmt_version: version_from_env(),
        field_id: zkml_verifier::statement_v13::FIELD_BUILD,
        sb13: block_from_env(rope, silu),
        n_g: (zkml_verifier::fasr_next::base_version(version_from_env()) == STMT_V14).then(n_g_from_env),
    }
}

/// The auditor-held layer design (`ZKML_AUDIT_DESIGN`): `None` = the port.
/// A new-design layer under the v1.2.5 statement exits 2.
pub fn design_from_env() -> Option<zkml_verifier::statement_v13::LayerDesign> {
    let s = zkml_reduction::skel::audit_design_from_env().unwrap_or_else(|e| refuse(&e));
    design_from_stages(s)
}

/// Screen and convert parsed [`zkml_reduction::skel::Stages`] to the auditor's
/// layer design for the current statement version; illegal combinations exit 2.
pub fn design_from_stages(
    s: zkml_reduction::skel::Stages,
) -> Option<zkml_verifier::statement_v13::LayerDesign> {
    let d = s.design();
    // Version 4 fixes the design (0x18) in the statement: unset means it; any
    // other value is refused by name below.
    if zkml_verifier::fasr_next::base_version(version_from_env()) == STMT_V14 && d.is_port() {
        return Some(zkml_verifier::statement_v13::LayerDesign(zkml_verifier::statement_v14::DESIGN_V14));
    }
    if let Err(why) = d.allowed_at(version_from_env()) {
        refuse(why);
    }
    (!d.is_port()).then_some(d)
}

fn refuse(msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(2)
}

/// The statement version the knobs ask for: unset or 3, or 4; else exits 2.
pub fn version_from_env() -> u8 {
    match version_from_str(std::env::var("ZKML_STMT_VERSION").ok().as_deref()) {
        Ok(v) => v,
        Err(why) => refuse(&why),
    }
}

/// The pure form of [`version_from_env`]: unset or empty is version 3.
pub fn version_from_str(v: Option<&str>) -> Result<u8, String> {
    match v.map(str::trim) {
        None | Some("") | Some("3") => Ok(STMT_V13),
        Some("2") => Err(format!("REFUSED {}", zkml_verifier::statement_v14::NAME_V2_RETIRED)),
        Some("4") => Ok(STMT_V14),
        Some("dev") if cfg!(feature = "stmt_dev") => Ok(zkml_verifier::fasr_next::STMT_DEV),
        Some("dev_c1b") if cfg!(feature = "stmt_dev") => Ok(zkml_verifier::fasr_next::STMT_DEV_C1B),
        Some(o) if cfg!(feature = "stmt_dev") => {
            Err(format!("ZKML_STMT_VERSION={o:?}: the statement version is 3, 4, dev or dev_c1b"))
        }
        Some(o) => Err(format!("ZKML_STMT_VERSION={o:?}: the statement version is 3 or 4")),
    }
}

/// The prover's refusal of a build field that is not legal at its statement
/// version (spec S-V.3 (d): GF(p^3) only at versions 3 and 4).
pub const FIELD_VERSION_REFUSAL: &str =
    "this field_k3 build proves GF(p^3), legal only at ZKML_STMT_VERSION=3 (spec S-V.3 (d))";

/// The same refusal at version 4 (spec v1.4.1 11.1: GF(p^3) only).
pub const FIELD_VERSION_REFUSAL_V14: &str =
    "statement version 4 proves GF(p^3) only (field id 0x474C0307): build with field_k3 (spec 11.1)";

/// [`FIELD_VERSION_REFUSAL`] iff `field` is not legal at statement version `v`.
pub fn field_version_refusal(v: u8, field: u32) -> Option<&'static str> {
    if zkml_verifier::statement_v13::field_allowed(v, field) {
        return None;
    }
    Some(if zkml_verifier::fasr_next::base_version(v) == STMT_V14 { FIELD_VERSION_REFUSAL_V14 } else { FIELD_VERSION_REFUSAL })
}

/// What this build puts in a version-4 proof until V14-E (model and boundary
/// on C2') lands: flip it when its WP merges. The port SiLU lookup is off at
/// version 4 (V14-D, `skel::silu_swap_on`).
pub const BUILD_PORT_SILU_LOOKUP: bool = false;
/// Off with `skel`: `zkml_prove_to_file` starts the claim sink at version 4 and
/// the port commits and opens no Ligero commitment (v4_route).
pub const BUILD_PORT_LIGERO: bool = !cfg!(feature = "skel");

/// `SB14` row 13, the layers per deferred group: `ZKML_STMT_NG`, default 1
/// (per-layer openings). Not a u16 exits 2; 0 is refused by name in the screen.
pub fn n_g_from_env() -> u16 {
    match std::env::var("ZKML_STMT_NG") {
        Err(_) => 1,
        Ok(v) if v.trim().is_empty() => 1,
        Ok(v) => match v.trim().parse::<u16>() {
            Ok(n) => n,
            Err(_) => refuse(&format!("ZKML_STMT_NG={v:?}: layers per group is a number from 0 to 65535")),
        },
    }
}

/// The facts of this run's statement and build for the version-4 screen.
/// `layers` is `L`; before the model is loaded pass 0 (the divisor check
/// waits for [`screen_prover_layers_v14`]).
pub fn prover_facts_v14(
    version: u8,
    design: Option<zkml_verifier::statement_v13::LayerDesign>,
    layers: u32,
) -> Facts14 {
    let hiding = crate::resident::model::sound::hiding_from_env();
    let n_g = n_g_from_env();
    Facts14 {
        version,
        design,
        hiding,
        token_ids: !crate::resident::embed_scatter_sound::private_prompt(),
        n_g,
        layers: if layers == 0 { n_g as u32 } else { layers },
        c2p_mode: zkml_reduction::skel::c2p_mode(),
        silu: SiluArmFacts { port_lookup: BUILD_PORT_SILU_LOOKUP, ..SiluArmFacts::default() },
        port_ligero: BUILD_PORT_LIGERO,
    }
}

/// The auditor-held items of a version-4 statement for the screen: no proof
/// content (SiLU arm, port Ligero), `layers` = `L`, `row6` = `SB14` row 6.
pub fn auditor_facts_v14(
    design: Option<zkml_verifier::statement_v13::LayerDesign>,
    hiding: zkml_verifier::sound_inference::HidingPolicy,
    token_ids: bool,
    n_g: u16,
    layers: u32,
    c2p_mode: u8,
) -> Facts14 {
    auditor_facts_v14_at(STMT_V14, design, hiding, token_ids, n_g, layers, c2p_mode)
}

/// [`auditor_facts_v14`] carrying the explicit statement version byte (so DEV
/// builds screen `DESIGN_M1`/`DESIGN_M1_CHAIN` at DEV bytes, prod at `STMT_V14`).
pub fn auditor_facts_v14_at(
    version: u8,
    design: Option<zkml_verifier::statement_v13::LayerDesign>,
    hiding: zkml_verifier::sound_inference::HidingPolicy,
    token_ids: bool,
    n_g: u16,
    layers: u32,
    c2p_mode: u8,
) -> Facts14 {
    Facts14 {
        version,
        design,
        hiding,
        token_ids,
        n_g,
        layers,
        c2p_mode,
        silu: SiluArmFacts::default(),
        port_ligero: false,
    }
}

/// `SB14` row 6 for this run (errata 8): at version 4 with private weights
/// the weight-file hash is 32 zero bytes, whatever the manifest holds; the
/// open profile and every other version keep the hash.
pub fn block_row6(version: u8, hiding: zkml_verifier::sound_inference::HidingPolicy, b: &StatementBlock13) -> StatementBlock13 {
    if zkml_verifier::fasr_next::base_version(version) == STMT_V14 && hiding.weights() {
        StatementBlock13 { weights_sha256: [0u8; 32], ..b.clone() }
    } else {
        b.clone()
    }
}

/// Version 4 only: refuse by name, exit 2, before any commit or challenge.
/// Versions 2 and 3 return at once, so their bytes do not move.
pub fn screen_prover_v14(design: Option<zkml_verifier::statement_v13::LayerDesign>) {
    let v = version_from_env();
    if zkml_verifier::fasr_next::base_version(v) != STMT_V14 {
        return;
    }
    if let Err(r) = zkml_verifier::statement_v14::screen(&prover_facts_v14(v, design, 0)) {
        refuse(&r.line());
    }
}

/// After the model is loaded (exit 2): at version 3 or 4 `L <= 256`
/// (layer index refusal); at version 4 `n_g` must also divide `L`.
pub fn screen_prover_layers_v14(layers: usize) {
    let v = version_from_env();
    if let Some(r) = zkml_verifier::statement_v14::layer_index_refusal(v, layers as u32) {
        refuse(&r.line());
    }
    if zkml_verifier::fasr_next::base_version(v) != STMT_V14 {
        return;
    }
    if let Some(r) = zkml_verifier::statement_v14::schedule_refusal(STMT_V14, n_g_from_env(), layers as u32) {
        refuse(&r.line());
    }
}

/// The bytes absorbed first for a block: `SB13` at version 3, `SB14` at 4.
pub fn statement_bytes(version: u8, b: &StatementBlock13) -> Vec<u8> {
    if zkml_verifier::fasr_next::base_version(version) == STMT_V14 { zkml_verifier::statement_v14::sb14_bytes_v(b, n_g_from_env(), version) } else { b.bytes() }
}

/// [`statement_bytes`] with an explicit layer design byte (`0x38` Stage A, `0xB8` chained).
pub fn statement_bytes_for_design(version: u8, b: &StatementBlock13, design_byte: u8) -> Vec<u8> {
    if zkml_verifier::fasr_next::base_version(version) == STMT_V14 {
        zkml_verifier::statement_v14::sb14_bytes_vd(b, n_g_from_env(), version, design_byte)
    } else {
        b.bytes()
    }
}

/// Set the process fp8 grid from the version: OCP E4M3 at 3 (spec 10.15),
/// PIERRE480 at 2. Call first in `main`, before any quantization. The device
/// cast kernels read the same grid. `prover` keeps the Design L refusal at version 4.
/// A `field_k3` build exits 2 here at version 2, before any commit.
pub fn apply_grid_from_env(prover: bool) -> u8 {
    let v = version_from_env();
    if let Some(why) = field_version_refusal(v, zkml_verifier::statement_v13::FIELD_BUILD) {
        refuse(why);
    }
    if zkml_verifier::fasr_next::base_version(v) >= STMT_V13 {
        if let Err(e) = crate::fp8::set_grid(crate::fp8::Fp8Grid::Ocp448) {
            refuse(e);
        }
        // The auditor's tool builds no port proof: at version 4 the process
        // cast flag of a private profile is the prover's concern only.
        if v == STMT_V13 || prover {
            if let Some(why) = zkml_reduction::stmt_v13::design_l_refusal(true) {
                refuse(why);
            }
        }
    }
    v
}

/// Version 3: refuse a weight code that is NaN on the OCP grid (`0x7F`, `0xFF`).
pub fn refuse_nan_codes(name: &str, w: &[crate::fp8::Fp8]) {
    use rayon::prelude::*;
    if crate::fp8::grid() == crate::fp8::Fp8Grid::Ocp448
        && w.par_iter().any(|c| c.exp == 15 && c.mantissa == 7)
    {
        refuse(&format!("{name}: an fp8 code 0x7F/0xFF is NaN on the OCP E4M3 grid (re-export with --fp8-grid ocp448)"));
    }
}

/// The correctly rounded RoPE format of a version-3 run.
pub fn rope_format_v13() -> RopeTableFormat {
    match std::env::var("ZKML_STMT_ROPE_GRID").as_deref().map(str::trim) {
        Err(_) | Ok("") | Ok("bf16") => RopeTableFormat::Bf16Cr,
        Ok("fp8") => RopeTableFormat::Fp8Cr,
        Ok(o) => refuse(&format!("ZKML_STMT_ROPE_GRID={o:?}: fp8 or bf16")),
    }
}

/// The RoPE config of a run: version 2 keeps `RopeConfig::llama` (theta
/// 10,000, no scaling, libm table); version 3 takes the checkpoint's theta and
/// scaling with a correctly rounded table.
pub fn rope_for(
    n_s_vars: usize,
    n_dim_vars: usize,
    theta: f64,
    scaling: Option<Llama3RopeScaling>,
) -> RopeConfig {
    let base = RopeConfig::llama(n_s_vars, n_dim_vars, 0);
    if zkml_verifier::fasr_next::base_version(version_from_env()) < STMT_V13 {
        return base;
    }
    RopeConfig {
        theta_base: theta,
        llama3_scaling: scaling,
        table_format: rope_format_v13(),
        ..base
    }
}

/// The Llama 3.2 RoPE values (spec 10.10), for a synthetic model at version 3.
pub const LLAMA32_THETA: f64 = 500_000.0;
pub const LLAMA32_SCALING: Llama3RopeScaling = Llama3RopeScaling {
    factor: 32.0,
    low_freq_factor: 1.0,
    high_freq_factor: 4.0,
    original_max_position: 8192,
};

fn hex32(k: &str, v: &str) -> [u8; 32] {
    let v = v.trim();
    if v.len() != 64 {
        refuse(&format!("ZKML_STMT_MANIFEST: {k} is not 64 hex digits"));
    }
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(&v[2 * i..2 * i + 2], 16)
            .unwrap_or_else(|_| refuse(&format!("ZKML_STMT_MANIFEST: {k} is not hex")));
    }
    out
}

/// `Ok` iff sha256 of the file at `path` is the manifest's `zkll_sha256`.
pub fn zkll_matches_manifest(path: &str, want_hex: &str) -> Result<(), String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let digest: [u8; 32] = match crate::stark::weights::loaded_digest(path) {
        Some(d) => d.map_err(|e| format!("SB13 row 6: {e}"))?,
        None => {
            let mut f = std::fs::File::open(path).map_err(|e| format!("ZKML_LLAMA_ZKLL={path}: {e}"))?;
            let mut h = Sha256::new();
            let mut buf = vec![0u8; 1 << 22];
            loop {
                let n = f.read(&mut buf).map_err(|e| format!("ZKML_LLAMA_ZKLL={path}: {e}"))?;
                if n == 0 {
                    break;
                }
                h.update(&buf[..n]);
            }
            h.finalize().into()
        }
    };
    let got: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    if got == want_hex.trim().to_ascii_lowercase() {
        Ok(())
    } else {
        Err(format!("SB13 row 6: sha256({path}) = {got}, the manifest names zkll_sha256 = {}", want_hex.trim()))
    }
}

/// Parse the pin file: `key=value` per line; later keys do not override.
pub fn parse_manifest(text: &str) -> std::collections::BTreeMap<String, String> {
    let mut m = std::collections::BTreeMap::new();
    for line in text.lines() {
        if let Some((k, v)) = line.split_once('=') {
            m.entry(k.trim().to_string()).or_insert_with(|| v.to_string());
        }
    }
    m
}

/// `ZKML_TOY_PIN=1` in a `toy_pin` build: the synthetic fixture takes its row 6
/// from the manifest as written, with no checkpoint file to bind. A build
/// without the feature ignores the variable, so a production binary cannot.
fn toy_pin_on() -> bool {
    cfg!(feature = "toy_pin") && std::env::var("ZKML_TOY_PIN").is_ok_and(|v| v.trim() == "1")
}

/// `SB13` (the block of `SB14` at version 4) for this run, or `None` at version 2. Exits 2 (before any commit)
/// on a missing pin, a RoPE value that differs from the checkpoint, or a
/// table entry without a correct-rounding margin.
pub fn block_from_env(rope: &RopeConfig, silu: &[B]) -> Option<StatementBlock13> {
    if zkml_verifier::fasr_next::base_version(version_from_env()) < STMT_V13 {
        return None;
    }
    let path = std::env::var("ZKML_STMT_MANIFEST")
        .ok()
        .filter(|p| !p.trim().is_empty())
        .unwrap_or_else(|| refuse(&format!("ZKML_STMT_VERSION={} needs ZKML_STMT_MANIFEST (the pin file)", version_from_env())));
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| refuse(&format!("ZKML_STMT_MANIFEST={path}: {e}")));
    let m = parse_manifest(&text);
    let get = |k: &str| -> &str {
        m.get(k).map(String::as_str).unwrap_or_else(|| {
            refuse(&format!("ZKML_STMT_MANIFEST={path}: no `{k}=` line"))
        })
    };
    // SB13 row 6 names the weights; bind it to the checkpoint actually loaded.
    let zkll = std::env::var("ZKML_LLAMA_ZKLL").ok().filter(|p| !p.trim().is_empty());
    // The toy pin is for the synthetic fixture only: a loaded checkpoint binds as always.
    if toy_pin_on() && zkll.is_none() {
    } else {
        let Some(zkll) = zkll else {
            refuse(&format!("ZKML_STMT_VERSION={} needs ZKML_LLAMA_ZKLL (SB13 row 6 binds it)", version_from_env()))
        };
        if let Err(why) = zkll_matches_manifest(&zkll, get("zkll_sha256")) {
            refuse(&why);
        }
    }
    let num = |k: &str| -> f64 {
        get(k).trim().parse::<f64>().unwrap_or_else(|_| refuse(&format!("{k} is not a number")))
    };
    let s = rope.llama3_scaling.unwrap_or_else(|| {
        refuse("statement version 3 is the Llama 3.2 RoPE: the config has no llama3 scaling")
    });
    let pinned = (
        num("rope_theta"),
        num("rope_factor"),
        num("rope_low_freq_factor"),
        num("rope_high_freq_factor"),
        num("rope_original_max_position") as usize,
    );
    let cfg = (rope.theta_base, s.factor, s.low_freq_factor, s.high_freq_factor, s.original_max_position);
    if pinned != cfg {
        refuse(&format!("RoPE: manifest {pinned:?} differs from the checkpoint {cfg:?}"));
    }
    if !zkml_reduction::stmt_v13::rope_format_is_cr(rope.table_format) {
        refuse("statement version 3 needs the correctly rounded RoPE table");
    }
    let spec = rope.spec();
    if spec.cr_unproven > 0 {
        refuse(&format!("RoPE: {} table entries have no correct-rounding margin", spec.cr_unproven));
    }
    let date = get("date_string").as_bytes().to_vec();
    if crate::fp8::grid() != crate::fp8::Fp8Grid::Ocp448 {
        refuse("statement version 3 needs the OCP E4M3 fp8 grid (apply_grid_from_env first)");
    }
    if m.get("fp8_grid").is_some_and(|g| g.trim() != "ocp448") {
        refuse("ZKML_STMT_MANIFEST: the checkpoint was exported on another fp8 grid than ocp448");
    }
    let b = StatementBlock13 {
        fp8_grid: zkml_verifier::statement_v13::GRID_OCP448,
        fp8_tie: zkml_verifier::statement_v13::TIE_EVEN,
        rope_theta: rope.theta_base,
        llama3: Some((s.factor, s.low_freq_factor, s.high_freq_factor, s.original_max_position as u32)),
        weights_sha256: hex32("weights_sha256", get("weights_sha256")),
        tokenizer_sha256: hex32("tokenizer_sha256", get("tokenizer_sha256")),
        chat_template_sha256: hex32("chat_template_sha256", get("chat_template_sha256")),
        date_string: date,
        rope_table_digest: zkml_reduction::stmt_v13::rope_digest(&spec),
        silu_table_digest: zkml_reduction::stmt_v13::silu_digest(silu),
    };
    if !b.shape_ok() {
        refuse("SB13 fails its registry screen (date_string must be printable ASCII, <= 64 B)");
    }
    Some(block_row6(version_from_env(), crate::resident::model::sound::hiding_from_env(), &b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sb13_row6_binds_the_loaded_checkpoint() {
        let dir = std::env::temp_dir().join(format!("st_zkll_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("m.zkll");
        std::fs::write(&p, b"abc").unwrap();
        let ps = p.to_str().unwrap();
        let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert_eq!(zkll_matches_manifest(ps, abc), Ok(()));
        assert_eq!(zkll_matches_manifest(ps, &abc.to_ascii_uppercase()), Ok(()));
        std::fs::write(&p, b"abd").unwrap();
        let e = zkll_matches_manifest(ps, abc).unwrap_err();
        assert!(e.starts_with("SB13 row 6"), "{e}");
        assert!(zkll_matches_manifest(dir.join("none").to_str().unwrap(), abc).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn version_default_is_3_and_2_is_refused_by_name() {
        assert_eq!(version_from_str(None), Ok(STMT_V13));
        assert_eq!(version_from_str(Some(" ")), Ok(STMT_V13));
        assert_eq!(version_from_str(Some("3")), Ok(STMT_V13));
        assert_eq!(version_from_str(Some("4")), Ok(STMT_V14));
        let e = version_from_str(Some("2")).unwrap_err();
        assert!(e.contains("statement version 2 retired for new proofs"), "{e}");
        assert!(version_from_str(Some("5")).is_err());
    }

    #[test]
    fn f4_the_prover_refuses_a_field_illegal_at_its_version() {
        use zkml_verifier::statement_v13::{FIELD_BUILD, FIELD_GL2, FIELD_GL3};
        assert_eq!(field_version_refusal(STMT_V125, FIELD_GL3), Some(FIELD_VERSION_REFUSAL));
        assert_eq!(field_version_refusal(STMT_V13, FIELD_GL3), None);
        assert_eq!(field_version_refusal(STMT_V125, FIELD_GL2), None);
        assert_eq!(field_version_refusal(STMT_V13, FIELD_GL2), None);
        let k3 = cfg!(feature = "field_k3");
        assert_eq!(FIELD_BUILD, if k3 { FIELD_GL3 } else { FIELD_GL2 });
        assert_eq!(field_version_refusal(STMT_V125, FIELD_BUILD).is_some(), k3, "k = 2 keeps version 2");
    }

    #[test]
    fn v14_prover_facts_and_bytes() {
        use zkml_verifier::statement_v14::{sb14_bytes, screen, Refusal14};
        let design = Some(zkml_verifier::statement_v13::LayerDesign(0x18));
        // A build that still carries the port SiLU lookup or port Ligero is refused by name.
        let f = prover_facts_v14(STMT_V14, design, 16);
        let want = if BUILD_PORT_SILU_LOOKUP {
            Err(Refusal14::SiluArm)
        } else if BUILD_PORT_LIGERO {
            Err(Refusal14::PortLigero)
        } else {
            Ok(())
        };
        assert_eq!(screen(&f), want);
        // Versions 2 and 3 are never screened here.
        assert_eq!(screen(&Facts14 { version: STMT_V13, ..f }), Ok(()));
        let b = zkml_verifier::statement_v13::StatementBlock13 {
            fp8_grid: 2, fp8_tie: 2, rope_theta: 5e5, llama3: None, weights_sha256: [0; 32],
            tokenizer_sha256: [0; 32], chat_template_sha256: [0; 32], date_string: vec![],
            rope_table_digest: [0; 32], silu_table_digest: [0; 32],
        };
        assert_eq!(statement_bytes(STMT_V13, &b), b.bytes());
        assert_eq!(statement_bytes(STMT_V14, &b), sb14_bytes(&b, 1));
        assert_eq!(field_version_refusal(STMT_V14, zkml_verifier::statement_v13::FIELD_GL3), None);
        assert_eq!(
            field_version_refusal(STMT_V14, zkml_verifier::statement_v13::FIELD_GL2),
            Some(FIELD_VERSION_REFUSAL_V14)
        );
    }

    #[test]
    fn manifest_parse_keeps_first_value_and_spaces() {
        let m = parse_manifest("date_string=26 Jul 2024\nx=1\nx=2\nno equals\n");
        assert_eq!(m["date_string"], "26 Jul 2024");
        assert_eq!(m["x"], "1");
        assert_eq!(m.len(), 2);
    }

    #[test]
    fn tdev3_version_from_str_dev_is_a_dev_build_value_only() {
        let dev = version_from_str(Some("dev"));
        if cfg!(feature = "stmt_dev") {
            assert_eq!(dev, Ok(zkml_verifier::fasr_next::STMT_DEV));
            assert_eq!(version_from_str(Some("dev_c1b")), Ok(zkml_verifier::fasr_next::STMT_DEV_C1B));
            assert_eq!(
                version_from_str(Some("x")).unwrap_err(),
                "ZKML_STMT_VERSION=\"x\": the statement version is 3, 4, dev or dev_c1b"
            );
        } else {
            assert_eq!(dev.unwrap_err(), "ZKML_STMT_VERSION=\"dev\": the statement version is 3 or 4");
            assert_eq!(
                version_from_str(Some("dev_c1b")).unwrap_err(),
                "ZKML_STMT_VERSION=\"dev_c1b\": the statement version is 3 or 4"
            );
        }
        // Control: the record values parse in both builds; 0xF4 spelled any other way is refused.
        assert_eq!(version_from_str(Some("4")), Ok(STMT_V14));
        assert_eq!(version_from_str(None), Ok(STMT_V13));
        for t in ["0xF4", "244", "F4", "0xf4", "0xF5", "245", "F5", "0xf5"] {
            assert!(version_from_str(Some(t)).is_err(), "{t}");
        }
    }

    /// Lines that compare a version value to a literal or STMT_V* with no
    /// base_version on the line (test code cut off by the caller).
    fn raw_version_compares(text: &str) -> Vec<(usize, String)> {
        let ops = [" == ", " != ", " >= ", " <= ", " < ", " > "];
        let names = ["stmt_version", "sv", "ver", "version", "stmt_version()"];
        let mut out = Vec::new();
        for (n, l) in text.lines().enumerate() {
            let t = l.trim_start();
            if t.starts_with("//") || l.contains("base_version(") {
                continue;
            }
            for o in ops {
                for (i, _) in l.match_indices(o) {
                    let (lhs, rhs) = (&l[..i], l[i + o.len()..].trim_start());
                    let word = lhs.rsplit(|c: char| !(c.is_alphanumeric() || c == '_' || c == '.' || c == '(' || c == ')')).next().unwrap_or("");
                    let word = word.rsplit('.').next().unwrap_or("");
                    let tok = rhs.split(|c: char| !(c.is_alphanumeric() || c == '_' || c == ':')).next().unwrap_or("");
                    let lit = tok.rsplit(':').next().unwrap_or("").starts_with("STMT_V") || rhs.chars().next().is_some_and(|c| c.is_ascii_digit());
                    if lit && names.contains(&word) && !word.is_empty() {
                        out.push((n + 1, t.to_string()));
                    }
                }
            }
        }
        out
    }

    /// Raw ==/!= against STMT_V2 or STMT_V3: 0xF4 is neither, so the result
    /// at 0xF4 equals the result at 4. Entry: (file suffix, trimmed line, reason).
    const RAW_EQ_ALLOWED: [(&str, &str, &str); 3] = [
        ("fasr_next/cast_exact.rs", "if sv == STMT_V2 {", "V2 only; 0xF4 != 2 as 4 != 2"),
        ("../verifier/zkml-reduction/src/skel.rs", "stages().full && stmt_version() == zkml_verifier::fasr_next::STMT_V3", "V3 only; 0xF4 != 3 as 4 != 3"),
        ("skel/full.rs", "if sv != zkml_verifier::fasr_next::STMT_V3 || fi.mlp_half.is_some() {", "V3 only; 0xF4 != 3 as 4 != 3"),
    ];

    fn raw_compare_allowed(file: &str, line: &str) -> bool {
        RAW_EQ_ALLOWED.iter().any(|(f, l, _)| file.ends_with(f) && line == *l)
    }

    fn is_inline_mod(l: &str) -> bool {
        let t = l.trim_end();
        ["mod ", "pub mod ", "pub(crate) mod ", "pub(super) mod "]
            .iter()
            .find_map(|p| t.strip_prefix(p))
            .is_some_and(|r| r.ends_with('{'))
    }

    /// Scan text: column-0 test mod blocks blanked, line numbers kept.
    fn prover_text(text: &str) -> Result<String, String> {
        let ls: Vec<&str> = text.lines().collect();
        let (mut out, mut i) = (Vec::with_capacity(ls.len()), 0);
        while i < ls.len() {
            if ls[i].trim_end() == "#[cfg(test)]" {
                let mut j = i + 1;
                while j < ls.len() && (ls[j].trim().is_empty() || ls[j].starts_with("#[")) {
                    j += 1;
                }
                if j < ls.len() && is_inline_mod(ls[j]) {
                    let k = (j + 1..ls.len())
                        .find(|&k| ls[k].trim_end() == "}")
                        .ok_or_else(|| format!("test module at line {} has no column-0 '}}'", j + 1))?;
                    out.extend(std::iter::repeat_n("", k + 1 - i));
                    i = k + 1;
                    continue;
                }
            }
            out.push(ls[i]);
            i += 1;
        }
        Ok(out.join("\n"))
    }

    /// T-DEV7: no raw version compare remains on the prove and verify path
    /// (a real scan; its positive controls are the 4 sites found at 57f043cb),
    /// and the prove entry prints the absorbed statement byte.
    #[test]
    fn tdev7_no_raw_version_compare_and_the_prove_entry_prints_the_byte() {
        let controls = [
            "    Some(if sv == 4 && kind == cast_kind::GATE {",
            "    if zkml_reduction::skel::stmt_version() == zkml_verifier::fasr_next::STMT_V4 {",
            "            if st.stmt_version() == 4 {",
            "            let z = if st.stmt_version() == 4 {",
        ];
        for c in controls {
            assert_eq!(raw_version_compares(c).len(), 1, "the scan must find: {c}");
        }
        assert!(raw_version_compares("    if base_version(sv) == 4 && kind == 1 {").is_empty());
        // Controls: an allowed line is not flagged; the same line elsewhere, or a V4 line, is.
        let al = "    if sv == STMT_V2 {";
        assert_eq!(raw_version_compares(al).len(), 1);
        assert!(raw_compare_allowed("../verifier/zkml-reduction/src/fasr_next/cast_exact.rs", al.trim()));
        assert!(!raw_compare_allowed("../verifier/zkml-reduction/src/other.rs", al.trim()));
        assert!(!raw_compare_allowed("../verifier/zkml-reduction/src/fasr_next/cast_exact.rs", "if sv == STMT_V4 {"));
        // Cut controls: only test modules are skipped, never an inline hook.
        let flag = |t: &str| raw_version_compares(&prover_text(t).unwrap());
        let one = |n: usize| vec![(n, "if sv == 4 {}".to_string())];
        let hook = "fn f(sv: u8) {\n    #[cfg(test)]\n    let _g = 0;\n    if sv == 4 {}\n}";
        assert!(raw_version_compares(hook.split("#[cfg(test)]").next().unwrap()).is_empty(), "old cut");
        assert_eq!(flag(hook), one(4), "a compare after an inline hook");
        let after = "#[cfg(test)]\npub(crate) mod t {\n    fn g(sv: u8) { if sv == 4 {} }\n}\nfn h(sv: u8) {\n    if sv == 4 {}\n}";
        assert_eq!(raw_version_compares(after).len(), 2);
        assert_eq!(flag(after), one(6), "a compare after a test module, not in it");
        let item = "#[cfg(test)]\nfn t() {}\nfn h(sv: u8) {\n    if sv == 4 {}\n}";
        assert_eq!(flag(item), one(4), "a test fn is no module");
        let decl = "#[cfg(test)]\nmod t;\nfn h(sv: u8) {\n    if sv == 4 {}\n}";
        assert_eq!(flag(decl), one(4), "a mod declaration is no module body");
        assert!(prover_text("#[cfg(test)]\nmod t {\n    fn g() {}").is_err(), "an open module");
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut files = Vec::new();
        for d in ["src", "../verifier/zkml-reduction/src", "../verifier/zkml-verifier/src"] {
            let mut st = vec![root.join(d)];
            while let Some(p) = st.pop() {
                for e in std::fs::read_dir(&p).unwrap().flatten() {
                    let q = e.path();
                    if q.is_dir() {
                        st.push(q);
                    } else if q.extension().is_some_and(|x| x == "rs") {
                        files.push(q);
                    }
                }
            }
        }
        let (mut scanned, mut allowed, mut bad) = (0usize, 0usize, Vec::new());
        for f in &files {
            let name = f.to_string_lossy().to_string();
            if name.contains("test") {
                continue;
            }
            let text = std::fs::read_to_string(f).unwrap();
            let body = prover_text(&text).unwrap_or_else(|e| panic!("{name}: {e}"));
            scanned += body.lines().filter(|l| l.contains("version")).count();
            for (n, l) in raw_version_compares(&body) {
                if raw_compare_allowed(&name, &l) {
                    allowed += 1;
                    continue;
                }
                bad.push(format!("{name}:{n}: {l}"));
            }
        }
        assert!(allowed >= 3, "the allowlist matched {allowed} lines, expected 3");
        assert!(scanned >= 1000, "the scan read {scanned} version lines (the old cut read 973)");
        assert!(bad.is_empty(), "raw version compares:\n{}", bad.join("\n"));
        let prove = std::fs::read_to_string(root.join("src/bin/zkml_prove_to_file.rs")).unwrap();
        assert_eq!(prove.matches("[STMT-VERSION] sb14_byte8=").count(), 2, "both arms print the line");
        assert!(prove.contains("t1_mode={}"));
    }
}
