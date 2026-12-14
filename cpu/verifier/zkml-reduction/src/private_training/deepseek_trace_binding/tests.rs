// Synthetic metadata only: these fabricated digests are NOT valid PCS roots or
// proof evidence. Actual arithmetic+original-root proof tests run separately.
use super::*;
fn fixture(kind: &str) -> Value {
    let mut offset = 0;
    let mut entries = Vec::new();
    for (role, dtype, shape) in [
        (
            "projection-0.forward.compute-weight-bf16",
            "bf16",
            vec![8, 8],
        ),
        ("projection-0.forward.lhs-e4-expanded", "f32", vec![8, 8]),
        ("projection-0.forward.rhs-e4-expanded", "f32", vec![8, 8]),
        ("projection-0.forward.raw-dot-rne32", "f32", vec![8, 8]),
    ] {
        let count = shape.iter().product::<usize>();
        entries.push(json!({"semantic_id":format!("synthetic.{offset}"),"primitive":"synthetic-not-a-proof","scope":"unit","phase":"forward","role":role,"dtype":dtype,"shape":shape,"offset":offset,"count":count,"encoding":if dtype=="bf16"{"bf16-expanded-f32-u32"}else{"raw-u32"}}));
        offset += count;
    }
    let layout = json!({"schema":"deepseek-intermediate-trace-layout-v1","profile_id":PROFILE,"plan_sha256":"11".repeat(32),"entries":entries});
    let root = |hex: &str| json!({"scheme":"native-hiding-pcs-v1","root":hex.repeat(32),"variables":15,"hide":true,"queries":896,"opening_cap":5,"dtype":"u32","shape":[280],"logical_words":280});
    json!({"schema":"deepseek-original-trace-packet-expected-v1","packet_kind":kind,"projection":0,"count":8,"binding":{"profile_id":PROFILE,"run_id":"SYNTHETIC-NOT-PROOF-VALID","step":1,"registration_digest":"22".repeat(32),"record_digest":"33".repeat(32),"trace_header_sha256":"44".repeat(32),"trace_layout_sha256":sha(&canonical(&layout).unwrap())},"layout":layout,"trace_pages":[{"page_index":0,"logical_offset":0,"count":offset,"descriptor":root("55")}],"masters_root":root("66")})
}
#[test]
fn approved_selectors_and_prefix_geometry() {
    let cast = spec(&fixture(CAST)).unwrap();
    assert_eq!(cast.inputs.len(), 8);
    assert_eq!(cast.outputs.len(), 8);
    assert_eq!(cast.origins[0].label, "masters");
    assert_eq!(cast.inputs[0].index, 0);
    assert_eq!(cast.outputs[0].index, 24);
    assert_eq!(cast.origins[1].prefix.len(), 24);
    let dot = spec(&fixture(DOT)).unwrap();
    assert_eq!(dot.inputs.len(), 16);
    assert_eq!(dot.outputs.len(), 1);
    assert_eq!(dot.inputs[0].index, 88);
    assert_eq!(dot.inputs[8].index, 152);
    assert_eq!(dot.outputs[0].index, 216);
}
#[test]
fn shape_orientation_page_alias_profile_rejected() {
    for mutation in 0..7 {
        let mut v = fixture(DOT);
        match mutation {
            0 => v["count"] = json!(1),
            1 => v["layout"]["entries"][1]["shape"] = json!([4, 16]),
            2 => v["trace_pages"][0]["logical_offset"] = json!(1),
            3 => v["masters_root"] = v["trace_pages"][0]["descriptor"].clone(),
            4 => v["binding"]["profile_id"] = json!("old"),
            5 => {
                v["layout"]["entries"][1]["role"] =
                    json!("projection-0.forward-remat.lhs-e4-expanded")
            }
            _ => v["trace_pages"][0]["descriptor"]["hide"] = json!(false),
        }
        if mutation == 1 || mutation == 5 {
            v["binding"]["trace_layout_sha256"] = json!(sha(&canonical(&v["layout"]).unwrap()));
        }
        assert!(spec(&v).is_err(), "mutation {mutation}");
    }
}
#[test]
fn source_conversion_signed_subnormal_and_rne_boundary() {
    let s = spec(&fixture(CAST)).unwrap();
    let input = [
        0x007fffff, 0x807fffff, 0x00000001, 0x80000001, 0x3f808000, 0x3f818000, 0, 0x80000000,
    ];
    let c = compile(&s, &input).unwrap();
    c.circuit.check().unwrap();
    let expected: [u32; 8] = [
        0x00800000, 0x80800000, 0, 0x80000000, 0x3f800000, 0x3f820000, 0, 0x80000000,
    ];
    assert_eq!(c.view[9..], expected.map(B::from));
    let template = compile(&s, &[0; 8]).unwrap();
    assert_eq!(c.circuit.program, template.circuit.program);
    for i in 9..17 {
        let wire = c.groups[0].1[i];
        let mut bad = c.circuit.clone();
        bad.witness[wire] += B::from(1u32);
        assert!(bad.check().is_err());
    }
}
#[test]
fn exact_dot_ports_constrain_output_and_shape() {
    let s = spec(&fixture(DOT)).unwrap();
    let mut input = vec![0; 16];
    input[0] = 256f32.to_bits();
    input[1] = 1f32.to_bits();
    input[2] = 2f32.powi(-8).to_bits();
    input[3] = input[2];
    input[8] = 1f32.to_bits();
    input[9] = input[8];
    input[10] = input[2];
    input[11] = input[2];
    let c = compile(&s, &input).unwrap();
    c.circuit.check().unwrap();
    assert_eq!(c.view[17], B::from(257f32.to_bits() + 1));
    let zero = compile(&s, &[0; 16]).unwrap();
    assert_eq!(c.circuit.program, zero.circuit.program);
    let mut bad = c.circuit.clone();
    bad.witness[c.groups[0].1[17]] += B::from(1u32);
    assert!(bad.check().is_err());
}
