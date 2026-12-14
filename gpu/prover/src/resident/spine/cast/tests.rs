#![cfg(test)]
use super::*;
use crate::bf16::Bf16;
use crate::fp8::Fp8;
use crate::wide::fixed_point_to_field;
use ark_ff::UniformRand;
use ark_std::rand::Rng;
use ark_std::test_rng;

/// A `2^row_vars × 2^col_vars` wide activation of EXACT dyadics at `frac_bits`
/// (random small signed magnitudes) — the only inputs `cast_values` accepts.
fn rand_wide(row_vars: usize, col_vars: usize, frac_bits: u32, rng: &mut impl Rng) -> Vec<B> {
    let n = (1usize << row_vars) * (1usize << col_vars);
    (0..n)
        .map(|_| {
            let sign = rng.gen_bool(0.5);
            let mag: u64 = rng.gen_range(0..(1u64 << 20)); // < 2^20, well inside the cast domain
            fixed_point_to_field::<B>(sign, mag, frac_bits)
        })
        .collect()
}

fn rand_ext(n: usize, rng: &mut impl Rng) -> Vec<E> {
    (0..n).map(|_| E::rand(rng)).collect()
}

/// GATE (bit-exactness): the resident chain, the per-op chain, and the
/// production `cast_values`-based reference must all produce the identical
/// claimed sum, for every packed cast format. The claim the transcript
/// absorbs is independent of whether the re-embedded cast output was kept
/// resident or round-tripped through host.
#[test]
fn cast_resident_bitexact() {
    let mut rng = test_rng();
    let frac_bits = 8;
    for &(rv, cv) in &[(3usize, 4usize), (5, 3), (2, 5)] {
        let wide = rand_wide(rv, cv, frac_bits, &mut rng);
        let eq = rand_ext(1 << rv, &mut rng); // collapse_rows → len == rows
        let f = rand_ext(1 << cv, &mut rng); // g has len == cols

        // FP8 operand cast.
        let (s_per_op, _) = cast_chain_per_op::<Fp8>(&wide, frac_bits, &eq, &f, rv, cv);
        let (s_res, _) = cast_chain_resident::<Fp8>(&wide, frac_bits, &eq, &f, rv, cv);
        let s_ref = cast_chain_reference::<Fp8>(&wide, frac_bits, &eq, &f, rv, cv);
        assert_eq!(s_per_op, s_ref, "fp8 per-op != reference ({rv},{cv})");
        assert_eq!(s_res, s_ref, "fp8 resident != reference ({rv},{cv})");
        assert_eq!(s_res, s_per_op, "fp8 resident != per-op ({rv},{cv})");

        // BF16 activation-stream cast (same chain, wider range).
        let (b_per_op, _) = cast_chain_per_op::<Bf16>(&wide, frac_bits, &eq, &f, rv, cv);
        let (b_res, _) = cast_chain_resident::<Bf16>(&wide, frac_bits, &eq, &f, rv, cv);
        let b_ref = cast_chain_reference::<Bf16>(&wide, frac_bits, &eq, &f, rv, cv);
        assert_eq!(b_per_op, b_ref, "bf16 per-op != reference ({rv},{cv})");
        assert_eq!(b_res, b_ref, "bf16 resident != reference ({rv},{cv})");
        assert_eq!(b_res, b_per_op, "bf16 resident != per-op ({rv},{cv})");
    }
}

/// GATE (residency contract / ledger): the resident chain must eliminate
/// EXACTLY the re-embedded cast-output round-trip the per-op chain pays — one
/// D→H + one H→D of the O(rows·cols) operand — and nothing else. And in the
/// resident chain the ONLY thing that comes back D→H is the scalar sum (the
/// FS transcript value): the cast output and the restricted operand never
/// cross the bus. This is the residency-ledger assertion arch §2 requires.
#[test]
fn cast_resident_eliminates_the_roundtrip() {
    let mut rng = test_rng();
    let (rv, cv) = (4usize, 5usize);
    let (rows, cols) = (1usize << rv, 1usize << cv);
    let frac_bits = 8;
    let wide = rand_wide(rv, cv, frac_bits, &mut rng);
    let eq = rand_ext(rows, &mut rng);
    let f = rand_ext(cols, &mut rng);

    let (_, l_per_op) = cast_chain_per_op::<Fp8>(&wide, frac_bits, &eq, &f, rv, cv);
    let (_, l_res) = cast_chain_resident::<Fp8>(&wide, frac_bits, &eq, &f, rv, cv);

    let operand_bytes = rows * cols * BASE_ELEM_BYTES; // |x| = 2^rv · 2^cv
    assert_eq!(
        l_per_op.d2h_bytes - l_res.d2h_bytes,
        operand_bytes,
        "eliminated D→H must equal the re-embedded cast-operand size"
    );
    assert_eq!(
        l_per_op.h2d_bytes - l_res.h2d_bytes,
        operand_bytes,
        "eliminated H→D must equal the re-embedded cast-operand size"
    );
    assert!(l_res.total_bytes() < l_per_op.total_bytes(), "resident must move strictly less");
    // The invariant: only the scalar FS value returns D→H in the resident
    // chain (no O(2ⁿ) cast/operand buffer re-crosses the bus).
    assert_eq!(l_res.d2h_bytes, EXT_ELEM_BYTES, "resident D→H is just the scalar sum");
}

/// GATE (cast math anchor): the pipeline's `cast_resident` output — read via
/// the resident handle's host view — equals the production `cast_values`
/// re-embedded into the field, bit-for-bit. Pins that the modeled on-device
/// cast+re-embed computes the exact CPU-oracle operand (the box kernel is
/// validated against the same `cast_values` via the drop-in gates), so the
/// resident operand feeding the next matmul is the correct one.
#[test]
fn cast_resident_operand_matches_cast_values() {
    let mut rng = test_rng();
    let (rv, cv) = (5usize, 4usize);
    let frac_bits = 8;
    let wide = rand_wide(rv, cv, frac_bits, &mut rng);

    let mut p = GpuPipeline::new();
    let wide_dev = p.upload_base(&wide);
    let (x_dev, q) = p.cast_resident::<Fp8>(&wide_dev, frac_bits);

    let q_ref: Vec<Fp8> = crate::cast::cast_values::<B, Fp8>(&wide, frac_bits);
    let q_bits: Vec<u32> = q.iter().map(|v| v.to_bits()).collect();
    let q_ref_bits: Vec<u32> = q_ref.iter().map(|v| v.to_bits()).collect();
    assert_eq!(q_bits, q_ref_bits, "cast_resident quantized != cast_values");

    let x_ref: Vec<B> = q_ref.iter().map(|v| v.to_field::<B>()).collect();
    assert_eq!(x_dev.host_view(), &x_ref[..], "cast_resident re-embedded operand != cast_values embedding");
    assert_eq!(x_dev.len(), (1 << rv) * (1 << cv));
}
