# Which Ozaki scheme this tree implements

**Short answer:** the integer-unit form of Ozaki scheme I (Ootomo–Ozaki–Yokota),
with every approximation removed so the product is bit-exact in Goldilocks.
It is **not** Ozaki scheme II: there is no CRT anywhere in the tree.

Code: `src/ozaki_int8.rs` (fp8-grid operands), `src/ozaki_grad.rs` (arbitrary
field elements), `cuda/ozaki_operand_planes.cu` → `cuda/ozaki_int8_gemm.cu` →
`cuda/ozaki_recombine.cu` (device path). `src/ozaki_float.rs` is the float-slice
variant, tests only. All arms are OFF by default (`ZKML_OZAKI*`, see the [flag reference](maintenance/FLAGS.md));
the CPU witness GEMM is `matmul_int`, which computes the same field matrix.

## The family

| Scheme | Splitting | GEMMs | Reassembly | Goal |
|---|---|---|---|---|
| Ozaki I, float (Ozaki–Ogita–Oishi–Rump 2012) | mantissa slices against a per-row exponent, sized so slice products and their sums are error-free in the float accumulator | ≤ s², triangle in practice | float, rounds | high-precision float GEMM |
| Ozaki I, integer units (Ootomo–Ozaki–Yokota, IJHPCA 2024, arXiv 2306.11975) | per-row exponent `e_i`; sign-magnitude int8 slices, `BPS = min(⌊(31 − log2 k)/2⌋, 7)` bits each | triangle `j ≤ s − i + 1`, `s(s+1)/2` | fp64 accumulation, rounds | DGEMM to FP64 accuracy |
| Ozaki II (Ozaki–Uchino–Imamura, arXiv 2504.08009) | residues modulo several coprime int8-sized moduli | one per modulus (linear) | Chinese Remainder Theorem | DGEMM emulation |
| **This tree** | one power-of-two scale per operand from the fp8 grid (lossless); **balanced** base-256 digits in `[-128, 127]` | **all** `l_a × l_b` pairs | **mod p** in Goldilocks, exact | bit-exact field product the proof checks |

## What we changed relative to Ootomo–Ozaki–Yokota, and why

Every change removes a source of rounding; the proof checks `C = A·B` over the
field, so any rounding is a failed proof.

1. **Lossless scaling.** fp8 values live on a dyadic grid, so `x = x_int · 2^-s`
   holds exactly with one scale per operand. Their per-row truncation to fixed
   point drops low bits.
2. **Balanced digits, fixed width.** Each digit is an `i8` in `[-128, 127]`; the
   sign rides in the digits. A digit product is at most `2^14`, so int32
   accumulation is exact for `K < 2^17` (Llama-3.2-1B: `K ≤ 2^13`, sums ≤ `2^27`).
   Integer sums are associative, so the tensor core's tile and split-K order
   cannot change the result.
3. **All digit pairs.** They skip the low-order triangle because fp64 rounds it
   away. We cannot: dropping a pair changes the integer. Real fp8 operands need
   3 digits each (e4m3 spans ~2^-9..448), so 9 GEMMs per fp8 GEMM.
4. **Reassembly in the field.** `C = Σ_{i,j} 2^(8(i+j) − s_a − s_b) · lift(A_i·B_j) mod p`;
   `2^-s` is a field inverse, so the unscale is exact too. The only rounding in
   the pipeline is the committed requant/cast afterwards.
5. **Balanced residues (our addition).** A Goldilocks element `g` (e.g. a
   gradient) maps to `g' ∈ (−p/2, p/2]`, which splits into ≤ 9 digits and lifts
   back to exactly `g`. The paper has no counterpart: its inputs are floats.

## Why not the others

- **Float Ozaki I:** the fp32 accumulator holds integers exactly only to `2^24`,
  so bf16 digits in base 256 need `K ≤ 1024`, below Llama's `2048..8192`; it
  needs split-K blocking (`ozaki_float.rs`), and fp8 digits carry only ~4 bits.
  May still win on Blackwell, where float tensor cores outrun int8 — unmeasured.
- **Ozaki II (CRT):** GEMM count grows linearly in moduli instead of
  quadratically in digits. For fp8 forward operands (`|C| < 2^59`, ≈8 moduli)
  that is ~8 GEMMs instead of 9 — no gain for inference. For gradient×gradient
  (~18 moduli vs 81 digit pairs) it would matter; training is parked. Rough
  derivation, not measured.
