// A2b: the cast layout descriptor and the code-table entry.
// Same layout as `src/gpu1to1/model/a2b.rs` (`CastDesc`, `A2bEntry`).
#ifndef ZKML_1TO1_A2B_DESC_CUH
#define ZKML_1TO1_A2B_DESC_CUH

#include <cstddef>
#include <cstdint>

struct CastDesc {
    uint64_t pow2f;
    uint64_t t[2];     // i128 [lo, hi]
    uint64_t hb[2];
    uint64_t woff[2];
    uint32_t n_cols, u_base, v_base, w_base;
    uint32_t nu, nv, nw, w_bits;
    uint32_t scaled, fp8;
    uint32_t u_w[4], v_w[4], w_w[4];
};

struct A2bEntry {
    uint64_t a[2];      // i128 [lo, hi]
    uint64_t second[2];
    uint64_t ok;
    uint64_t pad;
};

static_assert(sizeof(CastDesc) == 144, "CastDesc size");
static_assert(offsetof(CastDesc, t) == 8 && offsetof(CastDesc, hb) == 24, "CastDesc t, hb");
static_assert(offsetof(CastDesc, woff) == 40 && offsetof(CastDesc, n_cols) == 56, "CastDesc woff");
static_assert(offsetof(CastDesc, nu) == 72 && offsetof(CastDesc, scaled) == 88, "CastDesc nu");
static_assert(offsetof(CastDesc, u_w) == 96 && offsetof(CastDesc, w_w) == 128, "CastDesc widths");
static_assert(sizeof(A2bEntry) == 48 && offsetof(A2bEntry, ok) == 32, "A2bEntry layout");

#endif  // ZKML_1TO1_A2B_DESC_CUH
