// A4 witness twin: the committed requant witness, one thread per
// element. == zkml-reduction committed_requant::build_witness (H25).
#include <cuda_runtime.h>
#include <cstdint>
#include "k6.cuh"

// Must match `WitParamsC` in src/gpu1to1/a4.rs (repr(C)).
struct A4WitParams {
    uint64_t n;
    uint64_t cpr;
    uint64_t d_cap;     // 2^d_max_bits, <= 2^61
    uint32_t q_bits;    // < 63
    uint32_t n_cols;
    int32_t z_col, sgn_q_col, sgn_r_col, tie_col, q_col, pt_col, wt_col;
    uint32_t g_base[3]; // q, m, t
    uint32_t g_n[3];
    uint32_t g_w[3][8];
    uint32_t block;
};

static __global__ void a4_witness_k(A4WitParams pp, const uint64_t* __restrict__ z2,
                                    const uint64_t* __restrict__ d, uint64_t* const* cols,
                                    int* err) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pp.n) return;
    unsigned __int128 zu = ((unsigned __int128)z2[2 * i + 1] << 64) | z2[2 * i];
    __int128 zi = (__int128)zu;
    uint64_t dd = d[i / pp.cpr];
    if (dd == 0 || dd > pp.d_cap) { *err = 1; return; }
    unsigned __int128 za = zi < 0 ? (unsigned __int128)0 - zu : zu;
    if (za > (unsigned __int128)((GL_P - 1) / 2)) { *err = 1; return; }
    __int128 di = (__int128)dd;
    __int128 q = k6::i128_round_div(zi, di);
    __int128 r = zi - q * di;
    unsigned __int128 qa = q < 0 ? (unsigned __int128)(-q) : (unsigned __int128)q;
    if ((qa >> pp.q_bits) != 0) { *err = 1; return; }
    unsigned __int128 ra = r < 0 ? (unsigned __int128)(-r) : (unsigned __int128)r;
    __int128 t = di - 2 * (__int128)ra;
    if (t < 0) { *err = 1; return; }
    unsigned __int128 vals[3] = {qa, ra, (unsigned __int128)t};
    for (int g = 0; g < 3; ++g) {
        unsigned __int128 v = vals[g];
        for (uint32_t j = 0; j < pp.g_n[g]; ++j) {
            uint32_t w = pp.g_w[g][j];
            cols[pp.g_base[g] + j][i] = (uint64_t)(v & (((unsigned __int128)1 << w) - 1));
            v >>= w;
        }
        if (v != 0) { *err = 1; return; }
    }
    uint64_t t64 = (uint64_t)t;  // t <= 2^61 < p
    int e = 0;
    uint64_t ti = t64 == 0 ? 0 : k6::gl_inv(t64, &e);
    if (e) { *err = 1; return; }
    uint64_t pt = gl_mul(t64, ti);
    cols[pp.z_col][i] = k6::embed_i128(zi);
    cols[pp.sgn_q_col][i] = q < 0 ? 1 : 0;
    cols[pp.sgn_r_col][i] = r < 0 ? 1 : 0;
    cols[pp.tie_col][i] = ti;
    cols[pp.q_col][i] = k6::embed_i128(q);
    cols[pp.pt_col][i] = pt;
    cols[pp.wt_col][i] = gl_mul(gl_sub(1, pt), (uint64_t)qa);  // qa < 2^63 < p
}

extern "C" int zkml_1to1_a4_witness(const A4WitParams* pp, const uint64_t* z2, const uint64_t* d,
                                    uint64_t* const* cols, int* d_err, cudaStream_t s) {
    (void)cudaGetLastError();
    if (pp->n == 0) return 0;
    uint32_t b = pp->block;
    uint64_t g = (pp->n + (b ? b : 1) - 1) / (b ? b : 1);
    a4_witness_k<<<(unsigned)g, b, 0, s>>>(*pp, z2, d, cols, d_err);
    return (int)cudaGetLastError();
}
