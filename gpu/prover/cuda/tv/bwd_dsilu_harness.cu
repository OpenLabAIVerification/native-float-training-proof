// Standalone KAT and poison-fill harness for cuda/tv/bwd_dsilu.cu (sm_90).
// Author: Deepak Buddha
//
// Build on GPU box:
//   nvcc -O3 -arch=sm_90 -std=c++17 cuda/tv/bwd_dsilu_harness.cu cuda/tv/bwd_dsilu.cu -o /tmp/tv_bwd_dsilu_harness
// Run:
//   /tmp/tv_bwd_dsilu_harness
//
// Verifies:
//   1. Independent host reference of silu_index + silu_prime_ref FP8 table (480 and OCP448).
//   2. Poison-filled device output buffers (0xDEADBEEFCAFEBABE >= GL_P) overwritten cleanly.
//   3. Strict canonical Goldilocks output (< GL_P) on every element.
//   4. Boundary coverage: zero, +/-subnormals, ties-to-even boundaries, normal carry,
//      saturation, out-of-budget mag >= 2^62, frac_ok = 0, Nano shape S=256 dff=1024 (262,144),
//      non-multiple-of-256 tail sizes, and fused grad_gate = grad_silu * silu_prime.

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" {
int zkml_tv_bwd_dsilu_dev(const uint64_t* d_gate, const uint64_t* d_table_out,
                          uint64_t* d_silu_prime, size_t table_len, size_t n,
                          uint64_t pow2_frac, uint64_t pow2_cap, int frac_ok,
                          int exp2, int format, cudaStream_t s);
int zkml_tv_bwd_dsilu_fused_alloc(const uint64_t* d_gate, const uint64_t* d_grad_silu,
                                  const uint64_t* d_table_out, size_t table_len, size_t n,
                                  uint64_t pow2_frac, uint64_t pow2_cap, int frac_ok,
                                  int exp2, int format, uint64_t** out_silu_prime,
                                  uint64_t** out_grad_gate);
}

namespace {

constexpr uint64_t GL_P = 0xFFFFFFFF00000001ULL;
constexpr uint64_t GL_HALF = (GL_P - 1ULL) / 2ULL;
constexpr uint64_t POISON = 0xDEADBEEFCAFEBABEULL;
constexpr unsigned TABLE_LEN = 256u;

uint64_t gl_mul_host(uint64_t a, uint64_t b) {
    unsigned __int128 prod = (unsigned __int128)a * (unsigned __int128)b;
    return (uint64_t)(prod % (unsigned __int128)GL_P);
}

uint64_t gl_pow_host(uint64_t base, uint64_t exp) {
    uint64_t r = 1ULL;
    while (exp > 0ULL) {
        if (exp & 1ULL) r = gl_mul_host(r, base);
        base = gl_mul_host(base, base);
        exp >>= 1;
    }
    return r;
}

uint64_t gl_pow2_host(int e) {
    if (e >= 0) return gl_pow_host(2ULL, (uint64_t)e);
    uint64_t inv2 = (GL_P + 1ULL) / 2ULL;
    return gl_pow_host(inv2, (uint64_t)(-e));
}

// Independent host reference of Fp8::quantize_dyadic + fp8_rank (no shared code with kernel).
unsigned __int128 host_round_shr(unsigned __int128 num, unsigned sh, bool ocp) {
    if (sh == 0u) return num;
    if (sh > 128u) return 0u;
    if (!ocp) {
        if (sh <= 127u) return (num >> sh) + ((num >> (sh - 1u)) & 1u);
        return (num >> 127u) & 1u;
    }
    unsigned __int128 q = (sh == 128u) ? (unsigned __int128)0 : (num >> sh);
    unsigned __int128 rem = (sh == 128u) ? num : (num & (((unsigned __int128)1 << sh) - 1u));
    unsigned __int128 half = (unsigned __int128)1 << (sh - 1u);
    return (rem > half || (rem == half && (q & 1u) == 1u)) ? (q + 1u) : q;
}

unsigned host_silu_index(uint64_t v, uint64_t pow2_frac, uint64_t pow2_cap,
                         int frac_ok, int exp2, bool ocp) {
    uint64_t scaled = gl_mul_host(v, pow2_frac);
    bool nonneg = scaled <= GL_HALF;
    uint64_t mag = nonneg ? scaled : (GL_P - scaled);
    if (!frac_ok || mag >= (1ULL << 62)) {
        uint64_t s2 = gl_mul_host(v, pow2_cap);
        return (s2 <= GL_HALF) ? (TABLE_LEN - 1u) : 0u;
    }
    if (mag == 0ULL) return 128u;

    unsigned l = 63u - (unsigned)__builtin_clzll(mag);
    int top = (int)l + exp2;
    unsigned max_mant = ocp ? 6u : 7u;
    uint64_t sat_mant = ocp ? 14ULL : 15ULL;

    unsigned e = 0u, m = 0u;
    bool sat = false;
    if (top > 8) {
        sat = true;
    } else if (top == 8) {
        unsigned __int128 a = (exp2 >= 5) ? ((unsigned __int128)mag << (unsigned)(exp2 - 5)) : (unsigned __int128)mag;
        unsigned __int128 b = (exp2 >= 5) ? (unsigned __int128)sat_mant : ((unsigned __int128)sat_mant << (unsigned)(5 - exp2));
        sat = (a >= b);
    }

    if (sat) {
        e = 15u;
        m = max_mant;
    } else if (top <= -7) {
        int se = exp2 + 9;
        unsigned __int128 rm = (se >= 0) ? ((unsigned __int128)mag << (unsigned)se)
                                         : host_round_shr((unsigned __int128)mag, (unsigned)(-se), ocp);
        if (rm >= 8u) {
            e = 1u;
            m = 0u;
        } else {
            e = 0u;
            m = (unsigned)rm;
        }
    } else {
        int ef = top + 7;
        unsigned __int128 num = ((unsigned __int128)(mag - (1ULL << l))) << 3;
        unsigned __int128 rm = host_round_shr(num, l, ocp);
        if (rm >= 8u) {
            ef += 1;
            if (ef > 15) {
                e = 15u;
                m = max_mant;
            } else {
                e = (unsigned)ef;
                m = 0u;
            }
        } else {
            e = (unsigned)ef;
            m = (unsigned)rm;
        }
    }
    unsigned code = (e << 3) | m;
    return nonneg ? (128u + code) : (127u - code);
}

// Host FP8 dequantize and silu_prime_ref(x) = sigma(x) * (1 + x * (1 - sigma(x))).
double fp8_of_rank_dequant(unsigned idx) {
    bool sign = idx < 128u;
    unsigned code = sign ? (127u - idx) : (idx - 128u);
    unsigned e = (code >> 3) & 0xFu;
    unsigned m = code & 0x7u;
    double val = (e == 0u) ? ((double)m * std::ldexp(1.0, -9))
                           : ((1.0 + (double)m / 8.0) * std::ldexp(1.0, (int)e - 7));
    return sign ? -val : val;
}

double silu_prime_ref(double x) {
    double s = 1.0 / (1.0 + std::exp(-x));
    return s + x * s * (1.0 - s);
}

uint64_t quantize_f64_to_field_fp8(double x) {
    // Simple canonical Goldilocks embedding of FP8-quantized real value at 2^-9 grid.
    bool neg = x < 0.0;
    double ax = std::fabs(x);
    if (ax == 0.0) return 0ULL;
    // Clamp to FP8 range and quantize to 2^-9 units for deterministic public table values.
    if (ax > 448.0) ax = 448.0;
    uint64_t units = (uint64_t)std::llround(ax * 512.0);
    uint64_t inv512 = gl_pow2_host(-9);
    uint64_t mag_f = gl_mul_host(units % GL_P, inv512);
    if (!neg || mag_f == 0ULL) return mag_f;
    return GL_P - mag_f;
}

std::vector<uint64_t> build_silu_prime_table() {
    std::vector<uint64_t> tab(TABLE_LEN);
    for (unsigned i = 0u; i < TABLE_LEN; ++i) {
        double x = fp8_of_rank_dequant(i);
        double d = silu_prime_ref(x);
        tab[i] = quantize_f64_to_field_fp8(d);
    }
    return tab;
}

struct SplitMix64 {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint64_t field() { return next() % GL_P; }
};

bool run_case(const char* name, size_t n, uint32_t gate_frac, int64_t gate_shift, int format,
              bool test_fused, uint64_t seed, size_t& total_checked) {
    const bool ocp = (format == 3);
    const int frac_ok = (gate_frac <= 62u) ? 1 : 0;
    const uint32_t cap = gate_frac < 62u ? gate_frac : 62u;
    const uint64_t pow2_frac = gl_pow2_host((int)gate_frac);
    const uint64_t pow2_cap = gl_pow2_host((int)cap);
    int64_t exp2_64 = -((int64_t)gate_frac + gate_shift);
    if (exp2_64 < -4096) exp2_64 = -4096;
    if (exp2_64 > 4096) exp2_64 = 4096;
    const int exp2 = (int)exp2_64;

    std::vector<uint64_t> tab = build_silu_prime_table();
    std::vector<uint64_t> gate(n);
    std::vector<uint64_t> grad_silu(n);
    SplitMix64 rng{seed};

    // Populate edge values at low indices and random dyadic + arbitrary field values elsewhere.
    const uint64_t inv_frac = gl_pow2_host(-(int)gate_frac);
    const uint64_t edges[] = {
        0ULL, 1ULL, GL_P - 1ULL, GL_HALF, GL_HALF + 1ULL,
        gl_mul_host(1ULL, inv_frac),
        GL_P - gl_mul_host(1ULL, inv_frac),
        gl_mul_host(14ULL << 5, inv_frac),
        gl_mul_host(15ULL << 5, inv_frac),
        gl_mul_host(17ULL, inv_frac),
        gl_mul_host(19ULL, inv_frac),
        gl_mul_host((1ULL << 62) - 1ULL, inv_frac),
        gl_mul_host(1ULL << 62, inv_frac),
        GL_P - gl_mul_host(1ULL << 62, inv_frac),
    };
    const size_t n_edges = sizeof(edges) / sizeof(edges[0]);
    for (size_t i = 0; i < n; ++i) {
        if (i < n_edges) {
            gate[i] = edges[i];
        } else if ((i & 3u) == 0u) {
            // Exact dyadic within 24-bit mantissa (both signs) to cover subnormals/normals/ties.
            uint64_t mag = rng.next() & ((1ULL << 24) - 1ULL);
            uint64_t f = gl_mul_host(mag, inv_frac);
            gate[i] = ((rng.next() & 1ULL) && f != 0ULL) ? (GL_P - f) : f;
        } else if ((i & 3u) == 1u) {
            // Small magnitudes 0..63 to hit every tie-to-even boundary and subnormal.
            uint64_t mag = rng.next() & 63ULL;
            uint64_t f = gl_mul_host(mag, inv_frac);
            gate[i] = ((rng.next() & 1ULL) && f != 0ULL) ? (GL_P - f) : f;
        } else {
            gate[i] = rng.field();
        }
        grad_silu[i] = rng.field();
    }

    uint64_t *d_gate = nullptr, *d_tab = nullptr, *d_out = nullptr, *d_gs = nullptr;
    if (cudaMalloc(&d_gate, n * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&d_tab, TABLE_LEN * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&d_out, n * sizeof(uint64_t)) != cudaSuccess) {
        std::fprintf(stderr, "FAIL %s: cudaMalloc failed\n", name);
        return false;
    }

    // Poison output buffer before launch so any unwritten slot is caught.
    std::vector<uint64_t> poison_buf(n, POISON);
    cudaMemcpy(d_gate, gate.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tab, tab.data(), TABLE_LEN * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_out, poison_buf.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice);

    int rc = zkml_tv_bwd_dsilu_dev(d_gate, d_tab, d_out, TABLE_LEN, n, pow2_frac, pow2_cap,
                                   frac_ok, exp2, format, nullptr);
    cudaError_t se = cudaDeviceSynchronize();
    if (rc != 0 || se != cudaSuccess) {
        std::fprintf(stderr, "FAIL %s: kernel rc=%d sync=%d\n", name, rc, (int)se);
        cudaFree(d_gate);
        cudaFree(d_tab);
        cudaFree(d_out);
        return false;
    }

    std::vector<uint64_t> got(n, POISON);
    cudaMemcpy(got.data(), d_out, n * sizeof(uint64_t), cudaMemcpyDeviceToHost);

    for (size_t i = 0; i < n; ++i) {
        if (got[i] == POISON || got[i] >= GL_P) {
            std::fprintf(stderr, "FAIL %s: non-canonical/poison at i=%zu got=0x%llx\n",
                         name, i, (unsigned long long)got[i]);
            cudaFree(d_gate);
            cudaFree(d_tab);
            cudaFree(d_out);
            return false;
        }
        unsigned want_idx = host_silu_index(gate[i], pow2_frac, pow2_cap, frac_ok, exp2, ocp);
        uint64_t want = tab[want_idx];
        if (got[i] != want) {
            std::fprintf(stderr, "FAIL %s: mismatch at i=%zu gate=0x%llx want_idx=%u want=0x%llx got=0x%llx\n",
                         name, i, (unsigned long long)gate[i], want_idx,
                         (unsigned long long)want, (unsigned long long)got[i]);
            cudaFree(d_gate);
            cudaFree(d_tab);
            cudaFree(d_out);
            return false;
        }
        ++total_checked;
    }

    if (test_fused) {
        if (cudaMalloc(&d_gs, n * sizeof(uint64_t)) != cudaSuccess) {
            std::fprintf(stderr, "FAIL %s: cudaMalloc d_gs failed\n", name);
            cudaFree(d_gate);
            cudaFree(d_tab);
            cudaFree(d_out);
            return false;
        }
        cudaMemcpy(d_gs, grad_silu.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice);
        uint64_t *d_sp2 = nullptr, *d_gg = nullptr;
        rc = zkml_tv_bwd_dsilu_fused_alloc(d_gate, d_gs, d_tab, TABLE_LEN, n, pow2_frac, pow2_cap,
                                           frac_ok, exp2, format, &d_sp2, &d_gg);
        if (rc != 0 || d_sp2 == nullptr || d_gg == nullptr) {
            std::fprintf(stderr, "FAIL %s: fused alloc rc=%d\n", name, rc);
            cudaFree(d_gs);
            cudaFree(d_gate);
            cudaFree(d_tab);
            cudaFree(d_out);
            return false;
        }
        std::vector<uint64_t> got_sp(n, POISON), got_gg(n, POISON);
        cudaMemcpy(got_sp.data(), d_sp2, n * sizeof(uint64_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(got_gg.data(), d_gg, n * sizeof(uint64_t), cudaMemcpyDeviceToHost);
        cudaFree(d_sp2);
        cudaFree(d_gg);
        cudaFree(d_gs);

        for (size_t i = 0; i < n; ++i) {
            if (got_sp[i] >= GL_P || got_gg[i] >= GL_P) {
                std::fprintf(stderr, "FAIL %s: fused non-canonical at i=%zu\n", name, i);
                cudaFree(d_gate);
                cudaFree(d_tab);
                cudaFree(d_out);
                return false;
            }
            uint64_t want_gg = gl_mul_host(grad_silu[i], got[i]);
            if (got_sp[i] != got[i] || got_gg[i] != want_gg) {
                std::fprintf(stderr, "FAIL %s: fused mismatch at i=%zu want=0x%llx got=0x%llx\n",
                             name, i, (unsigned long long)want_gg, (unsigned long long)got_gg[i]);
                cudaFree(d_gate);
                cudaFree(d_tab);
                cudaFree(d_out);
                return false;
            }
            ++total_checked;
        }
    }

    cudaFree(d_gate);
    cudaFree(d_tab);
    cudaFree(d_out);
    std::printf("PASS %-24s n=%-7zu format=%d gate_frac=%u gate_shift=%lld\n",
                name, n, format, gate_frac, (long long)gate_shift);
    return true;
}

}  // namespace

int main() {
    size_t total_checked = 0;
    bool ok = true;
    ok = ok && run_case("tail_small_480", 17, 18, 0, 0, true, 0x7E570001ULL, total_checked);
    ok = ok && run_case("tail_small_ocp448", 301, 18, 2, 3, true, 0x7E570002ULL, total_checked);
    ok = ok && run_case("subnormal_shift_ocp", 1024, 12, 8, 3, false, 0x7E570003ULL, total_checked);
    ok = ok && run_case("large_pos_exp_480", 1024, 4, -6, 0, false, 0x7E570004ULL, total_checked);
    ok = ok && run_case("oob_frac_gt62", 513, 65, 0, 3, false, 0x7E570005ULL, total_checked);
    ok = ok && run_case("nano_S256_dff1024", 256ULL * 1024ULL, 18, 0, 3, true, 0x7E570006ULL, total_checked);

    std::printf("checked_elements=%zu\n", total_checked);
    if (ok && total_checked > 0) {
        std::printf("TV_BWD_DSILU_GATE PASS\n");
        return 0;
    }
    std::printf("TV_BWD_DSILU_GATE FAIL\n");
    return 1;
}
