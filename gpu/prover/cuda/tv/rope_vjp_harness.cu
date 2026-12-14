// Standalone KAT, adjoint identity, and poison-fill harness for cuda/tv/rope_vjp.cu (sm_90).
// Author: Deepak Buddha
//
// Build on GPU box:
//   nvcc -O3 -arch=sm_90 -std=c++17 cuda/tv/rope_vjp_harness.cu cuda/tv/rope_vjp.cu -o /tmp/tv_rope_vjp_harness
// Run:
//   /tmp/tv_rope_vjp_harness
//
// Verifies:
//   1. Exact bit-for-bit match against host R^T reference:
//        grad_X[r, j] = C[r, j] * grad_Y[r, j] + S[r, j ^ 1] * grad_Y[r, j ^ 1] mod GL_P
//   2. Adjoint inner-product identity over GF(p):
//        <grad_Y, R(X)> == <R^T(grad_Y), X> mod GL_P
//   3. Poison-filled device output buffer (0xDEADBEEFCAFEBABE >= GL_P) overwritten completely.
//   4. Strict canonical Goldilocks output (< GL_P) including P-1 boundary inputs.
//   5. Shapes: tiny (3x2), non-multiple-of-256 (17x6), Nano head (256x64), long seq (4096x64).

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" {
int zkml_tv_rope_vjp_dev(const uint64_t* d_c, const uint64_t* d_s,
                         const uint64_t* d_grad_y, size_t rows, size_t cols,
                         uint64_t* d_grad_x, cudaStream_t st);
uint64_t* zkml_tv_rope_vjp_alloc(const uint64_t* d_c, const uint64_t* d_s,
                                 const uint64_t* d_grad_y, size_t rows, size_t cols,
                                 int* rc);
}

namespace {

constexpr uint64_t GL_P = 0xFFFFFFFF00000001ULL;
constexpr uint64_t POISON = 0xDEADBEEFCAFEBABEULL;

uint64_t gl_add_host(uint64_t a, uint64_t b) {
    unsigned __int128 s = (unsigned __int128)a + (unsigned __int128)b;
    return (uint64_t)(s % (unsigned __int128)GL_P);
}

uint64_t gl_mul_host(uint64_t a, uint64_t b) {
    unsigned __int128 p = (unsigned __int128)a * (unsigned __int128)b;
    return (uint64_t)(p % (unsigned __int128)GL_P);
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

bool run_case(const char* name, size_t rows, size_t cols, uint64_t seed, size_t& total_checked) {
    const size_t n = rows * cols;
    std::vector<uint64_t> c(n), s(n), x(n), gy(n);
    SplitMix64 rng{seed};

    // Plant extreme canonical boundary pairs (0, 1, P-1, 2^32-1) at the start.
    const uint64_t extreme[] = {0ULL, 1ULL, GL_P - 1ULL, 0xFFFFFFFFULL, GL_P - 2ULL, (GL_P - 1ULL) / 2ULL};
    const size_t n_ext = sizeof(extreme) / sizeof(extreme[0]);
    for (size_t i = 0; i < n; ++i) {
        if (i < n_ext * 2) {
            c[i] = extreme[i % n_ext];
            s[i] = extreme[(i + 1) % n_ext];
            gy[i] = extreme[(i + 2) % n_ext];
            x[i] = extreme[(i + 3) % n_ext];
        } else {
            c[i] = rng.field();
            s[i] = rng.field();
            gy[i] = rng.field();
            x[i] = rng.field();
        }
    }

    uint64_t *d_c = nullptr, *d_s = nullptr, *d_gy = nullptr, *d_gx = nullptr;
    if (cudaMalloc(&d_c, n * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&d_s, n * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&d_gy, n * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&d_gx, n * sizeof(uint64_t)) != cudaSuccess) {
        std::fprintf(stderr, "FAIL %s: cudaMalloc failed\n", name);
        return false;
    }

    // Fill destination buffer with non-canonical poison before kernel launch.
    std::vector<uint64_t> poison_buf(n, POISON);
    cudaMemcpy(d_c, c.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, s.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gy, gy.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gx, poison_buf.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice);

    int rc = zkml_tv_rope_vjp_dev(d_c, d_s, d_gy, rows, cols, d_gx, nullptr);
    cudaError_t se = cudaDeviceSynchronize();
    if (rc != 0 || se != cudaSuccess) {
        std::fprintf(stderr, "FAIL %s: dev kernel rc=%d sync=%d\n", name, rc, (int)se);
        cudaFree(d_c);
        cudaFree(d_s);
        cudaFree(d_gy);
        cudaFree(d_gx);
        return false;
    }

    std::vector<uint64_t> got(n, POISON);
    cudaMemcpy(got.data(), d_gx, n * sizeof(uint64_t), cudaMemcpyDeviceToHost);

    // Also verify allocating entry point matches dev entry bit-for-bit.
    int arc = 0;
    uint64_t* d_alloc = zkml_tv_rope_vjp_alloc(d_c, d_s, d_gy, rows, cols, &arc);
    if (d_alloc == nullptr || arc != 0) {
        std::fprintf(stderr, "FAIL %s: alloc entry rc=%d\n", name, arc);
        cudaFree(d_c);
        cudaFree(d_s);
        cudaFree(d_gy);
        cudaFree(d_gx);
        return false;
    }
    std::vector<uint64_t> got_alloc(n, POISON);
    cudaMemcpy(got_alloc.data(), d_alloc, n * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaFree(d_alloc);

    uint64_t lhs_inner = 0ULL;  // <grad_Y, R(X)>
    uint64_t rhs_inner = 0ULL;  // <R^T(grad_Y), X>

    for (size_t r = 0; r < rows; ++r) {
        for (size_t j = 0; j < cols; ++j) {
            size_t k = r * cols + j;
            size_t sw = r * cols + (j ^ 1ULL);
            if (got[k] == POISON || got[k] >= GL_P || got_alloc[k] != got[k]) {
                std::fprintf(stderr, "FAIL %s: canonical/poison/alloc mismatch at (%zu,%zu)\n", name, r, j);
                cudaFree(d_c);
                cudaFree(d_s);
                cudaFree(d_gy);
                cudaFree(d_gx);
                return false;
            }
            uint64_t want = gl_add_host(gl_mul_host(c[k], gy[k]), gl_mul_host(s[sw], gy[sw]));
            if (got[k] != want) {
                std::fprintf(stderr, "FAIL %s: value mismatch at (%zu,%zu) want=0x%llx got=0x%llx\n",
                             name, r, j, (unsigned long long)want, (unsigned long long)got[k]);
                cudaFree(d_c);
                cudaFree(d_s);
                cudaFree(d_gy);
                cudaFree(d_gx);
                return false;
            }
            uint64_t y_k = gl_add_host(gl_mul_host(c[k], x[k]), gl_mul_host(s[k], x[sw]));
            lhs_inner = gl_add_host(lhs_inner, gl_mul_host(gy[k], y_k));
            rhs_inner = gl_add_host(rhs_inner, gl_mul_host(got[k], x[k]));
            ++total_checked;
        }
    }

    cudaFree(d_c);
    cudaFree(d_s);
    cudaFree(d_gy);
    cudaFree(d_gx);

    if (lhs_inner != rhs_inner) {
        std::fprintf(stderr, "FAIL %s: adjoint identity failed lhs=0x%llx rhs=0x%llx\n",
                     name, (unsigned long long)lhs_inner, (unsigned long long)rhs_inner);
        return false;
    }

    // Negative control: odd cols must be refused with nonzero rc.
    int bad_rc = zkml_tv_rope_vjp_dev(nullptr, nullptr, nullptr, 1, 3, nullptr, nullptr);
    if (bad_rc == 0) {
        std::fprintf(stderr, "FAIL %s: negative control accepted invalid args\n", name);
        return false;
    }

    std::printf("PASS %-24s rows=%-5zu cols=%-4zu n=%-7zu adjoint=ok\n", name, rows, cols, n);
    return true;
}

}  // namespace

int main() {
    size_t total_checked = 0;
    bool ok = true;
    ok = ok && run_case("tiny_3x2", 3, 2, 0x7E570101ULL, total_checked);
    ok = ok && run_case("tail_17x6", 17, 6, 0x7E570102ULL, total_checked);
    ok = ok && run_case("nano_head_256x64", 256, 64, 0x7E570103ULL, total_checked);
    ok = ok && run_case("long_seq_4096x64", 4096, 64, 0x7E570104ULL, total_checked);

    std::printf("checked_elements=%zu\n", total_checked);
    if (ok && total_checked > 0) {
        std::printf("TV_ROPE_VJP_GATE PASS\n");
        return 0;
    }
    std::printf("TV_ROPE_VJP_GATE FAIL\n");
    return 1;
}
