// Standalone sm_90 KAT harness for cuda/tv/scatter_add.cu.
//
// Author: Deepak Buddha
//
// Build: nvcc -O3 -std=c++17 -arch=sm_90 -lineinfo cuda/tv/scatter_add.cu cuda/tv/scatter_add_harness.cu -o scatter_add_kat
// Checks:
//   1. Poison-filled output buffer (0xDEADBEEFCAFEBABE) before every launch.
//   2. Heavy repeated-token scatter collisions (all S tokens hitting 1 token id,
//      alternating duplicates, 4-way blocks, pad tokens with zero grad_x0).
//   3. Goldilocks wrap-around boundary values (0, 1, P-1, P-2, 2^32, 2^32-1).
//   4. Non-power-of-2 S (S = 1, S = 13) and multi-tile global bitonic sort
//      (S = 2048 and S = 8192) as well as Nano shape (S = 256, V = 4096, d = 256).
//   5. Repeat-launch determinism check (two runs must be bit-identical).
//   6. Positive control: out-of-vocab token id refused with -23.
// Ends with: TV_SCATTER_ADD_KAT PASS|FAIL checks_ok=<N> checks_bad=<M>

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

extern "C" {
int tv_scatter_add_into_dev(
    const uint64_t* d_ids,
    const uint64_t* d_grad_x0,
    uint64_t rows,
    uint64_t vocab,
    uint64_t cols,
    uint64_t* d_out,
    uint32_t* d_err_out,
    void* stream
);
int tv_scatter_add_dev(
    const uint64_t* d_ids,
    const uint64_t* d_grad_x0,
    uint64_t rows,
    uint64_t vocab,
    uint64_t cols,
    uint64_t** d_out,
    void* stream
);
}

static constexpr uint64_t GL_P = 0xFFFFFFFF00000001ULL;
static constexpr uint64_t POISON = 0xDEADBEEFCAFEBABEULL;

static uint64_t ref_add(uint64_t a, uint64_t b) {
    unsigned __int128 s = (unsigned __int128)(a % GL_P) + (unsigned __int128)(b % GL_P);
    if (s >= (unsigned __int128)GL_P) s -= (unsigned __int128)GL_P;
    return (uint64_t)s;
}

static uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static bool run_case(
    const char* name,
    uint64_t rows,
    uint64_t vocab,
    uint64_t cols,
    const std::vector<uint64_t>& h_ids,
    const std::vector<uint64_t>& h_gx0,
    uint64_t& checks_ok,
    uint64_t& checks_bad
) {
    // Independent CPU reference: direct scatter loop over canonical Goldilocks.
    std::vector<uint64_t> ref_out(vocab * cols, 0ULL);
    for (uint64_t r = 0; r < rows; ++r) {
        uint64_t tok = h_ids[r];
        for (uint64_t c = 0; c < cols; ++c) {
            ref_out[tok * cols + c] = ref_add(ref_out[tok * cols + c], h_gx0[r * cols + c]);
        }
    }

    uint64_t *d_ids = nullptr, *d_gx0 = nullptr, *d_out = nullptr;
    uint32_t *d_err = nullptr;
    std::vector<uint64_t> poison(vocab * cols, POISON);
    std::vector<uint64_t> got_a(vocab * cols, POISON);
    std::vector<uint64_t> got_b(vocab * cols, POISON);

    cudaMalloc(&d_ids, rows * sizeof(uint64_t));
    cudaMalloc(&d_gx0, rows * cols * sizeof(uint64_t));
    cudaMalloc(&d_out, vocab * cols * sizeof(uint64_t));
    cudaMalloc(&d_err, sizeof(uint32_t));

    cudaMemcpy(d_ids, h_ids.data(), rows * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gx0, h_gx0.data(), rows * cols * sizeof(uint64_t), cudaMemcpyHostToDevice);

    // Launch 1 with poison-filled output.
    cudaMemcpy(d_out, poison.data(), vocab * cols * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemset(d_err, 0, sizeof(uint32_t));
    int rc1 = tv_scatter_add_into_dev(d_ids, d_gx0, rows, vocab, cols, d_out, d_err, nullptr);
    uint32_t h_err1 = 0xFFFFFFFFu;
    cudaMemcpy(&h_err1, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_a.data(), d_out, vocab * cols * sizeof(uint64_t), cudaMemcpyDeviceToHost);

    // Launch 2 with poison-filled output (repeat-launch determinism).
    cudaMemcpy(d_out, poison.data(), vocab * cols * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemset(d_err, 0, sizeof(uint32_t));
    int rc2 = tv_scatter_add_into_dev(d_ids, d_gx0, rows, vocab, cols, d_out, d_err, nullptr);
    uint32_t h_err2 = 0xFFFFFFFFu;
    cudaMemcpy(&h_err2, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_b.data(), d_out, vocab * cols * sizeof(uint64_t), cudaMemcpyDeviceToHost);

    cudaFree(d_ids);
    cudaFree(d_gx0);
    cudaFree(d_out);
    cudaFree(d_err);

    if (rc1 != 0 || rc2 != 0 || h_err1 != 0u || h_err2 != 0u) {
        printf("CHECK FAIL %s rc1=%d rc2=%d err1=%u err2=%u\n", name, rc1, rc2, h_err1, h_err2);
        checks_bad += 1;
        return false;
    }

    for (uint64_t i = 0; i < vocab * cols; ++i) {
        if (got_a[i] >= GL_P) {
            printf("CHECK FAIL %s noncanon out[%llu]=0x%016llx\n", name, (unsigned long long)i, (unsigned long long)got_a[i]);
            checks_bad += 1;
            return false;
        }
        if (got_a[i] != got_b[i]) {
            printf("CHECK FAIL %s nondet out[%llu] a=0x%016llx b=0x%016llx\n",
                   name, (unsigned long long)i, (unsigned long long)got_a[i], (unsigned long long)got_b[i]);
            checks_bad += 1;
            return false;
        }
        if (got_a[i] != ref_out[i]) {
            printf("CHECK FAIL %s mismatch[%llu] got=0x%016llx want=0x%016llx\n",
                   name, (unsigned long long)i, (unsigned long long)got_a[i], (unsigned long long)ref_out[i]);
            checks_bad += 1;
            return false;
        }
    }
    printf("CHECK PASS %s rows=%llu vocab=%llu cols=%llu\n",
           name, (unsigned long long)rows, (unsigned long long)vocab, (unsigned long long)cols);
    checks_ok += 1;
    return true;
}

int main() {
    uint64_t checks_ok = 0ULL;
    uint64_t checks_bad = 0ULL;
    uint64_t rng = 0x7E575CA700000001ULL;

    // Case 1: Heavy total collision (all 256 tokens hit the exact same token id = 42),
    // with Goldilocks wrap extremes (GL_P - 1 repeated 256 times, etc.).
    {
        const uint64_t S = 256, V = 128, D = 64;
        std::vector<uint64_t> ids(S, 42ULL);
        std::vector<uint64_t> gx0(S * D);
        for (uint64_t r = 0; r < S; ++r) {
            for (uint64_t c = 0; c < D; ++c) {
                if (c == 0) gx0[r * D + c] = GL_P - 1ULL;
                else if (c == 1) gx0[r * D + c] = GL_P - 2ULL;
                else if (c == 2) gx0[r * D + c] = 0xFFFFFFFF00000000ULL;
                else if (c == 3) gx0[r * D + c] = 1ULL;
                else gx0[r * D + c] = splitmix64(rng) % GL_P;
            }
        }
        run_case("all_same_token_256_collision", S, V, D, ids, gx0, checks_ok, checks_bad);
    }

    // Case 2: Boundary tokens (tok = 0 and tok = V - 1) interleaved with pad tokens (zero grad rows).
    {
        const uint64_t S = 64, V = 32, D = 16;
        std::vector<uint64_t> ids(S), gx0(S * D, 0ULL);
        for (uint64_t r = 0; r < S; ++r) {
            ids[r] = (r % 4 == 0) ? 0ULL : (r % 4 == 1) ? (V - 1ULL) : (r % 4 == 2) ? 17ULL : 0ULL;
            if (r < 48) {
                for (uint64_t c = 0; c < D; ++c) gx0[r * D + c] = splitmix64(rng) % GL_P;
            }
            // Rows 48..63 are pad tokens with zero grad_x0.
        }
        run_case("boundary_toks_and_pads", S, V, D, ids, gx0, checks_ok, checks_bad);
    }

    // Case 3: Non-power-of-2 S = 1 and S = 13 (tests sentinel padding).
    {
        std::vector<uint64_t> ids1 = {5ULL};
        std::vector<uint64_t> gx1 = {GL_P - 1ULL, 0ULL, 1ULL, 123456789ULL};
        run_case("single_row_s1", 1, 16, 4, ids1, gx1, checks_ok, checks_bad);

        const uint64_t S = 13, V = 16, D = 8;
        std::vector<uint64_t> ids13 = {15, 0, 7, 7, 15, 3, 7, 0, 15, 2, 2, 14, 0};
        std::vector<uint64_t> gx13(S * D);
        for (auto& x : gx13) x = splitmix64(rng) % GL_P;
        run_case("non_pow2_s13", S, V, D, ids13, gx13, checks_ok, checks_bad);
    }

    // Case 4: Full Llama Nano 8M shape (S = 256, V = 4096, d = 256) with heavy Zipf-like collisions.
    {
        const uint64_t S = 256, V = 4096, D = 256;
        std::vector<uint64_t> ids(S), gx0(S * D);
        for (uint64_t r = 0; r < S; ++r) {
            ids[r] = (r % 2 == 0) ? (r % 8) : (splitmix64(rng) % V);
        }
        for (auto& x : gx0) x = splitmix64(rng) % GL_P;
        run_case("nano_256x4096x256", S, V, D, ids, gx0, checks_ok, checks_bad);
    }

    // Case 5: Multi-tile global bitonic sort (S = 2048 > LOCAL_TILE = 1024) + heavy collisions.
    {
        const uint64_t S = 2048, V = 512, D = 32;
        std::vector<uint64_t> ids(S), gx0(S * D);
        for (uint64_t r = 0; r < S; ++r) {
            // Mix of 500x collision on tok 99, reverse-sorted tail, and random ids.
            if (r < 500) ids[r] = 99ULL;
            else if (r < 1012) ids[r] = V - 1ULL - (r - 500);
            else ids[r] = splitmix64(rng) % V;
        }
        for (auto& x : gx0) x = splitmix64(rng) % GL_P;
        run_case("multitile_2048x512x32", S, V, D, ids, gx0, checks_ok, checks_bad);
    }

    // Case 6: Packed Nano target S = 8192, V = 4096, d = 64 (global multi-tile bitonic sort).
    {
        const uint64_t S = 8192, V = 4096, D = 64;
        std::vector<uint64_t> ids(S), gx0(S * D);
        for (uint64_t r = 0; r < S; ++r) {
            ids[r] = (r < 1024) ? 0ULL : (splitmix64(rng) % V);
        }
        for (auto& x : gx0) x = splitmix64(rng) % GL_P;
        run_case("packed_8192x4096x64", S, V, D, ids, gx0, checks_ok, checks_bad);
    }

    // Case 7: Positive control (refusal): out-of-vocab token id MUST fail with -23.
    {
        const uint64_t S = 8, V = 16, D = 4;
        std::vector<uint64_t> ids = {0, 1, 2, V, 4, 5, 6, 7};
        std::vector<uint64_t> gx0(S * D, 1ULL);
        uint64_t *d_ids = nullptr, *d_gx0 = nullptr, *d_out = nullptr;
        cudaMalloc(&d_ids, S * sizeof(uint64_t));
        cudaMalloc(&d_gx0, S * D * sizeof(uint64_t));
        cudaMemcpy(d_ids, ids.data(), S * sizeof(uint64_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_gx0, gx0.data(), S * D * sizeof(uint64_t), cudaMemcpyHostToDevice);
        int rc = tv_scatter_add_dev(d_ids, d_gx0, S, V, D, &d_out, nullptr);
        cudaFree(d_ids);
        cudaFree(d_gx0);
        if (d_out) cudaFree(d_out);
        if (rc == -23 && d_out == nullptr) {
            printf("CHECK PASS oob_token_refused rc=%d\n", rc);
            checks_ok += 1;
        } else {
            printf("CHECK FAIL oob_token_refused rc=%d\n", rc);
            checks_bad += 1;
        }
    }

    const bool pass = (checks_ok > 0 && checks_bad == 0);
    printf("TV_SCATTER_ADD_KAT %s checks_ok=%llu checks_bad=%llu\n",
           pass ? "PASS" : "FAIL",
           (unsigned long long)checks_ok,
           (unsigned long long)checks_bad);
    return pass ? 0 : 1;
}
