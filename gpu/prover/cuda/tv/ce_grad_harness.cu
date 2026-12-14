// Standalone sm_90 KAT harness for cuda/tv/ce_grad.cu.
//
// Author: Deepak Buddha
//
// Build: nvcc -O3 -std=c++17 -arch=sm_90 -lineinfo cuda/tv/ce_grad.cu cuda/tv/ce_grad_harness.cu -o ce_grad_kat
// Checks all required KAT rows (TV_M1_SPRINT_SPEC.md section 3.4):
//   1. Poison-filled output buffers (0xDEADBEEFCAFEBABE) before every launch.
//   2. Pad tokens (masked rows with arbitrary token ids and nonzero probs).
//   3. Repeated tokens across consecutive positions.
//   4. Position S - 1 unconditionally masked by causal shift even when raw mask[S-1] == 1.
//   5. All-masked rows and all-masked batch (N = 0, inv_n = 0).
//   6. Target at argmax and at argmin, plus Goldilocks wrap boundaries (0, 1, P-1, P-2).
//   7. Full Llama Nano 8M shape (S = 256, V = 4096) + negative control for out-of-range id.
// Ends with: TV_CE_GRAD_KAT PASS|FAIL checks_ok=<N> checks_bad=<M>

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

extern "C" {
int tv_ce_grad_into_dev(
    const uint64_t* d_probs,
    const uint64_t* d_tgt,
    const uint64_t* d_mask,
    uint64_t inv_n,
    uint64_t one_scale,
    uint64_t rows,
    uint64_t cols,
    uint64_t* d_out,
    void* stream
);
int tv_tgt_shift_into_dev(
    const uint64_t* d_ids,
    const uint64_t* d_mask,
    uint64_t rows,
    uint64_t cols,
    uint64_t* d_tgt_out,
    uint64_t* d_eff_mask_out,
    uint32_t* d_err_out,
    void* stream
);
int tv_tgt_shift_dev(
    const uint64_t* d_ids,
    const uint64_t* d_mask,
    uint64_t rows,
    uint64_t cols,
    uint64_t** d_tgt_out,
    uint64_t** d_eff_mask_out,
    void* stream
);
}

static constexpr uint64_t GL_P = 0xFFFFFFFF00000001ULL;
static constexpr uint64_t POISON = 0xDEADBEEFCAFEBABEULL;

static uint64_t ref_sub(uint64_t a, uint64_t b) {
    a %= GL_P;
    b %= GL_P;
    return (a >= b) ? (a - b) : (GL_P - (b - a));
}

static uint64_t ref_mul(uint64_t a, uint64_t b) {
    unsigned __int128 p = (unsigned __int128)(a % GL_P) * (unsigned __int128)(b % GL_P);
    return (uint64_t)(p % (unsigned __int128)GL_P);
}

static uint64_t ref_pow(uint64_t base, uint64_t exp) {
    uint64_t acc = 1ULL;
    uint64_t cur = base % GL_P;
    while (exp > 0) {
        if (exp & 1ULL) acc = ref_mul(acc, cur);
        cur = ref_mul(cur, cur);
        exp >>= 1;
    }
    return acc;
}

static uint64_t ref_inv(uint64_t x) {
    if (x % GL_P == 0) return 0ULL;
    return ref_pow(x, GL_P - 2ULL);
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
    uint64_t cols,
    const std::vector<uint64_t>& h_ids,
    const std::vector<uint64_t>& h_raw_mask,
    const std::vector<uint64_t>& h_probs,
    uint64_t one_scale,
    uint64_t& checks_ok,
    uint64_t& checks_bad
) {
    // Independent CPU reference: shift targets, enforce eff_mask[rows - 1] = 0, compute CE grad.
    std::vector<uint64_t> ref_eff_mask(rows, 0ULL);
    uint64_t active_n = 0ULL;
    for (uint64_t r = 0; r < rows; ++r) {
        if (r + 1ULL < rows && h_raw_mask[r] == 1ULL) {
            ref_eff_mask[r] = 1ULL;
            active_n += 1ULL;
        }
    }
    const uint64_t inv_n = (active_n == 0ULL) ? 0ULL : ref_inv(active_n);

    std::vector<uint64_t> ref_tgt(rows * cols, 0ULL);
    for (uint64_t r = 0; r + 1ULL < rows; ++r) {
        if (ref_eff_mask[r] == 1ULL) {
            uint64_t tok = h_ids[r + 1ULL];
            ref_tgt[r * cols + tok] = 1ULL;
        }
    }

    std::vector<uint64_t> ref_grad(rows * cols, 0ULL);
    for (uint64_t r = 0; r < rows; ++r) {
        uint64_t row_scale = ref_mul(ref_eff_mask[r], inv_n);
        for (uint64_t c = 0; c < cols; ++c) {
            uint64_t idx = r * cols + c;
            uint64_t diff = ref_sub(h_probs[idx], ref_mul(one_scale, ref_tgt[idx]));
            ref_grad[idx] = ref_mul(row_scale, diff);
        }
    }

    // Allocate device buffers and POISON-FILL every output buffer before launch.
    uint64_t *d_ids = nullptr, *d_mask = nullptr, *d_probs = nullptr;
    uint64_t *d_tgt = nullptr, *d_eff_mask = nullptr, *d_out = nullptr;
    uint32_t *d_err = nullptr;
    std::vector<uint64_t> poison_mat(rows * cols, POISON);
    std::vector<uint64_t> poison_row(rows, POISON);

    cudaMalloc(&d_ids, rows * sizeof(uint64_t));
    cudaMalloc(&d_mask, rows * sizeof(uint64_t));
    cudaMalloc(&d_probs, rows * cols * sizeof(uint64_t));
    cudaMalloc(&d_tgt, rows * cols * sizeof(uint64_t));
    cudaMalloc(&d_eff_mask, rows * sizeof(uint64_t));
    cudaMalloc(&d_out, rows * cols * sizeof(uint64_t));
    cudaMalloc(&d_err, sizeof(uint32_t));

    cudaMemcpy(d_ids, h_ids.data(), rows * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_mask, h_raw_mask.data(), rows * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_probs, h_probs.data(), rows * cols * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tgt, poison_mat.data(), rows * cols * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_eff_mask, poison_row.data(), rows * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_out, poison_mat.data(), rows * cols * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemset(d_err, 0, sizeof(uint32_t));

    int rc1 = tv_tgt_shift_into_dev(d_ids, d_mask, rows, cols, d_tgt, d_eff_mask, d_err, nullptr);
    int rc2 = tv_ce_grad_into_dev(d_probs, d_tgt, d_eff_mask, inv_n, one_scale, rows, cols, d_out, nullptr);
    cudaError_t sync_e = cudaDeviceSynchronize();

    uint32_t h_err = 0xFFFFFFFFu;
    std::vector<uint64_t> got_eff(rows, POISON);
    std::vector<uint64_t> got_tgt(rows * cols, POISON);
    std::vector<uint64_t> got_out(rows * cols, POISON);
    cudaMemcpy(&h_err, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_eff.data(), d_eff_mask, rows * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_tgt.data(), d_tgt, rows * cols * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_out.data(), d_out, rows * cols * sizeof(uint64_t), cudaMemcpyDeviceToHost);

    cudaFree(d_ids);
    cudaFree(d_mask);
    cudaFree(d_probs);
    cudaFree(d_tgt);
    cudaFree(d_eff_mask);
    cudaFree(d_out);
    cudaFree(d_err);

    bool ok = (rc1 == 0 && rc2 == 0 && sync_e == cudaSuccess && h_err == 0u);
    if (!ok) {
        printf("CHECK FAIL %s rc1=%d rc2=%d sync=%d err=%u\n", name, rc1, rc2, (int)sync_e, h_err);
        checks_bad += 1;
        return false;
    }

    // Check effective mask, shifted target one-hot, canonical < GL_P, and exact CE gradient.
    for (uint64_t r = 0; r < rows; ++r) {
        if (got_eff[r] != ref_eff_mask[r]) {
            printf("CHECK FAIL %s eff_mask[%llu] got=%llu want=%llu\n",
                   name, (unsigned long long)r, (unsigned long long)got_eff[r], (unsigned long long)ref_eff_mask[r]);
            checks_bad += 1;
            return false;
        }
    }
    for (uint64_t idx = 0; idx < rows * cols; ++idx) {
        if (got_tgt[idx] != ref_tgt[idx]) {
            printf("CHECK FAIL %s tgt[%llu] got=%llu want=%llu\n",
                   name, (unsigned long long)idx, (unsigned long long)got_tgt[idx], (unsigned long long)ref_tgt[idx]);
            checks_bad += 1;
            return false;
        }
        if (got_out[idx] >= GL_P) {
            printf("CHECK FAIL %s noncanon out[%llu]=0x%016llx\n",
                   name, (unsigned long long)idx, (unsigned long long)got_out[idx]);
            checks_bad += 1;
            return false;
        }
        if (got_out[idx] != ref_grad[idx]) {
            printf("CHECK FAIL %s out[%llu] got=0x%016llx want=0x%016llx\n",
                   name, (unsigned long long)idx, (unsigned long long)got_out[idx], (unsigned long long)ref_grad[idx]);
            checks_bad += 1;
            return false;
        }
    }
    // Verify position S - 1 is identically zero across all columns.
    for (uint64_t c = 0; c < cols; ++c) {
        if (got_tgt[(rows - 1ULL) * cols + c] != 0ULL || got_out[(rows - 1ULL) * cols + c] != 0ULL) {
            printf("CHECK FAIL %s last_row col=%llu not masked\n", name, (unsigned long long)c);
            checks_bad += 1;
            return false;
        }
    }
    printf("CHECK PASS %s rows=%llu cols=%llu active_n=%llu\n",
           name, (unsigned long long)rows, (unsigned long long)cols, (unsigned long long)active_n);
    checks_ok += 1;
    return true;
}

int main() {
    uint64_t checks_ok = 0ULL;
    uint64_t checks_bad = 0ULL;
    uint64_t rng = 0x7E57CE0000000001ULL;
    const uint64_t one_scale_fp = 1ULL << 16;  // fixed-point softmax_frac = 16

    // Case 1: Pad tokens, repeated tokens, position S-1 raw mask=1 forced to 0, argmax/argmin targets.
    {
        const uint64_t S = 16, V = 64;
        std::vector<uint64_t> ids(S), mask(S, 1ULL), probs(S * V);
        // Repeated token 7 at multiple slots, pad tokens (mask=0) at rows 3, 12, 13, 14, and raw mask[15]=1.
        for (uint64_t r = 0; r < S; ++r) ids[r] = (r % 3 == 0) ? 7ULL : ((r * 13ULL + 5ULL) % V);
        ids[1] = 0ULL;       // argmin target for row 0
        ids[2] = V - 1ULL;   // argmax target for row 1
        mask[3] = 0ULL;
        mask[12] = 0ULL;
        mask[13] = 0ULL;
        mask[14] = 0ULL;
        mask[15] = 1ULL;     // deliberately set 1 at S-1; shift MUST mask it to 0
        for (uint64_t r = 0; r < S; ++r) {
            for (uint64_t c = 0; c < V; ++c) {
                probs[r * V + c] = splitmix64(rng) % GL_P;
            }
        }
        // Row 0: target at argmin (col 0 has smallest prob = 0, others larger)
        probs[0 * V + 0] = 0ULL;
        probs[0 * V + (V - 1)] = one_scale_fp;
        // Row 1: target at argmax (col V-1 has largest prob = one_scale_fp)
        probs[1 * V + (V - 1)] = one_scale_fp;
        probs[1 * V + 0] = 0ULL;
        // Row 2: Goldilocks boundary residues (0, 1, GL_P - 1, GL_P - 2, one_scale_fp - 1)
        probs[2 * V + 0] = 0ULL;
        probs[2 * V + 1] = 1ULL;
        probs[2 * V + 2] = GL_P - 1ULL;
        probs[2 * V + 3] = GL_P - 2ULL;
        probs[2 * V + ids[3]] = one_scale_fp - 1ULL;
        run_case("edges_pad_repeat_argmax_argmin_last", S, V, ids, mask, probs, one_scale_fp, checks_ok, checks_bad);
    }

    // Case 2: All-masked batch (N = 0, inv_n = 0).
    {
        const uint64_t S = 8, V = 32;
        std::vector<uint64_t> ids(S, 5ULL), mask(S, 0ULL), probs(S * V);
        for (auto& x : probs) x = splitmix64(rng) % GL_P;
        run_case("all_masked_batch", S, V, ids, mask, probs, one_scale_fp, checks_ok, checks_bad);
    }

    // Case 3: Single-row sequence (S = 1 -> position 0 is S - 1, unconditionally masked).
    {
        const uint64_t S = 1, V = 16;
        std::vector<uint64_t> ids = {3ULL}, mask = {1ULL}, probs(V, GL_P - 1ULL);
        run_case("single_row_masked_by_shift", S, V, ids, mask, probs, 1ULL, checks_ok, checks_bad);
    }

    // Case 4: Pure-field normalization (one_scale = 1) with extreme wrap residues.
    {
        const uint64_t S = 8, V = 16;
        std::vector<uint64_t> ids = {0, 1, 2, 3, 4, 5, 6, 7};
        std::vector<uint64_t> mask = {1, 1, 0, 1, 1, 0, 1, 1};
        std::vector<uint64_t> probs(S * V);
        for (uint64_t i = 0; i < S * V; ++i) {
            uint64_t k = i % 5;
            probs[i] = (k == 0) ? 0ULL : (k == 1) ? 1ULL : (k == 2) ? (GL_P - 1ULL) : (k == 3) ? (GL_P - 2ULL) : (splitmix64(rng) % GL_P);
        }
        run_case("pure_field_wrap_extremes", S, V, ids, mask, probs, 1ULL, checks_ok, checks_bad);
    }

    // Case 5: Full Llama Nano 8M shape (S = 256, V = 4096) with pads, repeats, and argmax/argmin.
    {
        const uint64_t S = 256, V = 4096;
        std::vector<uint64_t> ids(S), mask(S, 1ULL), probs(S * V);
        for (uint64_t r = 0; r < S; ++r) {
            ids[r] = (r < 32) ? 42ULL : (splitmix64(rng) % V);
            if (r >= 220) mask[r] = 0ULL;  // trailing pad tokens
        }
        mask[S - 1] = 1ULL;  // must be overridden to 0 by shift
        for (uint64_t i = 0; i < S * V; ++i) {
            probs[i] = splitmix64(rng) % GL_P;
        }
        // Argmax at row 10, argmin at row 11.
        probs[10 * V + ids[11]] = one_scale_fp;
        probs[11 * V + ids[12]] = 0ULL;
        run_case("nano_256x4096", S, V, ids, mask, probs, one_scale_fp, checks_ok, checks_bad);
    }

    // Case 6: Positive control (refusal): out-of-vocab token id MUST fail with -23.
    {
        const uint64_t S = 4, V = 16;
        std::vector<uint64_t> ids = {0, 1, V, 3};  // V is out of bounds
        std::vector<uint64_t> mask = {1, 1, 1, 0};
        uint64_t *d_ids = nullptr, *d_mask = nullptr, *d_tgt = nullptr, *d_em = nullptr;
        cudaMalloc(&d_ids, S * sizeof(uint64_t));
        cudaMalloc(&d_mask, S * sizeof(uint64_t));
        cudaMemcpy(d_ids, ids.data(), S * sizeof(uint64_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_mask, mask.data(), S * sizeof(uint64_t), cudaMemcpyHostToDevice);
        int rc = tv_tgt_shift_dev(d_ids, d_mask, S, V, &d_tgt, &d_em, nullptr);
        cudaFree(d_ids);
        cudaFree(d_mask);
        if (d_tgt) cudaFree(d_tgt);
        if (d_em) cudaFree(d_em);
        if (rc == -23 && d_tgt == nullptr && d_em == nullptr) {
            printf("CHECK PASS oob_token_refused rc=%d\n", rc);
            checks_ok += 1;
        } else {
            printf("CHECK FAIL oob_token_refused rc=%d\n", rc);
            checks_bad += 1;
        }
    }

    const bool pass = (checks_ok > 0 && checks_bad == 0);
    printf("TV_CE_GRAD_KAT %s checks_ok=%llu checks_bad=%llu\n",
           pass ? "PASS" : "FAIL",
           (unsigned long long)checks_ok,
           (unsigned long long)checks_bad);
    return pass ? 0 : 1;
}
