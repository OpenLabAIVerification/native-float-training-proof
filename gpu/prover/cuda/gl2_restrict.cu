// STARK bet, WS6 P1: base-matrix × GF(p^2)-vector GEMV -- the workhorse of the
// ext proving reductions. Restricts a BASE Goldilocks matrix M (rows×cols,
// row-major) by a GF(p^2) eq-vector along one axis:
//   collapse_rows=1: out[c] = Σ_r eq[r]·M[r*cols+c]   (out length cols)
//   collapse_rows=0: out[r] = Σ_c eq[c]·M[r*cols+c]   (out length rows)
// Covers the matmul operand/weight restrictions (f, g) and the Ligero open
// row-combine (open.v). GEMV even under batch (the batch axis is a collapsed
// axis), so this one kernel serves decode / batch / backward reductions
// (WS6_GPU_REDUCTION_PLAN.md). eq entries are EXT_D u64 limbs (ext_field.cuh); M
// and outputs are canonical u64 (out interleaved, coordinate 0 first).

// field_k3: read GF(p^2), 2 u64 and (c0,c1) below as GF(p^3), 3, (c0,c1,c2).
#include "ext_field.cuh"
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>

// collapse_rows: out[c] = Σ_r eq[r]·M[r][c]. Thread per output column c (a fixed
// r has the warp reading M[r*cols+c..] contiguously -> coalesced), BUT tiled
// over rows on grid.y so the row-reduction is parallel: only `cols` threads
// (2^11-2^13) would leave Blackwell (~380K-thread capacity) massively idle and
// stall on memory latency. Each (c, tile ty) sums its row-subset into a partial;
// `reduce_row_tiles` folds the tiles. Adjacent threads still coalesce.
static __global__ void restrict_rows_tiled_kernel(const uint64_t* __restrict__ M, const uint64_t* __restrict__ eq,
                                                  uint64_t* __restrict__ partial, uint32_t rows, uint32_t cols,
                                                  uint32_t rows_per_tile) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    uint32_t r0 = blockIdx.y * rows_per_tile;
    uint32_t r1 = r0 + rows_per_tile;
    if (r1 > rows) r1 = rows;
    extf acc = ext_zero();
    for (uint32_t r = r0; r < r1; ++r) {
        extf e = ext_ld(eq, r);
        acc = ext_add(acc, ext_scale_base(e, M[(size_t)r * cols + c]));
    }
    ext_st(partial + (size_t)blockIdx.y * cols * EXT_D, c, acc);
}

// Fold the per-tile partials: out[c] = Σ_ty partial[ty*cols + c].
static __global__ void reduce_row_tiles(const uint64_t* __restrict__ partial, uint64_t* __restrict__ out,
                                        uint32_t cols, uint32_t n_tiles) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    extf acc = ext_zero();
    for (uint32_t ty = 0; ty < n_tiles; ++ty) {
        acc = ext_add(acc, ext_ld(partial + (size_t)ty * cols * EXT_D, c));
    }
    ext_st(out, c, acc);
}

// Persistent partial scratch for the tiled row-reduction (grows monotonically).
static uint64_t* s_partial = nullptr;
static size_t s_partial_cap = 0;

// Pick a tile count that saturates the device: aim ~256K threads = cols*n_tiles,
// capped by rows (>=1 tile).
static uint32_t pick_row_tiles(uint32_t rows, uint32_t cols) {
    uint32_t want = (uint32_t)((262144u + cols - 1) / cols);
    if (want < 1) want = 1;
    const bool few_cols = want > 256;
    if (want > rows) want = rows;
    if (few_cols) {  // few columns: ~sqrt(rows) tiles balance the row pass and the fold
        uint32_t t = 1;
        while ((uint64_t)(t + 1) * (t + 1) <= rows) t++;
        if (t < want) want = t;
    }
    return want;
}

// Defined below (shared with the eq/out scratch); forward-declared so the
// launcher can grow the tiled-reduction partial buffer.
static int ensure_scratch(uint64_t** buf, size_t* cap, size_t bytes);

// collapse_cols: out[r] = Σ_c eq[c]·M[r][c]. ONE BLOCK PER OUTPUT ROW, the block
// stride-reduces over cols. This is coalesced -- adjacent threads read adjacent
// M[r*cols+c] and eq[c] -- unlike a thread-per-row loop, whose warp reads stride
// by `cols` (uncoalesced, ~3× slower; it made the matmul weight restrict the
// dominant prove cost while the coalesced collapse_rows open.v was 3× cheaper).
#define RC_THREADS 256
static __global__ void restrict_cols_kernel(const uint64_t* __restrict__ M, const uint64_t* __restrict__ eq,
                                            uint64_t* __restrict__ out, uint32_t rows, uint32_t cols) {
    __shared__ extf sh[RC_THREADS];
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint64_t* row = M + (size_t)r * cols;
    uint32_t tid = threadIdx.x;
    extf acc = ext_zero();
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        extf e = ext_ld(eq, c);
        acc = ext_add(acc, ext_scale_base(e, row[c]));
    }
    sh[tid] = acc;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = ext_add(sh[tid], sh[tid + s]);
        __syncthreads();
    }
    if (tid == 0) ext_st(out, r, sh[0]);
}

// Device-pointer entry (launch-only; caller syncs). M device-resident (a
// committed weight/operand); eq/out small.
extern "C" int zkml_gl2_restrict(const uint64_t* d_M, const uint64_t* d_eq, uint64_t* d_out, size_t rows,
                                 size_t cols, int collapse_rows) {
    int threads = 256;
    if (collapse_rows) {
        // Tiled row-reduction (parallel over grid.y) into a partial buffer, then
        // fold the tiles. Single stream, so the fold sees the partials without an
        // explicit sync (the caller's sync covers the pair).
        uint32_t n_tiles = pick_row_tiles((uint32_t)rows, (uint32_t)cols);
        uint32_t rows_per_tile = (uint32_t)((rows + n_tiles - 1) / n_tiles);
        if (ensure_scratch(&s_partial, &s_partial_cap, (size_t)n_tiles * cols * EXT_D * sizeof(uint64_t))) return 3;
        unsigned int bx = (unsigned int)((cols + threads - 1) / threads);
        dim3 grid(bx, n_tiles);
        restrict_rows_tiled_kernel<<<grid, threads>>>(d_M, d_eq, s_partial, (uint32_t)rows, (uint32_t)cols, rows_per_tile);
        reduce_row_tiles<<<bx, threads>>>(s_partial, d_out, (uint32_t)cols, n_tiles);
    } else {
        // One block per output row; the block reduces the row's cols (coalesced).
        restrict_cols_kernel<<<(unsigned int)rows, RC_THREADS>>>(d_M, d_eq, d_out, (uint32_t)rows, (uint32_t)cols);
    }
    return (int)cudaGetLastError();
}

// --- device residency: register a weight ONCE, restrict against it per token ---
// The design pin (WS6): the O(2^24) matrix stays on the GPU across tokens; only
// the small GF(p^2) eq-vector transfers per call, avoiding a per-token H2D of
// the whole weight (which would erase the GPU win).

// Register a host base buffer as a resident device buffer. Returns the device
// pointer (nullptr on failure); free with zkml_gl2_free.
extern "C" uint64_t* zkml_gl2_register(const uint64_t* h, size_t n) {
    uint64_t* d = nullptr;
    if (cudaMalloc(&d, n * sizeof(uint64_t)) != cudaSuccess) return nullptr;
    if (cudaMemcpy(d, h, n * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d);
        return nullptr;
    }
    return d;
}
extern "C" void zkml_gl2_free(uint64_t* d) {
    if (d) cudaFree(d);
}
extern "C" void zkml_gl2_free_scrubbed(uint64_t* d) {
    if (!d) return;
#ifdef ZKML_DEVPOOL_H
    (void)zkml_pool_free_scrubbed_c(d, ZKML_POOL_SITE, cudaStreamLegacy);
#else
    cudaFree(d);
#endif
}

extern "C" int zkml_xfer_h2d(void* d, const void* h, size_t bytes);
extern "C" int zkml_xfer_d2h(void* h, const void* d, size_t bytes);

// zkml_gl2_register through pinned staging, with the pageable copy behind it.
extern "C" uint64_t* zkml_gl2_register_pinned(const uint64_t* h, size_t n) {
    uint64_t* d = nullptr;
    if (cudaMalloc(&d, n * sizeof(uint64_t)) != cudaSuccess) return nullptr;
    if (zkml_xfer_h2d(d, h, n * sizeof(uint64_t)) != 0) {
        cudaFree(d);
        return nullptr;
    }
    return d;
}

// Persistent eq/out scratch, reused across the (sequential) per-token restricts
// so there is no cudaMalloc/Free per call. Grows monotonically; never freed
// (process-lifetime). Single-threaded use (the backward walk is sequential).
static uint64_t* s_eq = nullptr;
static size_t s_eq_cap = 0;
static uint64_t* s_out = nullptr;
static size_t s_out_cap = 0;
static int ensure_scratch(uint64_t** buf, size_t* cap, size_t bytes) {
    if (bytes <= *cap) return 0;
    if (*buf) cudaFree(*buf);
    if (cudaMalloc(buf, bytes) != cudaSuccess) { *buf = nullptr; *cap = 0; return 1; }
    *cap = bytes;
    return 0;
}

// Restrict a RESIDENT device matrix d_M by a host eq-vector; only eq/out move,
// and via reused scratch (no per-call alloc).
extern "C" int zkml_gl2_restrict_dev(const uint64_t* d_M, const uint64_t* h_eq, uint64_t* h_out, size_t rows,
                                     size_t cols, int collapse_rows) {
    size_t n_eq = (collapse_rows ? rows : cols);
    size_t n_out = (collapse_rows ? cols : rows);
    if (ensure_scratch(&s_eq, &s_eq_cap, n_eq * EXT_D * sizeof(uint64_t))) return 1;
    if (ensure_scratch(&s_out, &s_out_cap, n_out * EXT_D * sizeof(uint64_t))) return 2;
    cudaMemcpy(s_eq, h_eq, n_eq * EXT_D * sizeof(uint64_t), cudaMemcpyHostToDevice);
    int rc = zkml_gl2_restrict(d_M, s_eq, s_out, rows, cols, collapse_rows);
    if (rc == 0) {
        cudaError_t e = cudaMemcpy(h_out, s_out, n_out * EXT_D * sizeof(uint64_t), cudaMemcpyDeviceToHost);
        return (int)e;
    }
    return 100 + rc;
}

// Host-buffer convenience for validation/bench (manages device memory).
// h_M: rows*cols base; h_eq: (collapse_rows?rows:cols)*2; h_out: (collapse_rows?
// cols:rows)*2. Returns 0 on success.

// Restrict a RESIDENT device matrix into a NEWLY-ALLOCATED device buffer and
// RETURN its device pointer -- the restricted ext operand STAYS on the device
// (no D->H). The dev-to-dev seam fix: the O(2^n) operand never crosses the bus
// between a restrict and the sum-check that consumes it; only the small eq
// moves H->D (reused scratch). Caller frees via zkml_gl2_free; nullptr on fail.
extern "C" int zkml_gl2_eq_weights_into(const uint64_t* h_point, size_t n_vars, uint64_t* d_out);

// Build eq(h_point, .) directly into s_eq on device, then restrict d_M into d_out.
// Only n_vars public point coords cross H2D; eliminates host eq_weights_ext + 96KB upload.
extern "C" uint64_t* zkml_gl2_restrict_dev2_point(const uint64_t* d_M, const uint64_t* h_point,
                                                  size_t n_vars, size_t rows, size_t cols,
                                                  int collapse_rows) {
    size_t n_eq = (collapse_rows ? rows : cols);
    size_t n_out = (collapse_rows ? cols : rows);
    if (n_vars > 40 || ((size_t)1 << n_vars) != n_eq) return nullptr;
    if (ensure_scratch(&s_eq, &s_eq_cap, n_eq * EXT_D * sizeof(uint64_t))) return nullptr;
    if (zkml_gl2_eq_weights_into(h_point, n_vars, s_eq) != 0) return nullptr;
    uint64_t* d_out = nullptr;
    if (cudaMalloc(&d_out, n_out * EXT_D * sizeof(uint64_t)) != cudaSuccess) return nullptr;
    int rc = zkml_gl2_restrict(d_M, s_eq, d_out, rows, cols, collapse_rows);
    if (rc != 0) { cudaFree(d_out); return nullptr; }
    if (cudaGetLastError() != cudaSuccess) { cudaFree(d_out); return nullptr; }
    return d_out;
}

extern "C" uint64_t* zkml_gl2_restrict_dev2(const uint64_t* d_M, const uint64_t* h_eq, size_t rows,
                                            size_t cols, int collapse_rows) {
    size_t n_eq = (collapse_rows ? rows : cols);
    size_t n_out = (collapse_rows ? cols : rows);
    if (ensure_scratch(&s_eq, &s_eq_cap, n_eq * EXT_D * sizeof(uint64_t))) return nullptr;
    uint64_t* d_out = nullptr;
    if (cudaMalloc(&d_out, n_out * EXT_D * sizeof(uint64_t)) != cudaSuccess) return nullptr;
    cudaMemcpy(s_eq, h_eq, n_eq * EXT_D * sizeof(uint64_t), cudaMemcpyHostToDevice);
    int rc = zkml_gl2_restrict(d_M, s_eq, d_out, rows, cols, collapse_rows);
    if (rc != 0) { cudaFree(d_out); return nullptr; }
    if (cudaGetLastError() != cudaSuccess) { cudaFree(d_out); return nullptr; }
    return d_out;
}

// --- BATCHED restrict (Redesign B): N (resident matrix × eq) restricts in ONE
// launch set. The single-pair path (zkml_gl2_restrict_dev/_dev2) pays a
// cudaDeviceSynchronize + H->D(eq) + D->H(out) PER restrict; a decode/train step
// issues MANY (per matmul operand, per head, per instance), so that per-call
// launch/sync/transfer overhead — not the O(2^n) GEMV math — is the wall (Track B
// residency only moved it ~4.5%). This entry collapses the whole batch to: ONE
// H->D of all eqs (concatenated), all restrict kernels launched BACK-TO-BACK on
// the default stream (no inter-pair sync — same-stream ordering serializes them,
// so the shared row-tile partial scratch is reused safely), ONE
// cudaDeviceSynchronize, ONE D->H of all outputs. Each pair runs the SAME
// restrict_rows_tiled/reduce or restrict_cols kernel as the single-pair call, so
// the result is BIT-IDENTICAL to N separate zkml_gl2_restrict calls (analogous to
// zkml_ozaki_int8_gemm_batched: one malloc/transfer/sync set, buffers reused).
//
// d_ms[i]: device-resident matrix i (rows[i]×cols[i] row-major, canonical u64).
// h_eqs:   concatenated host eq (interleaved c0,c1); pair i's eq is
//          n_eq_i=collapse_rows[i]?rows[i]:cols[i] elements (2·n_eq_i u64), in
//          pair order. h_outs: concatenated outputs, pair i's out is
//          n_out_i=collapse_rows[i]?cols[i]:rows[i] elements (2·n_out_i u64).
static uint64_t* s_beq = nullptr;
static size_t s_beq_cap = 0;
static uint64_t* s_bout = nullptr;
static size_t s_bout_cap = 0;
extern "C" int zkml_gl2_restrict_batched(const uint64_t* const* d_ms, const uint64_t* h_eqs, uint64_t* h_outs,
                                         const uint32_t* rows, const uint32_t* cols, const int* collapse_rows,
                                         size_t n_pairs) {
    if (n_pairs == 0) return 0;
    // Prefix-sum the concatenated eq/out extents (in u64: interleaved => ×2), and
    // find the max row-tile partial extent so the shared s_partial is grown ONCE
    // before the launches (a mid-loop cudaMalloc/Free would force an extra sync).
    size_t total_eq = 0, total_out = 0, max_partial = 0;
    size_t* eq_off = (size_t*)malloc(n_pairs * sizeof(size_t));
    size_t* out_off = (size_t*)malloc(n_pairs * sizeof(size_t));
    if (!eq_off || !out_off) { free(eq_off); free(out_off); return 9; }
    for (size_t i = 0; i < n_pairs; ++i) {
        eq_off[i] = total_eq;
        out_off[i] = total_out;
        size_t n_eq = collapse_rows[i] ? rows[i] : cols[i];
        size_t n_out = collapse_rows[i] ? cols[i] : rows[i];
        total_eq += n_eq * EXT_D;
        total_out += n_out * EXT_D;
        if (collapse_rows[i]) {
            uint32_t n_tiles = pick_row_tiles(rows[i], cols[i]);
            size_t p = (size_t)n_tiles * cols[i] * EXT_D;
            if (p > max_partial) max_partial = p;
        }
    }
    if (ensure_scratch(&s_beq, &s_beq_cap, total_eq * sizeof(uint64_t))) { free(eq_off); free(out_off); return 1; }
    if (ensure_scratch(&s_bout, &s_bout_cap, total_out * sizeof(uint64_t))) { free(eq_off); free(out_off); return 2; }
    if (max_partial && ensure_scratch(&s_partial, &s_partial_cap, max_partial * sizeof(uint64_t))) {
        free(eq_off); free(out_off); return 3;
    }
    cudaMemcpy(s_beq, h_eqs, total_eq * sizeof(uint64_t), cudaMemcpyHostToDevice);
    int threads = 256;
    for (size_t i = 0; i < n_pairs; ++i) {
        const uint64_t* d_M = d_ms[i];
        const uint64_t* d_eq = s_beq + eq_off[i];
        uint64_t* d_out = s_bout + out_off[i];
        uint32_t r = rows[i], c = cols[i];
        if (collapse_rows[i]) {
            uint32_t n_tiles = pick_row_tiles(r, c);
            uint32_t rows_per_tile = (r + n_tiles - 1) / n_tiles;
            unsigned int bx = (unsigned int)((c + threads - 1) / threads);
            dim3 grid(bx, n_tiles);
            restrict_rows_tiled_kernel<<<grid, threads>>>(d_M, d_eq, s_partial, r, c, rows_per_tile);
            reduce_row_tiles<<<bx, threads>>>(s_partial, d_out, c, n_tiles);
        } else {
            restrict_cols_kernel<<<(unsigned int)r, RC_THREADS>>>(d_M, d_eq, d_out, r, c);
        }
    }
    cudaError_t err = cudaGetLastError();
    free(eq_off);
    free(out_off);
    if (err != cudaSuccess) return 100 + (int)err;
    err = cudaMemcpy(h_outs, s_bout, total_out * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    return (int)err;
}

// ============================================================================
// Lane B: device-OUTPUT batched restrict (Stage-2 seam prep).
//
// Identical to zkml_gl2_restrict_batched — SAME one-launch-set discipline (ONE
// H->D of all concatenated eqs into reused s_beq scratch, all restrict kernels
// launched BACK-TO-BACK on the default stream so same-stream ordering serializes
// them and the shared row-tile s_partial is reused safely, ONE
// cudaDeviceSynchronize) and SAME restrict_rows_tiled/reduce_row_tiles /
// restrict_cols kernels — EXCEPT the N outputs are written into a SINGLE
// CONTIGUOUS, NEWLY-ALLOCATED DEVICE buffer whose device pointer is RETURNED,
// with NO D->H. This is the buffer Lane A's device sum-check init
// (zkml_gl2_bsc_init_dev) consumes directly, so the restricted O(2^n) operands
// never cross the bus between the restrict and the sum-check that eats them.
//
// Layout (matches zkml_gl2_restrict_batched's D->H layout): instance i's output
// is n_out_i = collapse_rows[i]?cols[i]:rows[i] GF(p^2) elements (2*n_out_i u64)
// at u64 offset out_offsets[i], a prefix sum over the batch. out_offsets (length
// n_pairs) is written back so the caller / Lane A knows each instance's slice.
// The returned buffer is a FRESH cudaMalloc (owned by the caller, freed via
// zkml_gl2_free) — NOT the persistent s_bout scratch (which the H->D batched path
// overwrites). Bit-identical outputs to zkml_gl2_restrict_batched (same kernels,
// same inputs). On any failure returns nullptr and sets *rc (if non-null).
extern "C" uint64_t* zkml_gl2_restrict_batched_dev(const uint64_t* const* d_ms, const uint64_t* h_eqs,
                                                   const uint32_t* rows, const uint32_t* cols,
                                                   const int* collapse_rows, size_t n_pairs,
                                                   size_t* out_offsets, int* rc) {
    if (rc) *rc = 0;
    if (n_pairs == 0) return nullptr;
    size_t total_eq = 0, total_out = 0, max_partial = 0;
    size_t* eq_off = (size_t*)malloc(n_pairs * sizeof(size_t));
    size_t* out_off = (size_t*)malloc(n_pairs * sizeof(size_t));
    if (!eq_off || !out_off) { free(eq_off); free(out_off); if (rc) *rc = 9; return nullptr; }
    for (size_t i = 0; i < n_pairs; ++i) {
        eq_off[i] = total_eq;
        out_off[i] = total_out;
        size_t n_eq = collapse_rows[i] ? rows[i] : cols[i];
        size_t n_out = collapse_rows[i] ? cols[i] : rows[i];
        total_eq += n_eq * EXT_D;
        total_out += n_out * EXT_D;
        if (collapse_rows[i]) {
            uint32_t n_tiles = pick_row_tiles(rows[i], cols[i]);
            size_t p = (size_t)n_tiles * cols[i] * EXT_D;
            if (p > max_partial) max_partial = p;
        }
    }
    if (ensure_scratch(&s_beq, &s_beq_cap, total_eq * sizeof(uint64_t))) {
        free(eq_off); free(out_off); if (rc) *rc = 1; return nullptr;
    }
    if (max_partial && ensure_scratch(&s_partial, &s_partial_cap, max_partial * sizeof(uint64_t))) {
        free(eq_off); free(out_off); if (rc) *rc = 3; return nullptr;
    }
    // The RETURNED buffer: a fresh device allocation owned by the caller. NOT the
    // persistent s_bout scratch — this buffer must survive past the call to feed a
    // device sum-check, so it cannot be the reused/overwritten scratch.
    uint64_t* d_bout = nullptr;
    if (cudaMalloc(&d_bout, total_out * sizeof(uint64_t)) != cudaSuccess) {
        free(eq_off); free(out_off); if (rc) *rc = 2; return nullptr;
    }
    cudaMemcpy(s_beq, h_eqs, total_eq * sizeof(uint64_t), cudaMemcpyHostToDevice);
    int threads = 256;
    for (size_t i = 0; i < n_pairs; ++i) {
        const uint64_t* d_M = d_ms[i];
        const uint64_t* d_eq = s_beq + eq_off[i];
        uint64_t* d_out = d_bout + out_off[i];
        uint32_t r = rows[i], c = cols[i];
        if (collapse_rows[i]) {
            uint32_t n_tiles = pick_row_tiles(r, c);
            uint32_t rows_per_tile = (r + n_tiles - 1) / n_tiles;
            unsigned int bx = (unsigned int)((c + threads - 1) / threads);
            dim3 grid(bx, n_tiles);
            restrict_rows_tiled_kernel<<<grid, threads>>>(d_M, d_eq, s_partial, r, c, rows_per_tile);
            reduce_row_tiles<<<bx, threads>>>(s_partial, d_out, c, n_tiles);
        } else {
            restrict_cols_kernel<<<(unsigned int)r, RC_THREADS>>>(d_M, d_eq, d_out, r, c);
        }
    }
    cudaError_t err = cudaGetLastError();
    if (out_offsets) memcpy(out_offsets, out_off, n_pairs * sizeof(size_t));
    free(eq_off);
    free(out_off);
    if (err != cudaSuccess) { cudaFree(d_bout); if (rc) *rc = 100 + (int)err; return nullptr; }
    return d_bout;
}

// Download `n` u64 from a device buffer to host (D->H). Validation helper for the
// device-output batched restrict (Lane B gate downloads the resident buffer and
// checks it bit-for-bit vs the CPU restrict). Returns 0 on success.
extern "C" int zkml_gl2_download(const uint64_t* d, uint64_t* h, size_t n) {
    if (cudaMemcpy(h, d, n * sizeof(uint64_t), cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
    return 0;
}

extern "C" int zkml_gl2_download_pinned(const uint64_t* d, uint64_t* h, size_t n) {
    return zkml_xfer_d2h(h, d, n * sizeof(uint64_t));
}

extern "C" int zkml_gl2_restrict_host(const uint64_t* h_M, const uint64_t* h_eq, uint64_t* h_out, size_t rows,
                                      size_t cols, int collapse_rows) {
    size_t n_eq = (collapse_rows ? rows : cols);
    size_t n_out = (collapse_rows ? cols : rows);
    uint64_t *d_M, *d_eq, *d_out;
    if (cudaMalloc(&d_M, rows * cols * sizeof(uint64_t))) return 1;
    if (cudaMalloc(&d_eq, n_eq * EXT_D * sizeof(uint64_t))) { cudaFree(d_M); return 2; }
    if (cudaMalloc(&d_out, n_out * EXT_D * sizeof(uint64_t))) { cudaFree(d_M); cudaFree(d_eq); return 3; }
    cudaMemcpy(d_M, h_M, rows * cols * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_eq, h_eq, n_eq * EXT_D * sizeof(uint64_t), cudaMemcpyHostToDevice);
    int rc = zkml_gl2_restrict(d_M, d_eq, d_out, rows, cols, collapse_rows);
    cudaError_t err = cudaSuccess;
    if (rc == 0) {
        err = cudaMemcpy(h_out, d_out, n_out * EXT_D * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    }
    cudaFree(d_M);
    cudaFree(d_eq);
    cudaFree(d_out);
    return rc == 0 ? (int)err : 100 + rc;
}
