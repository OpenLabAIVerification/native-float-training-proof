// Port Ligero RS encode on the C2' radix-16 DIF passes (c2p/c2p_ntt16.cuh),
// then an in-place bit reversal per row. Output = ntt_row_kernel's: natural
// order X[k] = sum_j a[j] w^(jk), w = tw[1] (the port's arkworks root).
//
// The DIF passes leave out[r] = X[bitrev(r)]; the last kernel swaps rows into
// natural order. The in-register DFT16 uses w_16 = 2^156, which holds for
// the port's root rule w_n = 7^((p-1)/n) (ntt16_root_rule_tests in
// gpu_ref_models.rs pins it).
// Static kernels only: the C2' unit keeps its own k_ntt16_pass symbols.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include "c2p/c2p_ntt16.cuh"

namespace {

using c2p::NttArgs;
using c2p::Pass;

// 1 DIF pass of c2p::plan_passes on rows of a.rstride words, in place.
template <bool PAD>
__global__ void __launch_bounds__(512, 1) k_port_pass(NttArgs a, Pass ps) {
  extern __shared__ uint64_t sm[];
  const int T = 1 << (ps.lp + ps.logc);
  uint64_t* rowp = a.io + (size_t)blockIdx.y * a.rstride;
  const size_t G0 = (size_t)blockIdx.x << ps.logc;
  for (int l = threadIdx.x; l < T; l += blockDim.x) {
    int t, g;
    size_t e = c2p::elem_index(ps, G0, l, t, g);
    sm[c2p::tslot<PAD>(t, g, ps.logc)] = rowp[e];
  }
  __syncthreads();
  c2p::run_steps<PAD, false, true>(sm, a, ps, G0);
  for (int l = threadIdx.x; l < T; l += blockDim.x) {
    int t, g;
    size_t e = c2p::elem_index(ps, G0, l, t, g);
    rowp[e] = sm[c2p::tslot<PAD>(t, g, ps.logc)];
  }
}

// In-place bit reversal of rows of 2^L words, L >= 2 TB. Index (a, b, c):
// a top TB bits, c low TB bits. Tile b maps onto tile rev(b): 1 CTA per pair.
template <int TB>
__global__ void __launch_bounds__(256) k_port_bitrev(uint64_t* __restrict__ data, int L, size_t rstride) {
  constexpr int S = 1 << TB;
  __shared__ uint64_t s1[S][S + 1], s2[S][S + 1];
  const int mb = L - 2 * TB;
  const uint32_t b = blockIdx.x;
  const uint32_t br = mb ? (__brev(b) >> (32 - mb)) : 0u;
  if (br < b) return;
  uint64_t* row = data + (size_t)blockIdx.y * rstride;
  const int sh = L - TB;
  for (int i = threadIdx.x; i < S * S; i += blockDim.x) {
    const int a = i >> TB, c = i & (S - 1);
    s1[a][c] = row[((size_t)a << sh) + ((size_t)b << TB) + c];
    if (br != b) s2[a][c] = row[((size_t)a << sh) + ((size_t)br << TB) + c];
  }
  __syncthreads();
  for (int i = threadIdx.x; i < S * S; i += blockDim.x) {
    const int a = i >> TB, c = i & (S - 1);
    const int ra = (int)(__brev((uint32_t)a) >> (32 - TB)), rc = (int)(__brev((uint32_t)c) >> (32 - TB));
    row[((size_t)a << sh) + ((size_t)br << TB) + c] = s1[rc][ra];
    if (br != b) row[((size_t)a << sh) + ((size_t)b << TB) + c] = s2[rc][ra];
  }
}

std::atomic<unsigned long long> g_calls{0};

// 2^12 tiles: at most 36.7 KB of SMEM, so no attribute call is needed.
constexpr int MIN_LOGN = 8, MAX_LOGN = 30, MAX_GRID_Y = 65535, LOGT = 12, THREADS = 128;

}  // namespace

extern "C" int zkml_port_ntt16_supported(size_t n) {
  return n >= ((size_t)1 << MIN_LOGN) && n <= ((size_t)1 << MAX_LOGN) && (n & (n - 1)) == 0;
}

// Successful launches of this path (gates check that the new path ran).
extern "C" unsigned long long zkml_port_ntt16_calls() { return g_calls.load(); }

// Launch-only, on stream st (caller syncs). d_data: m_rows x n row-major,
// d_tw: n / 2 port twiddles. Returns a cudaError_t (0 = ok).
extern "C" int zkml_port_ntt16_on(uint64_t* d_data, const uint64_t* d_tw, size_t m_rows, size_t n,
                                  cudaStream_t st) {
  if (!zkml_port_ntt16_supported(n)) return (int)cudaErrorInvalidValue;
  if (m_rows == 0) return 0;
  int logn = 0;
  while (((size_t)1 << logn) < n) logn++;
  // Launches only: no allocation or attribute call, so a global-mode
  // capture on another thread cannot refuse this path.
  const std::vector<Pass> plan = c2p::plan_passes(logn, LOGT, 3);
  cudaError_t e = cudaSuccess;
  NttArgs a{};
  a.logn = logn;
  a.loge = 0;
  a.twa = d_tw;  // DIRECT: w^k = d_tw[k], k < n / 2
  a.b0 = 0;
  a.nb = 1;
  a.rstride = n;
  for (size_t r0 = 0; !e && r0 < m_rows; r0 += MAX_GRID_Y) {
    const unsigned nr = (unsigned)std::min<size_t>(MAX_GRID_Y, m_rows - r0);
    a.io = d_data + r0 * n;
    for (size_t pi = 0; !e && pi < plan.size(); pi++) {
      const Pass& ps = plan[pi];
      const int T = 1 << (ps.lp + ps.logc);
      const int thr = std::max(32, std::min(T / 16, THREADS));
      const dim3 grid((unsigned)(n >> (ps.lp + ps.logc)), nr);
      const bool pad = c2p::pass_pad(ps);
      const size_t smem = c2p::pass_smem(ps, pad);
      if (pad) k_port_pass<true><<<grid, thr, smem, st>>>(a, ps);
      else k_port_pass<false><<<grid, thr, smem, st>>>(a, ps);
      e = cudaGetLastError();
    }
    if (e) break;
    if (logn >= 10)
      k_port_bitrev<5><<<dim3(1u << (logn - 10), nr), 256, 0, st>>>(a.io, logn, n);
    else
      k_port_bitrev<4><<<dim3(1u << (logn - 8), nr), 256, 0, st>>>(a.io, logn, n);
    e = cudaGetLastError();
  }
  if (!e && g_calls.fetch_add(1) == 0)  // 1 line per process: the path ran
    fprintf(stderr, "[NTT16] radix-16 port encode on (first call %zu rows x 2^%d)\n", m_rows, logn);
  return (int)e;
}
