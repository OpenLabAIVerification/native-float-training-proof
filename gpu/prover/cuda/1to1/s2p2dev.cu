// P2GPU: the M_R multiplicities of the range tables on the device.
//
// k_mr_hist counts the values of one limb column of width b into the M_R table
// region at mr_base: mr_base[v] += 1 for every v < 2^b (a value outside its range
// adds nothing). The histogram bin is the (secret) limb value: the write
// address depends on the secret, the approved class "multiplicity / LogUp*
// pushforward" (register row requested). No other secret-dependent address, no
// secret-dependent branch: equal values of a warp are merged with
// __match_any_sync (all 32 lanes execute it) and every lane issues one red (the leader
// adds the group count at its bin, the others add 0 at a private sink word), and the grid and loop bounds come from the public
// length n. Integer counts only: the result is independent of the order.
#include <cuda_runtime.h>
#include <stdint.h>

namespace s2p2 {

constexpr int TPB = 256;
constexpr uint32_t MAX_BLOCKS = 4096;

__global__ void k_mr_hist(const uint64_t* __restrict__ col, uint64_t n, uint32_t b, uint64_t* mr_base,
                          uint64_t* sink) {
  const unsigned full = 0xffffffffu;
  const unsigned lane = threadIdx.x & 31u;
  const uint64_t stride = (uint64_t)gridDim.x * TPB;
  // One private word per thread: a lane that adds nothing writes 0 there (no shared target, no branch).
  uint64_t* mine = sink + ((uint64_t)blockIdx.x * TPB + threadIdx.x);
  for (uint64_t first = 0; first < n; first += stride) {
    const uint64_t j = first + (uint64_t)blockIdx.x * TPB + threadIdx.x;
    const bool in = j < n;
    const uint64_t v = in ? col[j] : 0ull;
    const bool ok = in && ((v >> b) == 0ull);
    const uint64_t key = ok ? v : ~0ull;
    const unsigned m = __match_any_sync(full, key);
    const bool lead = ((unsigned)(__ffs(m) - 1) == lane);
    const bool add = ok && lead;
    unsigned long long* addr = add ? reinterpret_cast<unsigned long long*>(mr_base + v)
                                   : reinterpret_cast<unsigned long long*>(mine);
    const unsigned long long cnt = add ? (unsigned long long)__popc(m) : 0ull;
    atomicAdd(addr, cnt);  // unconditional: the compiler emits RED on every lane, no branch
  }
}

__global__ void k_widen_u32(const uint32_t* __restrict__ src, uint64_t* __restrict__ dst, uint64_t n) {
  const uint64_t stride = (uint64_t)gridDim.x * TPB;
  for (uint64_t j = (uint64_t)blockIdx.x * TPB + threadIdx.x; j < n; j += stride) dst[j] = (uint64_t)src[j];
}

}  // namespace s2p2

// Returns 0, a cudaError_t, or -11 for a bad width or null pointer.
// sink: MAX_BLOCKS * TPB words (public size), only ever receives 0.
extern "C" int zkml_1to1_s2p2_mr_hist(const uint64_t* col, uint64_t n, uint32_t b, uint64_t* mr_base, uint64_t* sink,
                                      cudaStream_t s) {
  (void)cudaGetLastError();
  if (col == nullptr || mr_base == nullptr || sink == nullptr || b == 0 || b > 32) return -11;
  if (n == 0) return 0;
  uint64_t blocks = (n + s2p2::TPB - 1) / s2p2::TPB;
  if (blocks > s2p2::MAX_BLOCKS) blocks = s2p2::MAX_BLOCKS;
  s2p2::k_mr_hist<<<(unsigned)blocks, s2p2::TPB, 0, s>>>(col, n, b, mr_base, sink);
  return (int)cudaGetLastError();
}

// dst[j] = (u64) src[j] for j < n (codes to cell words); public length, no secret-dependent control flow.
extern "C" int zkml_1to1_s2p2_widen_u32(const uint32_t* src, uint64_t* dst, uint64_t n, cudaStream_t s) {
  (void)cudaGetLastError();
  if (src == nullptr || dst == nullptr) return -11;
  if (n == 0) return 0;
  uint64_t blocks = (n + s2p2::TPB - 1) / s2p2::TPB;
  if (blocks > s2p2::MAX_BLOCKS) blocks = s2p2::MAX_BLOCKS;
  s2p2::k_widen_u32<<<(unsigned)blocks, s2p2::TPB, 0, s>>>(src, dst, n);
  return (int)cudaGetLastError();
}
