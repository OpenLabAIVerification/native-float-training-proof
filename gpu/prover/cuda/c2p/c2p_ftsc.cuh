// FT child scalars of 1 stack (d0 D6 fasr.zf.ftsc.v1, D17 R-F): the group (v, h) holds 3
// coordinates t, label (space, f, 3 (4 v + h) + t), cell frame + 16 v + 4 h + t. Cell 3 of every
// group stays 0 (slot zero). The first n_rag levels send 3 children (h < 3). Written from the seed
// on the device; never read back. Same keyed-hash primitive as k_ftbl_scatter; no secret-indexed
// access: every index is public (level, child, coordinate).
#ifndef C2P_FTSC_CUH
#define C2P_FTSC_CUH
#include "c2p_msc.cuh"

namespace c2p {

// `tag` = "fasr.zf.ftsc.v1\0" as 4 LE words.
__global__ void k_ftsc_scatter(uint64_t* slot, const uint32_t* seedp, uint32_t t0, uint32_t t1, uint32_t t2,
                               uint32_t t3, uint32_t space, uint32_t f, uint32_t frame, uint32_t n_lev,
                               uint32_t n_rag) {
  const uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (i >= 12ull * n_lev) return;
  const uint64_t v = i / 12, h = (i / 3) % 4, t = i % 3;
  if (v < n_rag && h == 3) return;
  const uint32_t tag[4] = {t0, t1, t2, t3};
  uint32_t seed[8];
  for (int q = 0; q < 8; q++) seed[q] = seedp[q];
  slot[frame + 16 * v + 4 * h + t] = kind_value(seed, tag, space, f, 3 * (4 * v + h) + t);
}

}  // namespace c2p
#endif
