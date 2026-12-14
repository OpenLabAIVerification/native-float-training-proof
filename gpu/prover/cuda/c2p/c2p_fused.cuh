// C2' commit v2: the last NTT pass fused with the salted column-leaf hash and
// the CTA subtree. The final codeword never leaves SMEM and registers.
// 1 CTA = 1 last-pass tile of P = 2^lp consecutive points of 1 block = P
// leaves; P / 2 threads, thread i owns leaves 2i and 2i + 1. Rows arrive in
// groups of 8 on 2 SMEM tiles: the async copy of group g + 1 runs during the
// steps and hashes of group g. Leaf words: 11 header words, then 16 per group,
// so group g completes block g and leaves 11 words for block g + 1 (the
// 4-byte carry of fused_commit 2.3). A radix-2 tail runs on the leaf pair in
// registers; the pair's node is hashed in registers too.
#ifndef C2P_FUSED_CUH
#define C2P_FUSED_CUH

#include "c2p_ntt16.cuh"
#include "c2p_leaf.cuh"

namespace c2p {

#if defined(__CUDACC__)

// Opening mode: the CTA re-encodes 1 listed tile and writes, for each queried
// leaf, 1 record: salt || M x u64 || lp in-tile siblings (bottom-up, 32 B).
struct OpenArgs {
  const uint32_t* tiles;  // [ntiles] global tile ids b * (N / P) + t, block b only
  const uint32_t* mask;   // [ntiles][MW] queried leaves of each tile, MW = (P + 31) / 32
  const uint32_t* first;  // [ntiles] record index of each tile's first queried leaf
  uint8_t* rec;           // [nrec][rec_bytes]; upper siblings filled by k_open_upper
  uint32_t rec_bytes;
  uint32_t* subroot;      // [ntiles][8] recomputed tile roots (self-check)
  uint32_t compact = 0;   // io holds only the listed tiles: CTA i reads slot i
};

// Record index of leaf t of this CTA's tile, or ~0 if t is not queried.
__device__ __forceinline__ uint32_t open_rank(const OpenArgs& oa, int t) {
  const int mw = (((int)blockDim.x << 1) + 31) >> 5;
  const uint32_t* mk = oa.mask + (size_t)blockIdx.x * mw;
  if (!((mk[t >> 5] >> (t & 31)) & 1)) return ~0u;
  uint32_t r = oa.first[blockIdx.x];
  for (int w = 0; w < (t >> 5); w++) r += __popc(mk[w]);
  return r + __popc(mk[t >> 5] & ((1u << (t & 31)) - 1));
}

__device__ __forceinline__ void cp_async8(uint64_t* s, const uint64_t* g) {
  const unsigned sa = (unsigned)__cvta_generic_to_shared(s);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(sa), "l"(g) : "memory");
}

// Rows 8g .. 8g + 7 of the tile at t0 of block b into slots (t, r). Async
// unless first (the coset shift is applied on the way in).
__device__ __forceinline__ void fused_load(uint64_t* tile, const NttArgs& a, int lp, int first, int g, int b,
                                           size_t t0) {
  const size_t N = (size_t)1 << a.logn;
  const int P = 1 << lp;
  if (first) {
#pragma unroll 1
    for (int r = 0; r < 8; r++)
      for (int t = threadIdx.x; t < P; t += blockDim.x)
        tile[tslot<true>(t, r, 3)] = first_in(a, (size_t)8 * g + r, b, t0 + t);
    return;
  }
  // blockDim = P / 2: leaves tid and tid + P / 2; slot(t, r) = slot(t, 0) + r
  const int H = P >> 1, s0 = tslot<true>(threadIdx.x, 0, 3), s1 = tslot<true>(threadIdx.x + H, 0, 3);
  const uint64_t* src = a.io + (size_t)8 * g * a.rstride + (size_t)(b - a.b0) * N + t0 + threadIdx.x;
#pragma unroll
  for (int r = 0; r < 8; r++, src += a.rstride) {
    cp_async8(tile + s0 + r, src);
    cp_async8(tile + s1 + r, src + H);
  }
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

// Radix-16 steps of the last pass (lo = 0) on the padded 8-column tile, 1
// group per thread (P / 2 groups). Step k twiddle: w_(P >> 4k)^(tl q), read
// as W[(tl q) << 4k] from the SMEM table W = w_P^j. Ends after a barrier.
// LP = 9 (the production last pass): tb >= 1 is known per step, so the 16
// slots are s0 + j S with S = 8.5 * 2^tb (immediate offsets).
template <int LP>
__device__ __forceinline__ void last_steps(uint64_t* sm, const uint64_t* W, int lp_rt, int nsteps_rt) {
  const int lp = LP ? LP : lp_rt, nsteps = LP ? LP / 4 : nsteps_rt;
  const int grp = threadIdx.x, g = grp & 7, rest = grp >> 3;
#pragma unroll
  for (int k = 0; k < nsteps; k++) {
    const int tb = lp - 4 * (k + 1), sh = 4 * k;
    const int tl = rest & ((1 << tb) - 1), th = rest >> tb;
    const int tbase = (th << (tb + 4)) | tl;
    const bool lin = LP && tb >= 1;
    const int s0 = tslot<true>(tbase, g, 3), S = (17 << tb) >> 1;  // PIN_LSTEP
    uint64_t v[16];
#pragma unroll
    for (int j = 0; j < 16; j++) v[j] = sm[lin ? s0 + j * S : tslot<true>(tbase + (j << tb), g, 3)];
    dft_bitrev<16>(v);
    if (tb > 0) {  // tb = 0: lowest digit, i = 0, no twiddle
#pragma unroll
      for (int q = 1; q < 16; q++) v[bitrev4(q)] = gl_mul(v[bitrev4(q)], W[(tl * q) << sh]);  // PIN_TWP
    }
#pragma unroll
    for (int j = 0; j < 16; j++) sm[lin ? s0 + j * S : tslot<true>(tbase + (j << tb), g, 3)] = v[j];
    __syncthreads();
  }
}

template <int M, bool SALT = true>
__device__ __forceinline__ void leaf_head(uint32_t buf[16], const LeafArgs& la, const uint32_t salt[8]) {
  buf[0] = la.tree_domain;
  buf[1] = 8u * M;  // PIN_FLEN
  buf[2] = 0;
  if (SALT)
#pragma unroll
    for (int i = 0; i < 8; i++) buf[3 + i] = salt[i];
}

// Block g of 1 leaf: 11 carried words + v0, v1, lo(v2); keeps 11 words.
// Unsalted: 3 carried words + v0 .. v5, lo(v6); keeps 3 words.
template <bool SALT = true>
__device__ __forceinline__ void absorb8(uint32_t cv[8], uint32_t buf[16], const uint64_t v[8], int g) {
  if (!SALT) {
#pragma unroll
    for (int r = 0; r < 6; r++) { buf[3 + 2 * r] = (uint32_t)v[r]; buf[4 + 2 * r] = (uint32_t)(v[r] >> 32); }
    buf[15] = (uint32_t)v[6];
    cmp8(cv, buf, 64, fasr::B3_DERIVE_KEY_MATERIAL | (g == 0 ? fasr::B3_CHUNK_START : 0u), cv);
    buf[0] = (uint32_t)(v[6] >> 32);  // PIN_UCARRY
    buf[1] = (uint32_t)v[7];
    buf[2] = (uint32_t)(v[7] >> 32);
    return;
  }
  buf[11] = (uint32_t)v[0]; buf[12] = (uint32_t)(v[0] >> 32);
  buf[13] = (uint32_t)v[1]; buf[14] = (uint32_t)(v[1] >> 32);
  buf[15] = (uint32_t)v[2];
  cmp8(cv, buf, 64, fasr::B3_DERIVE_KEY_MATERIAL | (g == 0 ? fasr::B3_CHUNK_START : 0u), cv);
  buf[0] = (uint32_t)(v[2] >> 32);  // PIN_FCARRY
#pragma unroll
  for (int r = 3; r < 8; r++) { buf[2 * r - 5] = (uint32_t)v[r]; buf[2 * r - 4] = (uint32_t)(v[r] >> 32); }
}

template <bool SALT = true>
__device__ __forceinline__ void leaf_end(uint32_t cv[8], uint32_t buf[16]) {
  constexpr int HW = SALT ? 11 : 3;
  constexpr uint32_t ZM = SALT ? 0xF800u : 0xFFF8u;
#pragma unroll
  for (int i = HW; i < 16; i++) buf[i] = 0;
  cmp8_z<ZM>(cv, buf, 4 * HW, fasr::B3_DERIVE_KEY_MATERIAL | fasr::B3_CHUNK_END | fasr::B3_ROOT, cv);  // PIN_FEND
}

// Launch with P / 2 threads (P >= 2). 2 CTAs per SM on sm_90 (SMEM 144 P B).
// SALT false: open-profile leaves; records then start with the body.
template <int M, bool OPEN, bool SALT = true>
__global__ void __launch_bounds__(256, 2) k_fused_last(NttArgs a, Pass ps, int first, LeafArgs la, OpenArgs oa) {
  constexpr int RS = SALT ? 32 : 0;
  static_assert(M % 8 == 0 && 4 * (11 + 2 * M) <= 1024, "M rows: multiple of 8, 1 chunk");
  extern __shared__ uint64_t sm[];
  __shared__ uint32_t nkey[8];
  const int lp = ps.lp, P = 1 << lp, tid = threadIdx.x, u0 = 2 * tid;
  Pass p8 = ps;
  p8.logc = 3;  // 8 rows as tile columns; lo = 0, so twiddles ignore the column
  const int TW = tile_words(p8, true);
  uint64_t* W = sm + 2 * TW;
  const size_t N = (size_t)1 << a.logn;
  const int lt = a.logn - lp;  // log2 tiles per block
  const size_t gt = OPEN ? (size_t)oa.tiles[blockIdx.x] : ((size_t)a.b0 << lt) + blockIdx.x;
  const int b = (int)(gt >> lt);
  const size_t t0 = (gt & ((1ull << lt) - 1)) << lp;
  const int bl = (OPEN && oa.compact) ? a.b0 : b;  // io position of the tile
  const size_t tl0 = (OPEN && oa.compact) ? (size_t)blockIdx.x << lp : t0;
  const size_t q = (size_t)b * N + t0 + u0;  // leaf index of u0
  uint32_t riA = ~0u, riB = ~0u;             // record index if queried
  if (OPEN) { riA = open_rank(oa, u0); riB = open_rank(oa, u0 + 1); }
#define C2P_RECA (oa.rec + (size_t)riA * oa.rec_bytes)
#define C2P_RECB (oa.rec + (size_t)riB * oa.rec_bytes)
  for (int i = tid; i < 8; i += blockDim.x) nkey[i] = la.keys[8 + i];
  for (int j = tid; j < P; j += blockDim.x) W[j] = __ldg(a.twp + j);
  fused_load(sm, a, lp, first, 0, bl, tl0);
  uint32_t cvA[8], cvB[8], bA[16], bB[16];
  if (!SALT) {
    leaf_head<M, false>(bA, la, nullptr);
    leaf_head<M, false>(bB, la, nullptr);
  } else {
    uint32_t seed[8], salt[8];
#pragma unroll
    for (int i = 0; i < 8; i++) seed[i] = __ldg(la.seed + i);
    leaf_salt(seed, la.layer, la.oracle, q, salt);
    if (OPEN && riA != ~0u)
#pragma unroll
      for (int i = 0; i < 8; i++) reinterpret_cast<uint32_t*>(C2P_RECA)[i] = salt[i];
    leaf_head<M, SALT>(bA, la, salt);
    leaf_salt(seed, la.layer, la.oracle, q + 1, salt);
    if (OPEN && riB != ~0u)
#pragma unroll
      for (int i = 0; i < 8; i++) reinterpret_cast<uint32_t*>(C2P_RECB)[i] = salt[i];
    leaf_head<M, SALT>(bB, la, salt);
  }
#pragma unroll
  for (int i = 0; i < 8; i++) cvA[i] = cvB[i] = __ldg(la.keys + i);
#pragma unroll 1
  for (int g = 0; g < M / 8; g++) {
    uint64_t* tile = sm + (g & 1) * TW;
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();  // group g is in tile; every hash of group g - 1 is done
    if (g + 1 < M / 8) fused_load(sm + ((g + 1) & 1) * TW, a, lp, first, g + 1, bl, tl0);  // PIN_DBUF
    if (lp == 9) last_steps<9>(tile, W, lp, ps.nsteps);
    else last_steps<0>(tile, W, lp, ps.nsteps);
    if (ps.tailr == 2) { tail_step<4, true>(tile, 8 * P, 3); __syncthreads(); }
    if (ps.tailr == 3) { tail_step<8, true>(tile, 8 * P, 3); __syncthreads(); }
    uint64_t va[8], vb[8];
#pragma unroll
    for (int r = 0; r < 8; r++) { va[r] = tile[tslot<true>(u0, r, 3)]; vb[r] = tile[tslot<true>(u0 + 1, r, 3)]; }  // PIN_FREAD
    if (ps.tailr == 1)
#pragma unroll
      for (int r = 0; r < 8; r++) bfly_pow2_k<0>(va[r], vb[r]);  // PIN_FTAIL radix-2 tail on the pair
    if (OPEN && riA != ~0u)
#pragma unroll
      for (int r = 0; r < 8; r++) reinterpret_cast<uint64_t*>(C2P_RECA + RS)[8 * g + r] = va[r];
    if (OPEN && riB != ~0u)
#pragma unroll
      for (int r = 0; r < 8; r++) reinterpret_cast<uint64_t*>(C2P_RECB + RS)[8 * g + r] = vb[r];
    absorb8<SALT>(cvA, bA, va, g);
    absorb8<SALT>(cvB, bB, vb, g);
  }
  leaf_end<SALT>(cvA, bA);
  leaf_end<SALT>(cvB, bB);
  if (!OPEN && la.dbg_digest)
    for (int i = 0; i < 8; i++) { la.dbg_digest[q * 8 + i] = cvA[i]; la.dbg_digest[(q + 1) * 8 + i] = cvB[i]; }
  uint32_t nd[8];
  node_hash(nkey, cvA, cvB, nd);  // PIN_NODE0
  if (OPEN && riA != ~0u)
#pragma unroll
    for (int i = 0; i < 8; i++) reinterpret_cast<uint32_t*>(C2P_RECA + RS + 8 * M)[i] = cvB[i];  // PIN_PATH0
  if (OPEN && riB != ~0u)
#pragma unroll
    for (int i = 0; i < 8; i++) reinterpret_cast<uint32_t*>(C2P_RECB + RS + 8 * M)[i] = cvA[i];
  __syncthreads();  // the last tile may still be read; the digests reuse it
  uint32_t(*sd)[9] = reinterpret_cast<uint32_t(*)[9]>(sm);
#pragma unroll
  for (int i = 0; i < 8; i++) sd[tid][i] = nd[i];
  __syncthreads();
  if (OPEN)
    subtree_reduce(sd, nkey, oa.subroot + (size_t)blockIdx.x * 8,
                   riA != ~0u ? reinterpret_cast<uint32_t*>(C2P_RECA + RS + 32 + 8 * M) : nullptr,
                   riB != ~0u ? reinterpret_cast<uint32_t*>(C2P_RECB + RS + 32 + 8 * M) : nullptr);
  else
    subtree_reduce(sd, nkey, la.subroots + gt * 8);
#undef C2P_RECA
#undef C2P_RECB
}

// Upper path of each record: siblings at levels lp .. dep - 1 from the stored
// levels (lev[l] = level l nodes). 1 thread per (record, level).
struct UpperArgs {
  const uint64_t* leaf;    // [nrec] leaf index of each record
  uint8_t* rec;
  uint32_t rec_bytes, path_off;  // path_off: byte offset of the path in a record
  int lp, dep;
  const uint32_t* const* lev;    // device array of dep + 1 level pointers
};
__global__ void k_open_upper(UpperArgs u, size_t nrec) {
  const size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  const int nl = u.dep - u.lp;
  if (k >= nrec * nl) return;
  const size_t r = k / nl;
  const int l = u.lp + (int)(k % nl);
  const size_t s = (u.leaf[r] >> l) ^ 1;
  uint32_t* dst = reinterpret_cast<uint32_t*>(u.rec + r * u.rec_bytes + u.path_off) + 8 * l;
  const uint32_t* src = u.lev[l] + s * 8;
#pragma unroll
  for (int i = 0; i < 8; i++) dst[i] = src[i];
}

// 1 tree level: n digests -> n / 2.
__global__ void k_level(const uint32_t* in, size_t half, const uint32_t* keys, uint32_t* out) {
  const size_t j = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (j >= half) return;
  uint32_t l[8], r[8], o[8], nk[8];
#pragma unroll
  for (int i = 0; i < 8; i++) { l[i] = in[2 * j * 8 + i]; r[i] = in[(2 * j + 1) * 8 + i]; nk[i] = __ldg(keys + 8 + i); }
  node_hash(nk, l, r, o);
#pragma unroll
  for (int i = 0; i < 8; i++) out[j * 8 + i] = o[i];
}

#endif  // __CUDACC__

// Dynamic SMEM of the fused kernel: 2 padded 8-column tiles + the twiddle
// table; the digest array reuses tile 0.
inline size_t fused_smem(const Pass& ps) {
  Pass p8 = ps;
  p8.logc = 3;
  return (2 * (size_t)tile_words(p8, true) + ((size_t)1 << ps.lp)) * 8;
}

}  // namespace c2p
#endif
