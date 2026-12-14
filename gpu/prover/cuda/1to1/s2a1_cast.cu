// The exact-cast code table and the honest cast witness on the device (spec
// v1.2.2 1.5.5, 1.6.2, 1.6.3, 5, 9.1, 9.3; fp8 grid per statement version,
// v1.3.2 10.15). Written from the spec text; the
// host reference is zkml_reduction::cast_exact_ref (oracle only). Every entry
// takes an explicit stream (R-1), refuses the legacy stream, makes no
// allocation and no host sync (R-2), and leaves canonical outputs (R-6).
#include <cuda_runtime.h>
#include <stdint.h>

#include "fasr/blake3.cuh"
#include "fasr/gl64.cuh"

namespace s2a1 {

constexpr int TY_FP8 = 1, TY_BF16 = 2;
// fp8 grid ids (9.3 header byte 8): PIERRE480 AWAY (v2), OCP448 EVEN (v3).
constexpr int G_PIERRE = 1, G_OCP = 2;
constexpr uint32_t F_MIN = 10, F_MAX = 53;
constexpr int64_t CLIP = (int64_t(1) << 62) - 1;
constexpr int64_t BIG = INT64_MAX;
constexpr int64_t KMIN = INT64_MIN;
constexpr uint64_t W62 = uint64_t(1) << 62;

// Error bits (one u32 word per call).
constexpr uint32_t E_WIDE = 1u;      // a tight row with HI - LO >= 2^R
constexpr uint32_t E_VALFRAC = 2u;   // a live bf16 row with no integer VAL
constexpr uint32_t E_TILE = 4u;      // live rows do not tile the domain
constexpr uint32_t E_NONCANON = 8u;  // an input limb >= p
constexpr uint32_t E_OUTSIDE = 16u;  // an input in no fiber of the table

__device__ const char CTX_CODE_TABLE[] = "fasr-zkml 2026-11-06 spec-v1 code table";
constexpr size_t CTX_CODE_TABLE_LEN = sizeof("fasr-zkml 2026-11-06 spec-v1 code table") - 1;

struct Row {
  int64_t val, lo, hi;
  uint8_t sp, sn;
};

__device__ __forceinline__ Row empty_row() { return Row{0, 1, 0, 0, 0}; }

__device__ __forceinline__ int64_t min64(int64_t a, int64_t b) { return a < b ? a : b; }

__device__ __forceinline__ bool live(int64_t lo, int64_t hi, uint8_t sp, uint8_t sn) {
  return sp || sn || lo <= hi;
}

// fp8 E4M3 (bias 7, subnormals): value x 2^10 of a code c < 128.
__device__ __forceinline__ int64_t fp8_a(uint32_t c) {
  uint32_t e = c >> 3, m = c & 7;
  return e == 0 ? int64_t(2 * m) : int64_t(8 + m) << e;
}

// Top finite code and its value: PIERRE 0x7F (480), OCP 0x7E (448).
__host__ __device__ __forceinline__ uint32_t fp8_top(int grid) { return grid == G_OCP ? 0x7E : 0x7F; }
__host__ __device__ __forceinline__ int64_t fp8_sat(int grid) { return grid == G_OCP ? 448 : 480; }

// Does code a keep the midpoint of a and a + 1? AWAY: never; EVEN: a even.
__device__ __forceinline__ int64_t keeps(int grid, uint32_t a) { return grid == G_OCP && (a & 1) == 0; }

// Closed form of 1.6.2 at base frac 10, scaled by s = f - 10.
__device__ Row fp8_pos(uint32_t c, uint32_t f, bool sat, int grid, uint32_t ktop) {
  uint32_t s = f - 10;
  int64_t a = fp8_a(c);
  Row r{a << s, 0, 0, 0, 0};
  if (c == 0) {
    r.hi = (int64_t(1) << s) - 1 + keeps(grid, 0);
    return r;
  }
  r.lo = (((fp8_a(c - 1) + a) / 2) << s) + keeps(grid, c - 1);
  if (c == ktop) {
    if (sat) {
      r.sp = 1;  // T-4: HI holds 0, never read
    } else {
      r.hi = a << s;  // T-5: T = value(ktop) << f (R2': ktop below the grid top)
    }
    return r;
  }
  r.hi = (((a + fp8_a(c + 1)) / 2) << s) - 1 + keeps(grid, c);
  return r;
}

// ktop: the top live magnitude code (the grid top, or the R2' cap below it).
__device__ Row fp8_row(uint32_t code, uint32_t f, bool sat, int grid, uint32_t ktop) {
  uint32_t c = code & 127;
  if (c > ktop) return empty_row();  // above the cap; OCP NaN codes 0x7F, 0xFF
  Row p = fp8_pos(c, f, sat, grid, ktop);
  if (code < 128) return p;
  if (c == 0) {  // -0: w = 0 is +0; the tie at -2^-10: AWAY 0x81, EVEN -0
    int64_t lo = 1 - keeps(grid, 0) - (int64_t(1) << (f - 10));
    return lo > -1 ? empty_row() : Row{0, lo, -1, 0, 0};
  }
  if (c == ktop && sat) return Row{-p.val, 0, -p.lo, 0, 1};
  return Row{-p.val, -p.hi, -p.lo, 0, 0};
}

// n * 2^sh as an owned (inclusive) lower fiber bound: n << sh, or the ceiling.
__device__ __forceinline__ int64_t bnd_lo(int64_t n, int sh) {
  if (sh >= 55) return BIG;
  if (sh >= 0) return n << sh;
  int k = -sh;
  if (k > 62) return 1;
  int64_t q = n >> k;
  return (n & ((int64_t(1) << k) - 1)) ? q + 1 : q;
}

// n * 2^sh as an unowned upper fiber bound: the integer below it.
__device__ __forceinline__ int64_t bnd_hi(int64_t n, int sh) {
  if (sh >= 55) return BIG;
  if (sh >= 0) return (n << sh) - 1;
  int k = -sh;
  if (k > 62) return 0;
  int64_t q = n >> k;
  return (n & ((int64_t(1) << k) - 1)) ? q : q - 1;
}

// bf16 PIERRE_BF16: value of a positive normal code is (128 + m) 2^(E - 134).
// Ladder midpoints are odd x 2^k; FTZ edge 2^-14 is owned by 0x3880.
__device__ Row bf16_pos(uint32_t c, uint32_t f, uint32_t* err) {
  if (c == 0) {
    int64_t m = f >= 14 ? (int64_t(1) << (f - 14)) - 1 : 0;
    return Row{0, -m, m, 0, 0};
  }
  uint32_t E = c >> 7, m = c & 127;
  if (E < 113 || E == 255) return empty_row();
  int e = int(E) - 134, fi = int(f);
  int64_t lo;
  if (c == 0x3880) {
    lo = bnd_lo(1, fi - 14);
  } else if (m > 0) {
    lo = bnd_lo(255 + 2 * int64_t(m), e - 1 + fi);
  } else {
    lo = bnd_lo(511, e - 2 + fi);
  }
  int64_t hi = bnd_hi(257 + 2 * int64_t(m), e - 1 + fi);
  if (lo == BIG || lo > CLIP) return empty_row();
  if (hi == BIG || hi > CLIP) hi = CLIP;  // T-3 clip, HI only
  if (lo > hi) return empty_row();
  // VAL = (128 + m) 2^(e + f) must be an integer on a live row (1.6.2).
  int vs = e + fi;
  int64_t sig = 128 + int64_t(m);
  if (vs > 55 || vs < -7 || (vs < 0 && (sig & ((int64_t(1) << -vs) - 1)) != 0)) {
    atomicOr(err, E_VALFRAC);
    return empty_row();
  }
  return Row{vs >= 0 ? sig << vs : sig >> -vs, lo, hi, 0, 0};
}

__device__ Row bf16_row(uint32_t code, uint32_t f, uint32_t* err) {
  if (code == 0x8000) return empty_row();  // the flush drops the sign
  Row p = bf16_pos(code & 0x7FFF, f, err);
  if (code < 0x8000) return p;
  if (p.lo > p.hi) return empty_row();
  return Row{-p.val, -p.hi, -p.lo, 0, 0};
}

__device__ __forceinline__ uint32_t rank_to_code(uint32_t r, uint32_t rows) {
  uint32_t half = rows >> 1;
  return r < half ? rows - 1 - r : r - half;
}

__global__ void k_ct_rows(int ty, int grid, uint32_t f, int sat, uint32_t ktop, uint32_t rows,
                          int64_t* val, int64_t* lo, int64_t* hi, uint8_t* sp, uint8_t* sn,
                          uint32_t* err) {
  uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= rows) return;
  Row r = ty == TY_FP8 ? fp8_row(c, f, sat != 0, grid, ktop) : bf16_row(c, f, err);
  uint32_t R = ty == TY_FP8 ? f + 6 : 55;
  if (!r.sp && !r.sn && r.lo <= r.hi && uint64_t(r.hi - r.lo) >= (uint64_t(1) << R)) {
    atomicOr(err, E_WIDE);
  }
  val[c] = r.val;
  lo[c] = r.lo;
  hi[c] = r.hi;
  sp[c] = r.sp;
  sn[c] = r.sn;
}

// keys[r] = least lookup key of ranks >= r (ranks sort codes by value).
// A live row's key is its LO (an SN row: -inf); an empty row's is +inf.
// One block of 1024 threads: chunk suffix minima, then a block scan.
__global__ void k_ct_keys(uint32_t rows, const int64_t* lo, const int64_t* hi, const uint8_t* sp,
                          const uint8_t* sn, int64_t* keys) {
  __shared__ int64_t part[1024];
  uint32_t t = threadIdx.x, chunk = (rows + 1023) / 1024;
  uint32_t b = t * chunk, e = b + chunk < rows ? b + chunk : rows;
  int64_t m = BIG;
  for (uint32_t r = e; r > b; r--) {
    uint32_t c = rank_to_code(r - 1, rows);
    int64_t k = !live(lo[c], hi[c], sp[c], sn[c]) ? BIG : (sn[c] ? KMIN : lo[c]);
    m = min64(m, k);
    keys[r - 1] = m;
  }
  part[t] = m;
  __syncthreads();
  for (uint32_t d = 1; d < 1024; d <<= 1) {
    int64_t v = t + d < 1024 ? part[t + d] : BIG;
    __syncthreads();
    part[t] = min64(part[t], v);
    __syncthreads();
  }
  int64_t after = t + 1 < 1024 ? part[t + 1] : BIG;
  for (uint32_t r = b; r < e; r++) keys[r] = min64(keys[r], after);
}

// T-1 tiling: live rows by rank satisfy HI + 1 = next LO, the first LO is
// the bottom of the domain and the last HI its top (or an SP row).
__global__ void k_ct_tile(int ty, int grid, uint32_t f, int sat, uint32_t ktop, uint32_t rows,
                          const int64_t* lo, const int64_t* hi, const uint8_t* sp, const uint8_t* sn,
                          const int64_t* keys, uint32_t* err) {
  uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  int64_t top = ty == TY_FP8 ? fp8_a(ktop) << (f - 10) : CLIP;
  if (r == 0) {
    int64_t bottom = (ty == TY_FP8 && sat) ? KMIN : -top;
    if (keys[0] != bottom) atomicOr(err, E_TILE);
  }
  uint32_t c = rank_to_code(r, rows);
  bool nan = ty == TY_FP8 && (c & 127) > fp8_top(grid);
  if (!live(lo[c], hi[c], sp[c], sn[c])) return;
  if (nan) atomicOr(err, E_TILE);
  bool sat_top = ty == TY_FP8 && sat;
  if ((sp[c] || sn[c]) && !sat_top) atomicOr(err, E_TILE);
  // The SN row is the lowest live rank: rank 0, or rank 1 below an OCP NaN.
  if (sn[c] && r != (ty == TY_FP8 && grid == G_OCP ? 1u : 0u)) atomicOr(err, E_TILE);
  int64_t next = r + 1 < rows ? keys[r + 1] : BIG;
  if (sp[c]) {
    if (next != BIG) atomicOr(err, E_TILE);
  } else if (next == BIG) {
    if (sat_top || hi[c] != top) atomicOr(err, E_TILE);
  } else if (hi[c] == BIG || hi[c] + 1 != next) {
    atomicOr(err, E_TILE);
  }
}

__device__ __forceinline__ void put_le(uint8_t* p, uint64_t v, int n) {
  for (int i = 0; i < n; i++) p[i] = uint8_t(v >> (8 * i));
}

// 9.3 canonical bytes: 20-byte header, then 26 bytes per code.
__global__ void k_ct_bytes(int ty, int grid, uint32_t f, int sat, uint32_t rows, const int64_t* val,
                           const int64_t* lo, const int64_t* hi, const uint8_t* sp,
                           const uint8_t* sn, uint8_t* out) {
  uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= rows) return;
  if (c == 0) {
    const uint8_t magic[6] = {'F', 'A', 'S', 'R', 'C', 'T'};
    for (int i = 0; i < 6; i++) out[i] = magic[i];
    out[6] = 0x01;                              // table version
    out[7] = uint8_t(ty);                       // CastType
    out[8] = ty == TY_FP8 ? uint8_t(grid) : 0x03;          // grid
    out[9] = ty == TY_FP8 && grid == G_OCP ? 0x02 : 0x01;  // tie EVEN / AWAY
    out[10] = 0x01;                             // zero rule Z1
    out[11] = sat ? 0x01 : 0x00;
    put_le(out + 12, f, 4);
    put_le(out + 16, rows, 4);
  }
  uint8_t* p = out + 20 + size_t(26) * c;
  put_le(p, uint64_t(val[c]), 8);
  put_le(p + 8, uint64_t(lo[c]), 8);
  put_le(p + 16, uint64_t(hi[c]), 8);
  p[24] = sp[c];
  p[25] = sn[c];
}

// CT_DIGEST = derive_key(code table, header || rows), one thread (setup only).
__global__ void k_ct_digest(const uint8_t* bytes, size_t len, uint8_t* out) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  fasr::b3_derive_key(reinterpret_cast<const uint8_t*>(CTX_CODE_TABLE), CTX_CODE_TABLE_LEN, bytes,
                      len, out, 32);
}

__device__ __forceinline__ uint64_t to_field(int64_t v) {
  return v >= 0 ? uint64_t(v) : fasr::GL_P - uint64_t(-v);
}

// Honest witness of one instance (1.6.3, 9.1 limb layout). The lookup runs a
// fixed log2(rows) steps; the address still depends on w (as the reference).
__global__ void k_witness(int sat, uint32_t R, uint32_t rows, const int64_t* lo, const int64_t* hi,
                          const uint8_t* sp, const uint8_t* sn, const int64_t* keys,
                          const uint64_t* w, uint64_t n, uint32_t* code, uint64_t* ls,
                          uint64_t* legs, uint64_t* limbs, unsigned long long* mult,
                          uint32_t* err) {
  uint64_t x = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (x >= n) return;
  uint64_t v = w[x];
  const bool canon = v < fasr::GL_P;
  const uint64_t half_p = (fasr::GL_P - 1) / 2;
  const int64_t s = canon ? (v <= half_p ? int64_t(v) : -int64_t(fasr::GL_P - v)) : 0;
  uint32_t pos = 0;
  for (uint32_t step = rows >> 1; step >= 1; step >>= 1) {
    pos = keys[pos + step] <= s ? pos + step : pos;
  }
  const uint32_t c = rank_to_code(pos, rows);
  const int64_t L = lo[c], H = hi[c];
  const uint8_t P = sp[c], N = sn[c];
  // The 3 fiber tests run for every element; the flags select among them (constant flow, no branch on a flag).
  const uint64_t dh = uint64_t(H) - uint64_t(s), dl = uint64_t(s) - uint64_t(L);
  const bool in_n = (s <= H) & (dh < W62);
  const bool in_p = (s >= L) & (dl < W62);
  const bool in_m = (L <= s) & (s <= H);
  const bool in = (N ? in_n : (P ? in_p : in_m)) & (keys[0] <= s);
  const bool ok = canon & in;
  // One merged refusal word per thread, written by 1 unconditional atomicOr (0 changes nothing).
  const uint32_t bits = (canon ? 0u : E_NONCANON) | ((canon & !in) ? E_OUTSIDE : 0u);
  atomicOr(err, bits);
  const bool sat_arm = P | N;
  const uint64_t g3 = ok ? (sat_arm ? (P ? dl : dh) : 0ull) : 0ull;
  const uint64_t g1 = (ok & !sat_arm) ? dl : 0ull;
  const uint64_t g2 = (ok & !sat_arm) ? dh : 0ull;
  code[x] = ok ? c : 0;
  ls[x] = ok ? to_field(L) : 0;
  ls[n + x] = ok ? to_field(H) : 0;
  ls[2 * n + x] = ok ? P : 0;
  ls[3 * n + x] = ok ? N : 0;
  legs[x] = g1;
  legs[n + x] = g2;
  legs[2 * n + x] = g3;
  uint32_t k1 = (R + 23) / 24, t = 0;
  uint64_t g[3] = {g1, g2, g3};
  for (int leg = 0; leg < (sat ? 3 : 2); leg++) {
    uint32_t kk = leg < 2 ? k1 : 3;
    for (uint32_t i = 0; i < kk; i++, t++) {
      uint64_t l = g[leg] >> (24 * i);
      limbs[uint64_t(t) * n + x] = i + 1 < kk ? (l & 0xFFFFFFull) : l;
    }
  }
  atomicAdd(&mult[c], ok ? 1ull : 0ull);
}

inline bool params_ok(int ty, uint32_t f, int sat) {
  if (ty != TY_FP8 && ty != TY_BF16) return false;
  if (f < F_MIN || f > F_MAX) return false;
  return !(ty == TY_BF16 && sat);
}

// bf16 has 1 grid at every statement version.
inline bool grid_ok(int ty, int grid) {
  return grid == G_PIERRE || (ty == TY_FP8 && grid == G_OCP);
}

// kcap 0: the grid top. Else a non-saturable fp8 table capped at code 1..top.
inline bool cap_ok(int ty, int grid, int sat, uint32_t kcap) {
  return kcap == 0 || (ty == TY_FP8 && !sat && kcap <= fp8_top(grid));
}

inline bool stream_ok(cudaStream_t st) {
  return st != 0 && st != cudaStreamLegacy && st != cudaStreamPerThread;
}

inline uint32_t rows_of(int ty) { return ty == TY_FP8 ? 256u : 65536u; }

}  // namespace s2a1

extern "C" int zkml_1to1_s2a1_clear_error(void) { return (int)cudaGetLastError(); }

// The twin's own non-blocking compute stream (R-1), made once at setup.
extern "C" int zkml_1to1_s2a1_stream_create(cudaStream_t* out) {
  (void)cudaGetLastError();
  if (out == NULL) return -1;
  *out = NULL;
  cudaError_t e = cudaStreamCreateWithFlags(out, cudaStreamNonBlocking);
  if (e != cudaSuccess) {
    *out = NULL;
    (void)cudaGetLastError();
    return (int)e;
  }
  return 0;
}

// Boundary sync of the twin stream (setup and test reads only, never in a
// captured region).
extern "C" int zkml_1to1_s2a1_sync(cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a1::stream_ok(st)) return -10;
  return (int)cudaStreamSynchronize(st);
}

// Tiling and lookup keys of a table already in the SoA columns.
extern "C" int zkml_1to1_s2a1_ct_check(int ty, int grid, uint32_t f, int sat, uint32_t kcap,
                                       const int64_t* lo, const int64_t* hi, const uint8_t* sp,
                                       const uint8_t* sn, int64_t* keys, uint32_t* err,
                                       cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a1::stream_ok(st)) return -10;
  if (!s2a1::params_ok(ty, f, sat) || !s2a1::grid_ok(ty, grid) || !s2a1::cap_ok(ty, grid, sat, kcap))
    return -11;
  const uint32_t ktop = kcap ? kcap : s2a1::fp8_top(grid);
  if (!lo || !hi || !sp || !sn || !keys || !err) return -12;
  uint32_t rows = s2a1::rows_of(ty);
  s2a1::k_ct_keys<<<1, 1024, 0, st>>>(rows, lo, hi, sp, sn, keys);
  s2a1::k_ct_tile<<<(rows + 255) / 256, 256, 0, st>>>(ty, grid, f, sat, ktop, rows, lo, hi, sp, sn,
                                                      keys, err);
  return (int)cudaGetLastError();
}

// The code table of (ty, grid, f, sat, kcap): SoA columns, lookup keys and 9.3
// bytes. `digest` is not written here: zkml_1to1_s2a1_ct_digest computes
// CT_DIGEST when a reader asks for it. `err` is zeroed here.
extern "C" int zkml_1to1_s2a1_ct_build(int ty, int grid, uint32_t f, int sat, uint32_t kcap,
                                       int64_t* val, int64_t* lo, int64_t* hi, uint8_t* sp,
                                       uint8_t* sn, int64_t* keys, uint8_t* bytes, uint8_t* digest,
                                       uint32_t* err, cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a1::stream_ok(st)) return -10;
  if (!s2a1::params_ok(ty, f, sat) || !s2a1::grid_ok(ty, grid) || !s2a1::cap_ok(ty, grid, sat, kcap))
    return -11;
  const uint32_t ktop = kcap ? kcap : s2a1::fp8_top(grid);
  if (!val || !lo || !hi || !sp || !sn || !keys || !bytes || !digest || !err) return -12;
  uint32_t rows = s2a1::rows_of(ty);
  cudaError_t e = cudaMemsetAsync(err, 0, sizeof(uint32_t), st);
  if (e != cudaSuccess) return (int)e;
  unsigned g = (rows + 255) / 256;
  s2a1::k_ct_rows<<<g, 256, 0, st>>>(ty, grid, f, sat, ktop, rows, val, lo, hi, sp, sn, err);
  s2a1::k_ct_keys<<<1, 1024, 0, st>>>(rows, lo, hi, sp, sn, keys);
  s2a1::k_ct_tile<<<g, 256, 0, st>>>(ty, grid, f, sat, ktop, rows, lo, hi, sp, sn, keys, err);
  s2a1::k_ct_bytes<<<g, 256, 0, st>>>(ty, grid, f, sat, rows, val, lo, hi, sp, sn, bytes);
  return (int)cudaGetLastError();
}

// CT_DIGEST of len table bytes (the k_ct_bytes layout) into digest[32].
extern "C" int zkml_1to1_s2a1_ct_digest(const uint8_t* bytes, size_t len, uint8_t* digest, cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a1::stream_ok(st)) return -10;
  if (!bytes || !digest || len == 0) return -12;
  s2a1::k_ct_digest<<<1, 1, 0, st>>>(bytes, len, digest);
  return (int)cudaGetLastError();
}

// Honest witness columns of n inputs (canonical u64 field elements of
// w = wide x 2^f). Outputs: code[n], ls[4n] (L, H, SP, SN), legs[3n],
// limbs[ntrees n] in 9.1 limb order, mult[rows]. `mult` is zeroed; error bits
// are ORed into `err`, which the caller zeroes once per batch.
extern "C" int zkml_1to1_s2a1_witness(int ty, uint32_t f, int sat, const int64_t* lo,
                                      const int64_t* hi, const uint8_t* sp, const uint8_t* sn,
                                      const int64_t* keys, const uint64_t* w, int64_t n,
                                      uint32_t* code, uint64_t* ls, uint64_t* legs, uint64_t* limbs,
                                      uint64_t* mult, uint32_t* err, cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a1::stream_ok(st)) return -10;
  if (!s2a1::params_ok(ty, f, sat)) return -11;
  if (!lo || !hi || !sp || !sn || !keys || !w || !code || !ls || !legs || !limbs || !mult || !err) {
    return -12;
  }
  if (n <= 0 || (n & (n - 1)) != 0) return -13;
  uint32_t rows = s2a1::rows_of(ty);
  uint32_t R = ty == s2a1::TY_FP8 ? f + 6 : 55;
  cudaError_t e = cudaMemsetAsync(mult, 0, sizeof(uint64_t) * rows, st);
  if (e != cudaSuccess) return (int)e;
  uint64_t blocks = (uint64_t(n) + 255) / 256;
  if (blocks > 0x7FFFFFFFull) return -13;
  s2a1::k_witness<<<(unsigned)blocks, 256, 0, st>>>(sat, R, rows, lo, hi, sp, sn, keys, w,
                                                    uint64_t(n), code, ls, legs, limbs,
                                                    reinterpret_cast<unsigned long long*>(mult), err);
  return (int)cudaGetLastError();
}

// R-11 capture support: begin, status, end and instantiate, replay, destroy.
// Thread-local mode: any unsafe call on this thread (alloc, sync, host copy)
// voids the capture without poisoning sibling threads (e.g. pl4 --test-threads=4).
extern "C" int zkml_1to1_s2a1_capture_begin(cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a1::stream_ok(st)) return -10;
  return (int)cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
}

// *active = 1 while st captures, 0 when not, -1 when the capture was voided.
extern "C" int zkml_1to1_s2a1_capture_status(cudaStream_t st, int* active) {
  (void)cudaGetLastError();
  if (!s2a1::stream_ok(st)) return -10;
  if (active == NULL) return -12;
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  cudaError_t e = cudaStreamIsCapturing(st, &cs);
  if (e != cudaSuccess) return (int)e;
  *active = cs == cudaStreamCaptureStatusActive ? 1 : (cs == cudaStreamCaptureStatusNone ? 0 : -1);
  return 0;
}

// Ends the capture on st, counts the graph nodes and instantiates it.
extern "C" int zkml_1to1_s2a1_capture_end(cudaStream_t st, cudaGraphExec_t* out, size_t* nodes) {
  (void)cudaGetLastError();
  if (!s2a1::stream_ok(st)) return -10;
  if (out == NULL || nodes == NULL) return -12;
  *out = NULL;
  *nodes = 0;
  cudaGraph_t g = NULL;
  cudaError_t e = cudaStreamEndCapture(st, &g);
  if (e != cudaSuccess) {
    if (g != NULL) (void)cudaGraphDestroy(g);
    (void)cudaGetLastError();
    return (int)e;
  }
  e = cudaGraphGetNodes(g, NULL, nodes);
  if (e == cudaSuccess) e = cudaGraphInstantiate(out, g, 0);
  (void)cudaGraphDestroy(g);
  if (e != cudaSuccess) {
    *out = NULL;
    (void)cudaGetLastError();
  }
  return (int)e;
}

extern "C" int zkml_1to1_s2a1_graph_launch(cudaGraphExec_t x, cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a1::stream_ok(st)) return -10;
  if (x == NULL) return -12;
  return (int)cudaGraphLaunch(x, st);
}

extern "C" int zkml_1to1_s2a1_graph_destroy(cudaGraphExec_t x) {
  (void)cudaGetLastError();
  if (x == NULL) return 0;
  return (int)cudaGraphExecDestroy(x);
}

// Async byte fill on st (the batch error word; test poison).
extern "C" int zkml_1to1_s2a1_fill(void* dst, int byte, size_t bytes, cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a1::stream_ok(st)) return -10;
  if (dst == NULL) return -12;
  return (int)cudaMemsetAsync(dst, byte, bytes, st);
}

// Async device copy on st (tests).
extern "C" int zkml_1to1_s2a1_copy(void* dst, const void* src, size_t bytes, cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a1::stream_ok(st)) return -10;
  if (dst == NULL || src == NULL) return -12;
  return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, st);
}

// Destroys a test stream made by zkml_1to1_s2a1_stream_create.
extern "C" int zkml_1to1_s2a1_stream_destroy(cudaStream_t st) {
  (void)cudaGetLastError();
  if (!s2a1::stream_ok(st)) return -10;
  return (int)cudaStreamDestroy(st);
}
