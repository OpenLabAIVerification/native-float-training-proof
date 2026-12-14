// Standalone KAT, poison and forgery harness for cuda/tv/fp32_rne.cu (A9 FP32 RNE gadgets).
// Author: Deepak Buddha
//
// Build on a GPU box (sm_90):
//   nvcc -O3 -arch=sm_90 -std=c++17 cuda/tv/fp32_rne_harness.cu cuda/tv/fp32_rne.cu -o /tmp/tv_fp32_rne_harness
// Build on a host with no CUDA (algorithm check only, same gadget text):
//   g++ -O0 -ffp-contract=off -std=c++17 -DTV_CPU_SHIM cuda/tv/fp32_rne_harness.cu -o /tmp/tv_fp32_rne_harness
// Run: /tmp/tv_fp32_rne_harness [n_random_per_op]
//
// The host IEEE oracle (`volatile` FP32 ops, `sqrtf`, `ldexp`) lives in this harness only. The
// gadgets in fp32_rne.cu use integer math. Lines (counts first, then PASS or FAIL):
//   TV_FP32_RNE_VEC / POISON / VERIFY / OPERAND / TAMPER / FORGE / CLASS / ADAMW
//   TV_FP32_RNE_HARNESS PASS|FAIL

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef TV_CPU_SHIM
#include "fp32_rne.cu"
static void* dmalloc(size_t b) { return std::malloc(b ? b : 1); }
static void dfree(void* p) { std::free(p); }
static void dmemset(void* p, int v, size_t b) { std::memset(p, v, b); }
static void h2d(void* d, const void* h, size_t b) { if (b) std::memcpy(d, h, b); }
static void d2h(void* h, const void* d, size_t b) { if (b) std::memcpy(h, d, b); }
static int dsync() { return 0; }
#else
#include <cuda_runtime.h>
typedef uint64_t u64;
typedef int64_t i64;
typedef uint32_t u32;
typedef int32_t i32;
#define TV_P 0xFFFFFFFF00000001ull
#define TV_HALF_P 0x7FFFFFFF80000000ull
#define TV_ERR_NANINF 1u
#define TV_ERR_OVERFLOW 2u
#define TV_ERR_DIV0 4u
#define TV_ERR_NEGSQRT 8u
#define TV_ERR_RANGE 16u
#define TV_CELLS 48
#define TV_CORE0 24
#define TV_ADAM_OPS 15
enum { K_S = 0, K_N, K_EX, K_ERAW, K_L, K_D, K_LSH, K_DPOS, K_NSH, K_Q, K_G, K_RLO,
       K_SR, K_SS, K_INV, K_LSB, K_INC, K_OUT, K_CARRY, K_E1, K_EFIN, K_E, K_F, K_H };
enum { TV_OP_UNPACK = 0, TV_OP_MUL, TV_OP_ADD, TV_OP_DIV, TV_OP_SQRT, TV_OP_CASTIN, TV_NOPS };
struct TvAdamParams { u32 c, wdfac, b1, omb1, b2, omb2, bc2s, eps, negstep; };
extern "C" {
int tv_fp32_rne_op_launch(int, u32, const u32*, const u32*, const u64*, i32, u32*, u32*, u64*, cudaStream_t);
int tv_fp32_rne_verify_launch(int, u32, const u32*, const u32*, const u64*, i32, const u64*, u32*, cudaStream_t);
int tv_fp32_rne_adamw_launch(u32, const u32*, const u32*, const u32*, const u32*, const unsigned char*, TvAdamParams, u32*,
                             u32*, u32*, u32*, u64*, cudaStream_t);
int tv_fp32_rne_adamw_verify_launch(u32, const u32*, const u32*, const u32*, const u32*, const unsigned char*, TvAdamParams,
                                    const u32*, const u32*, const u32*, const u64*, u32*, cudaStream_t);
}
static void* dmalloc(size_t b) { void* p = nullptr; if (cudaMalloc(&p, b ? b : 1) != cudaSuccess) return nullptr; return p; }
static void dfree(void* p) { cudaFree(p); }
static void dmemset(void* p, int v, size_t b) { cudaMemset(p, v, b); }
static void h2d(void* d, const void* h, size_t b) { if (b) cudaMemcpy(d, h, b, cudaMemcpyHostToDevice); }
static void d2h(void* h, const void* d, size_t b) { if (b) cudaMemcpy(h, d, b, cudaMemcpyDeviceToHost); }
static int dsync() { return (int)cudaDeviceSynchronize(); }
#endif

namespace {

const char* OPN[] = {"unpack", "mul", "add", "div", "sqrt", "castin"};
int g_fail = 0;
std::string g_why;

void fail(const char* what) {
  g_fail++;
  if (g_why.size() < 600) { g_why += what; g_why += "; "; }
  std::printf("FAIL %s\n", what);
}

struct Rng {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  u32 r32() { return (u32)next(); }
};

float b2f(u32 b) { float f; std::memcpy(&f, &b, 4); return f; }
u32 f2b(float f) { u32 b; std::memcpy(&b, &f, 4); return b; }
u32 mk(u32 s, u32 e, u32 f) { return (s << 31) | (e << 23) | f; }
u32 ex_of(u32 b) { return (b >> 23) & 255; }
u32 clampe(int e) { return (u32)(e < 0 ? 0 : (e > 254 ? 254 : e)); }
i64 hdec(u64 v) { return v > TV_HALF_P ? (i64)(v - TV_P) : (i64)v; }
u64 hfi(i64 v) { return v < 0 ? TV_P - (u64)(-v) : (u64)v; }

// ---- host IEEE oracle ----
u32 oracle_op(int op, u32 a, u32 b) {
  volatile float x = b2f(a), y = b2f(b), r = 0;
  if (op == TV_OP_MUL) r = x * y;
  if (op == TV_OP_ADD) r = x + y;
  if (op == TV_OP_DIV) r = x / y;
  if (op == TV_OP_SQRT) r = sqrtf(x);
  return f2b(r);
}

// cast-in oracle: N 2^exp2 rounded once to FP32. Two routes (double route, integer route).
u32 oracle_cast(u64 g, i32 exp2, bool* range) {
  const bool neg = g > TV_HALF_P;
  const u64 mag = neg ? TV_P - g : g;
  *range = (g >= TV_P) || ((mag >> 62) != 0);
  if (*range) return 0;
  double d;
  if (mag < (1ull << 53)) {
    d = std::ldexp((double)mag, exp2);
  } else {
    const int L = 64 - __builtin_clzll(mag);
    const int sh = L - 24;
    u64 q = mag >> sh;
    const u64 rem = mag & ((1ull << sh) - 1), half = 1ull << (sh - 1);
    if (rem > half || (rem == half && (q & 1))) q++;
    d = std::ldexp((double)q, sh + exp2);
  }
  volatile float r = (float)(neg ? -d : d);
  return f2b(r);
}

struct Out { std::vector<u32> out, st; std::vector<u64> cells; };

bool run_op(int op, const std::vector<u32>& a, const std::vector<u32>& b, const std::vector<u64>& ga, i32 exp2, bool rec, int fill,
            Out& o) {
  const size_t n = op == TV_OP_CASTIN ? ga.size() : a.size();
  u32 *da = nullptr, *db = nullptr, *dout = nullptr, *dst = nullptr;
  u64 *dg = nullptr, *dc = nullptr;
  if (!a.empty()) { da = (u32*)dmalloc(a.size() * 4); h2d(da, a.data(), a.size() * 4); }
  if (!b.empty()) { db = (u32*)dmalloc(b.size() * 4); h2d(db, b.data(), b.size() * 4); }
  if (!ga.empty()) { dg = (u64*)dmalloc(ga.size() * 8); h2d(dg, ga.data(), ga.size() * 8); }
  dout = (u32*)dmalloc(n * 4); dmemset(dout, fill, n * 4);
  dst = (u32*)dmalloc(n * 4); dmemset(dst, fill, n * 4);
  if (rec) { dc = (u64*)dmalloc(n * TV_CELLS * 8); dmemset(dc, fill, n * TV_CELLS * 8); }
  const int rc = tv_fp32_rne_op_launch(op, (u32)n, da, db, dg, exp2, dout, dst, dc, 0);
  const int se = dsync();
  o.out.assign(n, 0); o.st.assign(n, 0); o.cells.assign(rec ? n * TV_CELLS : 0, 0);
  d2h(o.out.data(), dout, n * 4); d2h(o.st.data(), dst, n * 4);
  if (rec) d2h(o.cells.data(), dc, n * TV_CELLS * 8);
  dfree(da); dfree(db); dfree(dg); dfree(dout); dfree(dst); dfree(dc);
  return rc == 0 && se == 0;
}

bool run_verify(int op, const std::vector<u32>& a, const std::vector<u32>& b, const std::vector<u64>& ga, i32 exp2,
                const std::vector<u64>& cells, std::vector<u32>& fl) {
  const size_t n = cells.size() / TV_CELLS;
  u32 *da = nullptr, *db = nullptr, *dfl = nullptr;
  u64 *dg = nullptr, *dc = nullptr;
  if (!a.empty()) { da = (u32*)dmalloc(a.size() * 4); h2d(da, a.data(), a.size() * 4); }
  if (!b.empty()) { db = (u32*)dmalloc(b.size() * 4); h2d(db, b.data(), b.size() * 4); }
  if (!ga.empty()) { dg = (u64*)dmalloc(ga.size() * 8); h2d(dg, ga.data(), ga.size() * 8); }
  dc = (u64*)dmalloc(cells.size() * 8); h2d(dc, cells.data(), cells.size() * 8);
  dfl = (u32*)dmalloc(n * 4); dmemset(dfl, 0xFF, n * 4);
  const int rc = tv_fp32_rne_verify_launch(op, (u32)n, da, db, dg, exp2, dc, dfl, 0);
  const int se = dsync();
  fl.assign(n, 0xFFFFFFFFu);
  d2h(fl.data(), dfl, n * 4);
  dfree(da); dfree(db); dfree(dg); dfree(dc); dfree(dfl);
  return rc == 0 && se == 0;
}

// ---- vector generation ----
const u32 SPECIAL[] = {0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF, 0x807FFFFF, 0x00800000, 0x80800000,
                       0x00800001, 0x3F800000, 0xBF800000, 0x3F800001, 0x3F7FFFFF, 0x40000000, 0x3F000000, 0x40400000,
                       0x7F7FFFFF, 0xFF7FFFFF, 0x7F000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0x7F800001, 0x4B000000,
                       0x4B800000, 0x4B7FFFFF, 0x33800000, 0x34000000, 0x00400000, 0x00000002, 0x3FFFFFFF, 0x7E800000};
const int NSPEC = (int)(sizeof(SPECIAL) / sizeof(SPECIAL[0]));

void gen_pairs(int op, size_t nr, u64 seed, std::vector<u32>& A, std::vector<u32>& B) {
  A.clear(); B.clear();
  const int nsp = op == TV_OP_SQRT ? NSPEC : NSPEC * NSPEC;
  for (int i = 0; i < nsp; i++) {
    A.push_back(SPECIAL[op == TV_OP_SQRT ? i : i / NSPEC]);
    B.push_back(SPECIAL[op == TV_OP_SQRT ? i : i % NSPEC]);
  }
  Rng R{seed};
  for (size_t i = 0; i < nr; i++) {
    u32 x = 0, y = 0;
    const int cls = (int)(i % 9);
    const u32 sx = R.r32() & 1, sy = R.r32() & 1;
    auto normal = [&]() { return mk(R.r32() & 1, 1 + R.r32() % 254, R.r32() & 0x7FFFFF); };
    auto anyv = [&]() {
      u32 v = R.r32();
      if (ex_of(v) == 255 && (R.r32() & 63)) v = mk(v >> 31, 1 + R.r32() % 254, v & 0x7FFFFF);
      return v;
    };
    switch (cls) {
      case 0: x = anyv(); y = anyv(); break;
      case 1: {
        x = normal();
        const u32 ey = clampe((int)ex_of(x) + (int)(R.r32() % 61) - 30);
        const u32 r = R.r32() % 4, fx = x & 0x7FFFFF;
        const u32 fy = r == 0 ? fx : (r == 1 ? (fx ^ (R.r32() & 7)) : (R.r32() & 0x7FFFFF));
        y = mk((R.r32() & 2) ? (x >> 31) ^ 1 : (R.r32() & 1), ey, fy);
        break;
      }
      case 2: {
        const int ia = (int)(R.r32() % 4096) * ((R.r32() & 1) ? -1 : 1), ib = (int)(R.r32() % 4096) * ((R.r32() & 1) ? -1 : 1);
        x = f2b((float)ia); y = f2b((float)ib);
        break;
      }
      case 3: {
        const u32 ex = R.r32() % 255;
        const int dl = (int)(R.r32() % 61) - 30;
        u32 ey = 0;
        if (op == TV_OP_MUL) ey = clampe(127 - (int)ex + dl);
        else if (op == TV_OP_DIV) ey = (R.r32() & 1) ? clampe((int)ex + 127 + dl) : clampe((int)ex - 127 + dl);
        else ey = R.r32() % 3;
        const u32 ex2 = (op == TV_OP_ADD || op == TV_OP_SQRT) ? (R.r32() % 3 + ((R.r32() & 7) == 0 ? 251 : 0)) : ex;
        x = mk(sx, ex2, R.r32() & 0x7FFFFF); y = mk(sy, ey, R.r32() & 0x7FFFFF);
        break;
      }
      case 4:
        x = mk(sx, 100 + R.r32() % 50, (R.r32() % 4096) << 11); y = mk(sy, 100 + R.r32() % 50, (R.r32() % 4096) << 11);
        break;
      case 5: {
        x = normal();
        const u32 ey = clampe((int)ex_of(x) - 24 - (int)((R.r32() & 3) == 0));
        y = mk(sy, ey, (R.r32() & 1) ? 0 : (R.r32() & 0xF));
        if (op != TV_OP_ADD) y = mk(sy, clampe(120 + (int)(R.r32() % 15)), R.r32() & 0x7FFFFF);
        break;
      }
      case 6: x = mk(sx, 120 + R.r32() % 15, R.r32() & 0x7FFFFF); y = mk(sy, 120 + R.r32() % 15, R.r32() & 0x7FFFFF); break;
      case 8: {  // mantissas near 2^24 and 2^23: products just below 2^47 round up with a carry
        const u32 a = 1 + R.r32() % 12, b = R.r32() % (a / 2 + 1);
        x = mk(sx, 100 + R.r32() % 50, 0x7FFFFF - (a - 1));
        y = mk(sy, 100 + R.r32() % 50, b);
        if (R.r32() & 1) std::swap(x, y);
        break;
      }
      default: {  // 7: near the overflow edge and the subnormal edge
        x = mk(sx, (R.r32() & 1) ? 250 + R.r32() % 5 : R.r32() % 4, R.r32() & 0x7FFFFF);
        y = mk(sy, (R.r32() & 1) ? 120 + R.r32() % 10 : R.r32() % 4, R.r32() & 0x7FFFFF);
        break;
      }
    }
    if (op == TV_OP_SQRT) {
      if (cls == 2) {
        const u32 k = R.r32() % 4096 + 1;
        x = f2b((float)(k * k));
        const int sh = 2 * ((int)(R.r32() % 20) - 10);
        x = mk(0, clampe((int)ex_of(x) + sh), x & 0x7FFFFF);
      } else if ((R.r32() & 15) != 0 && cls != 0) {
        x &= 0x7FFFFFFFu;
      }
      y = x;
    }
    A.push_back(x); B.push_back(y);
  }
}

void gen_cast(size_t nr, u64 seed, std::vector<u64>& G) {
  G.clear();
  auto enc = [](i64 v) -> u64 { return v < 0 ? TV_P - (u64)(-v) : (u64)v; };
  for (int k = 0; k <= 62; k++) {
    for (int dk = -1; dk <= 1; dk++) {
      const i64 v = ((i64)1 << k) + dk;
      if (v >= 0 && k < 62) { G.push_back(enc(v)); G.push_back(enc(-v)); }
    }
    if (k > 0 && k < 62) { G.push_back(enc(((i64)1 << k) - 1)); G.push_back(enc(-(((i64)1 << k) - 1))); }
  }
  G.push_back(0);
  G.push_back(enc(((i64)1 << 62) + 5));   // range refusal
  G.push_back(enc(-(((i64)1 << 62) + 5))); // range refusal
  G.push_back(TV_P);                       // non canonical
  G.push_back(TV_P + 3);                   // non canonical
  Rng R{seed};
  for (size_t i = 0; i < nr; i++) {
    const int bl = (int)(R.next() % 63);
    const u64 m = bl == 0 ? 0 : (R.next() >> (64 - bl)) | (1ull << (bl - 1));
    G.push_back((R.r32() & 1) ? enc((i64)m) : enc(-(i64)m));
    if ((i & 31) == 0) G.push_back(R.next());  // arbitrary 64-bit, mostly out of range
  }
}

// ---- host copy of the shared core (for coherent forgeries only; never the oracle) ----
typedef unsigned __int128 u128;
u64 hmul(u64 a, u64 b) { return (u64)((u128)a * b % TV_P); }
u64 hinv(u64 x) {
  u64 r = 1, e = TV_P - 2, b = x;
  while (e) { if (e & 1) r = hmul(r, b); b = hmul(b, b); e >>= 1; }
  return r;
}
void host_core(u64 s, u64 N, u64 ex, i64 eraw, u64* c) {
  u64* k = c + TV_CORE0;
  const i64 L = N ? 64 - __builtin_clzll(N) : 0;
  const i64 D = std::max<i64>(L - 24, 1 - eraw);
  const i64 Lsh = std::max<i64>(-D, 0), Dpos = std::min<i64>(std::max<i64>(D, 0), 63);
  const u64 Nsh = N << Lsh, nzD = Dpos != 0, half = nzD << ((Dpos + 63) & 63);
  const u64 r = Nsh & ((1ull << Dpos) - 1), q = Nsh >> Dpos, G = (r >> ((Dpos + 63) & 63)) & 1 & nzD, rlo = r & (half - 1);
  const u64 Sr = rlo != 0, S = Sr | ex, lsb = q & 1, inc = G & (S | lsb), out = q + inc, carry = (out >> 24) & 1;
  const u64 M = out - (carry << 23), h = (M >> 23) & 1, f = M & 0x7FFFFF;
  const i64 E1 = eraw + D, Efin = E1 + (i64)carry;
  k[K_S] = s; k[K_N] = N; k[K_EX] = ex; k[K_ERAW] = hfi(eraw); k[K_L] = (u64)L; k[K_D] = hfi(D); k[K_LSH] = (u64)Lsh;
  k[K_DPOS] = (u64)Dpos; k[K_NSH] = Nsh; k[K_Q] = q; k[K_G] = G; k[K_RLO] = rlo; k[K_SR] = Sr; k[K_SS] = S; k[K_INV] = hinv(rlo);
  k[K_LSB] = lsb; k[K_INC] = inc; k[K_OUT] = out; k[K_CARRY] = carry; k[K_E1] = hfi(E1); k[K_EFIN] = hfi(Efin);
  k[K_E] = h ? (u64)Efin : 0; k[K_F] = f; k[K_H] = h;
}

// ---- per-op class counters ----
struct Cls { long tie = 0, sticky_only = 0, carry = 0, subout = 0, subin = 0, inc1 = 0, cancel = 0, gapbig = 0, gapmid = 0, exact = 0, perfsq = 0; };

void count_classes(int op, const std::vector<u32>& a, const std::vector<u32>& b, const Out& r, Cls& c) {
  const size_t n = r.out.size();
  for (size_t i = 0; i < n; i++) {
    if (r.st[i] != 0) continue;
    const u64* k = &r.cells[i * TV_CELLS];
    const u64* kk = k + TV_CORE0;
    const bool zres = kk[K_N] == 0;
    if (kk[K_G] == 1 && kk[K_SS] == 0 && !zres) c.tie++;
    if (kk[K_G] == 1 && kk[K_RLO] == 0 && kk[K_EX] == 1) c.sticky_only++;
    if (kk[K_CARRY] == 1) c.carry++;
    if (kk[K_H] == 0 && kk[K_F] != 0) c.subout++;
    if (kk[K_INC] == 1) c.inc1++;
    if (op == TV_OP_ADD || op == TV_OP_MUL || op == TV_OP_DIV) {
      const bool sa = ex_of(a[i]) == 0 && (a[i] & 0x7FFFFF) != 0, sb = ex_of(b[i]) == 0 && (b[i] & 0x7FFFFF) != 0;
      if (sa || sb) c.subin++;
    }
    if (op == TV_OP_SQRT && ex_of(a[i]) == 0 && (a[i] & 0x7FFFFF) != 0) c.subin++;
    if (op == TV_OP_ADD) {
      if (kk[K_LSH] > 0 && !zres) c.cancel++;
      if (k[17] == 1) c.gapbig++;
      if (k[15] >= 24 && k[15] <= 27) c.gapmid++;
    }
    if (op == TV_OP_DIV && k[17] == 0 && k[18] == 0) c.exact++;
    if (op == TV_OP_SQRT && k[9] == 0 && k[12] == 0) c.perfsq++;
  }
}

struct Totals { long checked = 0, refused = 0; };

// One case: vectors in, all the checks. Returns false on any failure inside.
void run_case(const char* name, int op, const std::vector<u32>& a, const std::vector<u32>& b, const std::vector<u64>& ga,
              i32 exp2, bool tamper_tests, Cls* cls, Totals& tot) {
  const size_t n = op == TV_OP_CASTIN ? ga.size() : a.size();
  Out r1, r2, r3, r4;
  bool ok = run_op(op, a, b, ga, exp2, true, 0xA5, r1) && run_op(op, a, b, ga, exp2, true, 0x5A, r2) &&
            run_op(op, a, b, ga, exp2, false, 0xA5, r3) && run_op(op, a, b, ga, exp2, false, 0x5A, r4);
  if (!ok) { fail("launch"); return; }
  // POISON: two differently poisoned runs must agree on every output, status and cell word
  const bool pc = r1.cells == r2.cells && r1.out == r2.out && r1.st == r2.st;
  const bool pn = r3.out == r4.out && r3.st == r4.st && r1.out == r3.out && r1.st == r3.st;
  std::printf("TV_FP32_RNE_POISON op=%s case=%s items=%zu cells_words=%zu rec_ok=%d norec_ok=%d\n", OPN[op], name, n,
              r1.cells.size(), (int)pc, (int)pn);
  if (!pc) fail("poison: record run differs between fills");
  if (!pn) fail("poison: no-record run differs");

  // VEC: against the host oracle
  long mism = 0, refused = 0, checked = 0;
  for (size_t i = 0; i < n; i++) {
    const u32 st = r1.st[i];
    if (op == TV_OP_CASTIN) {
      bool range = false;
      const u32 want = oracle_cast(ga[i], exp2, &range);
      if (range) {
        refused++;
        if (!(st & TV_ERR_RANGE)) mism++;
        continue;
      }
      if (ex_of(want) == 255) { refused++; if (!(st & TV_ERR_OVERFLOW)) mism++; continue; }
      checked++;
      if (st != 0 || r1.out[i] != want) { if (mism < 3) std::printf("  mismatch castin g=%llx e=%d got=%08x want=%08x st=%u\n", (unsigned long long)ga[i], exp2, r1.out[i], want, st); mism++; }
      continue;
    }
    const u32 x = a[i], y = op == TV_OP_SQRT ? 0 : b[i];
    if (op == TV_OP_UNPACK) {
      if (ex_of(x) == 255) { refused++; if (!(st & TV_ERR_NANINF)) mism++; }
      else { checked++; if (st != 0 || r1.out[i] != x) mism++; }
      continue;
    }
    const bool ni = ex_of(x) == 255 || (op != TV_OP_SQRT && ex_of(y) == 255);
    if (ni) { refused++; if (!(st & TV_ERR_NANINF)) mism++; continue; }
    if (op == TV_OP_DIV && (y & 0x7FFFFFFFu) == 0) { refused++; if (!(st & TV_ERR_DIV0)) mism++; continue; }
    if (op == TV_OP_SQRT && (x >> 31) && (x & 0x7FFFFFFFu) != 0) { refused++; if (!(st & TV_ERR_NEGSQRT)) mism++; continue; }
    const u32 want = oracle_op(op, x, y);
    if (ex_of(want) == 255) { refused++; if (!(st & TV_ERR_OVERFLOW)) mism++; continue; }
    checked++;
    if (st != 0 || r1.out[i] != want) {
      if (mism < 3) std::printf("  mismatch %s a=%08x b=%08x got=%08x want=%08x st=%u\n", OPN[op], x, y, r1.out[i], want, st);
      mism++;
    }
  }
  std::printf("TV_FP32_RNE_VEC op=%s case=%s n=%zu checked=%ld refused=%ld mismatches=%ld\n", OPN[op], name, n, checked, refused, mism);
  if (mism != 0) fail("vec: mismatch against the host oracle");
  if (checked == 0) fail("vec: nothing checked");
  tot.checked += checked; tot.refused += refused;

  // VERIFY: honest records of non-refused items verify; every refused item is rejected
  std::vector<u32> fl;
  if (!run_verify(op, a, b, ga, exp2, r1.cells, fl)) { fail("launch verify"); return; }
  long vok = 0, vbad = 0, rej_ok = 0, rej_miss = 0;
  for (size_t i = 0; i < n; i++) {
    if (r1.st[i] == 0) { if (fl[i] == 0) vok++; else vbad++; }
    else { if (fl[i] != 0) rej_ok++; else rej_miss++; }
  }
  std::printf("TV_FP32_RNE_VERIFY op=%s case=%s verified=%ld failed=%ld refused_rejected=%ld refused_accepted=%ld\n", OPN[op], name, vok, vbad,
              rej_ok, rej_miss);
  if (vbad != 0) fail("verify: honest record rejected");
  if (rej_miss != 0) fail("verify: a refused record was accepted");
  if (vok == 0) fail("verify: nothing verified");

  if (cls) count_classes(op, a, b, r1, *cls);
  if (!tamper_tests) return;

  // subset of the non-refused items
  std::vector<size_t> sub;
  const size_t stride = std::max<size_t>(1, (size_t)vok / 3000);
  size_t seen = 0;
  for (size_t i = 0; i < n; i++) if (r1.st[i] == 0) { if (seen++ % stride == 0) sub.push_back(i); }
  const size_t m = sub.size();
  std::vector<u32> sa, sb;
  std::vector<u64> sg;
  for (size_t j = 0; j < m; j++) {
    if (op == TV_OP_CASTIN) sg.push_back(ga[sub[j]]);
    else { sa.push_back(a[sub[j]]); sb.push_back(b[sub[j]]); }
  }
  std::vector<u64> base(m * TV_CELLS);
  for (size_t j = 0; j < m; j++) std::memcpy(&base[j * TV_CELLS], &r1.cells[sub[j] * TV_CELLS], TV_CELLS * 8);

  // OPERAND: honest cells against an operand off by one bit must be rejected
  {
    std::vector<u32> a2 = sa, b2 = sb;
    std::vector<u64> g2 = sg;
    for (auto& v : a2) v ^= 1u;
    if (op == TV_OP_MUL || op == TV_OP_ADD || op == TV_OP_DIV) for (auto& v : b2) v ^= 1u;
    for (auto& v : g2) v = (v + 1 < TV_P) ? v + 1 : 0;
    std::vector<u32> f2;
    run_verify(op, a2, b2, g2, exp2, base, f2);
    long caught = 0;
    for (u32 v : f2) caught += v != 0;
    std::printf("TV_FP32_RNE_OPERAND op=%s case=%s items=%zu caught=%ld\n", OPN[op], name, m, caught);
    if ((size_t)caught != m) fail("operand: a wrong operand was accepted");
  }

  // TAMPER: add 1 to one cell of every record, per cell index; a cell counts when caught on some record
  {
    int live = 0, dead = 0;
    long min_catch = 1L << 40;
    for (int cell = 0; cell < TV_CELLS; cell++) {
      std::vector<u64> t = base;
      for (size_t j = 0; j < m; j++) { u64& w = t[j * TV_CELLS + cell]; w = (w + 1 < TV_P) ? w + 1 : 0; }
      std::vector<u32> f2;
      run_verify(op, sa, sb, sg, exp2, t, f2);
      long caught = 0;
      for (u32 v : f2) caught += v != 0;
      if (caught > 0) { live++; min_catch = std::min(min_catch, caught); } else { dead++; std::printf("  uncaught cell %d (%s)\n", cell, OPN[op]); }
    }
    std::printf("TV_FP32_RNE_TAMPER op=%s case=%s items=%zu cells_caught=%d/%d uncaught=%d min_caught_per_cell=%ld\n", OPN[op], name, m, live,
                TV_CELLS, dead, min_catch);
    if (dead != 0) fail("tamper: a cell is not constrained on any record");
  }

  // FORGE: flip the rounding increment and recompute every dependent cell (coherent forgery)
  if (op != TV_OP_UNPACK) {
    std::vector<u64> t;
    std::vector<u32> fa, fb;
    std::vector<u64> fg;
    for (size_t j = 0; j < m; j++) {
      u64 rec[TV_CELLS];
      std::memcpy(rec, &base[j * TV_CELLS], sizeof rec);
      u64* k = rec + TV_CORE0;
      const u64 inc = 1 - k[K_INC], out = k[K_Q] + inc, carry = (out >> 24) & 1;
      const u64 M = out - (carry << 23), h = (M >> 23) & 1, f = M & 0x7FFFFF;
      const i64 Efin = hdec(k[K_E1]) + (i64)carry;
      if (h && Efin > 254) continue;
      k[K_INC] = inc; k[K_OUT] = out; k[K_CARRY] = carry; k[K_F] = f; k[K_H] = h; k[K_EFIN] = hfi(Efin); k[K_E] = h ? (u64)Efin : 0;
      t.insert(t.end(), rec, rec + TV_CELLS);
      if (op == TV_OP_CASTIN) fg.push_back(sg[j]); else { fa.push_back(sa[j]); fb.push_back(sb[j]); }
    }
    std::vector<u32> f2;
    run_verify(op, fa, fb, fg, exp2, t, f2);
    long caught = 0;
    for (u32 v : f2) caught += v != 0;
    std::printf("TV_FP32_RNE_FORGE op=%s case=%s forged=%zu caught=%ld\n", OPN[op], name, f2.size(), caught);
    if (f2.empty()) fail("forge: nothing forged");
    if ((size_t)caught != f2.size()) fail("forge: a coherent rounding forgery was accepted");
  }

  // FORGE 2 (add): claim the far-operand clamp (big = 1, dc = 27) where the gap d is below 27,
  // with a freshly built honest core for that wrong sum
  if (op == TV_OP_ADD) {
    std::vector<u64> t;
    std::vector<u32> fa, fb;
    for (size_t j = 0; j < m; j++) {
      u64 rec[TV_CELLS];
      std::memcpy(rec, &base[j * TV_CELLS], sizeof rec);
      if (rec[17] != 0 || rec[15] >= 27 || rec[14] == 0) continue;
      const u64 Ma = rec[11], sub = rec[21], sA = rec[9];
      const u64 N = (Ma << 27) + (sub ? (u64)0 - 1 : 1);
      const u64 zN = N == 0;
      rec[17] = 1; rec[16] = 27; rec[20] = 1; rec[22] = zN; rec[23] = hinv(N);
      host_core(sA & (1 ^ (zN & sub)), N, 0, (i64)rec[10] - 27, rec);
      t.insert(t.end(), rec, rec + TV_CELLS);
      fa.push_back(sa[j]); fb.push_back(sb[j]);
    }
    std::vector<u32> f2;
    std::vector<u64> none;
    run_verify(op, fa, fb, none, exp2, t, f2);
    long caught = 0;
    for (u32 v : f2) caught += v != 0;
    std::printf("TV_FP32_RNE_FORGE2 op=%s case=%s forged=%zu caught=%ld\n", OPN[op], name, f2.size(), caught);
    if (f2.empty()) fail("forge2: nothing forged");
    if ((size_t)caught != f2.size()) fail("forge2: a forged far-operand clamp was accepted");
  }
}

void need(const char* what, long cnt) {
  if (cnt <= 0) { std::printf("CLASS GAP: %s\n", what); fail(what); }
}

// ---- AdamW ----
void run_adamw(size_t n, u64 seed) {
  Rng R{seed};
  std::vector<u32> w(n), m(n), v(n), g(n), w1(n), m1(n), v1(n);
  std::vector<unsigned char> dm(n);
  auto rf = [&](float scale) { return ((float)(R.r32() >> 8) / 8388608.0f - 1.0f) * scale; };
  for (size_t i = 0; i < n; i++) {
    w[i] = f2b(rf(0.5f)); m[i] = f2b(rf(1e-3f));
    v[i] = f2b(std::fabs(rf(1e-5f))); g[i] = f2b(rf(1e-2f));
    dm[i] = (unsigned char)(R.r32() & 1);
    const u32 sp = R.r32() % 64;
    if (sp == 0) { g[i] = 0; }
    if (sp == 1) { v[i] = 0; m[i] = 0; }
    if (sp == 2) { v[i] = f2b(1e-30f); g[i] = f2b(1e-20f); }
    if (sp == 3) { w[i] = 0x00000003; }
    if (sp == 4) { g[i] = f2b(-3.0f); }
  }
  volatile float lr = 3e-4f, wd = 0.1f, B1 = 0.9f, B2 = 0.95f, E = 1e-8f, cc = 0.83f;
  const float bc1 = (float)(1.0 - std::pow(0.9, 7)), bc2 = (float)(1.0 - std::pow(0.95, 7));
  volatile float lrwd = lr * wd;
  volatile float wdfac = 1.0f - lrwd, omb1 = 1.0f - B1, omb2 = 1.0f - B2, bc2s = sqrtf(bc2), nst = -(lr / bc1);
  TvAdamParams P{f2b(cc), f2b(wdfac), f2b(B1), f2b(omb1), f2b(B2), f2b(omb2), f2b(bc2s), f2b(E), f2b(nst)};

  // oracle, same op order, no FMA
  std::vector<u32> ew(n), em(n), ev(n);
  for (size_t i = 0; i < n; i++) {
    volatile float fac = dm[i] ? wdfac : 1.0f;
    volatile float g1 = b2f(g[i]) * cc, ww = b2f(w[i]) * fac, t1 = B1 * b2f(m[i]), t2 = omb1 * g1, mm = t1 + t2;
    volatile float gg = g1 * g1, t3 = B2 * b2f(v[i]), t4 = omb2 * gg, vv = t3 + t4, sv = sqrtf(vv), dd = sv / bc2s, den = dd + E;
    volatile float uu = mm / den, t5 = nst * uu, w2 = ww + t5;
    ew[i] = f2b(w2); em[i] = f2b(mm); ev[i] = f2b(vv);
  }
  auto up32 = [&](const std::vector<u32>& x) { u32* d = (u32*)dmalloc(x.size() * 4); h2d(d, x.data(), x.size() * 4); return d; };
  u32 *dw = up32(w), *dmm = up32(m), *dv = up32(v), *dg = up32(g);
  unsigned char* ddm = (unsigned char*)dmalloc(n); h2d(ddm, dm.data(), n);
  struct Res { std::vector<u32> w, m, v, st; std::vector<u64> cells; };
  auto go = [&](bool rec, int fill, bool use_mask, Res& r) {
    u32 *o1 = (u32*)dmalloc(n * 4), *o2 = (u32*)dmalloc(n * 4), *o3 = (u32*)dmalloc(n * 4), *os = (u32*)dmalloc(n * 4);
    dmemset(o1, fill, n * 4); dmemset(o2, fill, n * 4); dmemset(o3, fill, n * 4); dmemset(os, fill, n * 4);
    u64* dc = nullptr;
    const size_t nc = n * TV_ADAM_OPS * TV_CELLS;
    if (rec) { dc = (u64*)dmalloc(nc * 8); dmemset(dc, fill, nc * 8); }
    const int rc = tv_fp32_rne_adamw_launch((u32)n, dw, dmm, dv, dg, use_mask ? ddm : nullptr, P, o1, o2, o3, os, dc, 0);
    const int se = dsync();
    r.w.assign(n, 0); r.m.assign(n, 0); r.v.assign(n, 0); r.st.assign(n, 0); r.cells.assign(rec ? nc : 0, 0);
    d2h(r.w.data(), o1, n * 4); d2h(r.m.data(), o2, n * 4); d2h(r.v.data(), o3, n * 4); d2h(r.st.data(), os, n * 4);
    if (rec) d2h(r.cells.data(), dc, nc * 8);
    dfree(o1); dfree(o2); dfree(o3); dfree(os); dfree(dc);
    return rc == 0 && se == 0;
  };
  Res a1, a2, a3, a4, a5;
  if (!(go(true, 0xA5, true, a1) && go(true, 0x5A, true, a2) && go(false, 0xA5, true, a3) && go(false, 0x5A, true, a4) && go(false, 0xA5, false, a5))) {
    fail("adamw launch");
    return;
  }
  const bool poison = a1.cells == a2.cells && a1.w == a2.w && a1.m == a2.m && a1.v == a2.v && a1.st == a2.st && a3.w == a4.w && a3.m == a4.m &&
                      a3.v == a4.v && a1.w == a3.w && a1.m == a3.m && a1.v == a3.v;
  long mism = 0, stbad = 0;
  for (size_t i = 0; i < n; i++) {
    mism += (a1.w[i] != ew[i]) + (a1.m[i] != em[i]) + (a1.v[i] != ev[i]);
    stbad += a1.st[i] != 0;
  }
  // no mask pointer: every parameter decays; compare to the oracle with fac = wdfac
  long mism_nomask = 0;
  for (size_t i = 0; i < n; i++) {
    if (!dm[i]) continue;
    mism_nomask += a5.w[i] != ew[i];
  }
  std::printf("TV_FP32_RNE_ADAMW n=%zu mismatches=%ld refused_items=%ld poison_ok=%d nomask_mismatches=%ld\n", n, mism, stbad, (int)poison, mism_nomask);
  if (mism) fail("adamw: mismatch against the host oracle");
  if (stbad) fail("adamw: unexpected refusal");
  if (!poison) fail("adamw: poison runs differ");
  if (mism_nomask) fail("adamw: nullptr mask differs");

  // chain verifier
  auto verify = [&](const std::vector<u64>& cells, const std::vector<u32>& wo, const std::vector<u32>& mo, const std::vector<u32>& vo,
                    std::vector<u32>& fl) {
    u64* dc = (u64*)dmalloc(cells.size() * 8); h2d(dc, cells.data(), cells.size() * 8);
    u32 *o1 = up32(wo), *o2 = up32(mo), *o3 = up32(vo);
    u32* dfl = (u32*)dmalloc(n * 4); dmemset(dfl, 0xFF, n * 4);
    const int rc = tv_fp32_rne_adamw_verify_launch((u32)n, dw, dmm, dv, dg, ddm, P, o1, o2, o3, dc, dfl, 0);
    const int se = dsync();
    fl.assign(n, 0xFFFFFFFFu); d2h(fl.data(), dfl, n * 4);
    dfree(dc); dfree(o1); dfree(o2); dfree(o3); dfree(dfl);
    return rc == 0 && se == 0;
  };
  std::vector<u32> fl;
  if (!verify(a1.cells, a1.w, a1.m, a1.v, fl)) { fail("adamw verify launch"); return; }
  long vbad = 0;
  for (u32 f : fl) vbad += f != 0;
  std::printf("TV_FP32_RNE_ADAMW_VERIFY items=%zu failed=%ld\n", n, vbad);
  if (vbad) fail("adamw verify: honest chain rejected");

  // wrong output bits are rejected
  {
    std::vector<u32> wo = a1.w;
    for (auto& x : wo) x ^= 1u;
    std::vector<u32> f2;
    verify(a1.cells, wo, a1.m, a1.v, f2);
    long c = 0;
    for (u32 f : f2) c += f != 0;
    std::printf("TV_FP32_RNE_ADAMW_OUTPUT items=%zu caught=%ld\n", n, c);
    if ((size_t)c != n) fail("adamw: a wrong output was accepted");
  }
  // tamper: item i gets one cell (op = i % 15, cell = (i / 15) % 48) bumped
  {
    std::vector<u64> t = a1.cells;
    long per_op_caught[TV_ADAM_OPS] = {0}, per_op[TV_ADAM_OPS] = {0};
    for (size_t i = 0; i < n; i++) {
      const size_t op = i % TV_ADAM_OPS, cell = (i / TV_ADAM_OPS) % TV_CELLS;
      u64& wv = t[(i * TV_ADAM_OPS + op) * TV_CELLS + cell];
      wv = (wv + 1 < TV_P) ? wv + 1 : 0;
    }
    std::vector<u32> f2;
    verify(t, a1.w, a1.m, a1.v, f2);
    long tot = 0, caught = 0;
    for (size_t i = 0; i < n; i++) { per_op[i % TV_ADAM_OPS]++; if (f2[i]) { per_op_caught[i % TV_ADAM_OPS]++; caught++; } tot++; }
    std::printf("TV_FP32_RNE_ADAMW_TAMPER items=%ld caught=%ld", tot, caught);
    bool every_op = true;
    for (int o = 0; o < TV_ADAM_OPS; o++) { std::printf(" %ld/%ld", per_op_caught[o], per_op[o]); every_op = every_op && per_op_caught[o] > 0; }
    std::printf("\n");
    if (!every_op) fail("adamw tamper: an op has no caught cell");
    if (caught * 100 < tot * 85) fail("adamw tamper: caught fraction below 85 percent");
  }
  dfree(dw); dfree(dmm); dfree(dv); dfree(dg); dfree(ddm);
}

}  // namespace

int main(int argc, char** argv) {
#ifdef TV_CPU_SHIM
  size_t nrand = 30000;
#else
  size_t nrand = 400000;
#endif
  if (argc > 1) nrand = (size_t)std::strtoull(argv[1], nullptr, 10);
  Totals tot;
  Cls cls[TV_NOPS];
  for (int op = TV_OP_UNPACK; op <= TV_OP_SQRT; op++) {
    std::vector<u32> A, B;
    std::vector<u64> G;
    gen_pairs(op, nrand, 1000 + (u64)op, A, B);
    run_case("mixed", op, A, B, G, 0, true, &cls[op], tot);
  }
  {
    const i32 exps[] = {-170, -149, -126, -100, -60, -24, -10, 0, 10, 60, 80, 100};
    std::vector<u32> A, B;
    std::vector<u64> G;
    gen_cast(nrand, 77, G);
    for (size_t k = 0; k < sizeof(exps) / sizeof(exps[0]); k++) {
      char nm[32];
      std::snprintf(nm, sizeof nm, "exp2=%d", exps[k]);
      run_case(nm, TV_OP_CASTIN, A, B, G, exps[k], exps[k] == -10, &cls[TV_OP_CASTIN], tot);
    }
  }
  for (int op = TV_OP_UNPACK; op <= TV_OP_CASTIN; op++) {
    const Cls& c = cls[op];
    std::printf("TV_FP32_RNE_CLASS op=%s tie=%ld sticky_only=%ld carry=%ld subout=%ld subin=%ld inc1=%ld cancel=%ld gap24_27=%ld gap_gt27=%ld exact=%ld perfsq=%ld\n",
                OPN[op], c.tie, c.sticky_only, c.carry, c.subout, c.subin, c.inc1, c.cancel, c.gapmid, c.gapbig, c.exact, c.perfsq);
  }
  need("mul tie", cls[TV_OP_MUL].tie); need("mul carry", cls[TV_OP_MUL].carry); need("mul subout", cls[TV_OP_MUL].subout);
  need("mul subin", cls[TV_OP_MUL].subin); need("mul inc1", cls[TV_OP_MUL].inc1);
  need("add tie", cls[TV_OP_ADD].tie); need("add carry", cls[TV_OP_ADD].carry); need("add cancel", cls[TV_OP_ADD].cancel);
  need("add gap_gt27", cls[TV_OP_ADD].gapbig); need("add gap24_27", cls[TV_OP_ADD].gapmid); need("add subin", cls[TV_OP_ADD].subin);
  need("add inc1", cls[TV_OP_ADD].inc1); need("add sticky_only", cls[TV_OP_ADD].sticky_only + cls[TV_OP_MUL].sticky_only + cls[TV_OP_DIV].sticky_only);
  need("div exact", cls[TV_OP_DIV].exact); need("div subout", cls[TV_OP_DIV].subout); need("div inc1", cls[TV_OP_DIV].inc1);
  need("div subin", cls[TV_OP_DIV].subin);
  need("sqrt perfsq", cls[TV_OP_SQRT].perfsq); need("sqrt inc1", cls[TV_OP_SQRT].inc1);
  need("castin tie", cls[TV_OP_CASTIN].tie); need("castin carry", cls[TV_OP_CASTIN].carry); need("castin inc1", cls[TV_OP_CASTIN].inc1);
  run_adamw(3000, 4242);
  std::printf("checked_elements=%ld refused_elements=%ld\n", tot.checked, tot.refused);
  if (g_fail == 0) {
    std::printf("TV_FP32_RNE_HARNESS PASS\n");
    return 0;
  }
  std::printf("TV_FP32_RNE_HARNESS FAIL (%d): %s\n", g_fail, g_why.c_str());
  return 1;
}
