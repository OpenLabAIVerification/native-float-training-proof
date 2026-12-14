// K-ATTN stable entries (kattn/kattn.h) over the s1 kernels and the av pass.
#include "kattn/kattn.h"
#include "kattn/kattn_s1.cu"
#include "kattn/kattn_av.cuh"

namespace kattn {

// T-SC1 launch log: 5 words per launch (kattn.h), read by launch_read.
static int g_log = 0;
static uint32_t g_over = 0, g_nw = 0;
constexpr uint32_t LOG_WORDS = 5 * 4096;
static uint32_t g_lw[LOG_WORDS];

static void logl(uint32_t id, dim3 g, uint32_t b, size_t smem) {
  if (!g_log) return;
  if (g_nw + 5 > LOG_WORDS) {
    g_over = 1;
    return;
  }
  g_lw[g_nw++] = id;
  g_lw[g_nw++] = g.x;
  g_lw[g_nw++] = g.y;
  g_lw[g_nw++] = b;
  g_lw[g_nw++] = uint32_t(smem);
}

struct Plan {
  Cover cv;
  Cfg cf;
  uint32_t S, rows_pad;
  bool p2, av;
  uint64_t o_q, o_k, o_v, o_sm, o_af, bytes;
};

static uint64_t up256(uint64_t x) { return (x + 255) & ~uint64_t(255); }

static int plan(const KattnArgs* a, Plan* p) {
  if (!a) return KATTN_RC_NULL;
  if (a->abi != KATTN_ABI) return KATTN_RC_ABI;
  if (!make_cover(a->ns, a->desc, a->nb, &p->cv)) return KATTN_RC_SHAPE;
  if (!make_cfg(a->lb, a->hb, a->span, a->db, a->out, &p->cf)) return KATTN_RC_SHAPE;
  if (a->heads < 1 || a->kv < 1 || a->heads % a->kv != 0 || a->vf > 9) return KATTN_RC_SHAPE;
  if (a->flags & ~(KATTN_ZERO_SLOT3 | KATTN_GENERIC)) return KATTN_RC_SHAPE;
  p->S = 1u << a->ns;
  p->rows_pad = ((p->S + TM - 1) / TM) * TM;
  p->p2 = a->stacks != nullptr || a->packed != nullptr;
  p->av = a->av_int != nullptr || a->av_field != nullptr;
  if (p->av && a->out > 20) return KATTN_RC_SHAPE;  // e bytes and the int32 bound
  if (a->acol && !p->p2) return KATTN_RC_SHAPE;
  if (a->denoms && !p->p2 && !p->av) return KATTN_RC_SHAPE;
  const uint64_t pl = uint64_t(NPL) * p->rows_pad * KD;
  uint64_t o = 0;
  p->o_q = o;
  o = up256(o + uint64_t(a->heads) * pl);
  p->o_k = o;
  o = up256(o + uint64_t(a->kv) * pl);
  p->o_v = o;
  if (p->av) o = up256(o + uint64_t(a->kv) * pl);
  p->o_sm = o;
  if (!a->smax_col) o = up256(o + uint64_t(a->heads) * p->S * 8);
  p->o_af = o;
  if (!a->argf) o = up256(o + uint64_t(a->heads) * p->S * 4);
  p->bytes = o;
  return 0;
}

}  // namespace kattn

extern "C" int zkml_1to1_kattn_abi(void) {
  (void)cudaGetLastError();
  return int(KATTN_ABI);
}

extern "C" int zkml_1to1_kattn_launch_log(int on) {
  (void)cudaGetLastError();
  if (on) {
    kattn::g_nw = 0;
    kattn::g_over = 0;
  }
  kattn::g_log = on ? 1 : 0;
  return 0;
}

extern "C" int zkml_1to1_kattn_launch_read(uint32_t* out, uint32_t cap) {
  (void)cudaGetLastError();
  if (kattn::g_over) return KATTN_RC_LOG;
  for (uint32_t i = 0; out && i < cap && i < kattn::g_nw; i++) out[i] = kattn::g_lw[i];
  return int(kattn::g_nw);
}

extern "C" int zkml_1to1_kattn_ws_bytes(const KattnArgs* a, uint64_t* out) {
  (void)cudaGetLastError();
  kattn::Plan p;
  if (!out) return KATTN_RC_NULL;
  int rc = kattn::plan(a, &p);
  if (rc) return rc;
  *out = p.bytes;
  return 0;
}

extern "C" int zkml_1to1_kattn_sizes(const KattnArgs* a, uint64_t* n_stack, uint64_t* n_elems) {
  (void)cudaGetLastError();
  kattn::Plan p;
  if (!n_stack || !n_elems) return KATTN_RC_NULL;
  int rc = kattn::plan(a, &p);
  if (rc) return rc;
  *n_stack = p.cv.n_stack;
  *n_elems = p.cv.n_elems;
  return 0;
}

extern "C" int zkml_1to1_kattn_run(const KattnArgs* a, cudaStream_t st) {
  (void)cudaGetLastError();
  using namespace kattn;
  if (!stream_ok(st)) return KATTN_RC_STREAM;
  Plan p;
  int rc = plan(a, &p);
  if (rc) return rc;
  if (!a->q_codes || !a->k_codes || !a->tj || !a->ws || !a->err) return KATTN_RC_NULL;
  if (p.av && !a->v_codes) return KATTN_RC_NULL;
  auto mis = [](const void* q) { return (reinterpret_cast<uintptr_t>(q) & 15u) != 0; };
  if (mis(a->ws) || mis(a->stacks) || mis(a->acol) || mis(a->packed) || mis(a->av_int) || mis(a->av_field))
    return KATTN_RC_ALIGN;
  if (a->ws_bytes < p.bytes) return KATTN_RC_WS;
  const uint64_t HS = uint64_t(a->heads) * p.S, hd = uint64_t(a->heads) * p.S * KD,
                 kd = uint64_t(a->kv) * p.S * KD;
  const bool bad = a->err_len < 1 || a->q_len < hd || a->k_len < kd || (p.av && a->v_len < kd) ||
                   a->tj_len < (uint64_t(p.cf.steps) << p.cf.db) ||
                   (a->stacks && a->stacks_len < uint64_t(a->heads) * p.cv.n_stack) ||
                   (a->acol && a->acol_len < uint64_t(a->heads) * p.cv.n_elems) ||
                   (a->packed && a->packed_len < uint64_t(a->heads) * p.cv.n_elems) ||
                   (a->smax_col && a->smax_len < HS) || (a->argf && a->argf_len < HS) ||
                   (a->denoms && a->denoms_len < HS) || (a->av_int && a->av_int_len < hd) ||
                   (a->av_field && a->av_field_len < hd);
  if (bad) return KATTN_RC_LEN;
  uint8_t* ws = static_cast<uint8_t*>(a->ws);
  int8_t* qpl = reinterpret_cast<int8_t*>(ws + p.o_q);
  int8_t* kpl = reinterpret_cast<int8_t*>(ws + p.o_k);
  int8_t* vpl = reinterpret_cast<int8_t*>(ws + p.o_v);
  uint64_t* smax = a->smax_col ? a->smax_col : reinterpret_cast<uint64_t*>(ws + p.o_sm);
  uint32_t* argf = a->argf ? a->argf : reinterpret_cast<uint32_t*>(ws + p.o_af);
  const dim3 dg(2048), grid(p.rows_pad / TM, a->heads);
  logl(KATTN_LG_DECODE_Q, dg, 256, 0);
  k_decode<<<dg, 256, 0, st>>>(a->q_codes, a->heads, p.S, p.rows_pad, qpl, a->err);
  logl(KATTN_LG_DECODE_K, dg, 256, 0);
  k_decode<<<dg, 256, 0, st>>>(a->k_codes, a->kv, p.S, p.rows_pad, kpl, a->err);
  if (p.av) {
    logl(KATTN_LG_DECODE_V, dg, 256, 0);
    k_decode_v<<<dg, 256, 0, st>>>(a->v_codes, a->kv, p.S, p.rows_pad, vpl, a->err);
  }
  logl(KATTN_LG_PASS1, grid, THREADS, 0);
  k_pass1<<<grid, THREADS, 0, st>>>(p.cv, p.cf, a->heads, a->kv, qpl, kpl, p.rows_pad, smax, argf, a->err);
  if (p.p2) {
    if ((a->flags & KATTN_ZERO_SLOT3) && a->stacks) {
      for (uint32_t h = 0; h < a->heads; h++)
        for (uint32_t b = 0; b < p.cv.nb; b++) {
          const uint64_t n = uint64_t(1) << (p.cv.nr[b] + p.cv.nc[b]);
          logl(KATTN_LG_MEMSET3, dim3(uint32_t(n * 8), uint32_t((n * 8) >> 32)), 0, 0);
          cudaError_t e = cudaMemsetAsync(a->stacks + uint64_t(h) * p.cv.n_stack + p.cv.soff[b] + 3 * n, 0,
                                          n * 8, st);
          if (e != cudaSuccess) return (int)e;
        }
    }
    const bool prod = p.cf.lb == 25 && p.cf.db == 8 && p.cf.steps == 4 && p.cf.out == 20 &&
                      !(a->flags & KATTN_GENERIC);
    auto k2 = a->packed ? (prod ? k_pass2<true, true> : k_pass2<false, true>)
                        : (prod ? k_pass2<true, false> : k_pass2<false, false>);
    logl(KATTN_LG_PASS2, grid, THREADS, 0);
    k2<<<grid, THREADS, 0, st>>>(p.cv, p.cf, a->heads, a->kv, qpl, kpl, p.rows_pad, a->tj, smax, argf, a->stacks,
                                 a->acol, a->packed, a->denoms, a->err);
  }
  if (p.av) {
    logl(KATTN_LG_AV, grid, THREADS, 0);
    const bool prod = p.cf.lb == 25 && p.cf.db == 8 && p.cf.steps == 4 && p.cf.out == 20 &&
                      !(a->flags & KATTN_GENERIC);
    auto kern = prod ? k_av<true> : k_av<false>;
    kern<<<grid, THREADS, 0, st>>>(a->ns, p.cf, a->heads, a->kv, a->vf, qpl, kpl, vpl, p.rows_pad, a->tj, smax,
                                   a->av_int, a->av_field, p.p2 ? nullptr : a->denoms, a->err);
  }
  return (int)cudaGetLastError();
}

namespace kattn {
__global__ void k_tj(const uint64_t* tab, uint32_t lb, uint32_t db, uint32_t steps, uint32_t* tj) {
  const uint32_t n = steps << db;
  for (uint32_t x = blockIdx.x * blockDim.x + threadIdx.x; x < n; x += gridDim.x * blockDim.x) {
    const uint32_t j = x >> db, d = x & ((1u << db) - 1u);
    const uint64_t idx = uint64_t(d) << (db * j);
    tj[x] = idx < (uint64_t(1) << lb) ? uint32_t(tab[idx]) : 0u;
  }
}
}  // namespace kattn

extern "C" int zkml_1to1_kattn_tj_from_tab(const uint64_t* tab, uint32_t lb, uint32_t db, uint32_t out,
                                           uint32_t* tj, cudaStream_t st) {
  (void)cudaGetLastError();
  using namespace kattn;
  if (!stream_ok(st)) return KATTN_RC_STREAM;
  if (!tab || !tj) return KATTN_RC_NULL;
  if (lb < 1 || lb > 25 || db < 1 || db > 8 || out < 1 || out > 31) return KATTN_RC_SHAPE;
  const uint32_t steps = (lb + db - 1) / db;
  if ((steps << db) > TJ_MAX) return KATTN_RC_SHAPE;
  logl(KATTN_LG_TJ, dim3(8), 256, 0);
  k_tj<<<8, 256, 0, st>>>(tab, lb, db, steps, tj);
  return (int)cudaGetLastError();
}
