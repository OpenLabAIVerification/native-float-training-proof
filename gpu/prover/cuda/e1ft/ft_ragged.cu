// Ragged top levels A and B of 1 FT stack (P-FTB R-T2, R-T3; route R piece P2). Included at the end of
// e1_ft.cu (the e1ft namespace of ft_gpu.cu supplies ext3). Single block, 2^k <= 1,024 units, state and
// operands in device memory only; c, d, the true roots and the masks are secret class: never read back.
//   level A (lv 0): sum_y eq(zeta, y) (X + lam Y) Z,  X = R_num + c R_den, Y = R_den, Z = d
//   level B (lv 1): sum_y eq(rho,  y) (X + (Z + lam) Y), X = R_num,         Y = R_den, Z = c
// Pads (unit u >= T): R = (0, 1), c = 0, d = 1 (public; the cells there are ignored).
// Round i folds variable i (bit i of the unit index) of the 3 arrays; G_i(x) is the sum over y > i of
// eq(z_>i, y) g(r_<i, x, y), without the factor eq(z_i, x) (form (a): the verifier divides eq out, so
// the round sends G_i(0), G_i(2) and derives G_i(1) from its claim). Masked (mask != 0) the last round
// (variable k - 1 = t_g) uses atoms V + kappa(x) u_h, kappa(x) = x (1 - x): degree 4 there, 2 elsewhere;
// the children are V(rho) + kappa(r_(k-1)) u_h. Level B adds off (mask_a = level A group) to every value. u_h = mask[4 h + t] (ftsc group of the level: h = 0, 1, 2
// = X, Y, Z). R-C cells: element (w, u, t) at cd[u + 2^k (w + 2 t)], c w = 0, d w = 1.
// Call order per level: init; round i = 0 .. k - 1 (r = r_(i-1), ignored at i = 0); round i = k (r =
// r_(k-1)) writes the 3 children; scrub. out (device, 5 + 3 ext3): G(0) .. G(4) (G(3), G(4) only masked
// and only in round k - 1), then the children at i = k. Public values only: the host may read `out`.
#ifndef FT_RAGGED_CU
#define FT_RAGGED_CU

namespace e1ft {

#define RAG_KMAX 10
#define RAG_N (1 << RAG_KMAX)
#define RAG_TPB 256
#define RAG_OUT_E3 8  // 5 round values + 3 children

// state: 2 buffers x 3 arrays x RAG_N ext3 (3 words each)
#define RAG_STATE_WORDS (2ull * 3 * RAG_N * 3)

struct RagArgs {
  uint32_t k, T, i, masked;
  const uint64_t* roots;  // T x (p, q) ext3: 6 words per unit
  const uint64_t* cd;     // R-C frame of the stack
  const uint64_t* mask;   // ftsc group base of the level, 12 words used; unused unmasked
  const uint64_t* maskA;  // level B masked: the level A group (off); else null
  uint64_t* st;
  uint64_t* out;
  ext3 lam, r;
  ext3 z[RAG_KMAX];
};

__device__ __forceinline__ ext3 rag_ld(const uint64_t* p) { return ext3{p[0], p[1], p[2]}; }
__device__ __forceinline__ void rag_stw(uint64_t* p, ext3 v) {
  p[0] = v.c0;
  p[1] = v.c1;
  p[2] = v.c2;
}
__device__ __forceinline__ uint64_t* rag_arr(uint64_t* st, int buf, int a) {
  return st + ((size_t)(buf * 3 + a) * RAG_N) * 3;
}

template <int LV>
__global__ void k_rag_init(RagArgs g) {
  const uint32_t n = 1u << g.k;
  for (uint32_t u = threadIdx.x; u < n; u += blockDim.x) {
    ext3 rn = e3_zero(), rd = e3_one(), c = e3_zero(), d = e3_one();
    if (u < g.T) {
      rn = rag_ld(g.roots + 6 * (size_t)u);
      rd = rag_ld(g.roots + 6 * (size_t)u + 3);
      c = ext3{g.cd[u + (size_t)n * 0], g.cd[u + (size_t)n * 2], g.cd[u + (size_t)n * 4]};
      d = ext3{g.cd[u + (size_t)n * 1], g.cd[u + (size_t)n * 3], g.cd[u + (size_t)n * 5]};
    }
    ext3 x, y, z;
    if (LV == 0) {
      x = e3_add(rn, e3_mul(c, rd));
      y = rd;
      z = d;
    } else {
      x = rn;
      y = rd;
      z = c;
    }
    rag_stw(rag_arr(g.st, 0, 0) + 3 * (size_t)u, x);
    rag_stw(rag_arr(g.st, 0, 1) + 3 * (size_t)u, y);
    rag_stw(rag_arr(g.st, 0, 2) + 3 * (size_t)u, z);
  }
}

// weight of the pair index m in round i: prod_{j > i} eq(z_j, bit (j - i - 1) of m)
__device__ ext3 rag_w(const RagArgs& g, uint32_t m) {
  ext3 w = e3_one();
  for (uint32_t j = g.i + 1; j < g.k; j++) {
    const ext3 zj = g.z[j];
    w = e3_mul(w, ((m >> (j - g.i - 1)) & 1) ? zj : e3_sub(e3_one(), zj));
  }
  return w;
}

__device__ __forceinline__ ext3 rag_kappa_x(int x) {
  // x (1 - x) at x = 0..4 in the base field
  const uint64_t v[5] = {0, 0, GL_P - 2, GL_P - 6, GL_P - 12};
  return e3_from_base(v[x]);
}

template <int LV>
__global__ void k_rag_level(RagArgs g) {
  __shared__ ext3 sh[RAG_TPB];
  const uint32_t k = g.k, i = g.i;
  // fold of round i - 1 (r) into buffer i & 1
  if (i >= 1) {
    const uint32_t outn = 1u << (k - i);
    for (int a = 0; a < 3; a++) {
      const uint64_t* src = rag_arr(g.st, (i - 1) & 1, a);
      uint64_t* dst = rag_arr(g.st, i & 1, a);
      for (uint32_t t = threadIdx.x; t < outn; t += blockDim.x) {
        const ext3 lo = rag_ld(src + 3 * (size_t)(2 * t)), hi = rag_ld(src + 3 * (size_t)(2 * t + 1));
        rag_stw(dst + 3 * (size_t)t, e3_add(lo, e3_mul(g.r, e3_sub(hi, lo))));
      }
    }
    __syncthreads();
  }
  const int buf = i & 1;
  const uint64_t* X = rag_arr(g.st, buf, 0);
  const uint64_t* Y = rag_arr(g.st, buf, 1);
  const uint64_t* Z = rag_arr(g.st, buf, 2);
  if (i == k) {
    if (threadIdx.x == 0) {
      ext3 v[3] = {rag_ld(X), rag_ld(Y), rag_ld(Z)};
      if (g.masked) {
        const ext3 kr = e3_mul(g.r, e3_sub(e3_one(), g.r));
        for (int h = 0; h < 3; h++) v[h] = e3_add(v[h], e3_mul(kr, rag_ld(g.mask + 4 * h)));
      }
      for (int h = 0; h < 3; h++) rag_stw(g.out + 3 * (5 + h), v[h]);
    }
    return;
  }
  const bool last_masked = g.masked && i + 1 == k;
  // level B claim = the masked A children: off = kappa(rhoA_(k-1)) (uA_0 + lamB uA_1), constant in y,
  // added to every sent value of every round (p_ftb.txt:65-66 CB-4'; s10_parts.txt:44-45, :125 w =
  // (1, lamB); no xi at level A, :52). Level A: off = 0. The outer mask S (mu_t, eps) is not in P2.
  ext3 off = e3_zero();
  if (LV == 1 && g.masked && g.maskA) {
    const ext3 kz = e3_mul(g.z[k - 1], e3_sub(e3_one(), g.z[k - 1]));
    off = e3_mul(kz, e3_add(rag_ld(g.maskA), e3_mul(g.lam, rag_ld(g.maskA + 4))));
  }
  const int nx = last_masked ? 5 : 3;
  const uint32_t pairs = 1u << (k - 1 - i);
  ext3 u[3] = {e3_zero(), e3_zero(), e3_zero()};
  if (last_masked)
    for (int h = 0; h < 3; h++) u[h] = rag_ld(g.mask + 4 * h);
  for (int x = 0; x < nx; x++) {
    ext3 acc = e3_zero();
    for (uint32_t m = threadIdx.x; m < pairs; m += blockDim.x) {
      ext3 at[3];
      const uint64_t* A[3] = {X, Y, Z};
      for (int h = 0; h < 3; h++) {
        const ext3 a0 = rag_ld(A[h] + 3 * (size_t)(2 * m)), a1 = rag_ld(A[h] + 3 * (size_t)(2 * m + 1));
        at[h] = e3_add(a0, e3_scale(e3_sub(a1, a0), (uint64_t)x));
        if (last_masked) at[h] = e3_add(at[h], e3_mul(rag_kappa_x(x), u[h]));
      }
      ext3 s;
      if (LV == 0)
        s = e3_mul(e3_add(at[0], e3_mul(g.lam, at[1])), at[2]);
      else
        s = e3_add(at[0], e3_mul(e3_add(at[2], g.lam), at[1]));
      acc = e3_add(acc, e3_mul(rag_w(g, m), s));
    }
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (uint32_t w = blockDim.x / 2; w > 0; w >>= 1) {
      if (threadIdx.x < w) sh[threadIdx.x] = e3_add(sh[threadIdx.x], sh[threadIdx.x + w]);
      __syncthreads();
    }
    if (threadIdx.x == 0) rag_stw(g.out + 3 * x, e3_add(sh[0], off));
    __syncthreads();
  }
  if (threadIdx.x == 0)
    for (int x = nx; x < 5; x++) rag_stw(g.out + 3 * x, e3_zero());
}

}  // namespace e1ft

extern "C" {

// words of the state buffer the caller supplies (device, zeroed by scrub)
uint64_t zkml_e1ft_rag_state_words(void) { return RAG_STATE_WORDS; }
// device words of `out`
uint64_t zkml_e1ft_rag_out_words(void) { return 3ull * RAG_OUT_E3; }

// rc 0 ok; 1 k not in 1..10; 2 level not 0 or 1; 3 T not in 1..2^k; 4 round past k; 5 null pointer;
// 6 CUDA error; 7 non-canonical host input. z: k ext3 (host, 3 words each); lam, r: 1 ext3 (host).
static int rag_check(uint32_t lv, uint32_t k, uint32_t T, uint32_t i) {
  if (k < 1 || k > RAG_KMAX) return 1;
  if (lv > 1) return 2;
  if (T < 1 || T > (1u << k)) return 3;
  if (i > k) return 4;
  return 0;
}

int zkml_e1ft_rag_init(uint32_t lv, uint32_t k, uint32_t T, const uint64_t* roots, const uint64_t* cd,
                       uint64_t* st, void* stream) {
  const int rc = rag_check(lv, k, T, 0);
  if (rc) return rc;
  if (!roots || !cd || !st) return 5;
  e1ft::RagArgs g{};
  g.k = k;
  g.T = T;
  g.roots = roots;
  g.cd = cd;
  g.st = st;
  cudaStream_t s = (cudaStream_t)stream;
  if (lv == 0)
    e1ft::k_rag_init<0><<<1, RAG_TPB, 0, s>>>(g);
  else
    e1ft::k_rag_init<1><<<1, RAG_TPB, 0, s>>>(g);
  return cudaGetLastError() == cudaSuccess ? 0 : 6;
}

int zkml_e1ft_rag_round(uint32_t lv, uint32_t k, uint32_t i, const uint64_t* mask,
                        const uint64_t* mask_a, uint64_t* st,
                        const uint64_t* z, const uint64_t* lam, const uint64_t* r, uint64_t* out,
                        void* stream) {
  const int rc = rag_check(lv, k, 1, i);
  if (rc) return rc;
  if (!st || !out || !z || !lam || !r) return 5;
  e1ft::RagArgs g{};
  g.k = k;
  g.T = 1;
  g.i = i;
  g.masked = mask != nullptr;
  g.mask = mask;
  g.maskA = mask_a;
  g.st = st;
  g.out = out;
  for (int a = 0; a < 3; a++) {
    if (lam[a] >= 0xFFFFFFFF00000001ull || r[a] >= 0xFFFFFFFF00000001ull) return 7;
  }
  g.lam = e1ft::ext3{lam[0], lam[1], lam[2]};
  g.r = e1ft::ext3{r[0], r[1], r[2]};
  for (uint32_t j = 0; j < k; j++) {
    for (int a = 0; a < 3; a++)
      if (z[3 * j + a] >= 0xFFFFFFFF00000001ull) return 7;
    g.z[j] = e1ft::ext3{z[3 * j], z[3 * j + 1], z[3 * j + 2]};
  }
  cudaStream_t s = (cudaStream_t)stream;
  if (lv == 0)
    e1ft::k_rag_level<0><<<1, RAG_TPB, 0, s>>>(g);
  else
    e1ft::k_rag_level<1><<<1, RAG_TPB, 0, s>>>(g);
  return cudaGetLastError() == cudaSuccess ? 0 : 6;
}

// zero-fill the state (secret class) on the stream
int zkml_e1ft_rag_scrub(uint64_t* st, void* stream) {
  if (!st) return 5;
  return cudaMemsetAsync(st, 0, RAG_STATE_WORDS * 8, (cudaStream_t)stream) == cudaSuccess ? 0 : 6;
}

}  // extern "C"

#endif  // FT_RAGGED_CU
