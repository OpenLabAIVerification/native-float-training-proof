// GPURES GR-2: the port transcript t on the device (cuda/fasr/txs.cuh) as FFI entries.
// Every entry enqueues on the stream it is given (refused when null, rc -10); rc -11 params, -12 null pointer.
// Nothing here is wired into PROVE.
#include <cuda_runtime.h>
#include <stdint.h>

#include "fasr/b3par.cuh"
#include "fasr/txs.cuh"

using fasr::TxsState;
using fasr::TxTag;

static bool txs_tag(const uint8_t* b, uint32_t n, TxTag* t) {
  if (n > fasr::TX_TAG_MAX || (n && !b)) return false;
  for (uint32_t i = 0; i < fasr::TX_TAG_MAX; i++) t->b[i] = i < n ? b[i] : 0;
  t->n = n;
  return true;
}

static int txs_rc() { return (int)cudaGetLastError(); }

extern "C" int zkml_1to1_txs_init(void* st, const uint8_t* label, uint32_t n, uint32_t k3, void* s) {
  (void)cudaGetLastError();
  if (!s) return -10;
  if (!st || (n && !label)) return -12;
  fasr::k_txs_init<<<1, 1, 0, (cudaStream_t)s>>>((TxsState*)st, label, n, k3);
  return txs_rc();
}

extern "C" int zkml_1to1_txs_absorb_bytes(void* st, const uint8_t* p, uint64_t n, void* s) {
  (void)cudaGetLastError();
  if (!s) return -10;
  if (!st || (n && !p)) return -12;
  if (n == 0) return 0;
  fasr::k_txs_absorb_bytes<<<1, 1, 0, (cudaStream_t)s>>>((TxsState*)st, p, n);
  return txs_rc();
}

extern "C" int zkml_1to1_txs_absorb_words(void* st, const uint64_t* w, uint64_t count, uint32_t canon,
                                          uint32_t* refusal, void* s) {
  (void)cudaGetLastError();
  if (!s) return -10;
  if (!st || (count && !w)) return -12;
  if (canon && !refusal) return -12;
  if (count == 0) return 0;
  fasr::k_txs_absorb_words<<<1, 1, 0, (cudaStream_t)s>>>((TxsState*)st, w, count, canon, refusal);
  return txs_rc();
}

extern "C" int zkml_1to1_txs_absorb_packed(void* st, const uint64_t* w, uint64_t count, uint32_t width,
                                           uint32_t* refusal, void* s) {
  (void)cudaGetLastError();
  if (!s) return -10;
  if (width < 1 || width > 8) return -11;
  if (!st || !refusal || (count && !w)) return -12;
  if (count == 0) return 0;
  fasr::k_txs_absorb_packed<<<1, 1, 0, (cudaStream_t)s>>>((TxsState*)st, w, count, width, refusal);
  return txs_rc();
}

// tag: a HOST pointer (copied into the kernel arguments); payload and the rest: device pointers.
extern "C" int zkml_1to1_txs_tview_absorb(void* st, const uint8_t* tag, uint32_t tl, uint32_t kind, const uint8_t* p,
                                          uint64_t n, uint32_t* refusal, void* s) {
  (void)cudaGetLastError();
  if (!s) return -10;
  TxTag t;
  if (!txs_tag(tag, tl, &t) || (kind != 0xA5 && kind != 0x5A)) return -11;
  if (!st || !refusal || (n && !p)) return -12;
  fasr::k_txs_tview_absorb<<<1, 1, 0, (cudaStream_t)s>>>((TxsState*)st, t, (uint8_t)kind, p, n, refusal);
  return txs_rc();
}

extern "C" int zkml_1to1_txs_bulk_image(void* st, uint64_t blob_len, uint64_t chunk, const uint8_t* root, void* s) {
  (void)cudaGetLastError();
  if (!s) return -10;
  if (!st || !root) return -12;
  fasr::k_txs_bulk_image<<<1, 1, 0, (cudaStream_t)s>>>((TxsState*)st, blob_len, chunk, root);
  return txs_rc();
}

extern "C" int zkml_1to1_txs_digest(const void* st, uint8_t* out32, void* s) {
  (void)cudaGetLastError();
  if (!s) return -10;
  if (!st || !out32) return -12;
  fasr::k_txs_digest<<<1, 1, 0, (cudaStream_t)s>>>((const TxsState*)st, out32);
  return txs_rc();
}

extern "C" int zkml_1to1_txs_squeeze3(void* st, uint64_t* out3, void* s) {
  (void)cudaGetLastError();
  if (!s) return -10;
  if (!st || !out3) return -12;
  fasr::k_txs_squeeze3<<<1, 4, 0, (cudaStream_t)s>>>((TxsState*)st, out3);
  return txs_rc();
}

extern "C" int zkml_1to1_txs_tview_squeeze3(void* st, const uint8_t* tag, uint32_t tl, uint64_t* out3, void* s) {
  (void)cudaGetLastError();
  if (!s) return -10;
  TxTag t;
  if (!txs_tag(tag, tl, &t)) return -11;
  if (!st || !out3) return -12;
  fasr::k_txs_tview_squeeze3<<<1, 4, 0, (cudaStream_t)s>>>((TxsState*)st, t, out3);
  return txs_rc();
}

extern "C" int zkml_1to1_txs_tview_index(void* st, const uint8_t* tag, uint32_t tl, uint64_t n, uint64_t* out1,
                                         void* s) {
  (void)cudaGetLastError();
  if (!s) return -10;
  TxTag t;
  if (!txs_tag(tag, tl, &t) || n == 0) return -11;
  if (!st || !out1) return -12;
  fasr::k_txs_tview_index<<<1, 1, 0, (cudaStream_t)s>>>((TxsState*)st, t, n, out1);
  return txs_rc();
}

// One sum-check round on t: absorb the picked elements (bit i of pick), then squeeze_coords(3) into chal; the
// absorbed words go to log (nullable). nelem 1..5, deg 1..3 (the field degree), pick below 2^nelem and nonzero.
extern "C" int zkml_1to1_txs_round(void* st, const uint64_t* poly, uint32_t nelem, uint32_t deg, uint32_t pick,
                                   uint64_t* chal, uint64_t* log, uint32_t* refusal, void* s) {
  (void)cudaGetLastError();
  if (!s) return -10;
  if (nelem < 1 || nelem > 5 || deg < 1 || deg > 3 || pick == 0 || (pick >> nelem) != 0) return -11;
  if (!st || !poly || !chal || !refusal) return -12;
  fasr::k_txs_round<<<1, 4, 0, (cudaStream_t)s>>>((TxsState*)st, poly, nelem, deg, pick, chal, log, refusal);
  return txs_rc();
}

// The chunk-parallel absorb of the typed chain C (B3State s, idx in st: 40 B): s' = derive_key(absorb, s || hdr ||
// payload). Needs a message over 1 KiB (42 + tag + payload) and at most 4 MiB; scratch holds 16 x nchunks words.
extern "C" int zkml_1to1_b3_absorb_par(void* st, const uint8_t* tag, uint32_t tl, const uint8_t* pay, uint64_t plen,
                                       uint32_t* scratch, uint64_t scratch_words, void* s) {
  (void)cudaGetLastError();
  if (!s) return -10;
  TxTag t;
  if (!txs_tag(tag, tl, &t)) return -11;
  if (!st || !scratch || (plen && !pay)) return -12;
  const uint64_t total = 42 + (uint64_t)tl + plen;
  const uint64_t nch = (total + fasr::B3_CHUNK_LEN - 1) / fasr::B3_CHUNK_LEN;
  if (nch < 2 || nch > fasr::B3P_MAX_CHUNKS || scratch_words < 16 * nch) return -11;
  fasr::TxKeys keys;
  fasr::tx_keys_init(keys);
  const uint32_t blocks = (uint32_t)((nch + 63) / 64);
  fasr::k_b3p_chunks<<<blocks, 64, 0, (cudaStream_t)s>>>(keys, (const fasr::TxState*)st, t, pay, plen, (uint32_t)nch,
                                                          scratch);
  fasr::k_b3p_merge<<<1, 1024, 0, (cudaStream_t)s>>>(keys, (fasr::TxState*)st, scratch, (uint32_t)nch);
  return txs_rc();
}
