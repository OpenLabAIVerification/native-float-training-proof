// K-ATTN ABI 2: exact exp witness and av from E4M3 codes (spec v1.3.6 1.8).
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KATTN_ABI 2u
#define KATTN_MAXB 8u
#define KATTN_DHEAD 64u

// Return codes (0 = queued; > 0 = a cudaError_t of a launch).
#define KATTN_RC_STREAM (-10)  // null, legacy or per-thread default stream
#define KATTN_RC_SHAPE (-11)   // shape, cover or config refused
#define KATTN_RC_NULL (-12)    // a required pointer is null
#define KATTN_RC_WS (-13)      // workspace smaller than kattn_ws_bytes
#define KATTN_RC_ABI (-14)     // args.abi != KATTN_ABI
#define KATTN_RC_ALIGN (-15)   // an output or ws not 16-byte aligned
#define KATTN_RC_LEN (-16)     // a given buffer is shorter than its *_len rule
#define KATTN_RC_LOG (-17)     // the launch log overflowed (T-SC1)

// Refusal bits, OR-ed into *err on the device.
#define KATTN_E_NAN 1u     // code 0x7F or 0xFF
#define KATTN_E_RANGE 2u   // |score| >= 2^(span-1)
#define KATTN_E_SPAN 4u    // u outside [0, 2^(lb+hb)), or u < 0 unmasked
#define KATTN_E_NOATT 8u   // no first attained position, or pass 2 != pass 1
#define KATTN_E_DENOM 16u  // D_b >= p
#define KATTN_E_AVFRAC 32u // av not an integer at frac vf

// Flags.
#define KATTN_ZERO_SLOT3 1u  // slot 3 of every stack set to 0 on the stream
#define KATTN_GENERIC 2u     // test: the runtime R-h chain in pass 2 and av

// Layouts: KATTN/interface_note.txt S2. A null output is not written.
typedef struct KattnArgs {
  uint32_t abi;    // KATTN_ABI
  uint32_t flags;  // KATTN_ZERO_SLOT3
  uint32_t ns;     // 1..16
  uint32_t heads;  // query heads in this call
  uint32_t kv;     // head h reads KV group h / (heads / kv)
  uint32_t nb;     // blocks of the 9.7 R-a cover, 1..KATTN_MAXB
  uint32_t desc[3 * KATTN_MAXB];  // (nr, nc, row_lo) per block
  uint32_t lb, hb, span, db, out; // R-h config (production: 25, 19, 43, 8, 20)
  uint32_t vf;     // frac of av_int, 0..9
  const uint8_t* q_codes;  // [heads][S][64]
  const uint8_t* k_codes;  // [kv][S][64]
  const uint8_t* v_codes;  // [kv][S][64]; for av_int or av_field
  const uint32_t* tj;      // ceil(lb / db) x 2^db words (kattn_tj_from_tab)
  void* ws;                // device workspace, 16-byte aligned
  uint64_t ws_bytes;
  uint64_t* stacks;    // [heads][n_stack]: lo, hi, att, 0 per block
  uint64_t* acol;      // [heads][n_elems]: A = TabExp[lo]
  uint64_t* packed;    // acol layout: u | att << 63
  uint64_t* smax_col;  // row i of head h at i + S h; null: in ws
  uint32_t* argf;      // first argmax, i + S h; null: in ws
  uint64_t* denoms;    // D_b at i + S h
  int64_t* av_int;     // [heads][S][64]: av at frac vf
  uint64_t* av_field;  // [heads][S][64]: av x 2^-9 mod p
  uint32_t* err;       // required; the caller zeroes it
  // ABI 2: length in elements of each non-null buffer; shorter is KATTN_RC_LEN.
  // Least: q heads S 64; k, v kv S 64; tj ceil(lb / db) 2^db; stacks heads
  // n_stack; acol, packed heads n_elems; smax, argf, denoms heads S; av_int,
  // av_field heads S 64; err 1 (n_stack, n_elems from kattn_sizes).
  uint64_t q_len, k_len, v_len, tj_len, stacks_len, acol_len, packed_len;
  uint64_t smax_len, argf_len, denoms_len, av_int_len, av_field_len, err_len;
} KattnArgs;

int zkml_1to1_kattn_abi(void);
// Workspace bytes for the shape and the outputs set in *a (pointers or 1).
int zkml_1to1_kattn_ws_bytes(const KattnArgs* a, uint64_t* out);
// Words per head: n_stack (4 sum n_b) and n_elems (sum n_b).
int zkml_1to1_kattn_sizes(const KattnArgs* a, uint64_t* n_stack, uint64_t* n_elems);
// Decode, pass 1, pass 2 (stacks or packed), av (av_int or av_field).
// Refused: out > 20 with av; acol with no stacks or packed; denoms with no
// pass 2 and no av.
int zkml_1to1_kattn_run(const KattnArgs* a, cudaStream_t st);
// T_j[d] = TabExp[d << (db j)] from the device TabExp table (2^lb u64 words).
int zkml_1to1_kattn_tj_from_tab(const uint64_t* tab, uint32_t lb, uint32_t db, uint32_t out, uint32_t* tj,
                                cudaStream_t st);
// T-SC1: on != 0 clears and starts the launch log; 0 stops it.
int zkml_1to1_kattn_launch_log(int on);
// Log words, 5 per launch (id, grid x, grid y, block, smem; id KATTN_LG_*).
// Returns the word count; a null out only counts; cap bounds the copy.
// KATTN_RC_LOG if the log overflowed.
int zkml_1to1_kattn_launch_read(uint32_t* out, uint32_t cap);
#define KATTN_LG_DECODE_Q 1u
#define KATTN_LG_DECODE_K 2u
#define KATTN_LG_DECODE_V 3u
#define KATTN_LG_PASS1 4u
#define KATTN_LG_PASS2 5u
#define KATTN_LG_AV 6u
#define KATTN_LG_TJ 7u
#define KATTN_LG_MEMSET3 8u  // grid x, y = low, high word of the byte count

#ifdef __cplusplus
}
#endif
