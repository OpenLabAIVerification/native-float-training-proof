//! K6: field extras.
//!
//! The device header `cuda/1to1/k6.cuh` has the naive bodies: `gl_neg`,
//! `gl_pow`, `gl_inv`, the GF(p^2) versions, the integer encodes,
//! `i128_round_div` and the one `embed_i128` (A6, pin semantics). Twins call
//! `k6::embed_i128`; none keeps a local copy. Host-callable K6 ops, if any, go
//! here.
