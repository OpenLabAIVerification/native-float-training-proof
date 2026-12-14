//! The resident ATTENTION pieces: `ops` (non-spine, non-GEMM witness ops),
//! `block` (the device-resident faithful GQA block), `sound` (the sound
//! resident attention half) and `backward_sound` (T11).
pub mod backward_sound;
pub mod block;
pub mod ops;
pub mod sound;
