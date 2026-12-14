//! Whole-model resident assembly: `faithful` (the arch §4 forward+backward
//! measure), `faithful_inference` (the forward-only inference prove), `sound`
//! (the whole-model sound inference proof) and `train_sound` (T14 — the
//! whole-model sound SGD step, THE DELIVERABLE).
pub mod faithful;
pub mod faithful_inference;
pub mod selfcheck;
pub mod sound;
pub mod train_sound;
