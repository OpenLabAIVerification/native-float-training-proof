//! Verifier-owned private state clauses for the fixed two-step792/S8 CPU profile.
//! Chosen recipe/state words enter only as authenticated private inputs. Fixed
//! optimizer rules remain public. Storage clauses are never numerical producers.
pub mod bindings;
pub mod machine;
pub mod optimizer;

pub const POLICY: &[u8] = b"tiny792-private-state-v2;given-finite-W0-no-seed-to-W0-claim;private-training-u32seed-to-key0-seed;private-lr-positive-normal-f32-through-one;fixed-public-beta1-.9-beta2-.95-decay-.1-eps1e-8-clip1;all1584initial-moments-positivezero;three-private-nonnegative-s32-counters-plus1;raw-threefry20rounds;exact-raw-copy-handoffs;typed-storage-not-computational-producers;no-wholetraining-or-ZK-claim\0";
pub const PARAMETERS: usize = 792;
pub const RECIPE_WORDS: usize = 64;
pub const SEED_OFFSET: usize = 0;
pub const LR_OFFSET: usize = 1;
/// A valid synthetic value for constructing both public control programs.
/// The actual rate is a committed private input.
const CONTROL_LR_BITS: u32 = f32::MIN_POSITIVE.to_bits();
pub const STATE_NAMES: [&str; 7] = ["masters", "m", "v", "counters", "lr", "rng", "loader"];
pub const STATE_WORDS: [usize; 7] = [792, 792, 792, 3, 1, 2, 6];
/// These constants are public verification rules, irrespective of their
/// duplicate storage in a hiding recipe commitment.
pub fn fixed_recipe_tail() -> [u32; 62] {
    let mut words = [0; 62];
    words[..5].copy_from_slice(&[
        0.9f32.to_bits(),
        0.95f32.to_bits(),
        0.1f32.to_bits(),
        1e-8f32.to_bits(),
        1f32.to_bits(),
    ]);
    words
}
