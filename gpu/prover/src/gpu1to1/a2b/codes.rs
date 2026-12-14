//! Targets packed to codes, and the code table (cached per params).

use crate::committed_cast_lean::{Alphabet, LeanParams};
use crate::dyadic::Dyadic;
use crate::gpu1to1::core::{DevElem, DevErr, DevResult};
pub use crate::gpu1to1::model::a2b::A2bEntry;
use crate::gpu1to1::model::a2b::{code_table, codes_of, A2B_ENTRY_BYTES};
use std::any::TypeId;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

fn word(b: &[u8], i: usize) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[8 * i..8 * i + 8]);
    u64::from_le_bytes(a)
}

// SAFETY: 48 bytes, six little-endian u64 words, `unpack(pack(x)) == x`.
unsafe impl DevElem for A2bEntry {
    const BYTES: usize = A2B_ENTRY_BYTES;
    fn pack(src: &[Self], dst: &mut [u8]) {
        for (d, e) in dst.chunks_exact_mut(A2B_ENTRY_BYTES).zip(src) {
            let ws = [e.a[0], e.a[1], e.second[0], e.second[1], e.ok, e.pad];
            for (k, w) in ws.iter().enumerate() {
                d[8 * k..8 * k + 8].copy_from_slice(&w.to_le_bytes());
            }
        }
    }
    fn unpack(src: &[u8]) -> Vec<Self> {
        src.chunks_exact(A2B_ENTRY_BYTES)
            .map(|c| A2bEntry {
                a: [word(c, 0), word(c, 1)],
                second: [word(c, 2), word(c, 3)],
                ok: word(c, 4),
                pad: word(c, 5),
            })
            .collect()
    }
}

type Key = (TypeId, u8, u32, u32, bool, bool);

// The target type is in the key: bf16 and fp16 both have 16-bit codes.
fn key<T: Dyadic>(p: &LeanParams) -> Key {
    let a = match p.alphabet {
        Alphabet::Fp8 => 0,
        Alphabet::Bf16 => 1,
    };
    let ocp = crate::fp8::grid() == crate::fp8::Fp8Grid::Ocp448;
    (TypeId::of::<T>(), a, p.frac_bits, p.range_bits, p.bound_w, ocp)
}

/// The table for `(T, p)`; built once with the pin `pair_of` per code.
pub fn table_for<T: Dyadic>(p: &LeanParams) -> DevResult<Arc<Vec<A2bEntry>>> {
    static CACHE: Mutex<Option<HashMap<Key, Arc<Vec<A2bEntry>>>>> = Mutex::new(None);
    let k = key::<T>(p);
    let mut g = match CACHE.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    };
    let map = g.get_or_insert_with(HashMap::new);
    if let Some(t) = map.get(&k) {
        return Ok(t.clone());
    }
    let t = Arc::new(code_table::<T>(p).ok_or(DevErr::Shape("a2b: target type has no code table"))?);
    map.insert(k, t.clone());
    Ok(t)
}

/// `to_bits` of each target; a non-canonical target is `DevErr::Shape`, and
/// the pin body then refuses it.
pub fn codes_for<T: Dyadic>(out: &[T]) -> DevResult<Vec<u32>> {
    codes_of(out).ok_or(DevErr::Shape("a2b: non-canonical target"))
}
