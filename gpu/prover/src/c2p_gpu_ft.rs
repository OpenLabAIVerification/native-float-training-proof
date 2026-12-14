//! FT child scalars on the device (d0 D6 `fasr.zf.ftsc.v1`, D17 R-F), written into the layer slot
//! by kernel from the seed (FB-O1 (1): never from the transcript). Child module of `c2p_gpu`: it
//! reaches the private seed and slot handles. The words never reach the host.

use super::{rc, GpuError, GpuSeed, MaskSlot};
use std::ffi::c_void;

unsafe extern "C" {
    fn c2p_gpu_slot_ftsc_scatter(
        seed: *const c_void,
        slot: *mut c_void,
        space: u32,
        f: u32,
        frame: u32,
        n_lev: u32,
        n_rag: u32,
    ) -> i32;
}

/// Most levels one stack may write (R-F spans 2048 groups of 16 cells).
pub const FTSC_MAX_LEVELS: u32 = 2048;

impl GpuSeed {
    /// Write the child scalars of FT stack `f` (`n_lev` levels, the first `n_rag` ragged with 3
    /// children) into the slot: group (v, h) of 3 cells at `frame + 16 v + 4 h`, label
    /// `(space, f, 3 (4 v + h) + t)`; `frame` is the R-F start plus `16 V_f`. Cell 3 of each group
    /// and the 4th child of a ragged level stay as they are (zero). Refused by name: `n_rag` over
    /// `n_lev`, over 2048 levels, a frame past the slot.
    pub fn ftsc_scatter(
        &self,
        slot: &MaskSlot,
        space: u32,
        f: u32,
        frame: u32,
        n_lev: u32,
        n_rag: u32,
    ) -> Result<(), GpuError> {
        rc(unsafe { c2p_gpu_slot_ftsc_scatter(self.0, slot.0, space, f, frame, n_lev, n_rag) })
    }
}

#[cfg(all(test, feature = "c2p_test_seed"))]
mod tests {
    use super::*;
    use zkml_reduction::skel::mask_slot::{slot_base, LAYER_SLOT_CELLS, R_F_START};

    const KAT_V2: &str = include_str!("../../verifier/zkml-reduction/src/skel/kat_mglue_mref_v2.txt");

    fn seed() -> GpuSeed {
        let mut k: [u8; 32] = core::array::from_fn(|i| i as u8);
        GpuSeed::from_bytes_for_test(&mut k).expect("seed")
    }

    fn field<'a>(line: &'a str, key: &str) -> &'a str {
        let i = line.find(key).unwrap_or_else(|| panic!("no {key} in {line}")) + key.len();
        line[i..].split_whitespace().next().unwrap()
    }

    /// The 5 `fasr.zf.ftsc.v1` label values of mref2_kat_label_v1.txt (seed bytes 0..31, MREF2,
    /// Python) land in the cell `frame + 16 v + 4 h + t`; every other cell stays 0.
    #[test]
    fn ftsc_cells_equal_the_mref2_label_values_and_nothing_else_moves() {
        // (space, f, c, value)
        let kat: [(u32, u32, u64, u64); 5] = [
            (1, 0, 0, 0xddb8e75e08bf1389),
            (4, 1, 35, 0xb82f5a70c5eb6607),
            (16, 0, 742, 0x744c68aa42515e16),
            (2, 0, 8, 0x3bda476d60401354),
            (3, 1, 19, 0x541f38f0f888be37),
        ];
        let sd = seed();
        let slot = MaskSlot::new(LAYER_SLOT_CELLS).expect("slot");
        let mut checked = 0;
        for (i, &(space, f, c, want)) in kat.iter().enumerate() {
            let (t, g) = (c % 3, c / 3);
            let (v, h) = (g / 4, g % 4);
            let v_f = 5 * i as u64; // a different stack offset each time
            let frame = R_F_START + 16 * v_f;
            slot.zero().expect("zero");
            sd.ftsc_scatter(&slot, space, f, frame as u32, v as u32 + 1, (v as u32 + 1).min(2)).expect("scatter");
            let got = slot.read_for_test().expect("read");
            assert_eq!(got[(frame + 16 * v + 4 * h + t) as usize], want, "space {space} f {f} c {c}");
            // 2 ragged levels (3 children) and v + 1 - 2 deep ones (4 children), 3 coordinates each
            let nz = got.iter().filter(|&&w| w != 0).count() as u64;
            let (rag, deep) = (2u64.min(v + 1), (v + 1).saturating_sub(2));
            assert_eq!(nz, 3 * (3 * rag + 4 * deep), "cells written, c {c}");
            checked += 1;
        }
        assert_eq!(checked, 5);
    }

    /// The placement of MGLUE's copy of the MREF KAT v2 FTSCGROUP rows: the 3 cells of the group
    /// sit at `group_cell(log_n = 31) - slot_base(31)` and cell 3 of the group stays 0.
    #[test]
    fn ftsc_groups_sit_at_the_mref_placement_rows() {
        let sd = seed();
        let slot = MaskSlot::new(LAYER_SLOT_CELLS).expect("slot");
        let (mut cur, mut rows) = (None::<(u64, u64)>, 0);
        let mut got: Vec<u64> = Vec::new();
        let mut inst_name = String::new();
        for line in KAT_V2.lines() {
            if line.starts_with("INST") {
                let (v_f, v_last): (u64, u64) = (field(line, "V_f=").parse().unwrap(), field(line, "v_last=").parse().unwrap());
                cur = Some((v_f, v_last));
                inst_name = field(line, "name=").to_string();
                let space: u32 = 4;
                slot.zero().expect("zero");
                sd.ftsc_scatter(&slot, space, 1, (R_F_START + 16 * v_f) as u32, v_last as u32 + 1, 0).expect("scatter");
                got = slot.read_for_test().expect("read");
            } else if line.starts_with("FTSCGROUP") {
                assert!(field(line, "name=") == inst_name && cur.is_some());
                let c: u64 = field(line, "group_cell(log_n=31)=").parse().unwrap();
                let at = (c - slot_base(31)) as usize;
                assert!(got[at..at + 3].iter().all(|&w| w != 0), "{line}");
                assert_eq!(got[at + 3], 0, "{line}");
                rows += 1;
            }
        }
        assert_eq!(rows, 24);
    }

    /// Refused by name; a refusal writes nothing.
    #[test]
    fn ftsc_scatter_refusals_by_name_write_nothing() {
        let sd = seed();
        let slot = MaskSlot::new(LAYER_SLOT_CELLS).expect("slot");
        let named = |r: Result<(), GpuError>, s: &str| match r {
            Err(GpuError::Refused(m)) => assert!(m.contains(s), "{m}"),
            other => panic!("want Refused({s}), got {other:?}"),
        };
        named(sd.ftsc_scatter(&slot, 1, 0, R_F_START as u32, 3, 4), "more ragged levels than levels");
        named(sd.ftsc_scatter(&slot, 1, 0, R_F_START as u32, FTSC_MAX_LEVELS + 1, 0), "over 2048 levels");
        named(sd.ftsc_scatter(&slot, 1, 0, (LAYER_SLOT_CELLS - 31) as u32, 2, 0), "frame past the slot");
        assert!(slot.read_for_test().expect("read").iter().all(|&w| w == 0));
        // control: the same shape inside the slot is accepted
        sd.ftsc_scatter(&slot, 1, 0, R_F_START as u32, 2, 0).expect("accepted");
        assert!(slot.read_for_test().expect("read").iter().any(|&w| w != 0));
    }

    /// The same inputs give the same cells, a different seed byte or a different space gives
    /// different cells (the check can fail).
    #[test]
    fn ftsc_values_repeat_and_depend_on_seed_and_space() {
        let slot = MaskSlot::new(LAYER_SLOT_CELLS).expect("slot");
        let run = |sd: &GpuSeed, space: u32| {
            slot.zero().unwrap();
            sd.ftsc_scatter(&slot, space, 0, R_F_START as u32, 4, 2).unwrap();
            slot.read_for_test().unwrap()
        };
        let (a, b) = (run(&seed(), 3), run(&seed(), 3));
        assert!(a == b && a.iter().any(|&w| w != 0));
        assert!(run(&seed(), 4) != a);
        let mut k: [u8; 32] = core::array::from_fn(|i| i as u8);
        k[31] ^= 1;
        assert!(run(&GpuSeed::from_bytes_for_test(&mut k).unwrap(), 3) != a);
    }
}
